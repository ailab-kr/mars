"""S2 (strategy/selfstudy_35b.md): QLoRA of Qwen4-35B-A3B on PC2 (2x RTX 5070 Ti 16 GB, 50 GB RAM).

Why a custom loader (not from_pretrained + BitsAndBytesConfig):
  * the 256 routed experts are fused 3D nn.Parameters (Qwen4ExpTextExperts.gate_up_proj [E,2I,H], down_proj [E,H,I]);
    bitsandbytes only quantizes nn.Linear, so from_pretrained would keep ~32B expert params in bf16 (~64 GB) -> OOM.
    Here: NF4Experts = per-expert NF4 (blocksize 64, fp16 absmax, 4.25 bit/param), dequantized per layer for the experts a
    batch actually hits, grouped matmul, frozen.
  * the PLE n-gram table (layer 2, ~160M rows x 128 = 20.5B params, 41 GB bf16) never goes to GPU or RAM: MmapRows gathers
    the rows a batch needs straight from the memory-mapped safetensors shards (page cache only).
  * MTP (2B) and the vision tower are skipped; text-only CausalLM.
  * the model is streamed tensor by tensor from the shards (RAM peak ~ a few GB), layers split over 2 GPUs (pipeline, one GPU
    busy at a time), dense attention / linear-attention / shared-expert projections in bnb NF4 (QLoRA), the rest bf16.
  * transformers 5.24.1 has no `qwen4_moe`, but has `qwen4_exp`; upstream `qwen4_moe` is a thin subclass of `qwen4_exp`
    (same modules), so the checkpoint config is mapped onto Qwen4ExpTextConfig.  If a transformers with qwen4_moe is on the
    path it is used instead.
Modes:
  inspect   : no weights, no GPU. Model on the meta device -> module / parameter table, LoRA targets, memory plan per GPU,
              checkpoint key layout (if model.safetensors.index.json exists), tokenizer checks (if tokenizer files exist)
  selftest  : CPU only, tiny random Qwen4-Exp model written as a fake checkpoint in the real layout -> loader, NF4 experts,
              mmap n-gram rows, LoRA training steps, adapter save/reload, cached vs uncached greedy decode
  train     : --data JSONL of {prompt|q, answer|a, [org]} -> LoRA adapter (loss on answer tokens only) [+ KL anchor on general
              text]; --smoke = 20 steps on 40 items + 4 closed-book answers
  eval      : --questions JSONL of {q, org, [a]} -> closed-book (question only) and/or in-context (the org's documents in the
              prompt) greedy answers [+ token/char F1 vs a]; --adapter to evaluate a trained LoRA
GPU modes refuse to start while either GPU has > 1.5 GB in use (other jobs) unless --force.
Prompts = mem_cdist.py: student prompt = chat(user: HEAD + "\\n\\n질문: q\\n" + ASK); in-context = HEAD + documents + same suffix.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, copy, glob, inspect as _inspect, json, math, os, random, re, struct, subprocess, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = _paths.ROOT; SYN = os.path.join(HERE, "synth")
MODEL = _paths.xp("~/models/qwen4_hf/Qwen4-35B-A3B")
GENERAL = _paths.xp("~/eag_runs/general_texts_gt400.parquet")
HEAD = "아래는 우리 조직의 문서들입니다. 문서 내용을 바탕으로 질문에 답하세요.\n\n"  # = mem_cdist / mem_state
ASK = "문서에 근거해 짧게 답하세요."
MAXA = 96  # answer tokens kept (= mem_cdist STRONG_MAXTOK)
# QLoRA targets (and the dense linears stored in NF4): attention (QSA layers), Gated DeltaNet projections, shared expert.
# Router (mlp.gate), routed experts, hyper-connections, PLE, norms, embeddings, lm_head: frozen, no LoRA.
TARGETS = dict(
    attn_shared=r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))",
    attn=r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))",
    shared=r".*\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)")
DENSE4 = re.compile(TARGETS["attn_shared"] + r"$")
nrm = lambda s: re.sub(r"[\s\.,!?\"'“”‘’·:;()\[\]~\-]+", " ", s).strip().lower()
mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ================================================================ model classes / config
def model_classes(path):
    """-> (TextConfig class, CausalLM class, qwen4_exp modeling module, config kwargs, dropped keys)"""
    cfg = json.load(open(os.path.join(path, "config.json")))
    tc = dict(cfg.get("text_config", cfg))
    import transformers.models.qwen4_exp.modeling_qwen4_exp as E
    try:  # transformers >= 5.26: native qwen4_moe (subclass of qwen4_exp)
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig as C
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM as CLS
        tc["model_type"] = "qwen4_moe_text"; return C, CLS, E, tc, []
    except ImportError:
        pass
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig as C
    import dataclasses
    fields = {f.name for f in dataclasses.fields(C)} if dataclasses.is_dataclass(C) else set(tc)
    fields |= {"full_attention_interval", "rope_parameters", "bos_token_id", "eos_token_id", "pad_token_id", "tie_word_embeddings"}
    keep = {k: v for k, v in tc.items() if k in fields}; dropped = sorted(set(tc) - set(keep))
    return C, E.Qwen4ExpForCausalLM, E, keep, dropped


def build_meta(path, cfg_kw=None):
    C, CLS, E, kw, dropped = model_classes(path)
    cfg = C(**(cfg_kw or kw))
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        m = CLS(cfg)
    return m, cfg, E, dropped


# ================================================================ NF4 experts (frozen)
class NF4Experts(nn.Module):
    """Drop-in for Qwen4ExpTextExperts: forward(hidden [T,H], top_k_index [T,K], top_k_weights [T,K]).
    Storage per expert: gate_up [2I,H] and down [H,I] as NF4 (blocksize 64) with fp16 absmax; per call only the experts hit by
    the batch are dequantized (bf16) and run as one grouped matmul.  No trainable parameters."""

    def __init__(s, E, I, H, act, device, impl="grouped", offload=False):
        super().__init__()
        import bitsandbytes.functional as BF
        from transformers.activations import ACT2FN
        s.BF, s.E, s.I, s.H, s.act, s.impl = BF, E, I, H, ACT2FN[act], impl
        s.shapes = dict(gu=(2 * I, H), dn=(H, I)); s.offload = offload; s.exec_dev = torch.device(device); s.layer_id = -1
        store = "cpu" if offload else device  # offload: NF4 bytes in pinned host RAM, streamed to the GPU per layer
        for w, (o, i) in s.shapes.items():
            assert (o * i) % 64 == 0
            s.register_buffer(w + "_q", torch.zeros(E, o * i // 2, dtype=torch.uint8, device=store, pin_memory=offload))
            s.register_buffer(w + "_s", torch.zeros(E, o * i // 64, dtype=torch.float16, device=store, pin_memory=offload))
        s.register_buffer("code", BF.get_4bit_type("nf4", device=device).float(), persistent=False)
        s.loaded = dict(gu=torch.zeros(E, dtype=torch.bool), dn=torch.zeros(E, dtype=torch.bool))

    @torch.no_grad()
    def load_(s, which, e0, w):
        """w: [n, out, in] (any device/dtype) for experts e0..e0+n-1 -> quantized into the buffers"""
        dev = s.exec_dev; w = w.to(dev, torch.bfloat16).contiguous(); n = w.shape[0]
        assert tuple(w.shape[1:]) == s.shapes[which], (which, tuple(w.shape), s.shapes[which])
        q, st = s.BF.quantize_4bit(w.reshape(-1), blocksize=64, quant_type="nf4", compress_statistics=False)
        am = st.absmax.view(n, -1)
        assert torch.isfinite(am).all() and am.max() < 6e4, "absmax out of fp16 range"
        getattr(s, which + "_q")[e0:e0 + n] = q.view(n, -1).to(s.gu_q.device); getattr(s, which + "_s")[e0:e0 + n] = am.half().to(s.gu_q.device)
        s.loaded[which][e0:e0 + n] = True

    def deq(s, which, idx, src=None):
        q, a = src if src is not None else (getattr(s, which + "_q"), getattr(s, which + "_s"))
        if idx is not None:
            q, a = q[idx], a[idx]
        n = q.shape[0]; o, i = s.shapes[which]
        st = s.BF.QuantState(absmax=a.float().reshape(-1), shape=torch.Size([n * o * i]), code=s.code, blocksize=64,
                             quant_type="nf4", dtype=torch.bfloat16)
        return s.BF.dequantize_4bit(q.reshape(-1, 1), st).view(n, o, i)

    # ---- offload: whole-layer streaming with a one-layer prefetch on a side stream (direction from the call order, so it
    # follows the forward pass 0..L-1 and the checkpoint recompute in backward L-1..0); small batches fetch only the hit experts
    _OFF = dict(stream=None, pending=None, last=None, n=0, bytes=0)

    def _bufs(s):
        return (s.gu_q, s.gu_s, s.dn_q, s.dn_s)

    def _prefetch(s, mod):
        O = NF4Experts._OFF
        if O["stream"] is None:
            O["stream"] = torch.cuda.Stream(s.exec_dev)
        with torch.cuda.stream(O["stream"]):
            t = [b.to(s.exec_dev, non_blocking=True) for b in mod._bufs()]
            ev = torch.cuda.Event(); ev.record(O["stream"])
        O["pending"] = (mod.layer_id, t, ev); O["bytes"] += sum(b.numel() * b.element_size() for b in t)

    def _fetch_all(s):
        O = NF4Experts._OFF; p = O["pending"]; O["pending"] = None; cur = torch.cuda.current_stream(s.exec_dev)
        if p is not None and p[0] == s.layer_id:
            cur.wait_event(p[2]); t = p[1]
            for x in t:
                x.record_stream(cur)
        else:
            t = [b.to(s.exec_dev, non_blocking=True) for b in s._bufs()]; O["bytes"] += sum(b.numel() * b.element_size() for b in t)
        last = O["last"]; step = 1 if last is None or s.layer_id >= last else -1; O["last"] = s.layer_id
        j = s.layer_id + step  # next STREAMED layer in this direction (resident layers are skipped -> more time to overlap)
        while 0 <= j < NF4Experts._NL and j not in NF4Experts._LAYERS:
            j += step
        nxt = NF4Experts._LAYERS.get(j)
        if nxt is not None:
            s._prefetch(nxt)
        return t

    _NL = 0

    _LAYERS = {}

    def forward(s, hidden_states, top_k_index, top_k_weights):
        T, K = top_k_index.shape; H = hidden_states.shape[-1]
        flat = top_k_index.reshape(-1)
        uniq, inv = torch.unique(flat, return_inverse=True)  # sorted unique hit experts
        idx = None if uniq.numel() == s.E else uniq
        if not s.offload:
            Wgu, Wdn = s.deq("gu", idx), s.deq("dn", idx)  # [U,2I,H], [U,H,I] bf16 (no grad)
        elif T * K >= s.E:  # big batch: (almost) every expert is hit -> stream the whole layer, prefetch the next one
            gq, gs, dq, ds = s._fetch_all()
            Wgu, Wdn = s.deq("gu", idx, (gq, gs)), s.deq("dn", idx, (dq, ds))
        else:  # small batch (decode): copy only the routed experts' NF4 bytes
            NF4Experts._OFF["pending"] = None; NF4Experts._OFF["last"] = None
            ic = uniq.cpu(); src = [b[ic].to(s.exec_dev, non_blocking=True) for b in s._bufs()]
            NF4Experts._OFF["bytes"] += sum(b.numel() * b.element_size() for b in src)
            Wgu, Wdn = s.deq("gu", None, (src[0], src[1])), s.deq("dn", None, (src[2], src[3]))
        order = torch.argsort(inv, stable=True); counts = torch.bincount(inv, minlength=uniq.numel())
        xs = hidden_states[order // K].to(torch.bfloat16)
        if s.impl == "grouped":
            from transformers.integrations.moe import _grouped_linear
            offs = torch.cumsum(counts, 0, dtype=torch.int32)
            h = _grouped_linear(xs, Wgu, offs)
            g, u = h.chunk(2, dim=-1); h = s.act(g) * u
            y = _grouped_linear(h, Wdn, offs)
        else:  # plain loop (reference / fallback)
            ys, st = [], 0
            for j, c in enumerate(counts.tolist()):
                if c:
                    g, u = F.linear(xs[st:st + c], Wgu[j]).chunk(2, dim=-1); ys.append(F.linear(s.act(g) * u, Wdn[j]))
                st += c
            y = torch.cat(ys)
        y = y * top_k_weights.reshape(-1)[order, None].to(y.dtype)
        out = torch.empty_like(y); out[order] = y
        return out.view(T, K, H).float().sum(1).to(hidden_states.dtype)


# ================================================================ memory-mapped n-gram rows (frozen, CPU / page cache)
def st_header(fn, _cache={}):
    if fn not in _cache:
        with open(fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; _cache[fn] = (8 + n, json.loads(f.read(n)))
    return _cache[fn]


class MmapRows(nn.Module):
    """Embedding whose rows live in memory-mapped safetensors parts (concatenated along dim 0, in order).
    `weight` is an empty CPU marker so Qwen4ExpTextNGramEmbedding sends the ids to CPU and moves the result back."""

    def __init__(s, parts):  # parts: list of (file, key)
        super().__init__()
        s.mm = []
        for fn, key in parts:
            base, hdr = st_header(fn); info = hdr[key]
            assert info["dtype"] == "BF16", info["dtype"]
            a, b = info["data_offsets"]
            s.mm.append(np.memmap(fn, dtype=np.uint16, mode="r", offset=base + a, shape=tuple(info["shape"])))
        s.dim = s.mm[0].shape[1]; assert all(m.shape[1] == s.dim for m in s.mm)
        s.cum = np.cumsum([0] + [m.shape[0] for m in s.mm])
        s.register_buffer("weight", torch.empty(0, s.dim, dtype=torch.bfloat16), persistent=False)

    @property
    def num_embeddings(s):
        return int(s.cum[-1])

    T_SPENT = [0.0]  # cumulative wall time of n-gram row lookups (page cache / disk), for profiling

    def forward(s, ids):
        t0 = time.time(); flat = ids.reshape(-1).cpu().numpy(); key = (flat.shape[0], hash(flat.tobytes()))
        memo = s.__dict__.setdefault("_memo", collections.OrderedDict())
        if key in memo:  # gradient-checkpoint recompute (and the anchor's base/student passes) ask for the same rows again
            out = memo[key]; memo.move_to_end(key)
        else:
            out = s._lookup(flat); memo[key] = out
            while len(memo) > 4:
                memo.popitem(last=False)
        MmapRows.T_SPENT[0] += time.time() - t0
        return torch.from_numpy(out).view(torch.bfloat16).view(*ids.shape, s.dim)

    def _lookup(s, flat):
        assert flat.min() >= 0 and flat.max() < s.cum[-1], "n-gram id out of range"
        order = np.argsort(flat, kind="stable"); fs = flat[order]; b = np.searchsorted(fs, s.cum)  # sorted -> one slice per part
        out = np.empty((flat.shape[0], s.dim), dtype=np.uint16)
        for p in range(len(s.mm)):
            if b[p] < b[p + 1]:
                out[order[b[p]:b[p + 1]]] = s.mm[p][fs[b[p]:b[p + 1]] - s.cum[p]]
        return out


# ================================================================ loading
def map_key(k):
    """checkpoint key -> (model param name | None, category)"""
    if k.startswith(("mtp.", "model.mtp.")):
        return None, "mtp"
    if k.startswith(("model.visual.", "visual.", "model.vision")):
        return None, "visual"
    if k.startswith("lm_head."):
        return k, "text"
    for p in ("model.language_model.", "language_model.model.", "language_model.", "model."):
        if k.startswith(p):
            return "model." + k[len(p):], "text"
    return None, "other"


RX_FUSED = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
RX_PER = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
RX_NGRAM = re.compile(r"(model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding)\.(?:shard_(\d+)\.)?weight$")


def weight_map(path):
    ix = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(ix):
        return {k: os.path.join(path, v) for k, v in json.load(open(ix))["weight_map"].items()}
    out = {}
    for fn in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        for k in st_header(fn)[1]:
            if k != "__metadata__":
                out[k] = fn
    return out


def layer_devices(n_layers, devs, split=None):
    if len(devs) == 1:
        return [devs[0]] * n_layers
    split = split or n_layers // 2
    return [devs[0] if i < split else devs[1] for i in range(n_layers)]


def dev_of(name, LD, devs):
    m = re.match(r"model\.layers\.(\d+)\.", name)
    if m:
        return LD[int(m.group(1))]
    return devs[0] if name.startswith(("model.embed_tokens", "model.rotary")) else devs[-1]


def _move(x, d):
    if torch.is_tensor(x):
        return x.to(d) if x.device != d else x
    if isinstance(x, tuple):
        return tuple(_move(v, d) for v in x)
    if isinstance(x, list):
        return [_move(v, d) for v in x]
    if isinstance(x, dict):
        return {k: _move(v, d) for k, v in x.items()}
    return x


def add_device_hooks(model, LD, devs):
    def mk(d):
        return lambda mod, args, kwargs: (_move(args, d), _move(kwargs, d))
    for i, L in enumerate(model.model.layers):
        L.register_forward_pre_hook(mk(torch.device(LD[i])), with_kwargs=True)
    model.model.hyper_connection_mixer.register_forward_pre_hook(mk(torch.device(devs[-1])), with_kwargs=True)
    model.lm_head.register_forward_pre_hook(mk(torch.device(devs[-1])), with_kwargs=True)


def load_model(path, devs, split=None, dense4=True, experts_impl="grouped", cfg_kw=None, chunk=32, offload=False, resident=0):
    """stream the checkpoint into the meta-built model; returns (model, cfg, stats).
    offload=True: routed experts (NF4) stay in pinned host RAM and are streamed to the GPU per layer (one-GPU mode);
    resident=N keeps N layers' experts on the GPU (spread evenly), the others are streamed"""
    import bitsandbytes as bnb
    from safetensors import safe_open
    t0 = time.time(); model, cfg, E, dropped = build_meta(path, cfg_kw)
    nL = cfg.num_hidden_layers; LD = layer_devices(nL, devs, split); NF4Experts._LAYERS.clear(); NF4Experts._NL = nL
    keep = {round((k + 0.5) * nL / resident) for k in range(resident)} if offload and resident else set()
    for i, L in enumerate(model.model.layers):
        off = offload and i not in keep
        L.mlp.experts = NF4Experts(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size, cfg.hidden_act, LD[i], experts_impl, off)
        L.mlp.experts.layer_id = i
        if off:
            NF4Experts._LAYERS[i] = L.mlp.experts
    WM = weight_map(path); by_file = collections.defaultdict(list); st = collections.Counter(); ngram = collections.defaultdict(list)
    for k, fn in WM.items():
        by_file[fn].append(k)
    pending = {}  # (layer, expert) -> {gate_proj, up_proj}
    loaded = set()
    for fn in sorted(by_file):
        with safe_open(fn, framework="pt", device="cpu") as f:
            for k in sorted(by_file[fn]):
                name, cat = map_key(k)
                if name is None:
                    st["skip_" + cat] += 1; continue
                m = RX_NGRAM.match(name)
                if m:
                    ngram[m.group(1)].append((int(m.group(3) or 0), fn, k)); continue
                m = RX_FUSED.match(name)
                if m:
                    ex = model.model.layers[int(m.group(1))].mlp.experts; which = "gu" if m.group(2) == "gate_up_proj" else "dn"
                    sl = f.get_slice(k); n = sl.get_shape()[0]
                    for e0 in range(0, n, chunk):
                        ex.load_(which, e0, sl[e0:min(n, e0 + chunk)])
                    st["experts_fused"] += 1; continue
                m = RX_PER.match(name)
                if m:
                    li, e, w = int(m.group(1)), int(m.group(2)), m.group(3); ex = model.model.layers[li].mlp.experts
                    if w == "down_proj":
                        ex.load_("dn", e, f.get_tensor(k)[None])
                    else:
                        p = pending.setdefault((li, e), {}); p[w] = f.get_tensor(k)
                        if len(p) == 2:
                            ex.load_("gu", e, torch.cat([p["gate_proj"], p["up_proj"]], 0)[None]); del pending[(li, e)]
                    st["experts_per"] += 1; continue
                set_tensor(model, name, f.get_tensor(k), dev_of(name, LD, devs), dense4, bnb); loaded.add(name); st["dense"] += 1
        log(f"  loaded {os.path.basename(fn)}  t={time.time() - t0:.0f}s")
    assert not pending, f"unpaired expert gate/up tensors: {list(pending)[:5]}"
    for i, L in enumerate(model.model.layers):  # completeness of experts
        for w, msk in L.mlp.experts.loaded.items():
            assert msk.all(), f"layer {i} experts {w}: {int((~msk).sum())} not loaded"
    for prefix, parts in ngram.items():
        parts.sort(); emb = model.get_submodule(prefix.rsplit(".", 1)[0])
        rows = MmapRows([(fn, k) for _, fn, k in parts]); emb.ngram_embedding = rows
        assert rows.num_embeddings >= emb.total_vocab_size and rows.dim * emb.ngram_heads == cfg.ple_embed_dim, \
            (rows.num_embeddings, emb.total_vocab_size, rows.dim)
        st["ngram_parts"] += len(parts)
    fix_buffers(model, cfg, E, LD, devs)
    missing = [n for n, p in model.named_parameters() if p.is_meta]
    if missing:
        raise RuntimeError(f"{len(missing)} parameters not in the checkpoint, e.g. {missing[:8]}")
    for p in model.parameters():
        p.requires_grad_(False)
    add_device_hooks(model, LD, devs); model.eval()
    st = dict(st, load_s=round(time.time() - t0), dropped_config_keys=dropped, split=split or nL // 2)
    return model, cfg, st


def set_tensor(model, name, t, dev, dense4, bnb):
    mod_name, attr = name.rsplit(".", 1); mod = model.get_submodule(mod_name)
    dt = t.dtype if (t.dtype == torch.float32 or not t.is_floating_point()) else torch.bfloat16
    if dense4 and attr == "weight" and isinstance(mod, nn.Linear) and DENSE4.match(mod_name):
        parent, child = mod_name.rsplit(".", 1)
        lin = bnb.nn.Linear4bit(mod.in_features, mod.out_features, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4",
                                compress_statistics=True, device="meta")
        assert tuple(t.shape) == (mod.out_features, mod.in_features), (name, t.shape)
        lin.weight = bnb.nn.Params4bit(t.to(torch.bfloat16).contiguous(), requires_grad=False, quant_type="nf4", compress_statistics=True, blocksize=64)
        lin = lin.to(dev)
        if not getattr(lin.weight, "bnb_quantized", True):  # CPU backend: quantize explicitly
            lin.weight = lin.weight._quantize(dev) if hasattr(lin.weight, "_quantize") else lin.weight
        setattr(model.get_submodule(parent), child, lin); return
    old = mod._parameters.get(attr) if attr in mod._parameters else mod._buffers.get(attr)
    if old is not None and tuple(old.shape) != tuple(t.shape):
        raise RuntimeError(f"shape mismatch {name}: ckpt {tuple(t.shape)} vs model {tuple(old.shape)}")
    t = t.to(dev, dt)
    if attr in mod._parameters:
        mod._parameters[attr] = nn.Parameter(t, requires_grad=False)
    elif attr in mod._buffers:
        mod._buffers[attr] = t
    else:
        raise RuntimeError(f"unexpected checkpoint key (no such param): {name}")


def fix_buffers(model, cfg, E, LD, devs):
    """buffers created on the meta device at construction: rotary inv_freq, n-gram hash tables"""
    model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg).to(devs[0])
    for i, L in enumerate(model.model.layers):
        if L.ple is not None:
            ne = L.ple.ple_embedding
            ne.layer_multipliers = E._build_layer_multipliers(ne.unigram_vocab_size, ne.ngram_size, ne.ple_layer_index, ne.seed).to(LD[i])
            ne.ngram_heads_vocab_sizes = torch.tensor(ne.head_vocab_sizes, dtype=torch.long, device=LD[i])
            ne.ngram_heads_offsets = torch.tensor(ne.head_offsets, dtype=torch.long, device=LD[i])
    bad = [n for n, b in model.named_buffers() if b.is_meta]
    if bad:
        raise RuntimeError(f"buffers still on meta: {bad[:8]}")


# ================================================================ tokenizer / prompts
class Tok:
    def __init__(s, path):
        from transformers import AutoTokenizer
        p = os.path.join(path, "tokenizer-compat")
        s.tok = AutoTokenizer.from_pretrained(p if os.path.exists(os.path.join(p, "tokenizer.json")) else path)
        tpl = None
        for kw in (dict(reasoning_effort="off", enable_thinking=False), dict(enable_thinking=False), {}):
            try:
                tpl = s.tok.apply_chat_template([{"role": "user", "content": "\x00SPLIT\x00"}], tokenize=False, add_generation_prompt=True, **kw); break
            except Exception:
                continue
        s.pre, s.post = tpl.split("\x00SPLIT\x00")
        s.endid = s.tok.convert_tokens_to_ids("<|im_end|>")
        s.stop = {i for i in (s.endid, s.tok.eos_token_id, 248046, 248044) if isinstance(i, int)}
        s.pad = s.tok.pad_token_id if s.tok.pad_token_id is not None else 248044

    def ids(s, x):
        return s.tok(x, add_special_tokens=False)["input_ids"]

    def text(s, ids):
        return s.tok.decode([t for t in ids if t not in s.stop], skip_special_tokens=True).strip()

    def prompt(s, q, docs=None, raw=False):
        body = q if raw else (HEAD + ("\n\n".join(docs) if docs else "") + "\n\n질문: " + q + "\n" + ASK)
        return s.ids(s.pre + body + s.post)

    def prefix_suffix(s, q, docs=None):
        """split of prompt() into a shareable prefix (cached once per org) and the per-question suffix"""
        return s.ids(s.pre + HEAD + ("\n\n".join(docs) if docs else "")), s.ids("\n\n질문: " + q + "\n" + ASK + s.post)


def docs_of(o):
    return [open(f, encoding="utf-8").read().strip() for f in sorted(glob.glob(os.path.join(SYN, "corpus", f"{o}_*.md")), key=lambda f: int(re.search(r"_(\d+)\.md$", f).group(1)))]


def read_items(fn):
    out = []
    for l in open(fn, encoding="utf-8"):
        if l.strip():
            j = json.loads(l); q = (j.get("prompt") or j.get("q") or "").strip(); a = str(j.get("answer") or j.get("a") or "").strip()
            if q:
                out.append(dict(j, q=q, a=a, raw="prompt" in j))
    return out


def f1(p, g):
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 0.0 if c == 0 else 2 * c / (len(p) + len(g))


def gen_scores(ans, gold):  # = mem_cdist.gen_scores
    a, g = nrm(ans.split("\n")[0] if ans.strip() else ans), nrm(gold)
    return dict(contain=float(g.replace(" ", "") in nrm(ans).replace(" ", "")), tokf1=f1(a.split(), g.split()), charf1=f1(list(a.replace(" ", "")), list(g.replace(" ", ""))),
                charf1_all=f1(list(nrm(ans).replace(" ", "")), list(g.replace(" ", ""))))


# ================================================================ GPU guard
def gpus_free(limit_mib=1500):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    except Exception as e:
        return False, str(e)
    used = {int(a): int(b) for a, b in (l.split(",") for l in out.strip().splitlines())}
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis not in (None, ""):  # only the cards this process will use (e.g. GPU1 while another job owns GPU0)
        used = {k: v for k, v in used.items() if str(k) in vis.split(",")}
    return all(v < limit_mib for v in used.values()), used


def gpu_peaks():
    return {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}


def gpu_reserved_peaks():  # caching-allocator peak (what PyTorch actually holds on the card), 12-11
    return {f"cuda:{i}": round(torch.cuda.max_memory_reserved(i) / 2**30, 2) for i in range(torch.cuda.device_count())}


def gpu_overhead_mib():  # non-PyTorch memory per card now = nvidia-smi used - torch reserved (CUDA context, cuBLAS/NCCL workspaces), 12-11
    try:
        smi = [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.split()]
        return {f"cuda:{i}": smi[i] - torch.cuda.memory_reserved(i) // 2**20 for i in range(min(len(smi), torch.cuda.device_count()))}
    except Exception:
        return None


# ================================================================ training
def attach_lora(model, r, alpha, targets, reentrant=False):
    from peft import LoraConfig, get_peft_model
    pm = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, target_modules=TARGETS[targets], lora_dropout=0.0, bias="none"))
    core = pm.base_model.model
    core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    if reentrant:  # reentrant checkpoint needs a grad-requiring input to the first checkpointed block
        pm.enable_input_require_grads()
    return pm, core


def masked_dilated_conv(x, weight, dilation, seq_idx, activation="silu"):
    """causal depthwise conv (x [B,C,T], weight [C,k]) that never mixes packed segments: tap j reads x[t - (k-1-j)*d] only when
    it is in the same segment as t (seq_idx [B,T]).  With one segment this equals causal_conv1d_fn(..., dilation=d)."""
    B, C, T = x.shape; k = weight.shape[-1]; P = (k - 1) * dilation
    xp = F.pad(x, (P, 0)); sp = F.pad(seq_idx, (P, 0), value=-1); y = 0
    for j in range(k):
        o = j * dilation; same = (sp[:, o:o + T] == seq_idx).unsqueeze(1).to(x.dtype)
        y = y + weight[:, j].view(1, C, 1) * xp[..., o:o + T] * same
    return F.silu(y) if activation in ("silu", "swish") else y


def patch_ple_packing(model):
    """the PLE short conv is dilated -> runs on the torch fallback, which refuses packed sequences; with seq_idx and no cache
    (training) use masked_dilated_conv instead.  Idempotent."""
    for m in model.modules():
        cls = type(m)
        if hasattr(cls, "_short_conv") and not getattr(cls, "_q4_packed", False):
            orig = cls._short_conv

            def _short_conv(self, hidden_states, cache, _orig=orig, **kwargs):
                si = kwargs.get("seq_idx")
                if si is None or cache is not None:
                    return _orig(self, hidden_states, cache, **kwargs)
                x = hidden_states.transpose(1, 2); w = self.conv1d.weight.squeeze(1)
                return masked_dilated_conv(x, w, self.conv1d.dilation[0], si.to(x.device)).transpose(1, 2)
            cls._short_conv = _short_conv; cls._q4_packed = True


PACK_ISO = dict(mode="loop")  # "loop" = per-segment calls (adopted 12-10); "batch" = DeltaNet segments padded into one call (QSA stays a loop)
PACK_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "seq_idx", "position_ids")


def _pack_segments(kw, T):
    cu = kw.get("cu_seq_lens_q")
    if cu is None:
        return None
    b = [int(x) for x in cu.tolist()]
    return list(zip(b[:-1], b[1:])) if b[-1] == T and len(b) > 2 else None


PACK_G_RESET = -30.0  # log-decay written at each packed segment's first token: the carried DeltaNet state is scaled by e^-30


def _patch_pack_fast(M):
    """--pack_iso fast: segment isolation with no per-segment loop (module-level function swaps, idempotent):
    (1) short conv: seq_idx-masked taps (masked_dilated_conv), (2) gated delta rule: g = PACK_G_RESET at every segment start
    (every exp() in the chunked rule is of a non-positive number, so no overflow; the state / intra-chunk terms crossing a
    boundary are scaled by ~e^-30), cu_seqlens not passed on, (3) QSA top-k: stable sort (ties -> lowest index), so the
    selection inside a segment does not depend on where the segment sits; the native varlen compression mask already
    blocks groups of earlier segments (score -inf -> index -1).  (4) PLE n-grams reset on seq_idx natively."""
    if getattr(M, "_q4_fast", False):
        return
    oc, og, ot = M.causal_conv1d_fn, M.torch_chunk_gated_delta_rule, M.select_topk_indices

    def conv(hidden_states, weight, bias=None, activation=None, dilation=1, **kw):
        si = kw.get("seq_idx")
        if si is None:
            return oc(hidden_states, weight, bias, activation=activation, dilation=dilation, **kw)
        y = masked_dilated_conv(hidden_states.to(weight.dtype), weight, dilation, si.to(hidden_states.device), activation=None)
        if bias is not None:
            y = y + bias.view(1, -1, 1)
        if activation in ("silu", "swish"):
            y = F.silu(y)
        return y.to(hidden_states.dtype)

    def chunk(query, key, value, g=None, beta=None, *args, cu_seqlens=None, **kw):
        if cu_seqlens is not None and g is not None and g.shape[0] == 1 and cu_seqlens.numel() > 2:
            g = g.clone(); g[:, cu_seqlens[1:-1].long()] = PACK_G_RESET
        kw = {k: v for k, v in kw.items() if k not in PACK_KEYS}  # the backends refuse / special-case packing kwargs
        return og(query, key, value, g=g, beta=beta, *args, **kw)

    def topk(scores, budget, deterministic=False):
        return ot(scores, budget, deterministic=True)
    M.causal_conv1d_fn, M.torch_chunk_gated_delta_rule, M.select_topk_indices = conv, chunk, topk; M._q4_fast = True


def patch_pack_isolation():
    """packed rows: run Gated DeltaNet (short conv + chunk rule) and QSA (indexer + sparse attention) per segment, exactly as
    for an unpacked sequence; MoE / dense / PLE stay packed (PLE: masked_dilated_conv + seq_idx n-gram resets).
    Adopted 12-10 (user decision) after q4_pack_tiny (fp32: per-segment == alone to 1.3e-6 on the torch path; order-invariant)
    and the n=32 loss-diff check (packed 0.118 vs padded 0.103 vs position-only 0.102 = GPU noise floor).  Idempotent."""
    import transformers.models.qwen4_moe.modeling_qwen4_moe as M  # the native class used with transformers >= 5.26
    if PACK_ISO["mode"] == "fast":
        return _patch_pack_fast(M)
    dn, qa = M.Qwen4MoeTextGatedDeltaNet, M.Qwen4MoeTextAttention
    if not getattr(dn, "_q4_split", False):
        o1 = dn.forward

        def dn_forward(self, hidden_states, cache=None, attention_mask=None, **kw):
            seg = _pack_segments(kw, hidden_states.shape[1]) if cache is None and hidden_states.shape[0] == 1 else None
            if seg is None:
                return o1(self, hidden_states, cache=cache, attention_mask=attention_mask, **kw)
            rest = {k: v for k, v in kw.items() if k not in PACK_KEYS}
            if PACK_ISO["mode"] == "batch":  # one call: segments right-padded into [n_seg, max_len] (causal conv + delta rule:
                n, L = len(seg), max(e - s for s, e in seg)  # trailing pads never reach the real tokens before them)
                X = hidden_states.new_zeros(n, L, hidden_states.shape[-1])
                for i, (s, e) in enumerate(seg):
                    X[i, :e - s] = hidden_states[0, s:e]
                Y = o1(self, X, cache=None, attention_mask=None, **rest)
                return torch.cat([Y[i, :e - s] for i, (s, e) in enumerate(seg)], 0)[None]
            return torch.cat([o1(self, hidden_states[:, s:e], cache=None, attention_mask=None, **rest) for s, e in seg], 1)
        dn.forward = dn_forward; dn._q4_split = True
    if not getattr(qa, "_q4_split", False):
        o2 = qa.forward

        def qa_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kw):
            seg = _pack_segments(kw, hidden_states.shape[1]) if cache is None and hidden_states.shape[0] == 1 else None
            if seg is None:
                return o2(self, hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kw)
            rest = {k: v for k, v in kw.items() if k not in PACK_KEYS}; cos, sin = position_embeddings; outs = []
            for s, e in seg:  # mask = create_compression_mask(attention_mask=None, no cache) for an e-s token sequence
                o, _ = o2(self, hidden_states[:, s:e], (cos[..., s:e, :], sin[..., s:e, :]),
                          attention_mask=torch.arange(e - s + 1, device=hidden_states.device)[None], cache=None, **rest)
                outs.append(o)
            return torch.cat(outs, 1), None
        qa.forward = qa_forward; qa._q4_split = True


def pack_rows(seqs, max_tokens):
    """greedy, order kept: list of lists of indices whose total length <= max_tokens (a longer single item gets its own row)"""
    rows, cur, n = [], [], 0
    for i, q in enumerate(seqs):
        if cur and n + len(q) > max_tokens:
            rows.append(cur); cur, n = [], 0
        cur.append(i); n += len(q)
    return rows + ([cur] if cur else [])


class Trainer:
    def __init__(s, a, model, core, tok, devs):
        s.a, s.pm, s.core, s.tok, s.d0, s.dl = a, model, core, tok, torch.device(devs[0]), torch.device(devs[-1])
        s.tp = [p for p in model.parameters() if p.requires_grad]
        s.opt = torch.optim.AdamW(s.tp, lr=a.lr, weight_decay=0.0)
        s.pool = None

    def fwd(s, seqs):  # right padded + mask -> last hidden [B,T,H] on the last device
        T = max(map(len, seqs)); x = torch.tensor([q + [s.tok.pad] * (T - len(q)) for q in seqs], device=s.d0)
        if getattr(s.a, "no_pad_mask", False):  # right padding + causal model: pads come after every real token, so they never
            return s.core.model(input_ids=x).last_hidden_state  # influence real positions (attention, DeltaNet state, PLE n-grams)
        mk = torch.tensor([[1] * len(q) + [0] * (T - len(q)) for q in seqs], device=s.d0)
        return s.core.model(input_ids=x, attention_mask=mk).last_hidden_state

    def chunked(s, fn, H, *xs, n=128):
        from torch.utils.checkpoint import checkpoint
        return sum(checkpoint(fn, H[i:i + n], *[x[i:i + n] for x in xs], use_reentrant=False) for i in range(0, H.shape[0], n)) / H.shape[0]

    def ce_sum(s, h, y):
        return F.cross_entropy(s.core.lm_head(h).float(), y, reduction="sum")

    def kl_sum(s, h, hb):  # KL(base || student), full vocabulary (lm_head has no LoRA)
        with torch.no_grad():
            pb = s.core.lm_head(hb).float().log_softmax(-1)
        return (pb.exp() * (pb - s.core.lm_head(h).float().log_softmax(-1))).sum()

    def fwd_packed(s, seqs):  # one row, segments kept apart: position_ids resets + cu_seqlens (DeltaNet) + seq_idx (PLE, conv)
        L = torch.tensor([len(q) for q in seqs]); x = torch.tensor([sum(seqs, [])], device=s.d0)
        pos = torch.cat([torch.arange(n) for n in L.tolist()])[None].to(s.d0)
        cu = F.pad(L.cumsum(0), (1, 0)).to(torch.int32).to(s.d0); mx = int(L.max())
        si = torch.repeat_interleave(torch.arange(len(seqs), dtype=torch.int32), L)[None].to(s.d0)
        return s.core.model(input_ids=x, position_ids=pos, cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=mx, max_length_k=mx,
                            seq_idx=si, use_cache=False).last_hidden_state

    def sft_loss(s, b):
        if getattr(s.a, "pack", 0):
            seqs = [it["p"] + it["y"] for it in b]; h = s.fwd_packed(seqs)[0]; H, Y, off = [], [], 0
            for it, q in zip(b, seqs):
                n = len(it["p"]); H.append(h[off + n - 1:off + n - 1 + len(it["y"])]); Y += it["y"]; off += len(q)
            return s.chunked(s.ce_sum, torch.cat(H), torch.tensor(Y, device=s.dl)), len(Y)
        h = s.fwd([it["p"] + it["y"] for it in b]); H, Y = [], []
        for r, it in enumerate(b):
            n = len(it["p"]); H.append(h[r, n - 1:n - 1 + len(it["y"])]); Y += it["y"]
        return s.chunked(s.ce_sum, torch.cat(H), torch.tensor(Y, device=s.dl)), len(Y)

    def anchor_loss(s, rr):
        if s.pool is None:
            import pandas as pd
            s.pool = pd.read_parquet(GENERAL)["text"].astype(str).tolist()
        W = []
        while len(W) < s.a.anchor_n:
            w = s.tok.ids(rr.choice(s.pool)); o = rr.randrange(max(1, len(w) - s.a.anchor_len + 1)); w = w[o:o + s.a.anchor_len]
            if len(w) >= min(32, s.a.anchor_len):
                W.append(w)
        mk = torch.tensor([[1] * len(w) + [0] * (max(map(len, W)) - len(w)) for w in W], device=s.dl).bool()
        with torch.no_grad(), s.pm.disable_adapter():
            hb = s.fwd(W)[mk]
        return s.chunked(s.kl_sum, s.fwd(W)[mk], hb)

    def build_anchor_cache(s, P, k=64, seed=12345):
        """fixed pool of P general-text windows with the BASE model's top-k log-probs (adapter off), kept on CPU, so anchor
        steps need no base pass.  KL is then taken on the base top-k support (sum_k p_k (log p_k - log q_k); tail ignored)."""
        import pandas as pd
        pool = pd.read_parquet(GENERAL)["text"].astype(str).tolist(); r = random.Random(seed); W = []
        while len(W) < P:
            w = s.tok.ids(r.choice(pool)); o = r.randrange(max(1, len(w) - s.a.anchor_len + 1)); w = w[o:o + s.a.anchor_len]
            if len(w) >= min(32, s.a.anchor_len):
                W.append(w)
        s.acache = []
        with torch.no_grad(), s.pm.disable_adapter():
            for i in range(0, P, 8):
                ws = W[i:i + 8]; h = s.fwd(ws)
                for r_, w in enumerate(ws):
                    lp = s.core.lm_head(h[r_, :len(w)]).float().log_softmax(-1); v, ix = lp.topk(k, -1)
                    s.acache.append((w, v.cpu(), ix.cpu()))
        return len(s.acache)

    def anchor_loss_cached(s, rr):
        pick = [s.acache[rr.randrange(len(s.acache))] for _ in range(s.a.anchor_n)]
        h = s.fwd([w for w, _, _ in pick]); tot, n = 0.0, 0
        for r_, (w, v, ix) in enumerate(pick):
            lq = s.core.lm_head(h[r_, :len(w)]).float().log_softmax(-1).gather(1, ix.to(h.device))
            p = v.to(h.device).exp(); tot = tot + (p * (v.to(h.device) - lq)).sum(); n += len(w)
        return tot / n

    def step(s, b, lr, rr, anchor, mb):
        for g in s.opt.param_groups:
            g["lr"] = lr
        tot, ntok, an = 0.0, 0, None
        if getattr(s.a, "pack", 0):  # packed rows of <= pack tokens; exact token-weighted mean over the whole batch
            Ny = sum(len(it["y"]) for it in b)
            for row in pack_rows([it["p"] + it["y"] for it in b], s.a.pack):
                sub = [b[i] for i in row]; l, n = s.sft_loss(sub); (l * n / Ny).backward(); tot += l.item() * n / Ny; ntok += n
        else:
            for i in range(0, len(b), mb):  # micro-batches, loss = mean over the batch's answer tokens (token-weighted)
                sub = b[i:i + mb]; l, n = s.sft_loss(sub); (l * len(sub) / len(b)).backward(); tot += l.item() * len(sub) / len(b); ntok += n
        if anchor:
            l = s.anchor_loss_cached(rr) if getattr(s, "acache", None) else s.anchor_loss(rr); (s.a.anchor_w * l).backward(); an = l.item()
        torch.nn.utils.clip_grad_norm_(s.tp, 1.0); s.opt.step(); s.opt.zero_grad(set_to_none=True)
        return tot, an, ntok


def train(a):
    if getattr(a, "preflight", 0) and not a.smoke:  # 12-11: fail fast before GPU time (preflight.py); separate process, results unaffected
        import preflight as PFL
        if a.preflight_stage and not PFL.stage(a.preflight_stage):
            sys.exit("preflight: static checks failed")
        tok0 = Tok(a.model); argv = sys.argv[2:]
        if not PFL.train_dry(argv, a.data, a.preflight, tag=a.tag, tok=tok0):
            fb = getattr(a, "preflight_mb_fallback", 0)
            if not (fb and fb < a.mb and a.bs % fb == 0):
                PFL.note(a.preflight_log, f"{a.tag} preflight FAILED at --mb {a.mb} (no fallback) -> training not started")
                sys.exit("preflight: training dry run failed (memory cap or crash)")
            # pre-declared operational fallback (p5_plan.md section 8-1): same --bs, smaller micro-batch = gradient accumulation only
            PFL.note(a.preflight_log, f"{a.tag} preflight FAILED at --mb {a.mb} (--bs {a.bs}) -> FALLBACK retry preflight with --mb {fb}")
            i = argv.index("--mb"); argv = argv[:i + 1] + [str(fb)] + argv[i + 2:]
            if not PFL.train_dry(argv, a.data, a.preflight, tag=f"{a.tag}_mb{fb}", tok=tok0):
                PFL.note(a.preflight_log, f"{a.tag} preflight FAILED also at --mb {fb} -> training not started")
                sys.exit(f"preflight: training dry run failed at --mb {a.mb} and --mb {fb}")
            PFL.note(a.preflight_log, f"{a.tag} FALLBACK ADOPTED: training with --mb {fb} --bs {a.bs} (steps unchanged; comparisons vs --mb {a.mb} arms labelled 'micro-batch differs')")
            a.mb_preflight_original = a.mb; a.mb = fb
    devs = setup_devices(a); tok = Tok(a.model)
    items = read_items(a.data)
    if a.smoke:
        items = items[:40]
    for it in items:
        it["p"] = tok.prompt(it["q"], raw=it["raw"]); y = tok.ids(it["a"]); it["y"] = y[:MAXA] + ([tok.endid] if len(y) < MAXA else [])
    n_steps = a.steps or (20 if a.smoke else math.ceil(a.epochs * len(items) / a.bs))
    od = _paths.xp(os.path.join(a.out, a.tag + ("_smoke" if a.smoke else ""))); os.makedirs(od, exist_ok=True)
    log(f"train: {len(items)} items, {n_steps} steps x bs {a.bs} (micro {a.mb}), mean prompt {mean([float(len(i['p'])) for i in items])} tok, "
        f"mean answer {mean([float(len(i['y'])) for i in items])} tok -> {od}")
    model, cfg, st = load_model(a.model, devs, a.split, not a.dense_bf16, a.experts_impl, offload=a.offload_experts, resident=a.resident_layers)
    log(f"loaded in {st['load_s']}s {json.dumps(st, ensure_ascii=False)} peak {gpu_peaks()}")
    pm, core = attach_lora(model, a.r, a.alpha or 2 * a.r, a.targets, a.gc_reentrant)
    if a.pack:
        patch_ple_packing(core)
        if not a.no_pack_isolate:
            PACK_ISO["mode"] = a.pack_iso; patch_pack_isolation()
    tr = Trainer(a, pm, core, tok, devs); ntp = sum(p.numel() for p in tr.tp)
    if a.anchor_cache and a.anchor_every > 0:
        tc = time.time(); pm.eval(); n_ac = tr.build_anchor_cache(a.anchor_cache); pm.train()
        log(f"anchor cache: {n_ac} windows x top-64 base log-probs in {time.time() - tc:.0f}s")
    log(f"LoRA r{a.r} targets={a.targets}: {ntp / 1e6:.1f}M trainable")
    torch.manual_seed(a.seed); rr = random.Random(f"anchor|{a.seed}"); order, ep = [], 0; pm.train(); t0 = time.time(); hist = []
    for g in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(g)
    for step in range(n_steps):
        if len(order) < a.bs:
            if getattr(a, "save_epochs", False) and ep > 0:  # 12-11: exploratory epoch checkpoints (no effect on training)
                pm.save_pretrained(os.path.join(od, f"lora_ep{ep}")); log(f"saved epoch checkpoint {od}/lora_ep{ep} before step {step + 1}")
            nx = list(range(len(items))); random.Random(f"{a.seed}|{ep}").shuffle(nx); order += nx; ep += 1
        b = [items[i] for i in order[:a.bs]]; order = order[a.bs:]
        lr = a.lr * min(1, (step + 1) / max(1, int(0.1 * n_steps))) * max(0.05, 1 - step / n_steps)
        ts = time.time(); ng0 = MmapRows.T_SPENT[0]; by0 = NF4Experts._OFF["bytes"]
        loss, an, ntok = tr.step(b, lr, rr, a.anchor_every > 0 and step % a.anchor_every == a.anchor_every - 1, a.mb)
        hist.append(dict(step=step + 1, loss=round(loss, 4), anchor=an and round(an, 4), s=round(time.time() - ts, 2), ans_tok=ntok,
                         tok=sum(len(it["p"]) + len(it["y"]) for it in b),
                         ngram_s=round(MmapRows.T_SPENT[0] - ng0, 2), h2d_gb=round((NF4Experts._OFF["bytes"] - by0) / 1e9, 1)))
        if a.smoke or (step + 1) % 10 == 0 or step == n_steps - 1:
            log(f"step {step + 1}/{n_steps} ep {ep} loss {loss:.4f}" + (f" anchor {an:.4f}" if an is not None else "") +
                f" {hist[-1]['s']}s/step t={time.time() - t0:.0f}s peak {gpu_peaks()}")
    train_s = round(time.time() - t0); pm.save_pretrained(os.path.join(od, "lora"))
    res = dict(tag=a.tag, items=len(items), steps=n_steps, train_s=train_s, s_per_step=round(train_s / n_steps, 2), trainable=ntp, load=st,
               peak_gib=gpu_peaks(), peak_reserved_gib=gpu_reserved_peaks(), overhead_mib=gpu_overhead_mib(), hist=hist, args=vars(a))
    log(f"saved {od}/lora  train {train_s}s  peak {res['peak_gib']}")
    if a.eval_q or a.smoke:
        pm.eval(); core.gradient_checkpointing_disable()
        qs = read_items(a.eval_q) if a.eval_q else items[:4]
        res["eval"] = run_eval(a, core, tok, devs, qs[:4] if a.smoke else qs, a.eval_modes.split(","), os.path.join(od, "answers.jsonl"))
    json.dump(res, open(os.path.join(od, "run.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ================================================================ evaluation (greedy, bs 1, per-org prefix cache)
@torch.no_grad()
def prefill(core, ids, d0, cache=None, chunk=3072):
    """chunked over the cache: long document prefixes (~9.5k tok) stay under the per-card cap with dense bf16"""
    for s in range(0, len(ids), chunk):
        o = core.model(input_ids=torch.tensor([ids[s:s + chunk]], device=d0), cache=cache, use_cache=True); cache = o.cache
    return cache, o.last_hidden_state[:, -1]


@torch.no_grad()
def greedy(core, tok, d0, prefix_cache, suffix, max_new):
    c = copy.deepcopy(prefix_cache) if prefix_cache is not None else None
    c, h = prefill(core, suffix, d0, c); out = []
    for _ in range(max_new):
        t = int(core.lm_head(h).argmax(-1).item())
        out.append(t)
        if t in tok.stop:
            break
        c, h = prefill(core, [t], d0, c)
    return out


def repeat_cache(c, B):
    """copy of a batch-1 prefix cache repeated to batch B (linear-attention conv/recurrent states, KV, QSA indexer keys/positions)"""
    from transformers.cache_utils import LinearAttentionCacheLayerMixin, DynamicLayer
    n = copy.deepcopy(c)
    for L in n.layers:
        if isinstance(L, LinearAttentionCacheLayerMixin):
            for d in (L.conv_states, L.recurrent_states):
                for i in d:
                    if d[i] is not None:
                        d[i] = d[i].repeat(B, *[1] * (d[i].dim() - 1)).contiguous()
        if isinstance(L, DynamicLayer):
            L.batch_repeat_interleave(B)
        elif not isinstance(L, LinearAttentionCacheLayerMixin):
            raise RuntimeError(f"unexpected cache layer {type(L).__name__}")
    return n


@torch.no_grad()
def ragged(core, tok, d0, prefix_cache, prompts, max_new=64, bs=32, tok_budget=4096):
    """batched greedy generation without padding (= mem_cdist ragged): the shortest prompt is prefilled jointly on top of the
    shared prefix cache, then every row gets exactly one token per step (its next prompt token while still reading, else its
    own last generated token), so all rows always have the same length -> list of generated id lists (incl. stop token)"""
    out = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]; P = [prompts[i] for i in idx]; B = len(P); L0 = min(len(p) for p in P)
        c = repeat_cache(prefix_cache, B) if prefix_cache is not None else None
        X = torch.tensor([p[:L0] for p in P], device=d0); ch = max(16, tok_budget // B)  # time-chunked joint prefill (memory cap)
        for s in range(0, L0, ch):
            o = core.model(input_ids=X[:, s:s + ch], cache=c, use_cache=True); c = o.cache
        c, h, t = o.cache, o.last_hidden_state[:, -1], L0
        gen = [[] for _ in range(B)]; done = [False] * B
        while True:
            pick = core.lm_head(h).argmax(-1).tolist(); nxt = []
            for r in range(B):
                if t < len(P[r]):
                    nxt.append(P[r][t]); continue
                if done[r]:
                    nxt.append(tok.pad); continue
                gen[r].append(pick[r]); done[r] = pick[r] in tok.stop or len(gen[r]) >= max_new; nxt.append(pick[r])
            if all(done):
                break
            o = core.model(input_ids=torch.tensor(nxt, device=d0)[:, None], cache=c, use_cache=True); c, h = o.cache, o.last_hidden_state[:, -1]; t += 1
        for r, i in enumerate(idx):
            out[i] = gen[r]
        del c, o; torch.cuda.empty_cache()
    return out


@torch.no_grad()
def loglik(core, tok, d0, prefix_cache, prompts, golds, bs=16, tok_budget=4096):
    """mean log-prob per gold token after each prompt (teacher forced, on top of the prefix cache), right padded;
    long batches are run in time chunks over the cache (padding is at the end, so causal rows are unaffected)"""
    out = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]) + len(golds[i]))
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]; rows = [(prompts[i] + golds[i], len(prompts[i]), len(golds[i])) for i in idx]; T = max(len(x) for x, _, _ in rows)
        x = torch.tensor([s + [tok.pad] * (T - len(s)) for s, _, _ in rows], device=d0)
        c = repeat_cache(prefix_cache, len(idx)) if prefix_cache is not None else None
        ch = max(16, tok_budget // len(idx))
        if T <= ch:
            h = core.model(input_ids=x, cache=c, use_cache=c is not None).last_hidden_state
        else:
            hs = []
            for s in range(0, T, ch):  # first chunk with c=None lets the model build its own (hybrid) cache
                o = core.model(input_ids=x[:, s:s + ch], cache=c, use_cache=True); c = o.cache; hs.append(o.last_hidden_state)
            h = torch.cat(hs, 1)
        for r, (i, (s, nq, na)) in enumerate(zip(idx, rows)):
            lp = core.lm_head(h[r, nq - 1:nq - 1 + na]).float().log_softmax(-1)
            out[i] = lp.gather(1, torch.tensor(s[nq:nq + na], device=lp.device)[:, None]).mean().item()
        del h, c; torch.cuda.empty_cache()
    return out


def run_eval(a, core, tok, devs, qs, modes, out_fn):
    d0 = torch.device(devs[0]); rows = []; t0 = time.time(); f = open(out_fn, "w", encoding="utf-8")
    for mode in modes:
        cur, cache = None, None
        for r in sorted(qs, key=lambda r: r.get("org", "")):
            key = r.get("org") if mode == "docs" else "none"
            if key != cur:
                cache = None; torch.cuda.empty_cache() if torch.cuda.is_available() else None
                docs = docs_of(r["org"]) if mode == "docs" else None
                pre, _ = tok.prefix_suffix("", docs); cache, _ = prefill(core, pre, d0); cur = key; npre = len(pre)
            _, suf = tok.prefix_suffix(r["q"]); ts = time.time()
            ids = greedy(core, tok, d0, cache, suf, a.max_new); ans = tok.text(ids)
            row = dict(mode=mode, org=r.get("org"), q=r["q"], ans=ans, n_new=len(ids), prefix_tok=npre, s=round(time.time() - ts, 2))
            if r.get("a"):
                row.update(gold=r["a"], **{k: round(v, 3) for k, v in gen_scores(ans, r["a"]).items()})
            rows.append(row); f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
    summ = {m: dict(n=sum(x["mode"] == m for x in rows), tokf1=mean([x["tokf1"] for x in rows if x["mode"] == m and "tokf1" in x]),
                    charf1=mean([x["charf1"] for x in rows if x["mode"] == m and "charf1" in x]),
                    s_per_q=mean([x["s"] for x in rows if x["mode"] == m])) for m in modes}
    log(f"eval {len(rows)} answers in {time.time() - t0:.0f}s {summ} -> {out_fn}")
    return summ


def evaluate(a):
    devs = setup_devices(a); tok = Tok(a.model)
    model, cfg, st = load_model(a.model, devs, a.split, not a.dense_bf16, a.experts_impl, offload=a.offload_experts, resident=a.resident_layers)
    core = model
    if a.adapter:
        from peft import PeftModel
        core = PeftModel.from_pretrained(model, _paths.xp(a.adapter)).base_model.model
    od = _paths.xp(a.out); os.makedirs(od, exist_ok=True)
    summ = run_eval(a, core.eval(), tok, devs, read_items(a.questions), a.eval_modes.split(","), os.path.join(od, f"answers_{a.tag}.jsonl"))
    json.dump(dict(summary=summ, load=st, peak_gib=gpu_peaks(), args=vars(a)), open(os.path.join(od, f"eval_{a.tag}.json"), "w"), ensure_ascii=False, indent=1)


def setup_devices(a):
    ok, used = gpus_free()
    if not ok and not a.force:
        sys.exit(f"GPUs busy (MiB used {used}); refusing to start (use --force only when the owners agreed)")
    n = torch.cuda.device_count(); assert n >= 1, "no CUDA device"
    for i in range(n):  # hard cap 15 GiB per card (VRAM exhaustion under WSL has crashed a PC): PyTorch raises OOM instead
        tot = torch.cuda.get_device_properties(i).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 15 * 2**30 / tot), i)
    return ["cuda:0", "cuda:1"] if (n >= 2 and not a.one_gpu) else ["cuda:0"]


# ================================================================ inspect (meta device, no weights)
def inspect_model(a):
    m, cfg, E, dropped = build_meta(a.model)
    print("config dropped keys (not in Qwen4ExpTextConfig):", dropped)
    print({k: getattr(cfg, k) for k in ("hidden_size", "num_hidden_layers", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
                                        "shared_expert_intermediate_size", "hc_count", "hc_lowrank", "ple_layer_ids", "ple_embed_dim", "ngram_size",
                                        "heads_per_ngram", "ngram_vocab_size_base", "split_ngram_parts", "seed", "norm_topk_prob", "vocab_size",
                                        "indexer_budget", "output_gate_type")})
    print("layer types:", collections.Counter(cfg.layer_types))
    cats = collections.OrderedDict((k, 0) for k in ("routed_experts", "ngram_table", "embed_tokens", "lm_head", "linear_attn", "self_attn(QSA)",
                                                       "  of which indexer", "shared_expert", "router", "hyper_conn", "ple_other", "norms/other"))
    dense4 = bf16 = 0
    for n, p in m.named_parameters():
        k = ("routed_experts" if ".mlp.experts." in n else "ngram_table" if "ngram_embedding" in n else "embed_tokens" if "embed_tokens" in n else
             "lm_head" if n.startswith("lm_head") else "linear_attn" if ".linear_attn." in n else "self_attn(QSA)" if ".self_attn." in n else
             "shared_expert" if ".shared_expert" in n else "router" if ".mlp.gate." in n else "hyper_conn" if "hyper_connection" in n else
             "ple_other" if ".ple." in n else "norms/other")
        cats[k] += p.numel()
        if ".indexer." in n:
            cats["  of which indexer"] += p.numel()
        if k not in ("routed_experts", "ngram_table"):
            if n.endswith(".weight") and DENSE4.match(n[:-7]):
                dense4 += p.numel()
            else:
                bf16 += p.numel()
    tot = sum(v for k, v in cats.items() if not k.startswith("  "))
    print(f"\nparameters by type (total {tot / 1e9:.2f}B; MTP and vision not built):")
    for k, v in cats.items():
        print(f"  {k:22s} {v / 1e9:8.3f}B  bf16 {v * 2 / 2**30:7.2f} GiB")
    mods = collections.Counter(type(x).__name__ for x in m.modules())
    print("\nmodule types:", dict(mods))
    print("\nlayer 0 / layer 3 module names:")
    for li in (0, 3):
        for n, x in m.model.layers[li].named_modules():
            if n and not list(x.children()):
                shp = {k: tuple(v.shape) for k, v in x.named_parameters(recurse=False)}
                print(f"  layers.{li}.{n:55s} {type(x).__name__:28s} {shp}")
    rx = re.compile(TARGETS[a.targets])
    tgt = [(n, x) for n, x in m.named_modules() if isinstance(x, nn.Linear) and rx.fullmatch(n)]
    lora = sum(a.r * (x.in_features + x.out_features) for _, x in tgt)
    print(f"\nLoRA targets ({a.targets}): {len(tgt)} linears, {collections.Counter(n.split('.')[-1] for n, _ in tgt)}; r={a.r}: {lora / 1e6:.1f}M params")
    # memory plan
    nL = cfg.num_hidden_layers; split = a.split or nL // 2
    exp_l = 3 * cfg.num_experts * cfg.moe_intermediate_size * cfg.hidden_size
    per = collections.defaultdict(float); G = 2**30
    for n, p in m.named_parameters():
        if ".mlp.experts." in n or "ngram_embedding" in n:
            continue
        mm = re.match(r"model\.layers\.(\d+)\.", n); d = (0 if int(mm.group(1)) < split else 1) if mm else (0 if "embed_tokens" in n else 1)
        per[d] += p.numel() * (4.127 / 8 if (n.endswith(".weight") and DENSE4.match(n[:-7])) else 2)
    for d in (0, 1):
        nl = split if d == 0 else nL - split; per[d] += nl * exp_l * 4.25 / 8
    lora_b = lora * (2 + 4 + 8 + 2)  # bf16 weight + fp32 master? (peft keeps the LoRA dtype of the base: bf16) + Adam 2x fp32 + grad
    deq = 3 * cfg.num_experts * cfg.moe_intermediate_size * cfg.hidden_size * 2
    print(f"\nmemory plan (split layers 0-{split - 1} | {split}-{nL - 1}):")
    for d in (0, 1):
        print(f"  cuda:{d} weights {per[d] / G:5.2f} GiB  (+ LoRA/opt ~{lora_b / 2 / G:.2f}, + one layer of dequantized experts {deq / G:.2f} GiB transient)")
    print(f"  routed experts NF4 total {nL * exp_l * 4.25 / 8 / G:.2f} GiB; dense NF4 {dense4 / 1e9:.2f}B params; bf16 dense {bf16 / 1e9:.2f}B params")
    nge = sum(L.ple.ple_embedding.ngram_embedding.weight.numel() for L in m.model.layers if L.ple is not None)
    print(f"  n-gram table {nge / 1e9:.2f}B params = {nge * 2 / G:.1f} GiB bf16 -> memory-mapped, not loaded")
    for L in m.model.layers:
        if L.ple is not None:
            ne = L.ple.ple_embedding; print(f"  PLE layer {ne.layer_idx}: {ne.ngram_heads} heads, rows {ne.total_vocab_size} (padded {ne.ngram_embedding.num_embeddings}), head vocab {ne.head_vocab_sizes[:3]}...")
    # checkpoint layout
    ix = os.path.join(a.model, "model.safetensors.index.json")
    if os.path.exists(ix):
        WM = json.load(open(ix))["weight_map"]; cat = collections.Counter(); names = set()
        lay = collections.Counter()
        for k in WM:
            n, c = map_key(k); cat[c] += 1
            if n is None:
                continue
            if RX_NGRAM.match(n):
                lay["ngram_part"] += 1; continue
            if RX_FUSED.match(n):
                lay["experts_fused"] += 1; continue
            if RX_PER.match(n):
                lay["experts_per_expert"] += 1; continue
            names.add(n)
        want = {n for n, _ in m.named_parameters() if ".mlp.experts." not in n and "ngram_embedding" not in n}
        print(f"\ncheckpoint: {len(WM)} keys {dict(cat)} layout {dict(lay)}; prefixes {collections.Counter(k.split('.')[0] + '.' + k.split('.')[1] for k in WM).most_common(6)}")
        print(f"  model params missing from checkpoint: {len(want - names)} {sorted(want - names)[:10]}")
        print(f"  checkpoint text keys not in model: {len(names - want)} {sorted(names - want)[:10]}")
    else:
        print("\ncheckpoint index not downloaded yet -> key layout check skipped")
    # tokenizer
    try:
        tok = Tok(a.model)
        print("\ntokenizer:", type(tok.tok).__name__, "vocab", len(tok.tok), "| pre", repr(tok.pre), "| post", repr(tok.post), "| stop", tok.stop, "| pad", tok.pad)
        s = "다온누리병원 7병동 수액 사고 보고서에서 담당 간호사가 400mL 입력을 알아채지 못한 까닭은?"
        print("  korean sample:", len(s), "chars ->", len(tok.ids(s)), "tokens; roundtrip ok:", tok.tok.decode(tok.ids(s)) == s)
        p = tok.prompt(s); print("  full student prompt tokens:", len(p), "| im_end single id:", tok.endid, "| specials in prompt:", [t for t in p if t >= 248000])
    except Exception as e:
        print("\ntokenizer not available yet:", type(e).__name__, str(e)[:200])


# ================================================================ selftest (CPU, tiny random model in the real checkpoint layout)
def tiny_cfg(path):
    real = json.load(open(os.path.join(path, "config.json"))) if os.path.exists(os.path.join(path, "config.json")) else {}
    rp = dict(real.get("text_config", {}).get("rope_parameters", {}) or {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_interleaved": True})
    rp.update(mrope_section=[2, 1, 1], partial_rotary_factor=0.25)
    return dict(vocab_size=512, hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4,
                num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_count=4, hc_lowrank=16,
                ple_layer_ids=[2], ple_embed_dim=128, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=64,
                split_ngram_parts=4, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=16, indexer_compress_ratio=4,
                output_gate_type="sigmoid", full_attention_interval=4, rope_parameters=rp, eos_token_id=1, bos_token_id=1, pad_token_id=None,
                max_position_embeddings=4096, rms_norm_eps=1e-6, hidden_act="silu", tie_word_embeddings=False)


def selftest(a):
    import tempfile
    from safetensors.torch import save_file
    torch.manual_seed(0); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    torch.backends.mkldnn.enabled = False  # oneDNN has no bf16 backward on this CPU; native CPU kernels do
    C, CLS, E, _, _ = model_classes(a.model)
    for fn in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update"):  # CPU: torch reference paths
        setattr(E, fn, _inspect.unwrap(getattr(E, fn)))
    kw = tiny_cfg(a.model); cfg = C(**kw); cfg._attn_implementation = "sdpa"
    ref = CLS(cfg).to(torch.bfloat16).eval()
    with torch.no_grad():  # random init leaves some zeros (norm weights are 1+w, conv zero) -> give every tensor a signal
        for n, p in ref.named_parameters():
            if "norm" not in n:
                p.normal_(0, 0.05 if p.dim() > 1 else 0.02)
    sd = {k: v.contiguous() for k, v in ref.state_dict().items()}
    results = {}
    for layout in ("fused", "per_expert"):
        d = tempfile.mkdtemp(prefix="q4self_"); ck = {}
        for k, v in sd.items():
            if any(b in k for b in ("rotary_emb", "layer_multipliers", "ngram_heads_")):
                continue  # buffers are not in checkpoints
            m = re.match(r"(model\.layers\.\d+\.mlp\.experts)\.(gate_up_proj|down_proj)$", k)
            if m and layout == "per_expert":
                for e in range(v.shape[0]):
                    if m.group(2) == "gate_up_proj":
                        g, u = v[e].chunk(2, 0); ck[f"model.language_model.{m.group(1)[6:]}.{e}.gate_proj.weight"] = g.contiguous(); ck[f"model.language_model.{m.group(1)[6:]}.{e}.up_proj.weight"] = u.contiguous()
                    else:
                        ck[f"model.language_model.{m.group(1)[6:]}.{e}.down_proj.weight"] = v[e].contiguous()
                continue
            if "ngram_embedding.weight" in k:
                for i, part in enumerate(v.chunk(cfg.split_ngram_parts, 0)):
                    ck["model.language_model." + k[6:].replace("ngram_embedding.weight", f"ngram_embedding.shard_{i}.weight")] = part.contiguous()
                continue
            ck[k if k.startswith("lm_head") else "model.language_model." + k[6:]] = v
        ck["mtp.layers.0.fc.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16); ck["model.visual.blocks.0.x.weight"] = torch.zeros(2, 2, dtype=torch.bfloat16)
        keys = sorted(ck); half = len(keys) // 2; wm = {}
        for i, ks in enumerate((keys[:half], keys[half:])):
            fn = f"model-0000{i + 1}-of-00002.safetensors"; save_file({k: ck[k] for k in ks}, os.path.join(d, fn)); wm.update({k: fn for k in ks})
        json.dump(dict(weight_map=wm), open(os.path.join(d, "model.safetensors.index.json"), "w"))
        json.dump(dict(text_config=dict(kw, mtp=dict(num_hidden_layers=1), mtp_num_hidden_layers=1)), open(os.path.join(d, "config.json"), "w"))
        for dense4 in (False, True):
            tag = f"{layout}/{'dense_nf4' if dense4 else 'dense_bf16'}"
            m, _, st = load_model(d, ["cpu"], None, dense4, a.experts_impl, cfg_kw=kw, chunk=3)
            x = torch.randint(2, 512, (2, 40)); x[1, 17] = 1  # an eos inside row 2 (PLE segment reset)
            with torch.no_grad():
                lr_, lm = ref(input_ids=x).logits.float(), m(input_ids=x).logits.float()
                # exact check: reference with experts replaced by the dequantized NF4 weights (dense bf16 only)
                ref2 = copy.deepcopy(ref)
                for L, L2 in zip(m.model.layers, ref2.model.layers):
                    L2.mlp.experts.gate_up_proj.data = L.mlp.experts.deq("gu", None).to(torch.bfloat16)
                    L2.mlp.experts.down_proj.data = L.mlp.experts.deq("dn", None).to(torch.bfloat16)
                import bitsandbytes as bnb
                for n, mod in m.named_modules():  # dense NF4 linears -> their dequantized weights in the reference too
                    if isinstance(mod, bnb.nn.Linear4bit):
                        ref2.get_submodule(n).weight.data = bnb.functional.dequantize_4bit(mod.weight.data, mod.weight.quant_state).to(torch.bfloat16)
                lr2 = ref2(input_ids=x).logits.float()
            rel = ((lm - lr_).norm() / lr_.norm()).item(); rel2 = ((lm - lr2).norm() / lr2.norm()).item()
            top1 = (lm.argmax(-1) == lr2.argmax(-1)).float().mean().item()
            results[tag] = dict(rel_err_vs_bf16=round(rel, 4), rel_err_vs_dequant_ref=round(rel2, 5), top1_agree_vs_dequant_ref=round(top1, 3), stats=st)
            log(f"selftest {tag}: rel err vs bf16 ref {rel:.4f} | vs dequantized-expert ref {rel2:.5f} (top-1 agree {top1:.3f}) | {st}")
            assert rel2 < 0.02, "loader / NF4 forward mismatch"
        if layout == "fused":  # training + adapter round trip + cached decode, on the last (dense NF4) model
            pm, core = attach_lora(m, 8, 16, "attn_shared")

            class TokStub:
                pad, endid, stop = 0, 3, {3}
                ids = staticmethod(lambda s: [2 + (ord(c) % 500) for c in s])
            A = argparse.Namespace(lr=5e-3, anchor_n=2, anchor_len=24, anchor_w=1.0)
            tr = Trainer(A, pm, core, TokStub(), ["cpu"]); tr.pool = ["general text window number %d for the anchor test, long enough." % i for i in range(20)]
            b = [dict(p=[5, 6, 7, 8, 9] * 3, y=[11, 12, 13, 14, 3]), dict(p=[20, 21, 22] * 4, y=[30, 31, 3])]
            pm.train(); L = []
            for i in range(6):
                l, an, _ = tr.step(b, 5e-3, random.Random(i), i % 3 == 2, 1); L.append(round(l, 4))
            log(f"selftest train losses {L} (anchor every 3rd step)"); assert L[-1] < L[0], "loss did not go down"
            pm.eval(); core.gradient_checkpointing_disable()
            sd_dir = tempfile.mkdtemp(prefix="q4lora_"); pm.save_pretrained(sd_dir)
            with torch.no_grad():
                o1 = core(input_ids=x).logits.float()
                with pm.disable_adapter():
                    o0 = core(input_ids=x).logits.float()
            from peft import PeftModel
            m2, _, _ = load_model(d, ["cpu"], None, True, a.experts_impl, cfg_kw=kw, chunk=3)
            core2 = PeftModel.from_pretrained(m2, sd_dir).base_model.model.eval()
            with torch.no_grad():
                o2 = core2(input_ids=x).logits.float()
            results["adapter"] = dict(lora_changes_logits=round((o1 - o0).abs().max().item(), 4), reload_max_diff=round((o2 - o1).abs().max().item(), 6),
                                      files=sorted(os.listdir(sd_dir)), train_losses=L)
            log(f"selftest adapter: {results['adapter']}"); assert results["adapter"]["reload_max_diff"] < 1e-3
            base_again = pm.unload(); pm3, core3 = attach_lora(base_again, 8, 16, "attn_shared"); pm3.eval(); core3.gradient_checkpointing_disable()
            with torch.no_grad():
                o3 = core3(input_ids=x).logits.float()
            results["unload_reattach_vs_base"] = round((o3 - o0).abs().max().item(), 6)  # fresh LoRA (B=0) on the unloaded base == base
            log(f"selftest unload+reattach max diff vs base: {results['unload_reattach_vs_base']}"); assert results["unload_reattach_vs_base"] < 1e-3
            # cached greedy decode == uncached argmax decode
            class TokStop:
                stop = {9999}
            seq = x[0, :20].tolist(); g = greedy(core2, TokStop(), torch.device("cpu"), None, seq, 8); full = list(seq)
            with torch.no_grad():
                for _ in range(8):
                    full.append(int(core2(input_ids=torch.tensor([full])).logits[0, -1].argmax()))
            pc, _ = prefill(core2, seq[:12], torch.device("cpu")); g2 = greedy(core2, TokStop(), torch.device("cpu"), pc, seq[12:], 8)
            pc3, _ = prefill(core2, seq[:12], torch.device("cpu"), chunk=5); g3 = greedy(core2, TokStop(), torch.device("cpu"), pc3, seq[12:], 8)
            results["decode"] = dict(cached=g, uncached=full[20:], prefix_cache=g2, chunked_prefix=g3, same=g == full[20:] == g2 == g3)
            log(f"selftest decode: {results['decode']}")
            # batched ragged decoding + batched loglik on a shared prefix cache == one-by-one
            class TokB:
                stop, pad = {9999}, 0
            cpu = torch.device("cpu"); sfx = [x[1, 3:9].tolist(), x[0, 5:16].tolist(), x[1, 20:27].tolist(), [7, 8]]
            rg = ragged(core2, TokB(), cpu, pc, sfx, max_new=6, bs=3); one = [greedy(core2, TokB(), cpu, pc, s, 6) for s in sfx]
            gl = [x[0, 30:34].tolist(), x[1, 30:33].tolist(), [5, 6, 7], [9]]
            llb = loglik(core2, TokB(), cpu, pc, sfx, gl, bs=3); ll1 = loglik(core2, TokB(), cpu, pc, sfx, gl, bs=1)
            # time-chunked variants (tiny token budget -> chunks of 16 > these lengths; force with budget 1 -> ch=16 min) on long prompts, no prefix
            lsf = [x[0, :36].tolist(), x[1, :33].tolist(), x[0, 2:30].tolist()]; lgl = [x[1, 36:40].tolist(), [5, 6], [9, 3, 4]]
            rgc = ragged(core2, TokB(), cpu, None, lsf, max_new=6, bs=3, tok_budget=1); rgf = ragged(core2, TokB(), cpu, None, lsf, max_new=6, bs=3)
            llc = loglik(core2, TokB(), cpu, None, lsf, lgl, bs=3, tok_budget=1); llf = loglik(core2, TokB(), cpu, None, lsf, lgl, bs=1)
            results["batched"] = dict(ragged_eq_single=rg == one, loglik_max_diff=round(max(abs(p - q) for p, q in zip(llb, ll1)), 5),
                                      ragged_chunked_eq=rgc == rgf, loglik_chunked_max_diff=round(max(abs(p - q) for p, q in zip(llc, llf)), 5))
            log(f"selftest batched: {results['batched']}")
            assert rg == one and rgc == rgf and results["batched"]["loglik_max_diff"] < 0.05 and results["batched"]["loglik_chunked_max_diff"] < 0.05
    out = os.path.join(HERE, "memwork", "strategy", "q4_selftest.json")
    json.dump(results, open(out, "w"), indent=1, default=str); log("selftest done ->", out)


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inspect", "selftest", "train", "eval"])
    ap.add_argument("--model", default=MODEL); ap.add_argument("--out", default="~/eag_runs/q4lora"); ap.add_argument("--tag", default="run")
    ap.add_argument("--data", help="train: JSONL {prompt|q, answer|a, [org]}"); ap.add_argument("--questions", help="eval: JSONL {q, org, [a]}")
    ap.add_argument("--eval_q", default="", help="train: evaluate these questions after training"); ap.add_argument("--eval_modes", default="none,docs")
    ap.add_argument("--adapter", default=""); ap.add_argument("--max_new", type=int, default=64)
    ap.add_argument("--r", type=int, default=16); ap.add_argument("--alpha", type=int, default=0); ap.add_argument("--targets", default="attn_shared", choices=list(TARGETS))
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=3); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--anchor_every", type=int, default=5, help="0 = no KL anchor"); ap.add_argument("--anchor_w", type=float, default=1.0)
    ap.add_argument("--anchor_n", type=int, default=4); ap.add_argument("--anchor_len", type=int, default=128)
    ap.add_argument("--split", type=int, default=0, help="first layer on cuda:1 (default n_layers/2)"); ap.add_argument("--one_gpu", action="store_true")
    ap.add_argument("--dense_bf16", action="store_true", help="keep attention/shared-expert linears in bf16 (default NF4)")
    ap.add_argument("--experts_impl", default="grouped", choices=["grouped", "loop"])
    ap.add_argument("--offload_experts", action="store_true", help="one-GPU mode: routed NF4 experts in pinned host RAM, streamed per layer")
    ap.add_argument("--resident_layers", type=int, default=0, help="with --offload_experts: keep this many layers' experts on the GPU")
    ap.add_argument("--gc_reentrant", action="store_true", help="reentrant gradient checkpointing (+ enable_input_require_grads)")
    ap.add_argument("--no_pad_mask", action="store_true", help="train: no attention mask for right-padded batches (exact for real tokens)")
    ap.add_argument("--pack", type=int, default=0, help="train: pack items into rows of <= this many tokens (segment-isolated), 0 = padded. "
                    "Default back to 0 at 15:45 12-10: the per-segment isolation loop makes packing 2.1x slower on 2 GPUs (m7) and "
                    "pack >= 4096 OOMs on 2 GPUs; 2-GPU default = --mb 8 --anchor_cache 32 (unpacked)")
    ap.add_argument("--pack_iso", default="loop", choices=["loop", "batch", "fast"],
                    help="segment isolation: loop (adopted) | batch (DeltaNet padded, one call) | fast (no loop: conv mask + DeltaNet gate reset + stable QSA top-k)")
    ap.add_argument("--no_pack_isolate", action="store_true", help="packed rows WITHOUT per-segment DeltaNet/QSA (old 12-10 morning behaviour)")
    ap.add_argument("--anchor_cache", type=int, default=32, help="train: precompute base top-64 log-probs for this many fixed anchor windows "
                    "(default 32 since 12-10; 0 = live base pass)")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--force", action="store_true", help="start although GPUs show other jobs")
    ap.add_argument("--preflight", type=int, default=0, help="train: first run this many steps on the longest items in a child process (preflight.py), "
                    "abort if any card > 14.5 GiB (nvidia-smi) or it fails")
    ap.add_argument("--preflight_stage", default="", help="train: with --preflight, also run preflight.py static checks of this stage")
    ap.add_argument("--save_epochs", action="store_true", help="train: also save the adapter at each epoch end (lora_ep<k>), exploratory")
    ap.add_argument("--preflight_mb_fallback", type=int, default=0, help="train: if the preflight fails, retry it with this --mb (same --bs) and train with it if it passes")
    ap.add_argument("--preflight_log", default="", help="train: also append preflight / fallback decisions to this log (e.g. p5/p5.log)")
    a = ap.parse_args(); a.split = a.split or None
    dict(inspect=inspect_model, selftest=selftest, train=train, eval=evaluate)[a.cmd](a)


if __name__ == "__main__":
    main()
