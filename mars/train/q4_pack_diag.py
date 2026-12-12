"""Packing diagnosis per layer (12-10).  Real model, one GPU (offload ok).  For n items:
  U  = each item alone, normal path (no position_ids / cu_seqlens)            reference
  R  = U again                                                                 run-to-run noise
  S  = each item alone through the varlen path (fwd_packed([q]))              kernel-path difference, no neighbours
  P  = all items packed in one row                                             packing
Per decoder layer output: relative max diff of each item's slice vs U.  First layer where P (or S) exceeds the noise
(R) by 10x is reported with its layer type.  Run with --fix_conv to make the Gated-DeltaNet short conv honour seq_idx
(the torch fallback causal_conv1d_fn swallows seq_idx in **kwargs and convolves across segment boundaries).
  python q4_pack_diag.py [--fix_conv] [--n 6] [--offload_experts --resident_layers 12]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, json, os, sys
import torch
import torch.nn.functional as F
pass  # MARS: code dirs are put on sys.path by _paths
import q4_lora as Q


def fix_conv():
    """module-level causal_conv1d_fn of qwen4_moe/qwen4_exp: with seq_idx -> segment-masked conv"""
    import importlib
    n = 0
    for name in ("transformers.models.qwen4_moe.modeling_qwen4_moe", "transformers.models.qwen4_exp.modeling_qwen4_exp"):
        try:
            M = importlib.import_module(name)
        except ImportError:
            continue
        orig = M.causal_conv1d_fn

        def conv(hidden_states, weight, bias=None, activation=None, dilation=1, _orig=orig, **kw):
            si = kw.get("seq_idx")
            if si is None:
                return _orig(hidden_states, weight, bias, activation=activation, dilation=dilation, **kw)
            y = Q.masked_dilated_conv(hidden_states.to(weight.dtype), weight, dilation, si.to(hidden_states.device), activation=None)
            if bias is not None:
                y = y + bias.view(1, -1, 1)
            if activation in ("silu", "swish"):
                y = F.silu(y)
            return y.to(hidden_states.dtype)
        M.causal_conv1d_fn = conv; n += 1
    return n


HITS = {"dn": 0, "qsa": 0}
PACK_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "seq_idx", "position_ids")


def _segments(kw, T):
    cu = kw.get("cu_seq_lens_q")
    if cu is None:
        return None
    b = [int(x) for x in cu.tolist()]
    return list(zip(b[:-1], b[1:])) if b[-1] == T and len(b) > 2 else None


def split_linear_attn():
    """Gated DeltaNet (conv + chunk rule): run each packed segment on its own (no cache, batch 1), concatenate"""
    import transformers.models.qwen4_moe.modeling_qwen4_moe as M
    cls = M.Qwen4MoeTextGatedDeltaNet
    if getattr(cls, "_q4_split", False):
        return
    orig = cls.forward

    def forward(self, hidden_states, cache=None, attention_mask=None, **kw):
        seg = _segments(kw, hidden_states.shape[1]) if cache is None and hidden_states.shape[0] == 1 else None
        if seg is None:
            return orig(self, hidden_states, cache=cache, attention_mask=attention_mask, **kw)
        rest = {k: v for k, v in kw.items() if k not in PACK_KEYS}; HITS['dn'] += 1
        return torch.cat([orig(self, hidden_states[:, s:e], cache=None, attention_mask=None, **rest) for s, e in seg], 1)
    cls.forward = forward; cls._q4_split = True


def split_qsa():
    """QSA attention (indexer + sparse attention): per segment with its own RoPE slice and the unpacked mask (0..n)"""
    import transformers.models.qwen4_moe.modeling_qwen4_moe as M
    cls = M.Qwen4MoeTextAttention
    if getattr(cls, "_q4_split", False):
        return
    orig = cls.forward

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kw):
        seg = _segments(kw, hidden_states.shape[1]) if cache is None and hidden_states.shape[0] == 1 else None
        if seg is None:
            return orig(self, hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kw)
        rest = {k: v for k, v in kw.items() if k not in PACK_KEYS}; cos, sin = position_embeddings; outs = []; HITS['qsa'] += 1
        for s, e in seg:
            m = torch.arange(e - s + 1, device=hidden_states.device)[None]  # = create_compression_mask(attention_mask=None), no cache
            o, _ = orig(self, hidden_states[:, s:e], (cos[..., s:e, :], sin[..., s:e, :]), attention_mask=m, cache=None, **rest)
            outs.append(o)
        return torch.cat(outs, 1), None
    cls.forward = forward; cls._q4_split = True


@torch.no_grad()
def loss_only(a, model, tok, tr, items, seqs, d0):
    """U alone | R repeat | S varlen single | D padded row 2 (masked) | P packed rows of <= 2048 tokens | P2 packed in a
    different order (reversed) -> per-item |loss - U|; distributions (mean, median, p90) to compare P against the D/S floor"""
    def il(h, it):
        n = len(it["p"]); yy = torch.tensor(it["y"], device=h.device)
        return F.cross_entropy(model.lm_head(h[n - 1:n - 1 + len(yy)].to(torch.bfloat16)).float(), yy).item()
    lh = lambda x: getattr(x, "last_hidden_state", x)
    N = len(seqs); out = {k: [None] * N for k in "URSDPQ"}
    for k, (q, it) in enumerate(zip(seqs, items)):
        out["U"][k] = il(lh(model.model(input_ids=torch.tensor([q], device=d0)))[0].float(), it)
        out["R"][k] = il(lh(model.model(input_ids=torch.tensor([q], device=d0)))[0].float(), it)
        out["S"][k] = il(tr.fwd_packed([q])[0].float(), it)
        o = seqs[(k + 1) % N]; T = max(len(o), len(q))
        x = torch.tensor([o + [tok.pad] * (T - len(o)), q + [tok.pad] * (T - len(q))], device=d0)
        mk = torch.tensor([[1] * len(o) + [0] * (T - len(o)), [1] * len(q) + [0] * (T - len(q))], device=d0)
        out["D"][k] = il(lh(model.model(input_ids=x, attention_mask=mk))[1, :len(q)].float(), it)
    for key, order in (("P", list(range(N))), ("Q", list(range(N))[::-1])):
        for row in Q.pack_rows([seqs[i] for i in order], 2048):
            idx = [order[j] for j in row]; h = tr.fwd_packed([seqs[i] for i in idx])[0].float(); off = 0
            for i in idx:
                out[key][i] = il(h[off:off + len(seqs[i])], items[i]); off += len(seqs[i])
    st = {}
    for key in "RSDPQ":
        d = sorted(abs(out[key][i] - out["U"][i]) for i in range(N))
        st[key] = dict(mean=round(sum(d) / N, 4), median=round(d[N // 2], 4), p90=round(d[int(0.9 * N)], 4), max=round(d[-1], 4))
    st["P_minus_D_mean"] = round(st["P"]["mean"] - st["D"]["mean"], 4)
    st["mean_loss"] = {k: round(sum(out[k]) / N, 4) for k in "URSDPQ"}  # bias check: is packed systematically worse?
    res = dict(n=N, split=a.split, fix_conv=a.fix_conv, split_hits=dict(HITS), stats=st, per_item=out)
    print(json.dumps(st), flush=True)
    fn = _paths.xp(f"~/eag_runs/q4lora/pack_lossdist{'_split-' + a.split.replace(',', '-') if a.split else ''}{a.tag}.json"); json.dump(res, open(fn, "w"), indent=1); print("->", fn)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fix_conv", action="store_true"); ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--offload_experts", action="store_true"); ap.add_argument("--resident_layers", type=int, default=12)
    ap.add_argument("--data", default="memwork/selfstudy_qwen4/verified/selfstudy_s000.jsonl"); ap.add_argument("--tag", default="")
    ap.add_argument("--split", default="", help="dn | dn,qsa : run these modules per packed segment")
    ap.add_argument("--loss_only", action="store_true", help="per-item answer loss only (many items): |diff| vs unpacked for R,S,D,P,P2")
    ap.add_argument("--pack_iso", default="", choices=["", "fast"], help="fast = q4_lora --pack_iso fast (conv mask + gate reset + stable top-k)")
    a = ap.parse_args()
    if a.pack_iso:
        Q.PACK_ISO["mode"] = a.pack_iso; Q.patch_pack_isolation()
    nfix = fix_conv() if a.fix_conv else 0
    if "dn" in a.split.split(","):
        split_linear_attn()
    if "qsa" in a.split.split(","):
        split_qsa()
    devs = Q.setup_devices(argparse.Namespace(one_gpu=True, force=False)); d0 = torch.device(devs[0])
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, False, offload=a.offload_experts, resident=a.resident_layers)
    Q.patch_ple_packing(model); tok = Q.Tok(Q.MODEL); items = Q.read_items(a.data)[:a.n]
    seqs = []
    for it in items:
        it["p"] = tok.prompt(it["q"], raw=it["raw"]); y = tok.ids(it["a"]); it["y"] = y[:Q.MAXA] + ([tok.endid] if len(y) < Q.MAXA else [])
        seqs.append(it["p"] + it["y"])
    tr = Q.Trainer.__new__(Q.Trainer); tr.a, tr.core, tr.tok, tr.d0, tr.dl = argparse.Namespace(pack=4096, no_pad_mask=False), model, tok, d0, d0
    if a.loss_only:
        return loss_only(a, model, tok, tr, items, seqs, d0)
    outs = []

    def hook(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        outs.append(o.detach().float().cpu())
    hs = [L.register_forward_hook(hook) for L in model.model.layers]
    L0 = model.model.layers[0]  # sublayers of layer 0 (appended after the 40 layer outputs, in call order)
    sub = [m for m in (getattr(L0, "linear_attn", None), getattr(L0, "self_attn", None), L0.mlp) if m is not None]
    hs += [m.register_forward_hook(hook) for m in sub]
    types = list(cfg.layer_types); ple = set(i - 1 for i in (cfg.ple_layer_ids or []))
    NL = len(model.model.layers)

    def run(fn):
        outs.clear()
        with torch.no_grad():
            h = fn(); h = getattr(h, "last_hidden_state", h)
        o = list(outs); subs = o[:len(sub)]; lay = o[len(sub):]  # hooks fire on completion: layer-0 sublayers, then layers 0..L-1
        assert len(lay) == NL, (len(o), NL, len(sub))
        return dict(layers=lay, subs=subs, h=h)

    def iloss(h, it):
        n = len(it["p"]); yy = torch.tensor(it["y"], device=h.device)
        return F.cross_entropy(model.lm_head(h[n - 1:n - 1 + len(yy)].to(torch.bfloat16)).float(), yy).item()
    U, R, S, Dp = [], [], [], []
    for k, q in enumerate(seqs):
        U.append(run(lambda: model.model(input_ids=torch.tensor([q], device=d0))))
        R.append(run(lambda: model.model(input_ids=torch.tensor([q], device=d0))))
        S.append(run(lambda: tr.fwd_packed([q])))
        o = seqs[(k + 1) % len(seqs)]; T = max(len(o), len(q))  # padded2: item = row 1 of a masked right-padded batch
        x = torch.tensor([o + [tok.pad] * (T - len(o)), q + [tok.pad] * (T - len(q))], device=d0)
        mk = torch.tensor([[1] * len(o) + [0] * (T - len(o)), [1] * len(q) + [0] * (T - len(q))], device=d0)
        Dp.append(run(lambda: model.model(input_ids=x, attention_mask=mk)))
    P = run(lambda: tr.fwd_packed(seqs))
    for h in hs:
        h.remove()
    rel = lambda x, y: float((x - y).abs().max() / (y.abs().max() + 1e-6))
    mrel = lambda x, y: float((x - y).abs().mean() / (y.abs().mean() + 1e-6))
    res = dict(fix_conv=bool(a.fix_conv), split=a.split, split_hits=dict(HITS), patched_modules=nfix, lens=[len(q) for q in seqs], layer_types=types,
               ple_layers=sorted(ple), sublayers_layer0=[type(m).__name__ for m in sub], items=[])
    off = 0
    for k, (q, it) in enumerate(zip(seqs, items)):
        n = len(q); r = dict(item=k, start=off, len=n)
        views = dict(R=lambda X: X[0], S=lambda X: X[0], D=lambda X: X[1, :n], P=lambda X: X[0, off:off + n])
        src = dict(R=R[k], S=S[k], D=Dp[k], P=P)
        for kind in ("R", "S", "D", "P"):
            r[f"{kind}_maxrel"] = [round(rel(views[kind](src[kind]["layers"][li]), U[k]["layers"][li][0]), 5) for li in range(NL)]
            r[f"{kind}_meanrel"] = [round(mrel(views[kind](src[kind]["layers"][li]), U[k]["layers"][li][0]), 5) for li in range(NL)]
            r[f"{kind}_layer0_sub_meanrel"] = [round(mrel(views[kind](sv), uv[0]), 5) for sv, uv in zip(src[kind]["subs"], U[k]["subs"])]
            hh = {"R": src["R"]["h"][0], "S": src["S"]["h"][0], "D": src["D"]["h"][1, :n], "P": src["P"]["h"][0, off:off + n]}[kind]
            r[f"{kind}_loss_absdiff"] = round(abs(iloss(hh, it) - iloss(U[k]["h"][0], it)), 4)
        res["items"].append(r); off += n
        print(f"item {k} start {r['start']} len {n}: loss|diff| R {r['R_loss_absdiff']} S {r['S_loss_absdiff']} D(padded2) {r['D_loss_absdiff']} P {r['P_loss_absdiff']}"
              f" | meanrel L0 S {r['S_meanrel'][0]} D {r['D_meanrel'][0]} P {r['P_meanrel'][0]} | last S {r['S_meanrel'][-1]} D {r['D_meanrel'][-1]} P {r['P_meanrel'][-1]}"
              f" | L0 sub(attn,mlp) P {r['P_layer0_sub_meanrel']} D {r['D_layer0_sub_meanrel']}", flush=True)
    for kind in ("R", "S", "D", "P"):
        res[f"mean_loss_absdiff_{kind}"] = round(sum(r[f"{kind}_loss_absdiff"] for r in res["items"]) / len(res["items"]), 4)
    print("mean loss |diff| vs unpacked:", {k: res[f"mean_loss_absdiff_{k}"] for k in "RSDP"}, "split hits", HITS, flush=True)
    fn = _paths.xp(f"~/eag_runs/q4lora/pack_diag{'_fix' if a.fix_conv else ''}{'_split-' + a.split.replace(',', '-') if a.split else ''}{a.tag}.json"); json.dump(res, open(fn, "w"), indent=1); print("->", fn)


if __name__ == "__main__":
    main()
