"""Unsloth NVFP4 LoRA trainer with the same recipe as q4_lora.py train (12-12, PC2 2 GPUs).

Same as q4_lora: items/prompts (q4_lora.Tok, MAXA), shuffle order (seed|epoch), bs/mb split, token-weighted answer-only CE,
right padding without a mask, LR warmup 10 % + linear decay (floor 0.05), AdamW wd 0, clip 1.0, KL anchor every
--anchor_every steps on --anchor_cache fixed general-text windows (base top-64 log-probs, adapter off), --save_epochs.
Different: weights = NVFP4 checkpoint (kenwaylabs, W4A16 dense, packed NVFP4 experts) via Unsloth, gradient checkpointing
"unsloth".  Verified 300-step loss parity vs q4_lora (ledger R-0171, 2.4x faster).  The saved adapter is renamed to the
q4_lora key layout (base_model.model.model.layers.N...) and checked against a reference adapter's keys/shapes, so the
existing evaluators load it unchanged.

  python uns_lora.py --data train.jsonl --tag p7_P7s --out DIR --steps 3734 [--ref_adapter p7/p7_P7/lora]
"""
import os, sys, time, json, math, random, argparse, re
os.environ.setdefault("UNSLOTH_DATASET_NUM_PROC", "1")
os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TARGETS = r".*\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="~/models/qwen4/kenwaylabs-NVFP4")
    ap.add_argument("--tok_model", default="~/models/qwen4_hf/Qwen4-35B-A3B")
    ap.add_argument("--r", type=int, default=16); ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--epochs", type=float, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--anchor_every", type=int, default=5); ap.add_argument("--anchor_w", type=float, default=1.0)
    ap.add_argument("--anchor_n", type=int, default=4); ap.add_argument("--anchor_len", type=int, default=128)
    ap.add_argument("--anchor_cache", type=int, default=32)
    ap.add_argument("--save_epochs", action="store_true")
    ap.add_argument("--mem_frac", type=float, default=0.85)
    ap.add_argument("--ref_adapter", default="", help="check saved adapter keys/shapes against this one")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    X = os.path.expanduser
    import torch, torch.nn.functional as F
    for i in range(torch.cuda.device_count()):
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, i)
    import unsloth  # noqa: F401  (must precede transformers)
    from unsloth import FastModel
    import q4_lora as Q
    tok = Q.Tok(X(a.tok_model))
    items = Q.read_items(a.data)
    if a.smoke:
        items = items[:64]
    for it in items:
        it["p"] = tok.prompt(it["q"], raw=it["raw"]); y = tok.ids(it["a"]); it["y"] = y[:Q.MAXA] + ([tok.endid] if len(y) < Q.MAXA else [])
    n_steps = 20 if a.smoke else (a.steps or math.ceil(a.epochs * len(items) / a.bs))
    od = os.path.join(X(a.out), a.tag + ("_smoke" if a.smoke else "")); os.makedirs(od, exist_ok=True)
    log(f"train: {len(items)} items, {n_steps} steps x bs {a.bs} (micro {a.mb}) -> {od}")
    t0 = time.time()
    model, _ = FastModel.from_pretrained(X(a.model), max_seq_length=2048, text_only=True, load_in_4bit=True, trust_remote_code=True,
                                         device_map="auto", use_gradient_checkpointing="unsloth")
    pm = FastModel.get_peft_model(model, r=a.r, lora_alpha=a.alpha, lora_dropout=0, bias="none", target_modules=TARGETS,
                                  target_parameters=[], random_state=a.seed)
    bad = [n for n, p in pm.named_parameters() if p.requires_grad and ".mlp.experts." in n]
    assert not bad, f"routed-expert LoRA present: {bad[:2]}"
    tp = [p for p in pm.parameters() if p.requires_grad]; ntp = sum(p.numel() for p in tp)
    assert ntp < 50_000_000, ntp
    load_s = round(time.time() - t0, 1); log(f"loaded {load_s}s, LoRA r{a.r}: {ntp / 1e6:.2f}M trainable")
    d0 = next(p.device for p in pm.parameters() if p.device.type == "cuda")
    opt = torch.optim.AdamW(tp, lr=a.lr, weight_decay=0.0)

    def pad(seqs):
        T = max(map(len, seqs)); return torch.tensor([q + [tok.pad] * (T - len(q)) for q in seqs], device=d0)

    def sft(sub):
        ids = pad([it["p"] + it["y"] for it in sub]); lab = torch.full_like(ids, -100)
        for r_, it in enumerate(sub):
            n = len(it["p"]); lab[r_, n:n + len(it["y"])] = torch.tensor(it["y"], device=d0)
        return pm(input_ids=ids, labels=lab).loss, sum(len(it["y"]) for it in sub)

    # KL anchor: fixed windows, base top-64 log-probs (adapter off) precomputed like q4_lora build_anchor_cache
    acache = []
    if a.anchor_every > 0 and a.anchor_cache:
        import pandas as pd
        pool = pd.read_parquet(Q.GENERAL)["text"].astype(str).tolist(); r0 = random.Random(12345); W = []
        while len(W) < a.anchor_cache:
            w = tok.ids(r0.choice(pool)); o = r0.randrange(max(1, len(w) - a.anchor_len + 1)); w = w[o:o + a.anchor_len]
            if len(w) >= min(32, a.anchor_len):
                W.append(w)
        tc = time.time(); pm.eval()
        with torch.no_grad(), pm.disable_adapter():
            for i in range(0, len(W), 8):
                ws = W[i:i + 8]; lg = pm(input_ids=pad(ws)).logits
                for r_, w in enumerate(ws):
                    v, ix = lg[r_, :len(w)].float().log_softmax(-1).topk(64, -1); acache.append((w, v.cpu(), ix.cpu()))
                del lg
        pm.train(); log(f"anchor cache: {len(acache)} windows x top-64 base log-probs in {time.time() - tc:.0f}s")

    def anchor(rr):
        pick = [acache[rr.randrange(len(acache))] for _ in range(a.anchor_n)]
        lg = pm(input_ids=pad([w for w, _, _ in pick])).logits; tot, n = 0.0, 0
        for r_, (w, v, ix) in enumerate(pick):
            lq = lg[r_, :len(w)].float().log_softmax(-1).gather(1, ix.to(lg.device)); v = v.to(lg.device)
            tot = tot + (v.exp() * (v - lq)).sum(); n += len(w)
        return tot / n

    # preflight: worst batch (16 longest items) forward+backward, no optimizer step
    L = sorted(items, key=lambda it: -(len(it["p"]) + len(it["y"])))[:a.bs]
    for i in range(0, len(L), a.mb):
        l, _ = sft(L[i:i + a.mb]); l.backward()
    if acache:
        anchor(random.Random(0)).backward()
    pm.zero_grad(set_to_none=True); torch.cuda.synchronize()
    pf = {i: round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}
    log(f"preflight worst batch (max {len(L[0]['p']) + len(L[0]['y'])} tok) peak {pf}")
    assert max(pf.values()) < 15.0, f"preflight over 15.0 GiB: {pf}"

    torch.manual_seed(a.seed); rr = random.Random(f"anchor|{a.seed}"); order, ep, hist = [], 0, []
    for g in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(g)
    t1 = time.time()
    for step in range(n_steps):
        if len(order) < a.bs:
            if a.save_epochs and ep > 0:
                save(pm, os.path.join(od, f"lora_ep{ep}"), a.ref_adapter); log(f"saved epoch checkpoint lora_ep{ep} before step {step + 1}")
            nx = list(range(len(items))); random.Random(f"{a.seed}|{ep}").shuffle(nx); order += nx; ep += 1
        b = [items[i] for i in order[:a.bs]]; order = order[a.bs:]
        lr = a.lr * min(1, (step + 1) / max(1, int(0.1 * n_steps))) * max(0.05, 1 - step / n_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        ts = time.time(); tot, ntok, an = 0.0, 0, None
        for i in range(0, len(b), a.mb):
            sub = b[i:i + a.mb]; l, n = sft(sub); (l * len(sub) / len(b)).backward(); tot += l.item() * len(sub) / len(b); ntok += n
        if acache and step % a.anchor_every == a.anchor_every - 1:
            l = anchor(rr); (a.anchor_w * l).backward(); an = l.item()
        torch.nn.utils.clip_grad_norm_(tp, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        hist.append(dict(step=step + 1, loss=round(tot, 4), anchor=an and round(an, 4), s=round(time.time() - ts, 2), ans_tok=ntok,
                         tok=sum(len(it["p"]) + len(it["y"]) for it in b)))
        if a.smoke or (step + 1) % 10 == 0 or step == n_steps - 1:
            pk = {i: round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())}
            log(f"step {step + 1}/{n_steps} ep {ep} loss {tot:.4f}" + (f" anchor {an:.4f}" if an is not None else "") +
                f" {hist[-1]['s']}s/step t={time.time() - t1:.0f}s peak {pk}")
        if not math.isfinite(tot):
            log("non-finite loss -> stop"); sys.exit(2)
    train_s = round(time.time() - t1); save(pm, os.path.join(od, "lora"), a.ref_adapter)
    res = dict(tag=a.tag, trainer="unsloth-nvfp4", items=len(items), steps=n_steps, train_s=train_s, s_per_step=round(train_s / n_steps, 2),
               trainable=ntp, load_s=load_s, preflight_peak_gib=pf,
               peak_gib={i: round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())},
               hist=hist, args=vars(a))
    json.dump(res, open(os.path.join(od, "run.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"saved {od}/lora  train {train_s}s")


def save(pm, path, ref):
    """save, then rename keys to the q4_lora layout and check against a reference adapter (keys + shapes)"""
    from safetensors.torch import load_file, save_file
    pm.save_pretrained(path)
    fn = os.path.join(path, "adapter_model.safetensors"); sd = load_file(fn)
    out = {re.sub(r"\.model\.language_model\.layers\.", ".model.layers.", k): v.contiguous() for k, v in sd.items()}
    save_file(out, fn, metadata={"format": "pt"})
    if ref:
        rs = load_file(os.path.join(os.path.expanduser(ref), "adapter_model.safetensors"))
        miss = sorted(set(rs) ^ set(out)); bad = [k for k in rs if k in out and tuple(rs[k].shape) != tuple(out[k].shape)]
        assert not miss and not bad, f"adapter layout differs from {ref}: keys {miss[:4]} shapes {bad[:4]}"
    log(f"adapter saved {path}: {len(out)} tensors" + (" (layout = reference)" if ref else ""))


if __name__ == "__main__":
    main()
