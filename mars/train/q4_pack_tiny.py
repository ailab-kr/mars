"""Exact (fp32) packing / padding isolation test on a tiny random Qwen4-MoE model (12-10).
No NF4, plain HF experts, fp32 everywhere -> numerical noise ~1e-6; any leak shows as >> 1e-4.
Paths per item (vs U = item alone, normal path):
  S = item alone via the varlen path (position_ids reset + cu_seq_lens + seq_idx)
  P = all items packed in one row (varlen path)
  D = item as row 2 of a right-padded batch with attention_mask (ordinary padded training/eval)
  Dn = same as D without attention_mask (our --no_pad_mask)
Per layer (layer types listed) the max abs diff of the item's hidden slice; final logits max abs diff.
Variants: --split dn | dn,qsa (q4_pack_diag patches)
  python q4_pack_tiny.py --device cpu|cuda [--split dn,qsa]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, json, os, sys
import torch
import torch.nn.functional as F
pass  # MARS: code dirs are put on sys.path by _paths
import q4_lora as Q
import q4_pack_diag as PD


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--split", default=""); ap.add_argument("--layers", type=int, default=8)
    a = ap.parse_args(); dev = torch.device(a.device); torch.manual_seed(0)
    if a.split in ("q4", "q4batch", "q4fast"):  # regression test of the in-trainer patch (q4_lora.patch_pack_isolation)
        Q.PACK_ISO["mode"] = {"q4": "loop", "q4batch": "batch", "q4fast": "fast"}[a.split]; Q.patch_pack_isolation()
    import transformers.models.qwen4_moe.modeling_qwen4_moe as MM
    if a.split == "topk":  # only the stable QSA top-k of --pack_iso fast (native DeltaNet / conv kernels untouched)
        ot = MM.select_topk_indices; MM.select_topk_indices = lambda s, b, deterministic=False: ot(s, b, deterministic=True)
    if a.split == "conv_topk":  # fast conv mask + stable top-k, DeltaNet native (cu_seqlens)
        og = MM.torch_chunk_gated_delta_rule; Q.PACK_ISO["mode"] = "fast"; Q._patch_pack_fast(MM); MM.torch_chunk_gated_delta_rule = og
    # implementation probe: what each kernel wrapper resolved to (closure of use_kernel_func_from_hub_with_fallback)
    import transformers.integrations.hub_kernels as HK
    for nm in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
        f0 = getattr(MM, nm); impl, seen, todo = [], set(), [getattr(type(f0), "forward", f0)]  # Func module, or a plain function after --pack_iso fast
        while todo:  # walk __wrapped__ / closures (two decorator layers) and list every function reached
            f = todo.pop()
            if id(f) in seen or not callable(f) or isinstance(f, type):
                continue
            seen.add(id(f)); impl.append(f"{getattr(f, '__module__', '?')}.{getattr(f, '__name__', '?')}")
            todo += [getattr(f, "__wrapped__", None)] + [c.cell_contents for c in (getattr(f, "__closure__", None) or ()) if hasattr(c, "cell_contents")]
        print("probe", nm, "->", impl, flush=True)
    print("probe unsupported kwargs", getattr(HK, "_PACKAGE_NOT_SUPPORTED_KWARGS", None), "devices", getattr(HK, "_PACKAGE_SUPPORTED_DEVICES", None), flush=True)
    if "dn" in a.split.split(","):
        PD.split_linear_attn()
    if "qsa" in a.split.split(","):
        PD.split_qsa()
    C, CLS, E, _, _ = Q.model_classes(Q.MODEL)
    kw = Q.tiny_cfg(Q.MODEL); kw["num_hidden_layers"] = a.layers; cfg = C(**kw); cfg._attn_implementation = "sdpa"
    m = CLS(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" not in n:
                p.normal_(0, 0.05 if p.dim() > 1 else 0.02)
    m = m.to(dev); Q.patch_ple_packing(m)
    types = list(cfg.layer_types); ple = [i - 1 for i in (cfg.ple_layer_ids or [])]
    g = torch.Generator().manual_seed(1); L = [23, 40, 17, 31, 9]
    seqs = [torch.randint(2, 512, (n,), generator=g).tolist() for n in L]; seqs[1][12] = 1  # an eos inside item 1 (PLE n-gram reset)
    outs = []
    hs = [Lr.register_forward_hook(lambda mod, i, o: outs.append((o[0] if isinstance(o, tuple) else o).detach().float().cpu())) for Lr in m.model.layers]

    def run(**kw_):
        outs.clear()
        with torch.no_grad():
            h = m.model(**kw_).last_hidden_state.float().cpu()
        return list(outs), h

    def packed(ss):
        Ls = torch.tensor([len(q) for q in ss]); x = torch.tensor([sum(ss, [])], device=dev)
        pos = torch.cat([torch.arange(n) for n in Ls.tolist()])[None].to(dev)
        cu = F.pad(Ls.cumsum(0), (1, 0)).to(torch.int32).to(dev); mx = int(Ls.max())
        si = torch.repeat_interleave(torch.arange(len(ss), dtype=torch.int32), Ls)[None].to(dev)
        return run(input_ids=x, position_ids=pos, cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=mx, max_length_k=mx, seq_idx=si, use_cache=False)
    res = dict(device=a.device, split=a.split, layer_types=types, ple_layers=ple, lens=L, items=[], errors={})
    U = [run(input_ids=torch.tensor([q], device=dev), use_cache=False) for q in seqs]
    try:
        P = packed(seqs)
    except Exception as e:
        P = None; res["errors"]["P"] = f"{type(e).__name__}: {str(e)[:200]}"
    off = 0
    for k, q in enumerate(seqs):
        n = len(q); r = dict(item=k, start=off, len=n)
        try:
            S = packed([q]); r["S"] = [round(float((S[0][li][0] - U[k][0][li][0]).abs().max()), 7) for li in range(len(types))]
        except Exception as e:
            r["S"] = f"{type(e).__name__}: {str(e)[:120]}"
        if P is not None:
            r["P"] = [round(float((P[0][li][0, off:off + n] - U[k][0][li][0]).abs().max()), 7) for li in range(len(types))]
        o = seqs[(k + 1) % len(seqs)]; T = max(len(o), n) + 3  # +3: the item is padded too
        x = torch.tensor([o + [0] * (T - len(o)), q + [0] * (T - n)], device=dev)
        mk = torch.tensor([[1] * len(o) + [0] * (T - len(o)), [1] * n + [0] * (T - n)], device=dev)
        D = run(input_ids=x, attention_mask=mk, use_cache=False); Dn = run(input_ids=x, use_cache=False)
        r["D"] = [round(float((D[0][li][1, :n] - U[k][0][li][0]).abs().max()), 7) for li in range(len(types))]
        r["Dn"] = [round(float((Dn[0][li][1, :n] - U[k][0][li][0]).abs().max()), 7) for li in range(len(types))]
        res["items"].append(r); off += n
        print(f"item {k} start {r['start']} len {n}\n  S  {r['S']}\n  P  {r.get('P')}\n  D  {r['D']}\n  Dn {r['Dn']}", flush=True)
    for h in hs:
        h.remove()
    res["split_hits"] = dict(PD.HITS); print("layer types", types, "ple", ple, "errors", res["errors"], "split hits", PD.HITS)
    fn = _paths.xp(f"~/eag_runs/q4lora/pack_tiny_{a.device}{'_split-' + a.split.replace(',', '-') if a.split else ''}.json")
    json.dump(res, open(fn, "w"), indent=1); print("->", fn)


if __name__ == "__main__":
    main()
