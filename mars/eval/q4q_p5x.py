"""P5 operations amendment (memwork/strategy/p5_plan.md section 8, registered 12-11 05:xx before any L1c result exists).
Applies from L1c onward; the L1f2 main-arm evaluation and verdict are NOT changed (q4q_p5eval.py keeps its L1f2 path).
  python q4q_p5x.py make-subsets   -> ~/eag_runs/q4lora/p5/eval_subsets/
       rag_subset_L1c.json   fixed stratified 1/3 of the 2,340 rows (strata = org x question type, so every doc pair and type is in it)
       epoch_subset_300.json fixed stratified 300 rows (same strata)          vcheck_200.json  fixed stratified 200 rows (vLLM LoRA check)
       largest-remainder allocation per stratum, then a seeded shuffle inside each stratum; ids = row index + sha1(q)[:12]
  l1c_run(a)      q4q_p5eval.py b-run --arms L1c (the chain's L1c eval call) lands here:
       1. L1c no-RAG on all rows, same code path as q4q_p4eval.run -> eval/res_L1c.json (input of the pre-registered verdict)
       2. gate: B-C1(L1c vs B0g) pass -> L1c_RAG on the rag subset only (passages = P4 B2's top-3, rag_top3.json) -> eval/subset/
          fail -> RAG arm not run (eval/subset/rag_gate.json says why)
       3. EXPLORATORY: every epoch checkpoint lora_ep<k> + the final adapter, no RAG, 300-row subset + unrelated loss -> eval/epochs/
  extra_scores(S, R) q4q_p5eval.py b-score adds S["L1c_C1_C4"] and S["L1c_epochs_exploratory"] when L1c results exist.
Steps 2 and 3 never touch res_L1c.json; a crash there is logged and the chain still sees the main result."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import hashlib, json, os, random, sys, time, traceback

HERE = _paths.ROOT
import q4q_p4eval as PE

Q = _paths.xp("~/eag_runs/q4lora"); P5 = os.path.join(Q, "p5"); P4E = os.path.join(Q, "p4", "eval")
SUB = os.path.join(P5, "eval_subsets"); OUT_B = os.path.join(P5, "eval")
SPECS = dict(rag_subset_L1c=("third", "p5-rag-subset-2026-12-11"), epoch_subset_300=(300, "p5-epoch-subset-2026-12-11"), vcheck_200=(200, "p5-vcheck-2026-12-11"))
qh = lambda q: hashlib.sha1(q.encode("utf-8")).hexdigest()[:12]


def stratified(rows, total, seed):
    S = {}
    for i, r in enumerate(rows):
        S.setdefault((r["org"], r["type"]), []).append(i)
    N = len(rows); quota = {k: len(v) * total / N for k, v in S.items()}; take = {k: int(q) for k, q in quota.items()}
    for k in sorted(S, key=lambda k: (-(quota[k] - take[k]), k))[:total - sum(take.values())]:
        take[k] += 1
    out = []
    for k in sorted(S):
        idx = list(S[k]); random.Random(f"{seed}|{k[0]}|{k[1]}").shuffle(idx); out += idx[:take[k]]
    return sorted(out)


def make_subsets(force=False):
    rows = PE.rows_all(); os.makedirs(SUB, exist_ok=True); res = {}
    for name, (size, seed) in SPECS.items():
        fn = os.path.join(SUB, name + ".json")
        if os.path.exists(fn) and not force:
            res[name] = fn; continue
        total = round(len(rows) / 3) if size == "third" else size
        if name == "vcheck_200":  # only rows with key facts carry a kf score (kf_hit None otherwise) -> all 200 rows count
            import q4_spec as SP
            pool = [i for i, r in enumerate(rows) if SP.keyfacts(r["a"])]; idx = [pool[j] for j in stratified([rows[i] for i in pool], total, seed)]
        else:
            idx = stratified(rows, total, seed)
        json.dump(dict(name=name, created=time.strftime("%F %T"), n_rows_all=len(rows), n=len(idx), seed=seed,
                       rule="strata = (org, type); largest-remainder allocation of n over strata; random.Random(f'{seed}|{org}|{type}').shuffle inside each stratum",
                       ids=[dict(i=i, set=rows[i]["set"], org=rows[i]["org"], type=rows[i]["type"], qh=qh(rows[i]["q"])) for i in idx]),
                  open(fn, "w"), indent=0)
        res[name] = fn
    for name, fn in res.items():
        d = json.load(open(fn)); print(f"{name}: {d['n']} of {d['n_rows_all']} rows, orgs {len({x['org'] for x in d['ids']})}, types {len({x['type'] for x in d['ids']})}, sha256 {hashlib.sha256(open(fn, 'rb').read()).hexdigest()[:16]}")
    return res


def load_subset(name, rows=None):
    d = json.load(open(os.path.join(SUB, name + ".json")))
    if rows is not None:
        for x in d["ids"]:
            r = rows[x["i"]]
            assert (r["org"], r["type"], qh(r["q"])) == (x["org"], x["type"], x["qh"]), f"{name}: row {x['i']} does not match the saved id"
    return [x["i"] for x in d["ids"]]


# ---------------------------------------------------------------- scoring helpers (rows = result rows aligned with rows_all, or a subset)
def metrics(rows):
    return [dict(org=x["org"], type=x["type"], **PE.row_metrics(x)) for x in rows]


def spec(MA, MB, m="kf", keep=None):
    """trained-minus-control specific gain of arm A over arm B (15 pairs, t95), rows aligned; keep = set of row positions"""
    def mean(M, o):
        v = [r[m] for j, r in enumerate(M) if r["org"] == o and r[m] is not None and (keep is None or j in keep)]
        return sum(v) / len(v) if v else None
    d = []
    for t, c in PE.PAIRS:
        v = [mean(MA, t), mean(MB, t), mean(MA, c), mean(MB, c)]
        d.append(None if None in v else (v[0] - v[1]) - (v[2] - v[3]))
    return PE.tci(d)


def level(M, orgs, m="kf"):
    v = [r[m] for r in M if r["org"] in orgs and r[m] is not None]
    return sum(v) / len(v) if v else None


def b0g_res():
    for d in (OUT_B, P4E):
        f = os.path.join(d, "res_B0g.json")
        if os.path.exists(f):
            return json.load(open(f, encoding="utf-8"))
    raise SystemExit("res_B0g.json not found")


def c1_gate(res_arm, res_b0g):
    c1 = spec(metrics(res_arm["rows"]), metrics(res_b0g["rows"]))
    return c1, bool(c1["mean"] is not None and c1["mean"] >= 0.05 and c1.get("lo") is not None and c1["lo"] > 0)


# ---------------------------------------------------------------- GPU run (b-run --arms L1c)
def l1c_run(a):
    import torch
    import q4_lora as Q
    arm = "L1c"; os.makedirs(OUT_B, exist_ok=True); PE.OUT = OUT_B; rows = PE.rows_all(); tok = Q.Tok(Q.MODEL)
    fn = os.path.join(OUT_B, f"res_{arm}.json"); have_main = os.path.exists(fn) and not a.redo
    a.one_gpu = a.one_gpu or a.offload; devs = Q.setup_devices(a); d0 = torch.device(devs[0])
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, False, offload=a.offload, resident=a.resident); Q.log("loaded", st, Q.gpu_peaks())
    from peft import PeftModel
    pm = PeftModel.from_pretrained(model, _paths.xp(a.adapter)); core = pm.base_model.model; core.eval()
    if not have_main:  # 1. = q4q_p4eval.run for one none-mode arm (same evaluate / unrelated_loss / json layout)
        out = PE.evaluate(core, tok, d0, rows, PE.MODE[arm], None, a, Q, torch)
        extra = dict(arm=arm, mode=PE.MODE[arm], adapter=a.adapter or None, prompt=dict(G_HEAD=PE.G_HEAD, G_ASK=PE.G_ASK, R_HEAD=PE.R_HEAD, D_HEAD=PE.D_HEAD), peak=Q.gpu_peaks())
        if a.unrelated:
            import q4_pilot as QP
            extra["unrelated_loss"] = QP.unrelated_loss(core, tok, d0, a.unrelated)
        json.dump(dict(rows=out, **extra), open(fn + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(fn + ".tmp", fn)
        Q.log(f"saved {arm}: {len(out)} rows")
    for step, f in (("rag_gate", rag_step), ("epochs", epoch_step)):
        try:
            f(a, arm, rows, tok, d0, pm, core, Q, torch)
        except Exception:
            Q.log(f"{step} FAILED (main result unaffected):\n{traceback.format_exc()}")


def rag_step(a, arm, rows, tok, d0, pm, core, Q, torch):
    od = os.path.join(OUT_B, "subset"); os.makedirs(od, exist_ok=True); gf = os.path.join(od, "rag_gate.json")
    c1, ok = c1_gate(json.load(open(os.path.join(OUT_B, f"res_{arm}.json"), encoding="utf-8")), b0g_res())
    gate = dict(arm=arm, rule="RAG arm only if B-C1 (no-RAG, vs B0g) passes: mean >= +5p and t95 lo > 0; then on the fixed 1/3 subset",
                B_C1=c1, B_C1_pass=ok, at=time.strftime("%F %T"))
    if not ok:
        gate["rag_run"] = False; json.dump(gate, open(gf, "w"), indent=1); return Q.log(f"RAG gate: B-C1 not passed ({c1.get('mean')}, lo {c1.get('lo')}) -> {arm}_RAG not run")
    idx = load_subset("rag_subset_L1c", rows); sub = [rows[i] for i in idx]
    P = PE.MC.passages(); key = {(p["org"], p["chunk"]): j for j, p in enumerate(P)}
    assert len(key) == len(P), "passage (org, chunk) ids are not unique"
    T = json.load(open(os.path.join(P4E, "rag_top3.json"), encoding="utf-8"))  # B2's retrieval (same rows_all order) -> identical passages to B2
    assert len(T) == len(rows) and all(T[i]["q"] == rows[i]["q"] for i in idx), "rag_top3.json is not aligned with rows_all"
    top = [[key[(T[i]["org"], c)] for c in T[i]["top"]] for i in idx]
    gate["rag_run"] = True; gate["n_rows"] = len(idx); json.dump(gate, open(gf, "w"), indent=1)
    out = PE.evaluate(core, tok, d0, sub, "rag", dict(P=P, top=top), a, Q, torch)
    for x, i in zip(out, idx):
        x["i"] = i
    fn = os.path.join(od, f"res_{arm}_RAG.json")
    json.dump(dict(rows=out, arm=f"{arm}_RAG", mode="rag", subset="rag_subset_L1c", adapter=a.adapter, peak=Q.gpu_peaks()), open(fn + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(fn + ".tmp", fn); Q.log(f"saved {arm}_RAG (subset {len(out)} rows)")


def epoch_step(a, arm, rows, tok, d0, pm, core, Q, torch):
    ad = _paths.xp(a.adapter); base = os.path.dirname(ad.rstrip("/"))
    cks = sorted((int(d[7:]), os.path.join(base, d)) for d in os.listdir(base) if d.startswith("lora_ep") and d[7:].isdigit()) + [(None, ad)]
    if len(cks) == 1:
        return Q.log("epochs: no lora_ep<k> checkpoints -> skipped")
    od = os.path.join(OUT_B, "epochs"); os.makedirs(od, exist_ok=True); idx = load_subset("epoch_subset_300", rows); sub = [rows[i] for i in idx]
    import q4_pilot as QP
    for k, path in cks:
        name = f"ep{k}" if k is not None else "final"; fn = os.path.join(od, f"res_{arm}_{name}.json")
        if os.path.exists(fn):
            continue
        if k is not None:
            pm.load_adapter(path, adapter_name=name)
        pm.set_adapter(name if k is not None else "default"); core.eval(); t0 = time.time()
        out = PE.evaluate(core, tok, d0, sub, "none", None, a, Q, torch)
        for x, i in zip(out, idx):
            x["i"] = i
        ul = QP.unrelated_loss(core, tok, d0, a.unrelated) if a.unrelated else None
        json.dump(dict(rows=out, arm=f"{arm}_{name}", adapter=path, active=str(pm.active_adapter), unrelated_loss=ul, subset="epoch_subset_300", label="EXPLORATORY",
                       secs=round(time.time() - t0)), open(fn, "w", encoding="utf-8"), ensure_ascii=False)
        Q.log(f"epochs: {name} {len(out)} rows unrelated {ul} {time.time() - t0:.0f}s")
        if k is not None:
            pm.set_adapter("default"); pm.delete_adapter(name)


# ---------------------------------------------------------------- CPU scoring (called from q4q_p5eval.b_score)
def extra_scores(S, R, arm="L1c"):
    rows_b0g = R["B0g"]["rows"]; MB0 = metrics(rows_b0g); X = dict(note="registered 12-11 (p5_plan.md section 8) before any L1c result")
    X["C1"] = S["specific"].get(f"{arm}-B0g|kf"); X["C2"] = S.get("verdict_L1c", {}).get("B_C2")
    X["C3"] = S["specific"].get(f"{arm}-L1f2|kf (same engine+batch)")
    try:  # pre-declared mb fallback (section 8-1): same bs/steps, but a different micro-batch changes the per-micro-batch token weighting
        mb = {x: json.load(open(os.path.join(P5, f"p5_{x}", "run.json")))["args"]["mb"] for x in (arm, "L1f2")}
        X["micro_batch"] = mb
        if mb[arm] != mb["L1f2"]:
            X["C3_label"] = f"micro-batch differs (L1c --mb {mb[arm]} preflight fallback vs L1f2 --mb {mb['L1f2']}; same bs 16 and steps)"
    except Exception:
        pass
    gf = os.path.join(OUT_B, "subset", "rag_gate.json"); rf = os.path.join(OUT_B, "subset", f"res_{arm}_RAG.json")
    gate = json.load(open(gf)) if os.path.exists(gf) else None
    if os.path.exists(rf) and os.path.exists(os.path.join(P4E, "res_B2.json")):
        RG = json.load(open(rf, encoding="utf-8"))["rows"]; B2 = json.load(open(os.path.join(P4E, "res_B2.json"), encoding="utf-8"))["rows"]
        idx = [x["i"] for x in RG]; B2s = [B2[i] for i in idx]
        assert all(b["q"] == r["q"] for b, r in zip(B2s, RG)), "B2 rows do not match the subset ids"
        MR, MB2 = metrics(RG), metrics(B2s)
        X["C4"] = dict(spec_kf=spec(MR, MB2), n_rows=len(idx), subset="rag_subset_L1c (1/3, stratified org x type)",
                       levels={n: {g: level(M, o) for g, o in (("trained", PE.TRAINED), ("control", PE.CONTROL))} for n, M in ((f"{arm}_RAG", MR), ("B2_same_ids", MB2))})
        if "L1f_RAG" in R or os.path.exists(os.path.join(P4E, "res_L1f_RAG.json")):
            LF = json.load(open(os.path.join(P4E, "res_L1f_RAG.json"), encoding="utf-8"))["rows"]
            X["C4"]["L1f_RAG-B2_same_ids (P4, confounded: engine+batch)"] = spec(metrics([LF[i] for i in idx]), MB2)
    else:
        X["C4"] = dict(not_run=True, reason=("B-C1 not passed -> RAG arm skipped by the pre-registered gate" if gate and not gate.get("rag_run") else "no RAG subset result"), gate=gate)
    od = os.path.join(OUT_B, "epochs")
    if os.path.isdir(od):
        E = {}
        for f in sorted(os.listdir(od)):
            if f.startswith(f"res_{arm}_") and f.endswith(".json"):
                d = json.load(open(os.path.join(od, f), encoding="utf-8")); idx = [x["i"] for x in d["rows"]]
                MS, MBs = metrics(d["rows"]), [MB0[i] for i in idx]; ub = R["B0g"].get("unrelated_loss")
                E[d["arm"]] = dict(spec_kf_vs_B0g=spec(MS, MBs), kf_trained=level(MS, PE.TRAINED), kf_control=level(MS, PE.CONTROL), unrelated_loss=d.get("unrelated_loss"),
                                   unrelated_ratio_vs_B0g=None if ub is None or d.get("unrelated_loss") is None else round(d["unrelated_loss"] / ub, 4), n=len(idx))
        X_e = dict(label="EXPLORATORY (not part of the verdict; epoch-k checkpoints are mid-schedule, LR not yet decayed)", subset="epoch_subset_300", by_ckpt=E)
        S["L1c_epochs_exploratory"] = X_e
    S["L1c_C1_C4"] = X
    return S


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "make-subsets":
        make_subsets(force="--force" in sys.argv)
    else:
        print(__doc__)
