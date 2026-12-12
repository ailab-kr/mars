"""P5 evaluation (memwork/strategy/p5_plan.md).  Same generation code as q4q_p4eval (q4_lora loader + LoRA, greedy, 64 tokens,
thinking off, B0g prompt).
  P5B (synthetic, 15 pairs):
    python q4q_p5eval.py b-run --arms L1f2 --adapter ~/eag_runs/q4lora/p5/p5_L1f2/lora   -> ~/eag_runs/q4lora/p5/eval/res_L1f2.json
    python q4q_p5eval.py b-score                 B0g / L1f results are reused from ~/eag_runs/q4lora/p4/eval (copied, not re-run)
       verdict B-C1/B-C2 for L1f2 vs B0g; diagnostic learned-rows for L1f (train_L1f) and L1f2 (train_L1f2)
       any L1f2 - L1f comparison is labelled confounded (engine + batch)
  P5A (real documents, sealed set: read in-process only, aggregates printed; no question or answer text is written):
    python q4q_p5eval.py a-run --arms B0g_real [--adapter ...]  -> ~/eag_runs/q4lora/p5/eval_real/res_<arm>.json (ids + ok flags only)
    python q4q_p5eval.py a-score                 A-C1/A-C2 with a document-level bootstrap
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, json, os, random, re, shutil, sys

HERE = _paths.ROOT
import q4q_p4eval as PE
import mem_cdist as MC
from q4q_b0g import G_HEAD, G_ASK

P4E = _paths.xp("~/eag_runs/q4lora/p4/eval"); P5 = _paths.xp("~/eag_runs/q4lora/p5")
OUT_B = os.path.join(P5, "eval"); OUT_A = os.path.join(P5, "eval_real")
TEST_DOCS = [f"d{4 * i + 2:03d}.md" for i in range(10)]  # = lora_extract.TEST_DOCS (the 10 held-out real documents)
PE.MODE.update(L1f2="none", L1c="none", B0g_real="none", L1f_real="none", L1c_real="none")


# ---------------------------------------------------------------- P5B
def b_run(a):
    if a.arms == "L1c" and a.adapter:  # 12-11 operations amendment (p5_plan.md section 8): conditional subset RAG + exploratory epoch scores
        import q4q_p5x
        return q4q_p5x.l1c_run(a)
    PE.OUT = OUT_B; os.makedirs(OUT_B, exist_ok=True); PE.run(a)


def b_score(a):
    os.makedirs(OUT_B, exist_ok=True)
    for arm in ("B0g", "L1f"):  # reuse P4 results (same base, prompt, rows and code)
        src, dst = os.path.join(P4E, f"res_{arm}.json"), os.path.join(OUT_B, f"res_{arm}.json")
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
    R = {m.group(1): json.load(open(os.path.join(OUT_B, f), encoding="utf-8")) for f in sorted(os.listdir(OUT_B)) for m in [re.match(r"res_(.+)\.json$", f)] if m}
    M = {arm: [dict(org=x["org"], type=x["type"], q=x["q"], **PE.row_metrics(x)) for x in d["rows"]] for arm, d in R.items()}
    for arm in (M if "B0g" in M else []):  # rows must line up across arms (same rows_all order)
        assert [(r["org"], r["q"]) for r in M[arm]] == [(r["org"], r["q"]) for r in M["B0g"]], f"row order differs: {arm}"
    if "B0g" not in M or "L1f2" not in M:
        raise SystemExit(f"need res_B0g and res_L1f2 in {OUT_B}; have {sorted(M)}")
    mean = lambda arm, m, orgs, f=None: (lambda v: sum(v) / len(v) if v else None)([r[m] for r in M[arm] if r["org"] in orgs and r[m] is not None and (f is None or f(r))])

    def spec(arm, base, m, f=None):
        d = []
        for t, c in PE.PAIRS:
            v = [mean(arm, m, [t], f), mean(base, m, [t], f), mean(arm, m, [c], f), mean(base, m, [c], f)]
            d.append(None if None in v else (v[0] - v[1]) - (v[2] - v[3]))
        return PE.tci(d)
    S = dict(levels={}, specific={}, diagnostic={}, note="L1f (P4, llama.cpp data, bs 8) vs L1f2 (P5, vLLM data, adopted bs): confounded (engine + batch)")
    for arm in M:
        S["levels"][arm] = {g: {m: mean(arm, m, orgs) for m in ("kf", "kf_full", "contain", "ff_first", "ff_40", "ll", "len")} for g, orgs in (("trained", PE.TRAINED), ("control", PE.CONTROL))}
    for arm in [x for x in M if x != "B0g"]:
        for m in ("kf", "kf_full", "contain", "ff_first", "ff_40", "ll"):
            S["specific"][f"{arm}-B0g|{m}"] = spec(arm, "B0g", m)
        for ty in sorted({r["type"] for r in M[arm]}):
            S["specific"][f"{arm}-B0g|kf|type={ty}"] = spec(arm, "B0g", "kf", lambda r, ty=ty: r["type"] == ty)
    if "L1f" in M:
        S["specific"]["L1f2-L1f|kf (confounded: engine+batch)"] = spec("L1f2", "L1f", "kf")
    for arm, tf in (("L1f", os.path.join(os.path.dirname(P4E), "train_L1f.jsonl")), ("L1f2", os.path.join(P5, "train_L1f2.jsonl"))):  # primary diagnostic
        if arm in M and os.path.exists(tf):
            L = PE.learned_rows(tf); f = lambda r, L=L: (r["org"], MC.nrm(r["q"])) in L
            S["diagnostic"][f"{arm}_learned_rows"] = dict(n_trained_rows=sum(1 for r in M[arm] if r["org"] in PE.TRAINED and f(r)), spec_vs_B0g=spec(arm, "B0g", "kf", f))
    lv = S["levels"]

    def verdict(arm):
        c1 = S["specific"][f"{arm}-B0g|kf"]
        c2 = dict(ctrl_kf=lv[arm]["control"]["kf"] >= lv["B0g"]["control"]["kf"] - 0.02, ctrl_ll=lv[arm]["control"]["ll"] >= lv["B0g"]["control"]["ll"] - 0.10)
        ub, ul = R["B0g"].get("unrelated_loss"), R[arm].get("unrelated_loss"); c2["general"] = None if ub is None or ul is None else ul <= ub * 1.01
        ok1 = c1["mean"] is not None and c1["mean"] >= 0.05 and c1["lo"] > 0; ok2 = all(v is not False for v in c2.values())
        return dict(arm=arm, B_C1=c1, B_C1_pass=ok1, B_C2=c2, B_C2_pass=ok2,
                    result="PASS" if ok1 and ok2 else ("inconclusive" if c1["mean"] is not None and c1["mean"] >= 0.05 else "FAIL"))
    S["verdict"] = verdict("L1f2")
    # L1c (section 7): same primary rule; secondary = belief update on rows the floor got wrong, why/multi-hop types, no-harm (C2)
    b0miss = {(r["org"], r["q"]) for r in M["B0g"] if not r["kf"]}
    for arm in [x for x in ("L1c", "L1f2", "L1f") if x in M]:
        S["secondary"] = S.get("secondary", {})
        S["secondary"][f"{arm}|belief_update"] = spec(arm, "B0g", "kf", lambda r: (r["org"], r["q"]) in b0miss)
        for ty in sorted({r["type"] for r in M[arm]}):
            if re.search(r"why|reason|cross|multi|hop|이유", ty):
                S["secondary"][f"{arm}|type={ty}"] = spec(arm, "B0g", "kf", lambda r, ty=ty: r["type"] == ty)
    if "L1c" in M:
        S["verdict_L1c"] = verdict("L1c")
        S["specific"]["L1c-L1f2|kf (same engine+batch)"] = spec("L1c", "L1f2", "kf")
        if "L1f" in M:
            S["specific"]["L1c-L1f|kf (confounded: engine+batch)"] = spec("L1c", "L1f", "kf")
        try:  # 12-11 amendment (section 8): C1-C4 with C4 on the RAG subset ids, exploratory epoch scores
            import q4q_p5x
            q4q_p5x.extra_scores(S, R)
        except Exception as e:
            S["L1c_C1_C4"] = dict(error=repr(e))
    for x in M.values():
        for r in x:
            r.pop("q", None)
    json.dump(S, open(os.path.join(OUT_B, "score.json"), "w"), ensure_ascii=False, indent=1)
    p = lambda v: "   -" if v is None else f"{100 * v:5.1f}"
    L = [f"{arm:6s} kf {p(v['trained']['kf'])}/{p(v['control']['kf'])}  ll {v['trained']['ll']:.3f}/{v['control']['ll']:.3f}" for arm, v in S["levels"].items()]
    L += [f"{k:40s} {p(v['mean'])} [{p(v.get('lo'))}, {p(v.get('hi'))}] n={v['n']}" for k, v in S["specific"].items() if v and v.get("mean") is not None and not k.endswith("|ll")]
    L += [f"{k}: n={v['n_trained_rows']} {p(v['spec_vs_B0g']['mean'])} [{p(v['spec_vs_B0g'].get('lo'))}, {p(v['spec_vs_B0g'].get('hi'))}]" for k, v in S["diagnostic"].items() if v["spec_vs_B0g"].get("mean") is not None]
    L += [f"{k:40s} {p(v['mean'])} [{p(v.get('lo'))}, {p(v.get('hi'))}] n={v['n']}" for k, v in S.get("secondary", {}).items() if v and v.get("mean") is not None]
    for vk in ("verdict", "verdict_L1c"):
        if vk in S:
            V = S[vk]; L.append(f"VERDICT {V['arm']} " + json.dumps(dict(result=V["result"], B_C1={k: V["B_C1"].get(k) for k in ("mean", "lo", "hi")}, B_C2=V["B_C2"])))
    if "L1c_C1_C4" in S:  # 12-11 amendment (section 8)
        c4 = S["L1c_C1_C4"].get("C4") or {}
        L.append("L1c C4 (RAG subset vs B2 same ids): " + json.dumps({k: c4["spec_kf"].get(k) for k in ("mean", "lo", "hi", "n")} if "spec_kf" in c4 else c4.get("reason") or S["L1c_C1_C4"].get("error")))
        for k, v in S.get("L1c_epochs_exploratory", {}).get("by_ckpt", {}).items():
            L.append(f"EXPLORATORY {k:10s} kf spec {p(v['spec_kf_vs_B0g'].get('mean'))} unrelated x{v['unrelated_ratio_vs_B0g']} n={v['n']}")
    txt = "\n".join(L); print(txt); open(os.path.join(OUT_B, "report.txt"), "w", encoding="utf-8").write(txt)


# ---------------------------------------------------------------- P5A (sealed real-doc set, in-process)
def sealed_rows():
    from common import docs, norm
    D = docs(); out = []
    for evn in ("eval.jsonl", "eval2.jsonl"):
        EV = [r for r in (json.loads(l) for l in open(os.path.join(HERE, "sealed", evn), encoding="utf-8") if l.strip()) if r["type"] in ("fact", "exact", "cross")]
        VAR = {}
        vf = os.path.join(HERE, "sealed", "qvar_" + evn)
        if os.path.exists(vf):
            for l in open(vf, encoding="utf-8"):
                if l.strip():
                    j = json.loads(l); VAR[j["id"]] = j
        for r in EV:
            src = sorted({s.split("#")[0] for s in r.get("sources", []) if s.split("#")[0] in D})
            grp = "test" if src and all(s in TEST_DOCS for s in src) else "trained" if src and not any(s in TEST_DOCS for s in src) else "mixed"
            for form in ("orig", "kw", "vague"):
                q = r["question"] if form == "orig" else VAR.get(r["id"], {}).get(form)
                if q:
                    out.append(dict(set=evn, id=r["id"], type=r["type"], form=form, q=q, grp=grp, docs=src, must=r["must_include"], acc=r.get("accept") or []))
    return out, norm


def a_run(a):
    import torch
    import q4_lora as Q
    os.makedirs(OUT_A, exist_ok=True); rows, norm = sealed_rows(); tok = Q.Tok(Q.MODEL)
    devs = Q.setup_devices(a); d0 = torch.device(devs[0])
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, False, offload=a.offload, resident=a.resident); core = model
    if a.adapter:
        from peft import PeftModel
        core = PeftModel.from_pretrained(model, _paths.xp(a.adapter)).base_model.model
    core.eval()
    ok = lambda r, ans: all(norm(m) in norm(ans) or any(norm(v) in norm(ans) for v in (r["acc"][i] if i < len(r["acc"]) else [])) for i, m in enumerate(r["must"]))
    for arm in a.arms.split(","):
        c, _ = Q.prefill(core, tok.ids(tok.pre + G_HEAD), d0)
        prompts = [tok.ids("질문: " + r["q"] + "\n" + G_ASK + tok.post) for r in rows]
        ans = [tok.text(g) for g in Q.ragged(core, tok, d0, c, prompts, max_new=64, bs=a.bs)]
        del c; torch.cuda.empty_cache()
        out = [dict(set=r["set"], id=r["id"], type=r["type"], form=r["form"], grp=r["grp"], docs=r["docs"], ok=ok(r, x), len=len(x)) for r, x in zip(rows, ans)]
        extra = dict(arm=arm, adapter=a.adapter or None)
        if a.unrelated:
            import q4_pilot as QP
            extra["unrelated_loss"] = QP.unrelated_loss(core, tok, d0, a.unrelated)
        json.dump(dict(rows=out, **extra), open(os.path.join(OUT_A, f"res_{arm}.json"), "w"))
        n = {g: sum(1 for x in out if x["grp"] == g) for g in ("trained", "test", "mixed")}
        print(f"{arm}: rows {n}, hit trained {sum(x['ok'] for x in out if x['grp'] == 'trained') / max(1, n['trained']):.3f} test {sum(x['ok'] for x in out if x['grp'] == 'test') / max(1, n['test']):.3f}", flush=True)


def a_score(a):
    S = {}
    for arm in ("L1f_real", "L1c_real"):
        if os.path.exists(os.path.join(OUT_A, f"res_{arm}.json")):
            S[arm] = a_score1(arm)
    if "L1c_real" in S and "L1f_real" in S:
        S["L1c_real-L1f_real (same engine+batch)"] = a_score1("L1c_real", "L1f_real", verdict=False)
    json.dump(S, open(os.path.join(OUT_A, "score.json"), "w"), indent=1); print(json.dumps(S, indent=1))


def a_score1(arm, base="B0g_real", verdict=True, flt=None):
    R = {x: json.load(open(os.path.join(OUT_A, f"res_{x}.json"))) for x in (arm, base)}
    key = lambda x: (x["set"], x["id"], x["form"])
    B = {key(x): x["ok"] for x in R[base]["rows"]}
    rows = [dict(x, d=int(x["ok"]) - int(B[key(x)])) for x in R[arm]["rows"] if key(x) in B and x["grp"] != "mixed" and (flt is None or flt(x, B[key(x)]))]
    per = {}  # document -> list of (L - B) per question; a multi-source question counts for each of its documents
    for x in rows:
        for d in x["docs"]:
            per.setdefault((x["grp"], d), []).append(x["d"])
    dm = {g: [sum(v) / len(v) for (gg, _), v in per.items() if gg == g] for g in ("trained", "test")}
    mean = lambda v: sum(v) / len(v) if v else None
    est = lambda T, C: None if not T or not C else mean(T) - mean(C)
    rng = random.Random(0); bs = sorted(est([rng.choice(dm["trained"]) for _ in dm["trained"]], [rng.choice(dm["test"]) for _ in dm["test"]]) for _ in range(10000)) if dm["trained"] and dm["test"] else []
    c1 = dict(mean=est(dm["trained"], dm["test"]), lo=bs[249] if bs else None, hi=bs[9749] if bs else None, n_docs={g: len(v) for g, v in dm.items()})
    lvl = lambda x, g: mean([r["ok"] for r in R[x]["rows"] if r["grp"] == g])
    forms = {f: est(*[[mean([r["d"] for r in rows if r["form"] == f and r["grp"] == g])] if any(r["form"] == f and r["grp"] == g for r in rows) else [] for g in ("trained", "test")]) for f in ("orig", "kw", "vague")}
    ub, ul = R[base].get("unrelated_loss"), R[arm].get("unrelated_loss")
    c2 = dict(test_docs=lvl(arm, "test") >= lvl(base, "test") - 0.02, general=None if ub is None or ul is None else ul <= ub * 1.01)
    ok1 = c1["mean"] is not None and c1["mean"] >= 0.05 and c1["lo"] > 0; ok2 = all(v is not False for v in c2.values())
    S = dict(levels={x: {g: lvl(x, g) for g in ("trained", "test")} for x in R}, A_C1=c1, A_C1_pass=ok1, A_C2=c2, A_C2_pass=ok2, by_form=forms,
             result="PASS" if ok1 and ok2 else ("inconclusive" if c1["mean"] is not None and c1["mean"] >= 0.05 else "FAIL"))
    if verdict and base == "B0g_real":  # secondary (section 7): belief update on questions the floor got wrong; cross (multi-hop) questions
        S["belief_update"] = a_score1(arm, base, False, lambda x, b: not b)["A_C1"]
        S["cross_type"] = a_score1(arm, base, False, lambda x, b: x.get("type") == "cross")["A_C1"]
    return S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["b-run", "b-score", "a-run", "a-score"]); ap.add_argument("--arms", default="L1f2")
    ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--bs_docs", type=int, default=12)
    ap.add_argument("--rag_tok_budget", type=int, default=49152); ap.add_argument("--one_gpu", action="store_true"); ap.add_argument("--offload", action="store_true")
    ap.add_argument("--resident", type=int, default=12); ap.add_argument("--force", action="store_true"); ap.add_argument("--redo", action="store_true")
    ap.add_argument("--unrelated", type=int, default=200); a = ap.parse_args()
    dict(**{"b-run": b_run, "b-score": b_score, "a-run": a_run, "a-score": a_score})[a.cmd](a)


if __name__ == "__main__":
    main()
