"""Re-score existing P4 / P5 synthetic-set outputs with grader v2 (memwork/strategy/grader_audit.md, step f).
v1 stays the pre-registered verdict; this only ADDS v2 aggregates next to it.  Reads res_<arm>.json (synthetic org questions only:
mem_cdist.test_qs; no sealed / memwork test / grade rows), writes aggregates to ~/eag_runs/q4lora/grader/rescore_<p4|p5>.{json,txt}.
  python grader_v2.py rescore-p4     python grader_v2.py rescore-p5      (CPU only)
Metrics per arm (trained / control orgs) and the same trained-minus-control specific gains as q4q_p4eval.score (15 pairs, t95):
  kf_v1        v1 key-fact hit (first 60 chars), rows with key facts only   (= the pre-registered metric, recomputed)
  v2           v2 binary pass, ALL rows                                      (new primary candidate)
  v2_kfrows    v2 binary pass on the v1 key-fact rows only                   (same rows as v1 -> isolates the matching rule)
  v2j          v2 with the LLM judge verdict on ambiguous rows, if judge results exist (grader/judge/res_judge.jsonl)"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import json, os, re, sys

HERE = _paths.ROOT
import grader_v2 as G2

GD = _paths.xp("~/eag_runs/q4lora/grader"); Q = _paths.xp("~/eag_runs/q4lora")
SRC = dict(p4=[os.path.join(Q, "p4", "eval")], p5=[os.path.join(Q, "p5", "eval"), os.path.join(Q, "p4", "eval")])


def load_judge():
    f = os.path.join(GD, "judge", "res_judge.jsonl"); J = {}
    if os.path.exists(f):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                j = json.loads(l); J[j["key"]] = j["verdict"]
    return J


def jkey(src, arm, i):
    return f"{src}|{arm}|{i}"


def metrics_for(src, arm, rows, J):
    import q4_spec as SP
    import q4q_p4eval as PE
    out = []
    for i, x in enumerate(rows):
        g = G2.grade(x["q"], x["a"], x["ans"], x.get("ev", ""), x.get("type"))
        kfrow = bool(SP.keyfacts(x["a"]))
        kf1 = SP.kf_hit(PE.strip_md(x["ans"])[:PE.CUT], x["a"])
        jv = J.get(jkey(src, arm, i)) if g["ambiguous"] else None
        v2j = (jv == "정답") if jv is not None else g["pass_"]
        out.append(dict(org=x["org"], type=x["type"], kf_v1=kf1, v2=float(g["pass_"]), v2_kfrows=float(g["pass_"]) if kfrow else None,
                        v2j=float(v2j), amb=g["ambiguous"], judged=jv is not None))
    return out


def main(cmd):
    import q4q_p4eval as PE
    which = cmd.split("-")[1]; J = load_judge(); R = {}
    for d in SRC[which]:
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            m = re.match(r"res_(.+)\.json$", f)
            if m and m.group(1) not in R:
                R[m.group(1)] = json.load(open(os.path.join(d, f), encoding="utf-8"))["rows"]
    if "B0g" not in R:
        raise SystemExit("no res_B0g.json")
    M = {arm: metrics_for(which, arm, rows, J) for arm, rows in R.items()}
    for arm in M:
        assert [(r["org"], r["type"]) for r in M[arm]] == [(r["org"], r["type"]) for r in M["B0g"]], f"row order differs: {arm}"

    def mean(arm, m, orgs, f=None):
        v = [r[m] for r in M[arm] if r["org"] in orgs and r[m] is not None and (f is None or f(r))]
        return sum(v) / len(v) if v else None

    def spec(arm, base, m, f=None):
        d = []
        for t, c in PE.PAIRS:
            v = [mean(arm, m, [t], f), mean(base, m, [t], f), mean(arm, m, [c], f), mean(base, m, [c], f)]
            d.append(None if None in v else (v[0] - v[1]) - (v[2] - v[3]))
        return PE.tci(d)
    MET = ("kf_v1", "v2", "v2_kfrows") + (("v2j",) if J else ())
    S = dict(grader=f"v{G2.VERSION}", judge_rows=len(J), levels={}, specific={}, ambiguous_rate={})
    for arm in M:
        S["levels"][arm] = {g: {m: mean(arm, m, o) for m in MET} for g, o in (("trained", PE.TRAINED), ("control", PE.CONTROL))}
        S["ambiguous_rate"][arm] = round(sum(r["amb"] for r in M[arm]) / len(M[arm]), 3)
    for arm in [a for a in M if a != "B0g"]:
        for m in MET:
            S["specific"][f"{arm}-B0g|{m}"] = spec(arm, "B0g", m)
        for ty in sorted({r["type"] for r in M[arm]}):
            S["specific"][f"{arm}-B0g|v2|type={ty}"] = spec(arm, "B0g", "v2", lambda r, ty=ty: r["type"] == ty)
    for a, b in (("L1f", "L1"), ("L1f_RAG", "B2"), ("L1_RAG", "B2"), ("L1c", "L1f2"), ("L1f2", "L1f")):
        if a in M and b in M:
            for m in MET:
                S["specific"][f"{a}-{b}|{m}"] = spec(a, b, m)
    lv = S["levels"]; V = {}
    for arm in [a for a in ("L1f", "L1f2", "L1c") if a in M]:
        for m in MET:
            c1 = S["specific"][f"{arm}-B0g|{m}"]; ok1 = c1["mean"] is not None and c1["mean"] >= 0.05 and c1["lo"] > 0
            ctrl = lv[arm]["control"][m] >= lv["B0g"]["control"][m] - 0.02
            V[f"{arm}|{m}"] = dict(C1=dict(mean=c1["mean"], lo=c1["lo"], hi=c1["hi"]), C1_pass=ok1, C2_ctrl=ctrl,
                                   C3=(lambda s: s and dict(mean=s["mean"], lo=s.get("lo"), hi=s.get("hi")))(S["specific"].get(f"{arm}-L1|{m}") if arm == "L1f" else S["specific"].get(f"{arm}-L1f2|{m}")),
                                   C4=(lambda s: s and dict(mean=s["mean"], lo=s.get("lo"), hi=s.get("hi")))(S["specific"].get(f"L1f_RAG-B2|{m}") if arm == "L1f" else None))
    S["verdict_components"] = V
    S["note"] = ("C2 here is only the grader-dependent part (control-org level >= B0g - 2p); ctrl_ll and the unrelated-text loss do not depend on the "
                 "grader and are unchanged from the pre-registered score.json")
    os.makedirs(GD, exist_ok=True)
    json.dump(S, open(os.path.join(GD, f"rescore_{which}.json"), "w"), ensure_ascii=False, indent=1)
    p = lambda v: "   -" if v is None else f"{100 * v:5.1f}"
    L = [f"== grader v{G2.VERSION} re-score ({which}); judge rows {len(J)}; levels trained/control"]
    for arm, v in lv.items():
        L.append(f"{arm:8s} " + "  ".join(f"{m} {p(v['trained'][m])}/{p(v['control'][m])}" for m in MET) + f"  amb {S['ambiguous_rate'][arm]}")
    L.append("== specific (trained - control, 15 pairs): mean [t95]")
    for k, v in S["specific"].items():
        if v and v.get("mean") is not None:
            L.append(f"{k:34s} {p(v['mean'])} [{p(v.get('lo'))}, {p(v.get('hi'))}] n={v['n']}")
    for k, v in V.items():
        L.append(f"VERDICT-COMPONENTS {k}: C1 {p(v['C1']['mean'])} [{p(v['C1']['lo'])}, {p(v['C1']['hi'])}] pass={v['C1_pass']} ctrl_ok={v['C2_ctrl']} "
                 f"C3 {p((v['C3'] or {}).get('mean'))} [{p((v['C3'] or {}).get('lo'))}, {p((v['C3'] or {}).get('hi'))}] C4 {p((v['C4'] or {}).get('mean'))} [{p((v['C4'] or {}).get('lo'))}, {p((v['C4'] or {}).get('hi'))}]")
    txt = "\n".join(L); print(txt); open(os.path.join(GD, f"rescore_{which}.txt"), "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rescore-p4")
