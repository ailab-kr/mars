"""M1 understanding test, graded by Claude Code and Codex CLI instead of the local 35B (keeps the GPUs for experiments).
  bundle : sealed/und_open.jsonl + each arm's closed-book answers -> memwork/grade/bundle_<k>.jsonl (arms hidden: the answers of
           one question are in a per-question shuffled order; the order is kept in ~/eag_runs/mem/grade_map.json) and
           memwork/grade/audit_<k>.jsonl (question, gold answer, source text) for an independent validity check
  score  : memwork/grade/out/{claude,codex}_<k>.jsonl (+ audit_<k>.jsonl) -> accuracy per arm and grader, agreement, subsets
  python mem_grade.py bundle base rote qa elab elabfull   |   python mem_grade.py score
Only counts are printed. The bundles contain sealed questions: they are read by the graders, not by hand."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import collections, glob, json, os, random, sys
pass  # MARS: code dirs are put on sys.path by _paths
from common import docs, chunks, HERE

W = _paths.xp("~/eag_runs/mem"); G = os.path.join(HERE, "memwork", "grade"); NB = 6


def jl(fn):
    out = []
    for l in open(fn, encoding="utf-8-sig", errors="replace"):
        l = l.strip()
        if l.startswith("{"):
            try:
                out.append(json.loads(l))
            except Exception:
                pass
    return out


def bundle(tags):
    os.makedirs(os.path.join(G, "out"), exist_ok=True)
    U = jl(os.path.join(HERE, "sealed", "und_open.jsonl"))
    A = {t: {r["id"]: r["ans"] for r in jl(os.path.join(W, f"ans_{t}.jsonl"))} for t in tags}
    for t in tags:
        assert set(A[t]) == {u["id"] for u in U}, f"answers of {t} do not match the test"
    CH = {c["id"]: c["text"] for d, t in docs().items() for c in chunks(t, d)}
    rng = random.Random(23); order = {}
    fb = [open(os.path.join(G, f"bundle_{k}.jsonl"), "w", encoding="utf-8") for k in range(NB)]
    fa = [open(os.path.join(G, f"audit_{k}.jsonl"), "w", encoding="utf-8") for k in range(NB)]
    for i, u in enumerate(U):
        o = list(tags); rng.shuffle(o); order[u["id"]] = o
        fb[i % NB].write(json.dumps(dict(id=u["id"], q=u["q"], gold=u["a"], key=u["key"], answers=[A[t][u["id"]].strip()[:500] for t in o]), ensure_ascii=False) + "\n")
        src = "\n\n".join(CH[c] for c in u["chunks"] if c in CH)[:4000]
        fa[i % NB].write(json.dumps(dict(id=u["id"], q=u["q"], gold=u["a"], source=src), ensure_ascii=False) + "\n")
    [f.close() for f in fb + fa]
    json.dump(order, open(os.path.join(W, "grade_map.json"), "w"))
    print(f"bundles: {NB} files, {len(U)} questions, {len(tags)} answers each")


def score():
    order = json.load(open(os.path.join(W, "grade_map.json"))); tags = sorted({t for o in order.values() for t in o})
    V = {}
    for g in ("claude", "codex"):
        V[g] = {}
        for fn in glob.glob(os.path.join(G, "out", f"{g}_*.jsonl")):
            for r in jl(fn):
                if r.get("id") in order and isinstance(r.get("verdicts"), list) and len(r["verdicts"]) == len(order[r["id"]]):
                    V[g][r["id"]] = dict(zip(order[r["id"]], [bool(x) for x in r["verdicts"]]))
        print(f"{g}: graded {len(V[g])}/{len(order)} questions")
    aud = {}
    for fn in glob.glob(os.path.join(G, "out", "audit_*.jsonl")):
        for r in jl(fn):
            aud[r.get("id")] = r
    of = os.path.join(W, "und_overlap.json"); ov = json.load(open(of)) if os.path.exists(of) else {}
    both = [i for i in order if i in V["claude"] and i in V["codex"]]
    n = sum(len(order[i]) for i in both); agree = sum(V["claude"][i][t] == V["codex"][i][t] for i in both for t in order[i])
    print(f"grader agreement: {agree / max(1, n) * 100:.1f}% of {n} answers")
    valid = [i for i in both if aud.get(i, {}).get("valid", True)]
    nob = [i for i in valid if "base" not in tags or not (V["claude"][i]["base"] or V["codex"][i]["base"])]
    und = [i for i in nob if aud.get(i, {}).get("needs_understanding", True)]
    far = [i for i in nob if ov.get(i, 0) < 0.5]
    print(f"questions: graded by both {len(both)}, valid by audit {len(valid)} (audited {len(aud)}), and not answered by the untrained model {len(nob)}, "
          f"of those marked 'needs understanding' {len(und)}, of those not close to a training question {len(far)}")
    pc = lambda ids, f: f"{sum(f(i) for i in ids) / max(1, len(ids)) * 100:5.1f}"
    print(f"{'arm':9s} | claude codex both | valid+notbase(both) | needs-understanding(both) | far-from-training(both)")
    for t in tags:
        b = lambda i: V["claude"][i][t] and V["codex"][i][t]
        print(f"{t:9s} | {pc(both, lambda i: V['claude'][i][t])} {pc(both, lambda i: V['codex'][i][t])} {pc(both, b)} | {pc(nob, b)} | {pc(und, b)} | {pc(far, b)}")
    json.dump({g: V[g] for g in V}, open(os.path.join(W, "grade_verdicts.json"), "w"))


if __name__ == "__main__":
    bundle(sys.argv[2:]) if sys.argv[1] == "bundle" else score()
