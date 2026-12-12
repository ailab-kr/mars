"""QUALITY lane: P4 v2 evaluation + pre-registered scoring (memwork/strategy/p4_v2_design.md sections 5-6, 8-11).
Rows = mem_cdist.test_qs of all 30 synthetic orgs (questions + questions_gemini, type none dropped), greedy 64 tokens.
Pairs: trained s(2k) / control s(2k+1), k = 0..14.  Prompts (exact strings, all arms share one family; no refusal, brief):
  none : q4q_b0g.G_HEAD + "질문: " + q + "\n" + G_ASK             (= the P4 training wrapper, speed lane WRAPPER_NOTE)
  rag  : R_HEAD + top-3 passages (mem_cdist.retrieve) + "\n\n질문: " + q + "\n" + G_ASK
  docs : D_HEAD + the org's 8 documents + "\n\n질문: " + q + "\n" + G_ASK
Arms: B0g (base, none) | B1 (base, docs) | B2 (base, rag) | L1 / L1f (adapter, none) | L1f_RAG / L1_RAG (adapter, rag) | L1f2 ...
  python q4q_p4eval.py run --arms B0g,B2,B1 [--one_gpu --offload --resident 12]
  python q4q_p4eval.py run --arms L1,L1_RAG --adapter ~/eag_runs/q4lora/p4/p4_L1/lora
  python q4q_p4eval.py run --arms L1f,L1f_RAG --adapter ~/eag_runs/q4lora/p4/p4_L1f/lora
  python q4q_p4eval.py score            -> ~/eag_runs/q4lora/p4/eval/score.json + report.txt (C1-C4 verdict)
Imports q4_lora / q4_pilot / mem_cdist / q4_spec / q4q_b0g; edits none of them."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, json, os, random, re, sys, time

HERE = _paths.ROOT
import mem_cdist as MC
import q4_spec as SP
from q4q_b0g import G_HEAD, G_ASK

OUT = _paths.xp("~/eag_runs/q4lora/p4/eval")
TRAINED = [f"s{2 * k:03d}" for k in range(15)]; CONTROL = [f"s{2 * k + 1:03d}" for k in range(15)]; PAIRS = list(zip(TRAINED, CONTROL))
R_HEAD = ("아래 질문은 우리 조직의 업무에 관한 것입니다. 참고 문단이 함께 주어집니다.\n"
          "아래 문단을 참고하되, 문단에 없으면 가장 그럴듯한 추측으로 답하세요. 거절하지 마세요.\n"
          "답은 한 문장으로 짧게, 질문이 묻는 내용(숫자·시각·이름·이유 등)만 바로 말하세요.\n\n")
D_HEAD = R_HEAD.replace("참고 문단이 함께 주어집니다.", "참고 문서가 함께 주어집니다.").replace("아래 문단을 참고하되, 문단에 없으면", "아래 문서를 참고하되, 문서에 없으면")
MODE = dict(B0g="none", B1="docs", B2="rag", L1="none", L1f="none", L1f2="none", L1_RAG="rag", L1f_RAG="rag", L1f2_RAG="rag")
CUT = 60  # primary: key-fact hit on the first 60 characters of the markdown-stripped answer
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145}


def rows_all():
    rows = MC.test_qs(TRAINED + CONTROL); G = MC.gold_docs()
    for r in rows:
        r["ev"] = G.get((r["set"], r["org"], r["q"]), ([], ""))[1] if r["set"] == "gem" else ""
    return rows


# ---------------------------------------------------------------- generation (GPU)
def run(a):
    import torch
    import q4_lora as Q
    os.makedirs(OUT, exist_ok=True); rows = rows_all(); arms = a.arms.split(","); tok = Q.Tok(Q.MODEL)
    todo = [x for x in arms if a.redo or not os.path.exists(os.path.join(OUT, f"res_{x}.json"))]
    if not todo:
        return print("nothing to do")
    R = None
    if any(MODE[x] == "rag" for x in todo):  # retrieval before the 35B is loaded
        P = MC.passages(); R = dict(P=P, top=MC.retrieve(rows, P, 3))
        json.dump([dict(org=r["org"], q=r["q"], top=[P[j]["chunk"] for j in t]) for r, t in zip(rows, R["top"])], open(os.path.join(OUT, "rag_top3.json"), "w"), ensure_ascii=False)
    a.one_gpu = a.one_gpu or a.offload; devs = Q.setup_devices(a); d0 = torch.device(devs[0])
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, False, offload=a.offload, resident=a.resident); Q.log("loaded", st, Q.gpu_peaks())
    core = model
    if a.adapter:
        from peft import PeftModel
        core = PeftModel.from_pretrained(model, _paths.xp(a.adapter)).base_model.model
    core.eval()
    for arm in todo:
        out = evaluate(core, tok, d0, rows, MODE[arm], R, a, Q, torch)
        extra = dict(arm=arm, mode=MODE[arm], adapter=a.adapter or None, prompt=dict(G_HEAD=G_HEAD, G_ASK=G_ASK, R_HEAD=R_HEAD, D_HEAD=D_HEAD), peak=Q.gpu_peaks())
        if MODE[arm] == "none" and a.unrelated:
            import q4_pilot as QP
            extra["unrelated_loss"] = QP.unrelated_loss(core, tok, d0, a.unrelated)
        fn = os.path.join(OUT, f"res_{arm}.json"); json.dump(dict(rows=out, **extra), open(fn + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(fn + ".tmp", fn)
        Q.log(f"saved {arm}: {len(out)} rows")


def evaluate(core, tok, d0, rows, mode, R, a, Q, torch):
    t0 = time.time(); golds = [tok.ids(r["a"])[:64] for r in rows]; LL = [None] * len(rows); GEN = [None] * len(rows)
    sfx = lambda q: tok.ids("질문: " + q + "\n" + G_ASK + tok.post)
    groups = []
    if mode == "none":
        groups.append((tok.ids(tok.pre + G_HEAD), list(range(len(rows))), None))
    elif mode == "docs":
        for o in sorted({r["org"] for r in rows}):
            groups.append((tok.ids(tok.pre + D_HEAD + "\n\n".join(Q.docs_of(o)) + "\n\n"), [i for i, r in enumerate(rows) if r["org"] == o], None))
    else:
        P = R["P"]; groups.append((None, list(range(len(rows))), [tok.ids(tok.pre + R_HEAD + "\n\n".join(P[j]["txt"] for j in R["top"][i]) + "\n\n") for i in range(len(rows))]))
    for pre, idx, full in groups:
        if full is None:
            c, _ = Q.prefill(core, pre, d0); prompts = [sfx(rows[i]["q"]) for i in idx]; bs = a.bs if mode == "none" else a.bs_docs
        else:
            c = None; prompts = [full[i] + sfx(rows[i]["q"]) for i in idx]; bs = max(1, min(a.bs_docs, a.rag_tok_budget // max(len(p) for p in prompts)))
        for i, v in zip(idx, Q.loglik(core, tok, d0, c, prompts, [golds[i] for i in idx], bs=max(1, bs // 2))):
            LL[i] = v
        for i, g in zip(idx, Q.ragged(core, tok, d0, c, prompts, max_new=64, bs=bs)):
            GEN[i] = tok.text(g)
        del c; torch.cuda.empty_cache()
    out = []
    for r, ll, ans in zip(rows, LL, GEN):
        x = {k: r[k] for k in ("set", "org", "type", "q", "a")}; x["ev"] = r["ev"]; x["ll"] = round(ll, 4); x["ans"] = ans
        out.append(x)
    Q.log(f"eval {mode}: {len(rows)} rows {time.time() - t0:.0f}s peak {Q.gpu_peaks()}")
    return out


# ---------------------------------------------------------------- scoring (CPU)
def strip_md(t):
    return re.sub(r"\s+", " ", re.sub(r"[*#`>|]", "", t)).strip()


def row_metrics(x):
    a60 = strip_md(x["ans"])[:CUT]; a40 = strip_md(x["ans"])[:40]; fs = SP.first_sentence(x["ans"]); src = dict(a=x["a"])
    return dict(kf=SP.kf_hit(a60, x["a"]), kf_full=SP.kf_hit(x["ans"], x["a"]), contain=MC.gen_scores(a60, x["a"])["contain"],
                ff_first=MC.fact_scores(fs, src, x["ev"])["fact_f1"], ff_40=MC.fact_scores(a40, src, x["ev"])["fact_f1"], ll=x["ll"], len=len(strip_md(x["ans"])))


def tci(d):
    d = [v for v in d if v is not None]; n = len(d)
    if n < 2:
        return dict(mean=d[0] if d else None, n=n)
    m = sum(d) / n; sd = (sum((v - m) ** 2 for v in d) / (n - 1)) ** 0.5; t = T975.get(n - 1, 1.96); rng = random.Random(0)
    bs = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(10000))
    return dict(mean=round(m, 4), lo=round(m - t * sd / n ** 0.5, 4), hi=round(m + t * sd / n ** 0.5, 4), boot_lo=round(bs[249], 4), boot_hi=round(bs[9749], 4), n=n,
                per_pair=[round(v, 4) for v in d])


def score(a):
    R = {}
    for fn in sorted(os.listdir(OUT)):
        m = re.match(r"res_(.+)\.json$", fn)
        if m:
            R[m.group(1)] = json.load(open(os.path.join(OUT, fn), encoding="utf-8"))
    M = {arm: [dict(org=x["org"], type=x["type"], **row_metrics(x)) for x in d["rows"]] for arm, d in R.items()}
    learned = learned_rows(a.train_f) if a.train_f else None
    mean = lambda arm, m, orgs, f=None: SP.mean([r[m] for r in M[arm] if r["org"] in orgs and (f is None or f(r))])

    def spec(arm, base, m, f=None):
        d = []
        for t, c in PAIRS:
            vt = [mean(arm, m, [t], f), mean(base, m, [t], f)]; vc = [mean(arm, m, [c], f), mean(base, m, [c], f)]
            d.append(None if None in vt + vc else (vt[0] - vt[1]) - (vc[0] - vc[1]))
        return tci(d)

    S = dict(levels={}, specific={}, verdict={})
    for arm in M:
        S["levels"][arm] = {g: {m: mean(arm, m, orgs) for m in ("kf", "kf_full", "contain", "ff_first", "ff_40", "ll", "len")} for g, orgs in (("trained", TRAINED), ("control", CONTROL))}
    base = "B0g"
    for arm in [x for x in M if x != base]:
        for m in ("kf", "kf_full", "contain", "ff_first", "ff_40", "ll"):
            S["specific"][f"{arm}-B0g|{m}"] = spec(arm, base, m) if base in M else None
        for ty in sorted({r["type"] for r in M[arm]}):
            S["specific"][f"{arm}-B0g|kf|type={ty}"] = spec(arm, base, "kf", lambda r, ty=ty: r["type"] == ty) if base in M else None
    if "L1f" in M and "L1" in M:
        S["specific"]["L1f-L1|kf"] = spec("L1f", "L1", "kf")
    if "L1f_RAG" in M and "B2" in M:
        S["specific"]["L1f_RAG-B2|kf"] = spec("L1f_RAG", "B2", "kf")
    if "L1_RAG" in M and "B2" in M:
        S["specific"]["L1_RAG-B2|kf"] = spec("L1_RAG", "B2", "kf")
    if learned is not None and "L1f" in M:  # diagnostic only (section 8): rows whose gold key facts all occur in L1f training answers
        f = lambda r, L=learned: r.get("_learned")
        for arm in M:
            for r, x in zip(M[arm], R[arm]["rows"]):
                r["_learned"] = (x["org"], MC.nrm(x["q"])) in learned
        S["diagnostic_learned_rows"] = dict(n_trained_rows=sum(1 for r in M["L1f"] if r["_learned"]), spec=spec("L1f", "B0g", "kf", f) if "B0g" in M else None)
    if "L1f" in M and "B0g" in M:  # pre-registered verdict (section 6)
        c1 = S["specific"]["L1f-B0g|kf"]
        lv = S["levels"]; c2 = dict(ctrl_kf=lv["L1f"]["control"]["kf"] >= lv["B0g"]["control"]["kf"] - 0.02, ctrl_ll=lv["L1f"]["control"]["ll"] >= lv["B0g"]["control"]["ll"] - 0.10)
        ub, ul = R["B0g"].get("unrelated_loss"), R["L1f"].get("unrelated_loss"); c2["general"] = None if ub is None or ul is None else ul <= ub * 1.01
        ok1 = c1["mean"] is not None and c1["mean"] >= 0.05 and c1["lo"] > 0
        S["verdict"] = dict(C1=c1, C1_pass=ok1, C2=c2, C2_pass=all(v is not False for v in c2.values()),
                            result="PASS" if ok1 and all(v is not False for v in c2.values()) else ("inconclusive" if c1["mean"] is not None and c1["mean"] >= 0.05 else "FAIL"),
                            C3=S["specific"].get("L1f-L1|kf"), C4=S["specific"].get("L1f_RAG-B2|kf"))
    json.dump(S, open(os.path.join(OUT, "score.json"), "w"), ensure_ascii=False, indent=1)
    p = lambda v: "   -" if v is None else f"{100 * v:5.1f}"
    L = ["== levels trained / control (kf = key-fact hit, first 60 chars)"]
    for arm, v in S["levels"].items():
        L.append(f"{arm:9s} kf {p(v['trained']['kf'])}/{p(v['control']['kf'])}  contain {p(v['trained']['contain'])}/{p(v['control']['contain'])}  "
                 f"ff_first {p(v['trained']['ff_first'])}/{p(v['control']['ff_first'])}  ll {v['trained']['ll']:.3f}/{v['control']['ll']:.3f}  len {v['trained']['len']:.0f}/{v['control']['len']:.0f}")
    L.append("== trained-minus-control (15 pairs): mean [t95] [boot95]")
    for k, v in S["specific"].items():
        if v and v.get("mean") is not None and k.endswith("|ll"):
            L.append(f"{k:34s} {v['mean']:+.3f} nat/tok [{v.get('lo')}, {v.get('hi')}] n={v['n']}")
        elif v and v.get("mean") is not None:
            L.append(f"{k:34s} {p(v['mean'])} [{p(v.get('lo'))}, {p(v.get('hi'))}] [{p(v.get('boot_lo'))}, {p(v.get('boot_hi'))}] n={v['n']}")
    if S["verdict"]:
        L.append("VERDICT " + json.dumps({k: (v if not isinstance(v, dict) or "mean" not in v else {x: v[x] for x in ('mean', 'lo', 'hi')}) for k, v in S["verdict"].items()}, ensure_ascii=False))
    txt = "\n".join(L); print(txt); open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write(txt)


def learned_rows(train_f):
    """(org, nrm q) of evaluation rows whose gold key facts all occur in the L1f training answers of that org (counts only)"""
    ans = collections.defaultdict(str)
    for l in open(_paths.xp(train_f), encoding="utf-8"):
        if l.strip():
            j = json.loads(l); ans[j.get("org")] += " " + re.sub(r"\s+", "", str(j.get("a") or j.get("answer") or ""))
    out = set()
    for r in rows_all():
        K = SP.keyfacts(r["a"])
        if r["org"] in ans and K and all(k in ans[r["org"]] for k in K):
            out.add((r["org"], MC.nrm(r["q"])))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "score"]); ap.add_argument("--arms", default="B0g")
    ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--bs_docs", type=int, default=12)
    ap.add_argument("--rag_tok_budget", type=int, default=49152); ap.add_argument("--one_gpu", action="store_true"); ap.add_argument("--offload", action="store_true")
    ap.add_argument("--resident", type=int, default=12); ap.add_argument("--force", action="store_true"); ap.add_argument("--redo", action="store_true")
    ap.add_argument("--unrelated", type=int, default=200, help="unrelated-text loss on this many texts for none-mode arms (0 = skip)")
    ap.add_argument("--train_f", default="", help="score: L1f training jsonl (q, a, org) for the learned-rows diagnostic")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else score(a)


if __name__ == "__main__":
    main()
