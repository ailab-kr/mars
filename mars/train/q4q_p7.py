"""P7 'data volume' scale-up (memwork/strategy/p7_scale_plan.md). Prepared 12-11 ~10:00 before any P6 result.
More facts (near-all fact-bearing sentences of the 15 studied orgs) x several formats per fact (format block chosen by the P6 screening
result through a pre-registered rule) + general-text replay, trained 2-3 epochs within a 5 h / 08:50 budget, evaluated no-RAG on the
2,340 confirm rows (same rows as P4/P5 -> comparable with L1f2). Control orgs (odd) stay unstudied.
  decide    (CPU)  p6/screen/score.json -> p7/decision.json (format block, needed generations, replay ratio)       [rule: plan section 3]
  facts-gen (vLLM) third fact pass on fact-bearing sentences not yet covered by fb2 evidence -> memwork/selfstudy_p7/facts_new
  pool      (CPU)  fb2 facts + new facts -> p7/pool.json (q4q_p6 pool format) + memwork/selfstudy_p7/facts_all (q4q_connect input)
  gen       (vLLM) --arm para|rev|ctx|conn on all P7 facts (q4q_p6 generators unchanged; para = 3-style variant PARA3)
  data      (CPU)  train_P7.jsonl (drills <= 4 + format block 3 per fact + L1f2 cross + replay), length cap, data_P7.json
  preflight (GPU)  preflight.train_dry: 20 steps on the 320 longest items, --mb 8 then --mb 4 (same convention as q4_lora --preflight)
  plan      (CPU)  epochs from the measured s/step and the deadline -> train_P7.flags (exit 2 = deferred)
  guard     (CPU)  P6_SCREEN.sh: may the next P6 arm start without pushing P7 past the deadline? (exit 0 run / 3 skip)
  eval      (GPU)  confirm rows, no RAG (q4q_p4eval.run unchanged) + unrelated-text loss -> p7/eval/res_P7.json
  score     (CPU)  grader v1 kf (pre-registered P5 metric) + v2.2 (+ v2j if the judge is adopted) -> p7/eval/score.json, report.txt
  judge-gate / judge (vLLM, optional)  LLM judge verdicts for the ambiguous P7 rows
  fake-eval (CPU, --dry only)  fake res_P7.json from res_L1f2.json to exercise score
--dry: *_dry output paths; --stub: offline fake model (no server). Never reads memwork/test, memwork/grade, sealed/.
Imports q4q_p6 / q4q_factbind / q4q_connect / grader_v2* / preflight; edits none of them (module globals patched in-process only)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, concurrent.futures as cf, hashlib, json, math, os, random, re, shutil, sys, time

HERE = _paths.ROOT
import mem_cdist as MC
import q4_pilot as QP
import q4_spec as SP
import strong_teach as ST
import q4q_factbind as F
import q4q_p6 as P6M

FB2 = P6M.FB2; RUN = P6M.RUN; ORGS = P6M.ORGS; norm = F.norm
OUTD = dict(P7=os.path.join(RUN, "p7"), GEN=os.path.join(HERE, "memwork", "selfstudy_p7"), P6=P6M.P6)
SEED = "p7-scale-2026-12-11"
DEADLINE = "2026-12-12 08:50"          # P7 eval (+ score) must be done; GPU handed back ~09:00
DRILL_MAX = 4                           # verified fb2 forms per fact (= L1f2 rule, --forms 4)
# 12-11 16:40 amendment A4 (user: "충분히 많은 데이터, 다양한 학습 방법, 효과적인 학습 방법"; fixed after P6 A0 only, before any arm comparison):
#   block 3 -> 4 per fact, filled for diversity (promoted arms first, then paraphrase / explain(why) / reverse / context, skipping any arm
#   whose P6 DiD vs A0 is clearly negative under v1 or v2), length cap 230 -> 290 (GPU cap raised to 15.0 GiB for P7), train cap 5 -> 7 h.
BLOCK = 4                               # format-block items per fact
DIVERSE = ["A1", "A3", "A2", "A5"]      # fill order: paraphrase, explain/multihop (why), reverse, context
FALLBACK_BLOCK = ["A1", "A3", "A2", "A5"]
LEN_CAP = 290                           # prompt+answer tokens per item (L1c 222-291 tok at mb 8 peaked 15,050 MiB < P7 cap 15,360)
REPLAY_DEFAULT, REPLAY_LOW = 0.10, 0.05
EPOCH_GRID = (3.0, 2.75, 2.5, 2.25, 2.0); EPOCH_TRIM_MIN = 1.5
TRAIN_CAP_S = 7 * 3600; EVAL_RESERVE_S = 25 * 60; LOAD_S = 120
S_MODEL = (1.28, 0.0201)                # L1f2 fit (2,181 steps): s/step = a + b * (prompt+answer tokens per item), mb 8 bs 16
MB4_FACTOR = 1.9                        # L1c --mb 4: 8.6 s/step vs 4.5 (used only when no preflight timing exists)
P7_NOMINAL_S = int(9.5 * 3600)          # A4: gen (4 kinds) ~3.2 h + data 0.1 + preflight 0.15 + train ~5.6 + eval/score 0.45
ARM_EST_S = 55 * 60; P6_ALWAYS = ("A0", "A0s1", "A0R")
ARM_GEN = dict(A1="para", A2="rev", A3="conn", A4="conn", A5="ctx")
FIXED = P6M.FIXED

PARA3 = (P6M.PARA.replace("서로 다른 질문 6개", "서로 다른 질문 3개").replace("6개의 말투", "3개의 말투")
         .replace("1 정식 명칭으로 묻기, 2 다른 단어로 바꿔 묻기, 3 기억을 더듬는 구어체, 4 3~6단어 키워드 조각, 5 다른 입장", "2 다른 단어로 바꿔 묻기, 5 다른 입장")
         .replace('"style": 1~6', '"style": 2 또는 5 또는 6'))
assert PARA3.count("3개") == 2 and "1 정식" not in PARA3 and "2 또는 5 또는 6" in PARA3, "PARA3 derivation drifted from q4q_p6.PARA"
MORE_HEAD = ("=== 과제 ===\n위 문서 중 문서 {k}에서 아직 공부 목록에 없는 핵심 사실을 고르세요. 아래 문장들은 문서 {k}에 글자 그대로 있는 문장으로, "
             "외워야 할 값(숫자·날짜·시각·금액·수량·기간·코드)이 들어 있지만 아직 고르지 않은 것입니다.\n{sents}\n"
             "이미 고른 사실 값(다시 고르지 마세요): {done}\n"
             "위 문장들에서 서로 다른 핵심 사실을 최대 {n}개 고르세요. 문장마다 가장 중요한 값 하나(값이 여럿이면 둘까지)를 고르고, 근거(ev)는 그 문장에서 글자 그대로 복사하세요.\n")
_FT = F.FACT_TASK.split("\n", 2)        # ["=== 과제 ===", "<pick {n} facts ...>", "<forms + format>"]
MORE_TASK = MORE_HEAD + _FT[2]
assert "사실마다 질문 형태" in _FT[2] and "{k}" in _FT[2]


def P(*x):
    return os.path.join(OUTD["P7"], *x)


def jl(fn):
    return [json.loads(l) for l in open(fn, encoding="utf-8") if l.strip()] if os.path.exists(fn) else []


def wjl(fn, rows):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()


def deadline_ts():
    return time.mktime(time.strptime(DEADLINE, "%Y-%m-%d %H:%M"))


def now_ts(a=None):
    return time.mktime(time.strptime(a.now, "%Y-%m-%d %H:%M")) if a is not None and getattr(a, "now", "") else time.time()


def log(msg):
    line = f"{time.strftime('%m-%d_%T')} {msg}"; print(line, flush=True)
    os.makedirs(OUTD["P7"], exist_ok=True)
    with open(P("p7.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ================================================================ decision (CPU, pre-registered rule: p7_scale_plan.md section 3)
def cmd_decide(a):
    fn = a.p6_score or os.path.join(OUTD["P6"], "screen", "score.json"); S = json.load(open(fn)) if os.path.exists(fn) else None
    W = [x for x in (S or {}).get("promote", []) if x in ARM_GEN][:2]
    bad = {k for key in ("vs_A0", "vs_A0_v2") for k, v in ((S or {}).get(key) or {}).items() if v and v.get("hi90") is not None and v["hi90"] < 0}
    head = [] if not W else ([W[0], W[0]] if len(W) == 1 else [W[0], W[0], W[1]])
    fill = [x for x in DIVERSE if x not in head and x not in bad] or ["A1"]
    block = head + [fill[i % len(fill)] for i in range(BLOCK - len(head))]
    why = (("no P6 score.json" if S is None else f"promoted {W or 'none'}") + f"; diverse fill {fill} (excluded as harmful: {sorted(bad) or 'none'})")
    r, rwhy = REPLAY_DEFAULT, "default 10% (P7 has ~1.8x the steps of L1f2, whose drift was +7.5%)"
    v = ((S or {}).get("vs_A0") or {}).get("A0R")
    if v and v.get("est") is not None and v["est"] <= -0.04 and v.get("hi90", 0) < 0:
        r, rwhy = REPLAY_LOW, f"A0R cost recall on dev (DiD {v['est']:+.3f}, hi90 {v['hi90']:+.3f}) -> 5%"
    gens = ["facts"] + sorted({ARM_GEN[x] for x in block})
    D = dict(at=time.strftime("%F %T"), p6_score=fn if S else None, promote=W, block=block, reason=why, replay=r, replay_reason=rwhy, gens=gens,
             p6_general=(S or {}).get("general"), p6_A0R=v, p6_noise=(S or {}).get("noise_A0_seed"),
             p6_arms_scored=sorted((S or {}).get("levels", {}).keys()))
    os.makedirs(OUTD["P7"], exist_ok=True); json.dump(D, open(P("decision.json"), "w"), ensure_ascii=False, indent=1)
    if a.print_gens:
        return print(" ".join(g for g in gens if g != "facts"))
    log(f"P7 DECISION block {block} ({why}); replay {r} ({rwhy}); generations {gens}")


def decision():
    return json.load(open(P("decision.json")))


# ================================================================ stub for the new prompts (offline dry run)
def p7_stub(prompt_user, max_tok, temp, log_, sys_=None, budget_s=0):
    Pp = prompt_user
    if "아직 공부 목록에 없는 핵심 사실" in Pp:
        k = int(re.search(r"문서 (\d+)에서 아직", Pp).group(1)); out = []
        sents = re.findall(r"^- (.+)$", Pp.split("아직 고르지 않은 것입니다.\n", 1)[1].split("\n이미 고른", 1)[0], re.M)
        for s in sents:
            K = [x for x in SP.keyfacts(s) if x in s]
            if not K:
                continue
            f = K[0]; i = s.find(f); ev = s[max(0, i - 50):i + len(f) + 60]; ctx = ev.replace(f, "___")
            out.append(dict(d=k, f=f, ev=ev, qs=[dict(form="direct", q=f"규정에서 「{ctx[:50]}」 부분의 값은?", a=f"{f}입니다."),
                                                 dict(form="vague", q=f"그거 얼마였더라, {ctx[-40:]} 말이야", a=f"{f}이에요."),
                                                 dict(form="keyword", q=f"값 {ctx[5:35]}", a=f"{f}입니다."),
                                                 dict(form="reverse", q=f"{f}은 무엇의 값인가요?", a=ctx[:30])]))
        return "\n".join(json.dumps(x, ensure_ascii=False) for x in out), dict(out_tok=0, tg_tps=0, sec=0, finish="stub")
    if "같은 값을 묻는 서로 다른 질문 3개" in Pp:
        out = []
        for fid, f, ev in re.findall(r"\[(\d+)\] 사실: (.+?) \| 근거: ([^|\n]+)", Pp):
            f = f.strip(); ctx = ev.replace(f, " ").strip()
            out += [dict(fid=int(fid), style=s, q={2: "바꿔 말하면 ", 5: "신입 직원인데 ", 6: "만약 "}[s] + ctx[s * 3:s * 3 + 40] + "?", a=f"{f} 입니다 (스타일 {s}).")
                    for s in (2, 5, 6)]
        return "\n".join(json.dumps(x, ensure_ascii=False) for x in out), dict(out_tok=0, tg_tps=0, sec=0, finish="stub")
    txt, c = P6M.stub_chat(prompt_user, max_tok, temp, log_, sys_)
    return txt, dict(c or {}, tg_tps=0, out_tok=0, sec=0, finish="stub")


def setup(a):
    P6M.setup_engine(a)
    if a.stub:
        F.chat = p7_stub


# ================================================================ third fact pass (vLLM)
def split_sents(d):
    return [s.strip() for s in re.split(r"(?<=[.!?다])\s+|\n+", d) if 10 <= len(s.strip()) <= 220 and not s.strip().startswith("#")]


def uncovered(o):
    """fact-bearing sentences (>= 1 key-fact string) of each document whose text is not covered by any fb2 fact evidence"""
    S0 = json.load(open(os.path.join(FB2, f"_stats_{o}.json"), encoding="utf-8")); ok = [x for x in S0["facts"] if not x.get("bad")]
    evs = [norm(x["ev"]) for x in ok]; out = {}
    for k, d in enumerate(MC.docs_of(o), 1):
        L = []
        for s in split_sents(d):
            ns = norm(s)
            if SP.keyfacts(s) and not any(e and (e in ns or ns in e) for e in evs) and s not in L:
                L.append(s)
        out[k] = dict(sents=L, done=[x["f"] for x in ok if x["d"] == k])
    return out


def cmd_facts_gen(a):
    setup(a); out = os.path.join(OUTD["GEN"], "facts_new"); os.makedirs(out, exist_ok=True); F.FB = out; costlog = os.path.join(out, "_cost.jsonl")
    U = {o: uncovered(o) for o in a.orgs.split(",")}

    def more_source(o, a_):  # replaces q4q_factbind.synth_source in this process only
        D = MC.docs_of(o); head = ST.docs_block(o) + "\n\n"; calls = []
        for k, u in U[o].items():
            for ci in range(0, len(u["sents"]), a.more_chunk):
                C = u["sents"][ci:ci + a.more_chunk]
                task = MORE_TASK.format(k=k, n=len(C), sents="\n".join("- " + s for s in C), done=", ".join(u["done"][:40]) or "(없음)")
                calls.append((f"fact{k}x{ci // a.more_chunk}", head + task + "\n" + F.RULES, k))
        return {k + 1: x for k, x in enumerate(D)}, F.titles(D), calls
    F.synth_source = more_source
    ns = argparse.Namespace(corpus="synth", dry_run=False, nfact=a.more_chunk, fact_split=1, cross_calls=0, ncross=0, gen_max=a.gen_max, temp=0.5,
                            vpar=a.vpar, target_mult=1000.0, forms=6, target=160, cap=380, target_dry=30, target_real=10 ** 6)
    R = []; todo = [o for o in U if any(u["sents"] for u in U[o].values())]
    for o in set(U) - set(todo):  # nothing left to extract: empty stats (pool treats it as no new facts)
        json.dump(dict(stats=dict(org=o, selected=0), facts=[]), open(os.path.join(out, f"_stats_{o}.json"), "w"))
        R.append(dict(org=o, selected=0))
    with cf.ThreadPoolExecutor(max(1, len(todo))) as ex:
        futs = {o: ex.submit(F.gen_org, o, ns, costlog) for o in todo}
        for o, f in futs.items():
            try:
                R.append(f.result())
            except Exception as e:
                print(f"{o} FAILED {e!r}", flush=True)
    json.dump(dict(uncovered={o: sum(len(u["sents"]) for u in U[o].values()) for o in U}, results=R), open(os.path.join(out, "_summary.json"), "w"), ensure_ascii=False, indent=1)
    manifest(R, "facts_new", out, a)
    trunc(costlog, "facts_new")
    if len(R) < len(U):
        sys.exit(1)


def manifest(R, what, out, a):
    if a.stub:
        return
    with open(os.path.join(RUN, "ENGINE_MANIFEST.txt"), "a", encoding="utf-8") as f:
        for r in R:
            f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} q4q_p7 {what} {r.get('org')} -> {out} : vLLM NVFP4 ({F.ENGINE['model']}), "
                    f"{r.get('kept', r.get('selected'))} kept\n")


def trunc(costlog, what):
    C = [c for c in jl(costlog) if (c.get("out_tok") or 0) > 1000 or c.get("finish") == "length"]
    n = sum(c.get("finish") == "length" for c in C)
    log(f"truncation {what}: {n}/{len(C)} long outputs hit the length limit ({100 * n / max(1, len(C)):.1f}%; target <= 10%)")


# ================================================================ pool (CPU)
def drills_of(items_fn, fids):
    """fid -> verified (kept) items, first per form in q4q_factbind.FORMS order"""
    by = collections.defaultdict(dict)
    for c in jl(items_fn):
        if "drop" not in c and c.get("fid") in fids and c["form"] in F.FORMS and c.get("q"):
            by[c["fid"]].setdefault(c["form"], dict(form=c["form"], q=c["q"], a=c["a"]))
    return {f: [by[f][m] for m in F.FORMS if m in by[f]] for f in by}


def cmd_pool(a):
    Pl = dict(meta=dict(seed=SEED, created=time.strftime("%F %T"), src=[FB2, os.path.join(OUTD["GEN"], "facts_new")]), orgs={}); st = collections.Counter()
    FA = os.path.join(OUTD["GEN"], "facts_all"); os.makedirs(FA, exist_ok=True)
    for o in a.orgs.split(","):
        T = F.titles(MC.docs_of(o)); S0 = json.load(open(os.path.join(FB2, f"_stats_{o}.json"), encoding="utf-8"))
        old = {x["fid"]: x for x in S0["facts"] if not x.get("bad")}; dr_old = drills_of(os.path.join(FB2, f"items_{o}.jsonl"), set(old))
        l1 = collections.defaultdict(list); cross = []
        key = {(norm(x["f"]), norm(x["ev"])): x["fid"] for x in old.values()}
        for j in jl(os.path.join(FB2, "verified", f"selfstudy_{o}.jsonl")):
            fid = key.get((norm(j["f"][0]), norm(j["ev"][0]["s"]))) if j["form"] != "cross" else None
            if fid is None:
                cross.append(dict(q=j["q"], a=j["a"]))
            else:
                l1[fid].append(dict(form=j["form"], q=j["q"], a=j["a"]))
        S, items_all = [], []
        for fid, x in sorted(old.items()):
            D = dr_old.get(fid, [])
            if not D:
                st["old_no_items"] += 1; continue
            first = l1.get(fid) or D[:DRILL_MAX]; extra = [y for y in D if y["q"] not in {z["q"] for z in first}]
            S.append(dict(fid=fid, d=x["d"], f=x["f"], ev=x["ev"], kf=bool(x.get("kf")), title=T.get(x["d"], ""), src="fb2", in_l1f2=fid in l1, drills=first, extra=extra))
            items_all += [dict(fid=fid, form=y["form"], q=y["q"], a=y["a"]) for y in D]
            st["old"] += 1; st["old_in_l1f2"] += fid in l1
        # new facts (third pass); fids namespaced 10000+
        nd = os.path.join(OUTD["GEN"], "facts_new"); S1 = json.load(open(os.path.join(nd, f"_stats_{o}.json"), encoding="utf-8")) if os.path.exists(os.path.join(nd, f"_stats_{o}.json")) else dict(facts=[])
        new = {x["fid"]: x for x in S1["facts"] if not x.get("bad")}; dr_new = drills_of(os.path.join(nd, f"items_{o}.jsonl"), set(new))
        have_v = {(x["d"], norm(x["f"])) for x in old.values()}; have_ev = [(norm(x["ev"]), norm(x["f"])) for x in old.values()]
        for fid, x in sorted(new.items()):
            nf, ne = norm(x["f"]), norm(x["ev"])
            if (x["d"], nf) in have_v or any(nf == ef and (ne in ev or ev in ne) for ev, ef in have_ev):
                st["new_dup_of_fb2"] += 1; continue
            D = dr_new.get(fid, [])
            if not D:
                st["new_no_items"] += 1; continue
            have_v.add((x["d"], nf)); have_ev.append((ne, nf)); nid = 10000 + fid
            S.append(dict(fid=nid, d=x["d"], f=x["f"], ev=x["ev"], kf=bool(x.get("kf")), title=T.get(x["d"], ""), src="new", in_l1f2=False, drills=D[:DRILL_MAX], extra=D[DRILL_MAX:]))
            items_all += [dict(fid=nid, form=y["form"], q=y["q"], a=y["a"]) for y in D]; st["new"] += 1
        Pl["orgs"][o] = dict(S=S, C=[], titles=T, cross=cross)
        st["cross"] += len(cross); st["facts"] += len(S); st["drills"] += sum(len(e["drills"]) for e in S); st["extra"] += sum(len(e["extra"]) for e in S)
        # q4q_connect input (facts_dir): stats + kept items of exactly the pool facts
        json.dump(dict(stats=dict(org=o), facts=[dict(fid=e["fid"], d=e["d"], f=e["f"], ev=e["ev"], kf=e["kf"]) for e in S]),
                  open(os.path.join(FA, f"_stats_{o}.json"), "w", encoding="utf-8"), ensure_ascii=False)
        wjl(os.path.join(FA, f"items_{o}.jsonl"), items_all)
    Pl["meta"]["stats"] = dict(st); os.makedirs(OUTD["P7"], exist_ok=True)
    json.dump(Pl, open(P("pool.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"P7 pool: {dict(st)}")


def load_pool():
    return json.load(open(P("pool.json"), encoding="utf-8"))


# ================================================================ format generations on all P7 facts (vLLM; q4q_p6 generators)
def cmd_gen(a):
    setup(a); Pl = load_pool(); orgs = a.orgs.split(","); os.makedirs(OUTD["GEN"], exist_ok=True)
    P6M.OUTD["GEN"] = OUTD["GEN"]; P6M.FB2 = os.path.join(OUTD["GEN"], "facts_all"); P6M.PARA = PARA3
    costlog = os.path.join(OUTD["GEN"], f"_cost_{a.arm}.jsonl")
    fn = (lambda o: P6M.gen_conn(o, a, Pl["orgs"][o], costlog)) if a.arm == "conn" else (lambda o: P6M.gen_org(o, a.arm, a, Pl["orgs"][o], costlog))
    R = []
    with cf.ThreadPoolExecutor(len(orgs)) as ex:
        for o, f in zip(orgs, [ex.submit(fn, o) for o in orgs]):
            try:
                R.append(f.result())
            except Exception as e:
                print(f"{o} FAILED {e!r}", flush=True)
    json.dump(R, open(os.path.join(OUTD["GEN"], f"_summary_{a.arm}.json"), "w"), ensure_ascii=False, indent=1)
    manifest(R, a.arm, OUTD["GEN"], a); trunc(costlog, a.arm)
    log(f"gen {a.arm}: kept {sum(r.get('kept', r.get('selected', 0)) or 0 for r in R)} over {len(R)} orgs")
    if len(R) < len(orgs):
        sys.exit(1)


# ================================================================ training file (CPU)
def tok_len_fn():
    import q4_lora as Q
    tok = Q.Tok(Q.MODEL)
    return lambda prompt, ans: len(tok.prompt(prompt, raw=True)) + min(Q.MAXA, len(tok.ids(ans))) + 1


def cmd_data(a):
    import q4q_b0g as BG
    D = decision(); Pl = load_pool(); block = D["block"]; L = tok_len_fn(); wrap = lambda q: BG.G_HEAD + "질문: " + q + "\n" + BG.G_ASK
    st, comp, per_org = collections.Counter(), collections.Counter(), {}; rows = []; perfact = collections.Counter()
    for o, Po in Pl["orgs"].items():
        tqo = QP.org_test_questions(o); used = set()
        G = {g: [c for c in jl(os.path.join(OUTD["GEN"], g, f"cand_{o}.jsonl")) if "drop" not in c] for g in ("para", "rev", "ctx")}
        conn = [c for c in jl(os.path.join(OUTD["GEN"], "conn", f"items_{o}.jsonl")) if "drop" not in c]

        def ok(q, ans, typ):
            if q in used:
                st["drop_dup_q"] += 1; return False
            if QP.near_test(q, tqo):
                st["drop_near_test"] += 1; return False
            if L(wrap(q), ans) > LEN_CAP:
                st[f"drop_len_{typ}"] += 1; return False
            return True

        def take(src, typ, fid, n=1):
            out = []
            for x in src:
                if len(out) >= n:
                    break
                if ok(x["q"], x["a"], typ):
                    used.add(x["q"]); out.append(dict(org=o, fid=fid, t=typ, q=x["q"], a=x["a"]))
            return out
        out_o = []; sum_done = set()
        for e in Po["S"]:
            fid = e["fid"]; sel = take(e["drills"], "drill", fid, DRILL_MAX)
            chosen_styles = set()
            for slot in block:
                if slot == "A1":
                    Lp = sorted([c for c in G["para"] if c["fids"] == [fid] and c["q"] not in used], key=lambda c: c["kind"] in chosen_styles)
                    got = take(Lp, "para", fid); chosen_styles |= {c["kind"] for c in Lp if got and c["q"] == got[0]["q"]}
                elif slot == "A2":
                    got = take([x for x in e["extra"] if x["form"] == "reverse"] + [c for c in G["rev"] if c["fids"] == [fid]], "reverse", fid)
                elif slot == "A3":
                    got = take([c for c in conn if c.get("type") == "explain" and c.get("fids") == [fid]], "explain", fid) or \
                          take([c for c in conn if c.get("type") == "multihop" and fid in (c.get("fids") or [])], "multihop", fid)
                elif slot == "A4":
                    got = take([c for c in conn if c.get("type") in ("update", "trap") and c.get("fids") == [fid]], "update", fid) or \
                          take([c for c in conn if c.get("type") == "link" and c.get("fids") == [fid]], "link", fid)
                else:  # A5: continuation (no model call) first, then the section item; one document summary per document (extra)
                    cont = []
                    for k in SP.keyfacts(e["f"])[:1] or [e["f"]]:
                        i = e["ev"].find(k)
                        if i >= 6:
                            cont.append(dict(q=f"「{e['title']}」에 적힌 문장을 이어서 끝까지 말해 보세요: \"{e['ev'][:i].strip()} …\"", a=e["ev"][i:].strip()))
                    got = take(cont, "continue", fid) or take([c for c in G["ctx"] if c["kind"] == "section" and c["fids"] == [fid]], "section", fid)
                    if e["d"] not in sum_done:
                        sm = take([c for c in G["ctx"] if c["kind"] == "summary" and c["d"] == e["d"]], "summary", fid)
                        if sm:
                            sum_done.add(e["d"]); sel += sm
                if not got:
                    st[f"short_{slot}"] += 1
                sel += got
            want = DRILL_MAX + BLOCK; n_core = sum(1 for x in sel if x["t"] != "summary")
            if n_core < want:  # shortfall -> the fact's remaining verified drill forms (recorded)
                back = take(e["extra"], "backfill_drill", fid, want - n_core); st["backfill"] += len(back); sel += back
            perfact[min(9, sum(1 for x in sel if x["t"] != "summary"))] += 1; out_o += sel
        out_o += [dict(org=o, fid=None, t="cross_l1f2", q=x["q"], a=x["a"]) for x in Po.get("cross", []) if ok(x["q"], x["a"], "cross")]
        for x in out_o:
            used.add(x["q"])
        per_org[o] = dict(items=len(out_o), facts=len(Po["S"]), new_facts=sum(e["src"] == "new" for e in Po["S"])); rows += out_o
    study = [dict(org=x["org"], fid=x["fid"], t=x["t"], q=x["q"], a=x["a"], prompt=wrap(x["q"]), answer=x["a"]) for x in rows]
    # general-text replay: windows of the replay pool (disjoint from the 200 unrelated-loss texts), short enough for the length cap
    pool = MC.replay_pool(); random.Random(SEED + "|replay").shuffle(pool); n_rep = round(D["replay"] * len(study)); rep = []
    for off in (0, 300, 600):  # non-overlapping 280-char windows of the (<= 900-char) pool texts, first windows of every text first
        for t in pool:
            if len(rep) >= n_rep:
                break
            p, y = t[off:off + 160].strip(), t[off + 160:off + 280].strip()
            if len(p) >= 80 and len(y) >= 40 and L(p, y) <= LEN_CAP:
                rep.append(dict(org="general", fid=None, t="replay", q=p, a=y, prompt=p, answer=y))
    st["replay_short_of_target"] = max(0, n_rep - len(rep))
    allr = study + rep; comp.update(x["t"] for x in allr)
    fn = P("train_P7.jsonl"); sha = wjl(fn, allr)
    lens = [L(x["prompt"], x["answer"]) for x in allr]; ls = [L(x["prompt"], x["answer"]) for x in study]
    meta = dict(arm="P7", items=len(allr), study=len(study), replay=len(rep), replay_ratio=D["replay"], block=block, sha256=sha,
                l1f2_items=6978, x_l1f2=round(len(allr) / 6978, 2), facts=len({(x["org"], x["fid"]) for x in study if x["fid"] is not None}),
                facts_new=sum(v["new_facts"] for v in per_org.values()), composition=dict(comp), filters=dict(st), items_per_fact=dict(sorted(perfact.items())),
                mean_tok=round(sum(lens) / len(lens), 1), mean_tok_study=round(sum(ls) / max(1, len(ls)), 1), max_tok=max(lens), len_cap=LEN_CAP,
                mean_answer_chars=round(sum(len(x["answer"]) for x in allr) / len(allr), 1), per_org=per_org)
    json.dump(meta, open(P("data_P7.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"P7 data: {len(allr)} items (study {len(study)} + replay {len(rep)}) = {meta['x_l1f2']}x L1f2, facts {meta['facts']} (new {meta['facts_new']}), "
        f"mean {meta['mean_tok']} tok (max {meta['max_tok']}), comp {dict(comp)}, filters {dict(st)}")


# ================================================================ preflight + plan (GPU / CPU)
def cmd_preflight(a):
    """same check as q4_lora --preflight 20 --preflight_mb_fallback 4, run here so that the epoch plan knows the micro-batch and s/step"""
    out = dict(at=time.strftime("%F %T"))
    if a.dry:
        out.update(mb=8, ok=True, dry=True, s_step_longest=None, mean_tok_longest=None)
    else:
        import preflight as PFL
        import q4_lora as Q
        tok = Q.Tok(Q.MODEL); _, lens = PFL.longest(P("train_P7.jsonl"), 20 * 16, tok)
        for mb in (8, 4):
            tag = "p7" if mb == 8 else "p7_mb4"
            if PFL.train_dry(f"{FIXED} --mb {mb} --bs 16", P("train_P7.jsonl"), 20, tag=tag, tok=tok):
                rj = os.path.join(PFL.PF, f"preflight_{tag}", "run.json"); h = json.load(open(rj)).get("hist", []) if os.path.exists(rj) else []
                ss = sorted(x["s"] for x in h[2:]) or [None]
                out.update(mb=mb, ok=True, s_step_longest=ss[len(ss) // 2], mean_tok_longest=round(sum(lens) / len(lens), 1), tag=tag)
                PFL.note(P("p7.log"), f"P7 preflight OK at --mb {mb} (--bs 16): median {out['s_step_longest']} s/step on the 320 longest items "
                                      f"({lens[-1]}..{lens[0]} tok)" + ("" if mb == 8 else " FALLBACK ADOPTED (micro-batch differs from L1f2)"))
                break
            PFL.note(P("p7.log"), f"P7 preflight FAILED at --mb {mb}")
        else:
            out.update(ok=False)
    json.dump(out, open(P("preflight_P7.json"), "w"), indent=1)
    sys.exit(0 if out["ok"] else 3)


def s_step_est(meta, pf):
    a_, b_ = S_MODEL; Lm = meta["mean_tok"]
    if pf.get("s_step_longest") and pf.get("mean_tok_longest"):
        return pf["s_step_longest"] * (a_ + b_ * Lm) / (a_ + b_ * pf["mean_tok_longest"]), "preflight-measured, scaled to the mean length"
    return (a_ + b_ * Lm) * (1 if pf.get("mb", 8) == 8 else MB4_FACTOR), "L1f2 model" + ("" if pf.get("mb", 8) == 8 else " x mb4 factor")


def cmd_plan(a):
    meta = json.load(open(P("data_P7.json"))); pf = json.load(open(P("preflight_P7.json"))); N = meta["items"]; bs = 16
    s, how = s_step_est(meta, pf); left = deadline_ts() - now_ts(a) - EVAL_RESERVE_S - LOAD_S; budget = min(TRAIN_CAP_S, left)
    T = lambda E: math.ceil(E * N / bs) * s
    E = next((e for e in EPOCH_GRID if T(e) <= budget), None); trimmed = False
    if E is None:
        e = math.floor(4 * budget / (N / bs * s)) / 4
        if e >= EPOCH_TRIM_MIN:
            E, trimmed = e, True
    plan = dict(at=time.strftime("%F %T"), now=time.strftime("%F %T", time.localtime(now_ts(a))), deadline=DEADLINE, items=N, mb=pf.get("mb", 8), bs=bs,
                s_step=round(s, 2), s_step_basis=how, budget_s=round(budget), epochs=E, trimmed=trimmed,
                steps=math.ceil(E * N / bs) if E else None, train_h=round(T(E) / 3600, 2) if E else None,
                eta_train_end=time.strftime("%F %T", time.localtime(now_ts(a) + LOAD_S + T(E))) if E else None,
                # hard stop for the training process: 25% over the estimate, but not past (deadline - eval reserve) unless the estimate itself needs it
                timeout_s=int(max(T(E) + LOAD_S + 300, min(1.25 * T(E) + 600, deadline_ts() - now_ts(a) - EVAL_RESERVE_S))) if E else None)
    json.dump(plan, open(P("plan_P7.json"), "w"), indent=1)
    if E is None:
        log(f"P7 PLAN: even {EPOCH_TRIM_MIN} epochs do not fit before {DEADLINE} (budget {budget / 3600:.2f} h, {s:.2f} s/step) -> DEFERRED, data kept")
        sys.exit(2)
    flags = f"{FIXED} --mb {plan['mb']} --bs {bs} --steps {plan['steps']} --seed 0 --save_epochs"
    open(P("train_P7.flags"), "w").write(flags + "\n")
    log(f"P7 PLAN: {N} items x {E} epochs = {plan['steps']} steps at {s:.2f} s/step ({how}) = {plan['train_h']} h"
        + (" (DEADLINE-TRIMMED below 2 epochs)" if trimmed else "") + f"; train ends ~{plan['eta_train_end']}; flags: {flags}")


# ================================================================ P6 arm guard (CPU, called by P6_SCREEN.sh before each arm)
def cmd_guard(a):
    gf = P("guard.json"); G = json.load(open(gf)) if os.path.exists(gf) else dict(starts=[], skipped=[])
    now = now_ts(a); prev = [t for _, t in G["starts"]]
    d = [y - x for x, y in zip(prev, prev[1:])]; arm_est = sum(d) / len(d) if d else ARM_EST_S
    if prev and not d:  # one arm started so far: its elapsed time is a lower bound
        arm_est = max(ARM_EST_S, now - prev[-1])
    latest = deadline_ts() - P7_NOMINAL_S; run = a.arm in P6_ALWAYS or now + arm_est <= latest
    (G["starts"] if run else G["skipped"]).append([a.arm, now]); os.makedirs(OUTD["P7"], exist_ok=True); json.dump(G, open(gf, "w"), indent=1)
    log(f"P6 GUARD arm {a.arm}: {'RUN' if run else 'SKIP (deferred to the next window)'}; now {time.strftime('%H:%M', time.localtime(now))}, "
        f"arm est {arm_est / 60:.0f} min, latest arm end {time.strftime('%m-%d %H:%M', time.localtime(latest))} (= {DEADLINE} - P7 nominal {P7_NOMINAL_S / 3600:.1f} h)")
    sys.exit(0 if run else 3)  # 3 = skip; any other failure (e.g. an import error) must NOT skip arms -> P6_SCREEN.sh skips only on 3


# ================================================================ evaluation (GPU) + fake (dry)
def cmd_eval(a):
    import q4q_p4eval as PE
    PE.MODE["P7"] = "none"; PE.OUT = P("eval"); os.makedirs(PE.OUT, exist_ok=True)
    ns = argparse.Namespace(arms="P7", adapter=a.adapter, redo=False, bs=32, bs_docs=12, rag_tok_budget=49152, one_gpu=False, offload=False,
                            resident=12, force=False, unrelated=200, train_f="")
    PE.run(ns)


def ood_texts(tok, n=200):
    """out-of-distribution drift probe: general_texts_gt400.parquet (the anchor-KL pool, NOT the replay/unrelated-loss corpus),
    excluding the texts behind the 32 cached anchor windows (q4_lora.build_anchor_cache, seed 12345)"""
    import pandas as pd
    import q4_lora as Q
    pool = pd.read_parquet(Q.GENERAL)["text"].astype(str).tolist(); r = random.Random(12345); anchor = set(); W = 0
    while W < 32:
        t = r.choice(pool); w = tok.ids(t); r.randrange(max(1, len(w) - 128 + 1))  # same draws as build_anchor_cache (anchor_len 128)
        if len(w) >= 32:
            anchor.add(t); W += 1
    idx = list(range(len(pool))); random.Random(SEED + "|ood").shuffle(idx)
    return [pool[i] for i in idx if pool[i] not in anchor][:n]


def cmd_drift_ood(a):
    """base / L1f2 / P7 loss on 200 out-of-distribution general texts (one model load, adapters switched); exploratory C2 companion"""
    import torch
    import q4_lora as Q
    from peft import PeftModel
    ns = argparse.Namespace(force=False, one_gpu=False); tok = Q.Tok(Q.MODEL); T = ood_texts(tok); devs = Q.setup_devices(ns); d0 = torch.device(devs[0])
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, False, offload=False, resident=12)
    pm = PeftModel.from_pretrained(model, os.path.join(RUN, "p5", "p5_L1f2", "lora"), adapter_name="L1f2"); pm.load_adapter(a.adapter, adapter_name="P7")
    core = pm.base_model.model; core.eval()

    @torch.no_grad()
    def loss():
        tot = 0.0
        for t in T:
            ids = tok.ids(t)[:384]; h = core.model(input_ids=torch.tensor([ids], device=d0)).last_hidden_state[0]; y = torch.tensor(ids[1:], device=h.device); s = 0.0
            for i in range(0, len(ids) - 1, 128):
                s += torch.nn.functional.cross_entropy(core.lm_head(h[i:min(i + 128, len(ids) - 1)]).float(), y[i:i + 128], reduction="sum").item()
            tot += s / (len(ids) - 1)
        return round(tot / len(T), 4)
    with pm.disable_adapter():
        b = loss()
    pm.set_adapter("L1f2"); l1 = loss(); pm.set_adapter("P7"); p7 = loss()
    R = dict(texts=len(T), base=b, L1f2=l1, P7=p7, ratio_L1f2=round(l1 / b, 4), ratio_P7=round(p7 / b, 4), adapter=a.adapter, peak=Q.gpu_peaks())
    json.dump(R, open(P("eval", "drift_ood.json"), "w"), indent=1); log(f"P7 OOD drift probe: {R}")


def cmd_fake_eval(a):
    assert a.dry, "fake-eval only with --dry"
    src = json.load(open(os.path.join(RUN, "p5", "eval", "res_L1f2.json"), encoding="utf-8")); r = random.Random(0)
    for x in src["rows"]:
        if x["org"] in MC.TRAIN and r.random() < 0.08:
            x["ans"] = x["a"]
    src.update(arm="P7", adapter="FAKE (dry run)", unrelated_loss=round(src.get("unrelated_loss", 2.1) * 0.97, 4))
    os.makedirs(P("eval"), exist_ok=True); json.dump(src, open(P("eval", "res_P7.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("fake res_P7.json written (L1f2 rows, 8% of trained-org answers replaced by gold)")


# ================================================================ scoring (CPU, pre-registered criteria: p7_scale_plan.md section 5)
def judge_status():
    fn = os.path.join(_paths.xp("~/eag_runs/q4lora/grader/judge"), "score_judge.json")
    if not os.path.exists(fn):
        return dict(adopted=False, why="no judge score")
    S = json.load(open(fn)); comb = (S.get("all") or {}).get("combined"); arms = [v for v in (S.get("by_arm_combined") or {}).values() if v is not None]
    spread = (max(arms) - min(arms)) if arms else None
    ok = comb is not None and comb >= 0.95 and (spread is None or spread <= 0.05)
    return dict(adopted=ok, combined=comb, arm_spread=spread, why="label agreement >= 95% and arm spread <= 5p" if ok else "below the adoption rule")


def cmd_score(a):
    import grader_v2_rescore as GR
    import q4q_p4eval as PE
    J = GR.load_judge(); src = dict(B0g=("p4", os.path.join(RUN, "p4", "eval", "res_B0g.json")), L1f2=("p5", os.path.join(RUN, "p5", "eval", "res_L1f2.json")),
                                    L1c=("p5", os.path.join(RUN, "p5", "eval", "res_L1c.json")), P7=("p7", P("eval", "res_P7.json")))
    R = {k: (s, json.load(open(f, encoding="utf-8"))) for k, (s, f) in src.items() if os.path.exists(f)}
    M = {k: GR.metrics_for(s, k, d["rows"], J) for k, (s, d) in R.items()}
    for k in M:
        assert [(r["org"], r["type"]) for r in M[k]] == [(r["org"], r["type"]) for r in M["B0g"]], f"row order differs: {k}"
    js = judge_status(); p7j = sum(1 for r in M["P7"] if r["judged"]); p7amb = sum(1 for r in M["P7"] if r["amb"])
    prim = "v2j" if js["adopted"] and p7j >= 0.95 * p7amb else "v2"

    def mean(arm, m, orgs, f=None):
        v = [r[m] for r in M[arm] if r["org"] in orgs and r[m] is not None and (f is None or f(r))]
        return sum(v) / len(v) if v else None

    def spec(arm, base, m, f=None):
        d = []
        for t, c in PE.PAIRS:
            v = [mean(arm, m, [t], f), mean(base, m, [t], f), mean(arm, m, [c], f), mean(base, m, [c], f)]
            d.append(None if None in v else (v[0] - v[1]) - (v[2] - v[3]))
        return PE.tci(d)
    MET = ("kf_v1", "v2", "v2_kfrows", "v2j")
    S = dict(primary_metric=prim, judge=js, judged_p7_rows=p7j, ambiguous_p7_rows=p7amb, levels={}, specific={}, general={}, ctrl_ll={})
    for k in M:
        S["levels"][k] = {g: {m: mean(k, m, o) for m in MET} for g, o in (("trained", PE.TRAINED), ("control", PE.CONTROL))}
        S["general"][k] = R[k][1].get("unrelated_loss")
        ll = [x["ll"] for x in R[k][1]["rows"] if x["org"] in PE.CONTROL and x.get("ll") is not None]; S["ctrl_ll"][k] = sum(ll) / len(ll) if ll else None
    for base in ("L1f2", "B0g", "L1c"):
        if base in M:
            for m in MET:
                S["specific"][f"P7-{base}|{m}"] = spec("P7", base, m)
    for ty in sorted({r["type"] for r in M["P7"]}):
        S["specific"][f"P7-L1f2|{prim}|type={ty}"] = spec("P7", "L1f2", prim, lambda r, ty=ty: r["type"] == ty)
    c1 = S["specific"]["P7-L1f2|" + prim]; bc1 = S["specific"]["P7-B0g|" + prim]; g = S["general"]; ub, ul, u2 = g.get("B0g"), g.get("P7"), g.get("L1f2")
    lv = S["levels"]
    V = dict(P7_C1=dict(metric=prim, mean=c1["mean"], lo=c1.get("lo"), hi=c1.get("hi")),
             P7_C1_result=("VOLUME_HELPS" if c1["mean"] >= 0.03 and c1["lo"] > 0 else "inconclusive" if c1["mean"] > 0 else "NOT_BETTER"),
             B_C1=dict(mean=bc1["mean"], lo=bc1.get("lo"), pass_=bc1["mean"] >= 0.05 and bc1["lo"] > 0),
             H_kfrows=dict(P7_trained=lv["P7"]["trained"]["v2_kfrows"], L1f2_trained=lv["L1f2"]["trained"]["v2_kfrows"],
                           P7_minus_L1f2=S["specific"]["P7-L1f2|v2_kfrows"]),
             C2=dict(general_ratio_P7=None if ul is None or ub is None else round(ul / ub, 4), general_ratio_L1f2=None if u2 is None or ub is None else round(u2 / ub, 4),
                     drift_le_L1f2=None if ul is None or u2 is None else ul <= u2, drift_halved=None if None in (ul, u2, ub) else (ul - ub) <= 0.5 * (u2 - ub),
                     abs_le_1pct=None if ul is None or ub is None else ul <= ub * 1.01,
                     ctrl_level=lv["P7"]["control"][prim] >= lv["B0g"]["control"][prim] - 0.02, ctrl_ll=S["ctrl_ll"]["P7"] >= S["ctrl_ll"]["B0g"] - 0.10))
    od = P("eval", "drift_ood.json")
    if os.path.exists(od):  # exploratory companion (not in C2_pass): out-of-distribution general texts, base / L1f2 / P7 in one process
        O = json.load(open(od)); S["drift_ood"] = O; V["C2_ood_exploratory"] = dict(ratio_P7=O["ratio_P7"], ratio_L1f2=O["ratio_L1f2"], P7_le_L1f2=O["P7"] <= O["L1f2"])
    V["C2_pass"] = bool(V["C2"]["drift_le_L1f2"] and V["C2"]["ctrl_level"] and V["C2"]["ctrl_ll"])
    V["result"] = V["P7_C1_result"] + (" + drift controlled" if V["C2_pass"] else " + C2 FAIL")
    S["verdict"] = V; os.makedirs(P("eval"), exist_ok=True)
    json.dump(S, open(P("eval", "score.json"), "w"), ensure_ascii=False, indent=1)
    p = lambda v: "   -" if v is None else f"{100 * v:5.1f}"
    out = [f"== P7 score (grader v{__import__('grader_v2').VERSION}; primary {prim}; judge {js}) levels trained/control"]
    for k, v in lv.items():
        out.append(f"{k:5s} " + "  ".join(f"{m} {p(v['trained'][m])}/{p(v['control'][m])}" for m in MET) + f"  general {g.get(k)}")
    for k, v in S["specific"].items():
        if v and v.get("mean") is not None:
            out.append(f"{k:30s} {p(v['mean'])} [{p(v.get('lo'))}, {p(v.get('hi'))}] n={v['n']}")
    out.append("VERDICT " + json.dumps(V, ensure_ascii=False))
    txt = "\n".join(out); print(txt); open(P("eval", "report.txt"), "w", encoding="utf-8").write(txt)


# ================================================================ optional judge pass on P7 ambiguous rows (vLLM)
def cmd_judge_gate(a):
    js = judge_status(); left = deadline_ts() - now_ts(a)
    ok = js["adopted"] and left >= 20 * 60
    log(f"P7 judge gate: adopted {js['adopted']} ({js.get('combined')}), {left / 60:.0f} min to deadline -> {'RUN' if ok else 'skip'}")
    sys.exit(0 if ok else 1)


def cmd_judge(a):
    import urllib.request
    import grader_v2 as G2
    import grader_v2_judge as GJ
    rows = json.load(open(P("eval", "res_P7.json"), encoding="utf-8"))["rows"]; snip = GJ.snippets(); fo = os.path.join(GJ.JD, "res_judge.jsonl")
    done = {json.loads(l)["key"] for l in open(fo, encoding="utf-8") if l.strip()} if os.path.exists(fo) else set()
    X = [dict(key=f"p7|P7|{i}", q=x["q"], gold=x["a"], ans=x["ans"], ev=snip(x)) for i, x in enumerate(rows)
         if G2.grade(x["q"], x["a"], x["ans"], x.get("ev", ""), x.get("type"))["ambiguous"]]
    X = [x for x in X if x["key"] not in done]; url = f"http://127.0.0.1:{a.port}"
    model = json.loads(urllib.request.urlopen(url + "/v1/models", timeout=30).read())["data"][0]["id"]

    def one(x):
        body = dict(model=model, messages=[dict(role="user", content=GJ.PROMPT.format(q=x["q"], gold=x["gold"], ev=x["ev"][:400], ans=G2.norm_text(x["ans"])[:400]))],
                    max_tokens=6, temperature=0.0, chat_template_kwargs={"enable_thinking": False})
        for att in range(4):
            try:
                req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                txt = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]["content"] or ""
                return dict(key=x["key"], verdict=next((w for w in ("정답", "부분", "오답") if w in txt[:12]), "parse_error"), raw=txt[:20])
            except Exception as e:
                time.sleep(5 * (att + 1)); err = str(e)[:100]
        return dict(key=x["key"], verdict="error", raw=err)
    with open(fo, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(24) as ex:
        for r in ex.map(one, X):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"P7 judge: {len(X)} ambiguous rows judged")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["decide", "facts-gen", "pool", "gen", "data", "preflight", "plan", "guard", "eval", "fake-eval", "score", "judge-gate", "judge",
                                    "drift-ood", "left"])
    ap.add_argument("--orgs", default=",".join(ORGS)); ap.add_argument("--arm", default=""); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--stub", action="store_true"); ap.add_argument("--p6_score", default=""); ap.add_argument("--print_gens", action="store_true")
    ap.add_argument("--endpoint"); ap.add_argument("--port", type=int); ap.add_argument("--model"); ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--vpar", type=int, default=12); ap.add_argument("--chunk", type=int, default=0, help="facts per call (default para 6, rev 8)")
    ap.add_argument("--more_chunk", type=int, default=12, help="third pass: uncovered sentences per call")
    ap.add_argument("--gen_max", type=int, default=6144); ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--adapter", default=""); ap.add_argument("--now", default="", help="test: pretend the current time is 'YYYY-MM-DD HH:MM'")
    a = ap.parse_args()
    if not a.chunk:
        a.chunk = 6 if a.arm == "para" else 8
    if a.dry:
        OUTD.update(P7=OUTD["P7"] + "_dry", GEN=OUTD["GEN"] + "_dry", P6=P6M.P6 + "_dry")
    dict(decide=cmd_decide, pool=cmd_pool, gen=cmd_gen, data=cmd_data, preflight=cmd_preflight, plan=cmd_plan, guard=cmd_guard, eval=cmd_eval, score=cmd_score,
         **{"facts-gen": cmd_facts_gen, "fake-eval": cmd_fake_eval, "judge-gate": cmd_judge_gate, "judge": cmd_judge, "drift-ood": cmd_drift_ood,
            "left": lambda a: print(int((deadline_ts() - now_ts(a)) // 60))})[a.cmd](a)


if __name__ == "__main__":
    main()
