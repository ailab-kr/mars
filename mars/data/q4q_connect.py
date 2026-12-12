"""QUALITY lane (12-10, P5 arm L1c '연결·갱신 학습', memwork/strategy/p5_plan.md section 7): study by connecting and updating, not rote.
Reuses the VERIFIED facts of the branch's main arm (same engine run: q4q_factbind --out DIR -> DIR/_stats_<o>.json, items_<o>.jsonl),
so L1c and the main arm differ only in HOW the same facts are studied.
  (a) prior    : closed-book probe per fact (the fact's verified direct question, no document): what the model would assume.
                 prior_wrong = the probe answer lacks the fact.
  (b)+(c) read : per document (same prompt prefix as factbind) the model gets its facts + its own priors and writes
                 explain  (principle / purpose / condition in the document -> why the value follows; answer contains the value)
                 link     (connect to general knowledge it already has: analogy, cause, consequence, consistent-with / contrasts-with)
                 multihop (2+ facts of the documents combined; answer contains every value)
  (d) update   : only for prior_wrong facts: 'I'd have assumed X, but here it is Y because Z' items and contradiction traps
                 (a question resting on the common-sense assumption; the answer corrects it with Y).
verification (same style as factbind): evidence verbatim in the documents | answer contains every fact value | the value is not in the
question (multihop / update / trap) | NO invented specifics: every key-fact string (number / date / code) of the answer occurs in the
documents (update / trap: or in the model's own prior) | model support check from the evidence only ('지어냄/모순' -> drop) |
test-overlap filter (synthetic: q4_pilot rules; real: every sealed question form, in-process) | duplicates (char-F1 >= 0.85).
selection: target = the main arm's verified count per org; round-robin over facts with type order update, trap, multihop, explain, link.
  python q4q_connect.py --facts_dir memwork/selfstudy_qwen4_fb2 --out memwork/selfstudy_qwen4_fc2 --orgs s000,... --engine vllm --port 8790
Imports q4q_factbind (chat / limiter / pause-on-TIMING_EXCLUSIVE / retry / vLLM client); never starts a server."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, concurrent.futures as cf, json, os, random, re, sys, time

HERE = _paths.ROOT
import q4q_factbind as F
import strong_teach as ST
import q4_pilot as QP
import q4_spec as SP
import mem_cdist as MC

norm = F.norm
SYS = ("You are a thoughtful new employee who studies your organisation's documents by understanding them: you connect each fact to its "
       "reason and to what you already know, and you correct your own wrong assumptions. You write study items in Korean as JSON lines.")
PRIOR = ("문서를 보지 않고, 일반 상식과 이미 알고 있는 것만으로 답하세요. 모르면 가장 그럴듯한 값을 추측해서 한 문장으로 짧게 답하세요.\n질문: {q}")
TASK = ("=== 과제 ===\n위 문서 중 문서 {k}를 이해하며 공부합니다. 아래는 문서 {k}의 핵심 사실과, 문서를 읽기 전에 당신이 짐작했던 답(사전 짐작)입니다.\n{facts}\n"
        "다음 학습 문항을 만드세요. 모든 문항은 JSON 한 줄입니다.\n"
        "- explain (사실마다 1개): 문서에 적힌 원리·목적·조건·규정에서 그 값이 어떻게 나오는지 설명하게 하는 '왜/어떻게' 질문. 답은 사실 값과 그 이유를 2문장 이내로.\n"
        "- link (사실마다 1개): 그 사실을 당신이 이미 아는 일반 지식(비슷한 사례, 원인, 결과, 일반 관행과 같은 점/다른 점)과 연결하는 질문. "
        "답에는 사실 값을 넣고, 일반 지식 부분에는 새로운 숫자·날짜·이름을 지어내지 마세요.\n"
        "- multihop ({nm}개): 위 사실 2개 이상을 함께 써야 답할 수 있는 질문. 답에 쓰인 사실 값을 모두 넣으세요.\n"
        "- update (사전 짐작이 틀린 사실마다 1개): 질문은 그 값을 묻고, 답은 '보통은 X라고 생각하기 쉽지만 이 조직에서는 Y입니다. 이유: Z' 꼴. X는 사전 짐작, Y는 문서 값, Z는 문서에 적힌 이유.\n"
        "- trap (사전 짐작이 틀린 사실마다 1개): 상식적인 짐작(X)을 전제로 깔고 묻는 질문. 답은 전제가 틀렸다고 짚고 문서 값 Y를 말합니다.\n"
        "규칙:\n- 질문에는 문서를 보지 않은 사람도 알 수 있게 조직·제도·문서의 고유 명칭을 넣고, '이 문서' 같은 표현은 쓰지 마세요.\n"
        "- multihop·update·trap 질문에는 답이 되는 사실 값을 쓰지 마세요.\n"
        "- 근거(ev)는 문서 문장을 글자 그대로 복사한 연속 구절(10~120자) 목록입니다.\n- 마크다운과 다른 텍스트는 쓰지 마세요.\n"
        '형식: {{"type": "explain|link|multihop|update|trap", "fids": [사실 번호], "q": "질문", "a": "답", "ev": ["근거 구절", ...]}}\n')
SUPPORT = ("아래 근거 구절만 보고 판단하세요.\n근거:\n{ev}\n\n학습 문항\n질문: {q}\n답: {a}\n\n"
           "답이 근거와 모순되거나, 근거에 없는 이 조직의 구체 사실(숫자·날짜·이름·규정)을 지어냈으면 '예', 아니면 '아니오'라고만 답하세요. "
           "일반 상식(조직 밖의 일반적인 지식)을 덧붙인 것은 지어낸 것이 아닙니다.")
TYPES = ("update", "trap", "multihop", "explain", "link")


def load_facts(o, a):
    S = json.load(open(os.path.join(a.facts_dir, f"_stats_{o}.json"), encoding="utf-8"))
    facts = [x for x in S["facts"] if not x.get("bad")]
    dq = {}  # probe question per fact: kept direct > kept vague/keyword > any direct candidate not dropped for test overlap
    rank = lambda c: (0 if c["form"] == "direct" and "drop" not in c else 1 if c["form"] in ("vague", "keyword") and "drop" not in c
                      else 2 if c["form"] == "direct" and c.get("drop") != "test_overlap" else None)
    for l in open(os.path.join(a.facts_dir, f"items_{o}.jsonl"), encoding="utf-8"):
        if l.strip():
            c = json.loads(l)
            if c.get("fid") is not None and c.get("q") and rank(c) is not None and rank(c) < dq.get(c["fid"], (9, ""))[0]:
                dq[c["fid"]] = (rank(c), c["q"])
    for x in facts:
        x["dq"] = dq.get(x["fid"], (9, None))[1]
    return facts


def target_of(o, a):
    fn = os.path.join(a.facts_dir, "verified", f"selfstudy_{o}.jsonl")
    return sum(1 for l in open(fn, encoding="utf-8") if l.strip()) if os.path.exists(fn) else a.target


def gen_org(o, a, log):
    src = (F.real_source if a.corpus == "real" else F.synth_source)(o, argparse.Namespace(**{**vars(a), "fact_split": 1, "cross_calls": 0}))
    D, T, calls = src; ND = {k: norm(x) for k, x in D.items()}; ALL = " ".join(ND.values())
    heads = {dk: p.split("=== 과제 ===")[0] for key, p, dk in calls if key.startswith("fact")}
    raw = os.path.join(a.out, "_dry" if a.dry_run else "", "raw"); os.makedirs(raw, exist_ok=True); out_dir = os.path.dirname(raw)
    facts = [x for x in load_facts(o, a) if x["d"] in heads]
    if a.dry_run:
        facts = facts[:8]
    # (a) prior: closed-book probe (cached)
    pf = os.path.join(raw, f"{o}_prior.jsonl"); P = {}
    if os.path.exists(pf):
        P = {j["fid"]: j["prior"] for j in (json.loads(l) for l in open(pf, encoding="utf-8") if l.strip())}
    todo = [x for x in facts if x["dq"] and x["fid"] not in P]

    def probe(x):
        txt, _ = F.chat(PRIOR.format(q=x["dq"]), 96, 0.0, log, sys_=None)
        return x, txt
    with cf.ThreadPoolExecutor(a.vpar) as ex:
        for x, txt in ex.map(probe, todo):
            if txt is not None:
                P[x["fid"]] = txt
                with open(pf, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(fid=x["fid"], prior=txt), ensure_ascii=False) + "\n")
    for x in facts:
        x["prior"] = P.get(x["fid"]); x["prior_wrong"] = x["prior"] is not None and not F.has_fact(x["prior"], x["f"])
    # (b)+(c)+(d): per document, facts in chunks of --chunk
    jobs = []
    for d in sorted(heads):
        L = [x for x in facts if x["d"] == d]
        for ci in range(0, len(L), a.chunk):
            jobs.append((d, ci // a.chunk, L[ci:ci + a.chunk]))

    def gen(job):
        d, ci, L = job; rf = os.path.join(raw, f"{o}_c{d}_{ci}.txt")
        if os.path.exists(rf):
            return open(rf, encoding="utf-8").read()
        fl = "\n".join(f"[{x['fid']}] 사실: {x['f']} | 근거: {x['ev']} | 사전 짐작: {(x['prior'] or '(없음)')[:120]} | 짐작 {'틀림' if x['prior_wrong'] else '맞음 또는 없음'}" for x in L)
        txt, cost = F.chat(heads[d] + TASK.format(k=1 if a.corpus == "real" else d, facts=fl, nm=max(2, len(L) // 3)), a.gen_max, a.temp, log, sys_=SYS)
        if txt is not None:
            open(rf, "w", encoding="utf-8").write(txt); print(f"  {o} c{d}_{ci}: out {cost['out_tok']} tok {cost['sec']}s finish {cost['finish']}", flush=True)
        return txt
    with cf.ThreadPoolExecutor(max(1, len(jobs))) as ex:
        TXT = list(ex.map(gen, jobs))
    FI = {x["fid"]: x for x in facts}; cand = []
    for (d, ci, L), txt in zip(jobs, TXT):
        for j in F.jlines(txt):
            fids = [f for f in (j.get("fids") or []) if isinstance(f, int) and f in FI]
            if isinstance(j.get("q"), str) and isinstance(j.get("a"), str) and str(j.get("type")) in TYPES:
                cand.append(dict(org=o, type=str(j["type"]), fids=fids, q=j["q"].strip(), a=j["a"].strip(),
                                 ev=[str(e) for e in (j.get("ev") or []) if isinstance(e, str)], call=f"c{d}_{ci}"))
    St = collections.Counter(facts=len(facts), probed=sum(x["prior"] is not None for x in facts), prior_wrong=sum(x["prior_wrong"] for x in facts),
                             candidates=len(cand))

    def det(c):
        if not c["fids"]:
            return "no_fact_ref"
        if c["type"] == "multihop" and len(c["fids"]) < 2:
            return "multihop_one_fact"
        if c["type"] in ("update", "trap") and not all(FI[f]["prior_wrong"] for f in c["fids"]):
            return "update_without_wrong_prior"
        if F.HAN.search(c["q"] + c["a"]):
            return "han_chars"
        evs = [e for e in c["ev"] if len(norm(e)) >= 6 and norm(e) in ALL]
        if not evs:
            return "ev_not_found"
        c["ev_ok"] = list(dict.fromkeys(evs + [FI[f]["ev"] for f in c["fids"]]))
        if not all(F.has_fact(c["a"], FI[f]["f"]) for f in c["fids"]):
            return "answer_misses_fact"
        if c["type"] in ("multihop", "update", "trap") and any(F.has_fact(c["q"], FI[f]["f"]) for f in c["fids"]):
            return "fact_in_question"
        allowed = ALL + " " + " ".join(norm(FI[f]["prior"] or "") for f in c["fids"] if c["type"] in ("update", "trap"))
        if any(norm(k) not in allowed for k in SP.keyfacts(c["a"])):
            return "invented_specific"
        return None
    if a.corpus == "real":
        SQ = F.SEALED_Q if F.SEALED_Q else F.SEALED_Q.extend(F.sealed_questions()) or F.SEALED_Q
        overlap = lambda q: (lambda k: k in SQ or any(ST.charf1(k, s) >= 0.8 for s in SQ))(MC.nrm(q).replace(" ", ""))
    else:
        allq = {MC.nrm(r["q"]) for r in MC.test_qs(MC.ORGS)}; tqo = QP.org_test_questions(o)
        overlap = lambda q: MC.nrm(q) in allq or QP.near_test(q, tqo)
    seen = []
    for c in cand:
        r = det(c)
        if not r:
            k = MC.nrm(c["q"])
            r = "test_overlap" if overlap(c["q"]) else "dup" if any(k == s or ST.charf1(k, s) >= 0.85 for s in seen) else None
            if not r:
                seen.append(k)
        if r:
            c["drop"] = r
    # model support check (cached)
    sf = os.path.join(raw, f"{o}_support.jsonl"); SC = {}
    if os.path.exists(sf):
        SC = {j["k"]: j["v"] for j in (json.loads(l) for l in open(sf, encoding="utf-8") if l.strip())}
    key = lambda c: c["q"] + "|" + c["a"]

    def sup(c):
        if key(c) in SC:
            return c, SC[key(c)]
        txt, _ = F.chat(SUPPORT.format(ev="\n".join("- " + e for e in c["ev_ok"]), q=c["q"], a=c["a"]), 8, 0.0, log, sys_=None)
        v = None if txt is None else ("invented" if txt.strip().startswith("예") else "ok" if "아니" in txt else None)
        if v:
            with ST.LOCK:
                with open(sf, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(k=key(c), v=v), ensure_ascii=False) + "\n")
        return c, v
    with cf.ThreadPoolExecutor(a.vpar) as ex:
        for c, v in ex.map(sup, [c for c in cand if "drop" not in c]):
            if v != "ok":
                c["drop"] = "support_" + (v or "error")
    St.update("drop_" + c["drop"] if "drop" in c else "kept_" + c["type"] for c in cand)
    # selection: round-robin over types, each type's items in fact order
    target = a.target_dry if a.dry_run else target_of(o, a); kept = [c for c in cand if "drop" not in c]
    Qs = {t: [c for c in kept if c["type"] == t] for t in TYPES}; sel = []
    while len(sel) < target and any(Qs.values()):
        for t in TYPES:
            if Qs[t] and len(sel) < target:
                sel.append(Qs[t].pop(0))
    out = [dict(i=i, org=o, q=c["q"], a=c["a"], t=c["type"], form=c["type"], f=[FI[f]["f"] for f in c["fids"]], kf=any(FI[f]["kf"] for f in c["fids"]),
                prior_wrong=any(FI[f]["prior_wrong"] for f in c["fids"]), teacher="qwen4_connect", ev=c["ev_ok"]) for i, c in enumerate(sel)]
    S = dict(org=o, target=target, selected=len(out), types=dict(collections.Counter(x["t"] for x in out)),
             facts_covered=len({f for c in sel for f in c["fids"]}), prior_wrong_rate=round(St["prior_wrong"] / max(1, St["probed"]), 3),
             pass_rate=round(len(kept) / max(1, len(cand)), 3), counts=dict(St))
    with open(os.path.join(out_dir, f"items_{o}.jsonl"), "w", encoding="utf-8") as fo:
        for c in cand:
            fo.write(json.dumps(c, ensure_ascii=False) + "\n")
    os.makedirs(os.path.join(out_dir, "verified"), exist_ok=True)
    with open(os.path.join(out_dir, "verified", f"selfstudy_{o}.jsonl"), "w", encoding="utf-8") as fo:
        for x in out:
            fo.write(json.dumps(x, ensure_ascii=False) + "\n")
    json.dump(dict(stats=S, facts=facts), open(os.path.join(out_dir, f"_stats_{o}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{o} connect: {json.dumps(S, ensure_ascii=False)}", flush=True)
    return S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--orgs", required=True); ap.add_argument("--facts_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", dest="dry_run", action="store_true"); ap.add_argument("--corpus", choices=["synth", "real"], default="synth")
    ap.add_argument("--engine", choices=["llama", "vllm"], default="vllm"); ap.add_argument("--endpoint"); ap.add_argument("--port", type=int); ap.add_argument("--model")
    ap.add_argument("--concurrency", type=int, default=12); ap.add_argument("--vpar", type=int, default=12); ap.add_argument("--chunk", type=int, default=12)
    ap.add_argument("--target", type=int, default=160); ap.add_argument("--target-dry", dest="target_dry", type=int, default=30)
    ap.add_argument("--temp", type=float, default=0.5); ap.add_argument("--gen-max", dest="gen_max", type=int, default=6144)
    ap.add_argument("--part_max", type=int, default=8000); ap.add_argument("--nfact", type=int, default=16); ap.add_argument("--ncross", type=int, default=0)
    ap.add_argument("--offline", action="store_true"); a = ap.parse_args()
    a.facts_dir = os.path.abspath(a.facts_dir if not a.dry_run or os.path.exists(os.path.join(a.facts_dir, "_stats_" + a.orgs.split(",")[0] + ".json")) else os.path.join(a.facts_dir, "_dry"))
    a.out = os.path.abspath(a.out); os.makedirs(a.out, exist_ok=True)
    if a.corpus == "synth" and not (a.dry_run or a.offline):  # 12-11 preflight (p5_plan.md section 8): scripts + inputs of the whole L1c stage
        import preflight as PFL
        if not PFL.stage("l1c_gen"):
            sys.exit(3)
    if a.endpoint or a.port:
        ST.Q4_URL = (a.endpoint or f"http://127.0.0.1:{a.port}").rstrip("/")
    F.ENGINE["name"] = a.engine; F.LIM.lo = F.LIM.hi = a.concurrency
    if a.offline:
        F.server_ok = lambda: True
    if a.engine == "vllm":
        import urllib.request
        F.ENGINE["model"] = a.model or json.loads(urllib.request.urlopen(ST.Q4_URL + "/v1/models", timeout=30).read())["data"][0]["id"]
    log = os.path.join(a.out, "_cost.jsonl"); R = []
    with cf.ThreadPoolExecutor(len(a.orgs.split(","))) as ex:
        futs = {o: ex.submit(gen_org, o, a, log) for o in a.orgs.split(",")}
        for o, f in futs.items():
            try:
                R.append(f.result())
            except Exception as e:
                print(f"{o} FAILED {e!r}", flush=True)
    json.dump(R, open(os.path.join(a.out, "_dry" if a.dry_run else "", "_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if not (a.dry_run or a.offline):
        eng = f"vLLM NVFP4 ({F.ENGINE['model']})" if a.engine == "vllm" else "llama.cpp UD-Q4_K_M GGUF"
        with open(_paths.xp("~/eag_runs/q4lora/ENGINE_MANIFEST.txt"), "a", encoding="utf-8") as f:
            for r in R:
                f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} q4q_connect {r['org']} -> {a.out} : {eng}, {r['selected']} items\n")
    if len(R) < len(a.orgs.split(",")):
        sys.exit(1)


if __name__ == "__main__":
    main()
