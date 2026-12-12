"""P6 '자료 정리 방식' screening (memwork/strategy/p6_data_format_plan.md). Same studied facts, same item budget, same steps;
only the ORGANISATION of the study items differs. CPU parts are runnable now; gen needs the vLLM server; eval needs the GPUs.
  pool   (CPU)  fact pool from the P5 fb2 run (vLLM, verified): kf facts, value unique in the org, >= 4 verified forms.
                Per fact one generator-style item is held out as dev (part h). Facts are split per org x document into
                S (studied) / C (control: never trained in any arm). -> ~/eag_runs/q4lora/p6/pool.json, dev/dev_v2h.jsonl
  gen    (vLLM) --arm devx | para | rev | ctx | conn   (conn = q4q_connect run restricted to S facts; serves A3 and A4)
                -> memwork/selfstudy_p6/<arm>/cand_<o>.jsonl (+ raw/ cache). --stub = offline dry run (no server, no GPU).
  devx   (CPU)  verified examiner questions -> dev/dev_v2x.jsonl (2 forward per pool fact + 1 reverse per S fact)
  data   (CPU)  --arm A0|A0s1|A1|A2|A3|A4|A5|A0R -> p6/train_<arm>.jsonl + .flags + data_<arm>.json
  eval   (GPU)  --arm X [--adapter DIR] : dev_v2 rows (h + x), greedy 64, B0g prompt, + unrelated-text loss
  score  (CPU)  DiD vs A0 (studied - control), fact-cluster bootstrap, pre-registered promotion rule -> p6/screen/score.json
Never reads memwork/test, memwork/grade, sealed/. Imports q4q_factbind / q4q_connect / strong_teach / q4_pilot / mem_cdist, edits none."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, concurrent.futures as cf, hashlib, json, math, os, random, re, sys, time

HERE = _paths.ROOT
import mem_cdist as MC
import q4_pilot as QP
import q4_spec as SP
import strong_teach as ST
import q4q_factbind as F

FB2 = os.path.join(HERE, "memwork", "selfstudy_qwen4_fb2"); GEN = os.path.join(HERE, "memwork", "selfstudy_p6")
RUN = _paths.xp("~/eag_runs/q4lora"); P6 = os.path.join(RUN, "p6"); DEV = os.path.join(RUN, "dev")
ORGS = [f"s{2 * k:03d}" for k in range(15)]
SEED = "p6-pool-2026-12-11"; BUDGET = 4; EPOCHS = 3; REPLAY = 0.075
MAX_CLUSTER = 6  # entangled facts (a value repeated across many evidence sentences) leave the pool: they cannot be split cleanly
DRILL_PREF = ["direct", "vague", "keyword", "cloze", "reverse", "why"]   # 2 drills of the mixed arms
A0_ORDER = list(F.FORMS)                                                   # = factbind selection order (direct, cloze, reverse, vague, keyword, why)
HOLD_PREF = ["keyword", "vague", "direct"]                                 # dev part h (keyword first so A0 keeps its vague drills, like L1f)
STYLES = ["exact", "para", "vague", "keyword"]
FIXED = "--dense_bf16 --no_pad_mask --anchor_cache 32"
norm = F.norm
OUTD = dict(P6=P6, DEV=DEV, GEN=GEN)  # --dry rewrites these


def jl(fn):
    return [json.loads(l) for l in open(fn, encoding="utf-8") if l.strip()] if os.path.exists(fn) else []


def wjl(fn, rows):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()


def kf_in(text, f):
    """value present with digit boundaries ('3명' is not found inside '13명'); non-key-fact values: exact normalized span"""
    t = norm(text); K = SP.keyfacts(f)
    if not K:
        return norm(f) in t
    pat = lambda k: (r"(?<![0-9])" if k[:1].isdigit() else "") + re.escape(k) + (r"(?![0-9])" if k[-1:].isdigit() else "")
    return all(re.search(pat(norm(k)), t) for k in K)


def ctrl_in(text, f):
    """control-value leak = the control fact's FULL value string (digit boundaries), not its generic key-fact pieces like '2회'"""
    v = norm(f)
    pat = (r"(?<![0-9])" if v[:1].isdigit() else "") + re.escape(v) + (r"(?![0-9])" if v[-1:].isdigit() else "")
    return len(v) >= 2 and re.search(pat, norm(text)) is not None


def near(q, pool, thr=0.8):
    c = MC.nrm(q).replace(" ", "")
    return any(c == p or MC.f1(list(c), list(p)) >= thr for p in pool)


# ================================================================ pool (CPU)
def cmd_pool(a):
    allq = {MC.nrm(r["q"]) for r in MC.test_qs(MC.ORGS)}; P = dict(meta=dict(seed=SEED, src=FB2, created=time.strftime("%F %T")), orgs={})
    devh, st = [], collections.Counter()
    for o in a.orgs.split(","):
        S0 = json.load(open(os.path.join(FB2, f"_stats_{o}.json"), encoding="utf-8")); T = F.titles(MC.docs_of(o))
        facts = {x["fid"]: x for x in S0["facts"] if not x.get("bad")}
        vals = collections.Counter(norm(x["f"]) for x in facts.values()); tqo = QP.org_test_questions(o)
        kept = collections.defaultdict(dict)
        for c in jl(os.path.join(FB2, f"items_{o}.jsonl")):
            if "drop" not in c and c.get("fid") is not None and c["form"] != "cross" and c.get("q"):
                kept[c["fid"]].setdefault(c["form"], dict(form=c["form"], q=c["q"], a=c["a"]))
        elig, seen = [], set()
        for fid, x in sorted(facts.items()):
            K = kept.get(fid, {})
            if not (x.get("kf") and vals[norm(x["f"])] == 1 and len(K) >= 4):
                continue
            h = next((K[m] for m in HOLD_PREF if m in K and MC.nrm(K[m]["q"]) not in allq and not QP.near_test(K[m]["q"], tqo)
                      and MC.nrm(K[m]["q"]) not in seen), None)
            if h is None:
                st["no_holdout"] += 1; continue
            seen.add(MC.nrm(h["q"])); rest = [K[m] for m in A0_ORDER if m in K and m != h["form"]]
            elig.append(dict(fid=fid, d=x["d"], f=x["f"], ev=x["ev"], title=T.get(x["d"], ""), hold=h, rest=rest))
        # facts that share an evidence sentence or whose value occurs in the other's evidence go to the SAME group
        # (otherwise a studied fact's cloze / answer would show a control value); union-find over the eligible facts
        par = list(range(len(elig)))
        fnd = lambda i: i if par[i] == i else fnd(par[i])
        for i in range(len(elig)):
            for j in range(i + 1, len(elig)):
                x, y = elig[i], elig[j]
                ex, ey, fx, fy = norm(x["ev"]), norm(y["ev"]), norm(x["f"]), norm(y["f"])
                if ex == ey or ex in ey or ey in ex or (len(fy) >= 3 and fy in ex) or (len(fx) >= 3 and fx in ey):
                    par[fnd(i)] = fnd(j)
        cl = collections.defaultdict(list)
        for i, e in enumerate(elig):
            cl[fnd(i)].append(e)
        big = [L for L in cl.values() if len(L) > MAX_CLUSTER]; st["dropped_big_cluster_facts"] += sum(map(len, big))
        Ls = sorted([L for L in cl.values() if len(L) <= MAX_CLUSTER], key=lambda L: min(e["fid"] for e in L)); random.Random(f"{SEED}|{o}").shuffle(Ls)
        Ls.sort(key=lambda L: -len(L))  # big clusters first (stable after the seeded shuffle), each to the smaller group -> balanced
        S, C = [], []
        for L in Ls:
            (S if len(S) <= len(C) else C).extend(L)
        st["clusters_multi"] += sum(1 for L in cl.values() if len(L) > 1)
        if a.limit_facts:
            S, C = S[:a.limit_facts], C[:a.limit_facts]
        for g, L in (("S", S), ("C", C)):
            for e in L:
                devh.append(dict(org=o, fid=e["fid"], grp=g, part="h", kind="fwd", style=e["hold"]["form"], q=e["hold"]["q"], a=e["hold"]["a"], f=e["f"]))
        for e in S:
            A = e["rest"][:BUDGET]
            while len(A) < BUDGET:  # 3 remaining forms -> the first form repeated (exposure count kept equal; flagged)
                A.append(dict(A[0], dup=True))
            e["A0"] = A
        P["orgs"][o] = dict(S=S, C=C, titles=T)
        st[f"S_{o}"] = len(S); st[f"C_{o}"] = len(C); st["S"] += len(S); st["C"] += len(C); st["eligible"] += len(elig)
    os.makedirs(OUTD["P6"], exist_ok=True); P["meta"]["stats"] = dict(st)
    json.dump(P, open(os.path.join(OUTD["P6"], "pool.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sha = wjl(os.path.join(OUTD["DEV"], "dev_v2h.jsonl"), devh)
    print(f"pool: S {st['S']} C {st['C']} facts (eligible {st['eligible']}), dev_v2h {len(devh)} rows sha256 {sha[:16]}; {dict(st)}")


def cmd_pool_full(a):
    """confirm scale (section 6 of the plan): S = every fact the P5 L1f2 file covers, A0 = that fact's L1f2 items in file order,
    cross items kept aside (appended unchanged); no control facts (confirm uses the odd orgs), no dev hold-out."""
    P = dict(meta=dict(src=os.path.join(FB2, "verified"), created=time.strftime("%F %T"), full=True), orgs={}); st = collections.Counter()
    for o in a.orgs.split(","):
        S0 = json.load(open(os.path.join(FB2, f"_stats_{o}.json"), encoding="utf-8")); T = F.titles(MC.docs_of(o))
        key = {(norm(x["f"]), norm(x["ev"])): x for x in S0["facts"] if not x.get("bad")}; S, cross, byf = [], [], collections.OrderedDict()
        for j in jl(os.path.join(FB2, "verified", f"selfstudy_{o}.jsonl")):
            if j["form"] == "cross":
                cross.append(dict(q=j["q"], a=j["a"])); continue
            x = key.get((norm(j["f"][0]), norm(j["ev"][0]["s"])))
            if x is None:
                st["unmatched"] += 1; cross.append(dict(q=j["q"], a=j["a"])); continue  # kept unchanged, like cross
            byf.setdefault(x["fid"], (x, []))[1].append(dict(form=j["form"], q=j["q"], a=j["a"]))
        for fid, (x, A) in byf.items():
            S.append(dict(fid=fid, d=x["d"], f=x["f"], ev=x["ev"], title=T.get(x["d"], ""), A0=A))
        P["orgs"][o] = dict(S=S, C=[], titles=T, cross=cross); st["S"] += len(S); st["items"] += sum(len(e["A0"]) for e in S) + len(cross)
    os.makedirs(OUTD["P6"], exist_ok=True); P["meta"]["stats"] = dict(st)
    json.dump(P, open(os.path.join(OUTD["P6"], "pool.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"full pool: {dict(st)}")


def load_pool():
    return json.load(open(os.path.join(OUTD["P6"], "pool.json"), encoding="utf-8"))


def fact_lines(L):
    return "\n".join(f"[{e['fid']}] 사실: {e['f']} | 근거: {e['ev']}" + (f" | {e['tag']}" if e.get("tag") else "") for e in L)


# ================================================================ generation (vLLM)
SYS_EXAM = "You are an examiner who writes Korean test questions about an organisation's internal documents. You never see the study material other people wrote. Output JSON lines only."
SYS_STUDY = "You are a diligent employee who studies your organisation's documents and writes your own study items in Korean, as JSON lines."
EXAM = ("=== 과제 ===\n당신은 이 조직의 업무 지식을 확인하는 시험 출제자입니다. 아래는 문서 {k}의 사실 목록입니다.\n{facts}\n"
        "사실마다 아래 표시된 질문을 만드세요.\n"
        "- fwd1, fwd2: 사실 값을 묻는 질문. 각 사실 줄에 적힌 스타일을 따르세요. exact = 정확한 명칭을 쓴 정식 질문, para = 문서와 다른 단어로 바꿔 묻는 질문, "
        "vague = 기억이 흐릿한 사람이 묻는 구어체 질문, keyword = 3~6단어 검색어 조각.\n"
        "- rev: 줄에 'rev'가 있는 사실만. 사실 값을 질문에 그대로 넣고, 그 값이 무엇(어떤 항목·사람·일·때)에 해당하는지 묻는 질문.\n"
        "규칙:\n- 질문만 보고도 어느 조직·제도·문서에 관한 것인지 알 수 있게 고유 명칭을 넣으세요. '이 문서' 같은 표현은 쓰지 마세요.\n"
        "- fwd 질문에는 사실 값을 쓰지 마세요. 문서 문장을 그대로 베끼지 말고 자기 말로 쓰세요.\n"
        "- 답(a)은 사실 값을 문서에 적힌 그대로 담은 짧은 한 문장입니다(rev는 그 항목을 짧게).\n"
        '형식: {{"fid": 번호, "kind": "fwd1|fwd2|rev", "q": "질문", "a": "답"}}\n')
PARA = ("=== 과제 ===\n아래는 문서 {k}에서 외울 사실입니다.\n{facts}\n"
        "사실마다 같은 값을 묻는 서로 다른 질문 6개와 각각의 답을 만드세요. 6개의 말투와 관점이 겹치지 않게 하세요:\n"
        "1 정식 명칭으로 묻기, 2 다른 단어로 바꿔 묻기, 3 기억을 더듬는 구어체, 4 3~6단어 키워드 조각, 5 다른 입장(학부모·신입 직원·외부 업체 등)에서 묻기, "
        "6 상황을 주고 묻기('…하려면 …은?').\n"
        "- 질문에는 사실 값을 쓰지 마세요. 질문만 보고도 어느 조직·제도에 관한 것인지 알 수 있게 고유 명칭을 넣으세요.\n"
        "- 답도 매번 다른 말투로 쓰되, 사실 값을 문서에 적힌 그대로 답의 앞부분(20자 이내)에 넣으세요. 마크다운은 쓰지 마세요.\n"
        '형식: {{"fid": 번호, "style": 1~6, "q": "질문", "a": "답"}}\n')
REV = ("=== 과제 ===\n아래는 문서 {k}에서 외울 사실입니다.\n{facts}\n"
       "사실마다 거꾸로 묻는 질문 2개를 만드세요. 두 질문 모두 사실 값을 문서에 적힌 그대로 질문에 넣습니다.\n"
       "- r1: 그 값이 무엇의 값인지(어떤 항목·규정·대상인지) 묻기. 예: '다솜초 통학버스에서 월 7,600,000원은 무엇의 금액인가?'\n"
       "- r2: 값과 상황을 주고 주체·때·장소·일을 묻기. 예: '다솜초에서 12:10에 급식 지도를 시작하는 사람은?'\n"
       "- 답(a)은 질문이 묻는 항목을 짧게 쓰고, 사실 값은 답에 다시 쓰지 마세요. 마크다운은 쓰지 마세요.\n"
       '형식: {{"fid": 번호, "kind": "r1|r2", "q": "질문", "a": "답"}}\n')
CTX = ("=== 과제 ===\n아래는 문서 {k}(「{title}」)에서 외울 사실입니다.\n{facts}\n"
       "이 사실들을 문서의 구조 속에서 공부하는 문항을 만드세요.\n"
       "- summary (1개): 「{title}」의 요점을 묻고, 위 사실 값 2~5개를 문서 흐름대로 엮은 2~3문장(150자 이내)으로 답하기.\n"
       "- section (사실마다 1개): 그 사실이 들어 있는 절·항목의 내용을 묻고, 사실 값과 그 값이 적용되는 대상·조건·때를 함께 1~2문장으로 답하기.\n"
       "규칙:\n- 답에는 위 목록의 사실 값만 구체 값(숫자·날짜·시각·금액·코드)으로 쓰세요. 목록에 없는 구체 값은 쓰지 마세요.\n"
       "- 질문에는 사실 값을 쓰지 마세요. 고유 명칭을 넣고, '이 문서' 같은 표현은 쓰지 마세요. 마크다운은 쓰지 마세요.\n"
       '형식: {{"kind": "summary|section", "fids": [사실 번호], "q": "질문", "a": "답"}}\n')
SUPPORT = ("아래 근거 구절만 보고 판단하세요.\n근거:\n{ev}\n\n학습 문항\n질문: {q}\n답: {a}\n\n"
           "답이 근거와 모순되거나, 근거에 없는 구체 사실(숫자·날짜·이름·규정)을 지어냈으면 '예', 아니면 '아니오'라고만 답하세요.")


def stub_chat(prompt_user, max_tok, temp, log, sys_=None, budget_s=0):
    """offline dry run: deterministic fake model built from the fact lines of the prompt (exercises parsing + verification only)"""
    P = prompt_user; L = re.findall(r"\[(\d+)\] 사실: (.+?) \| 근거: ([^|\n]+)", P)
    if P.startswith("아래 근거 구절") and "학습 문항" not in P:  # re-answer
        return "근거: " + re.findall(r"\[근거 1\] (.+)", P)[0], {}
    if "두 답이" in P:
        return "같음", {}
    if P.startswith("아래 근거 구절만 보고"):
        return "아니오", {}
    if P.startswith("문서를 보지 않고"):
        return "아마 3일 정도일 것입니다.", {}
    out = []
    for fid, f, ev in L:
        fid = int(fid); f = f.strip(); ctx = ev.replace(f, " ").strip()  # evidence without the value: distinct per fact
        if "시험 출제자" in P:
            out += [dict(fid=fid, kind="fwd1", q=f"{ctx[:40]} — 여기서 정해진 값은?", a=f"{f}입니다."),
                    dict(fid=fid, kind="fwd2", q=f"그거 뭐였더라, {ctx[-40:]} 부분?", a=f"{f}이에요.")]
            if "rev" in P.split(f"[{fid}]")[1].split("\n")[0]:
                out.append(dict(fid=fid, kind="rev", q=f"{f}은 무엇의 값인가요? ({ctx[:20]})", a=ctx[:30]))
        elif "같은 값을 묻는 서로 다른 질문 6개" in P:
            out += [dict(fid=fid, style=s, q=["정식으로 묻습니다: ", "바꿔 말하면 ", "그거 있잖아 ", "키워드 ", "신입 직원인데 ", "만약 "][s - 1] + ctx[s * 3:s * 3 + 40] + "?",
                         a=f"{f} 입니다 (스타일 {s}).") for s in range(1, 7)]
        elif "거꾸로 묻는 질문" in P:
            out += [dict(fid=fid, kind=k, q=f"{f}은 무엇의 값인가요? {k} {ctx[:30]}", a=ctx[:30]) for k in ("r1", "r2")]
        elif "구조 속에서" in P:
            out.append(dict(kind="section", fids=[fid], q=f"우리 조직 문서의 해당 절({fid})에는 무엇이 적혀 있나요?", a=f"{ev.strip()}"))
        elif "이해하며 공부합니다" in P:
            out += [dict(type="explain", fids=[fid], q=f"왜 그 값({fid})이 정해졌나요?", a=f"{f}입니다. {ev.strip()}", ev=[ev.strip()]),
                    dict(type="link", fids=[fid], q=f"일반적인 관행과 비교하면 사실 {fid}은?", a=f"{f}로, 일반 관행과 비슷합니다.", ev=[ev.strip()]),
                    dict(type="update", fids=[fid], q=f"사실 {fid}의 값은 보통 얼마로 생각하나요?", a=f"보통은 3일이라고 생각하기 쉽지만 이 조직에서는 {f}입니다. 이유: {ev.strip()}", ev=[ev.strip()])]
    if "구조 속에서" in P and len(L) >= 2:
        out.append(dict(kind="summary", fids=[int(L[0][0]), int(L[1][0])], q="이 문서의 요점은?", a=f"{L[0][1].strip()}이고 {L[1][1].strip()}입니다."))
    if "이해하며 공부합니다" in P and len(L) >= 2:
        out.append(dict(type="multihop", fids=[int(L[0][0]), int(L[1][0])], q="두 규정을 함께 보면 무엇인가요?", a=f"{L[0][1].strip()}과 {L[1][1].strip()}입니다.", ev=[L[0][2].strip(), L[1][2].strip()]))
    return "\n".join(json.dumps(x, ensure_ascii=False) for x in out), dict(out_tok=0, sec=0, finish="stub")


def setup_engine(a):
    if a.stub:
        F.chat = stub_chat; F.server_ok = lambda: True; return
    if a.endpoint or a.port:
        ST.Q4_URL = (a.endpoint or f"http://127.0.0.1:{a.port}").rstrip("/")
    F.ENGINE["name"] = "vllm"; F.LIM.lo = F.LIM.hi = a.concurrency
    import urllib.request
    F.ENGINE["model"] = a.model or json.loads(urllib.request.urlopen(ST.Q4_URL + "/v1/models", timeout=30).read())["data"][0]["id"]


def reanswer(ev_list, q, need=None, ref=None, log=None):
    """from the evidence only: need = value(s) that must appear (forward); ref = reference answer for reverse (F1 >= 0.5 or judge)"""
    ev = "\n".join(f"[근거 {i + 1}] {e}" for i, e in enumerate(ev_list))
    ra, _ = F.chat(ST.REANS.format(ev=ev, q=q), 160, 0.0, log, sys_=None)
    if ra is None:
        return "reanswer_error"
    if ra.strip().startswith(ST.NONE):
        return "evidence_insufficient"
    if need is not None:
        return None if all(F.has_fact(ra, v) for v in need) else "reanswer_misses_fact"
    if ST.charf1(ra, ref) >= 0.5:
        return None
    j, _ = F.chat(ST.JUDGE.format(q=q, a=ref, b=ra), 8, 0.0, log, sys_=None)
    return "reanswer_error" if j is None else (None if "같음" in j and "다름" not in j else "reanswer_disagree")


def support(ev_list, q, ans, log=None):
    txt, _ = F.chat(SUPPORT.format(ev="\n".join("- " + e for e in ev_list), q=q, a=ans), 8, 0.0, log, sys_=None)
    return None if txt is None else ("invented" if txt.strip().startswith("예") else "ok" if "아니" in txt else None)


def gen_org(o, arm, a, Po, log):
    """one org: per-document calls (shared prefix = factbind's docs_block, vLLM prefix cache), deterministic checks, model checks"""
    head = ST.docs_block(o) + "\n\n"; D = {k + 1: norm(x) for k, x in enumerate(MC.docs_of(o))}; ALL = " ".join(D.values())
    out_dir = os.path.join(OUTD["GEN"], arm); raw = os.path.join(out_dir, "raw"); os.makedirs(raw, exist_ok=True)
    S = {e["fid"]: e for e in Po["S"]}; Cf = {e["fid"]: e for e in Po["C"]}; FA = {**S, **Cf}
    allq = {MC.nrm(r["q"]) for r in MC.test_qs(MC.ORGS)}; tqo = QP.org_test_questions(o)
    gen_pool = [MC.nrm(c["q"]).replace(" ", "") for c in jl(os.path.join(FB2, f"items_{o}.jsonl")) if c.get("q") and "drop" not in c]
    devq = [MC.nrm(r["q"]).replace(" ", "") for r in jl(os.path.join(OUTD["DEV"], "dev_v2h.jsonl")) + jl(os.path.join(OUTD["DEV"], "dev_v2x.jsonl")) if r["org"] == o]
    ctrl = [e["f"] for e in Po["C"]]
    if "cross" in Po:  # full scale: no dev filter (see cmd_data)
        devq = []
    jobs = []
    for d in sorted({e["d"] for e in (list(FA.values()) if arm == "devx" else Po["S"])}):
        if arm == "devx":
            L0 = [dict(e, tag=f"fwd1={STYLES[(i + d) % 4]}, fwd2={STYLES[(i + d + 2) % 4]}" + (", rev" if e["fid"] in S else ""))
                  for i, e in enumerate(sorted([e for e in FA.values() if e["d"] == d], key=lambda e: e["fid"]))]
        else:
            L0 = [e for e in Po["S"] if e["d"] == d]
        step = len(L0) if arm == "ctx" else a.chunk  # ctx: one call per document (the summary needs all its facts)
        for ci in range(0, len(L0), max(1, step)):
            L = L0[ci:ci + max(1, step)]
            if arm == "devx":
                task = EXAM.format(k=d, facts=fact_lines(L)); sys_ = SYS_EXAM
            else:
                task = (PARA if arm == "para" else REV if arm == "rev" else CTX).format(k=d, facts=fact_lines(L), title=Po["titles"].get(str(d), Po["titles"].get(d, "")))
                sys_ = SYS_STUDY
            jobs.append((f"{d}_{ci // max(1, step)}", head + task, sys_))

    def call(job):
        d, prompt, sys_ = job; rf = os.path.join(raw, f"{o}_d{d}.txt")
        if os.path.exists(rf):
            return open(rf, encoding="utf-8").read()
        txt, cost = F.chat(prompt, a.gen_max, a.temp, log, sys_=sys_)
        if txt is not None:
            open(rf, "w", encoding="utf-8").write(txt)
        return txt
    with cf.ThreadPoolExecutor(max(1, len(jobs))) as ex:
        TXT = list(ex.map(call, jobs))
    cand = []
    for (d, _, _), txt in zip(jobs, TXT):
        for j in F.jlines(txt):
            if not (isinstance(j.get("q"), str) and isinstance(j.get("a"), str)):
                continue
            fids = j.get("fids") if isinstance(j.get("fids"), list) else [j.get("fid")]
            fids = [x for x in fids if isinstance(x, int) and x in (FA if arm == "devx" else S)]
            cand.append(dict(org=o, arm=arm, d=int(str(d).split("_")[0]), fids=fids, kind=str(j.get("kind") or j.get("style") or ""), q=j["q"].strip(), a=j["a"].strip()))
    St = collections.Counter(candidates=len(cand))

    def det(c):
        if not c["fids"]:
            return "no_fact_ref"
        if F.HAN.search(c["q"] + c["a"]):
            return "han_chars"
        V = [FA[x]["f"] for x in c["fids"]]
        rev = (arm == "rev") or (arm == "devx" and c["kind"] == "rev")
        if arm == "devx" and c["kind"] not in ("fwd1", "fwd2", "rev"):
            return "bad_kind"
        if arm == "devx" and c["kind"] == "rev" and c["fids"][0] not in S:
            return "rev_for_control"
        if rev:
            if not kf_in(c["q"], V[0]):
                return "reverse_q_lacks_fact"
            if SP.keyfacts(V[0]) and kf_in(c["a"], V[0]):
                return "reverse_is_direct"
        else:
            if not all(kf_in(c["a"], v) for v in V):
                return "answer_lacks_fact"
            if any(kf_in(c["q"], v) for v in V):
                return "fact_in_question"
        if arm == "para" and not kf_in(c["a"][:25 + len(V[0])], V[0]):
            return "value_not_early"
        if arm == "ctx":
            if c["kind"] not in ("summary", "section") or (c["kind"] == "summary" and len(c["fids"]) < 2):
                return "bad_kind"
            if any(norm(k) not in ALL for k in SP.keyfacts(c["a"])):
                return "invented_specific"
        if arm != "devx" and any(ctrl_in(c["q"] + " " + c["a"], v) for v in ctrl):
            return "control_value_leak"
        k = MC.nrm(c["q"])
        if k in allq or QP.near_test(c["q"], tqo):
            return "test_overlap"
        if arm == "devx" and near(c["q"], gen_pool):
            return "near_generator_item"
        if arm != "devx" and near(c["q"], devq):
            return "near_dev"
        return None
    seen = []
    for c in cand:
        r = det(c)
        if not r:
            k = MC.nrm(c["q"]).replace(" ", "")
            r = "dup" if any(k == s or MC.f1(list(k), list(s)) >= 0.85 for s in seen) else None
            if not r:
                seen.append(k)
        if r:
            c["drop"] = r
    cache_fn = os.path.join(raw, f"{o}_check.jsonl"); RC = {j["k"]: j["r"] for j in jl(cache_fn)}
    import threading
    lock = threading.Lock()

    def check(c):
        key = c["kind"] + "\x00" + c["q"] + "\x00" + c["a"]
        if key in RC:
            return c, RC[key]
        EV = [FA[x]["ev"] for x in c["fids"]]
        if arm == "ctx":
            v = support(EV, c["q"], c["a"], log); r = None if v == "ok" else "support_" + (v or "error")
        elif arm == "rev" or (arm == "devx" and c["kind"] == "rev"):
            r = reanswer(EV, c["q"], ref=c["a"], log=log)
        else:
            r = reanswer(EV, c["q"], need=[FA[x]["f"] for x in c["fids"]], log=log)
        if r not in ("reanswer_error", "support_error"):
            with lock:
                RC[key] = r
                open(cache_fn, "a", encoding="utf-8").write(json.dumps(dict(k=key, r=r), ensure_ascii=False) + "\n")
        return c, r
    with cf.ThreadPoolExecutor(a.vpar) as ex:
        for c, r in ex.map(check, [c for c in cand if "drop" not in c]):
            if r:
                c["drop"] = r
    St.update("drop_" + c["drop"] if "drop" in c else "kept_" + c["kind"] for c in cand)
    wjl(os.path.join(out_dir, f"cand_{o}.jsonl"), cand)
    S_ = dict(org=o, arm=arm, candidates=len(cand), kept=sum("drop" not in c for c in cand), pass_rate=round(sum("drop" not in c for c in cand) / max(1, len(cand)), 3), counts=dict(St))
    json.dump(S_, open(os.path.join(out_dir, f"_stats_{o}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{o} {arm}: {json.dumps({k: v for k, v in S_.items() if k != 'counts'}, ensure_ascii=False)}", flush=True)
    return S_


def gen_conn(o, a, Po, log):
    """A3 + A4 source: q4q_connect (L1c generator, unchanged prompts) on the S facts only; every verified item kept (selection in data)"""
    import q4q_connect as C
    if not hasattr(C, "_p6_orig_load"):  # patched once; orgs run in threads, so the S filter is looked up per org
        C._p6_orig_load = C.load_facts; C._p6_S = {}
        C.load_facts = lambda o_, a_: [x for x in C._p6_orig_load(o_, a_) if x["fid"] in C._p6_S[o_]]
        C.target_of = lambda o_, a_: 10 ** 6
    C._p6_S[o] = {e["fid"] for e in Po["S"]}
    ns = argparse.Namespace(corpus="synth", dry_run=False, out=os.path.join(OUTD["GEN"], "conn"), facts_dir=FB2, vpar=a.vpar, chunk=6,  # 12-11 07:05: L1c chunk=12 truncated 178/265 outputs at gen_max -> halve
                            gen_max=a.gen_max, temp=0.5, target=10 ** 6,  # temp 0.5 = the P5 L1c generator setting
                            target_dry=30, part_max=8000, nfact=16, ncross=0, fact_split=1, cross_calls=0)
    os.makedirs(ns.out, exist_ok=True)
    return C.gen_org(o, ns, log)


def cmd_gen(a):
    setup_engine(a); P = load_pool(); orgs = a.orgs.split(","); log = os.path.join(OUTD["GEN"], f"_cost_{a.arm}.jsonl"); os.makedirs(OUTD["GEN"], exist_ok=True)
    fn = (lambda o: gen_conn(o, a, P["orgs"][o], log)) if a.arm == "conn" else (lambda o: gen_org(o, a.arm, a, P["orgs"][o], log))
    R = []
    with cf.ThreadPoolExecutor(len(orgs)) as ex:
        for o, f in zip(orgs, [ex.submit(fn, o) for o in orgs]):
            try:
                R.append(f.result())
            except Exception as e:
                print(f"{o} FAILED {e!r}", flush=True)
    json.dump(R, open(os.path.join(OUTD["GEN"], f"_summary_{a.arm}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if not a.stub:
        with open(os.path.join(RUN, "ENGINE_MANIFEST.txt"), "a", encoding="utf-8") as f:
            for r in R:
                f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} q4q_p6 gen {a.arm} {r['org']} -> {OUTD['GEN']} : vLLM NVFP4 ({F.ENGINE['model']}), {r.get('kept', r.get('selected'))} kept\n")
    if len(R) < len(orgs):
        sys.exit(1)


def cmd_devx(a):
    """verified examiner questions -> dev_v2x (frozen before any arm's training file is built)"""
    rows = []
    for o in a.orgs.split(","):
        Po = load_pool()["orgs"][o]; G = {e["fid"]: "S" for e in Po["S"]} | {e["fid"]: "C" for e in Po["C"]}; FA = {e["fid"]: e for e in Po["S"] + Po["C"]}
        for c in jl(os.path.join(OUTD["GEN"], "devx", f"cand_{o}.jsonl")):
            if "drop" not in c:
                fid = c["fids"][0]
                rows.append(dict(org=o, fid=fid, grp=G[fid], part="x", kind="rev" if c["kind"] == "rev" else "fwd", style=c["kind"], q=c["q"], a=c["a"], f=FA[fid]["f"]))
    sha = wjl(os.path.join(OUTD["DEV"], "dev_v2x.jsonl"), rows)
    print(f"dev_v2x: {len(rows)} rows {dict(collections.Counter((r['grp'], r['kind']) for r in rows))} sha256 {sha[:16]}")


# ================================================================ training files (CPU)
def batch_flags():
    fn = os.path.join(RUN, "train_flags_next.txt"); s = (open(fn).read().strip() if os.path.exists(fn) else "") or "--mb 8 --bs 16 --anchor_cache 32"
    return s.replace("--anchor_cache 32", "").strip(), int(re.search(r"--bs\s+(\d+)", s).group(1))


def cmd_data(a):
    import q4q_b0g as BG
    P = load_pool(); arm = a.arm; base = "A0" if arm in ("A0s1", "A0R") else arm
    devrows = jl(os.path.join(OUTD["DEV"], "dev_v2h.jsonl")) + jl(os.path.join(OUTD["DEV"], "dev_v2x.jsonl"))
    if not any(r["part"] == "x" for r in devrows) and not a.allow_no_devx:
        sys.exit("dev_v2x missing: build dev before any training file (pre-registered order)")
    items, st, comp = [], collections.Counter(), collections.Counter(); full = bool(P["meta"].get("full"))
    for o, Po in P["orgs"].items():
        if a.orgs and o not in a.orgs.split(","):
            continue
        # full scale: no dev filter (L1f2, the comparator, was not dev-filtered either); test filter + control filter as always
        devq = [] if full else [MC.nrm(r["q"]).replace(" ", "") for r in devrows if r["org"] == o]; ctrl = [e["f"] for e in Po["C"]]; tqo = QP.org_test_questions(o)

        def ok(q, ans):
            if near(q, devq):
                st["drop_near_dev"] += 1; return False
            if QP.near_test(q, tqo):
                st["drop_near_test"] += 1; return False
            if any(ctrl_in(q + " " + ans, v) for v in ctrl):
                st["drop_control_leak"] += 1; return False
            return True
        gen = {g: [c for c in jl(os.path.join(OUTD["GEN"], g, f"cand_{o}.jsonl")) if "drop" not in c] for g in ("para", "rev", "ctx")}
        conn = [c for c in jl(os.path.join(OUTD["GEN"], "conn", f"items_{o}.jsonl")) if "drop" not in c]
        used_q = set()

        def take(L, n, typ, fid):
            out = []
            for x in L:
                if len(out) >= n:
                    break
                if x["q"] in used_q or not ok(x["q"], x["a"]):
                    continue
                used_q.add(x["q"]); out.append(dict(org=o, fid=fid, typ=typ, q=x["q"], a=x["a"]))
            return out
        summaries_done = set()
        for e in Po["S"]:
            fid = e["fid"]; A0 = [x for x in e["A0"]]; B = len(A0)  # per-fact budget: 4 at screening, the fact's L1f2 count at full scale
            keep = math.ceil(B / 2); new = B - keep                  # mixed arms: half drills, half the arm's items (4 -> 2 + 2)
            drills = sorted([x for x in A0 if not x.get("dup")], key=lambda x: DRILL_PREF.index(x["form"]) if x["form"] in DRILL_PREF else 9)
            if base == "A0":
                sel = [dict(org=o, fid=fid, typ="drill_" + x["form"], q=x["q"], a=x["a"]) for x in A0 if ok(x["q"], x["a"])]
            elif base == "A1":
                Lp = [c for c in gen["para"] if c["fids"] == [fid]]; sel, chosen = [], []
                while Lp and len(sel) < B:  # max-diversity greedy: new style first, then lowest max char-F1 to the chosen
                    styles = {x["kind"] for x in chosen}
                    Lp.sort(key=lambda c: (c["kind"] in styles, max([MC.f1(list(MC.nrm(c["q"])), list(MC.nrm(x["q"]))) for x in chosen] or [0])))
                    c = Lp.pop(0); got = take([c], 1, "para", fid)
                    if got:
                        sel += got; chosen.append(c)
            elif base == "A2":
                revs = [dict(q=x["q"], a=x["a"]) for x in A0 if x["form"] == "reverse"] + [c for c in gen["rev"] if c["fids"] == [fid]]
                sel = take(drills, keep, "drill", fid) + take(revs, new, "reverse", fid)
            elif base == "A3":
                ex = [c for c in conn if c.get("type") == "explain" and c.get("fids") == [fid]]
                mh = [c for c in conn if c.get("type") == "multihop" and fid in (c.get("fids") or [])]
                sel = take(drills, keep, "drill", fid) + take(ex, math.ceil(new / 2), "explain", fid)
                sel += take(mh, keep + new - len(sel), "multihop", fid)  # a multihop item is used once (used_q), counted for one fact
                sel += take(ex, keep + new - len(sel), "explain", fid)
            elif base == "A4":
                up = [c for c in conn if c.get("type") in ("update", "trap") and c.get("fids") == [fid]]
                lk = [c for c in conn if c.get("type") == "link" and c.get("fids") == [fid]]
                sel = take(drills, keep, "drill", fid) + take(up, new, "update", fid)
                sel += take(lk, B - len(sel), "link", fid)
            elif base == "A5":
                cont = []
                for k in SP.keyfacts(e["f"])[:1] or [e["f"]]:
                    i = e["ev"].find(k)
                    if i >= 6:
                        cont.append(dict(q=f"「{e['title']}」에 적힌 문장을 이어서 끝까지 말해 보세요: \"{e['ev'][:i].strip()} …\"", a=e["ev"][i:].strip()))
                sec = [c for c in gen["ctx"] if c["kind"] == "section" and c["fids"] == [fid]]
                sel = take(drills, keep, "drill", fid) + take(cont, 1, "continue", fid) + take(sec, max(0, new - 1), "section", fid)
                if e["d"] not in summaries_done:  # one document summary per document (replaces a drill in the final trim)
                    sm = [c for c in gen["ctx"] if c["kind"] == "summary" and c["d"] == e["d"]]
                    got = take(sm, 1, "summary", fid)
                    if got:
                        summaries_done.add(e["d"]); sel += got
            short = B - len(sel)
            if short > 0:  # backfill with the fact's remaining drill forms (recorded; contrast diluted)
                have = {s["q"] for s in sel}
                extra = [x for x in drills if x["q"] not in used_q and x["q"] not in have] + [x for x in drills if x["q"] in have]
                extra = [x for x in extra if ok(x["q"], x["a"])]
                extra = (extra * B)[:short]  # fewer distinct drills than missing slots -> repeat (exposure count kept)
                for x in extra:
                    sel.append(dict(org=o, fid=fid, typ="backfill_drill", q=x["q"], a=x["a"]))
                comp["backfill"] += short
            items += sel[:B + (1 if any(s["typ"] == "summary" for s in sel) else 0)]
        if full:  # L1f2's cross items stay unchanged in every full-scale arm
            items += [dict(org=o, fid=None, typ="cross_l1f2", q=x["q"], a=x["a"]) for x in Po.get("cross", [])]
    # equal item count across arms: N = sum of per-fact budgets (+ cross at full scale); A5 summaries replace drills when over N
    sel_orgs = [Po for o, Po in P["orgs"].items() if not a.orgs or o in a.orgs.split(",")]
    N = sum(len(e["A0"]) for Po in sel_orgs for e in Po["S"]) + (sum(len(Po.get("cross", [])) for Po in sel_orgs) if full else 0)
    if len(items) > N:
        rm = [i for i, x in enumerate(items) if x["typ"] == "backfill_drill"][::-1][:len(items) - N]
        rm += [i for i, x in enumerate(items) if x["typ"].startswith("drill") and i not in rm][::-1][:max(0, len(items) - N - len(rm))]
        items = [x for i, x in enumerate(items) if i not in set(rm)]
    comp.update(x["typ"] for x in items)
    rows = [dict(org=x["org"], fid=x["fid"], t=x["typ"], q=x["q"], a=x["a"], prompt=BG.G_HEAD + "질문: " + x["q"] + "\n" + BG.G_ASK, answer=x["a"]) for x in items]
    if arm == "A0R":  # P6-R at screening scale: 7.5 % general-text continuation items (pool disjoint from the 200 eval texts)
        pool = MC.replay_pool(); r = random.Random("p6-replay-2026-12-11"); r.shuffle(pool)
        for t in pool[:round(REPLAY * len(rows))]:
            cut = max(80, len(t) // 3)
            rows.append(dict(org="general", fid=None, t="replay", q=t[:cut], a=t[cut:cut + 300], prompt=t[:cut], answer=t[cut:cut + 300]))
        comp["replay"] = sum(1 for x in rows if x["t"] == "replay")
    bf, bs = batch_flags(); steps = math.ceil(EPOCHS * N / bs); seed = 1 if arm == "A0s1" else 0
    if full:  # confirm scale: exactly L1f2's steps and batch flags (p5/data_L1f2.json), seed 0
        ref = json.load(open(os.path.join(RUN, "p5", "data_L1f2.json")))
        if ref["batch_flags"].replace("--anchor_cache 32", "").strip() != bf:
            sys.exit(f"batch flags differ from L1f2: {ref['batch_flags']!r} vs {bf!r}")
        steps = ref["steps"]
    os.makedirs(OUTD["P6"], exist_ok=True); fn = os.path.join(OUTD["P6"], f"train_{arm}.jsonl"); sha = wjl(fn, rows)
    flags = (f"{FIXED} {bf} --steps {steps} --seed {seed} --preflight 20 --preflight_mb_fallback 4 "
             f"--preflight_log {os.path.join(OUTD['P6'], 'p6.log')}" + (" --save_epochs" if full else ""))
    open(os.path.join(OUTD["P6"], f"train_{arm}.flags"), "w").write(flags + "\n")
    alen = [len(x["a"]) for x in rows]
    meta = dict(arm=arm, items=len(rows), N=N, steps=steps, bs=bs, seed=seed, epochs_equiv=EPOCHS, sha256=sha, composition=dict(comp), filters=dict(st),
                mean_answer_chars=round(sum(alen) / max(1, len(alen)), 1), facts=len({(x["org"], x["fid"]) for x in rows if x["fid"] is not None}))
    json.dump(meta, open(os.path.join(OUTD["P6"], f"data_{arm}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{arm}: {len(rows)} items (N {N}), {steps} steps bs {bs} seed {seed}, answer {meta['mean_answer_chars']} chars, comp {dict(comp)}, filters {dict(st)}")


# ================================================================ dev evaluation (GPU)
def dev_rows():
    R = jl(os.path.join(OUTD["DEV"], "dev_v2h.jsonl")) + jl(os.path.join(OUTD["DEV"], "dev_v2x.jsonl"))
    for r in R:
        r["set"], r["type"], r["ev"] = r["part"], r["kind"], ""
    return R


def cmd_eval(a):
    import torch
    import q4_lora as Q
    import q4q_p4eval as E
    rows = dev_rows(); out = os.path.join(OUTD["P6"], "eval"); os.makedirs(out, exist_ok=True); fn = os.path.join(out, f"res_{a.arm}.json")
    if os.path.exists(fn) and not a.redo:
        return print("exists", fn)
    tok = Q.Tok(Q.MODEL); a.one_gpu = a.one_gpu or a.offload; devs = Q.setup_devices(a); d0 = torch.device(devs[0])
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, False, offload=a.offload, resident=a.resident); core = model
    if a.adapter:
        from peft import PeftModel
        core = PeftModel.from_pretrained(model, _paths.xp(a.adapter)).base_model.model
    core.eval(); t0 = time.time()
    res = E.evaluate(core, tok, d0, rows, "none", None, a, Q, torch)
    assert len(res) == len(rows), f"eval returned {len(res)} rows for {len(rows)}"  # 12-12 fix: zip would truncate silently
    for x, r in zip(res, rows):
        x.update(fid=r["fid"], grp=r["grp"], part=r["part"], kind=r["kind"], f=r["f"])
    ul = QP.unrelated_loss(core, tok, d0, 200)
    json.dump(dict(arm=a.arm, adapter=a.adapter or None, rows=res, unrelated_loss=ul, sec=round(time.time() - t0), peak=Q.gpu_peaks()),
              open(fn + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(fn + ".tmp", fn)
    print(f"saved {fn}: {len(res)} rows, unrelated {ul}, {time.time() - t0:.0f}s")


# ================================================================ scoring + pre-registered promotion rule (CPU)
def strip_md(t):
    return re.sub(r"\s+", " ", re.sub(r"[*#`>|]", "", t)).strip()


def row_hit(x):
    v = SP.kf_hit(strip_md(x["ans"])[:60], x["f"])
    return v if v is not None else float(norm(x["f"]) in norm(strip_md(x["ans"])[:60]))


def per_fact(R, kind="fwd", part=None, key="hit"):
    """fact -> mean over its rows; (org, fid, grp)"""
    acc = collections.defaultdict(list)
    for x in R:
        if x["kind"] == kind and (part is None or x["part"] == part):
            acc[(x["org"], x["fid"], x["grp"])].append(x[key])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def did(X, A, n_boot=10000, seed=0, ctrl=True):
    """(X - A) on studied facts minus (X - A) on control facts; facts resampled within group (cluster bootstrap)"""
    keys = [k for k in X if k in A]; S = [X[k] - A[k] for k in keys if k[2] == "S"]; C = [X[k] - A[k] for k in keys if k[2] == "C"]
    m = lambda L: sum(L) / len(L) if L else 0.0
    est = m(S) - (m(C) if ctrl else 0.0); rng = random.Random(seed); bs = []
    for _ in range(n_boot):
        s = [S[rng.randrange(len(S))] for _ in S]; c = [C[rng.randrange(len(C))] for _ in C] if ctrl and C else []
        bs.append(m(s) - (m(c) if ctrl else 0.0))
    bs.sort()
    return dict(est=round(est, 4), lo90=round(bs[int(0.05 * n_boot)], 4), hi90=round(bs[int(0.95 * n_boot) - 1], 4), lo95=round(bs[int(0.025 * n_boot)], 4),
                hi95=round(bs[int(0.975 * n_boot) - 1], 4), nS=len(S), nC=len(C), dS=round(m(S), 4), dC=round(m(C), 4))


def cmd_score(a):
    d = os.path.join(OUTD["P6"], "eval"); R = {}
    for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        m = re.match(r"res_(.+)\.json$", fn)
        if m:
            R[m.group(1)] = json.load(open(os.path.join(d, fn), encoding="utf-8"))
    # 12-11 13:50 amendment A3: grader v2.2 as a second metric. 12-12 fix (Astra 6.3 review 2.2): no silent fallback to v1 —
    # v2 import failure or any row misalignment (org, fid, grp, kind, part) stops scoring instead of mixing v1 into the v2 column.
    import grader_v2 as G2
    DV = dev_rows()
    for arm, v in R.items():
        if len(DV) != len(v["rows"]):
            sys.exit(f"v2 alignment: {arm} has {len(v['rows'])} rows, dev has {len(DV)}")
        for i, x in enumerate(v["rows"]):
            d = DV[i]
            if any(d.get(k) != x.get(k) for k in ("org", "fid", "grp", "kind", "part")):
                sys.exit(f"v2 alignment: {arm} row {i} differs from dev ({[(k, d.get(k), x.get(k)) for k in ('org', 'fid', 'grp', 'kind', 'part')]})")
            x["hit"] = row_hit(x)
            x["hit2"] = float(G2.grade(d["q"], d["a"], x["ans"], "", d.get("style"))["pass_"])
            # reverse rows ask for the ITEM given the value (the value f is in the question): v1 kf on f is invalid there -> v2 on the gold item
            if x["kind"] == "rev":
                x["hit"] = x["hit2"]
    PF = {arm: per_fact(v["rows"]) for arm, v in R.items()}; LL = {arm: per_fact(v["rows"], key="ll") for arm, v in R.items()}
    PF2 = {arm: per_fact(v["rows"], key="hit2") for arm, v in R.items()}
    S = dict(levels={}, vs_B0g={}, vs_A0={}, vs_A0_v2={}, parts={}, reverse={}, ll_vs_A0={}, general={}, decision={})
    for arm, pf in PF.items():
        S["levels"][arm] = {g: round(sum(v for k, v in pf.items() if k[2] == g) / max(1, sum(1 for k in pf if k[2] == g)), 4) for g in ("S", "C")}
        S["general"][arm] = R[arm].get("unrelated_loss")
        if "B0g" in PF and arm != "B0g":
            S["vs_B0g"][arm] = did(pf, PF["B0g"])
        if "A0" in PF and arm not in ("A0", "B0g"):
            S["vs_A0"][arm] = did(pf, PF["A0"]); S["ll_vs_A0"][arm] = did(LL[arm], LL["A0"], n_boot=2000)
            S["vs_A0_v2"][arm] = did(PF2[arm], PF2["A0"], n_boot=2000)
            S["parts"][arm] = {p: did(per_fact(R[arm]["rows"], part=p), per_fact(R["A0"]["rows"], part=p), n_boot=2000) for p in ("h", "x")}
            rv = per_fact(R[arm]["rows"], kind="rev"); ra = per_fact(R["A0"]["rows"], kind="rev")
            S["reverse"][arm] = did(rv, ra, n_boot=2000, ctrl=False) if rv and ra else None
    # pre-registered rule (p6_data_format_plan.md section 5)
    noise = abs(S["vs_A0"]["A0s1"]["est"]) if "A0s1" in S["vs_A0"] else None; cands = []
    for arm, v in S["vs_A0"].items():
        if arm in ("A0s1", "A0R"):
            continue
        g0, gx = S["general"].get("A0"), S["general"].get(arm)
        chk = dict(effect=v["est"] >= max(0.04, noise or 0.0), lo90=v["lo90"] > 0, general=(g0 is None or gx is None or gx <= g0 * 1.01),
                   parts_same_sign=all(S["parts"][arm][p]["est"] > 0 for p in ("h", "x")), noise_known=noise is not None,
                   v2_agrees=S["vs_A0_v2"][arm]["est"] > 0)  # amendment A3: v2 must point the same way
        S["decision"][arm] = chk
        if all(chk.values()):
            cands.append((v["est"], S["ll_vs_A0"][arm]["est"], arm))
    cands.sort(reverse=True); S["promote"] = [x[2] for x in cands[:2]]; S["noise_A0_seed"] = noise
    os.makedirs(os.path.join(OUTD["P6"], "screen"), exist_ok=True)
    json.dump(S, open(os.path.join(OUTD["P6"], "screen", "score.json"), "w"), ensure_ascii=False, indent=1)
    p = lambda v: f"{100 * v:+5.1f}"
    L = ["== levels (kf hit, first 60 chars, per-fact mean): studied / control"] + [f"{k:6s} {100 * v['S']:5.1f} / {100 * v['C']:5.1f}  general {S['general'][k]}" for k, v in S["levels"].items()]
    L.append("== vs A0: DiD (studied - control) [90% boot] | dS dC | part h, x | reverse (S only) | ll DiD")
    for k, v in S["vs_A0"].items():
        rv = S["reverse"].get(k)
        L.append(f"{k:6s} {p(v['est'])} [{p(v['lo90'])}, {p(v['hi90'])}] | {p(v['dS'])} {p(v['dC'])} | {p(S['parts'][k]['h']['est'])} {p(S['parts'][k]['x']['est'])} | "
                 f"{p(rv['est']) if rv else '   -'} | {S['ll_vs_A0'][k]['est']:+.3f}  {S['decision'].get(k, '')}")
    L.append("== vs A0 under grader v2.2 (secondary): DiD [90% boot]")
    for k, v in S["vs_A0_v2"].items():
        L.append(f"{k:6s} {p(v['est'])} [{p(v['lo90'])}, {p(v['hi90'])}]")
    L.append(f"noise (|A0s1 - A0|) {noise}; PROMOTE {S['promote']}")
    txt = "\n".join(L); print(txt); open(os.path.join(OUTD["P6"], "screen", "report.txt"), "w", encoding="utf-8").write(txt)


# ================================================================ confirm (full scale, 2,340 confirm rows; pre-registered section 6)
def cmd_confirm_run(a):
    """generation on the confirm rows with the P4/P5 evaluation code unchanged (q4q_p4eval.run, mode none, + unrelated loss)"""
    import q4q_p4eval as PE
    PE.MODE[a.arm] = "none"; PE.OUT = os.path.join(P6, "full", "eval"); os.makedirs(PE.OUT, exist_ok=True)
    a.arms = a.arm; a.unrelated = 200; a.train_f = ""; PE.run(a)


def cmd_confirm_score(a):
    import shutil
    import q4q_p4eval as PE
    out = os.path.join(P6, "full", "eval"); os.makedirs(out, exist_ok=True)
    for arm, src in (("B0g", os.path.join(RUN, "p4", "eval", "res_B0g.json")), ("L1f2", os.path.join(RUN, "p5", "eval", "res_L1f2.json"))):
        if os.path.exists(src) and not os.path.exists(os.path.join(out, f"res_{arm}.json")):
            shutil.copy(src, os.path.join(out, f"res_{arm}.json"))
    R = {m.group(1): json.load(open(os.path.join(out, f), encoding="utf-8")) for f in sorted(os.listdir(out)) for m in [re.match(r"res_(.+)\.json$", f)] if m}
    M = {arm: [dict(org=x["org"], type=x["type"], q=x["q"], **PE.row_metrics(x)) for x in d["rows"]] for arm, d in R.items()}
    mean = lambda arm, m, orgs, f=None: (lambda v: sum(v) / len(v) if v else None)([r[m] for r in M[arm] if r["org"] in orgs and r[m] is not None and (f is None or f(r))])

    def spec(arm, base, m="kf", f=None):
        d = []
        for t, c in PE.PAIRS:
            v = [mean(arm, m, [t], f), mean(base, m, [t], f), mean(arm, m, [c], f), mean(base, m, [c], f)]
            d.append(None if None in v else (v[0] - v[1]) - (v[2] - v[3]))
        return PE.tci(d)
    S = dict(vs_L1f2={}, vs_B0g={}, types={}, verdict={})
    for w in [x for x in M if x not in ("B0g", "L1f2")]:
        assert [(r["org"], r["q"]) for r in M[w]] == [(r["org"], r["q"]) for r in M["B0g"]], f"row order differs: {w}"
        S["vs_L1f2"][w] = spec(w, "L1f2"); S["vs_B0g"][w] = spec(w, "B0g")
        S["types"][w] = {ty: spec(w, "L1f2", "kf", lambda r, ty=ty: r["type"] == ty) for ty in sorted({r["type"] for r in M[w]})}
        c1 = S["vs_L1f2"][w]; lv = lambda arm, g: mean(arm, "kf", PE.CONTROL if g == "c" else PE.TRAINED)
        ub, ul = R["B0g"].get("unrelated_loss"), R[w].get("unrelated_loss")
        c2 = dict(ctrl_kf=lv(w, "c") >= lv("B0g", "c") - 0.02, ctrl_ll=mean(w, "ll", PE.CONTROL) >= mean("B0g", "ll", PE.CONTROL) - 0.10,
                  general_vs_L1f2=None if ul is None or R["L1f2"].get("unrelated_loss") is None else ul <= R["L1f2"]["unrelated_loss"] * 1.005)
        S["verdict"][w] = dict(P6_C1=c1, P6_C1_pass=c1["mean"] >= 0.03 and c1["lo"] > 0, P6_C2=c2, P6_C2_pass=all(v is not False for v in c2.values()),
                               result=("BETTER_THAN_L1F2" if c1["mean"] >= 0.03 and c1["lo"] > 0 and all(v is not False for v in c2.values())
                                       else "inconclusive" if c1["mean"] > 0 else "NOT_BETTER"),
                               general_abs_le_1pct=None if ul is None or ub is None else ul <= ub * 1.01)
    json.dump(S, open(os.path.join(out, "score.json"), "w"), ensure_ascii=False, indent=1)
    for w, v in S["verdict"].items():
        print(w, json.dumps({k: (x if not isinstance(x, dict) or "mean" not in x else {y: x[y] for y in ("mean", "lo", "hi")}) for k, x in v.items()}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["pool", "gen", "devx", "data", "eval", "score", "confirm-run", "confirm-score"])
    ap.add_argument("--orgs", default=",".join(ORGS)); ap.add_argument("--arm", default=""); ap.add_argument("--dry", action="store_true", help="write under *_dry paths")
    ap.add_argument("--stub", action="store_true", help="gen: offline fake model (no server)"); ap.add_argument("--limit_facts", type=int, default=0)
    ap.add_argument("--endpoint"); ap.add_argument("--port", type=int); ap.add_argument("--model"); ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--vpar", type=int, default=12); ap.add_argument("--chunk", type=int, default=8, help="facts per generation call (devx / para / rev)")
    ap.add_argument("--gen_max", type=int, default=6144); ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--allow_no_devx", action="store_true"); ap.add_argument("--adapter", default=""); ap.add_argument("--redo", action="store_true")
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--bs_docs", type=int, default=12); ap.add_argument("--rag_tok_budget", type=int, default=49152)
    ap.add_argument("--one_gpu", action="store_true"); ap.add_argument("--offload", action="store_true"); ap.add_argument("--resident", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="eval: start although GPUs look busy (only when the owners agreed)")
    ap.add_argument("--full", action="store_true", help="confirm scale (all L1f2 facts, L1f2 steps); pool/gen/data under p6/full")
    a = ap.parse_args()
    if a.dry:
        OUTD.update(P6=P6 + "_dry", DEV=os.path.join(P6 + "_dry", "dev"), GEN=GEN + "_dry")
    if a.full:  # confirm scale: own pool / generations / training files; dev not used
        OUTD.update(P6=os.path.join(OUTD["P6"], "full"), GEN=os.path.join(OUTD["GEN"], "full"))
        a.allow_no_devx = True
    if a.cmd == "data" and a.orgs == ",".join(ORGS):
        a.orgs = ""
    dict(pool=cmd_pool_full if a.full else cmd_pool, gen=cmd_gen, devx=cmd_devx, data=cmd_data, eval=cmd_eval, score=cmd_score,
         **{"confirm-run": cmd_confirm_run, "confirm-score": cmd_confirm_score})[a.cmd](a)


if __name__ == "__main__":
    main()
