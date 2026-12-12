"""QUALITY lane (12-10): P4 v2 'fact-binding' self-study data (arm L1f, memwork/strategy/p4_v2_design.md section 4).
Qwen4 (the same llama-server the q4self pipeline uses, Q4_URL, default 127.0.0.1:8790) reads ONE synthetic org's 8 documents
(synth/corpus, = strong_teach q4self source; no test / sealed material) and writes its own fact curriculum:
  facts call per document  : atomic key facts (number / date / time / amount / name / code), each with the verbatim evidence sentence
                             and question forms direct | reverse | vague | keyword (+ why when the document states a reason)
  cloze (no model call)    : the evidence sentence with the fact masked, document title as context
  cross calls (2 per org)  : questions that need one fact from each of two documents; the answer must contain both facts
verification (deterministic first, then the model's own re-answer from the evidence only):
  evidence verbatim in the cited document (doc id re-attributed if found elsewhere) | fact span inside the evidence |
  answer contains the fact span exactly (reverse: the question contains it; the answer is checked by re-answer F1/judge) |
  the fact span is NOT in the question (direct/vague/keyword/why/cross) | re-answer from the evidence contains the span |
  duplicates (exact, question char-F1 >= 0.85) | test-overlap filter = q4_pilot.items_for (normalized exact vs any test question,
  char-F1 >= 0.8 vs a same-org test question; counts only)
selection: L1's item count for the org (verified/selfstudy_<o>.jsonl after the same filter, else --target); key-fact facts first,
round-robin over documents, --forms per fact (priority direct, cloze, reverse, vague, keyword, why), cross items ~15%.
  python q4q_factbind.py --orgs s002 --dry-run            (1 org, 2 documents, 5 facts each, 1 small cross call; -> _dry/)
  python q4q_factbind.py --orgs s000,s002,... [--par 2]   -> memwork/selfstudy_qwen4_fb/{items_<o>.jsonl, verified/selfstudy_<o>.jsonl, _stats_<o>.json}
Waits while ~/eag_runs/q4lora/TIMING_EXCLUSIVE exists or the server is down; never starts a server.  Imports strong_teach / q4_pilot, edits neither."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, concurrent.futures as cf, json, os, random, re, sys, time, urllib.request

HERE = _paths.ROOT
import strong_teach as ST
import q4_pilot as QP
import q4_spec as SP
import mem_cdist as MC

FB = os.path.join(HERE, "memwork", "selfstudy_qwen4_fb"); EXCL = _paths.xp("~/eag_runs/q4lora/TIMING_EXCLUSIVE")
FORMS = ("direct", "cloze", "reverse", "vague", "keyword", "why")
SYS = "You are a diligent employee memorising the exact facts of your organisation's internal documents. You write your own drill questions, in Korean, as JSON lines."
RULES = ("규칙:\n"
         "- 핵심 사실(f)은 정확히 외워야 하는 짧은 값입니다: 숫자, 날짜, 시각, 금액, 수량, 기간, 사람 이름, 업체·제품·장소 명칭, 코드. 문서에 적힌 글자 그대로 2~20자로 쓰세요.\n"
         "- 근거(ev)는 그 값이 들어 있는 문서 문장을 글자 그대로 복사한 연속 구절(10~120자)입니다. 바꿔 쓰거나 줄이지 마세요. d는 문서 번호입니다.\n"
         "- 질문에는 문서를 보지 않은 사람도 무엇을 묻는지 알 수 있게 조직·문서·제도·사건의 고유 명칭을 넣으세요. '이 문서', '문서 3' 같은 표현은 쓰지 마세요.\n"
         "- reverse 질문을 뺀 모든 질문에는 사실 값을 쓰지 마세요(답을 미리 알려 주면 안 됩니다).\n"
         "- 답은 사실 값으로 시작하는 짧은 한 문장입니다. 예: '월 3,800,000원입니다.', '07:30입니다.' 사실 값은 문서에 적힌 그대로 쓰세요. 마크다운은 쓰지 마세요.\n"
         "- 사실마다 JSON 한 줄만 출력하세요. 다른 텍스트는 쓰지 마세요.")
FACT_TASK = ("=== 과제 ===\n위 문서 중 문서 {k}에서 정확히 외워야 할 핵심 사실을 {n}개 고르세요. 문서 {k}의 각 절에서 골고루, 서로 다른 값으로 고르세요.\n"
             "사실마다 질문 형태 4~5개를 만드세요:\n"
             "- direct: 그 값을 바로 묻는 질문\n- reverse: 사실 값을 질문에 그대로 넣고, 그 값이 무엇의 값인지(어떤 항목·사람·일·때인지) 묻는 질문. 답은 그 항목을 짧게.\n"
             "- vague: 기억을 더듬는 구어체 질문 (예: '그 버스 한 대 값이 얼마였더라?')\n- keyword: 3~6단어 키워드 조각 (예: '통학버스 1대 월 임차료')\n"
             "- why: 문서 {k}에 그 값과 관련된 이유·목적이 적혀 있을 때만. 답에 사실 값을 넣으세요.\n"
             '형식: {{"d": {k}, "f": "사실 값", "ev": "근거 문장 그대로", "qs": [{{"form": "direct", "q": "...", "a": "..."}}, {{"form": "reverse", "q": "...", "a": "..."}}, '
             '{{"form": "vague", "q": "...", "a": "..."}}, {{"form": "keyword", "q": "...", "a": "..."}}]}}\n')
CROSS_TASK = ("=== 과제 ===\n서로 다른 두 문서의 핵심 사실(숫자·날짜·시각·금액·이름·코드)을 하나씩 함께 기억해야 답할 수 있는 질문 {n}개를 만드세요. "
              "다음 문서 쌍을 중심으로 하되 실제로 내용이 이어지는 쌍을 고르세요: {pairs}.\n"
              "- 답은 두 사실 값을 모두 문서에 적힌 그대로 담은 짧은 한 문장입니다. 질문에는 사실 값을 쓰지 마세요.\n"
              '형식: {{"q": "질문", "a": "답", "facts": [{{"d": 문서번호, "f": "사실 값", "ev": "근거 문장 그대로"}}, {{"d": 다른 문서번호, "f": "사실 값", "ev": "근거 문장 그대로"}}]}}\n')


def norm(s):
    return ST.ss_norm(s)


HAN = re.compile(r"[一-鿿぀-ヿ]")  # Chinese / Japanese characters leaking into Korean items


def has_fact(text, f):
    """exact span match; for a key-fact span (numbers / codes) every key-fact string of the span matches exactly
    (so '월 7,600,000원' is found in '... 7,600,000원입니다' and a long span like '대리 기사는 한 학기에 5일까지만 허용' by '5일')"""
    t = norm(text)
    if norm(f) in t:
        return True
    K = SP.keyfacts(f)
    return bool(K) and all(norm(k) in t for k in K)


def server_ok():
    try:
        with urllib.request.urlopen(ST.Q4_URL + "/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def wait_slot(hours):
    t0 = time.time(); said = False
    while os.path.exists(EXCL) or not server_ok():
        if not said:
            print(f"{time.strftime('%H:%M')} waiting: TIMING_EXCLUSIVE={os.path.exists(EXCL)} server_up={server_ok()} ({ST.Q4_URL})", flush=True); said = True
        if time.time() - t0 > hours * 3600:
            sys.exit("no generation slot")
        time.sleep(30)


class Limiter:
    """global cap on concurrent server requests: LO until ~/eag_runs/q4lora/Q4SELF_DONE exists (speed lane's q4self over), then HI"""
    def __init__(s, lo, hi, flag):
        import threading
        s.lo, s.hi, s.flag, s.n, s.cv = lo, hi, flag, 0, threading.Condition()

    def limit(s):
        return s.hi if os.path.exists(s.flag) else s.lo

    def __enter__(s):
        with s.cv:  # a slot is only taken while no TIMING_EXCLUSIVE flag exists (re-checked here, after queueing)
            while s.n >= s.limit() or os.path.exists(EXCL):
                s.cv.wait(5)
            s.n += 1

    def __exit__(s, *x):
        with s.cv:
            s.n -= 1; s.cv.notify_all()


LIM = Limiter(6, 12, _paths.xp("~/eag_runs/q4lora/Q4SELF_DONE"))
ENGINE = dict(name="llama", model="")  # --engine vllm: OpenAI chat completions of a vLLM server (P5 rule: all new data from vLLM)


def oai_chat(msgs, max_tokens, temp=0.0, log=None):
    """vLLM OpenAI endpoint: same messages, thinking off through the model's own chat template (chat_template_kwargs),
    served model name required, no llama.cpp-only fields (cache_prompt); vLLM does prefix caching itself"""
    body = dict(model=ENGINE["model"], messages=msgs, max_tokens=max_tokens, temperature=temp, top_p=0.95 if temp > 0 else 1.0,
                chat_template_kwargs=ST.Q4_KW)
    req = urllib.request.Request(ST.Q4_URL + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read().decode("utf-8"))
    m = d["choices"][0]["message"]; txt = m.get("content") or ""; u = d.get("usage") or {}; sec = time.time() - t0
    cost = dict(in_tok=u.get("prompt_tokens", 0), out_tok=u.get("completion_tokens", 0), cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                pp_tps=None, tg_tps=round(u.get("completion_tokens", 0) / max(sec, 1e-6), 1), sec=round(sec, 1),
                think=len(m.get("reasoning_content") or m.get("reasoning") or ""), finish=d["choices"][0].get("finish_reason"), engine="vllm")
    if log:
        with ST.LOCK:
            open(log, "a", encoding="utf-8").write(json.dumps(cost) + "\n")
    return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip(), cost


def chat(prompt_user, max_tok, temp, log, sys_=SYS, budget_s=1800):
    """pauses while TIMING_EXCLUSIVE exists / the server is down (wait_slot); a failed or closed connection (e.g. the server being
    restarted) is retried with backoff 15 s -> 120 s for up to budget_s (30 min, not counting the time paused in wait_slot)"""
    msgs = ([dict(role="system", content=sys_)] if sys_ else []) + [dict(role="user", content=prompt_user)]
    spent, back, att = 0.0, 15, 0
    while True:
        wait_slot(12)
        try:
            with LIM:
                return (oai_chat if ENGINE["name"] == "vllm" else ST.q4_chat)(msgs, max_tok, temp=temp, log=log)
        except Exception as e:
            att += 1
            if spent > budget_s:
                print(f"  call GAVE UP after {att} attempts: {str(e)[:160]}", flush=True); return None, None
            print(f"  call failed ({att}), retry in {back}s: {str(e)[:160]}", flush=True); time.sleep(back); spent += back; back = min(120, back * 2)


def jlines(txt):
    for l in (txt or "").replace("```json", "\n").replace("```", "\n").split("\n"):
        l = l.strip().rstrip(",")
        if l.startswith("{"):
            try:
                yield json.loads(l)
            except Exception:
                continue


def titles(D):
    return {k + 1: (re.match(r"#\s*(.+)", d.strip()) or re.match(r"(.+)", d.strip())).group(1).strip() for k, d in enumerate(D)}


def find_ev(ev, d, ND):
    """verbatim evidence -> document id (cited one first) or None"""
    e = norm(ev)
    if len(e) < 6:
        return None
    if d in ND and e in ND[d]:
        return d
    return next((k for k in ND if e in ND[k]), None)


SPLIT_HINT = {"a": "문서 {k}의 앞쪽 절반(처음부터 가운데까지)의 절들에서만 고르세요.\n", "b": "문서 {k}의 뒤쪽 절반(가운데부터 끝까지)의 절들에서만 고르세요.\n"}


def synth_source(o, a):
    """synthetic org: 8 documents in one shared prompt prefix; calls = fact per document (or per half with --fact_split 2) + cross"""
    D = MC.docs_of(o); head = ST.docs_block(o) + "\n\n"; docs = range(1, (2 if a.dry_run else len(D)) + 1); nf = 5 if a.dry_run else a.nfact
    calls = []
    for k in docs:
        for h in ("ab"[:a.fact_split] if a.fact_split > 1 else [""]):
            task = FACT_TASK.format(k=k, n=nf) + (SPLIT_HINT[h].format(k=k) if h else "")
            calls.append((f"fact{k}{h}", head + task + "\n" + RULES, k))
    pairs = [(i, j) for i in range(1, len(D) + 1) for j in range(i + 1, len(D) + 1)]; random.Random(7).shuffle(pairs)
    for c in range(1 if a.dry_run else a.cross_calls):
        P = [pairs[(c * 6 + i) % len(pairs)] for i in range(6)]
        calls.append((f"cross{c}", head + CROSS_TASK.format(n=3 if a.dry_run else a.ncross, pairs=", ".join(f"({i},{j})" for i, j in P)) + "\n" + RULES, None))
    return {k + 1: x for k, x in enumerate(D)}, titles(D), calls


REAL_UNITS = os.path.join(HERE, "memwork", "selfstudy_real", "units.json")


def real_source(o, a):
    """real corpus (P5A): o = 'd000'; every part of the document (units.json parts) is its own prompt ('문서 1' = that part);
    facts per part = 2 per 1k part tokens, clamped to [6, 16]; parts > --part_max tokens are cut at unit boundaries; no cross calls (only 5 cross-doc pairs exist)"""
    S = json.load(open(REAL_UNITS, encoding="utf-8")); UD = {u["id"]: u for u in S["units"]}; dd = next(x for x in S["docs"] if x["doc"][:-3] == o)
    D, T, calls = {}, {}, []
    pieces = []  # a part longer than --part_max tokens is cut at unit boundaries (vLLM max-model-len 16384 incl. output)
    for P in dd["parts"]:
        cur, tk = [], 0
        for i in P["units"]:
            if cur and tk + UD[i]["tokens"] > a.part_max:
                pieces.append((P["part"], cur)); cur, tk = [], 0
            cur.append(i); tk += UD[i]["tokens"]
        if cur:
            pieces.append((P["part"], cur))
    for p, (part, U) in enumerate(pieces[:1 if a.dry_run else None], 1):
        body = "\n\n".join(UD[i]["text"] for i in U); D[p] = body; T[p] = dd["title"]; tok = sum(UD[i]["tokens"] for i in U)
        head = ST.ss_real_head(dd, part, len(dd["parts"]), dd.get("outline", ""), body) + "\n\n"
        nf = 5 if a.dry_run else max(6, min(16, round(2 * tok / 1000)))
        calls.append((f"fact{p}", head + FACT_TASK.format(k=1, n=nf) + "\n" + RULES, p))
    return D, T, calls


def sealed_questions():
    """real corpus leak filter: every sealed question form, read in-process only (never printed; counts only)"""
    out = []
    for evn in ("eval.jsonl", "eval2.jsonl"):
        for fn, key in ((evn, "question"), ("qvar_" + evn, None)):
            p = os.path.join(HERE, "sealed", fn)
            if os.path.exists(p):
                for l in open(p, encoding="utf-8"):
                    if l.strip():
                        j = json.loads(l)
                        out += [j[key]] if key else [v for k_, v in j.items() if k_ in ("kw", "vague") and isinstance(v, str)]
    return [MC.nrm(q).replace(" ", "") for q in out if q]


SEALED_Q = []


def gen_org(o, a, log):
    D, T, calls = (real_source if a.corpus == "real" else synth_source)(o, a); ND = {k: norm(x) for k, x in D.items()}
    out_dir = os.path.join(FB, "_dry" if a.dry_run else ""); raw = os.path.join(out_dir, "raw"); os.makedirs(raw, exist_ok=True)
    cand, facts, seen_f = [], [], set()

    def gen(kt):  # the org's generation calls run concurrently (global Limiter caps server requests)
        key, prompt, _ = kt; rf = os.path.join(raw, f"{o}_{key}.txt")
        if os.path.exists(rf):
            return open(rf, encoding="utf-8").read()
        txt, cost = chat(prompt, a.gen_max, a.temp, log)
        if txt is not None:
            open(rf, "w", encoding="utf-8").write(txt); print(f"  {o} {key}: out {cost['out_tok']} tok {cost['tg_tps']} tok/s {cost['sec']}s finish {cost['finish']}", flush=True)
        return txt
    with cf.ThreadPoolExecutor(len(calls)) as ex:
        TXT = list(ex.map(gen, calls))
    for (key, _, dk), txt in zip(calls, TXT):
        if txt is None:
            continue
        for j in jlines(txt):
            if key.startswith("fact"):
                f, ev = str(j.get("f") or "").strip(), str(j.get("ev") or "").strip()
                if a.corpus == "real":
                    d = dk  # the part is '문서 1' inside its own prompt
                else:
                    try:
                        d = int(j.get("d") or dk)
                    except Exception:
                        d = dk
                if (norm(f), norm(ev)) in seen_f:  # the same fact from both halves / twice
                    continue
                seen_f.add((norm(f), norm(ev)))
                fid = len(facts); facts.append(dict(fid=fid, d=d, f=f, ev=ev))
                for x in j.get("qs") or []:
                    if isinstance(x, dict) and isinstance(x.get("q"), str) and isinstance(x.get("a"), str):
                        cand.append(dict(org=o, fid=fid, form=str(x.get("form") or "direct"), q=x["q"].strip(), a=x["a"].strip(), call=key))
                cand.append(dict(org=o, fid=fid, form="cloze", q="", a="", call="cloze"))  # filled after the fact check
            else:
                F = [x for x in j.get("facts") or [] if isinstance(x, dict)]
                if isinstance(j.get("q"), str) and isinstance(j.get("a"), str):
                    cand.append(dict(org=o, fid=None, form="cross", q=j["q"].strip(), a=j["a"].strip(), call=key,
                                     xf=[dict(d=x.get("d"), f=str(x.get("f") or "").strip(), ev=str(x.get("ev") or "").strip()) for x in F]))
    # ---- fact checks (deterministic)
    for F in facts:
        try:
            F["d"] = int(F["d"])
        except Exception:
            F["d"] = -1
        dd = find_ev(F["ev"], F["d"], ND)
        F["bad"] = ("no_fact" if len(norm(F["f"])) < 1 else "ev_not_found" if dd is None else "fact_not_in_ev" if norm(F["f"]) not in norm(F["ev"]) else None)
        if dd is not None:
            F["d"] = dd
        F["kf"] = bool(SP.keyfacts(F["f"]))
    for c in cand:
        if c["form"] == "cloze":
            F = facts[c["fid"]]
            if not F["bad"]:
                K = [k for k in SP.keyfacts(F["f"]) if k in F["ev"]]
                if len(norm(F["f"])) > 12 and K:  # long span: mask only its key-fact strings (the value, not the whole clause)
                    masked = F["ev"]
                    for k in K:
                        masked = masked.replace(k, "___")
                    ans = ", ".join(K)
                else:
                    masked, ans = F["ev"].replace(F["f"], "___"), F["f"]
                if "___" in masked:
                    c["q"] = f"「{T.get(F['d'], '')}」에 적힌 다음 문장의 빈칸에 들어갈 말은 무엇입니까? \"{masked}\""; c["a"] = ans
                    c["left"] = round(len(norm(masked.replace("___", ""))) / max(1, len(norm(F["ev"]))), 3)
    # ---- item checks
    St = collections.Counter(facts=len(facts), facts_ok=sum(not F["bad"] for F in facts), facts_kf=sum(bool(F["kf"]) and not F["bad"] for F in facts), candidates=len(cand))
    St.update(f"fact_{F['bad']}" for F in facts if F["bad"])

    def det(c):
        if c["form"] == "cross":
            xf = c.get("xf") or []
            if len(xf) < 2 or len({x["d"] for x in xf}) < 2:
                return "cross_lt2docs"
            for x in xf:
                try:
                    x["d"] = int(x["d"])
                except Exception:
                    x["d"] = -1
                dd = find_ev(x["ev"], x["d"], ND)
                if dd is None:
                    return "ev_not_found"
                x["d"] = dd
                if not norm(x["f"]) or norm(x["f"]) not in norm(x["ev"]):
                    return "fact_not_in_ev"
                if not has_fact(c["a"], x["f"]):
                    return "answer_lacks_fact"
                if has_fact(c["q"], x["f"]):
                    return "fact_in_question"
            return "han_chars" if HAN.search(c["q"] + c["a"]) else None
        F = facts[c["fid"]]
        if F["bad"]:
            return "fact_" + F["bad"]
        if not c["q"]:
            return "cloze_unmaskable"
        if HAN.search(c["q"] + c["a"]):
            return "han_chars"
        if c["form"] == "cloze":
            return "cloze_trivial" if c.get("left", 0) < 0.5 else None
        if c["form"] == "reverse":
            if not has_fact(c["q"], F["f"]):
                return "reverse_q_lacks_fact"
            return "reverse_is_direct" if SP.keyfacts(F["f"]) and has_fact(c["a"], F["f"]) else None
        if c["form"] == "why":  # the fact sits in the question or the answer; the reason is checked by re-answer F1 / judge
            return None if has_fact(c["q"] + " " + c["a"], F["f"]) else "why_lacks_fact"
        if c["form"] not in FORMS:
            return "unknown_form"
        if not has_fact(c["a"], F["f"]):
            return "answer_lacks_fact"
        if has_fact(c["q"], F["f"]):
            return "fact_in_question"
        return None

    cache_fn = os.path.join(raw, f"{o}_reans.jsonl"); RC = {}
    if os.path.exists(cache_fn):
        for l in open(cache_fn, encoding="utf-8"):
            if l.strip():
                j = json.loads(l); RC[j["k"]] = j
    lock = __import__("threading").Lock()

    def reans(c):
        """cached wrapper (re-selection after q4select re-runs no model call)"""
        if c["form"] == "cloze":
            return None
        k = c["form"] + "\x00" + c["q"] + "\x00" + c["a"] + "\x00" + json.dumps(c.get("xf") or facts[c["fid"]]["f"], ensure_ascii=False)
        if k in RC:
            c["reanswer"] = RC[k].get("ra"); return RC[k]["r"]
        r = reans_(c)
        if r not in ("reanswer_error",):
            with lock:
                RC[k] = dict(k=k, r=r, ra=c.get("reanswer"))
                open(cache_fn, "a", encoding="utf-8").write(json.dumps(RC[k], ensure_ascii=False) + "\n")
        return r

    def reans_(c):
        """the model answers again from the evidence only: must contain the fact span(s) (reverse: F1 >= 0.5 or judge says same)"""
        EV = [x["ev"] for x in c["xf"]] if c["form"] == "cross" else [facts[c["fid"]]["ev"]]
        ev = "\n".join(f"[근거 {i + 1}] {e}" for i, e in enumerate(EV))
        ra, _ = chat(ST.REANS.format(ev=ev, q=c["q"]), 160, 0.0, log, sys_=None)
        if ra is None:
            return "reanswer_error"
        c["reanswer"] = ra
        if ra.strip().startswith(ST.NONE):
            return "evidence_insufficient"
        if c["form"] in ("reverse", "why"):
            if ST.charf1(ra, c["a"]) >= 0.5:
                return None
            j, _ = chat(ST.JUDGE.format(q=c["q"], a=c["a"], b=ra), 8, 0.0, log, sys_=None)
            if j is None:
                return "reanswer_error"  # not cached; a re-run retries it
            return None if j and "같음" in j and "다름" not in j else "reanswer_disagree"
        need = [x["f"] for x in c["xf"]] if c["form"] == "cross" else [facts[c["fid"]]["f"]]
        return None if all(has_fact(ra, f) for f in need) else "reanswer_misses_fact"

    if a.corpus == "real":  # sealed real-doc questions (all forms): exact normalized or char-F1 >= 0.8, in-process only
        SQ = SEALED_Q if SEALED_Q else SEALED_Q.extend(sealed_questions()) or SEALED_Q
        overlap = lambda q: (lambda k: k in SQ or any(ST.charf1(k, s) >= 0.8 for s in SQ))(MC.nrm(q).replace(" ", ""))
    else:
        allq = {MC.nrm(r["q"]) for r in MC.test_qs(MC.ORGS)}; tqo = QP.org_test_questions(o)
        overlap = lambda q: MC.nrm(q) in allq or QP.near_test(q, tqo)
    seen = []
    for c in cand:
        r = det(c)
        if not r:
            k = MC.nrm(c["q"])
            r = ("test_overlap" if overlap(c["q"]) else
                 "dup" if any(k == s or ST.charf1(c["q"], s) >= 0.85 for s in seen) else None)
            if not r:
                seen.append(k)
        if r:
            c["drop"] = r
    todo = [c for c in cand if "drop" not in c]
    with cf.ThreadPoolExecutor(a.vpar) as ex:
        for c, r in zip(todo, ex.map(reans, todo)):
            if r:
                c["drop"] = r
    St.update("drop_" + c["drop"] if "drop" in c else "kept_" + c["form"] for c in cand)
    # ---- selection
    target = (a.target_dry if a.dry_run else a.target_real if a.corpus == "real" else round(a.target_mult * target_of(o, a)))
    kept = [c for c in cand if "drop" not in c]; byfact = collections.defaultdict(dict)
    for c in kept:
        if c["fid"] is not None:
            byfact[c["fid"]].setdefault(c["form"], c)
    cross = [c for c in kept if c["form"] == "cross"]; n_cross = min(len(cross), round(0.15 * target))
    order = sorted(byfact, key=lambda f: (not facts[f]["kf"], facts[f]["d"], f))
    perdoc = collections.defaultdict(list)
    for f in order:
        perdoc[facts[f]["d"]].append(f)
    rr = []  # key-fact facts first, then round-robin over documents
    for kfpass in (True, False):
        lists = {d: [f for f in L if facts[f]["kf"] == kfpass] for d, L in perdoc.items()}
        while any(lists.values()):
            for d in sorted(lists):
                if lists[d]:
                    rr.append(lists[d].pop(0))
    sel = cross[:n_cross]
    for f in rr:
        if len(sel) >= target:
            break
        sel += [byfact[f][m] for m in FORMS if m in byfact[f]][:min(a.forms, target - len(sel))]
    out = []
    for i, c in enumerate(sel):
        ev = ([dict(d=x["d"], s=x["ev"]) for x in c["xf"]] if c["form"] == "cross" else [dict(d=facts[c["fid"]]["d"], s=facts[c["fid"]]["ev"])])
        t = "cross" if c["form"] == "cross" else "why" if c["form"] == "why" else "fact"
        out.append(dict(i=i, org=o, q=c["q"], a=c["a"], t=t, form=c["form"], f=[x["f"] for x in c["xf"]] if c["form"] == "cross" else [facts[c["fid"]]["f"]],
                        kf=bool(c["form"] == "cross" or facts[c["fid"]]["kf"]), teacher="qwen4_factbind", ev=ev))
    covered = {c["fid"] for c in sel if c["fid"] is not None}
    S = dict(org=o, target=target, selected=len(out), forms=dict(collections.Counter(x["form"] for x in out)), facts_covered=len(covered),
             facts_ok=St["facts_ok"], facts_kf_ok=St["facts_kf"], kf_share=round(sum(x["kf"] for x in out) / max(1, len(out)), 3),
             forms_per_fact=round(sum(1 for c in sel if c["fid"] is not None) / max(1, len(covered)), 2),
             pass_rate_det_and_reanswer=round(len(kept) / max(1, len(cand)), 3), counts=dict(St))
    with open(os.path.join(out_dir, f"items_{o}.jsonl"), "w", encoding="utf-8") as fo:
        for c in cand:
            fo.write(json.dumps(c, ensure_ascii=False) + "\n")
    os.makedirs(os.path.join(out_dir, "verified"), exist_ok=True)
    with open(os.path.join(out_dir, "verified", f"selfstudy_{o}.jsonl"), "w", encoding="utf-8") as fo:
        for x in out:
            fo.write(json.dumps(x, ensure_ascii=False) + "\n")
    json.dump(dict(stats=S, facts=facts), open(os.path.join(out_dir, f"_stats_{o}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{o} factbind: {json.dumps(S, ensure_ascii=False)}", flush=True)
    return S


def target_of(o, a):
    """L1's item count for this org after the same test-overlap filter (q4_pilot.items_for rules), else --target"""
    fn = os.path.join(QP.SS, "verified", f"selfstudy_{o}.jsonl"); prov = False
    if not os.path.exists(fn):  # provisional (before q4select): kept items of strong_teach's items file, capped; re-trim later (cached re-answers)
        fn = os.path.join(QP.SS, f"items_{o}.jsonl"); prov = True
        if not os.path.exists(fn):
            return a.target
    allq = {MC.nrm(r["q"]) for r in MC.test_qs(MC.ORGS)}; tqo = QP.org_test_questions(o); n = 0
    for l in open(fn, encoding="utf-8"):
        if l.strip():
            j = json.loads(l)
            if prov and "drop" in j:
                continue
            if not (MC.nrm(j["q"]) in allq or str(j["a"]).strip().startswith(MC.STRONG_NONE) or QP.near_test(j["q"], tqo)):
                n += 1
    print(f"{o} target {min(n, a.cap) if prov else n} ({'provisional: strong_teach items kept, cap ' + str(a.cap) if prov else 'L1 verified'})", flush=True)
    return min(n, a.cap) if prov else n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--orgs", required=True); ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    ap.add_argument("--nfact", type=int, default=14, help="facts per document call"); ap.add_argument("--ncross", type=int, default=15)
    ap.add_argument("--forms", type=int, default=4, help="question forms kept per fact"); ap.add_argument("--target", type=int, default=160)
    ap.add_argument("--cap", type=int, default=380, help="provisional target cap (= strong_teach q4select --cap)")
    ap.add_argument("--target-dry", dest="target_dry", type=int, default=30); ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--gen-max", dest="gen_max", type=int, default=8192); ap.add_argument("--vpar", type=int, default=12); ap.add_argument("--par", type=int, default=1)
    ap.add_argument("--lo", type=int, default=6); ap.add_argument("--hi", type=int, default=12)
    # P5 options (p5_plan.md): engine, output dir, corpus, coverage
    ap.add_argument("--engine", choices=["llama", "vllm"], default="llama"); ap.add_argument("--endpoint", default=None, help="base URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--port", type=int, default=None); ap.add_argument("--model", default=None, help="vLLM served model name (default: first of /v1/models)")
    ap.add_argument("--concurrency", type=int, default=None, help="fixed request cap (sets lo = hi)")
    ap.add_argument("--out", default=None, help="output dir (default memwork/selfstudy_qwen4_fb)")
    ap.add_argument("--corpus", choices=["synth", "real"], default="synth"); ap.add_argument("--fact_split", type=int, default=1, help="2 = two fact calls per document (front / back half)")
    ap.add_argument("--cross_calls", type=int, default=2); ap.add_argument("--target_mult", type=float, default=1.0, help="target = mult x L1 count")
    ap.add_argument("--target_real", type=int, default=10 ** 6, help="real corpus: keep every fact (forms rule) unless capped")
    ap.add_argument("--part_max", type=int, default=8000, help="real corpus: max document tokens per call")
    ap.add_argument("--offline", action="store_true", help="test: no server checks (raw/ cache or a stub endpoint)")
    a = ap.parse_args()
    global FB
    if a.out:
        FB = os.path.abspath(a.out)
    if a.endpoint or a.port:
        ST.Q4_URL = (a.endpoint or f"http://127.0.0.1:{a.port}").rstrip("/")
    ENGINE["name"] = a.engine
    if a.concurrency:
        a.lo = a.hi = a.concurrency
    if a.offline:
        globals()["server_ok"] = lambda: True
    if a.engine == "vllm":
        ENGINE["model"] = a.model or (lambda: json.loads(urllib.request.urlopen(ST.Q4_URL + "/v1/models", timeout=30).read())["data"][0]["id"])()
        print(f"engine vllm {ST.Q4_URL} model {ENGINE['model']}", flush=True)
    os.makedirs(FB, exist_ok=True); log = os.path.join(FB, "_cost.jsonl"); LIM.lo, LIM.hi = a.lo, a.hi
    # every org starts as soon as its L1 self-study (strong_teach items_<o>.jsonl) exists; the Limiter caps concurrent requests
    pending = a.orgs.split(","); futs = {}; R = []
    with cf.ThreadPoolExecutor(max(a.par, len(pending))) as ex:
        while pending:
            ready = [o for o in pending if a.dry_run or a.corpus == "real" or os.path.exists(os.path.join(QP.SS, f"items_{o}.jsonl"))]
            for o in ready:
                futs[o] = ex.submit(gen_org, o, a, log); pending.remove(o); print(f"{time.strftime('%H:%M')} start {o} (limit {LIM.limit()})", flush=True)
            if pending:
                time.sleep(60)
        for o, f in futs.items():
            try:
                R.append(f.result())
            except Exception as e:
                print(f"{o} FAILED {e}", flush=True)
    json.dump(R, open(os.path.join(FB, "_dry" if a.dry_run else "", "_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if not (a.dry_run or a.offline):  # engine record per org (p5_plan.md engine rule)
        eng = f"vLLM NVFP4 ({ENGINE['model']})" if a.engine == "vllm" else "llama.cpp UD-Q4_K_M GGUF"
        with open(_paths.xp("~/eag_runs/q4lora/ENGINE_MANIFEST.txt"), "a", encoding="utf-8") as f:
            for r in R:
                f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} q4q_factbind {r['org']} -> {FB} : {eng}, {r['selected']} items\n")


if __name__ == "__main__":
    main()
