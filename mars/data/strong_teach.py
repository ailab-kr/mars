"""Strong-teacher answers for the mem_cdist v4 arms (kd_strong / sft_strong / kd_strong_mix).  Synthetic corpus only.
Teachers (text only): claude (Claude Code CLI, claude-sonnet-5-5), codex (Windows Codex CLI, work dir with the docs + question list),
gemini (Antigravity CLI `agy`, gemini-4-neon-high).  Each reads ONE organisation's 8 synthetic documents (synth/corpus/sDDD_K.md)
and answers that organisation's TRAINING questions (= mem_cdist.train_qs: train/ + train_div/, deduplicated, minus any question
that also appears among the test questions).  Nothing else goes out: no test question, no gold answer.
  python strong_teach.py prep                       -> memwork/strong_work/<org>/{questions.jsonl, docs/} (+ _gold/<org>.jsonl, never sent)
  python strong_teach.py ask --teacher claude|codex|gemini [--orgs s000,s002] [--batch 80] [--par 4]
                                                    -> memwork/strong_answers/<teacher>_<org>.jsonl ({"i", "org", "q", "a", ...})
  python strong_teach.py stats                      -> coverage, mean length, "문서에 없음" rate, char-F1 vs gold per teacher
Every answer is checked (present, non-empty, <= 200 chars); missing / too long ones are asked again (up to --rounds rounds);
an answer still too long after that is cut at the last sentence end <= 200 chars (flag cut=true).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, concurrent.futures as cf, json, os, re, shutil, subprocess, sys, tempfile, threading, time

HERE = _paths.ROOT
WORK = os.path.join(HERE, "memwork", "strong_work"); OUTD = os.path.join(HERE, "memwork", "strong_answers")
ASSIGN = dict(claude=["s000", "s002", "s004", "s006", "s008"], codex=["s010", "s012", "s014", "s016", "s018"], gemini=["s020", "s022", "s024", "s026", "s028"])
MODELS = dict(claude="claude-sonnet-5-5", codex="", gemini="gemini-4-neon-high")
CLAUDE = os.environ.get("MARS_CLAUDE_EXE", "claude.exe")  # MARS: was a fixed per-user path
CODEX_WIN = os.environ.get("MARS_CODEX_EXE", "codex.exe")  # MARS: was a fixed per-user path
AGY = _paths.xp("~/.local/bin/agy")
NONE = "문서에 없음"
MAXLEN = 200
RULES = (f"규칙:\n- 각 질문에 위 문서 내용만 근거로 답하세요. 문서 밖 지식으로 추측하지 마세요.\n"
         f"- 답은 한국어 1~2문장으로 간결하게 쓰세요({MAXLEN}자 이내). 머리말('문서에 따르면' 등), 마크다운, 목록, 굵은 글씨는 쓰지 마세요.\n"
         f"- 문서에 나오는 숫자, 날짜, 이름, 명칭, 코드는 문서에 적힌 그대로 쓰세요.\n"
         f"- 문서에 답이 없으면 답을 정확히 \"{NONE}\"이라고 쓰세요.\n"
         f"- 질문마다 JSON 한 줄씩 출력하세요: {{\"i\": 질문 번호, \"a\": \"답\"}}. 모든 번호에 답하세요. 다른 텍스트는 쓰지 마세요.")
SYS = "You answer questions about internal documents of an organisation, strictly from the documents given, in Korean, as JSON lines."
LOCK = threading.Lock()


def docs_block(o):
    from mem_cdist import docs_of
    return "\n\n".join(f"=== 문서 {k + 1} ===\n{d}" for k, d in enumerate(docs_of(o)))


def questions(o):
    return [json.loads(l) for l in open(os.path.join(WORK, o, "questions.jsonl"), encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- prep
def prep(a):
    from mem_cdist import TRAIN, train_qs, test_qs, nrm, SYN
    tq = {nrm(r["q"]) for r in test_qs(sorted(set(TRAIN) | {o for v in ASSIGN.values() for o in v}))}
    os.makedirs(os.path.join(WORK, "_gold"), exist_ok=True); tot = 0
    for o in TRAIN:
        qs = [r for r in train_qs([o]) if nrm(r["q"]) not in tq]; d = os.path.join(WORK, o); os.makedirs(os.path.join(d, "docs"), exist_ok=True)
        with open(os.path.join(d, "questions.jsonl"), "w", encoding="utf-8") as f:
            for i, r in enumerate(qs):
                f.write(json.dumps(dict(i=i, q=r["q"]), ensure_ascii=False) + "\n")
        with open(os.path.join(WORK, "_gold", f"{o}.jsonl"), "w", encoding="utf-8") as f:
            for i, r in enumerate(qs):
                f.write(json.dumps(dict(i=i, q=r["q"], a=r["a"], src=r["src"], chunk=r["chunk"]), ensure_ascii=False) + "\n")
        import glob as _g
        for fn in _g.glob(os.path.join(SYN, "corpus", f"{o}_*.md")):
            shutil.copy(fn, os.path.join(d, "docs", os.path.basename(fn)))
        tot += len(qs); print(o, len(qs), flush=True)
    print("total", tot)


# ---------------------------------------------------------------- backends
def gemini_remaining():
    p = subprocess.run([AGY, "usage"], stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", timeout=120)
    m = re.search(r"Gemini Models\s+Five Hour Limit Remaining\s+(\d+)%", p.stdout); w = re.search(r"Gemini Models\s+Weekly Limit Remaining\s+(\d+)%", p.stdout)
    return (int(m.group(1)) if m else None), (int(w.group(1)) if w else None)


def call(teacher, prompt, o, tag):
    """-> (text, cost dict)"""
    if teacher == "claude":
        cmd = [CLAUDE, "-p", "--model", MODELS["claude"], "--output-format", "json", "--tools", "", "--no-session-persistence", "--strict-mcp-config",
               "--setting-sources", "", "--system-prompt", SYS]
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=1800, cwd=tempfile.gettempdir())
        d = json.loads(p.stdout)
        if d.get("is_error"):
            raise RuntimeError(str(d.get("result"))[:300])
        u = d.get("usage") or {}
        return d["result"], dict(usd=d.get("total_cost_usd") or 0.0, in_tok=(u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0), out_tok=u.get("output_tokens") or 0)
    if teacher == "gemini":
        rem, _ = gemini_remaining()
        if rem is not None and rem < 25:
            raise SystemExit(f"gemini 5-hour remaining {rem}% < 25% -> stop")
        p = subprocess.run([AGY, "-p", prompt, "--model", MODELS["gemini"], "--output-format", "json"], stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                           timeout=1800, cwd=tempfile.gettempdir())
        try:
            d = json.loads(p.stdout); txt = d.get("response") or d.get("result") or p.stdout
        except Exception:
            txt = p.stdout
        if not txt.strip():
            raise RuntimeError("agy empty output: " + p.stderr[-300:])
        return txt, dict(calls=1)
    if teacher == "codex":  # Windows Codex in the org's work dir: reads docs/ + the question file, writes the answer file
        wd = os.path.join(WORK, o); qf, af = f"ask_{tag}.jsonl", f"ans_{tag}.jsonl"
        with open(os.path.join(wd, qf), "w", encoding="utf-8") as f:
            f.write(prompt)  # the question lines for this call
        for x in (af, f"last_{tag}.txt"):
            if os.path.exists(os.path.join(wd, x)):
                os.remove(os.path.join(wd, x))
        task = (f"이 폴더의 docs/ 안 문서 8개(한 조직의 내부 문서, UTF-8)를 모두 읽고, {qf} 의 각 줄 질문({{\"i\", \"q\"}})에 답하세요. "
                f"이 폴더 밖의 파일은 열지 마세요. 답은 반드시 당신이 문서를 읽고 직접 쓰세요(키워드 매칭 스크립트 등으로 자동 생성 금지). "
                + RULES.replace("출력하세요", f"{af} 파일에 UTF-8로 쓰세요").replace("다른 텍스트는 쓰지 마세요.", "파일에는 JSON 줄만 쓰세요.")
                + f" 다 쓰면 python으로 {af} 의 줄 수와 i 목록이 {qf} 와 같은지 확인하세요.")
        wwd = subprocess.run(["wslpath", "-w", wd], capture_output=True, text=True).stdout.strip()
        cmd = [CODEX_WIN, "exec", "-s", "workspace-write", "--skip-git-repo-check", "-C", wwd, "-o", wwd + "\\" + f"last_{tag}.txt", task]
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600, cwd=wd)
        m = re.search(r"tokens used\s*\n?\s*([\d,]+)", p.stdout + "\n" + p.stderr)
        txt = open(os.path.join(wd, af), encoding="utf-8").read() if os.path.exists(os.path.join(wd, af)) else ""
        if not txt.strip():
            raise RuntimeError("codex wrote no answers: " + (p.stderr or p.stdout)[-300:])
        return txt, dict(calls=1, tokens=int(m.group(1).replace(",", "")) if m else 0)
    if teacher == "qwen4":  # v5: local llama-server (documents first = shared prefix per org, questions last)
        return q4_chat([dict(role="system", content=SYS), dict(role="user", content=prompt)], 8192)
    raise ValueError(teacher)


def parse(txt, valid):
    out = {}
    for l in txt.replace("```json", "\n").replace("```", "\n").split("\n"):
        l = l.strip().rstrip(",")
        if not l.startswith("{"):
            continue
        try:
            j = json.loads(l)
        except Exception:
            continue
        k = next((j[x] for x in ("i", "qid", "index", "id") if x in j), None); a_ = j.get("a", j.get("answer"))
        try:
            k = int(k)
        except Exception:
            continue
        if k in valid and isinstance(a_, str) and a_.strip():
            out[k] = re.sub(r"\s+", " ", a_).strip()
    return out


def cut(s):
    if len(s) <= MAXLEN:
        return s
    t = s[:MAXLEN]; m = max(t.rfind(". "), t.rfind("다."), t.rfind("요."))
    return t[:m + 2].strip() if m > 40 else t.strip()


# ---------------------------------------------------------------- ask
def ask(a):
    T = a.teacher; orgs = [o for o in (a.orgs.split(",") if a.orgs else ASSIGN[T])]; os.makedirs(OUTD, exist_ok=True)
    costf = os.path.join(OUTD, f"_cost_{T}.jsonl"); t0 = time.time()
    if T == "gemini":
        print("gemini usage before:", gemini_remaining(), flush=True)

    def state(o):
        fn = os.path.join(OUTD, f"{T}_{o}.jsonl")
        return {j["i"]: j for j in (json.loads(l) for l in open(fn, encoding="utf-8") if l.strip())} if os.path.exists(fn) else {}

    def save(o, Q, got, rnd):
        fn = os.path.join(OUTD, f"{T}_{o}.jsonl")
        with LOCK:
            have = state(o)
            for i, ans in got.items():
                if i not in have or (len(have[i]["a"]) > MAXLEN and len(ans) <= MAXLEN):
                    have[i] = dict(i=i, org=o, q=Q[i]["q"], a=ans, teacher=T, model=MODELS[T] or "codex-default", round=rnd)
            with open(fn + ".tmp", "w", encoding="utf-8") as f:
                for i in sorted(have):
                    f.write(json.dumps(have[i], ensure_ascii=False) + "\n")
            os.replace(fn + ".tmp", fn)

    def job(o, idx, rnd, Q):
        tag = f"r{rnd}_{idx[0]:04d}"; extra = ("\n(이전 답이 너무 길었거나 빠졌던 질문입니다. 반드시 " + str(MAXLEN) + "자 이내로 답하세요.)") if rnd > 0 else ""
        qlines = "\n".join(json.dumps(dict(i=i, q=Q[i]["q"]), ensure_ascii=False) for i in idx)
        prompt = qlines + "\n" if T == "codex" else f"{docs_block(o)}\n\n=== 질문 ({len(idx)}개) ===\n{qlines}\n\n{RULES}{extra}\n"
        raw = os.path.join(WORK, f"_raw_{T}"); os.makedirs(raw, exist_ok=True)
        for att in range(3):
            try:
                txt, cost = call(T, prompt, o, tag); break
            except SystemExit:
                raise
            except Exception as e:
                print(f"  {o} {tag} attempt {att} failed: {str(e)[:200]}", flush=True); time.sleep(20 * (att + 1))
        else:
            return 0
        open(os.path.join(raw, f"{o}_{tag}.txt"), "w", encoding="utf-8").write(txt)
        got = parse(txt, set(idx)); save(o, Q, got, rnd)
        with LOCK:
            open(costf, "a", encoding="utf-8").write(json.dumps(dict(org=o, tag=tag, n=len(idx), got=len(got), t=time.strftime("%H:%M:%S"), **cost)) + "\n")
        print(f"  {T} {o} {tag}: {len(got)}/{len(idx)} answers t={time.time() - t0:.0f}s", flush=True)
        return len(got)

    for rnd in range(a.rounds):
        jobs = []
        for o in orgs:
            Q = {q["i"]: q for q in questions(o)}; have = state(o)
            todo = [i for i in sorted(Q) if i not in have or len(have[i]["a"]) > MAXLEN][:a.limit or None]  # --limit: quick test
            bsz = a.batch if rnd == 0 else max(10, a.batch // 2)
            jobs += [(o, todo[k:k + bsz], rnd, Q) for k in range(0, len(todo), bsz)]
        print(f"{T} round {rnd}: {len(jobs)} calls, {sum(len(j[1]) for j in jobs)} questions", flush=True)
        if not jobs:
            break
        if T == "codex":  # several orgs at once, but one call at a time inside an org (they share the work dir)
            by = {}
            for j in jobs:
                by.setdefault(j[0], []).append(j)
            with cf.ThreadPoolExecutor(a.par) as ex:
                list(ex.map(lambda L: [job(*j) for j in L], by.values()))
        else:
            with cf.ThreadPoolExecutor(a.par) as ex:
                list(ex.map(lambda j: job(*j), jobs))
    for o in orgs:  # final validation: cut what is still too long
        Q = {q["i"]: q for q in questions(o)}; have = state(o); fn = os.path.join(OUTD, f"{T}_{o}.jsonl"); n_cut = 0
        for i, j in have.items():
            if len(j["a"]) > MAXLEN:
                j["a"] = cut(j["a"]); j["cut"] = True; n_cut += 1
        with open(fn, "w", encoding="utf-8") as f:
            for i in sorted(have):
                f.write(json.dumps(have[i], ensure_ascii=False) + "\n")
        print(f"{T} {o}: {len(have)}/{len(Q)} answered, cut {n_cut}", flush=True)
    if T == "gemini":
        print("gemini usage after:", gemini_remaining(), flush=True)
    print(f"{T} done {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- stats
def stats(a):
    from mem_cdist import gen_scores, mean
    rep = {}
    for T, orgs in ASSIGN.items():
        R = dict(orgs={}, n_q=0, n_ans=0); allr = []
        for o in orgs:
            fq = os.path.join(WORK, o, "questions.jsonl"); fa = os.path.join(OUTD, f"{T}_{o}.jsonl")
            if not os.path.exists(fq):
                continue
            G = {j["i"]: j for j in (json.loads(l) for l in open(os.path.join(WORK, "_gold", f"{o}.jsonl"), encoding="utf-8"))}
            A = [json.loads(l) for l in open(fa, encoding="utf-8")] if os.path.exists(fa) else []
            rows = [dict(len=len(x["a"]), none=float(x["a"].strip().startswith(NONE)), cut=float(bool(x.get("cut"))), **gen_scores(x["a"], G[x["i"]]["a"])) for x in A]
            allr += rows; R["n_q"] += len(G); R["n_ans"] += len(A)
            R["orgs"][o] = dict(coverage=round(len(A) / len(G), 4), n=len(A), mean_len=mean([r["len"] for r in rows]), none_rate=mean([r["none"] for r in rows]),
                                charf1=mean([r["charf1"] for r in rows]), charf1_all=mean([r["charf1_all"] for r in rows]))
        if not R["n_q"]:
            continue
        R.update(coverage=round(R["n_ans"] / R["n_q"], 4), mean_len=mean([r["len"] for r in allr]), none_rate=mean([r["none"] for r in allr]), cut_rate=mean([r["cut"] for r in allr]),
                 charf1=mean([r["charf1"] for r in allr]), charf1_all=mean([r["charf1_all"] for r in allr]), contain=mean([r["contain"] for r in allr]), tokf1=mean([r["tokf1"] for r in allr]))
        cf_ = os.path.join(OUTD, f"_cost_{T}.jsonl")
        if os.path.exists(cf_):
            C = [json.loads(l) for l in open(cf_, encoding="utf-8")]
            R["cost"] = dict(calls=len(C), usd=round(sum(c.get("usd", 0) for c in C), 3), out_tok=sum(c.get("out_tok", 0) for c in C), in_tok=sum(c.get("in_tok", 0) for c in C),
                             codex_tokens=sum(c.get("tokens", 0) for c in C))
        rep[T] = R
    ts = _paths.xp("~/eag_runs/mem/cdist/teacher_short/meta.json")
    if os.path.exists(ts):
        rep["teacher_short_reference"] = json.load(open(ts))["teacher_vs_gold_on_train"]
    json.dump(rep, open(os.path.join(OUTD, "_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for T, R in rep.items():
        if "orgs" in R:
            print(f"{T:7s} cov {R['coverage']:.3f} len {R['mean_len']} none {R['none_rate']} cut {R['cut_rate']} charf1 {R['charf1']} charf1_all {R['charf1_all']} cost {R.get('cost')}")
    print("teacher_short:", rep.get("teacher_short_reference"))


# ================================================================ v5: local Qwen4-35B-A3B teacher (llama-server, 127.0.0.1:8790)
# q4ask   : Qwen4 answers the SAME training questions (same prompt / RULES / batches / checks as ask) -> memwork/strong_answers_qwen4/
#           (a separate folder, so mem_cdist's v4 strong_answers() still finds exactly one teacher file per org in strong_answers/)
# q4stats : coverage / length / none rate / char-F1 vs gold for qwen4 (same numbers as stats) -> strong_answers_qwen4/_stats.json + _done.json
# q4self  : self-study.  Qwen4 reads the org's 8 documents and writes its OWN curriculum (never sees the training or test questions):
#           per document fact questions (section by section) + why questions; cross-document questions (document pairs); org overview
#           questions.  Each item = question, concise answer, verbatim evidence quote(s) with document number.  Verification:
#           (1) every quote must occur verbatim (whitespace / markdown normalised) in the cited document (a quote found only in another
#           document is re-attributed, counted); (2) re-answer: Qwen4 answers the question again from the quotes ONLY; keep if char-F1
#           >= 0.5, else a same/different judge call decides; (3) near-duplicate questions dropped.  -> memwork/selfstudy_qwen4/items_<org>.jsonl
# q4select: verified/ (kept, capped at --cap per org) and unverified/ (all parsed items, same count per org) + _stats.json + _done.json
import collections, random as _rnd
import urllib.request

Q4_URL = os.environ.get("Q4_URL", "http://127.0.0.1:8790")
Q4_OUT = os.path.join(HERE, "memwork", "strong_answers_qwen4"); SS_DIR = os.path.join(HERE, "memwork", "selfstudy_qwen4")
Q4_ORGS = ASSIGN["claude"] + ASSIGN["codex"] + ASSIGN["gemini"]
Q4_MODEL = "Qwen4-35B-A3B-UD-Q4_K_M (llama.cpp b12973)"
Q4_KW = json.loads(os.environ.get("Q4_KW", '{"enable_thinking": false}'))


def q4_chat(msgs, max_tokens, temp=0.0, log=None):
    body = dict(messages=msgs, max_tokens=max_tokens, temperature=temp, top_p=0.95 if temp > 0 else 1.0, cache_prompt=True, chat_template_kwargs=Q4_KW)
    req = urllib.request.Request(Q4_URL + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read().decode("utf-8"))
    m = d["choices"][0]["message"]; txt = m.get("content") or ""; u = d.get("usage") or {}; tm = d.get("timings") or {}
    cost = dict(in_tok=u.get("prompt_tokens", 0), out_tok=u.get("completion_tokens", 0), cached=tm.get("cache_n"), pp_tps=round(tm.get("prompt_per_second") or 0, 1),
                tg_tps=round(tm.get("predicted_per_second") or 0, 1), sec=round(time.time() - t0, 1), think=len(m.get("reasoning_content") or ""), finish=d["choices"][0].get("finish_reason"))
    if log:
        with LOCK:
            open(log, "a", encoding="utf-8").write(json.dumps(cost) + "\n")
    return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip(), cost


def q4ask(a):
    """= ask() with teacher qwen4 (llama-server backend), output folder strong_answers_qwen4/"""
    global OUTD
    OUTD = Q4_OUT; os.makedirs(Q4_OUT, exist_ok=True); MODELS["qwen4"] = Q4_MODEL; ASSIGN.setdefault("qwen4", Q4_ORGS)
    a.teacher = "qwen4"
    if a.subset:  # time budget: a fixed random subset of the training questions per org (already answered ones count toward it)
        global questions
        full = questions

        def questions(o):
            Q = full(o); fn = os.path.join(OUTD, f"qwen4_{o}.jsonl")
            done = {json.loads(l)["i"] for l in open(fn, encoding="utf-8")} if os.path.exists(fn) else set()
            rest = [q for q in Q if q["i"] not in done]; _rnd.Random(f"q4sub|{o}").shuffle(rest)
            keep = done | {q["i"] for q in rest[:max(0, a.subset - len(done))]}
            return [q for q in Q if q["i"] in keep]
    ask(a)


def q4stats(a):
    from mem_cdist import gen_scores, mean
    T = "qwen4"; R = dict(orgs={}, n_q=0, n_ans=0); allr = []
    for o in Q4_ORGS:
        G = {j["i"]: j for j in (json.loads(l) for l in open(os.path.join(WORK, "_gold", f"{o}.jsonl"), encoding="utf-8"))}
        fa = os.path.join(Q4_OUT, f"{T}_{o}.jsonl"); A = [json.loads(l) for l in open(fa, encoding="utf-8")] if os.path.exists(fa) else []
        rows = [dict(len=len(x["a"]), none=float(x["a"].strip().startswith(NONE)), cut=float(bool(x.get("cut"))), **gen_scores(x["a"], G[x["i"]]["a"])) for x in A]
        allr += rows; R["n_q"] += len(G); R["n_ans"] += len(A)
        R["orgs"][o] = dict(coverage=round(len(A) / len(G), 4), n=len(A), mean_len=mean([r["len"] for r in rows]), none_rate=mean([r["none"] for r in rows]),
                            charf1=mean([r["charf1"] for r in rows]), charf1_all=mean([r["charf1_all"] for r in rows]))
    R.update(coverage=round(R["n_ans"] / R["n_q"], 4), mean_len=mean([r["len"] for r in allr]), none_rate=mean([r["none"] for r in allr]), cut_rate=mean([r["cut"] for r in allr]),
             charf1=mean([r["charf1"] for r in allr]), charf1_all=mean([r["charf1_all"] for r in allr]), contain=mean([r["contain"] for r in allr]), tokf1=mean([r["tokf1"] for r in allr]))
    R["by_group"] = {g: mean([R["orgs"][o]["charf1"] for o in os_ if R["orgs"][o]["charf1"] is not None]) for g, os_ in ASSIGN.items() if g != "qwen4"}
    cf_ = os.path.join(Q4_OUT, f"_cost_{T}.jsonl")
    if os.path.exists(cf_):
        C = [json.loads(l) for l in open(cf_, encoding="utf-8")]
        R["cost"] = dict(calls=len(C), out_tok=sum(c.get("out_tok", 0) for c in C), in_tok=sum(c.get("in_tok", 0) for c in C), sec=round(sum(c.get("sec", 0) for c in C)))
    json.dump(R, open(os.path.join(Q4_OUT, "_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"qwen4 cov {R['coverage']} len {R['mean_len']} none {R['none_rate']} cut {R['cut_rate']} charf1 {R['charf1']} charf1_all {R['charf1_all']} by_group {R['by_group']} cost {R.get('cost')}")
    if R["coverage"] >= 0.95 or (a.subset and R["n_ans"] >= 0.95 * a.subset * len(Q4_ORGS)):
        R["subset_per_org"] = a.subset or None
        json.dump(R, open(os.path.join(Q4_OUT, "_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump(dict(t=time.strftime("%H:%M"), coverage=R["coverage"]), open(os.path.join(Q4_OUT, "_done.json"), "w"))


# ---------------------------------------------------------------- self-study
SS_SYS = "You are a diligent employee studying your organisation's internal documents. You write your own study questions, answers and verbatim evidence, in Korean, as JSON lines."
SS_COMMON = ("규칙:\n- 질문은 문서를 보지 않은 사람도 무엇을 묻는지 알 수 있게, 조직·문서·사건·제도의 고유 명칭을 넣어 구체적으로 쓰세요. "
             "'이 문서', '위 문서', '문서 3' 같은 표현은 질문에 쓰지 마세요.\n"
             f"- 답은 문서 내용만 근거로 한국어 1~2문장, {MAXLEN}자 이내로 간결하게 쓰세요. 숫자, 날짜, 이름, 명칭, 코드는 문서에 적힌 그대로 쓰세요. 머리말, 마크다운은 쓰지 마세요.\n"
             "- 근거(ev)는 문서에서 글자 그대로 복사한 연속 구절(10~80자)입니다. 바꿔 쓰거나 줄이지 마세요. d는 그 구절이 있는 문서 번호입니다.\n"
             "- 서로 겹치는 질문을 만들지 마세요.\n"
             '- 항목마다 JSON 한 줄만 출력하세요: {"t": "유형", "q": "질문", "a": "답", "ev": [{"d": 문서번호, "s": "그대로 복사한 구절"}]}. 다른 텍스트는 쓰지 마세요.')


def ss_tasks(nd, nf, nw, nc, no):
    """the calls of one org: (key, task text)"""
    T = []
    for k in range(1, nd + 1):
        T.append((f"doc{k}", f"=== 과제 ===\n위 문서 중 문서 {k}를 공부합니다. 문서 {k}에 대한 스스로 시험 문제를 만드세요.\n"
                  f"- 사실 질문 {nf}개 (t=\"fact\"): 문서 {k}의 각 절(소제목이나 '문 n' 같은 단위)마다 골고루, 숫자·날짜·이름·명칭·절차·조건·규정을 묻는 질문.\n"
                  f"- 이유 질문 {nw}개 (t=\"why\"): 문서 {k}에 적힌 이유·목적·배경·결과를 묻는 '왜' 질문.\n- 근거는 모두 문서 {k}에서 가져오세요.\n"))
    pairs = [(i, j) for i in range(1, nd + 1) for j in range(i + 1, nd + 1)]; _rnd.Random(7).shuffle(pairs)
    for c in range(2):
        P = pairs[c * 6:(c + 1) * 6]
        T.append((f"cross{c}", f"=== 과제 ===\n서로 다른 두 문서의 내용을 함께 알아야 답할 수 있는 연결 질문 {nc}개를 만드세요 (t=\"cross\"). "
                  f"다음 문서 쌍을 중심으로 하되 실제로 내용이 이어지는 쌍을 고르세요: {', '.join(f'({i},{j})' for i, j in P)}.\n"
                  "- 각 질문의 근거는 두 문서에서 각각 하나 이상 (ev에 구절 2개 이상, 서로 다른 d).\n"))
    T.append(("overview", f"=== 과제 ===\n조직 전체를 묻는 개요 질문 {no}개를 만드세요 (t=\"overview\"): 이 조직이 무엇을 하는 곳인지, 여러 문서에 걸친 공통 주제·사건의 흐름, "
              "주요 인물과 역할, 일정과 순서, 문서들 사이 수치·규정 비교 등.\n- 근거는 해당 문서들에서 1~3개.\n"))
    return T


def ss_norm(s):
    s = re.sub(r"[*#`>|]", "", s); s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    return re.sub(r"\s+", "", s)


def ss_parse(txt, default_t):
    out = []
    for l in txt.replace("```json", "\n").replace("```", "\n").split("\n"):
        l = l.strip().rstrip(",")
        if not l.startswith("{"):
            continue
        try:
            j = json.loads(l)
        except Exception:
            continue
        q, a_, ev = j.get("q"), j.get("a"), j.get("ev")
        if not (isinstance(q, str) and q.strip() and isinstance(a_, str) and a_.strip()):
            continue
        E = []
        for e in ev if isinstance(ev, list) else []:
            if isinstance(e, dict) and isinstance(e.get("s"), str):
                try:
                    E.append(dict(d=int(e.get("d")), s=e["s"].strip()))
                except Exception:
                    E.append(dict(d=-1, s=e["s"].strip()))
        out.append(dict(t=str(j.get("t") or default_t), q=re.sub(r"\s+", " ", q).strip(), a=re.sub(r"\s+", " ", a_).strip(), ev=E))
    return out


def charf1(x, y):
    from mem_cdist import f1, nrm
    return f1(list(nrm(x).replace(" ", "")), list(nrm(y).replace(" ", "")))


def ss_check_quotes(it, ND):
    """(1) verbatim evidence: every quote (pieces split at '...') must occur in the cited document -> reason or None; fixes doc ids"""
    if not it["ev"]:
        return "no_evidence"
    fixed = 0
    for e in it["ev"]:
        pieces = [p for p in re.split(r"\.\.\.|…", e["s"]) if len(ss_norm(p)) >= 4]
        if not pieces or len(ss_norm(e["s"])) < 6:
            return "quote_too_short"
        ok = lambda d: d in ND and all(ss_norm(p) in ND[d] for p in pieces)
        if ok(e["d"]):
            continue
        alt = [d for d in ND if ok(d)]
        if not alt:
            return "quote_not_found"
        e["d"] = alt[0]; fixed += 1
    it["ev_fixed"] = fixed
    return None


REANS = ("아래 근거 구절은 질문에 나오는 조직의 문서에서 그대로 뽑은 것입니다. 질문에 나오는 조직·문서·사건 이름 같은 배경은 맞다고 보고, "
         "질문이 묻는 내용에 근거 구절만으로 답하세요. 근거 구절 밖의 지식은 쓰지 마세요.\n\n{ev}\n\n질문: {q}\n\n"
         f"한국어 1~2문장으로 간결하게 답만 쓰세요. 숫자와 이름은 근거에 적힌 그대로 쓰세요. 묻는 내용이 근거 구절에 전혀 없을 때만 정확히 \"{NONE}\"이라고 쓰세요.")
# (v5 fix 09:20: the first prompt made the re-answerer refuse whenever the quote lacked the org name -> 28% false drops on s000;
#  s000/s002 were re-verified with this prompt from their saved generation outputs)
JUDGE = "질문: {q}\n답 A: {a}\n답 B: {b}\n\n두 답이 이 질문에 대해 같은 사실(같은 숫자, 이름, 내용)을 말합니까? 한쪽이 더 자세해도 핵심이 같으면 같음입니다. '같음' 또는 '다름' 한 단어로만 답하세요."


def ss_org(o, a, slot_log):
    from mem_cdist import docs_of, nrm
    D = docs_of(o); ND = {k + 1: ss_norm(d) for k, d in enumerate(D)}; raw = os.path.join(SS_DIR, "raw"); os.makedirs(raw, exist_ok=True)
    head = docs_block(o) + "\n\n"; items = []; t0 = time.time()
    for key, task in ss_tasks(len(D), a.nf, a.nw, a.nc, a.no):
        rf = os.path.join(raw, f"{o}_{key}.txt")
        if os.path.exists(rf):
            txt = open(rf, encoding="utf-8").read()
        else:
            for att in range(3):
                try:
                    txt, cost = q4_chat([dict(role="system", content=SS_SYS), dict(role="user", content=head + task + "\n" + SS_COMMON)], a.gen_max, temp=a.temp, log=slot_log)
                    break
                except Exception as e:
                    print(f"  {o} {key} attempt {att} failed: {str(e)[:200]}", flush=True); time.sleep(10)
            else:
                continue
            open(rf, "w", encoding="utf-8").write(txt)
            print(f"  {o} {key}: out {cost['out_tok']} tok {cost['tg_tps']} tok/s cached {cost['cached']} {cost['sec']}s finish {cost['finish']}", flush=True)
        dt = "fact" if key.startswith("doc") else ("cross" if key.startswith("cross") else "overview")
        for it in ss_parse(txt, dt):
            it.update(org=o, call=key); items.append(it)
    for k in range(1, len(D) + 1) if a.extra_nf else []:  # top-up (pilot): more fact questions per document, avoiding the ones already written
        key = f"doc{k}x"; rf = os.path.join(raw, f"{o}_{key}.txt"); have = [it["q"] for it in items if it["call"] == f"doc{k}"]
        if not os.path.exists(rf):
            task = (f"=== 과제 ===\n위 문서 중 문서 {k}를 더 공부합니다. 아래 '이미 만든 질문'과 겹치지 않는, 문서 {k}의 다른 세부 내용(숫자·날짜·이름·절차·조건·이유)을 묻는 "
                    f"새 질문 {a.extra_nf}개를 만드세요 (t=\"fact\" 또는 \"why\"). 근거는 모두 문서 {k}에서 가져오세요.\n이미 만든 질문:\n" + "\n".join(f"- {q}" for q in have) + "\n")
            try:
                txt, cost = q4_chat([dict(role="system", content=SS_SYS), dict(role="user", content=head + task + "\n" + SS_COMMON)], a.gen_max, temp=a.temp, log=slot_log)
            except Exception as e:
                print(f"  {o} {key} failed: {str(e)[:200]}", flush=True); continue
            open(rf, "w", encoding="utf-8").write(txt); print(f"  {o} {key}: out {cost['out_tok']} tok {cost['tg_tps']} tok/s {cost['sec']}s", flush=True)
        for it in ss_parse(open(rf, encoding="utf-8").read(), "fact"):
            it.update(org=o, call=key); items.append(it)
    # verification
    seen = set(); St = collections.Counter(n_generated=len(items))

    def verify(it):
        if it["a"].startswith(NONE):
            return "answer_none"
        r = ss_check_quotes(it, ND)
        if r:
            return r
        ev = "\n".join(f"[근거 {j + 1}] {e['s']}" for j, e in enumerate(it["ev"]))
        try:
            ra, _ = q4_chat([dict(role="user", content=REANS.format(ev=ev, q=it["q"]))], 160, log=slot_log)
        except Exception as e:
            return "reanswer_error"
        it["reanswer"] = ra; it["re_f1"] = round(charf1(ra, it["a"]), 3)
        if ra.strip().startswith(NONE):
            return "evidence_insufficient"
        if it["re_f1"] >= 0.5:
            it["agree"] = "f1"; return None
        try:
            j, _ = q4_chat([dict(role="user", content=JUDGE.format(q=it["q"], a=it["a"], b=ra))], 8, log=slot_log)
        except Exception:
            return "judge_error"
        if "같음" in j and "다름" not in j:
            it["agree"] = "judge"; return None
        return "reanswer_disagree"
    for it in items:
        k = nrm(it["q"])
        if k in seen:
            it["drop"] = "dup_exact"; continue
        seen.add(k); it["a"] = cut(it["a"])
    todo = [it for it in items if "drop" not in it]
    with cf.ThreadPoolExecutor(a.vpar) as ex:
        for it, r in zip(todo, ex.map(verify, todo)):
            if r:
                it["drop"] = r
    kept = [it for it in items if "drop" not in it]
    for i, it in enumerate(kept):  # (3) near-duplicates among kept items (question char-F1 >= 0.85) -> later one dropped
        for jt in kept[:i]:
            if "drop" not in jt and charf1(it["q"], jt["q"]) >= 0.85:
                it["drop"] = "dup_near"; break
    with open(os.path.join(SS_DIR, f"items_{o}.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    St.update(it.get("drop", "kept") for it in items)
    print(f"{o} self-study: {dict(St)} t={time.time() - t0:.0f}s", flush=True)


def q4self(a):
    os.makedirs(SS_DIR, exist_ok=True); orgs = a.orgs.split(",") if a.orgs else Q4_ORGS; log = os.path.join(SS_DIR, "_cost.jsonl")
    if a.clear_claims:  # after a crash / WSL restart: claims of orgs without an items file are stale (raw/ call outputs are reused)
        for o in Q4_ORGS:
            c_ = os.path.join(SS_DIR, f"_claim_{o}")
            if os.path.exists(c_) and not os.path.exists(os.path.join(SS_DIR, f"items_{o}.jsonl")):
                os.remove(c_)

    def run(o):
        if os.path.exists(os.path.join(SS_DIR, f"items_{o}.jsonl")):
            return
        try:  # claim (several q4self processes may run; each org once)
            os.close(os.open(os.path.join(SS_DIR, f"_claim_{o}"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return
        try:
            ss_org(o, a, log)
        except Exception as e:
            print(f"{o} FAILED {e}", flush=True); os.remove(os.path.join(SS_DIR, f"_claim_{o}"))
    with cf.ThreadPoolExecutor(a.par) as ex:
        list(ex.map(run, orgs))


def q4select(a):
    from mem_cdist import mean
    St = dict(orgs={}, cap=a.cap); R = _rnd.Random(0); tot = collections.Counter(); bytype = collections.defaultdict(collections.Counter)
    for sub in ("verified", "unverified"):
        os.makedirs(os.path.join(SS_DIR, sub), exist_ok=True)
    sel_orgs = a.orgs.split(",") if a.orgs else Q4_ORGS  # --orgs: pilot subset -> _pilot_done.json (not _done.json)
    for o in sel_orgs:
        fn = os.path.join(SS_DIR, f"items_{o}.jsonl")
        if not os.path.exists(fn):
            print("missing", o); continue
        I = [json.loads(l) for l in open(fn, encoding="utf-8")]
        kept = [x for x in I if "drop" not in x]; R.shuffle(kept); kept = kept[:a.cap]
        pool = [x for x in I if x.get("drop") not in ("dup_exact", "answer_none")]; R.shuffle(pool); unv = pool[:len(kept)]
        for sub, L in (("verified", kept), ("unverified", unv)):
            with open(os.path.join(SS_DIR, sub, f"selfstudy_{o}.jsonl"), "w", encoding="utf-8") as f:
                for i, x in enumerate(L):
                    f.write(json.dumps(dict(i=i, org=o, q=x["q"], a=x["a"], t=x["t"], teacher="qwen4_selfstudy" + ("" if sub == "verified" else "_unv"), ev=x["ev"]), ensure_ascii=False) + "\n")
        c = collections.Counter(x.get("drop", "kept") for x in I); tot.update(c)
        for x in I:
            bytype[x["t"]][x.get("drop", "kept")] += 1
        St["orgs"][o] = dict(generated=len(I), kept_before_cap=c["kept"], used=len(kept), unverified_used=len(unv), drops={k: v for k, v in c.items() if k != "kept"},
                             unverified_bad_share=round(sum("drop" in x for x in unv) / max(1, len(unv)), 3))
    n = sum(tot.values())
    St.update(generated=n, kept=tot["kept"], keep_rate=round(tot["kept"] / max(1, n), 4), drops={k: v for k, v in tot.most_common() if k != "kept"},
              used=sum(v["used"] for v in St["orgs"].values()), by_type={t: dict(c) for t, c in bytype.items()},
              ev_fixed_doc=sum(1 for o in St["orgs"] for l in open(os.path.join(SS_DIR, f"items_{o}.jsonl"), encoding="utf-8") if json.loads(l).get("ev_fixed")),
              agree_by={k: sum(1 for o in St["orgs"] for l in open(os.path.join(SS_DIR, f"items_{o}.jsonl"), encoding="utf-8") if json.loads(l).get("agree") == k and "drop" not in json.loads(l)) for k in ("f1", "judge")})
    lg = os.path.join(SS_DIR, "_cost.jsonl")
    if os.path.exists(lg):
        C = [json.loads(l) for l in open(lg)]
        St["cost"] = dict(calls=len(C), out_tok=sum(c["out_tok"] for c in C), in_tok=sum(c["in_tok"] for c in C), mean_tg_tps=mean([c["tg_tps"] for c in C if c["out_tok"] > 200]))
    if a.orgs:
        P_ = dict(t=time.strftime("%H:%M"), orgs=sel_orgs, stats=os.path.join(SS_DIR, "_stats_pilot.json"),
                  verified={o: os.path.join(SS_DIR, "verified", f"selfstudy_{o}.jsonl") for o in St["orgs"]},
                  unverified={o: os.path.join(SS_DIR, "unverified", f"selfstudy_{o}.jsonl") for o in St["orgs"]},
                  items_with_verdicts={o: os.path.join(SS_DIR, f"items_{o}.jsonl") for o in St["orgs"]},
                  q4_given={o: os.path.join(Q4_OUT, f"qwen4_{o}.jsonl") for o in sel_orgs if os.path.exists(os.path.join(Q4_OUT, f"qwen4_{o}.jsonl"))},
                  n={o: dict(verified=v["used"], unverified=v["unverified_used"]) for o, v in St["orgs"].items()})
        json.dump(St, open(P_["stats"], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump(P_, open(os.path.join(SS_DIR, "_pilot_done.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps({k: v for k, v in St.items() if k != "orgs"}, ensure_ascii=False, indent=1)); print(json.dumps(P_["n"]))
        return
    json.dump(St, open(os.path.join(SS_DIR, "_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in St.items() if k != "orgs"}, ensure_ascii=False, indent=1))
    if len(St["orgs"]) == len(Q4_ORGS):
        for sub in ("verified", "unverified"):
            json.dump(dict(t=time.strftime("%H:%M"), used=St["used"]), open(os.path.join(SS_DIR, sub, "_done.json"), "w"))


# ================================================================ v6: self-study on the REAL corpus (corpus/d000..d043.md, 44 documents)
# q4units              : study units -> memwork/selfstudy_real/units.json (CPU only: Qwen4 tokenizer for token counts).
#                        unit = one canonical section of a document = all lines under one heading path (levels 1-4, the same split as
#                        common.chunks, so the multi-chunk sections of map_native are joined back); a heading with no body of its own
#                        (<= 40 chars) is folded into the next section.  Every unit is self-describing: label = "doc title > heading path";
#                        generic headings ("Cited Findings", "Gaps", "Inferences", "Takeaway", "결론", ...) are flagged.
#                        plan per document: parts (consecutive section groups, split at '##' blocks first) so that one call
#                        (system + document part + outline + task + rules + --out-reserve output tokens) <= --ctx; inside a part,
#                        focus groups of about --focus-tok tokens (one generation call each, the part as the shared cached prefix).
# q4self --corpus real : the synthetic self-study on these units: per focus group fact + why questions, per part an overview call,
#                        cross-document calls for document pairs of one source folder that fit together; the SAME verification
#                        (verbatim evidence in the cited document, re-answer from the quotes only + judge, exact / near duplicates)
#                        -> memwork/selfstudy_real/items_<doc>.jsonl (+ raw/, _cost.jsonl).  --dry-run: no server, prints the first
#                        2 prompts and the token sizes of every call.
SR_DIR = os.path.join(HERE, "memwork", "selfstudy_real"); SR_UNITS = os.path.join(SR_DIR, "units.json"); REAL_CORPUS = os.path.join(HERE, "corpus")
Q4_TOK = _paths.xp(os.environ.get("Q4_TOK", "~/models/qwen4_hf/Qwen4-35B-A3B"))
GENERIC = {"cited findings", "gaps", "inferences", "takeaway", "takeaways", "summary", "overview", "introduction", "conclusion", "conclusions",
           "references", "sources", "notes", "open questions", "결론", "요약", "한 줄 요약", "개요", "배경", "참고", "참고 문헌", "출처", "목차", "부록", "다음 단계",
           "구성 (측정 전 기록)", "판정 (측정 전 기록)"}
_TOK = None


def q4_tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        p = os.path.join(Q4_TOK, "tokenizer-compat"); _TOK = AutoTokenizer.from_pretrained(p if os.path.exists(os.path.join(p, "tokenizer.json")) else Q4_TOK)
    return _TOK


def ntok(s):
    return len(q4_tok()(s, add_special_tokens=False)["input_ids"])


def chat_ntok(msgs):
    t = q4_tok()
    for kw in (dict(enable_thinking=False), {}):
        try:
            return ntok(t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw))
        except Exception:
            continue
    return sum(ntok(m["content"]) for m in msgs) + 10 * len(msgs)


def real_sections(text):
    """[(path, text)] in order: path = heading path (levels 1-4, as common.chunks), text = the heading line + its own body lines"""
    secs, path, cur = [], [], dict(path=[], lines=[])
    for line in text.split("\n"):
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            secs.append(cur); lvl = len(m.group(1)); path = path[:lvl - 1] + [m.group(2).strip()]; cur = dict(path=list(path), lines=[line], level=lvl)
        else:
            cur["lines"].append(line)
    secs.append(cur)
    return [(s["path"], "\n".join(s["lines"]).strip()) for s in secs if "\n".join(s["lines"]).strip()]


def gen_key(h):
    return re.sub(r"\s+", " ", re.sub(r"^[\d.\s)]+|[*`_]+", "", h)).strip().lower()


def q4units(a):
    import math
    from common import chunks
    os.makedirs(SR_DIR, exist_ok=True)
    MF = {m["doc"]: m["source"] for m in json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))}
    mp = _paths.xp("~/eag_runs/mem/map_native/map.json")
    MAPC = set(json.load(open(mp, encoding="utf-8"))["chunks"]) if os.path.exists(mp) else set()
    D = {f: open(os.path.join(REAL_CORPUS, f), encoding="utf-8").read() for f in sorted(os.listdir(REAL_CORPUS)) if f.endswith(".md")}
    leafn = collections.Counter()  # leaf heading -> number of documents using it (repeated generic headings)
    for d, t in D.items():
        leafn.update({gen_key(p[-1]) for p, _ in real_sections(t) if p})
    rep = {k for k, n in leafn.items() if n >= 3}
    docs, units = [], []
    sys_tok = chat_ntok([dict(role="system", content=SS_SYS), dict(role="user", content="")])
    for d, t in D.items():
        m = re.search(r"^#\s+(.*)", t, re.M); title = m.group(1).strip() if m else d; grp = MF[d].rsplit("/", 1)[0] if "/" in MF[d] else "."
        S = real_sections(t); merged, carry = [], ""
        for p, s in S:  # a heading with no body of its own goes with the next section
            body = "\n".join(s.split("\n")[1:]).strip() if p else s
            if p and len(body) <= 40 and (p, s) != S[-1]:
                carry += s + "\n\n"; continue
            merged.append((p, carry + s)); carry = ""
        CH = collections.defaultdict(list)
        for c in chunks(t, d):
            CH[c["head"]].append(c["id"])
        U = []
        for k, (p, s) in enumerate(merged):
            pp = p[1:] if p and p[0] == title else p; leaf = p[-1] if p else ""
            gk = gen_key(leaf) if leaf else ""; generic = bool(gk) and (gk in {gen_key(x) for x in GENERIC} or gk in rep)
            cids = CH.get(" > ".join(p), []) if p else []
            parent = " > ".join(pp[:-1]) if len(pp) > 1 else ""
            label = " > ".join([title] + (pp if pp else ["(머리말)"]))
            U.append(dict(id=f"{d[:-3]}#u{k:02d}", doc=d, title=title, group=grp, path=pp, heading=leaf, level=len(p), label=label,
                          generic=generic, parent=parent, chunk_ids=cids, n_chunks=len(cids), in_map=[c for c in cids if c in MAPC],
                          chars=len(s), tokens=ntok(s), top=(pp[0] if pp else ""), text=s))
        units += U; docs.append(dict(doc=d, title=title, group=grp, source=MF[d], chars=len(t), tokens=ntok(t), n_units=len(U), units=[u["id"] for u in U]))
        print(f"{d} {docs[-1]['tokens']:6d} tok {len(U):3d} units (generic {sum(u['generic'] for u in U)}, multi-chunk {sum(u['n_chunks'] > 1 for u in U)}) | {title[:50]}", flush=True)
    UD = {u["id"]: u for u in units}
    for dd in docs:  # packing plan
        U = [UD[i] for i in dd["units"]]; outline = "\n".join(("  " * max(0, u["level"] - 2)) + "- " + (u["heading"] or "(머리말)") for u in U)
        over = sys_tok + ntok(ss_real_head(dd, 1, 1, outline="")) + 900  # header + task + rules (measured below on real prompts; 900 = safe bound)
        budget = a.ctx - a.out_reserve - over; dd["budget_doc_tok"] = budget
        if sum(u["tokens"] for u in U) + 2 * len(U) <= budget:
            parts = [U]
        else:
            budget -= ntok(outline) + 60  # split documents carry the whole outline
            blocks = []
            for u in U:  # '##' blocks (same first path element) stay together when they fit
                if blocks and blocks[-1][0]["top"] == u["top"] and u["top"]:
                    blocks[-1].append(u)
                else:
                    blocks.append([u])
            pieces = []
            for b in blocks:
                pieces += [b] if sum(u["tokens"] for u in b) <= budget else [[u] for u in b]
            tot = sum(u["tokens"] for u in U); k = max(1, math.ceil(tot / budget)); target = tot / k; parts, cur = [], []
            for b in pieces:
                bt = sum(u["tokens"] for u in b); ct = sum(u["tokens"] for u in cur)
                if cur and (ct + bt > budget or (ct >= 0.9 * target and len(parts) < k - 1)):
                    parts.append(cur); cur = []
                cur = cur + b
            parts.append(cur)
            dd["outline"] = outline
        dd["parts"] = []
        for pi, P in enumerate(parts):
            fg, cur = [], []
            for u in P:  # focus groups of ~ --focus-tok tokens
                if cur and sum(x["tokens"] for x in cur) + u["tokens"] > a.focus_tok:
                    fg.append(cur); cur = []
                cur.append(u)
            fg.append(cur)
            pt = sum(u["tokens"] for u in P)
            dd["parts"].append(dict(part=pi + 1, units=[u["id"] for u in P], tokens=pt, focus=[dict(units=[u["id"] for u in g], tokens=sum(u["tokens"] for u in g),
                                                                                            nf=max(4, min(a.real_nf_max, round(sum(u["tokens"] for u in g) / a.tok_per_q))),
                                                                                            ) for g in fg]))
            for g in dd["parts"][-1]["focus"]:
                g["nw"] = max(1, round(g["nf"] / 4))
        dd["n_parts"] = len(parts); dd["max_part_tok"] = max(p["tokens"] for p in dd["parts"])
    cross = []  # document pairs of one source folder whose parts both fit in one call (each doc at most twice)
    byg = collections.defaultdict(list)
    for dd in docs:
        byg[dd["group"]].append(dd)
    for g, L in byg.items():
        used = collections.Counter(); cand = [(x, y) for i, x in enumerate(L) for y in L[i + 1:] if x["n_parts"] == 1 and y["n_parts"] == 1 and x["tokens"] + y["tokens"] <= min(x["budget_doc_tok"], y["budget_doc_tok"])]
        for x, y in sorted(cand, key=lambda z: z[0]["tokens"] + z[1]["tokens"]):
            if used[x["doc"]] < 2 and used[y["doc"]] < 2 and sum(1 for c in cross if c["group"] == g) < a.real_cross:
                cross.append(dict(group=g, docs=[x["doc"], y["doc"]], tokens=x["tokens"] + y["tokens"])); used[x["doc"]] += 1; used[y["doc"]] += 1
    st = dict(docs=len(docs), units=len(units), tokens=sum(d["tokens"] for d in docs), units_generic=sum(u["generic"] for u in units),
              units_multi_chunk=sum(u["n_chunks"] > 1 for u in units), units_in_map_native=sum(bool(u["in_map"]) for u in units),
              docs_split=sum(d["n_parts"] > 1 for d in docs), parts=sum(d["n_parts"] for d in docs), focus_calls=sum(len(p["focus"]) for d in docs for p in d["parts"]),
              overview_calls=sum(d["n_parts"] for d in docs), cross_calls=len(cross),
              planned_q=sum(g["nf"] + g["nw"] for d in docs for p in d["parts"] for g in p["focus"]) + a.real_no * sum(d["n_parts"] for d in docs) + a.real_nc * len(cross),
              repeated_leaf_headings={k: n for k, n in leafn.most_common() if n >= 2}, ctx=a.ctx, out_reserve=a.out_reserve, focus_tok=a.focus_tok,
              tok_per_q=a.tok_per_q, tokenizer=Q4_TOK, t=time.strftime("%m-%d %H:%M"))
    json.dump(dict(stats=st, docs=docs, cross=cross, units=units), open(SR_UNITS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(st, ensure_ascii=False, indent=1)); print("saved", SR_UNITS)


SS_COMMON_REAL = SS_COMMON.replace("조직·문서·사건·제도의 고유 명칭을", "문서의 주제와 모델·방법·실험·제도·사람의 고유 명칭을").replace(
    "'이 문서', '위 문서', '문서 3' 같은 표현은", "'이 문서', '위 문서', '문서 1', '이 절', 'Gaps 절' 같은 표현은").replace(
    "숫자, 날짜, 이름, 명칭, 코드는 문서에 적힌 그대로", "숫자, 날짜, 이름, 명칭, 코드, 영어 용어는 문서에 적힌 그대로")
REANS_REAL = REANS.replace("질문에 나오는 조직의 문서에서", "질문이 다루는 문서에서").replace("질문에 나오는 조직·문서·사건 이름 같은 배경은", "질문에 나오는 문서 주제·사건·모델 이름 같은 배경은")


def ss_real_head(dd, part, nparts, outline="", text=None, num=1):
    h = f"=== 문서 {num}: {dd['title']} (출처 폴더: {dd['group']}) ===\n"
    if nparts > 1:
        h += f"[이 문서는 길어서 {nparts}부분으로 나눠 공부합니다. 아래는 {part}번째 부분입니다. 전체 목차:]\n{outline}\n[{part}번째 부분 본문:]\n"
    return h + (text or "")


def ss_real_calls(S, a):
    """every call: (doc or pair key, call key, docs [doc ids in prompt order], user prompt, default type)"""
    UD = {u["id"]: u for u in S["units"]}; out = []
    for dd in S["docs"]:
        if a.docs and dd["doc"][:-3] not in a.docs.split(","):
            continue
        for P in dd["parts"]:
            body = "\n\n".join(UD[i]["text"] for i in P["units"]); head = ss_real_head(dd, P["part"], len(dd["parts"]), dd.get("outline", ""), body) + "\n\n"
            for fi, g in enumerate(P["focus"]):
                L = [UD[i] for i in g["units"]]
                lst = "\n".join(f"- {u['label']}" + (" (일반 소제목: 질문에 문서 주제를 넣으세요)" if u["generic"] else "") for u in L)
                task = (f"=== 과제 ===\n위 문서 1의 다음 절들을 공부합니다:\n{lst}\n이 절들에 대한 스스로 시험 문제를 만드세요.\n"
                        f"- 사실 질문 {g['nf']}개 (t=\"fact\"): 위 절마다 골고루, 숫자·날짜·이름·명칭·방법·조건·결과를 묻는 질문.\n"
                        f"- 이유 질문 {g['nw']}개 (t=\"why\"): 위 절에 적힌 이유·목적·배경·결과를 묻는 '왜' 질문.\n"
                        "- 근거는 모두 위 절들의 본문에서 가져오세요 (d=1).\n"
                        "- 'Cited Findings', 'Gaps', 'Takeaway' 같은 일반 소제목의 절은 질문에 그 문서의 주제(제목)를 넣어 어느 문서의 내용인지 알 수 있게 하세요.\n")
                out.append((dd["doc"][:-3], f"p{P['part']}f{fi}", [dd["doc"]], head + task + "\n" + SS_COMMON_REAL, "fact"))
            scope = "이 문서" if len(dd["parts"]) == 1 else f"이 문서의 {P['part']}번째 부분"
            task = (f"=== 과제 ===\n{scope} 전체를 묻는 개요 질문 {a.real_no}개를 만드세요 (t=\"overview\"): 문서의 목적과 결론, 절들 사이의 논리 흐름, "
                    "제안·실험의 순서와 조건, 절들 사이 수치·방법 비교, 주요 인물·모델과 역할 등.\n- 근거는 문서 1에서 1~3개.\n")
            out.append((dd["doc"][:-3], f"p{P['part']}ov", [dd["doc"]], head + task + "\n" + SS_COMMON_REAL, "overview"))
    DD = {d["doc"]: d for d in S["docs"]}
    for ci, c in enumerate(S["cross"]):
        if a.docs and not all(x[:-3] in a.docs.split(",") for x in c["docs"]):
            continue
        head = "\n\n".join(ss_real_head(DD[x], 1, 1, text="\n\n".join(UD[i]["text"] for i in DD[x]["units"]), num=k + 1) for k, x in enumerate(c["docs"])) + "\n\n"
        task = (f"=== 과제 ===\n두 문서의 내용을 함께 알아야 답할 수 있는 연결 질문 {a.real_nc}개를 만드세요 (t=\"cross\"): 같은 주제·모델·방법·수치가 두 문서에서 어떻게 이어지거나 다른지.\n"
                "- 각 질문의 근거는 두 문서에서 각각 하나 이상 (ev에 구절 2개 이상, d=1과 d=2).\n")
        out.append(("x" + "_".join(x[:-3] for x in c["docs"]), "cross", c["docs"], head + task + "\n" + SS_COMMON_REAL, "cross"))
    return out


def ss_real_one(key, calls, a, slot_log):
    """= ss_org for one real document (its own calls) or one cross pair; same verification"""
    from mem_cdist import nrm
    raw = os.path.join(SR_DIR, "raw"); os.makedirs(raw, exist_ok=True); items = []; t0 = time.time()
    TX = {f: open(os.path.join(REAL_CORPUS, f), encoding="utf-8").read() for f in {d for c in calls for d in c[2]}}
    for _, ck, dl, prompt, dt in calls:
        rf = os.path.join(raw, f"{key}_{ck}.txt")
        if os.path.exists(rf):
            txt = open(rf, encoding="utf-8").read()
        else:
            for att in range(3):
                try:
                    txt, cost = q4_chat([dict(role="system", content=SS_SYS), dict(role="user", content=prompt)], a.out_reserve, temp=a.temp, log=slot_log); break
                except Exception as e:
                    print(f"  {key} {ck} attempt {att} failed: {str(e)[:200]}", flush=True); time.sleep(10)
            else:
                continue
            open(rf, "w", encoding="utf-8").write(txt)
            print(f"  {key} {ck}: out {cost['out_tok']} tok {cost['tg_tps']} tok/s cached {cost['cached']} {cost['sec']}s finish {cost['finish']}", flush=True)
        for it in ss_parse(txt, dt):
            it.update(key=key, call=ck, docs=dl); items.append(it)
    seen = set(); St = collections.Counter(n_generated=len(items))

    def verify(it):
        if it["a"].startswith(NONE):
            return "answer_none"
        ND = {k + 1: ss_norm(TX[d]) for k, d in enumerate(it["docs"])}
        r = ss_check_quotes(it, ND)
        if r:
            return r
        for e in it["ev"]:
            e["doc"] = it["docs"][e["d"] - 1]
        if it["t"] == "cross" and len({e["d"] for e in it["ev"]}) < 2:
            return "cross_one_doc"
        ev = "\n".join(f"[근거 {j + 1}] {e['s']}" for j, e in enumerate(it["ev"]))
        try:
            ra, _ = q4_chat([dict(role="user", content=REANS_REAL.format(ev=ev, q=it["q"]))], 160, log=slot_log)
        except Exception:
            return "reanswer_error"
        it["reanswer"] = ra; it["re_f1"] = round(charf1(ra, it["a"]), 3)
        if ra.strip().startswith(NONE):
            return "evidence_insufficient"
        if it["re_f1"] >= 0.5:
            it["agree"] = "f1"; return None
        try:
            j, _ = q4_chat([dict(role="user", content=JUDGE.format(q=it["q"], a=it["a"], b=ra))], 8, log=slot_log)
        except Exception:
            return "judge_error"
        if "같음" in j and "다름" not in j:
            it["agree"] = "judge"; return None
        return "reanswer_disagree"
    for it in items:
        k = nrm(it["q"])
        if k in seen:
            it["drop"] = "dup_exact"; continue
        seen.add(k); it["a"] = cut(it["a"])
    todo = [it for it in items if "drop" not in it]
    with cf.ThreadPoolExecutor(a.vpar) as ex:
        for it, r in zip(todo, ex.map(verify, todo)):
            if r:
                it["drop"] = r
    kept = [it for it in items if "drop" not in it]
    for i, it in enumerate(kept):
        for jt in kept[:i]:
            if "drop" not in jt and charf1(it["q"], jt["q"]) >= 0.85:
                it["drop"] = "dup_near"; break
    with open(os.path.join(SR_DIR, f"items_{key}.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    St.update(it.get("drop", "kept") for it in items)
    print(f"{key} self-study: {dict(St)} t={time.time() - t0:.0f}s", flush=True)


def q4self_real(a):
    assert os.path.exists(SR_UNITS), "run q4units first"
    S = json.load(open(SR_UNITS, encoding="utf-8")); C = ss_real_calls(S, a); by = collections.defaultdict(list)
    for c in C:
        by[c[0]].append(c)
    if a.dry_run:
        sizes = []
        for k, ck, dl, p, dt in C:
            n = chat_ntok([dict(role="system", content=SS_SYS), dict(role="user", content=p)]); sizes.append(n)
            print(f"  {k:12s} {ck:7s} {dt:8s} prompt {n:6d} tok + out {a.out_reserve} = {n + a.out_reserve:6d} {'OVER --ctx' if n + a.out_reserve > a.ctx else ''}")
        for i, (k, ck, dl, p, dt) in enumerate(C[:2]):
            print(f"\n################ prompt {i + 1}: {k} {ck} ({sizes[i]} tok with system + chat template) ################\n[system] {SS_SYS}\n[user]\n{p}")
        print(f"\ncalls {len(C)} (keys {len(by)}), prompt tokens: max {max(sizes)}, mean {round(sum(sizes) / len(sizes))}, total {sum(sizes)}; "
              f"over --ctx {sum(n + a.out_reserve > a.ctx for n in sizes)}; generation calls only (verification calls come after)")
        return
    os.makedirs(SR_DIR, exist_ok=True); log = os.path.join(SR_DIR, "_cost.jsonl")

    def run(k):
        if os.path.exists(os.path.join(SR_DIR, f"items_{k}.jsonl")):
            return
        try:
            os.close(os.open(os.path.join(SR_DIR, f"_claim_{k}"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return
        try:
            ss_real_one(k, by[k], a, log)
        except Exception as e:
            print(f"{k} FAILED {e}", flush=True); os.remove(os.path.join(SR_DIR, f"_claim_{k}"))
    with cf.ThreadPoolExecutor(a.par) as ex:
        list(ex.map(run, list(by)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prep", "ask", "stats", "q4ask", "q4stats", "q4self", "q4select", "q4units"])
    ap.add_argument("--teacher", choices=list(ASSIGN)); ap.add_argument("--orgs", default=""); ap.add_argument("--batch", type=int, default=80)
    ap.add_argument("--par", type=int, default=3); ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    # v5 self-study sizes (per org): nf fact + nw why questions per document, 2 cross calls x nc, 1 overview call x no
    ap.add_argument("--nf", type=int, default=24); ap.add_argument("--nw", type=int, default=6); ap.add_argument("--nc", type=int, default=24); ap.add_argument("--no", type=int, default=30)
    ap.add_argument("--temp", type=float, default=0.5); ap.add_argument("--gen-max", dest="gen_max", type=int, default=8192); ap.add_argument("--vpar", type=int, default=2)
    ap.add_argument("--extra-nf", dest="extra_nf", type=int, default=0); ap.add_argument("--cap", type=int, default=380);ap.add_argument("--subset", type=int, default=0);ap.add_argument("--clear-claims", dest="clear_claims", action="store_true")
    # v6 real corpus: q4units / q4self --corpus real
    ap.add_argument("--corpus", default="synth", choices=["synth", "real"]); ap.add_argument("--dry-run", dest="dry_run", action="store_true"); ap.add_argument("--docs", default="")
    ap.add_argument("--ctx", type=int, default=24576); ap.add_argument("--out-reserve", dest="out_reserve", type=int, default=6144); ap.add_argument("--focus-tok", dest="focus_tok", type=int, default=2500)
    ap.add_argument("--tok-per-q", dest="tok_per_q", type=int, default=110); ap.add_argument("--real-nf-max", dest="real_nf_max", type=int, default=24)
    ap.add_argument("--real-no", dest="real_no", type=int, default=10); ap.add_argument("--real-nc", dest="real_nc", type=int, default=12); ap.add_argument("--real-cross", dest="real_cross", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "q4self" and a.corpus == "real":
        return q4self_real(a)
    dict(prep=prep, ask=ask, stats=stats, q4ask=q4ask, q4stats=q4stats, q4self=q4self, q4select=q4select, q4units=q4units)[a.cmd](a)


if __name__ == "__main__":
    main()
