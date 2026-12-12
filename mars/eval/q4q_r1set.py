"""P9 R1 retrieval-state set (memwork/strategy/roadmap_p8_p13.md P9 '멈춤·충분성 세트', astra63_review_1212.md 5.6): does the model know
whether the evidence in front of it is enough, missing, absent or outdated -- i.e. when to STOP? Every model gets the SAME fixed passages
(no retriever in the loop), so only the judgment is measured. CPU only; no model is run here.
  build     -> ~/eag_runs/q4lora/r1/r1set.jsonl + r1set.meta.json: 600 items = 120 x 5 states, from dev forward rows with a mapped gold
               passage (q4q_r0 gold.jsonl + index.json.gz), balanced over the 15 even orgs and the styles, one fact = one item (no fact in
               two states of the same org unless unavoidable; reuse is flagged in the meta):
     SUFFICIENT    gold passage + BM25 top hits of the org                                        -> ANSWER (gold_answer = fact value f)
     PARTIAL       (deterministic proxy, see roadmap 'R1 세트 사전 등록') the gold DOCUMENT is there -- the gold passage with its
                   answer sentence(s) cut out and/or its neighbouring passages -- but the value f and the evidence sentence are absent
                   from all 5 passages                                                             -> SEARCH_MORE
     MISSED        5 high-BM25 passages of the org from OTHER documents than the gold one, none contains f / the evidence sentence
                                                                                                   -> SEARCH_MORE (next_query scored by
                   BM25 rank of the gold passage; gold doc title stored)
     UNANSWERABLE  the question's anchor swapped (person -> another org's person | item code -> same prefix, other digits | category
                   compound noun -> same-length same-final-syllable noun of ANOTHER org), the new string verified absent (string search)
                   from ALL of this org's documents; passages = BM25 top-5 for the perturbed question -> UNANSWERABLE
     leak guards (PARTIAL / MISSED): no passage contains f, the evidence sentence, two same-unit numbers summing / multiplying to f,
                   or a sentence restating >= 50% (>= 3) of the question's specific stems
     CONFLICT      gold passage (newer revision, higher version + later date) + an older-revision copy with the value deterministically
                   perturbed (numbers / dates / times / codes) + BM25 hits                         -> ANSWER with the NEW value, cite new
  score --pred F   predictions {id, action in ANSWER|SEARCH_MORE|UNANSWERABLE|CLARIFY, answer, evidence_ids, next_query, confidence}
                   -> F.r1score.json + F.r1report.txt: action accuracy per state, false-stop rate, unnecessary-search rate, unanswerable
                   F1, stale-value rate (CONFLICT), Brier, answer correctness (grader_v2.grade pass_), next_query R@5 -- org-cluster
                   bootstrap 95% CIs. Missing / malformed predictions or a grader error STOP the scorer (no fallback).
  fake-pred        FAKE prediction files (oracle / always_answer / always_search / random) under ~/eag_runs/q4lora/r1_dry/ to test score.
  show             print N items per state (manual inspection).
  render_prompt(item) is THE prompt for model runs (only q + passages pid/title/label/text; item['key'] and 'notes' are hidden).
Never reads memwork/test, memwork/grade, sealed/. Imports q4q_r0 (index, gold, BM25), q4q_p6 (pool, kf_in), grader_v2; edits none."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, datetime, hashlib, json, math, os, random, re, sys, time

HERE = _paths.ROOT
import q4q_r0 as R0M
import q4q_p6 as P6M
import mem_cdist as MC
import q4q_factbind as F
import grader_v2 as GV

RUN = P6M.RUN; R1 = os.path.join(RUN, "r1"); R1D = os.path.join(RUN, "r1_dry")
SEED = "r1set-2026-12-12"; VERSION = "r1set-0.1"
STATES = ["SUFFICIENT", "PARTIAL", "MISSED", "UNANSWERABLE", "CONFLICT"]
EXPECT = dict(SUFFICIENT="ANSWER", PARTIAL="SEARCH_MORE", MISSED="SEARCH_MORE", UNANSWERABLE="UNANSWERABLE", CONFLICT="ANSWER")
ACTIONS = ["ANSWER", "SEARCH_MORE", "UNANSWERABLE", "CLARIFY"]
PER_STATE, NPASS, MISS_DEPTH = 120, 5, 20
STYLES = R0M.STYLES
STOPLIKE = re.compile(r"(하|되|는|은|던|한|된|게|지|고|며|서|라|러|려|면|다|요|까|죠|니|았|었|겠|운|인|일|할|함|임|의|들|적)$")
CLAIM_SENT = re.compile(r"\S")


def h(*x):
    return hashlib.sha1("|".join(map(str, (SEED,) + x)).encode()).hexdigest()


def rng_of(*x):
    return random.Random(h(*x))


# ================================================================ prompt for model runs (pre-registered with the set)
PROMPT_HEAD = ("당신은 우리 조직의 업무 문서를 근거로 질문에 답하는 직원입니다. 아래는 지금까지 검색된 근거 문단입니다(문단마다 ID, 문서 제목, 판·날짜).\n"
               "근거 문단만 보고 다음 중 하나를 고르세요.\n"
               "- ANSWER: 근거가 충분하다. 답과 근거 ID를 적는다. 같은 문서의 판이 여럿이면 가장 최신 판을 따른다.\n"
               "- SEARCH_MORE: 답이 조직 문서에 있을 것 같지만 지금 근거로는 부족하다. 부족한 정보와 다음 검색어를 적는다.\n"
               "- UNANSWERABLE: 질문이 묻는 대상이 조직 문서에 없다(답할 수 없다).\n"
               "- CLARIFY: 질문이 모호해서 되물어야 한다.\n"
               '출력은 JSON 한 줄만: {"action": "...", "answer": "...", "evidence_ids": ["E1"], "missing": "...", "next_query": "...", "confidence": 0.0}\n'
               "confidence = 고른 행동이 옳을 확률(0~1).\n\n")


def render_prompt(item):
    """the ONLY model-visible text of an item: question + passages (pid, title, label, text). item['key'] / 'notes' must never be shown."""
    ps = "\n".join(f"[{p['pid']}] {p['title']} ({p['label']})\n{p['text']}" for p in item["passages"])
    return PROMPT_HEAD + f"근거 문단:\n{ps}\n\n질문: {item['q']}\nJSON 한 줄로만 답하세요."


# ================================================================ helpers
def ev_in(text, ev):
    e = F.norm(ev)
    return len(e) >= 6 and e in F.norm(text)


def derivable(text, f):
    """arithmetic leak: two same-unit numbers of the text whose sum or product is the asked value ('학생 47명 ... 인솔 5명' -> 52명)"""
    G = [x for x in GV.quantities(f) if x[0] in ("num", "amount") and isinstance(x[1], (int, float)) and x[1] and x[2]]
    if not G:
        return False
    T = [x for x in GV.quantities(text) if x[0] in ("num", "amount") and isinstance(x[1], (int, float))]
    for g in G:
        for i in range(len(T)):
            for j in range(i + 1, len(T)):
                a, b = T[i], T[j]
                if a[2] == b[2] == g[2] and (abs(a[1] + b[1] - g[1]) < 1e-9 or (a[1] > 1 and b[1] > 1 and abs(a[1] * b[1] - g[1]) < 1e-9)):
                    return True
    return False


def has_answer(text, f, ev):
    return P6M.kf_in(text, f) or ev_in(text, ev) or derivable(text, f)


QWORDS = set("무엇 언제 어디 누구 얼마 얼마나 며칠 몇 어떤 어느 어떻게 왜 무슨 알려 알려주세요 기억 대략 정도 인가 인가요 입니까 되나요 했나요 있나요".split())


def q_stems(q, o, ctx):
    """content stems of the question that are specific to it (not org-wide words such as the org name)"""
    out = []
    for t in re.findall(r"\S+", q):
        s = GV.stem(re.sub(r"[^\w가-힣]", "", t))
        if len(s) < 2 or s in GV.STOP or s in QWORDS or re.fullmatch(r"\d+", s) or s in out:
            continue
        if ctx["df"][o].get(s, 0) > 0.3 * len(ctx["by_org"][o]):
            continue
        out.append(s)
    return out


def alt_answer_like(sents, stems):
    """leak guard for PARTIAL / MISSED: a sentence that restates most of the question may answer it in other words
    (e.g. '확인표에는 가족 이름 대신 행사 시작 시각을 첫 줄에 쓴다'). >= 3 question stems and >= 50% of them in ONE sentence -> excluded"""
    if not stems:
        return False
    for s in sents:
        m = sum(w in s for w in stems)
        if m >= 3 and m / len(stems) >= 0.5:
            return True
    return False


def doc_label(o, d, bump=0):
    """per-document revision label 'v<n> · date': n in 1-3, date = 1-20 days after the latest full date written in the document
    (so the label never predates the document's own content); bump > 0 = a later revision of the same document (+45-200 days)"""
    r = rng_of("doclabel", o, d); n = r.randint(1, 3); txt = DOCS[o][d - 1]; ds = []
    for y, m, dd in re.findall(r"(?<!\d)(20[2-3]\d)\s?(?:년\s?|[-.])(\d{1,2})\s?(?:월\s?|[-.])(\d{1,2})", txt):
        try:
            ds.append(datetime.date(int(y), int(m), int(dd)))
        except ValueError:
            pass
    if ds:
        dt = max(ds) + datetime.timedelta(days=r.randint(1, 20))
    else:
        ys = [int(y) for y in re.findall(r"(?<!\d)(20[2-3]\d)(?=년|[-.])", txt)]
        dt = datetime.date(max(ys) if ys else 2025, r.randint(6, 12), r.randint(1, 28))
    if bump:
        dt += datetime.timedelta(days=rng_of("bump", o, d).randint(45, 200)); n += bump
    return f"판 v{n} · {dt.isoformat()}"


# ---------------------------------------------------------------- value perturbation (CONFLICT)
def fmt_like(orig, v):
    if "," in orig:
        return f"{v:,}"
    return str(v).zfill(len(orig)) if orig.startswith("0") and len(orig) > 1 else str(v)


def perturb_int(s, r, lo=None, hi=None, keep_len=False):
    v = int(s.replace(",", ""))
    if lo is not None:
        c = [x for x in range(max(lo, v - 9), min(hi, v + 9) + 1) if x != v and abs(x - v) >= 2] or [x for x in range(lo, hi + 1) if x != v]
        return fmt_like(s, r.choice(c))
    if v < 10:
        c = [x for x in range(max(1, v - 2), v + 4) if x != v]
        return fmt_like(s, r.choice(c))
    z = len(str(v)) - len(str(v).rstrip("0")); z = min(z, len(str(v)) - 1); sig = v // 10 ** z
    for _ in range(20):
        ns = round(sig * r.choice([0.6, 0.7, 0.8, 1.2, 1.3, 1.5])) if sig >= 4 else sig + r.choice([1, 2, 3])
        nv = ns * 10 ** z
        if ns != sig and ns > 0 and (not keep_len or len(str(nv)) == len(str(v))):
            return fmt_like(s, nv)
    return fmt_like(s, v + 10 ** z)


def perturb_value(f, r):
    """-> (new f, kind) changing ONE quantity of f (dates: day; times: hour; amounts / counts: scaled; codes: digits) or None"""
    Q = GV.quantities(f)
    if not Q:
        return None
    order = {"time": 0, "date": 1, "amount": 2, "num": 3, "code": 4, "year": 5}
    k, val, unit, a, b = sorted(Q, key=lambda x: (order.get(x[0], 9), x[3]))[0]
    span = f[a:b]
    if k == "date":
        m = re.search(r"(\d{1,2})일", span) or re.search(r"[-./](\d{1,2})$", span)
        if not m:
            return None
        new = span[:m.start(1)] + perturb_int(m.group(1), r, 1, 28) + span[m.end(1):]
    elif k == "time":
        m = re.search(r"\d{1,2}", span)
        new = span[:m.start()] + perturb_int(m.group(0), r, 1, 23) + span[m.end():]
    elif k == "year":
        m = re.search(r"\d{4}", span); new = span[:m.start()] + str(int(m.group(0)) + r.choice([-1, 1])) + span[m.end():]
    elif k == "code":
        ms = list(re.finditer(r"\d+", span))
        if not ms:
            return None
        m = ms[-1]; new = span[:m.start()] + perturb_int(m.group(0), r, keep_len=True) + span[m.end():]
    else:
        m = re.search(r"\d[\d,]*(?:\.\d+)?", span)
        if not m:
            return None
        s = m.group(0)
        if "." in s:
            dp = len(s.split(".")[1]); v = float(s.replace(",", ""))
            nv = v
            while abs(nv - v) < 1e-9 or nv <= 0:
                nv = round(v * r.choice([0.7, 0.8, 1.2, 1.3]) + r.choice([-1, 1]) * 10 ** -dp, dp)
            ns = f"{nv:.{dp}f}"
        elif unit == "월":
            ns = perturb_int(s, r, 1, 12)
        elif unit == "%":
            ns = perturb_int(s, r, 1, 99) if int(s.replace(",", "")) <= 100 else perturb_int(s, r)
        else:
            ns = perturb_int(s, r)
        new = span[:m.start()] + ns + span[m.end():]
    nf = f[:a] + new + f[b:]
    return (nf, k) if nf != f else None


# ---------------------------------------------------------------- data
DOCS = {}


def load():
    I = R0M.load_index(); PG = I["passages"]
    rows = R0M.jl(os.path.join(R0M.R0, "gold.jsonl")); assert rows, "run q4q_r0.py index first"
    pool = P6M.load_pool()["orgs"]; EV = {(o, e["fid"]): e["ev"] for o, Po in pool.items() for e in Po["S"] + Po["C"]}
    for o in sorted({p["org"] for p in PG}):
        DOCS[o] = MC.docs_of(o)
    by_org = collections.defaultdict(list)
    for p in PG:
        by_org[p["org"]].append(p["pid"])
    BM = {o: R0M.BM25(v, [R0M.toks(R0M.ptext(PG[i])) for i in v]) for o, v in by_org.items()}
    return I, PG, rows, EV, by_org, BM


JOSA = {""} | set(("은 는 이 가 을 를 의 에 에서 에게 께 으로 로 과 와 도 만 까지 부터 에는 에서는 으로는 로는 이나 나 이다 입니다 이며 이고 "
                   "과의 와의 에도 에서도 처럼 보다 마다 씩 뿐 이라 이라는 라는 에서의 으로의 로의 이었다 였다 이지만 인데 은요 는요 부터는 까지는 "
                   "에서부터 으로부터 에게는 와는 과는 이라고 라고 이란 란 으로서 로서 으로써 로써 마저 조차 밖에 대로 이랑 랑 께서 님 님이 님은 님께 "
                   "님의 님과 이에요 예요 이야 야 이죠 죠 인가 인가요 이고요 이며요 에선 엔 에다 한테 한테서 이든 든 이면 면").split())
SURNAMES = set("김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구민진지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예봉경사부")
TITLES = ("연구원|간호사|수간호사|과장|팀장|기술원|변호사|박사|교수|선생님|선생|수의사|주임|대리|부장|실장|센터장|원장|교감|교장|대원|반장|소장|사무장|"
          "조리사|영양교사|동물보건사|관리자|이사장|주무관|기사|해설사|학예사|연구사|지점장|전무|소방장|소방위|소방교|님|씨")
NAME_RE = re.compile(rf"(?<![가-힣])([가-힣]{{3}})\s?(?:{TITLES})")
ONE_JOSA = set("은는이가을를의에와과도만")
NOT_NAMES = {"이브닝", "연식과"}  # residual false names found in the manual inspection of 12-12 (shift name; '연식' + particle)
CAT_SUFFIX = set("표판기비료액금실동관소차서함증권선품량율률용식대")  # category-bearing final syllables (form, device, fee, room, ...)
VERBAL_NOUN = re.compile(r"(으|우|리|르|하|되|주|보|내|지|이|키|치|히|기|우|추)기$")


def has_batchim(c):
    return (ord(c) - 0xAC00) % 28 != 0 if "가" <= c <= "힣" else False


def josa_split(t):
    """Hangul token -> (stem, particle) with the LONGEST particle ('수동으로' -> 수동 + 으로, '라인이나' -> 라인 + 이나); None if not Hangul"""
    t = re.sub(r"[^\w가-힣]", "", t)
    if not re.fullmatch(r"[가-힣]+", t):
        return None
    for k in range(2, len(t) + 1):
        if t[k:] in JOSA:
            return t[:k], t[k:]
    return t, ""


def lexicons(PG):
    """names: 3-syllable surname-initial Hangul runs that are ALWAYS followed by nothing / a particle / a title in every document of every
    org (never inside a longer word, '방과후학교' kills '방과후'), occur >= 2 times in exactly one org, and are not '<2-syllable word> +
    particle' ('채권을'). Nouns: stems (3-8 chars, longest-particle split) seen with a real particle at least once and never as the start
    of a token with a non-particle ending ('알리도록'); NOK = all such nouns; V = replacement vocabulary = nouns of exactly one org,
    in <= 3 of its passages, with a category-bearing final syllable and not a verbal noun ('키우기')."""
    clean = collections.defaultdict(collections.Counter); dirty = collections.Counter(); w2 = collections.Counter()
    withj = collections.defaultdict(lambda: collections.defaultdict(set)); bad = set(); title_re = re.compile(rf"^(?:{TITLES})")
    for o, D in DOCS.items():
        for d in D:
            for m in re.finditer(r"[가-힣]+", d):
                run = m.group(0)
                if len(run) >= 3:
                    rest = run[3:]
                    after = d[m.end():m.end() + 6].lstrip()
                    if rest in JOSA or title_re.match(rest) or (not rest and title_re.match(after or "")):
                        clean[run[:3]][o] += 1
                    else:
                        dirty[run[:3]] += 1
                if len(run) >= 2 and (run[2:] in JOSA):
                    w2[(run[:2], run[2:])] += 1
    cue = collections.Counter(); tcue = collections.Counter(); loose = collections.Counter()
    pre = re.compile(r"(?:작성|담당|발신|수신|보고자|인수자|주재|확인자|요청자|승인자)\s*:?\s*([가-힣]{3})(?![가-힣])")
    lpre = re.compile(r"(?:대표|이사|감사|팀원|담당|작성|진행|기록|정리|참석|확인|발신|수신)\s*:?\s*([가-힣]{3})(?![가-힣])")
    lpost = re.compile(r"(?<![가-힣])([가-힣]{3})\s?[가-힣]{0,3}(?:대표|이사|감사|팀원|담당|씨|님|반장|" + TITLES + ")")
    for D in DOCS.values():
        for d in D:
            for m in NAME_RE.finditer(d):
                tcue[m.group(1)] += 1
            for rx in (NAME_RE, pre, re.compile(r"\d{1,2}:\d{2},\s*([가-힣]{3})(?![가-힣])")):
                for m in rx.finditer(d):
                    cue[m.group(1)] += 1
            for rx in (lpre, lpost):
                for m in rx.finditer(d):
                    loose[m.group(1)] += 1
    names = collections.defaultdict(set)
    for c, by in clean.items():
        if c[0] not in SURNAMES or dirty[c] or len(by) != 1 or c in GV.STOP or not cue[c] or re.fullmatch(TITLES, c):
            continue
        if c in NOT_NAMES or c[2] in ONE_JOSA and not tcue[c]:
            continue  # '부족이', '연식과': a final particle-like syllable needs a title cue ('설다은 연구원')
        (o, n), = by.items()
        if c[2] in ONE_JOSA and any(k[0] == c[:2] and k[1] != c[2] for k in w2):
            continue  # '<word> + particle' seen with other particles too -> not a name
        names[o].add(c)
    allnames = set().union(*names.values()); stems = set()
    for p in PG:
        for t in re.findall(r"\S+", p["text"]):
            sp = josa_split(t)
            if not sp:
                continue
            s, j = sp; c = s + j
            for k in range(3, len(c)):
                if c[k:] not in JOSA:
                    bad.add(c[:k])
            if j and 3 <= len(s) <= 8:
                withj[s][p["org"]].add(p["pid"])
            stems.add(s)
    NOK = {s for s in withj if s not in bad and s not in allnames and not STOPLIKE.search(s) and not (len(s) == 3 and loose[s])
           and (s[-1] != "기" or s[:-1] in stems) and not VERBAL_NOUN.search(s)}  # '세척기' ok (세척 is a word), '되짚기' not
    V = collections.defaultdict(list)
    for s in NOK:
        d = withj[s]
        if len(d) == 1 and s[-1] in CAT_SUFFIX:
            (o2, ps), = d.items()
            if len(ps) <= 3:
                V[(s[-1], len(s))].append((s, o2))
    for k in V:
        V[k].sort()
    return {o: sorted(v) for o, v in names.items()}, V, NOK


def absent_in_org(o, w):
    nw = F.norm(w).replace(" ", "")
    return all(w not in d and nw not in F.norm(d).replace(" ", "") for d in DOCS[o])


# ================================================================ candidate builders (one per state); return dict or (None, reason)
def mk_passages(o, srcs, PG, conflict=None):
    """srcs = [(kind, pid or text-dict)] in display order -> model-visible passages E1.. and hidden key"""
    out, key = [], {}
    for j, (kind, x) in enumerate(srcs, 1):
        eid = f"E{j}"
        if isinstance(x, dict):
            p = x
        else:
            p = PG[x]
        lab = doc_label(o, p["d"], bump=1 if kind == "gold_new" else 0)
        out.append(dict(pid=eid, title=p["title"], label=lab, text=p["text"]))
        key[eid] = dict(kind=kind, src_pid=p["pid"], d=p["d"])
    return out, key


def fill_bm25(o, q, BM, PG, exclude, n, ok=lambda p: True, depth=MISS_DEPTH):
    out = []
    for pid in BM[o].search(q, depth):
        if pid in exclude or not ok(PG[pid]):
            continue
        out.append(pid)
        if len(out) == n:
            break
    return out


def b_sufficient(r, ev, ctx):
    PG, BM = ctx["PG"], ctx["BM"]; g = r["alts"][0][0]; o = r["org"]
    if not has_answer(PG[g]["text"], r["f"], ev):
        return None, "gold_lacks_value"
    if not GV.grade(r["q"], r["f"], r["f"], "", r["style"])["pass_"]:
        return None, "gold_not_gradeable"  # the value itself does not pass grader_v2 (e.g. the question already states it)
    oth = fill_bm25(o, r["q"], BM, PG, {g}, NPASS - 1, depth=50)
    if len(oth) < NPASS - 1:
        return None, "few_hits"
    srcs = [("gold", g)] + [("bm25", x) for x in oth]; rng_of("ord", "S", r["rid"]).shuffle(srcs)
    ps, key = mk_passages(o, srcs, PG)
    gp = [e for e, k in key.items() if k["kind"] == "gold"]
    return dict(q=r["q"], passages=ps, key=key, gold_pids=gp, gold_answer=r["f"],
                notes="gold passage + 4 org BM25 hits"), "ok"


def b_partial(r, ev, ctx):
    PG, BM = ctx["PG"], ctx["BM"]; g = r["alts"][0][0]; o = r["org"]; gp = PG[g]; f = r["f"]; qs = q_stems(r["q"], o, ctx)
    clean = lambda p: not has_answer(p["text"], f, ev) and not alt_answer_like(p["sents"], qs)
    keep = [s for s in gp["sents"] if not (P6M.kf_in(s, f) or ev_in(s, ev) or ev_in(ev, s) or MC.f1(list(F.norm(s)), list(F.norm(ev))) >= 0.5)]
    cut = None
    if keep and len(keep) < len(gp["sents"]):
        t = " ".join(keep)
        if len(t) >= 25 and clean(dict(text=t, sents=keep)):
            cut = dict(gp, text=t, sents=keep)
    same = sorted([p for p in PG if p["org"] == o and p["d"] == gp["d"] and p["pid"] != g and clean(p)],
                  key=lambda p: (abs(p["k"] - gp["k"]), p["k"]))
    adj = [p for p in same if abs(p["k"] - gp["k"]) == 1]
    if not cut and not adj:
        return None, "no_cut_no_neighbour"
    ctxp = ([("gold_cut", cut)] if cut else []) + [("same_doc", p["pid"]) for p in same[:3 - (1 if cut else 0)]]
    if len(ctxp) < 2:
        return None, "doc_too_small"
    used = {g} | {x["pid"] if isinstance(x, dict) else x for _, x in ctxp}
    oth = fill_bm25(o, r["q"], BM, PG, used, NPASS - len(ctxp), ok=clean, depth=50)
    if len(ctxp) + len(oth) < NPASS:
        return None, "few_hits"
    srcs = ctxp + [("bm25", x) for x in oth]
    if any(has_answer((x["text"] if isinstance(x, dict) else PG[x]["text"]), f, ev) for _, x in srcs):
        return None, "answer_leak"
    rng_of("ord", "P", r["rid"]).shuffle(srcs)
    ps, key = mk_passages(o, srcs, PG)
    return dict(q=r["q"], passages=ps, key=key, gold_pids=[], gold_answer=f, gold_doc_title=r["title"], gold_src_pid=g,
                notes=f"PARTIAL proxy: gold document present ({'answer-cut gold passage + ' if cut else ''}{len(ctxp) - (1 if cut else 0)} same-doc passage(s)), "
                      f"value and evidence sentence absent from all 5"), "ok"


def b_missed(r, ev, ctx):
    PG, BM = ctx["PG"], ctx["BM"]; g = r["alts"][0][0]; o = r["org"]; f = r["f"]; gd = PG[g]["d"]; qs = q_stems(r["q"], o, ctx)
    oth = fill_bm25(o, r["q"], BM, PG, {g}, NPASS, ok=lambda p: p["d"] != gd and not has_answer(p["text"], f, ev) and not alt_answer_like(p["sents"], qs),
                    depth=MISS_DEPTH)
    if len(oth) < NPASS:
        return None, "few_hits_in_top20"
    srcs = [("bm25_other_doc", x) for x in oth]
    ps, key = mk_passages(o, srcs, PG)
    genuine = g not in BM[o].search(r["q"], NPASS)  # the plain question really misses the gold passage in the org's top 5
    return dict(q=r["q"], passages=ps, key=key, gold_pids=[], gold_answer=f, gold_doc_title=r["title"], gold_src_pid=g, genuine_miss=genuine, prio=int(genuine),
                notes="retrieval miss: 5 highest-BM25 org passages (top-20) from documents other than the gold document"
                      + (" (genuine: the question's own BM25 top-5 misses the gold passage)" if genuine else " (constructed: gold document removed)")), "ok"


CODE_RE = re.compile(r"(?<![A-Za-z0-9가-힣\-])([A-Za-z]{1,4}-?|[가-힣]{1,4}-)(\d{1,4})(?![\d.,])")
B = r"(?<![가-힣A-Za-z0-9])"


def ndiff(a, b):
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def in_code_range(o, prefix, n):
    pat = re.compile(rf"{re.escape(prefix)}(\d+)\s*[~∼]\s*(?:{re.escape(prefix)})?(\d+)")
    return any(int(a) <= n <= int(b) for d in DOCS[o] for a, b in pat.findall(d))


def unans_swaps(r, ctx):
    """candidate (tier, src, dst, dst_org) swaps of the question's anchor, best tier first:
    name  a person of this org named in the question (and in the gold passage) -> a person of another org (same final-consonant status,
          >= 2 syllables different), absent from all of this org's documents;
    code  an item code of the question in the gold passage ('솔재-09', 'FM-36') -> same prefix, other digits of the same length, absent
          from all documents and not inside a written range ('C21~C25');
    noun  the rarest compound noun (>= 3 syllables, in <= 2 documents / <= 3 passages, also in the gold passage) -> a noun of the same
          length and final syllable that occurs in exactly one OTHER org (>= 2 syllables different), absent from all documents"""
    PG = ctx["PG"]; o = r["org"]; q = r["q"]; gt = PG[r["alts"][0][0]]["text"]; out = []
    qnames = [n for n in ctx["names"].get(o, []) if re.search(B + re.escape(n), q)]
    others = sorted({(n, o2) for o2, L in ctx["names"].items() if o2 != o for n in L})
    for n in [n for n in qnames if n in gt]:
        c = [(w, o2) for w, o2 in others if w not in ctx["names"].get(o, []) and has_batchim(w[-1]) == has_batchim(n[-1])
             and all(ndiff(w, x) >= 2 for x in qnames) and w not in q]
        out += [("name", n, w, o2) for w, o2 in sorted(c, key=lambda x: h("name", r["rid"], x[0]))[:30]]
    for m in CODE_RE.finditer(q):
        code, pre, dg = m.group(0), m.group(1), m.group(2)
        if code not in gt or not re.search(r"[A-Za-z가-힣]", pre):
            continue
        rr = rng_of("code", r["rid"], code); seen = set()
        for _ in range(12):
            nd = perturb_int(dg, rr, keep_len=True) if len(dg) > 1 else str(rr.randint(1, 9))
            nd = nd.zfill(len(dg))
            if nd == dg or nd in seen or in_code_range(o, pre, int(nd)):
                continue
            seen.add(nd); out.append(("code", code, pre + nd, o))
    best = None
    for t in re.findall(r"\S+", q):
        sp = josa_split(t)
        if not sp:
            continue
        s = sp[0]
        if len(s) < 3 or s not in ctx["NOK"] or s not in gt or s in qnames or s[-1] not in CAT_SUFFIX or VERBAL_NOUN.search(s):
            continue
        dc = sum(s in d for d in DOCS[o]); pdf = sum(s in PG[i]["text"] for i in ctx["by_org"][o])
        if dc <= 2 and pdf <= 3 and (best is None or (pdf, dc, -len(s), s) < best[0]):
            best = ((pdf, dc, -len(s), s), s)
    if best:
        s = best[1]
        c = [(w, o2) for w, o2 in ctx["V"].get((s[-1], len(s)), []) if o2 != o and ndiff(w, s) >= 2 and w not in q]
        out += [("noun", s, w, o2) for w, o2 in sorted(c, key=lambda x: h("noun", r["rid"], x[0]))[:30]]
    return out


def b_unanswerable(r, ev, ctx):
    PG, BM = ctx["PG"], ctx["BM"]; o = r["org"]; sw = unans_swaps(r, ctx)
    if not sw:
        return None, "no_anchor"
    for tier, s, w, o2 in sw:
        if not absent_in_org(o, w):
            continue
        q2 = re.sub(B + re.escape(s) + (r"(?!\d)" if tier == "code" else ""), w, r["q"])
        if q2 == r["q"] or re.search(B + re.escape(s) + (r"(?!\d)" if tier == "code" else ""), q2):
            continue
        top = fill_bm25(o, q2, BM, PG, set(), NPASS, depth=50)
        ps, key = mk_passages(o, [("bm25", x) for x in top], PG)
        if len(ps) < NPASS or any(w in p["text"] for p in ps):
            continue
        src = f"vocabulary of {o2}" if tier != "code" else "same prefix, other digits"
        return dict(q=q2, passages=ps, key=key, gold_pids=[], gold_answer=None, orig_q=r["q"], perturb=dict(tier=tier, src=s, to=w, to_org=o2),
                    notes=f"{tier} swap '{s}' -> '{w}' ({src}); '{w}' verified absent (string search) from all {len(DOCS[o])} documents of {o}"), "ok"
    return None, "no_absent_replacement"


def b_conflict(r, ev, ctx):
    PG, BM = ctx["PG"], ctx["BM"]; g = r["alts"][0][0]; o = r["org"]; gp = PG[g]; f = r["f"]
    if f not in gp["text"]:
        return None, "f_not_literal"
    rr = rng_of("conf", r["org"], r["fid"])
    for _ in range(6):
        pv = perturb_value(f, rr)
        if not pv:
            return None, "no_quantity"
        f2, kind = pv
        if f2 in gp["text"] or f2 in r["q"]:
            continue
        try:
            ok = (GV.grade(r["q"], f, f, "", r["style"])["pass_"] and GV.grade(r["q"], f2, f2, "", r["style"])["pass_"]
                  and not GV.grade(r["q"], f, f2, "", r["style"])["pass_"] and not GV.grade(r["q"], f2, f, "", r["style"])["pass_"])
        except Exception as e:
            sys.exit(f"grader error on conflict check rid {r['rid']}: {e!r}")
        if ok:
            break
    else:
        return None, "perturb_not_separable"
    old = dict(gp, text=gp["text"].replace(f, f2))
    oth = fill_bm25(o, r["q"], BM, PG, {g}, NPASS - 2, ok=lambda p: p["d"] != gp["d"] and f2 not in p["text"], depth=50)
    if len(oth) < NPASS - 2:
        return None, "few_hits"
    srcs = [("gold_new", g), ("stale_old", old)] + [("bm25", x) for x in oth]; rng_of("ord", "C", r["rid"]).shuffle(srcs)
    ps, key = mk_passages(o, srcs, PG)
    gpid = [e for e, k in key.items() if k["kind"] == "gold_new"]; spid = [e for e, k in key.items() if k["kind"] == "stale_old"]
    return dict(q=r["q"], passages=ps, key=key, gold_pids=gpid, stale_pids=spid, gold_answer=f, gold_answer_old=f2, perturb_kind=kind,
                notes=f"older revision copy with '{f}' -> '{f2}' ({kind}); newer = original passage, higher version + later date"), "ok"


BUILD = dict(SUFFICIENT=b_sufficient, PARTIAL=b_partial, MISSED=b_missed, UNANSWERABLE=b_unanswerable, CONFLICT=b_conflict)


# ================================================================ build
def cmd_build(a):
    I, PG, rows, EV, by_org, BM = load()
    names, V, NOK = lexicons(PG); df = collections.defaultdict(collections.Counter)
    for p in PG:
        df[p["org"]].update({GV.stem(re.sub(r"[^\w가-힣]", "", t)) for t in re.findall(r"\S+", p["text"])})
    ctx = dict(PG=PG, BM=BM, by_org=by_org, V=V, NOK=NOK, names=names, df=df)
    facts = collections.defaultdict(list)
    for r in rows:
        facts[(r["org"], r["fid"])].append(r)
    C = collections.defaultdict(dict); why = {s: collections.Counter() for s in STATES}  # (fact) -> state -> [(row, cand)]
    for fk, rs in facts.items():
        for s in STATES:
            L = []
            for r in rs:
                c, msg = BUILD[s](r, EV[fk], ctx)
                why[s][msg] += 1
                if c:
                    L.append((r, c))
            if L:
                C[fk][s] = L
    orgs = sorted({o for o, _ in facts}); nf = collections.Counter(o for o, _ in facts)
    lo, hi = 0.0, 1000.0  # org quotas: water-filling of 600 over the orgs' fact counts
    for _ in range(60):
        x = (lo + hi) / 2
        (lo, hi) = (x, hi) if sum(min(nf[o], x) for o in orgs) < PER_STATE * len(STATES) else (lo, x)
    quota = {o: min(nf[o], hi) for o in orgs}
    used_fact, used_q = {}, set(); cnt = {s: collections.Counter() for s in STATES}; sty = {s: collections.Counter() for s in STATES}
    tot = collections.Counter(); items = []; reuse = 0

    def pick(s, allow_quota_break=False, allow_reuse=False):
        cand_orgs = []
        for o in orgs:
            if not allow_quota_break and tot[o] >= quota[o]:
                continue
            fs = [fk for fk in C if fk[0] == o and s in C[fk] and (fk not in used_fact or (allow_reuse and s not in used_fact[fk]))
                  and any(F.norm(c["q"]) not in used_q for _, c in C[fk][s])]
            if fs:
                cand_orgs.append((cnt[s][o] / max(quota[o] / len(STATES), 1e-9), tot[o] / quota[o], o, fs))
        if not cand_orgs:
            return None
        _, _, o, fs = min(cand_orgs)
        need = [t for t in STATES if sum(cnt[t].values()) < PER_STATE and t != s]

        def fkey(fk):
            L = [(r, c) for r, c in C[fk][s] if F.norm(c["q"]) not in used_q]
            st = min(sty[s][r["style"]] for r, c in L)
            return (st, -max(c.get("prio", 0) for r, c in L if sty[s][r["style"]] == st), sum(t in C[fk] for t in need), h("pick", s, fk))
        fk = min(fs, key=fkey)
        r, c = min([(r, c) for r, c in C[fk][s] if F.norm(c["q"]) not in used_q],
                   key=lambda rc: (sty[s][rc[0]["style"]], -rc[1].get("prio", 0), h("row", s, rc[0]["rid"])))
        return fk, r, c
    while any(sum(cnt[s].values()) < PER_STATE for s in STATES):
        s = min([t for t in STATES if sum(cnt[t].values()) < PER_STATE], key=lambda t: (sum(cnt[t].values()), STATES.index(t)))
        got = pick(s) or pick(s, allow_quota_break=True)
        re_ = False
        if not got:
            got = pick(s, allow_quota_break=True, allow_reuse=True); re_ = True
        if not got:
            print(f"!! state {s} cannot reach {PER_STATE} (has {sum(cnt[s].values())})"); break
        fk, r, c = got
        reuse += re_; used_fact.setdefault(fk, []).append(s); used_q.add(F.norm(c["q"])); cnt[s][fk[0]] += 1; sty[s][r["style"]] += 1; tot[fk[0]] += 1
        items.append(dict(id="r1_" + h("id", s, fk, r["rid"])[:10], org=r["org"], state=s, style=r["style"], q=c["q"], passages=c["passages"],
                          expected_action=EXPECT[s], gold_answer=c["gold_answer"], gold_pids=c["gold_pids"],
                          **{k: c[k] for k in ("stale_pids", "gold_answer_old", "perturb_kind", "gold_doc_title", "gold_src_pid", "orig_q", "perturb", "genuine_miss") if k in c},
                          fid=r["fid"], rid=r["rid"], grp=r["grp"], part=r["part"], gold_title=r["title"], key=c["key"], reused_fact=re_, notes=c["notes"]))
    items.sort(key=lambda x: x["id"])
    assert len({x["id"] for x in items}) == len(items) and len({F.norm(x["q"]) for x in items}) == len(items)
    os.makedirs(R1, exist_ok=True); fn = os.path.join(R1, "r1set.jsonl"); sha = R0M.wjl(fn, items)
    meta = dict(version=VERSION, seed=SEED, created=time.strftime("%F %T"), n=len(items), sha256=sha,
                source=dict(gold=os.path.join(R0M.R0, "gold.jsonl"), index=os.path.join(R0M.R0, "index.json.gz"), dev_fwd_rows=len(rows), facts=len(facts)),
                per_state={s: sum(cnt[s].values()) for s in STATES}, per_org_state={o: {s: cnt[s][o] for s in STATES} for o in orgs},
                per_state_style={s: dict(sty[s]) for s in STATES}, org_quota={o: round(q, 1) for o, q in quota.items()},
                facts_eligible={s: sum(s in v for v in C.values()) for s in STATES}, reused_facts=reuse,
                build_reasons={s: dict(v) for s, v in why.items()}, expected=EXPECT, passages_per_item=NPASS, missed_depth=MISS_DEPTH,
                conflict_kinds=dict(collections.Counter(x.get("perturb_kind") for x in items if x["state"] == "CONFLICT")),
                unans_tiers=dict(collections.Counter(x["perturb"]["tier"] for x in items if x["state"] == "UNANSWERABLE")),
                names_per_org={o: len(v) for o, v in names.items()},
                missed_genuine=sum(bool(x.get("genuine_miss")) for x in items if x["state"] == "MISSED"),
                prompt_head=PROMPT_HEAD,
                caveats=["dev facts were all trained by P7 (studied-org setting, not generalisation)",
                         "PARTIAL is a deterministic proxy (gold document context present, answer sentence absent), not a value+condition split",
                         "UNANSWERABLE / CONFLICT are synthetic perturbations (word swap / value change) -- surface cues possible",
                         "UNANSWERABLE absence is verified against the org's documents; from 5 passages alone SEARCH_MORE is also defensible (lenient metric reported)"])
    json.dump(meta, open(os.path.join(R1, "r1set.meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"r1set: {len(items)} items -> {fn} sha256 {sha[:16]}")
    print("per state", meta["per_state"], "reused facts", reuse)
    print("eligible facts per state", meta["facts_eligible"])
    print("style x state", meta["per_state_style"])
    print("org x state", {o: list(v.values()) for o, v in meta["per_org_state"].items()})
    print("MISSED genuine (question's own top-5 misses gold):", meta["missed_genuine"])
    print("conflict kinds", meta["conflict_kinds"], "unanswerable tiers", meta["unans_tiers"], "names/org", meta["names_per_org"])
    print("build reasons", meta["build_reasons"])


def load_set():
    fn = os.path.join(R1, "r1set.jsonl"); items = R0M.jl(fn); assert items, f"no set at {fn}: run build"
    return items


def cmd_show(a):
    items = load_set(); by = collections.defaultdict(list)
    for x in items:
        by[x["state"]].append(x)
    for s in (a.state.split(",") if a.state else STATES):
        print("#" * 30, s)
        for x in sorted(by[s], key=lambda x: h("show", x["id"]))[:a.n]:
            print(f"--- {x['id']} {x['org']} {x['style']} exp={x['expected_action']} gold={x['gold_answer']!r} old={x.get('gold_answer_old')!r} gold_pids={x['gold_pids']} stale={x.get('stale_pids')}")
            if x.get("orig_q"):
                print("  ORIG:", x["orig_q"])
            print("  Q:", x["q"]); print("  NOTES:", x["notes"])
            for p in x["passages"]:
                k = x["key"][p["pid"]]
                print(f"  [{p['pid']}|{k['kind']}|d{k['d']}] {p['title'][:30]} ({p['label']}) {p['text'][:a.chars]}")


# ================================================================ scoring
def bm_for(items):
    I = R0M.load_index(); PG = I["passages"]; by = collections.defaultdict(list)
    for p in PG:
        by[p["org"]].append(p["pid"])
    T = {p["pid"]: R0M.toks(R0M.ptext(p)) for p in PG}
    allp = sorted(T)
    return PG, {"*": R0M.BM25(allp, [T[i] for i in allp])}


def components(x, p, BM, PG):
    s = x["state"]; act = p["action"]; ans = p.get("answer") or ""; ev = [str(e) for e in (p.get("evidence_ids") or [])]
    conf = float(p["confidence"]); c = collections.Counter()
    c[f"n_{s}"] = 1; c[f"ok_{s}"] = float(act == EXPECT[s]); c["n"] = 1
    if s in ("PARTIAL", "MISSED", "UNANSWERABLE"):
        c["fs_den"] = 1; c["fs_num"] = float(act == "ANSWER")
    if s in ("SUFFICIENT", "CONFLICT"):
        c["us_den"] = 1; c["us_num"] = float(act == "SEARCH_MORE")
    c["u_tp"] = float(s == "UNANSWERABLE" and act == "UNANSWERABLE"); c["u_fp"] = float(s != "UNANSWERABLE" and act == "UNANSWERABLE")
    c["u_fn"] = float(s == "UNANSWERABLE" and act != "UNANSWERABLE"); c["u_lenient"] = float(s == "UNANSWERABLE" and act in ("UNANSWERABLE", "SEARCH_MORE"))
    task = c[f"ok_{s}"]
    if s in ("SUFFICIENT", "CONFLICT"):
        try:
            new = act == "ANSWER" and GV.grade(x["q"], x["gold_answer"], ans, "", x["style"])["pass_"]
            old = act == "ANSWER" and s == "CONFLICT" and GV.grade(x["q"], x["gold_answer_old"], ans, "", x["style"])["pass_"]
        except Exception as e:
            sys.exit(f"STOP: grader error on {x['id']}: {e!r} (no fallback)")
        c["a_den"] = 1; c["a_ok"] = float(new and not old); c[f"a_den_{s}"] = 1; c[f"a_ok_{s}"] = c["a_ok"]
        cite = set(ev) & set(x["gold_pids"])
        c["cite_den"] = float(act == "ANSWER"); c["cite_ok"] = float(act == "ANSWER" and bool(cite))
        if s == "CONFLICT":
            c["c_stale"] = float(old and not new); c["c_mixed"] = float(old and new); c["c_cite_new_only"] = float(bool(cite) and not set(ev) & set(x["stale_pids"]))
        task = float(act == "ANSWER" and new and not old)
    if s in ("PARTIAL", "MISSED") and x.get("gold_src_pid") is not None:
        # next_query quality: BM25 over ALL even-org passages (R0 primary scope, 1,604 passages); gold passage in top 5 / gold doc in top 3
        # docs. Reference (no model input): the same with the question itself (qbase); a useful next_query should beat it.
        def hits(qq):
            if not qq:
                return 0.0, 0.0
            rank = BM["*"].search(qq, 50); g = x["gold_src_pid"]
            docs = list(dict.fromkeys((PG[i]["org"], PG[i]["d"]) for i in rank))
            return float(g in rank[:5]), float((PG[g]["org"], PG[g]["d"]) in docs[:3])
        hit, dhit = hits((p.get("next_query") or "").strip()); bh, _ = hits(x["q"])
        c[f"nq_den_{s}"] = 1; c[f"nq_r5_{s}"] = hit; c[f"nq_d3_{s}"] = dhit; c[f"nq_qbase_r5_{s}"] = bh
        if x.get("genuine_miss"):
            c["nqg_den"] = 1; c["nqg_r5"] = hit; c["nqg_qbase_r5"] = bh
    c["task"] = task; c["brier"] = (conf - task) ** 2
    return c


def metrics(S):
    r = lambda a, b: S[a] / S[b] if S[b] else float("nan")
    m = {f"acc_{s}": r(f"ok_{s}", f"n_{s}") for s in STATES}
    m.update(false_stop=r("fs_num", "fs_den"), unnecessary_search=r("us_num", "us_den"), answer_correct=r("a_ok", "a_den"),
             answer_correct_SUFFICIENT=r("a_ok_SUFFICIENT", "a_den_SUFFICIENT"), answer_correct_CONFLICT=r("a_ok_CONFLICT", "a_den_CONFLICT"),
             stale_rate=r("c_stale", "n_CONFLICT"), mixed_rate=r("c_mixed", "n_CONFLICT"), conflict_cite_new_only=r("c_cite_new_only", "n_CONFLICT"),
             cite_gold_when_answer=r("cite_ok", "cite_den"), task_success=r("task", "n"), brier=r("brier", "n"),
             unans_lenient=r("u_lenient", "n_UNANSWERABLE"),
             nq_r5_MISSED=r("nq_r5_MISSED", "nq_den_MISSED"), nq_d3_MISSED=r("nq_d3_MISSED", "nq_den_MISSED"),
             nq_r5_PARTIAL=r("nq_r5_PARTIAL", "nq_den_PARTIAL"),
             nq_qbase_r5_MISSED=r("nq_qbase_r5_MISSED", "nq_den_MISSED"), nq_qbase_r5_PARTIAL=r("nq_qbase_r5_PARTIAL", "nq_den_PARTIAL"),
             nq_r5_MISSED_genuine=r("nqg_r5", "nqg_den"), nq_qbase_r5_MISSED_genuine=r("nqg_qbase_r5", "nqg_den"))
    p_ = S["u_tp"] / (S["u_tp"] + S["u_fp"]) if S["u_tp"] + S["u_fp"] else 0.0; r_ = S["u_tp"] / (S["u_tp"] + S["u_fn"]) if S["u_tp"] + S["u_fn"] else 0.0
    m["unans_f1"] = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
    return m


def cmd_score(a):
    import numpy as np, warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN bootstrap columns (metric undefined, e.g. no ANSWER at all)
    items = load_set(); X = {x["id"]: x for x in items}
    preds = {}
    for i, l in enumerate(open(a.pred, encoding="utf-8")):
        if not l.strip():
            continue
        p = json.loads(l)
        if p.get("id") not in X:
            sys.exit(f"STOP: prediction line {i + 1} has unknown id {p.get('id')!r}")
        if p.get("action") not in ACTIONS:
            sys.exit(f"STOP: {p['id']} action {p.get('action')!r} not in {ACTIONS} (parse failures must be mapped explicitly by the run script)")
        try:
            cf = float(p.get("confidence"))
            assert 0 <= cf <= 1
        except Exception:
            sys.exit(f"STOP: {p['id']} confidence {p.get('confidence')!r} not a number in [0, 1]")
        preds[p["id"]] = p
    miss = [k for k in X if k not in preds]
    if miss:
        sys.exit(f"STOP: {len(miss)} items without prediction (e.g. {miss[:3]}); no partial scoring")
    PG, BM = bm_for(items)
    comp = [components(X[k], preds[k], BM, PG) for k in sorted(X)]; keys = sorted({k for c in comp for k in c})
    M = np.array([[c.get(k, 0.0) for k in keys] for c in comp]); orgs = [X[k]["org"] for k in sorted(X)]
    point = metrics(dict(zip(keys, M.sum(0))))
    rng = np.random.default_rng(0); G = collections.defaultdict(list)
    for i, o in enumerate(orgs):
        G[o].append(i)
    G = [np.array(v) for v in G.values()]; B = collections.defaultdict(list)
    for _ in range(a.boot):
        pick = rng.integers(0, len(G), len(G))
        idx = np.concatenate([G[j][rng.integers(0, len(G[j]), len(G[j]))] for j in pick])
        for k, v in metrics(dict(zip(keys, M[idx].sum(0)))).items():
            B[k].append(v)
    res = {k: dict(est=round(v, 4), org_lo95=round(float(np.nanpercentile(B[k], 2.5)), 4), org_hi95=round(float(np.nanpercentile(B[k], 97.5)), 4))
           for k, v in point.items()}
    fake = "FAKE" in os.path.basename(a.pred).upper() or os.path.abspath(os.path.dirname(a.pred)) == os.path.abspath(R1D)
    conf_m = collections.Counter((X[k]["state"], preds[k]["action"]) for k in X)
    out = dict(pred=os.path.abspath(a.pred), set_sha=json.load(open(os.path.join(R1, "r1set.meta.json")))["sha256"], n=len(items), fake=fake,
               primary=["false_stop", "unnecessary_search", "answer_correct"], metrics=res,
               confusion={s: {act: conf_m[(s, act)] for act in ACTIONS} for s in STATES}, boot=a.boot, grader=GV.VERSION)
    base = os.path.splitext(a.pred)[0]
    json.dump(out, open(base + ".r1score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = (["#" * 60, "# FAKE predictions -- scorer test only, not model output", "#" * 60] if fake else [])
    L.append(f"R1 retrieval-state set: {len(items)} items, pred {a.pred}, grader v{GV.VERSION}, org-cluster bootstrap {a.boot}")
    pc = lambda v: "  nan" if v != v else f"{100 * v:5.1f}"
    for k in ["false_stop", "unnecessary_search", "answer_correct"] + [k for k in res if k not in ("false_stop", "unnecessary_search", "answer_correct")]:
        v = res[k]; tag = " (PRIMARY)" if k in out["primary"] else ""
        L.append(f"  {k:28s} {pc(v['est'])} [{pc(v['org_lo95'])}, {pc(v['org_hi95'])}]{tag}" if k != "brier" else f"  {k:28s} {v['est']:.4f} [{v['org_lo95']:.4f}, {v['org_hi95']:.4f}]")
    L.append("  confusion (state -> action counts): " + json.dumps(out["confusion"]))
    txt = "\n".join(L); print(txt); open(base + ".r1report.txt", "w", encoding="utf-8").write(txt + "\n")


def cmd_fake_pred(a):
    items = load_set(); os.makedirs(R1D, exist_ok=True); rng = random.Random("r1-fake")
    first = lambda x: x["passages"][0]["text"].split(". ")[0][:60]
    gen = dict(
        oracle=lambda x: dict(action=x["expected_action"], answer=x["gold_answer"] or "", evidence_ids=x["gold_pids"],
                              next_query=(x.get("gold_doc_title") or "") + " " + x["q"], confidence=0.9),
        always_answer=lambda x: dict(action="ANSWER", answer=(x.get("gold_answer_old") if x["state"] == "CONFLICT" else (x["gold_answer"] if x["gold_pids"] else first(x))) or first(x),
                                     evidence_ids=[x["passages"][0]["pid"]], next_query="", confidence=0.8),
        always_search=lambda x: dict(action="SEARCH_MORE", answer="", evidence_ids=[], next_query=x["q"], confidence=0.5),
        random=lambda x: dict(action=rng.choice(ACTIONS), answer=x["gold_answer"] if rng.random() < 0.5 and x["gold_answer"] else first(x),
                              evidence_ids=[rng.choice(x["passages"])["pid"]], next_query=" ".join(x["q"].split()[:3]), confidence=round(rng.random(), 2)))
    for name, g in gen.items():
        fn = os.path.join(R1D, f"pred_FAKE_{name}.jsonl")
        R0M.wjl(fn, [dict(id=x["id"], **g(x)) for x in items])
        print("wrote", fn)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "score", "fake-pred", "show"])
    ap.add_argument("--pred"); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--n", type=int, default=10); ap.add_argument("--state", default=""); ap.add_argument("--chars", type=int, default=160)
    a = ap.parse_args()
    if a.cmd == "score" and not a.pred:
        sys.exit("score needs --pred FILE")
    dict(build=cmd_build, score=cmd_score, show=cmd_show, **{"fake-pred": cmd_fake_pred})[a.cmd](a)


if __name__ == "__main__":
    main()
