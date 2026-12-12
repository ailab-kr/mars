"""Grader v2 (12-11, memwork/strategy/grader_audit.md).  NEW module: v1 (q4_spec.kf_hit on the first 60 chars, used by
q4q_p4eval / q4q_p5eval / q4q_p5x) is untouched and stays the pre-registered verdict for P4 / P5 / L1c; v2 is an additional re-score.

Decision rule (deterministic stage):
  gold elements  = quantities (value + unit class: money, time of day, dates, durations, counts, %, codes) + content-word stems of the
                   gold answer, EXCLUDING anything that already appears in the question (v1 credited '14일' in '14일 안에만 받는 이유'
                   answers because the question gave it away).
  matching       = quantities by canonical VALUE (5,000원 = 5천 원; 3만 원 = 30,000원; 18:35 = 오후 6시 35분; 3영업일 != 3일) with
                   boundaries (v1: '0원' was found inside '150,000원'); codes (BR-62, 구름뜰-119) as whole tokens; content words by stem
                   after stripping Korean particles / endings; the WHOLE answer is read (no 60-char cut).
  score          = weighted recall of the gold elements (quantity / code weight W_Q, content word weight 1).
  vetoes (fail)  = hedge     : the gold value only appears as one end of a range / alternative ('5만~30만 원', '2~3회', '3,000원에서 5,000원')
                   multi     : the gold value is surrounded by >= 2 other values of the same class that are not in the gold
                   negation  : the gold is negative ('않는다', '아니요') but the answer is not (or 예/아니요 disagree)
                   conflict  : a gold quantity is missing and the answer gives a different value of the same class instead
  pass           = score >= THETA and no veto.
  ambiguous      = near the threshold, or a free-text gold (why / overview / long phrase), or a veto that rests on one cue ->
                   candidates for the optional evidence-grounded LLM judge stage (grader_v2_judge.py, run only when a GPU is free).
API:  grade(q, gold, ans, ev="", qtype=None) -> dict(score, pass_, vetoes, ambiguous, n_q, n_w, matched, missing)
CLI:  python grader_v2.py validate [--half A|B|all]   (labeled set ~/eag_runs/q4lora/grader/gval_v1.jsonl)
      python grader_v2.py rescore-p4 | rescore-p5      (aggregates only; writes ~/eag_runs/q4lora/grader/rescore_*.json)
Never reads sealed/, memwork/test, memwork/grade."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import collections, json, math, os, re, sys

W_Q = 2.0      # weight of a quantity / code element relative to one content word
THETA = 0.6    # pass threshold on weighted recall (tuned on half A only, see grader_audit.md)
BAND = 0.2     # |score - THETA| < BAND -> ambiguous (judge candidate)
VERSION = "2.2"
V21 = True     # False reproduces v2.0 (the version measured on held-out half B); v2.1 changes are listed in grader_audit.md
V22 = True     # False (with V21 True) reproduces v2.1 (the version measured on held-out half C)
REL = ("다음", "전날", "이튿날", "하순", "중순", "상순", "초순", "전", "후", "뒤", "매주", "매달", "매월", "격주", "첫째", "둘째", "셋째", "넷째", "마지막")
REL_SYN = {"하순": ("말",), "상순": ("초",), "초순": ("초",), "매달": ("매월", "달마다", "월마다"), "매월": ("매달", "달마다"), "후": ("뒤", "지나"), "뒤": ("후", "지나"),
           "전날": ("하루 전", "전일"), "다음": ("익",)}
CAP = 6.0      # long golds: recall denominator capped at CAP weight units (an answer need not repeat a whole overview)

# ---------------------------------------------------------------- normalisation
MD = re.compile(r"[*#`>|]")
NATIVE = {"한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "석": 3, "네": 4, "넷": 4, "넉": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8,
          "아홉": 9, "열": 10, "열한": 11, "열두": 12, "스무": 20, "스물": 20}
CNT_UNITS = "명|개|장|번|곳|대|권|마리|시간|달|주|팀|가지|차례|통|병|부|칸|줄|살|번째|분|축|건|회|좌|구좌|배|쪽|점|석|종"
NATIVE_RE = re.compile(r"(?<![가-힣])(" + "|".join(sorted(NATIVE, key=len, reverse=True)) + r")\s?(" + CNT_UNITS + r")(?![가-힣]{0,0}간)")
DAYWORDS = {"이틀": "2일", "사흘": "3일", "나흘": "4일", "닷새": "5일", "엿새": "6일", "이레": "7일", "열흘": "10일", "보름": "15일"}
FOREIGN = re.compile(r"[一-鿿぀-ヿ]")


def norm_text(t):
    t = MD.sub("", str(t or "")); t = t.replace("：", ":").replace("～", "~").replace("〜", "~").replace("％", "%").replace("，", ",")
    t = re.sub(r"(\d)\s*~\s*(\d)", r"\1~\2", t)
    for k, v in DAYWORDS.items():
        t = t.replace(k, v)
    t = re.sub(r"(?<![가-힣])(두|석|넉|세|네|다섯|여섯) ?달", lambda m: f"{NATIVE[m.group(1)]}개월", t)
    t = re.sub(r"(\d+)\s?달(?![가-힣])", r"\1개월", t)
    t = t.replace("절반", "50%")
    t = NATIVE_RE.sub(lambda m: f"{NATIVE[m.group(1)]}{m.group(2)}", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- quantities
UNIT_CANON = [("%포인트", "%"), ("%p", "%"), ("퍼센트", "%"), ("프로", "%"), ("%", "%"), ("영업일", "영업일"), ("개월", "개월"), ("주차", "주차"),
              ("시간", "시간"), ("MWh", "MWh"), ("kWh", "kWh"), ("MW", "MW"), ("kW", "kW"), ("NTU", "NTU"), ("mEq", "mEq"), ("mmol", "mmol"),
              ("mg/L", "mg/L"), ("mL", "mL"), ("ml", "mL"), ("km", "km"), ("mm", "mm"), ("cm", "cm"), ("kg", "kg"), ("㎥", "m3"), ("㎡", "m2"),
              ("m", "m"), ("g", "g"), ("L", "L"), ("T", "T"), ("℃", "도"), ("°C", "도"), ("도", "도"), ("bar", "bar"), ("원", "원"), ("명", "명"),
              ("인", "명"), ("개", "개"), ("건", "건"), ("회", "회"), ("번째", "번째"), ("번", "회"), ("차례", "회"), ("층", "층"), ("호", "호"),
              ("칸", "칸"), ("장", "장"), ("부", "부"), ("권", "권"), ("대", "대"), ("마리", "마리"), ("축", "축"), ("석", "석"), ("곳", "곳"),
              ("팀", "팀"), ("세", "세"), ("구좌", "좌"), ("좌", "좌"), ("배", "배"), ("줄", "줄"), ("통", "통"), ("병", "병"), ("상자", "상자"),
              ("박스", "상자"), ("쪽", "쪽"), ("점", "점"), ("가지", "가지"), ("기", "기"), ("편성", "편성"), ("단계", "단계"), ("등급", "등급"),
              ("주", "주"), ("년", "년"), ("월", "월"), ("일", "일"), ("분", "분"), ("초", "초"), ("종", "종"), ("본", "본"), ("톤", "톤"), ("헥타르", "ha"), ("ha", "ha")]
UNIT_RE = "|".join(re.escape(u) for u, _ in UNIT_CANON)
UMAP = dict(UNIT_CANON)
NUM = r"\d[\d,]*(?:\.\d+)?"
MULT = {"억": 1e8, "만": 1e4, "천": 1e3}
AMOUNT = re.compile(rf"((?:{NUM}\s?(?:억|만|천)\s?)+(?:{NUM})?)\s?(원|명|건|개|톤|좌|부|권)?")
TIME_HM = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])")
TIME_KO = re.compile(r"(오전|오후|밤|새벽|저녁|아침|낮)?\s?(\d{1,2})시(?!간)\s?(?:(\d{1,2})분|(반))?")
DATE_ISO = re.compile(r"(?<!\d)(\d{4})[-./](\d{1,2})[-./](\d{1,2})(?!\d)")
DATE_MD = re.compile(r"(?<!\d)(\d{1,2})월\s?(\d{1,2})일")
YEAR = re.compile(r"(?<!\d)(\d{4})년")
GEN = re.compile(rf"(?<![\d.A-Za-z])({NUM})\s?({UNIT_RE})?")
CODE = re.compile(r"(?<![A-Za-z0-9가-힣])((?:[A-Za-z가-힣]{1,6}-)?[A-Za-z]{1,6}-?\d[\w-]*|[가-힣]{2,4}-\d+[\w-]*|\d+[A-Za-z]+-[\w-]+)")
RANGE_SEP = re.compile(r"^\s*(?:말|초|하순|중순|초순|경|쯤|정도)?\s*(?:~|-|–|에서|부터|내지|또는|혹은|이나|나|/|,|\(또는|\(최대|\(보통|\(통상)\s*$")
NEGATIVE = re.compile(r"(않|아니|안\s?(?:되|된|돼|함|합|한다|해)|안 [가-힣]+|못|없(?!이)|금지|불가|말고|마세요|마라|말아)")


def fnum(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def quantities(t):
    """[(kind, value, unit, start, end)]; kind in amount|time|date|year|month|num|code"""
    out, used = [], []

    def free(a, b):
        return all(b <= x or a >= y for x, y in used)

    def add(kind, val, unit, a, b):
        if val is not None and free(a, b):
            out.append((kind, val, unit, a, b)); used.append((a, b))
    for m in DATE_ISO.finditer(t):
        add("date", int(m.group(2)) * 100 + int(m.group(3)), "md", m.start(), m.end())
        add("year", int(m.group(1)), "년", m.start(1), m.end(1))
    for m in DATE_MD.finditer(t):
        add("date", int(m.group(1)) * 100 + int(m.group(2)), "md", m.start(), m.end())
    for m in TIME_HM.finditer(t):
        h, mi = int(m.group(1)), int(m.group(2))
        if h <= 24 and mi < 60:
            add("time", h * 60 + mi, "hm", m.start(), m.end())
    for m in TIME_KO.finditer(t):
        h = int(m.group(2)); mi = int(m.group(3) or 0) + (30 if m.group(4) else 0); ap = m.group(1)
        if h > 24:
            continue
        if ap in ("오후", "저녁", "밤") and h < 12:
            h += 12
        val = h * 60 + mi if (ap or h >= 13 or h == 0) else ("amb", h * 60 + mi, (h + 12) * 60 + mi)
        add("time", val, "hm", m.start(), m.end())
    for m in YEAR.finditer(t):
        add("year", int(m.group(1)), "년", m.start(), m.end())
    for m in AMOUNT.finditer(t):
        s = m.group(1); v = 0.0; ok = True
        for p in re.finditer(rf"({NUM})\s?(억|만|천)?", s):
            x = fnum(p.group(1))
            if x is None:
                ok = False; break
            v += x * MULT.get(p.group(2) or "", 1)
        if ok and re.search(r"억|만|천", s):
            add("amount", v, UMAP.get(m.group(2) or "", None), m.start(), m.end())
    for m in CODE.finditer(t):
        c = m.group(1)
        if re.search(r"\d", c) and re.search(r"[A-Za-z가-힣]", c) and "-" in c or re.fullmatch(r"[A-Za-z]{1,4}\d[\w-]*", c):
            add("code", c.upper(), "code", m.start(1), m.end(1))
    for m in GEN.finditer(t):
        v = fnum(m.group(1)); u = UMAP.get(m.group(2)) if m.group(2) else None
        if u == "일" and t[max(0, m.start() - 1):m.start()].endswith("월"):
            continue
        add("num", v, u, m.start(), m.end())
    # range '2~3회': the first number inherits the unit of the second
    fixed = []
    for k, v, u, a, b in sorted(out, key=lambda x: x[3]):
        fixed.append([k, v, u, a, b])
    for i in range(len(fixed) - 1):
        x, y = fixed[i], fixed[i + 1]
        if x[0] == "num" and x[2] is None and y[2] is not None and re.fullmatch(r"\s*[~\-–]\s*", t[x[4]:y[3]]):
            x[2] = y[2]
    return [tuple(x) for x in fixed]


def qclass(x):
    k, v, u = x[0], x[1], x[2]
    if k in ("time", "date", "year", "code"):
        return k
    return "q:" + (u or "?")


def same_val(a, b):
    if a[0] == "code" or b[0] == "code":
        return a[0] == b[0] == "code" and a[1] == b[1]
    if a[0] in ("time", "date", "year") or b[0] in ("time", "date", "year"):
        if a[0] != b[0]:
            return False
        va = a[1][1:] if isinstance(a[1], tuple) else (a[1],); vb = b[1][1:] if isinstance(b[1], tuple) else (b[1],)
        return bool(set(va) & set(vb))
    if a[1] is None or b[1] is None or abs(a[1] - b[1]) > 1e-9 * max(1, abs(a[1])):
        return False
    ua, ub = a[2], b[2]
    if ua is None or ub is None or ua == ub:
        return True
    return {ua, ub} <= {"회", "번째"} or {ua, ub} <= {"원"} or {ua, ub} == {"일", "일"}


def compatible_class(a, b):
    """same kind of slot (so a different value there is a conflicting claim)"""
    if a[0] in ("time", "date", "year", "code") or b[0] in ("time", "date", "year", "code"):
        return a[0] == b[0] and a[0] != "code"
    return a[2] is not None and a[2] == b[2]


# ---------------------------------------------------------------- content words
SUFFIX = sorted(["으로부터", "에서부터", "입니다", "이었다", "였습니다", "었습니다", "습니다", "했습니다", "합니다", "됩니다", "이었", "으로는", "에서는",
                 "으로", "에서", "에게", "한테", "까지", "부터", "보다", "처럼", "이며", "이고", "이나", "이라", "라고", "하고", "에는", "에도", "로는",
                 "와", "과", "은", "는", "이", "가", "을", "를", "에", "의", "도", "만", "로", "요", "다", "며", "고", "께", "씩", "들", "한다", "했다",
                 "된다", "하는", "되는", "하며", "하면", "해야", "하여", "해서", "했고", "하기", "하지", "되어", "된", "한", "할", "함", "인", "임"], key=len, reverse=True)
STOP = set("있다 있는 있습니다 있으며 하다 하는 한다 합니다 했다 된다 됩니다 것 수 때 등 및 또는 그 이 저 위해 위한 대한 따라 때문 때문에 경우 "
           "모두 각각 같은 없이 통해 대해 관련 해당 정도 함께 바로 먼저 다시 가장 더 각 중 안 내 날 곳 쪽 분 일 번 개 명 원 "
           "입니다 합니다 이다 아니다 아니요 네 예 그리고 하지만 또 그래서 우리 이번 당시 실제 경우에 대해서".split())


def stem(w):
    w = re.sub(r"[^\w가-힣]", "", w)
    for s in SUFFIX:
        if len(w) > len(s) + 1 and w.endswith(s):
            return w[:-len(s)]
    return w


VERB_END = re.compile(r"(했어야|어야|아야|하는지|는지|었|았|겠|하|되|해|돼|지|기|게|며|면|서|던|아|어)$")
NEG_SET = {"안", "못", "금지", "불가", "말고", "아니", "아니요", "아니오", "아닙니다"}


def is_neg_word(w, s):
    """v2.2: whole negation words only (v2.1 matched the prefix, so '안내데스크' was dropped as a negation word)"""
    return w in NEG_SET or s in NEG_SET or bool(re.match(r"^(않|없(?!이)|아니|아닌|못하|못한)", w))


def forms(s):
    """match forms of a content stem: the stem, and for verb-like stems the root without its ending ('보류했어야' -> '보류')"""
    f = [s]
    r = VERB_END.sub("", s)
    if len(r) >= 2 and r != s:
        f.append(r)
    return f


def content_stems(t, qn, short=False):
    """distinct stems (len >= 2, Hangul or Latin; len 1 allowed for short golds: '흰 띠') of t that are not stopwords, not pure numbers,
    not negation words (polarity is checked separately) and not in the question"""
    out = []
    for w in re.split(r"[\s,.;:!?()\[\]\"'“”‘’·/~\-]+", t):
        if not w or re.search(r"\d", w):
            continue
        s = stem(w)
        if len(s) < (1 if short else 2) or s in STOP or w in STOP or is_neg_word(w, s):
            continue
        if any(f in qn for f in forms(s)):
            continue
        if s not in out:
            out.append(s)
    return out


def split_optional(gt):
    """parenthesised parts of the gold are supplementary ('500건 더 많음(추석 기간 2,900건, ...)', '(45L)', '(내선 3)')"""
    opt = " ".join(re.findall(r"\(([^()]*)\)", gt))
    return re.sub(r"\([^()]*\)", " ", gt), opt


YESNO = re.compile(r"^\s*(아니요|아니오|아뇨|아닙니다|아니다|안 됩니다|안됩니다|안 된다|불가합니다|네|예|됩니다|그렇습니다|가능합니다)[,.\s]")


def yn(t):
    m = YESNO.match(t + " ")
    if not m:
        return None
    return "neg" if re.match(r"(아니|아뇨|안|불가)", m.group(1)) else "pos"


# ---------------------------------------------------------------- grade
def grade(q, gold, ans, ev="", qtype=None):
    qt, gfull, at = norm_text(q), norm_text(gold), norm_text(ans)
    gt, gopt = split_optional(gfull)
    if not re.search(r"[\w가-힣]", gt):
        gt, gopt = gfull, ""
    qn = re.sub(r"\s", "", qt); an = re.sub(r"\s", "", at)
    QQ, GQ, AQ = quantities(qt), quantities(gt), quantities(at)
    GQall = GQ + quantities(gopt)
    gq = []
    for x in GQ:  # gold quantities not given away by the question, distinct
        if any(same_val(x, y) for y in QQ) or any(same_val(x, y) for y in gq):
            continue
        if x[0] == "num" and x[2] is None and x[1] is not None and x[1] < 10 and len(GQ) > 1:
            continue  # bare small numbers inside a longer gold ('7병동' handled as a word) are weak cues
        if V22 and x[0] == "year" and any(y[0] == "date" and 0 <= y[3] - x[4] <= 2 for y in GQ):
            continue  # v2.2: '2028년 8월 31일' is one date element (the shared year must not count as half of it)
        gq.append(x)
    gtx = gt
    for x in sorted(GQ, key=lambda x: -x[3]):
        gtx = gtx[:x[3]] + " " + gtx[x[4]:]
    gw = content_stems(gtx, qn, short=V22 and len(gt) <= 20)
    mq = [x for x in gq if any(same_val(x, y) for y in AQ)]
    mw = [w for w in gw if any(f in an for f in forms(w)) or any(f in an for f in REL_SYN.get(w, ()))]
    tot = W_Q * len(gq) + len(gw)
    score = min(1.0, (W_Q * len(mq) + len(mw)) / min(tot, CAP)) if tot else 0.0
    gy, ay = yn(gfull), yn(at)
    if V22 and gy == "neg" and ay is None and len(at) <= 40 and NEGATIVE.search(at):
        ay = "neg"  # v2.2: '붙지 않습니다.' answers a '아니요, ...' gold
    if gy and ay == gy:  # yes/no question answered with the right polarity: the reason part is supplementary
        score = max(score, THETA)
    # v2.2 relation words: '다음 달 15일', '3일 전', '9월 하순' -- a relation word right next to a gold value is part of the value
    rel_missing = []
    if V22:
        for x in gq:
            near = gt[max(0, x[3] - 8):x[3]] + " " + gt[x[4]:x[4] + 6]
            for r in REL:
                if re.search(rf"(?<![가-힣]){r}(?![가-힣])|{r}(?=날|달|주|해)", near) and not any(f in an for f in (r,) + REL_SYN.get(r, ())):
                    rel_missing.append(r)
    if V21 and gq and len(mq) == len(gq) and not rel_missing and not (V22 and qtype in ("cross", "overview")):  # v2.1 quantity core: every asked value is stated -> surrounding gold words are context
        score = max(score, THETA)
    GQ = GQall
    vetoes = []
    if rel_missing and mq:
        vetoes.append("relation")
    if gy and ay and ay != gy:
        vetoes.append("negation")
    # hedge: a matched gold value sits in a range / alternative with a non-gold value of the same class
    AS = sorted(AQ, key=lambda x: x[3])
    for i in range(len(AS) - 1):
        x, y = AS[i], AS[i + 1]
        if not RANGE_SEP.match(at[x[4]:y[3]]) or not (compatible_class(x, y) or (x[0] == y[0] == "amount")):
            continue
        in_x, in_y = any(same_val(x, g) for g in GQ), any(same_val(y, g) for g in GQ)
        if in_x != in_y and not any(same_val(x, z) or same_val(y, z) for z in QQ):
            vetoes.append("hedge"); break
    # multi: matched gold value plus >= 2 other distinct same-class values that are neither gold nor question values
    for g in mq:
        others = {repr(y[1]) for y in AQ if compatible_class(g, y) and not any(same_val(y, z) for z in GQ + QQ)}
        if len(others) >= 2 and g[0] in ("time", "date") or len(others) >= 3:
            vetoes.append("multi"); break
    # conflict: a gold quantity is missing and the answer states another value of the same class
    for g in gq:
        if g not in mq and any(compatible_class(g, y) and not any(same_val(y, z) for z in GQ + QQ) for y in AQ):
            vetoes.append("conflict"); break
    # negation polarity
    gneg, aneg = bool(NEGATIVE.search(gt)), bool(NEGATIVE.search(at))
    if gneg and not aneg and len(gt) <= 60:
        vetoes.append("negation")
    hard = [v for v in vetoes if v != "conflict" or V21 or len(gq) == 1 and not gw]  # v2.1: a replaced gold value always fails
    pass_ = bool(tot) and score >= THETA - 1e-9 and not hard
    free_text = len(gq) == 0 and len(gw) >= 4
    alt = bool(re.search(r"\(또는|또는|혹은|\(혹은", at))  # word-level alternatives ('독서실(또는 도서실)'): judge decides
    amb = (abs(score - THETA) < BAND) or free_text or (qtype in ("why", "overview")) or bool(hard and score >= THETA) or tot == 0 or (V21 and alt and pass_)
    return dict(score=round(score, 4), pass_=pass_, vetoes=sorted(set(vetoes)), ambiguous=bool(amb), n_q=len(gq), n_w=len(gw),
                matched=[str(x[1]) for x in mq] + mw, missing=[str(x[1]) for x in gq if x not in mq] + [w for w in gw if w not in mw],
                foreign=bool(FOREIGN.search(ans or "")))


def score(answer, gold, qtype=None, question="", evidence=""):
    """Simple API (P6 and later): -> dict(correct: bool, score: 0..1, ambiguous: bool, vetoes, version).
    gold = the reference answer (or the evidence sentence when no reference answer exists); question = the question text (recommended:
    values the question already gives are not credited); ambiguous rows are the ones the optional LLM judge stage should re-check."""
    g = grade(question, gold, answer, evidence, qtype)
    return dict(correct=g["pass_"], score=g["score"], ambiguous=g["ambiguous"], vetoes=g["vetoes"], version=VERSION)


# ---------------------------------------------------------------- validation on the labeled set
GDIR = _paths.xp("~/eag_runs/q4lora/grader")


def conf(rows, key):
    tp = sum(1 for x in rows if x[key] and x["label_bin"]); fp = sum(1 for x in rows if x[key] and not x["label_bin"])
    fn = sum(1 for x in rows if not x[key] and x["label_bin"]); tn = sum(1 for x in rows if not x[key] and not x["label_bin"]); n = tp + fp + fn + tn
    r = lambda a, b: round(a / b, 3) if b else None
    return dict(n=n, acc=r(tp + tn, n), prec=r(tp, tp + fp), rec=r(tp, tp + fn), fpr=r(fp, fp + tn), fnr=r(fn, fn + tp), fp=fp, fn=fn)


def validate(half="all", show=False):
    X = [json.loads(l) for l in open(os.path.join(GDIR, "gval_v1.jsonl"), encoding="utf-8")]
    X = [x for x in X if half == "all" or x["half"] == half]
    for x in X:
        g = grade(x["q"], x["gold"], x["ans"], qtype=x["type"]); x["v2"] = g["pass_"]; x["g"] = g
        x["v1"] = bool(x["v1_kf"] is not None and x["v1_kf"] >= 0.999)
    out = dict(half=half, n=len(X), v2=conf(X, "v2"), v1_where_defined=conf([x for x in X if x["v1_kf"] is not None], "v1"),
               v2_same_rows=conf([x for x in X if x["v1_kf"] is not None], "v2"), ambiguous=sum(x["g"]["ambiguous"] for x in X),
               v2_unambiguous=conf([x for x in X if not x["g"]["ambiguous"]], "v2"),
               by_arm={a: conf([x for x in X if x["arm"] == a], "v2") for a in sorted({x["arm"] for x in X})},
               by_type={t: conf([x for x in X if x["type"] == t], "v2") for t in sorted({x["type"] for x in X})})
    if show:
        for x in X:
            if x["v2"] != bool(x["label_bin"]):
                print(x["gid"], x["arm"], x["type"], "label", x["label"], "v2", x["v2"], x["g"]["score"], x["g"]["vetoes"], "miss", x["g"]["missing"][:6], "| gold:", x["gold"][:60], "| ans:", x["ans"][:80].replace("\n", " "))
    return out, X


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if cmd == "validate":
        half = sys.argv[sys.argv.index("--half") + 1] if "--half" in sys.argv else "all"
        o, _ = validate(half, show="--show" in sys.argv); print(json.dumps(o, ensure_ascii=False, indent=1))
    else:
        import grader_v2_rescore as RS
        RS.main(cmd)
