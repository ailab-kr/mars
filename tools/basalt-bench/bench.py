#!/usr/bin/env python3
"""Feasibility bench for an OpenAI-compatible chat server (Basalt or llama.cpp). Stdlib only.

  bench.py run    --url http://127.0.0.1:18080 --name basalt --model qwen4-basalt --flavor basalt --pid PID --out basalt.json
  bench.py report --results basalt.json [llama.json] --mon mon.csv --out report.md [--notes notes.txt]

Parts: (a) speed: 10 fixed prompts, temperature 0, max_tokens 400, thinking off; TTFT + decode tok/s, single (two passes:
cold, warm) and 4 concurrent; (b) quality smoke: 60 short Korean questions with string/number checks, plus 3 long-context
needle prompts (~16K, ~30K tail, ~30K head); (c) VRAM peak (nvidia-smi polling), host RSS of the server process tree,
minimum MemAvailable.
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

# ----------------------------------------------------------------------------------------------------------------- prompts
SPEED_PROMPTS = [
    ("chat_ko", "주말에 집에서 할 수 있는 취미 다섯 가지를 추천하고 각각 두 문장으로 설명해 주세요."),
    ("chat_en", "Explain to a high-school student why the sky looks blue during the day and red at sunset."),
    ("sum_ko", "다음 글을 세 문장으로 요약하세요.\n\n도시의 작은 도서관은 지난 10년 동안 이용자가 꾸준히 줄었다. 그러나 "
               "작년부터 지역 주민을 위한 저녁 강좌와 어린이 독서 모임을 열면서 방문자가 다시 늘기 시작했다. 도서관은 "
               "오래된 열람실을 공동 작업 공간으로 바꾸고, 전자책 대출 서비스를 도입했다. 주민들은 조용한 공간과 무료 "
               "와이파이를 가장 큰 장점으로 꼽았다. 도서관 측은 내년에 청소년 코딩 교실과 노인 대상 스마트폰 교육을 "
               "추가할 계획이라고 밝혔다. 다만 예산이 한정되어 있어 자원봉사자 모집이 중요한 과제로 남아 있다."),
    ("sum_en", "Summarise the following in three bullet points.\n\nA mid-sized bakery switched from paper order slips to "
               "a tablet-based system. In the first month, order errors fell by about half, but staff complained that "
               "the screens were hard to read near the ovens. The owner added larger fonts and a wall-mounted display. "
               "By the third month, average waiting time at the counter dropped from nine to six minutes, and the "
               "bakery began accepting pre-orders online, which now make up a fifth of weekday sales."),
    ("code_py", "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals, with a short "
                "docstring and three example assertions."),
    ("code_js", "Write a JavaScript function debounce(fn, wait) and explain in two sentences how it works."),
    ("code_ko", "파이썬으로 문자열이 회문(palindrome)인지 검사하는 함수를 작성하고, 공백과 대소문자는 무시하도록 하세요. "
                "간단한 설명도 붙여 주세요."),
    ("json_en", "Return a JSON object (no prose, no code fences) describing three fictional books with fields "
                "title, author, year, genres (array) and rating (0-5)."),
    ("json_ko", "다음 정보를 JSON 객체로만 출력하세요(설명 없이): 이름 김하늘, 나이 29, 도시 부산, 취미 등산과 사진, "
                "보유 기술 파이썬·SQL·엑셀. 키는 영어로 쓰세요."),
    ("reason_en", "A train leaves at 09:40 and the trip takes 2 hours 35 minutes. It then waits 20 minutes and returns "
                  "on a trip that takes 10 minutes longer. At what time does it get back? Show the steps briefly."),
]

# (id, question, check) check: ("any", [substrings]) | ("num", value) | ("yes",) | ("no",)
QUALITY = [
    ("q01", "대한민국의 수도는 어디입니까?", ("any", ["서울"])),
    ("q02", "일본의 수도는 어디입니까?", ("any", ["도쿄", "동경", "tokyo"])),
    ("q03", "프랑스의 수도는 어디입니까?", ("any", ["파리", "paris"])),
    ("q04", "물의 화학식은 무엇입니까?", ("any", ["h2o", "h₂o"])),
    ("q05", "윤년이 아닌 해의 1년은 며칠입니까?", ("num", 365)),
    ("q06", "17 곱하기 23은 얼마입니까?", ("num", 391)),
    ("q07", "144의 양의 제곱근은 얼마입니까?", ("num", 12)),
    ("q08", "2의 10제곱은 얼마입니까?", ("num", 1024)),
    ("q09", "1부터 100까지 모든 자연수의 합은 얼마입니까?", ("num", 5050)),
    ("q10", "훈민정음(한글)을 창제한 조선의 왕은 누구입니까?", ("any", ["세종"])),
    ("q11", "태양계에서 가장 큰 행성은 무엇입니까?", ("any", ["목성", "jupiter"])),
    ("q12", "태양에서 세 번째로 가까운 행성은 무엇입니까?", ("any", ["지구", "earth"])),
    ("q13", "빨강, 초록, 노랑, 파랑 중에서 빛의 삼원색이 아닌 것은 무엇입니까?", ("any", ["노랑", "노란"])),
    ("q14", "삼각형의 세 내각의 합은 몇 도입니까?", ("num", 180)),
    ("q15", "정육각형의 한 내각은 몇 도입니까?", ("num", 120)),
    ("q16", "1시간은 몇 초입니까?", ("num", 3600)),
    ("q17", "대한민국의 나라꽃(국화)은 무엇입니까?", ("any", ["무궁화"])),
    ("q18", "지구에서 가장 넓은 대양은 무엇입니까?", ("any", ["태평양"])),
    ("q19", "제주도에 있는, 남한에서 가장 높은 산의 이름은 무엇입니까?", ("any", ["한라산"])),
    ("q20", "철의 원소 기호는 무엇입니까?", ("any", ["fe"])),
    ("q21", "금의 원소 기호는 무엇입니까?", ("any", ["au"])),
    ("q22", "소금(식염)의 주성분인 화합물의 이름은 무엇입니까?", ("any", ["염화나트륨", "nacl"])),
    ("q23", "사과 12개를 4명이 똑같이 나누면 한 사람이 몇 개를 받습니까?", ("num", 3)),
    ("q24", "어떤 수에 7을 더했더니 20이 되었습니다. 그 수는 무엇입니까?", ("num", 13)),
    ("q25", "시속 60km로 2시간 30분 동안 달리면 몇 km를 갑니까?", ("num", 150)),
    ("q26", "8000원짜리 물건을 25% 할인하면 가격은 얼마입니까?", ("num", 6000)),
    ("q27", "철수는 영희보다 나이가 많고, 영희는 민수보다 나이가 많습니다. 세 사람 중 가장 어린 사람은 누구입니까?",
     ("any", ["민수"])),
    ("q28", "오늘이 월요일이라면 10일 뒤는 무슨 요일입니까?", ("any", ["목요일"])),
    ("q29", "2024년은 윤년입니까? 예 또는 아니오로 답하세요.", ("yes",)),
    ("q30", "12와 18의 최대공약수는 얼마입니까?", ("num", 6)),
    ("q31", "12와 18의 최소공배수는 얼마입니까?", ("num", 36)),
    ("q32", "7은 소수입니까? 예 또는 아니오로 답하세요.", ("yes",)),
    ("q33", "15는 소수입니까? 예 또는 아니오로 답하세요.", ("no",)),
    ("q34", "영어 단어 apple은 한국어로 무엇입니까?", ("any", ["사과"])),
    ("q35", "영어 표현 Thank you를 한국어로 옮기면 무엇입니까?", ("any", ["감사", "고마", "고맙"])),
    ("q36", "1기압에서 물이 끓는 온도는 섭씨 몇 도입니까?", ("num", 100)),
    ("q37", "1기압에서 물이 어는 온도는 섭씨 몇 도입니까?", ("num", 0)),
    ("q38", "건강한 사람의 정상 체온은 대략 섭씨 몇 도입니까?", ("any", ["36", "37"])),
    ("q39", "컴퓨터에서 1바이트는 몇 비트입니까?", ("num", 8)),
    ("q40", "1킬로미터는 몇 미터입니까?", ("num", 1000)),
    ("q41", "물건을 셀 때 한 다스는 몇 개입니까?", ("num", 12)),
    ("q42", "대한민국의 광복절은 몇 월 며칠입니까?", ("any", ["8월15일"])),
    ("q43", "대한민국의 한글날은 몇 월 며칠입니까?", ("any", ["10월9일"])),
    ("q44", "직각삼각형에서 직각을 낀 두 변의 길이가 3과 4일 때 빗변의 길이는 얼마입니까?", ("num", 5)),
    ("q45", "원주율을 소수 둘째 자리까지 쓰면 얼마입니까?", ("num", 3.14)),
    ("q46", "한글 자음 순서에서 ㄱ, ㄴ, ㄷ 다음에 오는 자음은 무엇입니까?", ("any", ["ㄹ", "리을"])),
    ("q47", "수열 2, 4, 8, 16 다음에 오는 수는 무엇입니까?", ("num", 32)),
    ("q48", "수열 1, 1, 2, 3, 5, 8 다음에 오는 수는 무엇입니까?", ("num", 13)),
    ("q49", "식물이 광합성을 할 때 공기에서 흡수하는 기체는 무엇입니까?", ("any", ["이산화탄소", "co2"])),
    ("q50", "식물이 광합성을 할 때 내보내는 기체는 무엇입니까?", ("any", ["산소", "o2"])),
    ("q51", "지구가 태양 주위를 한 바퀴 도는 데 걸리는 시간은 대략 얼마입니까?", ("any", ["1년", "일년", "한해", "365"])),
    ("q52", "미국의 화폐 단위는 무엇입니까?", ("any", ["달러", "dollar"])),
    ("q53", "면적이 세계에서 가장 넓은 나라는 어디입니까?", ("any", ["러시아", "russia"])),
    ("q54", "셰익스피어의 비극 가운데 덴마크 왕자가 주인공인 작품의 제목은 무엇입니까?", ("any", ["햄릿", "hamlet"])),
    ("q55", "상대성 이론으로 유명한 물리학자는 누구입니까?", ("any", ["아인슈타인", "einstein"])),
    ("q56", "영어 단어 banana에 알파벳 a는 몇 번 나옵니까?", ("num", 3)),
    ("q57", "4, 9, 12, 20 가운데 홀수는 무엇입니까?", ("num", 9)),
    ("q58", "1000에서 1을 빼면 얼마입니까?", ("num", 999)),
    ("q59", "3시간 45분은 모두 몇 분입니까?", ("num", 225)),
    ("q60", "상자에 빨간 공 3개와 파란 공 5개가 있습니다. 공은 모두 몇 개입니까?", ("num", 8)),
]

LONG_TESTS = [  # (id, target prompt tokens, fact position 0..1, code)
    ("long16k_mid", 16000, 0.50, "MX-4417-ORCHID"),
    ("long30k_tail", 30000, 0.97, "QV-8203-LANTERN"),
    ("long30k_head", 30000, 0.05, "RB-5561-HARBOR"),
]

THINK_FIELDS = {
    "basalt": {"enable_thinking": False},
    "llama": {"chat_template_kwargs": {"enable_thinking": False}},
}

# ----------------------------------------------------------------------------------------------------------------- http
class Client:
    def __init__(self, url, model, flavor):
        self.url, self.model, self.flavor = url.rstrip("/"), model, flavor
        self.think = dict(THINK_FIELDS.get(flavor, {}))
        self.think_dropped = False

    def body(self, messages, max_tokens, stream):
        b = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_p": 1.0,
             "seed": 0, "stream": stream}
        if stream:
            b["stream_options"] = {"include_usage": True}
        b.update(self.think)
        return b

    def post(self, path, body, timeout):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

    def chat_stream(self, messages, max_tokens, timeout=600):
        """One streamed request: dict with ttft, decode_tps, tokens, text, reasoning, timings, error."""
        t0 = time.perf_counter()
        out = {"t_start": time.time(), "text": "", "reasoning": "", "tokens": None, "ttft": None, "decode_tps": None,
               "timings": None, "error": None, "finish": None, "chunks": 0}
        t_first = t_last = None
        try:
            resp = self.post("/v1/chat/completions", self.body(messages, max_tokens, True), timeout)
            with resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        ev = json.loads(data)
                    except ValueError:
                        continue
                    if ev.get("usage"):
                        out["tokens"] = ev["usage"].get("completion_tokens")
                        out["prompt_tokens"] = ev["usage"].get("prompt_tokens")
                    if ev.get("timings"):
                        out["timings"] = ev["timings"]
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        piece = (d.get("content") or "")
                        rpiece = (d.get("reasoning_content") or d.get("reasoning") or "")
                        if piece or rpiece:
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            t_last = now
                            out["chunks"] += 1
                            out["text"] += piece
                            out["reasoning"] += rpiece
                        if ch.get("finish_reason"):
                            out["finish"] = ch["finish_reason"]
        except urllib.error.HTTPError as e:
            out["error"] = f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {e}"
        t_end = time.perf_counter()
        out["wall"] = t_end - t0
        out["t_end"] = time.time()
        if t_first is not None:
            out["ttft"] = t_first - t0
            n = out["tokens"] if out["tokens"] else out["chunks"]
            out["tokens_counted"] = n
            if n and n > 1 and t_last > t_first:
                out["decode_tps"] = (n - 1) / (t_last - t_first)
        out["thinking_leak"] = bool(out["reasoning"]) or "<think>" in out["text"]
        return out

    def tokenize(self, text):
        try:
            with self.post("/tokenize", {"content": text}, 300) as r:
                return len(json.load(r)["tokens"])
        except Exception:  # noqa: BLE001
            return None

    def preflight(self):
        """A tiny request; if the thinking-off field is refused (400), drop it and note it."""
        r = self.chat_stream([{"role": "user", "content": "Reply with the word ready."}], 16, 600)
        if r["error"] and r["error"].startswith("HTTP 400") and self.think:
            self.think, self.think_dropped = {}, True
            r = self.chat_stream([{"role": "user", "content": "Reply with the word ready."}], 16, 600)
        return r


# ----------------------------------------------------------------------------------------------------------------- monitor
def _rss_tree_kib(root):
    if not root:
        return None
    kids = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as f:
                s = f.read()
            ppid = int(s[s.rindex(")") + 2:].split()[1])
            kids.setdefault(ppid, []).append(int(p))
        except (OSError, ValueError):
            pass
    total, todo = 0, [root]
    while todo:
        pid = todo.pop()
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
        except OSError:
            pass
        todo += kids.get(pid, [])
    return total


def _mem_available_mib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return None


class Monitor(threading.Thread):
    def __init__(self, pid, period=1.0):
        super().__init__(daemon=True)
        self.pid, self.period, self.stop_ev = pid, period, threading.Event()
        self.phase = "idle"
        self.peaks = {}  # phase -> dict
        self.lock = threading.Lock()

    def set_phase(self, name):
        with self.lock:
            self.phase = name

    def run(self):
        while not self.stop_ev.is_set():
            gpus = {}
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout
                for line in o.strip().splitlines():
                    i, u = [x.strip() for x in line.split(",")]
                    gpus[int(i)] = int(u)
            except Exception:  # noqa: BLE001
                pass
            rss = _rss_tree_kib(self.pid)
            avail = _mem_available_mib()
            with self.lock:
                for ph in (self.phase, "all"):
                    p = self.peaks.setdefault(ph, {"gpu_peak_mib": {}, "rss_peak_mib": 0, "memavail_min_mib": None})
                    for i, u in gpus.items():
                        p["gpu_peak_mib"][str(i)] = max(p["gpu_peak_mib"].get(str(i), 0), u)
                    if rss:
                        p["rss_peak_mib"] = max(p["rss_peak_mib"], rss // 1024)
                    if avail is not None:
                        m = p["memavail_min_mib"]
                        p["memavail_min_mib"] = avail if m is None else min(m, avail)
            self.stop_ev.wait(self.period)


# ----------------------------------------------------------------------------------------------------------------- checks
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def norm(s):
    return re.sub(r"[\s,]", "", s.lower())


def check(answer, spec):
    a = norm(answer)
    kind = spec[0]
    if kind == "any":
        return any(norm(x) in a for x in spec[1])
    if kind == "num":
        vals = []
        for m in NUM_RE.findall(answer.replace(",", "")):
            try:
                vals.append(float(m))
            except ValueError:
                pass
        return any(abs(v - float(spec[1])) < 1e-9 for v in vals)
    if kind == "yes":
        return ("예" in a or "네" in a or "yes" in a) and "아니" not in a and "no" not in a
    if kind == "no":
        return "아니" in a or a.startswith("no")
    return False


# ----------------------------------------------------------------------------------------------------------------- long ctx
WORDS = dict(
    adj=["quiet", "northern", "old", "busy", "narrow", "green", "distant", "small", "wide", "golden", "foggy", "eastern"],
    noun=["market", "mill", "bridge", "harbour", "library", "orchard", "workshop", "station", "garden", "school", "inn"],
    place=["Aldenford", "Brisk Hollow", "Carrow", "Dunmere", "Elstow", "Fennick", "Galloway Reach", "Hartwell",
           "Ivybrook", "Juniper Vale", "Kestow", "Lowmarsh"],
    verb=["traded", "repaired", "stored", "counted", "carried", "painted", "sold", "measured", "collected", "shipped"],
    thing=["barrels of apples", "bolts of linen", "copper kettles", "sacks of grain", "wooden chairs", "lamp wicks",
           "bundles of reeds", "jars of honey", "iron nails", "wool blankets"],
    person=["the miller", "a young clerk", "the ferryman", "two carpenters", "the schoolteacher", "an old weaver",
            "the innkeeper", "a travelling tinker"],
)


def filler_sentence(rng):
    w = {k: rng.choice(v) for k, v in WORDS.items()}
    y = rng.randint(1601, 1899)
    n = rng.randint(3, 480)
    forms = [
        f"In {y}, {w['person']} of {w['place']} {w['verb']} {n} {w['thing']} near the {w['adj']} {w['noun']}.",
        f"The {w['adj']} {w['noun']} in {w['place']} was rebuilt in {y} after {w['person']} {w['verb']} {n} {w['thing']}.",
        f"Records from {w['place']} say that in {y} the {w['noun']} held {n} {w['thing']} for the winter.",
        f"Visitors to {w['place']} often remembered the {w['adj']} {w['noun']}, where {w['person']} once {w['verb']} {w['thing']}.",
    ]
    return rng.choice(forms)


def build_long(client, target_tokens, pos, code, seed):
    rng = random.Random(seed)
    probe = [filler_sentence(rng) for _ in range(300)]
    ntok = client.tokenize(" ".join(probe))
    # tokens per sentence; without /tokenize assume a pessimistic 3 characters a token
    per = (ntok / 300.0) if ntok else (len(" ".join(probe)) / 300.0 / 3.0)
    q = ("\n\nQuestion: According to the text above, what is the access code for the copper archive room? "
         "Answer with the code only.")
    fact = f"Important notice: the access code for the copper archive room is {code}. Keep this code safe."
    budget = target_tokens - 80
    n_sent = int(budget / per)
    rng = random.Random(seed)
    sents = [filler_sentence(rng) for _ in range(n_sent)]
    k = min(max(int(n_sent * pos), 0), n_sent)
    text = " ".join(sents[:k] + [fact] + sents[k:]) + q
    real = client.tokenize(text)
    # trim if the estimate overshot (keep the fact's relative place)
    for _ in range(6):
        if real is None or real <= target_tokens:
            break
        over = real - target_tokens
        drop = int(over / per) + 5
        sents = sents[:max(len(sents) - drop, 10)]
        k = min(max(int(len(sents) * pos), 0), len(sents))
        text = " ".join(sents[:k] + [fact] + sents[k:]) + q
        real = client.tokenize(text)
    return text, real, (per, ntok)


# ----------------------------------------------------------------------------------------------------------------- run
def summarize(rows):
    ttft = [r["ttft"] for r in rows if r.get("ttft") is not None]
    tps = [r["decode_tps"] for r in rows if r.get("decode_tps")]
    toks = [r.get("tokens_counted") or 0 for r in rows]
    return {
        "n": len(rows), "errors": sum(1 for r in rows if r.get("error")),
        "ttft_median_s": statistics.median(ttft) if ttft else None,
        "ttft_max_s": max(ttft) if ttft else None,
        "decode_tps_median": statistics.median(tps) if tps else None,
        "decode_tps_min": min(tps) if tps else None,
        "tokens_total": sum(toks),
        "thinking_leaks": sum(1 for r in rows if r.get("thinking_leak")),
    }


def slim(r, keep_text=400):
    d = {k: v for k, v in r.items() if k not in ("text", "reasoning")}
    d["text"] = r.get("text", "")[:keep_text]
    d["reasoning_chars"] = len(r.get("reasoning", ""))
    return d


def cmd_run(a):
    c = Client(a.url, a.model, a.flavor)
    mon = Monitor(a.pid)
    mon.start()
    res = {"name": a.name, "url": a.url, "model": a.model, "flavor": a.flavor, "started": time.strftime("%F %T"),
           "notes": a.note or ""}

    def save():
        with mon.lock:
            res["mem"] = json.loads(json.dumps(mon.peaks))
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        os.replace(tmp, a.out)

    log = lambda *x: print(time.strftime("%T"), a.name, *x, flush=True)  # noqa: E731
    try:
        mon.set_phase("preflight")
        pf = c.preflight()
        res["preflight"] = slim(pf)
        res["think_fields"] = c.think
        res["think_fields_dropped"] = c.think_dropped
        log("preflight", pf.get("error") or repr(pf["text"][:60]), "think_dropped" if c.think_dropped else "")
        if pf.get("error"):
            res["fatal"] = "preflight failed: " + pf["error"]
            return
        save()

        # (a) speed, single, two passes (cold then warm)
        for pas in (1, 2):
            mon.set_phase(f"speed_single_p{pas}")
            rows = []
            for pid_, p in SPEED_PROMPTS:
                r = c.chat_stream([{"role": "user", "content": p}], a.max_tokens, 600)
                r["id"] = pid_
                rows.append(r)
                log(f"single p{pas} {pid_} ttft={r['ttft'] and round(r['ttft'], 2)} tps={r['decode_tps'] and round(r['decode_tps'], 1)} "
                    f"n={r.get('tokens_counted')} {r['error'] or ''}")
            res[f"speed_single_p{pas}"] = {"summary": summarize(rows), "rows": [slim(r, 200) for r in rows]}
            save()

        # (a) speed, 4 concurrent: the 10 prompts through a pool of 4
        mon.set_phase("speed_c4")
        t0 = time.time()
        with cf.ThreadPoolExecutor(4) as ex:
            futs = [ex.submit(c.chat_stream, [{"role": "user", "content": p}], a.max_tokens, 900) for _, p in SPEED_PROMPTS]
            rows = [f.result() for f in futs]
        wall = time.time() - t0
        for (pid_, _), r in zip(SPEED_PROMPTS, rows):
            r["id"] = pid_
        s = summarize(rows)
        s["wall_s"] = wall
        s["aggregate_tps"] = s["tokens_total"] / wall if wall > 0 else None
        res["speed_c4"] = {"summary": s, "rows": [slim(r, 200) for r in rows]}
        log(f"c4 aggregate {s['aggregate_tps'] and round(s['aggregate_tps'], 1)} tok/s, per-req median {s['decode_tps_median']}")
        # identity check: same greedy text alone vs batched (Basalt documents last-bit differences with spilled experts)
        warm = {r["id"]: r for r in res["speed_single_p2"]["rows"]}
        res["speed_c4"]["same_prefix_as_single"] = sum(
            1 for r in rows if warm.get(r["id"]) and r.get("text", "")[:200] == warm[r["id"]]["text"][:200])
        save()

        # (b) quality smoke
        mon.set_phase("quality")
        q_rows, ok = [], 0
        for qid, q, spec in QUALITY:
            r = c.chat_stream([{"role": "user", "content": q + "\n답만 짧게 한 줄로 쓰세요."}], a.q_max_tokens, 600)
            passed = (not r["error"]) and check(r["text"], spec)
            ok += passed
            q_rows.append({"id": qid, "q": q, "expect": list(spec[1:]) if len(spec) > 1 else spec[0], "pass": passed,
                           "answer": r["text"][:200], "error": r["error"], "thinking_leak": r["thinking_leak"],
                           "ttft": r["ttft"], "tokens": r.get("tokens_counted")})
        res["quality"] = {"pass": ok, "n": len(QUALITY), "rows": q_rows}
        log(f"quality {ok}/{len(QUALITY)}")
        save()

        # (b) long context needles
        if not a.skip_long:
            mon.set_phase("long")
            l_rows = []
            for i, (lid, target, pos, code) in enumerate(LONG_TESTS):
                target = min(target, a.max_context - 200)
                text, real, cal = build_long(c, target, pos, code, 1000 + i)
                r = c.chat_stream([{"role": "user", "content": text}], 48, 1800)
                passed = (not r["error"]) and norm(code) in norm(r["text"])
                l_rows.append({"id": lid, "target_tokens": target, "prompt_tokens_tokenize": real,
                               "prompt_tokens_usage": r.get("prompt_tokens"), "fact_pos": pos, "pass": passed,
                               "answer": r["text"][:200], "error": r["error"], "ttft_s": r["ttft"],
                               "prefill_tps_est": (real / r["ttft"]) if (real and r["ttft"]) else None,
                               "timings": r.get("timings"), "chars_per_cal": cal})
                log(f"long {lid} tokens={real} pass={passed} ttft={r['ttft'] and round(r['ttft'], 1)} {r['error'] or ''}")
                save()
            res["long"] = l_rows
    except Exception as e:  # noqa: BLE001
        res["fatal"] = f"{type(e).__name__}: {e}"
        log("fatal", res["fatal"])
    finally:
        mon.set_phase("end")
        time.sleep(1.5)
        mon.stop_ev.set()
        res["finished"] = time.strftime("%F %T")
        save()
        log("saved", a.out)


# ----------------------------------------------------------------------------------------------------------------- report
def fmt(v, d=1, unit=""):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{d}f}{unit}"
    return f"{v}{unit}"


def mon_peaks(path):
    """mon.csv from the launcher: ts,phase,gpu0,gpu1,memavail_mib -> per phase peak gpu0/gpu1, min memavail."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 5 or p[0] == "ts":
                continue
            try:
                g0, g1, av = int(p[2]), int(p[3]), int(p[4])
            except ValueError:
                continue
            d = out.setdefault(p[1], {"gpu0": 0, "gpu1": 0, "avail_min": 10 ** 9})
            d["gpu0"], d["gpu1"], d["avail_min"] = max(d["gpu0"], g0), max(d["gpu1"], g1), min(d["avail_min"], av)
    return out


def cmd_report(a):
    rs = []
    for p in a.results:
        try:
            with open(p) as f:
                rs.append(json.load(f))
        except (OSError, ValueError) as e:
            rs.append({"name": os.path.basename(p), "fatal": f"no result ({e})"})
    mp = mon_peaks(a.mon)
    L = [f"# Basalt v0.7.3 vs llama.cpp feasibility bench — Qwen4-35B-A3B on PC2", "",
         f"Generated {time.strftime('%F %T')}. GPU 0 only (RTX 5070 Ti 16 GB), temperature 0, thinking off, "
         f"max_tokens {a.max_tokens} for speed prompts.", ""]
    if a.notes and os.path.exists(a.notes):
        L += ["## Run notes", "", "```", open(a.notes).read().strip()[-4000:], "```", ""]

    def g(r, *path):
        for k in path:
            if not isinstance(r, dict) or k not in r:
                return None
            r = r[k]
        return r

    cols = [r.get("name", "?") for r in rs]
    rows = [
        ("Fatal / skipped", lambda r: r.get("fatal") or ""),
        ("Thinking-off field", lambda r: ("dropped (400)" if r.get("think_fields_dropped") else json.dumps(r.get("think_fields")))),
        ("TTFT median, single warm (s)", lambda r: fmt(g(r, "speed_single_p2", "summary", "ttft_median_s"), 3)),
        ("Decode tok/s median, single cold (pass 1)", lambda r: fmt(g(r, "speed_single_p1", "summary", "decode_tps_median"))),
        ("Decode tok/s median, single warm (pass 2)", lambda r: fmt(g(r, "speed_single_p2", "summary", "decode_tps_median"))),
        ("Decode tok/s min, single warm", lambda r: fmt(g(r, "speed_single_p2", "summary", "decode_tps_min"))),
        ("C=4 aggregate tok/s (10 req)", lambda r: fmt(g(r, "speed_c4", "summary", "aggregate_tps"))),
        ("C=4 per-request decode tok/s median", lambda r: fmt(g(r, "speed_c4", "summary", "decode_tps_median"))),
        ("C=4 TTFT median / max (s)", lambda r: f"{fmt(g(r, 'speed_c4', 'summary', 'ttft_median_s'), 2)} / {fmt(g(r, 'speed_c4', 'summary', 'ttft_max_s'), 2)}"),
        ("C=4 texts equal to single (first 200 chars)", lambda r: f"{fmt(g(r, 'speed_c4', 'same_prefix_as_single'))}/10"),
        ("Request errors (speed)", lambda r: str(sum((g(r, k, "summary", "errors") or 0) for k in ("speed_single_p1", "speed_single_p2", "speed_c4")))),
        ("Thinking leaks (speed)", lambda r: str(sum((g(r, k, "summary", "thinking_leaks") or 0) for k in ("speed_single_p1", "speed_single_p2", "speed_c4")))),
        ("Quality smoke (60 Korean)", lambda r: f"{fmt(g(r, 'quality', 'pass'))}/{fmt(g(r, 'quality', 'n'))}"),
    ]
    for i, (lid, *_rest) in enumerate(LONG_TESTS):
        rows.append((f"Long: {lid}", lambda r, i=i: (lambda x: "-" if not x else
                    f"{'PASS' if x['pass'] else 'FAIL'} ({fmt(x.get('prompt_tokens_tokenize'))} tok, TTFT {fmt(x.get('ttft_s'), 1)} s, ~{fmt(x.get('prefill_tps_est'), 0)} tok/s)")(
                    (r.get("long") or [None] * 3)[i] if len(r.get("long") or []) > i else None)))
    rows += [
        ("GPU0 peak MiB during bench", lambda r: fmt(g(r, "mem", "all", "gpu_peak_mib", "0"))),
        ("GPU1 peak MiB during bench", lambda r: fmt(g(r, "mem", "all", "gpu_peak_mib", "1"))),
        ("Server tree RSS peak MiB", lambda r: fmt(g(r, "mem", "all", "rss_peak_mib"))),
        ("MemAvailable min MiB", lambda r: fmt(g(r, "mem", "all", "memavail_min_mib"))),
    ]
    L += ["## Side by side", "", "| Metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for label, fn in rows:
        vals = []
        for r in rs:
            try:
                vals.append(str(fn(r)).replace("|", "/"))
            except Exception:  # noqa: BLE001
                vals.append("-")
        L.append(f"| {label} | " + " | ".join(vals) + " |")
    L.append("")
    if mp:
        L += ["## Launcher monitor (incl. load and probe phases)", "", "| Phase | GPU0 peak MiB | GPU1 peak MiB | MemAvailable min MiB |",
              "|---|---|---|---|"]
        for ph, d in mp.items():
            L.append(f"| {ph} | {d['gpu0']} | {d['gpu1']} | {d['avail_min']} |")
        L.append("")
    for r in rs:
        fails = [x for x in g(r, "quality", "rows") or [] if not x["pass"]]
        if fails:
            L += [f"## {r.get('name')}: quality misses ({len(fails)})", ""]
            for x in fails:
                ans = (x.get("error") or x.get("answer") or "").replace("\n", " ")[:160]
                L.append(f"- {x['id']} {x['q']} expect {x['expect']} -> {ans}")
            L.append("")
    L += ["## Notes", "",
          "- Decode tok/s = (completion tokens - 1) / (last token time - first token time) on the stream; TTFT includes prompt read.",
          "- Prefill tok/s for long prompts is estimated as prompt tokens / TTFT.",
          "- Quality smoke is a sanity check (string/number match), not a benchmark; misses are listed above for manual review.",
          "- Basalt docs: with experts split between VRAM and RAM, batched greedy text can differ from solo in the last bits.",
          ""]
    with open(a.out, "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--flavor", choices=["basalt", "llama"], required=True)
    r.add_argument("--pid", type=int, default=0)
    r.add_argument("--out", required=True)
    r.add_argument("--max-tokens", type=int, default=400)
    r.add_argument("--q-max-tokens", type=int, default=128)
    r.add_argument("--max-context", type=int, default=32768)
    r.add_argument("--skip-long", action="store_true")
    r.add_argument("--note", default="")
    p = sub.add_parser("report")
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--mon", default="")
    p.add_argument("--notes", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()
    (cmd_run if a.cmd == "run" else cmd_report)(a)


if __name__ == "__main__":
    main()
