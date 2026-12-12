"""Grader v2, optional stage 2: evidence-grounded local LLM judge (Qwen4-35B-A3B via the vLLM server of vllm_serve.sh, :8790) for the
rows the deterministic stage marks ambiguous (grader_v2.grade(...)["ambiguous"]), plus every labeled validation row (to measure the judge).
Synthetic org rows only (P4 / P5 res files, gval_v1); no sealed / memwork test / grade rows; nothing leaves the machine.
  python grader_v2_judge.py build            CPU: ~/eag_runs/q4lora/grader/judge/in_judge.jsonl  (gval rows + ambiguous P4/P5 rows)
  python grader_v2_judge.py run --port 8790  GPU server must already be up (judge_after_queue.sh starts / stops it)
  python grader_v2_judge.py score            CPU: judge vs labels (all / A / B / C, by arm), v2+judge combined -> judge/score_judge.json
The verdict is used only where the deterministic stage is ambiguous (v2j in grader_v2_rescore); the judge is itself validated on the
labeled rows before its verdicts are trusted (grader_audit.md)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, concurrent.futures as cf, json, os, re, sys, time, urllib.request

HERE = _paths.ROOT
import grader_v2 as G2

GD = _paths.xp("~/eag_runs/q4lora/grader"); JD = os.path.join(GD, "judge"); Q = _paths.xp("~/eag_runs/q4lora")
PROMPT = """당신은 사내 문서 시험의 채점관입니다. 질문, 모범답, 문서 근거, 학생 답이 주어집니다. 학생 답이 질문이 묻는 핵심을 모범답과 같게 말했는지 판정하세요.
채점 규칙:
1. 숫자·날짜·시각·금액·이름·코드는 값이 같아야 합니다. 표기만 다른 것(5,000원=5천 원, 18:35=오후 6시 35분, 사흘=3일)은 같습니다. 단위나 기준이 다르면(3일과 3영업일, 다음 달 15일과 그 달 15일) 다릅니다.
2. 값을 여러 개 늘어놓거나 범위로 얼버무리면("2~3회", "5만~30만 원", "A 또는 B") 오답입니다. 값 하나로 답했다면 '추정', '일반적으로' 같은 말투는 상관없습니다.
3. 뜻이 같은 바꿔 말하기는 정답입니다. 조사·띄어쓰기·어순·존댓말 차이는 무시합니다.
4. 질문이 묻지 않은, 모범답에 덧붙은 정보(조건, 괄호 속 설명, 배경)는 빠져도 됩니다. 질문이 두 가지 이상을 물으면 모두 맞아야 정답이고, 일부만 맞으면 부분입니다.
5. 학생 답이 모범답과 모순되면(긍정과 부정이 반대, 다른 사람·다른 대상·다른 시점) 오답입니다. 맞는 값이라도 다른 대상에 붙어 있으면 오답입니다.
6. 이유·개요 질문은 모범답의 핵심 이유·핵심 내용을 담았으면 정답, 일부만 담았으면 부분, 일반론이거나 다른 이유면 오답입니다.
7. 답을 거절하거나 모른다고만 하면 오답입니다. 거절한 뒤 값 하나를 추측했고 그 값이 맞으면 정답입니다.
8. 학생 답이 중간에 잘렸으면 이미 말한 부분만으로 판정합니다. 학생 답이 문서 근거와 다르면 모범답과 문서 근거를 따르세요.

질문: {q}
모범답: {gold}
문서 근거: {ev}
학생 답: {ans}

첫 줄에 정답, 부분, 오답 가운데 하나만 쓰세요."""


def snippets():
    """(set, org, q) -> evidence text: the gemini evidence sentence, else the best-matching window of the gold document (same as the labeling view)"""
    import mem_cdist as MC
    import q4_spec as SP
    G = MC.gold_docs(); P = MC.passages(); by_doc = collections.defaultdict(list)
    for p in P:
        by_doc[p["doc"][:-3]].append(p)
    sq = lambda s: MC.nrm(s).replace(" ", ""); bg = lambda s: collections.Counter(s[i:i + 2] for i in range(len(s) - 1))

    def snip(r):
        docs, ev = G.get((r["set"], r["org"], r["q"]), ([], ""))
        if ev:
            return ev
        ps = [p for d in docs for p in by_doc.get(d, [])] or [p for p in P if p["org"] == r["org"]]
        qa = bg(sq(r["q"] + " " + r["a"])); best = max(ps, key=lambda p: sum((bg(sq(p["text"])) & qa).values())); t = best["text"].replace("\n", " ")
        keys = SP.keyfacts(r["a"]) + sorted([w for w in MC.nrm(r["a"]).split() if len(w) >= 2], key=len, reverse=True)
        pos = next((t.find(k) for k in keys if t.find(k) >= 0), -1)
        if pos < 0:
            W = 260; pos = max(range(0, max(1, len(t) - W), 40), key=lambda s: sum((bg(sq(t[s:s + W])) & qa).values())) + 100
        return t[max(0, pos - 130):max(0, pos - 130) + 300]
    return snip


def build(a):
    import mem_cdist as MC
    os.makedirs(JD, exist_ok=True); snip = snippets(); out = []
    for l in open(os.path.join(GD, "gval_v1.jsonl"), encoding="utf-8"):
        x = json.loads(l)
        out.append(dict(key=f"gval|{x['gid']}", q=x["q"], gold=x["gold"], ans=x["ans"], ev=snip(dict(set=x["set"], org=x["org"], q=x["q"], a=x["gold"]))))
    seen = set()
    for src, dirs in (("p4", [os.path.join(Q, "p4", "eval")]), ("p5", [os.path.join(Q, "p5", "eval")])):
        for d in dirs:
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                m = re.match(r"res_(.+)\.json$", f)
                if not m or (src == "p5" and m.group(1) in ("B0g", "L1f")):  # P5 reuses the P4 copies: judged once under p4 keys
                    continue
                rows = json.load(open(os.path.join(d, f), encoding="utf-8"))["rows"]
                for i, x in enumerate(rows):
                    g = G2.grade(x["q"], x["a"], x["ans"], x.get("ev", ""), x.get("type"))
                    if g["ambiguous"]:
                        k = f"{src}|{m.group(1)}|{i}"
                        if k not in seen:
                            seen.add(k); out.append(dict(key=k, q=x["q"], gold=x["a"], ans=x["ans"], ev=snip(x)))
    with open(os.path.join(JD, "in_judge.jsonl"), "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"judge inputs: {len(out)} ({sum(x['key'].startswith('gval') for x in out)} labeled validation rows)")


def run(a):
    url = f"http://127.0.0.1:{a.port}"
    model = json.loads(urllib.request.urlopen(url + "/v1/models", timeout=30).read())["data"][0]["id"]
    X = [json.loads(l) for l in open(os.path.join(JD, "in_judge.jsonl"), encoding="utf-8")]
    fo = os.path.join(JD, "res_judge.jsonl"); done = set()
    if os.path.exists(fo):
        done = {json.loads(l)["key"] for l in open(fo, encoding="utf-8") if l.strip()}
    todo = [x for x in X if x["key"] not in done]; t0 = time.time(); lock = __import__("threading").Lock()

    def one(x):
        body = dict(model=model, messages=[dict(role="user", content=PROMPT.format(q=x["q"], gold=x["gold"], ev=x["ev"][:400], ans=G2.norm_text(x["ans"])[:400]))],
                    max_tokens=6, temperature=0.0, chat_template_kwargs={"enable_thinking": False})
        for att in range(4):
            try:
                req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                txt = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]["content"] or ""
                v = next((w for w in ("정답", "부분", "오답") if w in txt[:12]), None)
                return dict(key=x["key"], verdict=v or "parse_error", raw=txt[:20])
            except Exception as e:
                time.sleep(5 * (att + 1)); err = str(e)[:100]
        return dict(key=x["key"], verdict="error", raw=err)
    with open(fo, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(a.conc) as ex:
        for n, r in enumerate(ex.map(one, todo), 1):
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if n % 500 == 0:
                print(f"{n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(f"judge done: {len(todo)} rows in {time.time() - t0:.0f}s", flush=True)


def score(a):
    J = {}
    for l in open(os.path.join(JD, "res_judge.jsonl"), encoding="utf-8"):
        if l.strip():
            j = json.loads(l); J[j["key"]] = j["verdict"]
    X = [json.loads(l) for l in open(os.path.join(GD, "gval_v1.jsonl"), encoding="utf-8")]
    for x in X:
        g = G2.grade(x["q"], x["gold"], x["ans"], qtype=x["type"]); jv = J.get(f"gval|{x['gid']}")
        x["det"] = g["pass_"]; x["amb"] = g["ambiguous"]; x["judge"] = jv == "정답"; x["judge_ok"] = jv in ("정답", "부분", "오답")
        x["comb"] = x["judge"] if (g["ambiguous"] and x["judge_ok"]) else g["pass_"]
    acc = lambda R, k: round(sum(x[k] == bool(x["label_bin"]) for x in R) / len(R), 3) if R else None
    S = {}
    for h in ("all", "A", "B", "C"):
        R = [x for x in X if h == "all" or x["half"] == h]
        S[h] = dict(n=len(R), det=acc(R, "det"), judge_all_rows=acc(R, "judge"), combined=acc(R, "comb"),
                    judge_on_ambiguous=acc([x for x in R if x["amb"]], "judge"), det_on_ambiguous=acc([x for x in R if x["amb"]], "det"))
    S["by_arm_combined"] = {arm: acc([x for x in X if x["arm"] == arm], "comb") for arm in sorted({x["arm"] for x in X})}
    S["by_type_combined"] = {t: acc([x for x in X if x["type"] == t], "comb") for t in sorted({x["type"] for x in X})}
    S["graded_label_agreement"] = dict(judge_partial_vs_label_half=sum(1 for x in X if J.get(f"gval|{x['gid']}") == "부분" and x["label"] == 0.5),
                                       n_label_half=sum(1 for x in X if x["label"] == 0.5))
    S["verdict_counts"] = dict(collections.Counter(J.values()))
    json.dump(S, open(os.path.join(JD, "score_judge.json"), "w"), ensure_ascii=False, indent=1); print(json.dumps(S, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "run", "score"]); ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--conc", type=int, default=24); a = ap.parse_args()
    dict(build=build, run=run, score=score)[a.cmd](a)
