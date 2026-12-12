"""Content cards for `mem_map.py eval --search ... --ask-user llm --ask-policy new|both`: a one-line Korean description (what it is
about, <= 40 characters, no numbers, no titles) of every passage, every document (made from its passage cards) and every document
group (made from its documents' cards).  The clarifying questions of the new asking policy show these cards as options instead of
titles / frequent title words, so that a user who only half-remembers the content can recognise the right option.

Claude haiku through the CLI (ask_user.call, backend claude only: the real corpus never goes to agy), batched, cached in
realdoc/memwork/cards_<corpus>.json:  {"_meta": {...}, "passage": {chunk id: card}, "doc": {doc: card}, "group": {"doc|doc|...": card}}.
A group card is keyed by its sorted member documents, so another map's grouping gets its own cards.  Reruns are free.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import concurrent.futures as cf, json, os, re, time

import ask_user

PVC = "c1"  # card prompt version (a different version in the file -> the cards are made again)
PVD = "d2"  # document / group card prompt version (d2: the title is given, the card names the document's kind; d1 had only the passage cards)
SYSC = ("당신은 문서 검색 도우미의 '내용 카드' 작성자입니다. 주어진 각 항목이 무엇에 관한 내용인지 한국어 한 줄로 씁니다.\n"
        "규칙:\n"
        "- 40자 이내의 명사구 하나. 주제와 다루는 점을 일반적인 말로 (예: '요양 현장의 인력 부족과 처우 문제').\n"
        "- 숫자, 날짜, 금액, 코드, 문서 제목, 파일 이름, 기관·회사의 고유한 이름은 쓰지 마세요.\n"
        "- 영어로 된 글도 한국어로 씁니다.\n"
        "- 같은 목록 안의 항목끼리는 서로 구별되게 쓰세요.\n"
        "- 출력은 JSON 배열 하나만: [{\"id\": <id>, \"card\": \"...\"}]. 다른 글은 쓰지 마세요.")
ASK = dict(passage="다음 각 글(문서의 한 단락)이 무엇에 관한 내용인지 카드를 쓰세요.",
           doc="다음 각 문서는 제목과 그 안 단락들의 내용 카드 목록으로 주어집니다. 문서 전체가 무엇에 관한지 카드를 쓰세요. "
               "문서의 종류(회의록, 절차서, 규정, 안내문, 보고서, 질의응답, 메모, 논문 정리 등)를 알 수 있으면 '종류: 주제' 꼴로 쓰고, "
               "제목을 그대로 옮기거나 고유한 이름을 쓰지는 마세요.",
           group="다음 각 묶음은 그 안 문서들의 내용 카드 목록으로 주어집니다. 묶음 전체가 어떤 분야·주제의 자료인지 카드를 쓰세요.",
           para="다음 각 항목은 어떤 자료의 내용 카드입니다. 같은 내용을 가리키되 다른 낱말과 다른 어순으로 바꿔 쓴 카드를 쓰세요. "
                "원래 카드의 핵심 명사는 가능한 한 동의어나 풀어 쓴 말로 바꾸고, 원래 카드의 어구를 그대로 옮기지 마세요.")


def paraphrase(path, cards, model="", batch=20, par=4):
    """mem_map.py --unitprobe: one held-out paraphrase per content card (Claude haiku, never another backend), cached in `path`
    ({"_meta", "para": {key: paraphrase}, "src": {key: the card it was made from}}; a changed card is paraphrased again).
    cards: {key: card} -> {key: paraphrase}"""
    model = model or ask_user.MODELS["claude"]
    C = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if C.get("_meta", {}).get("pv") != "p1" or C.get("_meta", {}).get("model") != model:
        C = dict(_meta=dict(pv="p1", model=model, calls=0, cost_usd=0.0, failed=0), para={}, src={})
    for k, v in cards.items():
        if C["src"].get(k) != v:
            C["para"].pop(k, None); C["src"][k] = v
    save = lambda: (json.dump(C, open(path + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=0), os.replace(path + ".tmp", path))
    todo = [(k, dict(카드=v)) for k, v in cards.items() if k not in C["para"]]
    _run(C, model, "para", todo, batch, par, save, lambda k, x: x["카드"])  # failed three times: the card itself (counted in _meta.failed)
    return {k: C["para"][k] for k in cards}


def clean(s, n=40):
    s = re.sub(r"\s+", " ", str(s)).strip().strip("\"'“”‘’ ").strip()
    s = " ".join(t for t in s.split() if not re.search(r"\d", t))  # never numbers
    return s[:n].strip()


def _one(model, kind, items):
    prompt = ASK[kind] + "\n" + json.dumps([dict(id=k, **x) for k, (_, x) in enumerate(items)], ensure_ascii=False, indent=0)
    txt, cost = ask_user.call("claude", model, prompt, SYSC)
    m = re.search(r"\[.*\]", txt, re.S); got = {}
    for x in json.loads(m.group(0)) if m else []:
        try:
            c = clean(x["card"])
            if c:
                got[int(x["id"])] = c
        except Exception:
            pass
    return got, cost


def _run(C, model, kind, todo, batch, par, save, fallback):
    """todo: [(key, payload dict)] -> C[kind][key] = card"""
    M = C["_meta"]; t0 = time.time(); n0 = len(todo)
    for rnd in range(3):
        if not todo:
            break
        B = [todo[k:k + batch] for k in range(0, len(todo), batch)]; left = []
        with cf.ThreadPoolExecutor(par) as ex:
            futs = {ex.submit(_one, model, kind, b): b for b in B}
            for fu in cf.as_completed(futs):
                b = futs[fu]
                try:
                    got, cost = fu.result()
                except Exception as e:
                    print(f"cards: {kind} call failed ({type(e).__name__}: {str(e)[:200]})", flush=True); left += b; continue
                M["calls"] += 1; M["cost_usd"] = round(M["cost_usd"] + (cost or 0.0), 6)
                for k, (key, _) in enumerate(b):
                    if k in got:
                        C[kind][key] = got[k]
                    else:
                        left.append(b[k])
        save(); todo = left
    for key, x in todo:  # skipped three times: a plain stand-in
        C[kind][key] = fallback(key, x); M["failed"] += 1
    save()
    if n0:
        print(f"cards ({model}): {n0} {kind} cards {time.time() - t0:.0f}s | total so far {M['calls']} calls, ${M['cost_usd']:.4f}, failed {M['failed']}", flush=True)


def ensure(path, CH, ids, DOC, groups, model="", batch=20, par=4):
    """CH: chunk id -> dict(head, text); ids: the map's passages; DOC: chunk -> doc; groups: group id -> [docs].
    -> dict(passage={chunk: card}, doc={doc: card}, group={group id: card})"""
    model = model or ask_user.MODELS["claude"]
    C = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if C.get("_meta", {}).get("pv") != PVC or C.get("_meta", {}).get("model") != model:
        C = dict(_meta=dict(pv=PVC, pvd=PVD, model=model, calls=0, cost_usd=0.0, failed=0), passage={}, doc={}, group={})
    if C["_meta"].get("pvd") != PVD:  # another document-card prompt: the document and group cards are made again, the passage cards stay
        C["_meta"]["pvd"] = PVD; C["doc"] = {}; C["group"] = {}
    save = lambda: (json.dump(C, open(path + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=0), os.replace(path + ".tmp", path))
    byd = {}
    for c in ids:
        byd.setdefault(DOC[c], []).append(c)
    todo = [(c, dict(글=(CH[c]["head"] + "\n" + CH[c]["text"])[:1200])) for c in ids if c not in C["passage"]]
    _run(C, model, "passage", todo, batch, par, save, lambda c, x: clean(CH[c]["head"].split(" > ")[-1]) or "내용 단락")
    title = lambda c: (CH[c].get("title") or CH[c]["head"].split(" > ")[0]).strip()
    todo = [(d, dict(제목=title(cs[0]), 단락_카드=list(dict.fromkeys(C["passage"][c] for c in cs))[:60])) for d, cs in byd.items() if d not in C["doc"]]
    _run(C, model, "doc", todo, max(1, batch // 2), par, save, lambda d, x: x["단락_카드"][0] if x["단락_카드"] else "문서")
    gk = {g: "|".join(sorted(ds)) for g, ds in groups.items()}
    todo = [(k, dict(문서_카드=[C["doc"][d] for d in sorted(ds)])) for g, ds in sorted(groups.items()) for k in [gk[g]] if k not in C["group"]]
    _run(C, model, "group", todo, 40, 1, save, lambda k, x: "기타 자료")  # one call: the groups of one map side by side, told apart
    return dict(passage={c: C["passage"][c] for c in ids}, doc={d: C["doc"][d] for d in byd}, group={g: C["group"][gk[g]] for g in groups}, meta=dict(C["_meta"]))
