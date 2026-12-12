"""Controls for the address-map claims (an outside reviewer's confounds).  A NEW file: it imports helpers from mem_map.py and
never changes it.  Everything is written to ~/eag_runs/mem/ctrl/.  Test sets = mem_map's `maptest` set of each corpus (synth: the
1,860 questions of synth/questions that name documents; real: the 1,048 questions of memwork/maptest that name passages), read
with mem_map.sets_of on the map folder the search runs used (synth: map_synth_tfidf, real: map_tfidf), so the passage set, the
question filtering and the language groups are exactly mem_map's.

  dense  --corpus synth|real [--encs arctic,qwen3e] [--limit N]
         off-the-shelf retrievers over the passages, every test question: BM25 (mem_map's), dense encoders, and the rank fusion
         bm25_8 + dense_8 (16 candidates, nothing read).  Metrics per question: doc@1, chunk@1 (real), dom@1 (synth), recall@4/8/16
         (real: gold passage, + doc-level dr@k; synth: a passage of a gold document).  -> dense_<corpus>.json, pq_<corpus>_<method>.jsonl,
         and lists_<corpus>.json (top-32 per tool, reused by rerank).
         bge-m3 weights are NOT on this PC (only its tokenizer files): `arctic` = snowflake-arctic-embed-l-v2.0-ko (XLM-R large,
         the same backbone family) stands in for it; `bgem3` works the moment ~/models/retr/bge-m3 holds the weights.
  dense  --fields body,path,card,path+body,path+card+body [--rerank-best]   (B0 metadata baseline, additive; without --fields
         dense is unchanged).  Index text (BM25 and every encoder) = the chosen fields joined by newlines: body = passage text only,
         path = [synth: org domain >] document title > section headings, card = one-line passage card (memwork/cards_<corpus>.json).
         Metrics by type and by title overlap (tov=yes: the question shares >= 1 word of >= 2 chars with the gold path, substring
         match so particles do not hide it; synth gold path = domain + gold document titles).  --rerank-best: qlk (mem_map judge,
         base 0.8B reading head+text as `rerank`) over bm25_8 u <enc>_8 of the best field set (title-blind tov=no chunk@1, synth
         doc@1) and of body.  -> b0_<corpus>.json, pq_<corpus>_b0-<fields>-<method>.jsonl, lists_<corpus>_f-<fields>.json
  rerank --corpus synth|real [--jbs 16 --ptok 700 --block 64 --limit N]
         candidate-count control: every candidate set has <= 16 passages, like map8 + bm25_8 in `mem_map eval --search --sk 8`:
           bm16 = BM25 top 16 | <enc>16 = dense top 16 | bm8<enc>8 = BM25 8 u dense 8 (<enc> = every encoder of lists_<corpus>.json)
         scorers (each picks the best candidate):  chk / qlk = mem_map's judge, the BASE 0.8B (no adapter) reads JUDGE + passage
           (first --ptok tokens) + question, chk = log p(예) - log p(아니오), qlk = mean log p of the question's tokens;
           pmiq = qlk - mean log p(question | the same prompt with an EMPTY passage) (a per-question constant: same pick as qlk,
           kept to show it);  pmid = qlk - the passage's mean qlk over 8 fixed background questions (passage-side PMI: removes a
           passage's general pull, which DOES change the pick);  bge = bge-reranker-v2-m3 cross-encoder (512 tokens);  orc = gold
           among the candidates (upper bound).  Scores are cached per question (rr_cache_<corpus>.jsonl, appended block by block:
           a killed job continues where it stopped) -> rr_<corpus>.json + pq_<corpus>_<set>_<scorer>.jsonl
  stats  A.jsonl B.jsonl [--metric doc] [--boot 10000]
         paired comparison on the questions both files have (joined on qid = md5 of the normalised question): accuracy of each,
         difference, 95% cluster-bootstrap CIs (clusters = the gold DOCUMENT for real, the ORGANISATION = synth domain for synth;
         the `cluster` field of A), exact McNemar p (question-level) and a cluster-bootstrap two-sided p of the difference.
  fromcache --corpus C --dir MAPDIR --tag T   mem_map's search cache (search_cache_<tag>.json) -> per-question files for the
         configurations g (adapter greedy), map / bm25 / tfidf / lmemb / map+bm25, each as rank | +chk | +qlk (no widen / ask), the
         same pick rule as mem_map.search.  (mem_map's res_*.json / search_res_*.json hold only aggregates; the caches are the
         only per-question source, and they cover the --max-q sample the search was run on.)
  probe  [--dir ~/eag_runs/mem/map_synth_tfidf --tag rand_a8r3 --seeds 0,1,2,3,4 --encs arctic,qwen3e]
         purity control for `remap --mode hidden`: the SAME probes (mem_map.probes: fresh text pieces + synth/train_div
         questions), the same centring, balanced k-means, relabelling and node_purity, but the passage vectors come from
         adapter = the trained adapter, last layer, position after "[" (must reproduce the remap log: l2_domain 55.9 / l1 20.6) |
         base = the same with the adapter OFF | base_mean = base model, mean-pooled | tfidf = tf-idf+SVD of the probe texts |
         <enc> = an off-the-shelf encoder of the probe texts | <enc>_psg = the encoder on the passage text itself (reference).
         -> probe_purity.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, hashlib, json, math, os, random, re, sys, time
pass  # MARS: code dirs are put on sys.path by _paths
import numpy as np, torch
import mem_map as mm
from mem_map import tok, ids_of, pad, unit, norm, dom, DEV, END

OUT = _paths.xp(os.environ.get("EAG_CTRL_OUT") or os.path.join(mm.MEM, "ctrl")); os.makedirs(OUT, exist_ok=True)  # EAG_CTRL_OUT: smoke tests
RETR = _paths.xp("~/models/retr")
MAPDIR = dict(synth=os.path.join(mm.MEM, "map_synth_tfidf"), real=os.path.join(mm.MEM, "map_tfidf"))
qid_of = lambda q: hashlib.md5(norm(q).encode()).hexdigest()[:12]
KS = (1, 4, 8, 16); PMAX = 1024; PLIMIT = 0


# ---------------------------------------------------------------- data
def ns(corpus, d=None, **kw):
    a = argparse.Namespace(corpus=corpus, dir=_paths.xp(d or MAPDIR[corpus]), limit=0, seed=0, dev_per_chunk=1, qdrop=1.0, extra_train="",
                           extra_only_personas="", qcap=0, arm="sem", fmt="addr")
    a.maptest = os.path.join(mm.SYN, "questions") if corpus == "synth" else os.path.join(mm.HERE, "memwork", "maptest")
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def load(corpus, d=None, limit=0):
    """-> a, M, rows (mem_map's maptest set, with lang / qid / cluster), ids (passage ids), txt (head + text, as mem_map's BM25)"""
    a = ns(corpus, d); M = mm.load_map(a); S, info = mm.sets_of(a, M); rows = S["maptest"]
    CH = mm.passages(a); ids = M["chunks"]; DOC = M["doc"]
    if corpus == "synth":  # sets_of adds lang only to rows with a gold passage; same rule per document here (only when both exist)
        hs = lambda t: len(re.findall(r"[가-힣]", t)) / max(1, len(re.findall(r"[가-힣A-Za-z]", t)))
        dl = collections.defaultdict(list)
        for c in ids:
            dl[DOC[c]].append("ko" if hs(CH[c]["text"]) >= 0.1 else "en")
        LD = {d_: collections.Counter(v).most_common(1)[0][0] for d_, v in dl.items()}
        if len(set(LD.values())) > 1:
            for r in rows:
                r["lang"] = LD[r["docs"][0]]
    for r in rows:
        r["qid"] = qid_of(r["q"]); r["cluster"] = DOC[r["chunk"]] if "chunk" in r else dom(r["docs"][0])
    assert len({r["qid"] for r in rows}) == len(rows)
    if limit:
        rows = mm.stratified(rows, limit, 0)
    if PLIMIT:  # smoke tests only: the gold passages of the kept questions + the first PLIMIT passages
        gold = {r["chunk"] for r in rows if "chunk" in r} | {c for c in ids if any(DOC[c] in r.get("docs", ()) for r in rows)}
        ids = [c for i, c in enumerate(ids) if c in gold or i < PLIMIT]
    txt = [f"{CH[c]['head']}\n{CH[c]['text']}" for c in ids]
    print(f"{corpus}: {len(rows)} questions, {len(ids)} passages, {len({DOC[c] for c in ids})} documents, info {info}", flush=True)
    return a, M, rows, ids, txt


def hits(r, ranked, ids, DOC, cands=None):
    """per-question 0/1 metrics of a ranked list of passage indices (top first); cands = the candidate set (orc = gold in it)"""
    cs = [ids[p] for p in ranked]
    if "chunk" in r:
        gc, gd = {r["chunk"]}, {DOC[r["chunk"]]}; ok = lambda c: c in gc
    else:
        gc, gd = None, set(r["docs"]); ok = lambda c: DOC[c] in gd
    top = cs[0] if cs else None; o = dict(doc=int(top is not None and DOC[top] in gd))
    if gc:
        o["chunk"] = int(top in gc)
    else:
        o["dom"] = int(top is not None and dom(DOC[top]) in {dom(d) for d in gd})
    for k in KS[1:]:
        o[f"r{k}"] = int(any(ok(c) for c in cs[:k]))
        if gc:
            o[f"dr{k}"] = int(any(DOC[c] in gd for c in cs[:k]))
    if cands is not None:
        o["orc"] = int(any(ok(ids[p]) for p in cands)); o["ncand"] = len(cands)
    return o


def write_pq(corpus, method, rows, H, ranked=None):
    fn = os.path.join(OUT, f"pq_{corpus}_{method}.jsonl")
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        for i, (r, h) in enumerate(zip(rows, H)):
            x = dict(qid=r["qid"], q=r["q"], corpus=corpus, method=method, cluster=r["cluster"], type=r["type"], author=r["author"], src=r.get("src"), lang=r.get("lang"), **h)
            if ranked is not None:
                x["top"] = [int(p) for p in ranked[i][:16]]
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.replace(fn + ".tmp", fn)


def groups(rows, H):
    G = collections.defaultdict(list)
    for r, h in zip(rows, H):
        for k in ["all", "type=" + r["type"]] + (["lang=" + r["lang"], f"lang={r['lang']}|type={r['type']}"] if r.get("lang") else []) + (["tov=" + r["tov"], f"tov={r['tov']}|type={r['type']}"] if r.get("tov") else []):
            G[k].append(h)
    return {k: dict(n=len(v), **{m: round(100 * sum(h[m] for h in v) / len(v), 1) for m in v[0] if m != "ncand"}, **({"ncand": round(sum(h["ncand"] for h in v) / len(v), 1)} if "ncand" in v[0] else {}))
            for k, v in G.items()}


def show(title, res, cols):
    ks = [k for k in next(iter(res.values())) if "|" not in k]
    print(f"\n== {title} ==   cells = {'/'.join(cols)} (%)\n{'':34s}" + "".join(f"{k.replace('type=', '').replace('lang=', 'lang ')[:22]:>24s}" for k in ks))
    for m, G in res.items():
        print(f"{m[-34:]:34s}" + "".join(("/".join(f"{G[k].get(c, float('nan')):.0f}" for c in cols)).rjust(24) for k in ks))
    print(f"{'n':34s}" + "".join(f"{next(iter(res.values()))[k]['n']:>24d}" for k in ks))


# ---------------------------------------------------------------- encoders
ENC = dict(arctic="snowflake-arctic-embed-l-v2.0-ko", qwen3e="Qwen3-Embedding-0.6B", bgem3="bge-m3")
QINS = "Instruct: Given a user question about their own work documents, retrieve passages that answer the question\nQuery:"


def encoder(name):
    """-> f(texts, query: bool) -> unit vectors (np.float32)"""
    from transformers import AutoTokenizer, AutoModel
    p = os.path.join(RETR, ENC[name]); dt = torch.float16 if DEV == "cuda" else torch.float32
    assert os.path.exists(os.path.join(p, "config.json")), f"{p}: no weights on this PC"
    if name == "qwen3e":
        tk = AutoTokenizer.from_pretrained(p, padding_side="left"); m = AutoModel.from_pretrained(p, dtype=dt).to(DEV).eval(); pool = lambda o, x: o.last_hidden_state[:, -1]
        pre = lambda t, q: QINS + t if q else t; bs = 16
    else:  # XLM-R family: CLS
        tk = AutoTokenizer.from_pretrained(p); m = AutoModel.from_pretrained(p, dtype=dt, add_pooling_layer=False).to(DEV).eval(); pool = lambda o, x: o.last_hidden_state[:, 0]
        pre = (lambda t, q: "query: " + t if q else t) if name == "arctic" else (lambda t, q: t); bs = 16

    @torch.no_grad()
    def f(texts, query=False, maxlen=None):
        maxlen = maxlen or (256 if query else 1024); out = np.zeros((len(texts), m.config.hidden_size), np.float32); order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for k in range(0, len(order), bs * (4 if query else 1)):
            idx = order[k:k + bs * (4 if query else 1)]; x = tk([pre(texts[i], query) for i in idx], padding=True, truncation=True, max_length=maxlen, return_tensors="pt").to(DEV)
            out[idx] = torch.nn.functional.normalize(pool(m(**x), x).float(), dim=-1).cpu().numpy()
        return out
    f.free = lambda: (m.to("cpu"), torch.cuda.empty_cache() if DEV == "cuda" else None)
    return f


def tool_lists(corpus, rows, txt, encs, depth=32, tag=""):
    """lists_<corpus>.json: qid -> {tool: top-`depth` passage indices}; computes what is missing"""
    fn = os.path.join(OUT, f"lists_{corpus}{tag}.json"); L = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    if L.get("_n") != len(txt):
        L = {"_n": len(txt)}
    top = lambda S: [[int(j) for j in np.argsort(-np.asarray(s), kind="stable")[:depth]] for s in S]
    for t in ["bm25"] + list(encs):
        miss = [r for r in rows if t not in L.get(r["qid"], {})]
        if not miss:
            continue
        t0 = time.time()
        if t == "bm25":
            bm = mm.BM25(txt); R = top([bm.scores(r["q"]) for r in miss])
        else:
            f = encoder(t); X = f(txt, maxlen=PMAX); Q = f([r["q"] for r in miss], True); R = top(Q @ X.T); f.free()
        for r, l in zip(miss, R):
            L.setdefault(r["qid"], {})[t] = l
        json.dump(L, open(fn + ".tmp", "w", encoding="utf-8")); os.replace(fn + ".tmp", fn); print(f"{t}: {len(miss)} queries {time.time() - t0:.0f}s", flush=True)
    return L


def rrf(*ls):
    sc = collections.defaultdict(float)
    for l in ls:
        for i, p in enumerate(l):
            sc[p] += 1 / (60 + i + 1)
    return sorted(sc, key=lambda p: -sc[p])


def union(*ls):
    return list(dict.fromkeys(p for l in ls for p in l))


B0_RULE = ("PRE-STATED (B0, written 2026-12-10 before any result): path+card+body counts as a stronger baseline than body if, for the "
           "arctic encoder or the bm25_8+arctic_8 RRF fusion, title-blind (tov=no) chunk@1 (synth: doc@1, synth gold is document-level) "
           "improves by >= +3p over body with the same retriever.")
B0_FIELDS = ("body", "path", "card", "path+body", "path+card+body")


def b0(a):
    a_, M, rows, ids, txt0 = load(a.corpus, limit=a.limit); DOC = M["doc"]; encs = [e for e in a.encs.split(",") if e]; CH = mm.passages(a_)
    MF = json.load(open(os.path.join(mm.SYN, "manifest.json"), encoding="utf-8")) if a.corpus == "synth" else {}
    CD = json.load(open(os.path.join(mm.HERE, "memwork", f"cards_{a.corpus}.json"), encoding="utf-8"))["passage"]

    def path_of(c):
        d = DOC[c]; title = (CH[c].get("title") or mm.TITLE.get(d, d)).strip(); hs = [h.strip() for h in CH[c]["head"].split(" > ") if h.strip()]
        hs = hs[1:] if hs and hs[0] == title else hs
        return " > ".join(([MF[d]["domain"]] if MF else []) + [title] + hs)
    F = dict(body=lambda c: CH[c]["text"], path=path_of, card=lambda c: CD.get(c, ""))
    miss = sum(c not in CD for c in ids); print(f"B0 {a.corpus}: {len(ids)} passages, {miss} without a card; e.g. path {path_of(ids[1])!r} | card {CD.get(ids[1])!r}", flush=True)
    # title overlap of each question with its gold path
    dpath = {}
    for c in ids:
        dpath.setdefault(DOC[c], (CH[c].get("title") or mm.TITLE.get(DOC[c], DOC[c])).strip())
    sq = lambda s: re.sub(r"\s+", "", norm(s))
    for r in rows:
        gp = path_of(r["chunk"]) if "chunk" in r else " ".join(([MF[r["docs"][0]]["domain"]] if MF else []) + [dpath.get(d, "") for d in r["docs"]])
        ws = {w for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", norm(gp))}; Q = sq(r["q"])
        r["tov"] = "yes" if any(w in Q for w in ws) else "no"
    print(f"title overlap: {collections.Counter(r['tov'] for r in rows)}", flush=True)
    res, LS = {}, {}
    for fs in [f for f in a.fields.split(",") if f]:
        txt = ["\n".join(F[f](c) for f in fs.split("+") if F[f](c)) for c in ids]
        L = LS[fs] = tool_lists(a.corpus, rows, txt, encs, tag=f"_f-{fs}")
        for t in ["bm25"] + encs:
            R = [L[r["qid"]][t] for r in rows]; H = [hits(r, x, ids, DOC) for r, x in zip(rows, R)]; write_pq(a.corpus, f"b0-{fs}-{t}", rows, H, R); res[f"{fs}|{t}"] = groups(rows, H)
        for e in encs:
            R = [rrf(L[r["qid"]]["bm25"][:8], L[r["qid"]][e][:8]) for r in rows]; H = [hits(r, x, ids, DOC, x) for r, x in zip(rows, R)]
            write_pq(a.corpus, f"b0-{fs}-bm8{e}8_rrf", rows, H, R); res[f"{fs}|bm8{e}8_rrf"] = groups(rows, H)
    m1 = "chunk" if a.corpus == "real" else "doc"; key = lambda fs, t: res.get(f"{fs}|{t}", {}).get("tov=no", {}).get(m1)
    crit = {}
    for t in [e for e in encs if e == "arctic"] + [f"bm8{e}8_rrf" for e in encs if e == "arctic"]:
        if key("body", t) is not None and key("path+card+body", t) is not None:
            d = round(key("path+card+body", t) - key("body", t), 1); crit[t] = dict(body=key("body", t), path_card_body=key("path+card+body", t), diff_p=d, passed=d >= 3)
    out = dict(corpus=a.corpus, n=len(rows), passages=len(ids), rule=B0_RULE, metric_title_blind=m1, criterion=crit, stronger_baseline=any(v["passed"] for v in crit.values()),
               tov=dict(collections.Counter(r["tov"] for r in rows)), groups=res)
    if a.rerank_best and encs:
        e = encs[0]; cand = [fs for fs in LS]; best = max(cand, key=lambda fs: (key(fs, f"bm8{e}8_rrf") or -1)); todo = list(dict.fromkeys([best] + (["body"] if "body" in LS else [])))
        out["rerank"] = dict(best_fields=best, candidates=f"bm25_8 u {e}_8", scorer="qlk", sets={})
        S = qlk_scores(a, rows, txt0, {fs: {r["qid"]: union(LS[fs][r["qid"]]["bm25"][:8], LS[fs][r["qid"]][e][:8]) for r in rows} for fs in todo})
        for fs in todo:
            C = [union(LS[fs][r["qid"]]["bm25"][:8], LS[fs][r["qid"]][e][:8]) for r in rows]; R = [sorted(c, key=lambda p: -S[r["qid"]][p]) for r, c in zip(rows, C)]
            H = [hits(r, x, ids, DOC, c) for r, x, c in zip(rows, R, C)]; write_pq(a.corpus, f"b0-{fs}-bm8{e}8_qlk", rows, H, R); res[f"{fs}|bm8{e}8_qlk"] = groups(rows, H)
    fn = os.path.join(OUT, f"b0_{a.corpus}{'_lim' if a.limit else ''}.json"); json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = ["doc", "chunk", "r8", "r16"] if a.corpus == "real" else ["doc", "dom", "r8", "r16"]
    show(f"{a.corpus} | B0 field sets | {'/'.join(cols)}", {k: {g: v for g, v in G.items() if g == "all" or g.startswith(("type=", "tov="))} for k, G in res.items()}, cols)
    print("\n" + B0_RULE + "\n" + json.dumps(dict(criterion=crit, stronger_baseline=out["stronger_baseline"], rerank_best=out.get("rerank", {}).get("best_fields")), ensure_ascii=False), "\nsaved", fn, flush=True)


@torch.no_grad()
def qlk_scores(a, rows, txt, CS):
    """qid -> {passage index: qlk} for every candidate of every set in CS (fields -> qid -> candidates); = rerank's judge (qlk part),
    reusing (read-only) rr_cache_<corpus>.jsonl entries with the same ptok/judge, new ones appended to b0rr_cache_<corpus>.jsonl"""
    need = {r["qid"]: sorted({p for s in CS.values() for p in s[r["qid"]]}) for r in rows}; S = collections.defaultdict(dict)
    for cf in (os.path.join(OUT, f"rr_cache_{a.corpus}.jsonl"), os.path.join(OUT, f"b0rr_cache_{a.corpus}.jsonl")):
        if os.path.exists(cf) and not PLIMIT:
            for l in open(cf, encoding="utf-8"):
                try:
                    j = json.loads(l)
                except Exception:
                    continue
                if j.get("key", {}).get("ptok") == a.ptok and j["key"].get("judge") == mm.JUDGE and j["qid"] in need:
                    for p, v in j["s"].items():
                        S[j["qid"]][int(p)] = v[1] if isinstance(v, list) else v
    todo = [(r["qid"], p) for r in rows for p in need[r["qid"]] if p not in S[r["qid"]]]
    print(f"qlk: {sum(map(len, need.values()))} pairs, {len(todo)} to score", flush=True)
    if not todo:
        return S
    core = mm.base().eval(); Q = {r["qid"]: ids_of(r["q"]) for r in rows}; ptk = {}
    tp = tok.apply_chat_template([{"role": "user", "content": f"{mm.JUDGE}\n\n[글]\n@@P@@\n\n[질문]\n@@Q@@"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, mid, post = ids_of(tp.split("@@P@@")[0]), ids_of(tp.split("@@P@@")[1].split("@@Q@@")[0]), ids_of(tp.split("@@Q@@")[1])
    key = dict(ptok=a.ptok, judge=mm.JUDGE); t0 = time.time()
    with open(os.path.join(OUT, f"b0rr_cache_{a.corpus}.jsonl"), "a", encoding="utf-8") as f:
        for k0 in range(0, len(todo), a.block * 16):
            blk = todo[k0:k0 + a.block * 16]
            for _, p in blk:
                if p not in ptk:
                    ptk[p] = ids_of(txt[p])[:a.ptok]
            order = sorted(range(len(blk)), key=lambda i: len(Q[blk[i][0]]) + len(ptk[blk[i][1]])); got = collections.defaultdict(dict)
            for k in range(0, len(order), a.jbs):
                b = order[k:k + a.jbs]; x, m = pad([pre + ptk[blk[i][1]] + mid + Q[blk[i][0]] + post for i in b], tok.pad_token_id)
                h = core.model(input_ids=x, attention_mask=m).last_hidden_state; Ln = x.shape[1]
                for r_, i in enumerate(b):
                    q = Q[blk[i][0]]; en = Ln - len(post); s0 = en - len(q)
                    v = round(torch.log_softmax(core.lm_head(h[r_, s0 - 1:en - 1]).float(), -1)[torch.arange(len(q)), torch.tensor(q).to(DEV)].mean().item(), 4)
                    S[blk[i][0]][blk[i][1]] = v; got[blk[i][0]][str(blk[i][1])] = v
            for qd, s in got.items():
                if not PLIMIT:
                    f.write(json.dumps(dict(key=key, qid=qd, s=s), ensure_ascii=False) + "\n")
            f.flush(); print(f"qlk {k0 + len(blk)}/{len(todo)} pairs {time.time() - t0:.0f}s", flush=True)
    del core; torch.cuda.empty_cache() if DEV == "cuda" else None
    return S


def dense(a):
    if a.fields:  # B0 metadata baseline (additive)
        return b0(a)
    _, M, rows, ids, txt = load(a.corpus, limit=a.limit); DOC = M["doc"]; encs = [e for e in a.encs.split(",") if e]
    L = tool_lists(a.corpus, rows, txt, encs); res = {}
    for t in ["bm25"] + encs:
        R = [L[r["qid"]][t] for r in rows]; H = [hits(r, x, ids, DOC) for r, x in zip(rows, R)]; write_pq(a.corpus, t, rows, H, R); res[t] = groups(rows, H)
    for e in encs:  # 16 candidates, no reading: reciprocal-rank fusion of BM25's 8 and the encoder's 8 (the candidate set rerank uses)
        nm = f"bm8{e}8_rrf"; R = [rrf(L[r["qid"]]["bm25"][:8], L[r["qid"]][e][:8]) for r in rows]
        H = [hits(r, x, ids, DOC, x) for r, x in zip(rows, R)]; write_pq(a.corpus, nm, rows, H, R); res[nm] = groups(rows, H)
    json.dump(dict(corpus=a.corpus, n=len(rows), passages=len(ids), encoders={e: ENC[e] for e in encs}, note="bge-m3 weights absent on this PC: arctic = snowflake-arctic-embed-l-v2.0-ko stands in", groups=res),
              open(os.path.join(OUT, f"dense_{a.corpus}{'_lim' if a.limit else ''}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = ["doc", "chunk", "r8", "r16"] if a.corpus == "real" else ["doc", "dom", "r8", "r16"]
    show(f"{a.corpus} | first-stage retrieval, all {len(rows)} test questions | {'doc@1/chunk@1/recall@8/recall@16 (passage)' if a.corpus == 'real' else 'doc@1/dom@1/recall@8/recall@16 (gold document)'}", res, cols)


# ---------------------------------------------------------------- rerank
def rerank(a):
    _, M, rows, ids, txt = load(a.corpus, limit=a.limit); DOC = M["doc"]
    L = tool_lists(a.corpus, rows, txt, [e for e in a.encs.split(",") if e]); encs = [t for t in ENC if all(t in L[r["qid"]] for r in rows)]
    CS = dict(bm16=lambda l: l["bm25"][:16], **{f"{e}16": (lambda e: lambda l: l[e][:16])(e) for e in encs}, **{f"bm8{e}8": (lambda e: lambda l: union(l["bm25"][:8], l[e][:8]))(e) for e in encs})
    need = {r["qid"]: sorted(set(p for f in CS.values() for p in f(L[r["qid"]]))) for r in rows}
    cf = os.path.join(OUT, f"rr_cache_{a.corpus}.jsonl"); key = dict(ptok=a.ptok, judge=mm.JUDGE, bge_max=512); done = {}
    if os.path.exists(cf):
        for l in open(cf, encoding="utf-8"):
            try:
                j = json.loads(l)
            except Exception:
                continue  # a half-written last line of a killed job
            if j.get("key") == key:
                done[j["qid"]] = j
    bf = os.path.join(OUT, f"rr_bias_{a.corpus}.json"); bias = json.load(open(bf, encoding="utf-8")) if os.path.exists(bf) else {}
    BGR = random.Random(7).sample(rows, min(a.bg, len(rows)))  # background questions for the passage prior (seeded draw from this test set)
    bias = bias if bias.get("key") == key and bias.get("bg") == [r["qid"] for r in BGR] else dict(key=key, bg=[r["qid"] for r in BGR], p={})
    todo = [r for r in rows if r["qid"] not in done or any(str(p) not in done[r["qid"]]["s"] for p in need[r["qid"]])]
    allp = sorted({p for v in need.values() for p in v}); bmiss = [p for p in allp if str(p) not in bias["p"]]
    print(f"rerank {a.corpus}: candidate sets {list(CS)} | {sum(len(v) for v in need.values())} (question, passage) pairs, {sum(len(need[r['qid']]) for r in todo)} to score for {len(todo)} questions; passage bias for {len(bmiss)} passages", flush=True)
    if todo or bmiss:
        lm = mm.base().eval(); core = lm
        tp = tok.apply_chat_template([{"role": "user", "content": f"{mm.JUDGE}\n\n[글]\n@@P@@\n\n[질문]\n@@Q@@"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, mid, post = ids_of(tp.split("@@P@@")[0]), ids_of(tp.split("@@P@@")[1].split("@@Q@@")[0]), ids_of(tp.split("@@Q@@")[1]); YES, NO = ids_of("예")[0], ids_of("아니오")[0]
        ptk = {}

        @torch.no_grad()
        def judge(pairs):
            """(question ids, passage index or None = empty passage) -> [chk, qlk], exactly mem_map.search's check()"""
            out = [None] * len(pairs)
            for p in {p for _, p in pairs if p is not None and p not in ptk}:
                ptk[p] = ids_of(txt[p])[:a.ptok]
            order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + (len(ptk[pairs[i][1]]) if pairs[i][1] is not None else 0))
            for k in range(0, len(order), a.jbs):
                b = order[k:k + a.jbs]; x, m = pad([pre + (ptk[pairs[i][1]] if pairs[i][1] is not None else []) + mid + pairs[i][0] + post for i in b], tok.pad_token_id)
                h = core.model(input_ids=x, attention_mask=m).last_hidden_state; yn = torch.log_softmax(core.lm_head(h[:, -1]).float(), -1); Ln = x.shape[1]
                for r_, i in enumerate(b):
                    q = pairs[i][0]; en = Ln - len(post); s0 = en - len(q)
                    ql = torch.log_softmax(core.lm_head(h[r_, s0 - 1:en - 1]).float(), -1)[torch.arange(len(q)), torch.tensor(q).to(DEV)].mean().item()
                    out[i] = [round(yn[r_, YES].item() - yn[r_, NO].item(), 4), round(ql, 4)]
            return out
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        p_ = os.path.join(RETR, "bge-reranker-v2-m3"); btk = AutoTokenizer.from_pretrained(p_)
        bm_ = AutoModelForSequenceClassification.from_pretrained(p_, dtype=torch.float16 if DEV == "cuda" else torch.float32).to(DEV).eval()

        @torch.no_grad()
        def bge(pairs):
            out = [None] * len(pairs); order = sorted(range(len(pairs)), key=lambda i: len(txt[pairs[i][1]]))
            for k in range(0, len(order), 32):
                b = order[k:k + 32]; x = btk([pairs[i][0] for i in b], [txt[pairs[i][1]] for i in b], padding=True, truncation="only_second", max_length=512, return_tensors="pt").to(DEV)
                for i, v in zip(b, bm_(**x).logits.float().view(-1).tolist()):
                    out[i] = round(v, 4)
            return out
        if bmiss:  # passage-side prior: mean qlk / chk of 8 fixed background questions (seeded draw from this test set)
            BG = [ids_of(r["q"]) for r in BGR]; t0 = time.time()
            v = judge([(q, p) for p in bmiss for q in BG])
            for j, p in enumerate(bmiss):
                xs = v[j * len(BG):(j + 1) * len(BG)]; bias["p"][str(p)] = [round(sum(x[0] for x in xs) / len(xs), 4), round(sum(x[1] for x in xs) / len(xs), 4)]
            json.dump(bias, open(bf, "w", encoding="utf-8")); print(f"passage bias: {len(bmiss)} passages x {len(BG)} questions {time.time() - t0:.0f}s", flush=True)
        t0 = time.time(); nd = 0
        with open(cf, "a", encoding="utf-8") as f:
            for k in range(0, len(todo), a.block):
                B = todo[k:k + a.block]; Q = {r["qid"]: ids_of(r["q"]) for r in B}
                pr = [(r["qid"], p) for r in B for p in need[r["qid"]] if not (r["qid"] in done and str(p) in done[r["qid"]]["s"])]
                QT = {r["qid"]: r["q"] for r in B}; v = judge([(Q[q], p) for q, p in pr] + [(Q[r["qid"]], None) for r in B]); bg = bge([(QT[q], p) for q, p in pr])
                S = collections.defaultdict(dict)
                for (q, p), x, y in zip(pr, v, bg):
                    S[q][str(p)] = x + [y]
                for j, r in enumerate(B):
                    e = done.get(r["qid"]) or dict(key=key, qid=r["qid"], s={}); e["s"].update(S[r["qid"]]); e["null"] = v[len(pr) + j][1]; done[r["qid"]] = e
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
                f.flush(); nd += len(pr); el = time.time() - t0
                print(f"{k + len(B)}/{len(todo)} questions, {nd} pairs, {el:.0f}s, {nd / max(el, 1e-9):.1f} pairs/s, about {el / (k + len(B)) * (len(todo) - k - len(B)) / 60:.0f} min left", flush=True)
    # ---- picks
    SC = dict(chk=lambda e, p: e["s"][str(p)][0], qlk=lambda e, p: e["s"][str(p)][1], pmiq=lambda e, p: e["s"][str(p)][1] - e["null"],
              pmid=lambda e, p: e["s"][str(p)][1] - bias["p"][str(p)][1], bge=lambda e, p: e["s"][str(p)][2])
    res = {}
    for cs, f in CS.items():
        C = [f(L[r["qid"]]) for r in rows]
        for sn, s in [("orc", None)] + list(SC.items()):
            if s is None:  # the candidates as the tool ranks them (no reading); orc = gold among them
                R = C
            else:
                R = [sorted(c, key=lambda p: -s(done[r["qid"]], p)) for r, c in zip(rows, C)]
            H = [hits(r, x, ids, DOC, c) for r, x, c in zip(rows, R, C)]; nm = f"{cs}_{sn}"; write_pq(a.corpus, nm, rows, H, R); res[nm] = groups(rows, H)
    json.dump(dict(corpus=a.corpus, n=len(rows), key=key, sets=list(CS), scorers=["orc"] + list(SC), groups=res,
                   note="orc rows: the candidates in the tool's own order (doc@1 = no reading), orc = gold among the candidates; pmiq ranks exactly as qlk (per-question constant)"),
              open(os.path.join(OUT, f"rr_{a.corpus}{'_lim' if a.limit else ''}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    show(f"{a.corpus} | rerank, <= 16 candidates, all {len(rows)} questions | doc@1/{'chunk' if a.corpus == 'real' else 'dom'}@1/orc", res, ["doc", "chunk" if a.corpus == "real" else "dom", "orc"])


# ---------------------------------------------------------------- statistics
def read_pq(fn):
    out = {}
    for l in open(_paths.xp(fn), encoding="utf-8"):
        if l.strip():
            j = json.loads(l); j["qid"] = j.get("qid") or qid_of(j["q"]); out[j["qid"]] = j
    return out


def mcnemar(b, c):
    """exact two-sided McNemar (binomial on the discordant pairs)"""
    n = b + c
    if n == 0:
        return 1.0
    lt = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2) for k in range(min(b, c) + 1)]
    mx = max(lt); return min(1.0, 2 * math.exp(mx) * sum(math.exp(x - mx) for x in lt))


def compare(A, B, metric="doc", boot=10000, seed=0):
    ks = sorted(set(A) & set(B)); assert ks, "no common questions"
    a = np.array([A[k][metric] for k in ks], float); b = np.array([B[k][metric] for k in ks], float); cl = [A[k].get("cluster") or "?" for k in ks]
    names = sorted(set(cl)); ci = np.array([names.index(c) for c in cl]); C = len(names)
    N = np.bincount(ci, minlength=C).astype(float); SA = np.bincount(ci, a, C); SB = np.bincount(ci, b, C)
    R = np.random.default_rng(seed); I = R.integers(0, C, size=(boot, C)); n = N[I].sum(1); pa = SA[I].sum(1) / n; pb = SB[I].sum(1) / n; d = pb - pa
    q = lambda x: [round(float(np.quantile(x, 0.025)) * 100, 1), round(float(np.quantile(x, 0.975)) * 100, 1)]
    b10 = int(((a == 1) & (b == 0)).sum()); b01 = int(((a == 0) & (b == 1)).sum())
    return dict(n=len(ks), clusters=C, metric=metric, acc_a=round(a.mean() * 100, 1), acc_b=round(b.mean() * 100, 1), diff_b_minus_a=round((b.mean() - a.mean()) * 100, 1),
                ci_a=q(pa), ci_b=q(pb), ci_diff=q(d), a_only=b10, b_only=b01, mcnemar_p=float(f"{mcnemar(b10, b01):.3g}"),
                cluster_boot_p=float(f"{min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())):.3g}"))


def stats(a):
    A, B = read_pq(a.files[0]), read_pq(a.files[1]); o = compare(A, B, a.metric, a.boot, a.seed)
    o.update(a=a.files[0], b=a.files[1]); print(json.dumps(o, ensure_ascii=False))
    print(f"A {o['acc_a']} {o['ci_a']} | B {o['acc_b']} {o['ci_b']} | B-A {o['diff_b_minus_a']:+} CI {o['ci_diff']} | McNemar p {o['mcnemar_p']} (A only {o['a_only']}, B only {o['b_only']}) | "
          f"cluster-bootstrap p {o['cluster_boot_p']} | n {o['n']} questions in {o['clusters']} clusters")
    return o


def fromcache(a):
    """mem_map search cache -> per-question files (same pick rule as mem_map.search: rank = RRF 1 / (60 + rank), chk / qlk = argmax
    of the judge score over the union of the tools' top --sk; no widen, no ask)"""
    d = _paths.xp(a.dir); C = json.load(open(os.path.join(d, f"search_cache_{a.tag}.json"), encoding="utf-8")); K = C["key"]["sk"]
    targ = json.load(open(os.path.join(d, "lora_" + a.tag, "map_args.json"))); _, M, rows, ids, _ = load(a.corpus, d); DOC = M["doc"]
    b = ns(a.corpus, d, arm=targ["arm"]); T, _ = mm.arm_of(b, M); inv = {tuple(v): ids.index(c) for c, v in T.items()}; byq = {r["q"]: r for r in rows}
    for s, Z in C["sets"].items():
        E = Z["base"]; R_ = [byq.get(q) for q in Z["q"]]; ok = [i for i, r in enumerate(R_) if r is not None]
        print(f"{s}: {len(Z['q'])} cached questions, {len(ok)} found in the test set", flush=True); rows_ = [R_[i] for i in ok]; tools = [t for t in ("map", "bm25", "tfidf", "lmemb") if t in E[0]]
        of = lambda e, ts: [([p for R in e["map"][:1] for p, _ in R[:K]] if t == "map" else e[t][:K]) for t in ts]
        res = {}
        if Z.get("g"):
            nm = f"cache-{a.tag}_g"; H = [hits(rows_[j], [inv[tuple(Z["g"][i])]], ids, DOC) for j, i in enumerate(ok)]; write_pq(a.corpus, nm, rows_, H); res[nm] = groups(rows_, H)
        for ts in [(t,) for t in tools] + ([("map", "bm25")] if "map" in tools and "bm25" in tools else []):
            for mode in ("rank", "chk", "qlk"):
                P = []
                for i in ok:
                    Ls = of(E[i], ts); U = union(*Ls); J = E[i]["judge"]
                    P.append(rrf(*Ls) if mode == "rank" else sorted(U, key=lambda p: -J[str(p)][0 if mode == "chk" else 1]))  # stable sort = max() picks the first best, as mem_map
                nm = f"cache-{a.tag}_{'+'.join(ts)}_{mode}"; H = [hits(r, x, ids, DOC, union(*of(E[i], ts))) for r, x, i in zip(rows_, P, ok)]
                write_pq(a.corpus, nm, rows_, H, P); res[nm] = groups(rows_, H)
        show(f"{a.corpus} | {a.tag} search cache, {s}, {len(rows_)} questions, k {K} per tool", res, ["doc", "chunk" if a.corpus == "real" else "dom", "orc"])


# ---------------------------------------------------------------- probe purity
@torch.no_grad()
def probe(a):
    d = _paths.xp(a.dir); targ = json.load(open(os.path.join(d, "lora_" + a.tag, "map_args.json"))); corpus = "synth" if "synth" in d else "real"
    b = ns(corpus, d, probes=a.probes, probe_seed=a.probe_seed, no_div=a.no_div, cap=a.cap)
    for k, v in (("arm", 0), ("fmt", 0), ("dev_per_chunk", 1), ("seed", 0), ("qdrop", 1.0), ("extra_train", ""), ("extra_only_personas", ""), ("qcap", 0)):
        setattr(b, k, targ.get(k, v))  # exactly as mem_map.remap
    M = mm.load_map(b); T, AS = mm.arm_of(b, M); ids = M["chunks"]; DOC = M["doc"]; n = len(ids); syn = mm.synth(b)
    tr, dv, mt, _ = mm.pool(b, M); P, info = mm.probes(b, M, targ, {norm(r["q"]) for r in tr + dv + mt})
    if a.limit:  # smoke tests only: an evenly spaced subset of the passages
        ids = ids[::max(1, len(ids) // a.limit)][:a.limit]; T = {c: T[c] for c in ids}; n = len(ids)
    flat = [(i, p) for i, c in enumerate(ids) for p in (P[c][:a.probe_cap] if a.probe_cap else P[c])]; idx = np.array([i for i, _ in flat]); cnt = np.bincount(idx, minlength=n); assert cnt.min() > 0
    ptxt = [tok.decode(p).split("질문: ")[-1].split(END)[0].strip() for _, p in flat]
    print(f"probes {info} | e.g. {[t[:50] for t in ptxt[:3]]}", flush=True)
    def per(H):  # mean over each passage's probes
        E = np.zeros((n, H.shape[1])); np.add.at(E, idx, H); return E / cnt[:, None]
    V = {}

    def hidden(core, mean=False):
        seqs = [p + ids_of("[") for _, p in flat]; order = sorted(range(len(seqs)), key=lambda i: len(seqs[i])); H = None
        for i in range(0, len(order), 64):
            bb = order[i:i + 64]; x, m = pad([seqs[j] for j in bb], tok.pad_token_id); h = core.model(input_ids=x, attention_mask=m).last_hidden_state.float()
            h = ((h * m[..., None]).sum(1) / m.sum(1, keepdim=True)) if mean else h[:, -1]; h = h.cpu().numpy()
            H = np.zeros((len(seqs), h.shape[1])) if H is None else H; H[bb] = h
        return per(H)
    vs = a.variants.split(",")
    if "adapter" in vs:
        model = mm.PeftModel.from_pretrained(mm.base(), os.path.join(d, "lora_" + a.tag)).eval(); V["adapter"] = hidden(mm.core_of(model)); del model; torch.cuda.empty_cache() if DEV == "cuda" else None
    if "base" in vs or "base_mean" in vs:
        model = mm.base().eval()
        if "base" in vs:
            V["base"] = hidden(model)
        if "base_mean" in vs:
            V["base_mean"] = hidden(model, True)
        del model; torch.cuda.empty_cache() if DEV == "cuda" else None
    if "tfidf" in vs:  # words only: one bag per passage = all its probe texts joined (a dense probe-by-vocabulary matrix would not fit)
        bag = collections.defaultdict(list)
        for (i, _), t in zip(flat, ptxt):
            bag[i].append(t)
        V["tfidf"] = mm.tfidf_fit(["\n".join(bag[i]) for i in range(n)], 256)[0]
    CH = mm.passages(b)
    for e in [e for e in a.encs.split(",") if e]:
        f = encoder(e); V[e] = per(f(ptxt, maxlen=256)); V[e + "_psg"] = f([f"{CH[c]['head']}\n{CH[c]['text']}" for c in ids], maxlen=PMAX); f.free()
    k1 = len({v[0] for v in T.values()}); k2 = len({v[1] for v in T.values()}); n1 = sorted({v[0] for v in T.values()}); n2 = sorted({v[1] for v in T.values()})

    def regroup(X, seed):  # mem_map.regroup's clustering, line for line
        l1, _ = mm.bkm(X, k1, seed, a.cap); name1 = mm.matched(l1, [T[c][0] for c in ids], n1); new = {}
        for g in sorted(name1):
            m = np.where(l1 == g)[0]; l2, c2 = mm.bkm(X[m], k2, seed + 1 + g, a.cap); name2 = mm.matched(l2, [T[ids[i]][1] if T[ids[i]][0] == name1[g] else None for i in m], n2)
            for j in sorted(name2):
                mm_ = m[l2 == j]
                for r, p in enumerate(mm_[np.argsort(-(X[mm_] @ c2[j]), kind="stable")]):
                    new[ids[p]] = [name1[g], name2[j], r]
        assert len(new) == n and len({tuple(v) for v in new.values()}) == n
        return mm.node_purity(new, DOC, syn)
    seeds = [int(s) for s in a.seeds.split(",")]; res = dict(src=d, tag=a.tag, arm=b.arm, probes=info, seeds=seeds, purity_before=mm.node_purity(T, DOC, syn),
                                                            purity_sem_table=mm.node_purity(M["tables"]["sem"], DOC, syn), variants={})
    keys = list(res["purity_before"])
    for nm, E in V.items():
        X = unit(E - E.mean(0)).astype(np.float32); pr = [regroup(X, b.seed + s) for s in seeds]
        res["variants"][nm] = dict(first_seed=pr[0], mean={k: round(float(np.mean([p[k] for p in pr])), 1) for k in keys}, sd={k: round(float(np.std([p[k] for p in pr])), 1) for k in keys})
    fn = os.path.join(OUT, f"probe_purity_{a.tag}.json"); json.dump(res, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n== probe purity ({a.tag}, {corpus}) | first seed (= the remap's seed {b.seed}) and mean +- sd over seeds {seeds} ==")
    print(f"{'':14s}" + "".join(f"{k:>20s}" for k in keys))
    for nm, o in [("table before", dict(first_seed=res["purity_before"])), ("sem table", dict(first_seed=res["purity_sem_table"]))] + list(res["variants"].items()):
        print(f"{nm:14s}" + "".join((f"{o['first_seed'][k]:.1f}" + (f" ({o['mean'][k]:.1f}+-{o['sd'][k]:.1f})" if "mean" in o else "")).rjust(20) for k in keys))
    print("saved", fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dense", "rerank", "stats", "fromcache", "probe"]); ap.add_argument("files", nargs="*")
    ap.add_argument("--corpus", default="real", choices=["real", "synth"]); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--encs", default="arctic,qwen3e")
    ap.add_argument("--jbs", type=int, default=16); ap.add_argument("--ptok", type=int, default=700); ap.add_argument("--block", type=int, default=64); ap.add_argument("--bg", type=int, default=8); ap.add_argument("--pmax", type=int, default=1024); ap.add_argument("--plimit", type=int, default=0)
    ap.add_argument("--metric", default="doc"); ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir", default=""); ap.add_argument("--tag", default="")
    ap.add_argument("--probes", type=int, default=16); ap.add_argument("--probe-seed", type=int, default=1); ap.add_argument("--no-div", action="store_true"); ap.add_argument("--cap", type=float, default=1.25)
    ap.add_argument("--fields", default="", help="dense: B0 field sets, e.g. body,path,card,path+body,path+card+body"); ap.add_argument("--rerank-best", dest="rerank_best", action="store_true")
    ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--variants", default="adapter,base,base_mean,tfidf"); ap.add_argument("--probe-cap", type=int, default=0)
    a = ap.parse_args(); PMAX, PLIMIT = a.pmax, a.plimit  # --bg / --pmax / --plimit: smoke tests only
    if a.cmd == "probe":
        a.dir = a.dir or MAPDIR["synth"]; a.tag = a.tag or "rand_a8r3"
    dict(dense=dense, rerank=rerank, stats=stats, fromcache=fromcache, probe=probe)[a.cmd](a)
