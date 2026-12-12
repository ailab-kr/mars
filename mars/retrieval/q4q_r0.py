"""P9 R0 (memwork/strategy/roadmap_p8_p13.md P9, astra63_review_1212.md 5.4): does the model that studied the organisation (P7 LoRA)
help a RAG pipeline FIND the right evidence better than the base model (B0g), with the same retriever and the same budget? No training.
  index     (CPU)  even-org documents -> passages (2-4 sentences, doc id + passage id), self-made BM25 (Korean char bigrams + words);
                   dev forward rows (parts h, x) -> gold doc + gold passage(s) (evidence sentence of the pool fact) -> r0/index.json.gz, gold.jsonl
  gen       (GPU)  --arms B0g,P7[,B0gT]: one model load, adapter switched (PeftModel set_adapter / disable_adapter); per dev row
                   {"draft": one-sentence guess, "queries": [<= 2 search queries]} greedy (max 96 new) -> r0/gen_<arm>.jsonl
                   B0gT (optional, stronger baseline) = base model + the org's document titles in the prompt
  score     (CPU)  conditions at the same budget (top-5 passages after fusion), retrieval scope = the org's own documents:
                   Q0 question only | QD question + draft | QQ question + queries | QDQ question + draft + queries (RRF of per-query BM25)
                   passage R@1/R@5, doc R@1/R@3, MRR@10; per style; paired P7 - B0g with org-cluster and fact-cluster bootstrap 95%
                   -> r0/report.txt + score.json. Pre-registered primary (roadmap 'R0 사전 등록'): QDQ passage R@5, P7 - B0g >= +3p, org lo95 > 0.
  fake-gen  (CPU, --dry only)  trivial FAKE generations (question words; 'P7' adds the gold doc title on a random 30%) to exercise score.
--dry: outputs under r0_dry/ (index falls back to r0/ when r0_dry has none). Never reads memwork/test, memwork/grade, sealed/;
dev rows only (q4q_p6.dev_rows + p6/pool.json). Imports q4q_p6 / q4q_factbind / mem_cdist / q4_lora; edits none of them."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, gzip, hashlib, json, math, os, random, re, sys, time

HERE = _paths.ROOT
import mem_cdist as MC
import q4q_factbind as F
import q4q_p6 as P6M

RUN = P6M.RUN; R0 = os.path.join(RUN, "r0"); OUTD = dict(R0=R0)
ADAPTER_P7 = os.path.join(RUN, "p7", "p7_P7", "lora")
STYLES = P6M.STYLES                                   # exact / para / vague / keyword (dev part x: fwd1 / fwd2 tags, see q4q_p6.gen_org devx)
H_STYLE = dict(direct="exact", keyword="keyword", vague="vague")   # dev part h: held-out generator form -> style
TOPK, RRF_K, DEPTH = 5, 60, 50                        # budget: 5 passages after fusion; RRF constant; per-query list depth
K1, B = 1.2, 0.75
CONDS = ["QD", "QQ", "QDQ", "QX"]                     # arm-dependent; Q0 is shared. QX = ONE expanded BM25 query (question x2 + draft + queries)
METRICS = ["p1", "p5", "d1", "d3", "mrr"]
# amendment R0-A1 (12-12 15:xx, before any real generation; only FAKE dry outputs seen): org scope leaves ~10p headroom (Q0 R@5 89.5)
# and equal-weight RRF of short query lists hurt in the dry run -> primary = QX in the ALL-even-org scope (realistic, Q0 82.5).
PRIMARY = ("QX", "p5"); PRIMARY_SCOPE = "all"; SUCCESS_EST = 0.03
FORCE = '{"draft": "'                                # forced start of the assistant turn (JSON shape, saves tokens)
GEN_HEAD = ("아래 질문은 우리 조직의 업무에 관한 것입니다. 지금은 참고 문서가 없고, 답이 적힌 조직 문서를 검색기로 찾아야 합니다.\n"
            "1) draft: 질문에 대한 가장 그럴듯한 답을 한 문장으로 짧게 추측하세요. 거절하지 마세요.\n"
            "2) queries: 답이 적힌 문서 문단을 찾을 짧은 검색어를 최대 2개 쓰세요. 우리 조직 문서에서 쓰는 고유 명칭·용어·문서 이름을 넣으세요.\n"
            '출력은 JSON 한 줄만: {"draft": "...", "queries": ["...", "..."]}\n\n')
GEN_ASK = "JSON 한 줄로만 답하세요."


def P(*x):
    return os.path.join(OUTD["R0"], *x)


def jl(fn):
    return [json.loads(l) for l in open(fn, encoding="utf-8") if l.strip()] if os.path.exists(fn) else []


def wjl(fn, rows):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(fn + ".tmp", fn)
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()


# ================================================================ passages + BM25 (CPU)
SENT = re.compile(r"(?<=[.!?])\s+")


def units(text):
    """document -> [(section header, sentence)]: '#' lines are headers, list items / table rows / sentences are units; paragraph breaks kept as None"""
    out, head = [], ""
    for ln in text.split("\n"):
        s = ln.strip()
        if not s:
            out.append(None); continue
        if s.startswith("#"):
            head = s.lstrip("#").strip(); out.append(("#", head)); continue
        if re.fullmatch(r"\|?[\s:\-|]+\|?", s):  # table separator row
            continue
        if s.startswith(("-", "*", "|")) or re.match(r"\d+[.)]\s", s):
            out.append((head, s)); continue
        out += [(head, x.strip()) for x in SENT.split(s) if x.strip()]
    return out


def chunk_doc(text, max_sents=3, max_chars=320):
    """greedy packing inside a section: close at 3 sentences or 320 chars, or at a paragraph break once >= 2 sentences;
    a final 1-sentence remainder (< 80 chars) is merged into the previous passage of the same section"""
    out, cur, curh = [], [], ""

    def flush():
        if cur:
            out.append(dict(head=curh, sents=list(cur))); cur.clear()
    for u in units(text):
        if u is None:
            if len(cur) >= 2:
                flush()
            continue
        if u[0] == "#":
            flush(); curh = u[1]; continue
        cur.append(u[1])
        if len(cur) >= max_sents or sum(map(len, cur)) >= max_chars:
            flush()
    flush()
    merged = []
    for p in out:
        if merged and len(p["sents"]) == 1 and len(p["sents"][0]) < 80 and merged[-1]["head"] == p["head"] and len(merged[-1]["sents"]) < 4:
            merged[-1]["sents"] += p["sents"]
        else:
            merged.append(p)
    return merged


def toks(s):
    """Korean character bigrams inside whitespace tokens + the whitespace tokens themselves (prefixed), on mem_cdist.nrm text"""
    out = []
    for w in MC.nrm(s).split():
        out.append("w:" + w)
        out += [w] if len(w) == 1 else [w[i:i + 2] for i in range(len(w) - 1)]
    return out


class BM25:
    def __init__(s, ids, T):
        """ids = passage ids in this scope, T = token lists (same order)"""
        s.ids = ids; s.dl = [len(t) for t in T]; s.avg = sum(s.dl) / max(1, len(T)); s.post = collections.defaultdict(list)
        for i, t in enumerate(T):
            for w, c in collections.Counter(t).items():
                s.post[w].append((i, c))
        N = len(T); s.idf = {w: math.log(1 + (N - len(L) + 0.5) / (len(L) + 0.5)) for w, L in s.post.items()}

    def search(s, q, n=DEPTH):
        sc = collections.defaultdict(float)
        for w in set(toks(q)):
            if w in s.idf:
                for i, c in s.post[w]:
                    sc[i] += s.idf[w] * c * (K1 + 1) / (c + K1 * (1 - B + B * s.dl[i] / s.avg))
        return [s.ids[i] for i in sorted(sc, key=lambda i: (-sc[i], i))[:n]]


def ptext(p):
    return f"{p['title']}\n{p['head']}\n{p['text']}"


def load_index():
    fn = P("index.json.gz")
    if not os.path.exists(fn):
        fn = os.path.join(R0, "index.json.gz")
    return json.load(gzip.open(fn, "rt", encoding="utf-8"))


def x_styles(Po):
    """dev part x style per (fid, 'fwd1'|'fwd2'), reconstructed exactly as q4q_p6.gen_org (devx) tagged the examiner prompt"""
    FA = {e["fid"]: e for e in Po["S"]}; FA.update({e["fid"]: e for e in Po["C"]}); out = {}
    for d in sorted({e["d"] for e in FA.values()}):
        for i, e in enumerate(sorted([e for e in FA.values() if e["d"] == d], key=lambda e: e["fid"])):
            out[(e["fid"], "fwd1")] = STYLES[(i + d) % 4]; out[(e["fid"], "fwd2")] = STYLES[(i + d + 2) % 4]
    return out


def map_gold(PS, d, ev):
    """PS = the org's passages; -> (alternatives [[pid, ...]], method). Exact normalised containment in doc d, then any doc of the org,
    then two consecutive passages of doc d, then best sentence char-F1 >= 0.6 in doc d."""
    e = F.norm(ev)
    if len(e) < 6:
        return None, "ev_too_short"
    Pd = [p for p in PS if p["d"] == d]
    hit = [[p["pid"]] for p in Pd if e in F.norm(p["text"])]
    if hit:
        return hit, "exact"
    hit = [[p["pid"]] for p in PS if p["d"] != d and e in F.norm(p["text"])]
    if hit:
        return hit, "exact_other_doc"
    for a, b in zip(Pd, Pd[1:]):
        if e in F.norm(a["text"] + b["text"]):
            return [[a["pid"], b["pid"]]], "span2"
    best, bp = 0.0, None
    for p in Pd:
        for s in p["sents"]:
            v = MC.f1(list(e), list(F.norm(s)))
            if v > best:
                best, bp = v, p["pid"]
    return ([[bp]], f"charf1_{best:.2f}") if best >= 0.6 else (None, f"unmapped_f1_{best:.2f}")


def cmd_index(a):
    Pg, st = [], collections.Counter()
    for o in MC.TRAIN:
        D = MC.docs_of(o); T = F.titles(D)
        for d, txt in enumerate(D, 1):
            for k, c in enumerate(chunk_doc(txt)):
                Pg.append(dict(pid=len(Pg), org=o, d=d, k=k, title=T[d], head=c["head"], sents=c["sents"], text=" ".join(c["sents"])))
            st["docs"] += 1
    by_org = collections.defaultdict(list)
    for p in Pg:
        by_org[p["org"]].append(p)
    pool = P6M.load_pool()["orgs"]; rows, miss = [], collections.Counter(); meth = collections.Counter()
    xs = {o: x_styles(Po) for o, Po in pool.items()}
    FA = {(o, e["fid"]): e for o, Po in pool.items() for e in Po["S"] + Po["C"]}
    for r in P6M.dev_rows():
        if r["kind"] != "fwd":
            continue
        st["dev_fwd"] += 1; e = FA.get((r["org"], r["fid"]))
        if e is None:
            miss["no_pool_fact"] += 1; continue
        alts, how = map_gold(by_org[r["org"]], e["d"], e["ev"])
        meth[how.split("_")[0] if how.startswith(("charf1", "unmapped")) else how] += 1
        if alts is None:
            miss[how.split("_f1")[0]] += 1; continue
        style = H_STYLE.get(r["style"]) if r["part"] == "h" else xs[r["org"]].get((r["fid"], r["style"]))
        gd = sorted({Pg[i]["d"] for alt in alts for i in alt})
        rows.append(dict(rid=len(rows), org=r["org"], fid=r["fid"], grp=r["grp"], part=r["part"], style=style or "?", style_raw=r["style"],
                         q=r["q"], a=r["a"], f=e["f"], d=e["d"], title=e["title"], alts=alts, gold_docs=gd, map=how))
    lens = sorted(len(p["text"]) for p in Pg); ns = collections.Counter(len(p["sents"]) for p in Pg)
    st.update(passages=len(Pg), orgs=len(by_org), mapped=len(rows), unmapped=sum(miss.values()))
    meta = dict(created=time.strftime("%F %T"), orgs=sorted(by_org), stats=dict(st), map_methods=dict(meth), unmapped=dict(miss),
                passage_chars=dict(min=lens[0], median=lens[len(lens) // 2], max=lens[-1]), sents_per_passage=dict(sorted(ns.items())),
                bm25=dict(k1=K1, b=B, tokens="nrm words (w:) + char bigrams inside words", scope="org"),
                gold_alts_multi=sum(len(r["alts"]) > 1 for r in rows), gold_span2=sum(any(len(x) > 1 for x in r["alts"]) for r in rows))
    os.makedirs(OUTD["R0"], exist_ok=True)
    with gzip.open(P("index.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(dict(meta=meta, passages=Pg), f, ensure_ascii=False)
    sha = wjl(P("gold.jsonl"), rows)
    json.dump(meta, open(P("index_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"index: {len(by_org)} orgs, {st['docs']} docs, {len(Pg)} passages (chars median {meta['passage_chars']['median']}, sents {dict(sorted(ns.items()))})")
    print(f"gold: dev fwd rows {st['dev_fwd']}, mapped {len(rows)} ({100 * len(rows) / max(1, st['dev_fwd']):.1f}%), unmapped {dict(miss)}, methods {dict(meth)}, "
          f"styles {dict(collections.Counter(r['style'] for r in rows))}, sha256 {sha[:16]}")


# ================================================================ generation (GPU)
def parse_gen(txt):
    s = FORCE + (txt or ""); draft, queries, how = "", [], "fail"
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            j = json.loads(m.group(0)); draft = j.get("draft", ""); queries = j.get("queries", []); how = "json"
        except Exception:
            pass
    if how == "fail":
        md = re.search(r'"draft"\s*:\s*"((?:[^"\\\n]|\\.)*)"?', s)
        mq = re.search(r'"queries"\s*:\s*(.*)', s, re.S)
        draft = md.group(1) if md else ""
        queries = re.findall(r'"((?:[^"\\]|\\.)*)"', mq.group(1)) if mq else []
        tail = re.search(r'"([^"\]\n]+)$', mq.group(1)) if mq and mq.group(1).count('"') % 2 else None
        queries += [tail.group(1)] if tail else []  # query cut by the token limit: keep the partial string
        how = "regex" if (draft or queries) else "fail"
    if isinstance(queries, str):
        queries = [queries]
    queries = [str(x).strip() for x in (queries if isinstance(queries, list) else []) if str(x).strip()][:2]
    draft = str(draft).replace('\\"', '"').strip()[:200]
    if how == "fail":
        draft = (txt or "").split("\n")[0].strip().strip('"{}')[:200]; how = "raw"
    return dict(draft=draft, queries=queries, parse=how)


def head_for(arm, o, titles):
    if arm != "B0gT":
        return GEN_HEAD
    return GEN_HEAD + "우리 조직 문서 목록:\n" + "\n".join(f"- {t}" for _, t in sorted(titles[o].items())) + "\n\n"


def cmd_gen(a):
    import torch
    import q4_lora as Q
    from peft import PeftModel
    rows = jl(P("gold.jsonl")); assert rows, "run index first"
    if a.limit:
        rows = rows[:a.limit]
    arms = a.arms.split(","); todo = [x for x in arms if a.redo or not os.path.exists(P(f"gen_{x}.jsonl"))]
    if not todo:
        return print("nothing to do")
    titles = {o: F.titles(MC.docs_of(o)) for o in sorted({r["org"] for r in rows})}
    tok = Q.Tok(Q.MODEL); devs = Q.setup_devices(a); d0 = torch.device(devs[0])
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, False, offload=a.offload, resident=a.resident); Q.log("r0 loaded", st, Q.gpu_peaks())
    adapter = _paths.xp(a.adapter)
    assert os.path.exists(os.path.join(adapter, "adapter_config.json")), f"no adapter at {adapter}"
    pm = PeftModel.from_pretrained(model, adapter, adapter_name="P7"); core = pm.base_model.model; core.eval()

    @torch.no_grad()
    def last_logits():
        ids = tok.ids(tok.pre + GEN_HEAD + "질문: 우리 조직의 야간 근무 인원은?\n" + GEN_ASK + tok.post + FORCE)
        return core.lm_head(core.model(input_ids=torch.tensor([ids], device=d0)).last_hidden_state[:, -1]).float()
    with pm.disable_adapter():
        l0 = last_logits()
    pm.set_adapter("P7"); l1 = last_logits(); gap = (l0 - l1).abs().max().item()
    Q.log(f"r0 adapter check: max |logit(base) - logit(P7)| = {gap:.4f}")
    assert gap > 1e-3, "adapter switch has no effect (wrong adapter or not applied)"
    sfx = lambda q: tok.ids("질문: " + q + "\n" + GEN_ASK + tok.post + FORCE)

    def run(arm):
        t0 = time.time(); out = [None] * len(rows)
        groups = [(None, list(range(len(rows))))] if arm != "B0gT" else [(o, [i for i, r in enumerate(rows) if r["org"] == o]) for o in titles]
        for o, idx in groups:
            c, _ = Q.prefill(core, tok.ids(tok.pre + head_for(arm, o, titles)), d0)
            for i, g in zip(idx, Q.ragged(core, tok, d0, c, [sfx(rows[i]["q"]) for i in idx], max_new=a.max_new, bs=a.bs)):
                out[i] = (tok.text(g), len(g))
            del c; torch.cuda.empty_cache()
        res = []
        for r, (txt, n) in zip(rows, out):
            res.append(dict(rid=r["rid"], org=r["org"], fid=r["fid"], part=r["part"], style=r["style"], q=r["q"], raw=txt, n_new=n,
                            hit_max=n >= a.max_new, **parse_gen(txt)))
        sec = time.time() - t0; sha = wjl(P(f"gen_{arm}.jsonl"), res)
        meta = dict(arm=arm, adapter=None if arm.startswith("B0g") else adapter, rows=len(res), sec=round(sec), s_per_row=round(sec / max(1, len(res)), 3),
                    max_new=a.max_new, bs=a.bs, prompt=dict(head=GEN_HEAD, ask=GEN_ASK, force=FORCE), parse=dict(collections.Counter(x["parse"] for x in res)),
                    hit_max=sum(x["hit_max"] for x in res), adapter_check_gap=round(gap, 4), peak=Q.gpu_peaks(), sha256=sha, fake=False)
        json.dump(meta, open(P(f"gen_{arm}.meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        Q.log(f"r0 gen {arm}: {len(res)} rows {sec:.0f}s ({meta['s_per_row']} s/row) parse {meta['parse']} hit_max {meta['hit_max']}")
    for arm in todo:
        if arm in ("B0g", "B0gT"):
            with pm.disable_adapter():
                run(arm)
        elif arm == "P7":
            pm.set_adapter("P7"); run(arm)
        else:
            sys.exit(f"unknown arm {arm}")
    with open(os.path.join(RUN, "ENGINE_MANIFEST.txt"), "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} q4q_r0 gen {','.join(todo)} -> {OUTD['R0']} : HF bf16 dense, adapter {adapter}, greedy {a.max_new}\n")


def cmd_fake_gen(a):
    assert a.dry, "fake-gen only with --dry"
    rows = jl(P("gold.jsonl")) or jl(os.path.join(R0, "gold.jsonl")); assert rows, "run index first"
    rng = random.Random("r0-fake")
    for arm in ("B0g", "P7"):
        res = []
        for r in rows:
            w = r["q"].split(); qs = [" ".join(w[:3])] if len(w) > 3 else []
            if arm == "P7" and rng.random() < 0.30:
                qs = (qs + [r["title"]])[-2:]
            res.append(dict(rid=r["rid"], org=r["org"], fid=r["fid"], part=r["part"], style=r["style"], q=r["q"], raw="FAKE", n_new=0, hit_max=False,
                            draft=" ".join(w[-3:]), queries=qs, parse="fake"))
        wjl(P(f"gen_{arm}.jsonl"), res)
        json.dump(dict(arm=arm, fake=True, rows=len(res), note="FAKE dry-run generations (no model)"), open(P(f"gen_{arm}.meta.json"), "w"), indent=1)
    print(f"FAKE gen_B0g / gen_P7 written to {OUTD['R0']} ({len(rows)} rows)")


# ================================================================ scoring (CPU)
def rrf(lists):
    if len(lists) == 1:
        return lists[0]
    sc = collections.defaultdict(float)
    for L in lists:
        for k, pid in enumerate(L):
            sc[pid] += 1.0 / (RRF_K + k + 1)
    return sorted(sc, key=lambda p: (-sc[p], p))


def row_metrics(rank, r, PD):
    pos = {p: k for k, p in enumerate(rank)}
    ranks = [max(pos.get(p, 10 ** 6) for p in alt) for alt in r["alts"]]; best = min(ranks)  # all passages of an alternative needed
    docs = []
    for p in rank:
        if PD[p] not in docs:
            docs.append(PD[p])
    dpos = min([docs.index(d) for d in r["gold_docs"] if d in docs] or [10 ** 6])
    return dict(p1=float(best < 1), p5=float(best < TOPK), d1=float(dpos < 1), d3=float(dpos < 3), mrr=1.0 / (best + 1) if best < 10 else 0.0)


def boot(D, keys, n, seed):
    """D [N, M] paired differences; keys = cluster id per row. org: resample clusters, then rows within each drawn cluster;
    fact: resample fact clusters (rows of one fact stay together). -> (lo95, hi95) arrays"""
    import numpy as np
    rng = np.random.default_rng(seed); G = collections.defaultdict(list)
    for i, k in enumerate(keys):
        G[k].append(i)
    G = [np.array(v) for v in G.values()]; res = np.empty((n, D.shape[1]))
    for b in range(n):
        pick = rng.integers(0, len(G), len(G))
        idx = np.concatenate([G[j][rng.integers(0, len(G[j]), len(G[j]))] for j in pick])
        res[b] = D[idx].mean(0)
    return np.percentile(res, 2.5, axis=0), np.percentile(res, 97.5, axis=0)


def boot_fact(D, keys, n, seed):
    import numpy as np
    rng = np.random.default_rng(seed); u = {k: i for i, k in enumerate(dict.fromkeys(keys))}; g = np.array([u[k] for k in keys])
    S = np.zeros((len(u), D.shape[1])); np.add.at(S, g, D); C = np.bincount(g, minlength=len(u)).astype(float); res = []
    for s in range(0, n, 250):
        pick = rng.integers(0, len(u), (min(250, n - s), len(u)))
        res.append(S[pick].sum(1) / C[pick].sum(1)[:, None])
    res = np.concatenate(res)
    return np.percentile(res, 2.5, axis=0), np.percentile(res, 97.5, axis=0)


def cmd_score(a):
    import numpy as np
    I = load_index(); PG = I["passages"]; PD = {p["pid"]: (p["org"], p["d"]) for p in PG}; T = {p["pid"]: toks(ptext(p)) for p in PG}
    rows = jl(P("gold.jsonl")) or jl(os.path.join(R0, "gold.jsonl")); assert rows, "run index first"
    G = {}
    for arm in ("B0g", "P7", "B0gT"):
        g = jl(P(f"gen_{arm}.jsonl"))
        if g:
            if [(x["rid"], x["q"]) for x in g] != [(r["rid"], r["q"]) for r in rows]:
                sys.exit(f"gen_{arm} rows do not align with gold.jsonl (rid, q)")
            G[arm] = g
    if "B0g" not in G or "P7" not in G:
        sys.exit("need gen_B0g.jsonl and gen_P7.jsonl")
    fake = any(json.load(open(P(f"gen_{x}.meta.json"))).get("fake") for x in G if os.path.exists(P(f"gen_{x}.meta.json")))
    out = dict(meta=dict(fake=fake, rows=len(rows), topk=TOPK, rrf_k=RRF_K, depth=DEPTH, index=I["meta"]["stats"], primary=PRIMARY,
                         success=f"P7-B0g >= +{100 * SUCCESS_EST:.0f}p and org-cluster lo95 > 0"), scopes={})
    for scope in ("org", "all"):
        idx = collections.defaultdict(list)
        for p in PG:
            idx[p["org"] if scope == "org" else "*"].append(p["pid"])
        BM = {k: BM25(v, [T[i] for i in v]) for k, v in idx.items()}
        PDs = {p: (d if scope == "all" else d[1]) for p, d in PD.items()}
        rows_s = [dict(r, gold_docs=[((r["org"], d) if scope == "all" else d) for d in r["gold_docs"]]) for r in rows]
        cache = {}

        def srch(o, q):
            k = (o, q)
            if k not in cache:
                cache[k] = BM[o if scope == "org" else "*"].search(q)
            return cache[k]
        M = {}  # (cond, arm) -> per-row metric dicts
        M[("Q0", "-")] = [row_metrics(srch(r["org"], r["q"]), r, PDs) for r in rows_s]
        for arm, g in G.items():
            for c in CONDS:
                res = []
                for r, x in zip(rows_s, g):
                    if c == "QX":
                        res.append(row_metrics(srch(r["org"], " ".join([r["q"], r["q"], x["draft"] or ""] + list(x["queries"]))), r, PDs)); continue
                    qs = [r["q"]] + ([x["draft"]] if c in ("QD", "QDQ") and x["draft"] else []) + (x["queries"] if c in ("QQ", "QDQ") else [])
                    res.append(row_metrics(rrf([srch(r["org"], q) for q in qs]), r, PDs))
                M[(c, arm)] = res
        mean = lambda L, sel=None: {m: round(sum(x[m] for i, x in enumerate(L) if sel is None or sel(i)) / max(1, sum(1 for i in range(len(L)) if sel is None or sel(i))), 4) for m in METRICS}
        S = dict(levels={f"{c}|{arm}": mean(L) for (c, arm), L in M.items()},
                 by_style={f"{c}|{arm}": {s: mean(L, lambda i, s=s: rows[i]["style"] == s)["p5"] for s in STYLES} for (c, arm), L in M.items()})
        if scope == "org":
            S["by_part_grp"] = {f"{c}|{arm}": {f"{k}={v}": mean(L, lambda i, k=k, v=v: rows[i][k] == v)["p5"] for k, vs in (("part", "hx"), ("grp", "SC")) for v in vs}
                                for (c, arm), L in M.items()}
        # paired differences P7 - B0g (and exploratory P7 - B0gT, arm - Q0)
        orgk = [r["org"] for r in rows]; factk = [(r["org"], r["fid"]) for r in rows]; nb = a.boot if scope == PRIMARY_SCOPE else max(1000, a.boot // 5)
        S["diff"] = {}
        pairs = [("P7", "B0g")] + ([("P7", "B0gT")] if "B0gT" in G else [])
        for x, y in pairs:
            cols = [(c, m) for c in CONDS for m in METRICS]
            D = np.array([[M[(c, x)][i][m] - M[(c, y)][i][m] for c, m in cols] for i in range(len(rows))])
            lo, hi = boot(D, orgk, nb, 0); flo, fhi = boot_fact(D, factk, nb, 1)
            for j, (c, m) in enumerate(cols):
                S["diff"][f"{x}-{y}|{c}|{m}"] = dict(est=round(float(D[:, j].mean()), 4), org_lo95=round(float(lo[j]), 4), org_hi95=round(float(hi[j]), 4),
                                                     fact_lo95=round(float(flo[j]), 4), fact_hi95=round(float(fhi[j]), 4))
            if scope == PRIMARY_SCOPE:
                c, m = PRIMARY; j = cols.index(PRIMARY); S.setdefault("diff_style", {})[f"{x}-{y}"] = {}
                for s in STYLES:
                    sel = [i for i, r in enumerate(rows) if r["style"] == s]
                    if len(sel) >= 20:
                        lo_s, hi_s = boot(D[sel][:, [j]], [orgk[i] for i in sel], max(1000, nb // 5), 2)
                        S["diff_style"][f"{x}-{y}"][s] = dict(n=len(sel), est=round(float(D[sel, j].mean()), 4), org_lo95=round(float(lo_s[0]), 4), org_hi95=round(float(hi_s[0]), 4))
        for arm in G:  # exploratory: does generated search text help at all vs the plain question?
            D = np.array([[M[(c, arm)][i]["p5"] - M[("Q0", "-")][i]["p5"] for c in CONDS] for i in range(len(rows))]); lo, hi = boot(D, orgk, max(1000, nb // 5), 3)
            for j, c in enumerate(CONDS):
                S["diff"][f"{arm}-Q0|{c}|p5"] = dict(est=round(float(D[:, j].mean()), 4), org_lo95=round(float(lo[j]), 4), org_hi95=round(float(hi[j]), 4))
        out["scopes"][scope] = S
    diag = {}
    for arm, g in G.items():
        diag[arm] = dict(parse=dict(collections.Counter(x["parse"] for x in g)), mean_queries=round(sum(len(x["queries"]) for x in g) / len(g), 3),
                         empty_draft=sum(not x["draft"] for x in g), hit_max=sum(bool(x.get("hit_max")) for x in g),
                         draft_has_value=round(sum(P6M.kf_in(x["draft"], r["f"]) for x, r in zip(g, rows)) / len(g), 4),
                         queries_have_value=round(sum(P6M.kf_in(" ".join(x["queries"]), r["f"]) for x, r in zip(g, rows)) / len(g), 4))
    out["diagnostics"] = diag
    pr = out["scopes"][PRIMARY_SCOPE]["diff"][f"P7-B0g|{PRIMARY[0]}|{PRIMARY[1]}"]
    out["verdict"] = dict(primary=pr, success=bool(pr["est"] >= SUCCESS_EST and pr["org_lo95"] > 0),
                          note="dev facts were all trained by P7: studied-org benefit, not generalisation")
    json.dump(out, open(P("score.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_report(out)


def write_report(out):
    p = lambda v: f"{100 * v:5.1f}"; d = lambda v: f"{100 * v:+5.1f}"; L = []
    if out["meta"]["fake"]:
        L += ["#" * 70, "# FAKE DRY RUN - generations are trivial placeholders, NOT model output. Do not interpret.", "#" * 70]
    m = out["meta"]; L.append(f"R0 retrieval (P9): {m['rows']} dev forward rows, budget top-{m['topk']} passages, RRF k={m['rrf_k']}, BM25 depth {m['depth']}; index {m['index']}")
    L.append("CAVEAT: every dev fact was in P7's training data -> this measures the studied-org benefit, not generalisation to unseen facts.")
    for scope, S in out["scopes"].items():
        L.append(f"\n== scope {scope} ({'org own documents' if scope == 'org' else 'all even-org documents'}{' = PRIMARY' if scope == PRIMARY_SCOPE else ', exploratory'}): levels  pR@1 pR@5 dR@1 dR@3 MRR@10")
        for k, v in S["levels"].items():
            L.append(f"  {k:10s} {p(v['p1'])} {p(v['p5'])} {p(v['d1'])} {p(v['d3'])} {p(v['mrr'])}")
        if scope == "org":
            L.append("  passage R@5 by style: " + " ".join(f"{s:>7s}" for s in STYLES))
            for k, v in S["by_style"].items():
                L.append(f"  {k:10s}            " + " ".join(f"{p(v[s]):>7s}" for s in STYLES))
        L.append(f"  paired differences: est [org-cluster 95%] [fact-cluster 95%]")
        for k, v in S["diff"].items():
            if scope == "org" or k.endswith("|p5"):
                L.append(f"  {k:24s} {d(v['est'])} [{d(v['org_lo95'])}, {d(v['org_hi95'])}]" + (f" [{d(v['fact_lo95'])}, {d(v['fact_hi95'])}]" if "fact_lo95" in v else ""))
        for pair, st in S.get("diff_style", {}).items():
            L.append(f"  {pair} {PRIMARY[0]} pR@5 by style: " + "; ".join(f"{s} n={v['n']} {d(v['est'])} [{d(v['org_lo95'])}, {d(v['org_hi95'])}]" for s, v in st.items()))
    L.append("\n== generation diagnostics")
    for arm, v in out["diagnostics"].items():
        L.append(f"  {arm:5s} {json.dumps(v, ensure_ascii=False)}")
    v = out["verdict"]; pr = v["primary"]
    L.append(f"\nPRIMARY (pre-registered) P7-B0g {PRIMARY[0]} passage R@5: {d(pr['est'])}p org-cluster 95% [{d(pr['org_lo95'])}, {d(pr['org_hi95'])}] "
             f"-> {'SUCCESS' if v['success'] else 'NOT MET'} (rule: >= +3p and lo95 > 0)" + ("  [FAKE]" if out["meta"]["fake"] else ""))
    txt = "\n".join(L); print(txt); open(P("report.txt"), "w", encoding="utf-8").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["index", "gen", "score", "fake-gen"])
    ap.add_argument("--dry", action="store_true", help="outputs under ~/eag_runs/q4lora/r0_dry")
    ap.add_argument("--arms", default="B0g,P7", help="gen: B0g,P7 (+ B0gT = base with document titles, optional)")
    ap.add_argument("--adapter", default=ADAPTER_P7); ap.add_argument("--max_new", type=int, default=96); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="gen: first N rows only (smoke)"); ap.add_argument("--redo", action="store_true")
    ap.add_argument("--one_gpu", action="store_true"); ap.add_argument("--offload", action="store_true"); ap.add_argument("--resident", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="gen: start although GPUs look busy (only when the owners agreed)")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    if a.dry:
        OUTD["R0"] = R0 + "_dry"
    os.makedirs(OUTD["R0"], exist_ok=True)
    dict(index=cmd_index, gen=cmd_gen, score=cmd_score, **{"fake-gen": cmd_fake_gen})[a.cmd](a)


if __name__ == "__main__":
    main()
