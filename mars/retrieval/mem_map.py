"""Address-map experiment: can a 0.8B model hold a coarse-to-fine MAP of the 44 documents in its weights, so that a question in
any wording (exact / keyword / vague) makes it emit the address of the passage that holds the answer?  Setup as mem_lab.py
(LoRA r32 all-linear, loss only at the label positions, same prompt wrapper).  Decisive control: the same tree shape with the
passages placed at random (`rand`) against the tree built from meaning (`sem`); `doc` is the tree the documents already have.
Address = "[a-b-cc]" (level 1 - level 2 - index inside the level-2 node), every digit one token, fixed length per table.
  build  [--k1 8 --k2 8 --seed 0 --layer -1 --maxtok 1024 --limit N]   passages embedded by the base model itself (mean-pooled hidden state),
         size-capped k-means twice, leaf index by distance to the centroid -> map.json (tables sem / rand / doc) + map.npz
  train  --arm sem|rand|doc --fmt addr|addr_ans [--passes 10 --r 32 --lr 2e-4 --tag T --dev-per-chunk 1 --eval]
         question -> "[address]" (or "[address] answer"); --dev-per-chunk items of every passage are held out (same for all arms)
  eval   --tag T    dev items, maptest questions (another author), 300 training questions: trie-constrained greedy (g), beam 4
         (b1 = its top, b4 = right one anywhere in the beam), free generation (free: valid = an existing address); accuracy at
         level 1 / level 2 / leaf / document (address -> passage -> its document), l1_miss = level 1 right among the leaf
         misses (rand: chance by construction), each with the chance of a random valid leaf; by type, author, and whether the
         test author also wrote that passage's training questions (src=same|diff); unrelated_text_loss as mem_lab (base 2.991)
  ref    no training: question embedded the same way -> nearest centroid level by level in the sem tree (cent), nearest
         passage (nn, nn4 = in the top 4), BM25 top-1 / top-4.  l1 / l2 are read in the sem tree; leaf and doc compare with any arm
  summary           one table over all res_*.json
--dir D keeps a run apart (CPU smoke test), --maptest D reads the test questions from another folder, --limit N = tiny subset.
  python mem_map.py build   |   python mem_map.py train --arm sem --fmt addr --tag sem --eval   |   python mem_map.py ref
--corpus synth (give it to EVERY command): the 240 invented documents in 30 domains (synth/chunks, synth/train), everything under
  ~/eag_runs/mem/map_synth, k1 8 / k2 6.  Its `doc` table is the human-made folder map: level 1 = the true domain (two digits),
  level 2 = document inside the domain, level 3 = passage.  Its test questions (synth/questions) name DOCUMENTS, not passages:
  doc = the address's passage lies in a gold document (any of them for a list), dom = in the right domain (sDDD), l1 / l2 = the
  address starts like some passage of a gold document, no leaf, l1_miss = l1 right among the doc misses; src = question author
  same|diff as the document's author (manifest.json).  build also prints how pure the tree's nodes are in domain and document.
eval / ref also split by the language of the gold passage when the corpus has both (real: 16 of 44 documents are English, every
  question Korean): groups lang=ko|en and lang=..|type=..; summary adds the rows maptst-ko.  ref --no-lm writes res_ref_nolm.json.
build --emb tfidf [--svd 256] --dir D: the tree from word statistics instead of the model's own states (the tokens BM25 uses, tf-idf,
  SVD to 256 dims, then the same balanced k-means); no model is loaded.  `ref --dir D` reads this from the map and embeds the
  questions the same way (cent / nn rows; no model).  `ref --no-lm` on a model-embedding map gives the BM25 rows only.
train, against overfitting to the question writer's phrasing and against forgetting language (all off by default, both corpora):
  --text-aug K  K more examples per passage and pass: a piece of the passage itself (sentence / 2-5 distinctive words / heading
                path + words, drawn again every pass) -> its address.  Filing the document, not imitating questions.
  --replay R    a fraction R of ALL label tokens is plain next-token prediction on unrelated text (128-token windows, spread
                evenly over the steps; never the 200 texts of unrelated_text_loss nor other pieces of their documents)
  --qdrop F     only a fraction F of each passage's training questions (0 = none: text-aug alone)
  --passes counts passes over the address examples (questions + text-aug); replay tokens come on top.
round 2, against an address keyed to the surface form of the training questions (all off by default, combinable, both corpora):
  --label words (= --arm words)  the address in words the model can read: "[document title > heading path]" (synth "[domain > title
                > heading]", " #k" where needed); levels = the doc table (group or domain / document / passage)
  --recall K    the assistant first writes the passage's K most distinctive words: "열쇠말: w1, w2 →[3-5-07]".  eval lets the model
                write its words freely, then decodes the address after them; res["recall"] = arrow written / its words are in the
                gold passage / are the trained words
  --recite R    R more examples per passage and pass, the reverse binding: "[address] 이 자리의 내용을 말하세요." -> 1-3 sentences of it (<= 48 tokens)
  --qnoise P    every pass each training question is, with probability P, cut (20-40% of words) / stripped of endings / shuffled /
                robbed of the passage's distinctive words ('그것')
  --extra-train DIR [--extra-only-personas 1,2]  more training questions (never dev);  --qcap N  at most N questions per passage
  --rowcap N    label rows per backward pass (memory); 256 by itself with words / recall / recite, else off
  budget        prints the examples and token counts `train` would use with the same flags (no model)
the price of a map, in bits (--bits on train and/or eval; off by default):
  train --bits  the first pass as a code: bits every address token cost before it was learned, per level -> preq (bits to LEARN)
  eval --bits   teacher-forced -log2 p of the gold address given the question, split by the level each token decides (l1 / l2 /
                leaf), over the whole vocabulary and among the tokens the trie allows (bits to USE; a random valid leaf costs
                log2 N); and what is left per passage on its own training questions + text pieces (bits left after training)
  remap --tag T --out DIR [--levels 1|2|both --cap 1.25]   'sleep': every passage moves to the level-1 / level-2 node the trained
                model itself finds cheapest for it (mean log-prob over its questions and text pieces, balanced); DIR gets the
                reorganised map (table sem, + a new rand control), then `train --dir DIR` learns it from scratch
  remap --mode hidden|confusion [--probe-seed 1 --probes 16 --no-div]   (--mode bits = the above, the default) the new tree from
                probes the adapter never trained on: fresh text pieces (+ synth/train_div questions; never dev / test).
                hidden [--hlayer L]: passages clustered by the adapter's hidden state where it is about to write level 1;
                confusion [--cbeam 1 --sdim 32]: by which passages the adapter's routing mixes up (spectral embedding of the
                symmetrised confusion counts); both then the balanced k-means of build
  eval --tag T --twostage [--ts-level 1|2|both]   the map as a region filter in front of BM25: the adapter's top 1 / 2 / 4 level-1
                (level-1+2) nodes, BM25 inside them, + lambda * log p(node) (0 / 0.5 / 1 / 2; all reported, nothing picked), next to
                BM25 alone, the adapter alone and BM25 inside the gold node; stage 1 cached in ts_cache_<tag>.json (then no
                model is needed), result ts_res_<tag>.json.  Replaces the normal eval for that call
  eval --tag T --search [--sa 2 --sb 2 --sk 8 --ptok 700 --jbs 16 --max-q N --ssets maptest,dev --stools map,bm25,tfidf,lmemb
                --sth 0 --sbonus 0.5 --sask where,word]   skim (top level-1 nodes), look (top level-2 nodes, K passages), check (the
                BASE model reads each candidate: yes/no and question likelihood), go back / widen when the check is weak, ask a
                simulated user when it is still weak; several tools pooled; against adapter greedy, BM25, BM25 top-K re-checked
                and the gold-among-candidates bound.  See search().  Cache search_cache_<tag>.json, result search_res_<tag>.json
the material's own units and hierarchy as the map (all off by default):
  build --tree native   + table `native`: synth organisation (domain) > document (title) > passage (section heading, else its first
                words); real source folder > document (first heading) > passage (section heading).  Unbalanced (variable fan-out; the
                trie decoder takes any).  Also the path words (M["names"]: <= 20 characters a part, ' #2' where siblings would read
                the same), tree statistics, and M["units"]: every level-1 node / document / passage with its content card (cards.py;
                new group cards made where needed) and one held-out paraphrase of the card (cards.paraphrase, Claude haiku, cached in
                memwork/cards_para_<corpus>.json).  Needs no model with --emb tfidf
  train --arm native [--label digits|path] [--unit-cards N]   --label path: "[보안팀 > 접근권한 관리 규정 > 3. 예외 승인]" (implies
                --arm native).  --unit-cards N: N examples per unit and pass each way, "[address of the unit] 이 위치에 있는 내용은?" ->
                its card and "card 이 내용이 있는 위치는?" -> the unit's address (a level-1 / level-2 unit: the beginning, closed by ']')
  eval --unitprobe      (also on train --eval) per level: address -> card (generated, char-F1), card / held-out paraphrase -> address
                (constrained among that level's units), the paraphrase as a plain question -> passage address; res["unitprobe"]
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, contextlib, glob, json, math, os, random, re, sys, time
pass  # MARS: code dirs are put on sys.path by _paths
import numpy as np, torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
from common import chunks, norm, toks, BM25, HERE
from mem_lab import tok, enc, END, ids_of, unrelated, MODEL, D, TITLE, W as MEM

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.bfloat16 if DEV == "cuda" else torch.float32
if DEV == "cpu":  # CPU smoke test: the installed causal_conv1d / fla kernels are GPU-only; hiding them makes the model take its plain PyTorch path
    sys.modules["causal_conv1d"] = sys.modules["fla"] = None
astr = lambda ad, wd: "[" + "-".join(f"{x:0{w}d}" for x, w in zip(ad, wd)) + "]"
core_of = lambda m: m.base_model.model if hasattr(m, "peft_config") else m  # the causal LM under a PEFT wrapper
pct = lambda xs: round(sum(xs) / max(1, len(xs)) * 100, 1)
unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-9)
base = lambda: AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT).to(DEV)
sub = lambda a, tr: random.Random(1).sample(tr, min(a.limit, len(tr))) if a.limit else tr  # --limit: the same few training questions in train and eval
SYN = os.path.join(HERE, "synth"); synth = lambda a: getattr(a, "corpus", "real") == "synth"; dom = lambda d: d[:4]  # s003_5.md -> s003
jl = lambda pat: [json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f, encoding="utf-8") if l.strip()]


def passages(a):
    """chunk id -> dict(head, text)"""
    if synth(a):
        return {j["chunk"]: j for j in jl(os.path.join(SYN, "chunks", "*.jsonl"))}
    return {c["id"]: c for d, t in D.items() for c in chunks(t, d)}


def train_lines(a):
    """one dict per passage: chunk, doc, src, items [{t, q, a}]"""
    return jl(os.path.join(SYN, "train", "*.jsonl") if synth(a) else os.path.join(MEM, "elab_all.jsonl"))


def pad(seqs, fill):
    L = max(len(s) for s in seqs)
    return torch.tensor([[fill] * (L - len(s)) + list(s) for s in seqs]).to(DEV), torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs]).to(DEV)


@torch.no_grad()
def embed(model, texts, layer, maxtok=1024, bs=8):
    """mean-pooled hidden state of `layer` over the text's own tokens (no prompt, no external embedder)"""
    out = [None] * len(texts); order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; x, m = pad([ids_of(texts[j])[:maxtok] for j in idx], tok.pad_token_id)
        h = model(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states[layer].float()
        e = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        for j, v in zip(idx, e.cpu().numpy()):
            out[j] = v
    return np.stack(out)


def tfidf_rows(texts, ix, idf):
    A = np.zeros((len(texts), len(idf)), np.float32)
    for i, t in enumerate(texts):
        for w, f in collections.Counter(toks(t)).items():
            if w in ix:
                A[i, ix[w]] = (1 + math.log(f)) * idf[ix[w]]
    return unit(A)


def tfidf_fit(texts, dim):
    """--emb tfidf: BM25's tokens (words + Korean character pairs, common.toks), (1 + log tf) x idf, rows L2-normalised, exact
    truncated SVD (through the passage-by-passage Gram matrix, numpy only) -> unit vectors + what embeds a question the same way"""
    df = collections.Counter(w for t in texts for w in set(toks(t))); vocab = sorted(df); ix = {w: i for i, w in enumerate(vocab)}; n = len(texts)
    idf = np.array([math.log((1 + n) / (1 + df[w])) + 1 for w in vocab], np.float32); A = tfidf_rows(texts, ix, idf)
    w, U = np.linalg.eigh((A @ A.T).astype(np.float64)); top = np.argsort(-w)[:max(1, min(dim, n - 1))]; U = U[:, top]; U = U * np.sign(U[np.abs(U).argmax(0), range(U.shape[1])])
    comp = (A.T @ U / np.sqrt(np.maximum(w[top], 1e-12))).astype(np.float32)  # vocabulary x dim: the right singular vectors
    return unit(A @ comp), dict(vocab=np.array(vocab), idf=idf, comp=comp)


def tfidf_embed(texts, Z):
    ix = {w: i for i, w in enumerate(Z["vocab"].tolist())}
    return np.concatenate([unit(tfidf_rows(texts[i:i + 256], ix, Z["idf"]) @ Z["comp"]) for i in range(0, len(texts), 256)])


def bkm(X, k, seed, slack=1.25, iters=30):
    """spherical k-means (k-means++ start), then size-capped reassignment: no cluster above ceil(n / k * slack)"""
    n = len(X); k = min(k, n); R = np.random.RandomState(seed); C = [X[R.randint(n)]]
    for _ in range(k - 1):
        d = np.clip(1 - np.max(X @ np.array(C).T, 1), 0, None) ** 2
        C.append(X[R.choice(n, p=d / d.sum()) if d.sum() > 0 else R.randint(n)])
    C = np.array(C); cap = math.ceil(n / k * slack)
    for it in range(iters + 5):
        S = X @ C.T
        if it < iters:
            lab = S.argmax(1)
        else:  # the passages with most to lose choose first; each takes its nearest cluster that still has room
            top = np.sort(S, 1); lab = np.zeros(n, int); room = [cap] * k
            for i in np.argsort(-(top[:, -1] - (top[:, -2] if k > 1 else 0)), kind="stable"):
                j = next(j for j in np.argsort(-S[i]) if room[j]); lab[i] = j; room[j] -= 1
        C = np.array([unit(X[lab == j].mean(0)) if (lab == j).any() else C[j] for j in range(k)])
    return lab, C


def build(a):
    os.makedirs(a.dir, exist_ok=True)
    CH = passages(a)
    seen = collections.Counter(j["chunk"] for j in train_lines(a))
    ids = sorted((c for c in seen if c in CH), key=lambda c: (c.split("#")[0], int(c.split("#")[1])))
    print(f"passages with training items {len(ids)} (lines {sum(seen.values())}, several lines for one passage {sum(v > 1 for v in seen.values())}, unknown ids {sum(c not in CH for c in seen)})")
    if a.limit:
        ids = ids[::max(1, len(ids) // a.limit)][:a.limit]
    DOC = {c: c.split("#")[0] for c in ids}; n = len(ids); t0 = time.time()
    extra = {}
    if a.emb == "tfidf":  # no model: the words and character pairs BM25 uses, tf-idf, SVD
        X, extra = tfidf_fit([f"{CH[c]['head']}\n{CH[c]['text']}" for c in ids], a.svd); mu = np.zeros(X.shape[1])
        print(f"tf-idf + SVD: {n} passages, vocabulary {len(extra['vocab'])}, dim {X.shape[1]}, {time.time() - t0:.0f}s", flush=True)
    else:
        model = base().eval()
        E = embed(model, [f"{CH[c]['head']}\n{CH[c]['text']}" for c in ids], a.layer, a.maxtok); mu = E.mean(0); X = unit(E - mu)  # centred: raw LM states share one big direction
        print(f"embedded {n} passages, layer {a.layer}, dim {X.shape[1]}, {time.time() - t0:.0f}s", flush=True)
    l1, C1 = bkm(X, a.k1, a.seed); sem = {}; C2 = np.zeros((len(C1), a.k2, X.shape[1]), np.float32)
    for i in range(len(C1)):
        m = np.where(l1 == i)[0]; l2, c2 = bkm(X[m], a.k2, a.seed + 1 + i); C2[i, :len(c2)] = c2
        for j in range(len(c2)):
            mm = m[l2 == j]
            for r, p in enumerate(mm[np.argsort(-(X[mm] @ c2[j]), kind="stable")]):
                sem[ids[p]] = [i, j, r]
    R = random.Random(a.seed); perm = ids[:]; R.shuffle(perm); rand = {p: sem[c] for c, p in zip(ids, perm)}  # same address set, passages permuted
    # doc table: documents clustered into k1 groups by their mean passage embedding (cap = ceil(docs / k1)), document inside the
    # group by file order, passage by its order in the document
    dl = sorted(set(DOC.values())); g, _ = bkm(unit(np.stack([X[[i for i, c in enumerate(ids) if DOC[c] == d]].mean(0) for d in dl])), a.k1, a.seed + 99, slack=1.0)
    pos = {d: [int(g[i]), int(sum(g[:i] == g[i]))] for i, d in enumerate(dl)}; rank = collections.Counter(); doc = {}
    if synth(a):  # the human-made folder map: true domain, then the document inside the domain (file order)
        pos = {d: [int(dom(d)[1:]), sum(dom(e) == dom(d) for e in dl[:i])] for i, d in enumerate(dl)}
    for c in ids:
        doc[c] = pos[DOC[c]] + [rank[DOC[c]]]; rank[DOC[c]] += 1
    T = dict(sem=sem, rand=rand, doc=doc); M = dict(args=vars(a), chunks=ids, doc=DOC, tables=T, widths={}, hist={})
    if getattr(a, "tree", "") == "native":  # + the hierarchy the material already has (folder / file / section)
        T["native"], M["names"], NG = native_tree(a, ids, DOC, CH); M["leaf_src"] = native_tree.src
    for arm, t in T.items():
        assert len({tuple(v) for v in t.values()}) == n
        wd = [len(str(max(v[l] for v in t.values()))) for l in range(3)]; M["widths"][arm] = wd
        s1 = sorted(collections.Counter(v[0] for v in t.values()).values()); s2 = sorted(collections.Counter(tuple(v[:2]) for v in t.values()).values())
        M["hist"][arm] = dict(level1=s1, level2=s2)
        if synth(a):  # purity: share of passages that sit in their node's largest domain / largest document
            pur = lambda L, key: round(sum(max(collections.Counter(key(DOC[c]) for c in t if tuple(t[c][:L]) == nd).values()) for nd in {tuple(v[:L]) for v in t.values()}) / n * 100, 1)
            M["hist"][arm]["purity"] = P_ = dict(l1_domain=pur(1, dom), l2_domain=pur(2, dom), l2_doc=pur(2, str))
            print(f"{arm}: purity {P_} (domains {len({dom(d) for d in dl})}, documents {len(dl)})")
        tk =[ids_of(astr(v, wd)) for v in t.values()]; ex = astr(next(iter(t.values())), wd)
        # every address: the same number of tokens, one token per character, and the same tokens when it follows the prompt
        assert len({len(x) for x in tk}) == 1 and all(len(x) == len(astr(v, wd)) for x, v in zip(tk, t.values())), "address does not tokenise one token per character"
        assert ids_of(enc("q") + ex)[-len(tk[0]):] == ids_of(ex)
        print(f"{arm}: widths {wd} e.g. {ex} -> {[tok.decode([i]) for i in ids_of(ex)]} | level-1 sizes {s1} | level-2 nodes {len(s2)} sizes min {s2[0]} median {s2[len(s2) // 2]} max {s2[-1]}")
    if "native" in T:
        native_units(a, M, CH, NG)
    json.dump(M, open(os.path.join(a.dir, "map.json"), "w", encoding="utf-8"), ensure_ascii=False)
    np.savez(os.path.join(a.dir, "map.npz"), emb=X.astype(np.float32), mean=mu.astype(np.float32), c1=C1.astype(np.float32), c2=C2, **extra)
    print("saved", os.path.join(a.dir, "map.json"), f"{time.time() - t0:.0f}s")


def load_map(a):
    M = json.load(open(os.path.join(a.dir, "map.json"), encoding="utf-8"))
    M["tables"] = {k: {c: tuple(v) for c, v in t.items()} for k, t in M["tables"].items()}
    if "native" in M["tables"]:  # unit (level-1 / level-2 node or passage) -> its first passage (for the path words of a beginning)
        M["unit_of"] = {}
        for c in M["chunks"]:
            for k in (1, 2, 3):
                M["unit_of"].setdefault(M["tables"]["native"][c][:k], c)
    return M


NPART = 20  # --label path: characters per part
UNIT_ASK, UNIT_WHERE = "이 위치에 있는 내용은?", "이 내용이 있는 위치는?"  # --unit-cards / --unitprobe: path -> card, card -> path
wordy = lambda a: a.arm == "words" or getattr(a, "label", "") == "path"  # an address in words (tokens of varying length)


def nname(s, n=NPART):
    """a path part: markdown marks off, brackets and '>' replaced (they delimit the label), spaces folded, at most n characters"""
    s = re.sub(r"\s+", " ", re.sub(r"^[#*\-\s]+|[*`_]+", "", str(s)).replace("[", "(").replace("]", ")").replace(">", "›")).strip()
    return s[:n].strip() or "-"


def native_tree(a, ids, DOC, CH):
    """--tree native: the hierarchy the material already has.  synth: organisation (the manifest's domain) > document (its title) >
    passage (its section heading; the first words of the passage when it has none).  real: source folder (manifest.json source,
    last folder name) > document (its first heading) > passage (its section heading, else first words).  Order: groups by their first
    document, documents by file name, passages by position.  -> table chunk -> [g, d, p], names chunk -> [part1, part2, part3]
    (each <= NPART characters, unique among siblings: ' #2', ' #3' ... where two would read the same), groups g -> [documents]"""
    if synth(a):
        MF = json.load(open(os.path.join(SYN, "manifest.json"), encoding="utf-8")); grp = {d: MF[d]["domain"] for d in MF}
    else:
        RM = {m["doc"]: m["source"] for m in json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))}
        grp = {d: (RM[d].rsplit("/", 1)[0] if "/" in RM[d] else ".") for d in RM}
    dl = sorted(set(DOC.values())); gl = list(dict.fromkeys(grp[d] for d in dl)); G = {g: [d for d in dl if grp[d] == g] for g in gl}
    GA = {g: sorted(d for d in grp if grp[d] == g) for g in gl}  # all members (also under --limit: the group cards are keyed by them)

    def uniq(xs):  # sibling names made unique: the second 'X' becomes 'X #2'
        n = collections.Counter(xs); k = collections.Counter(); out = []
        for x in xs:
            k[x] += 1; out.append(x if n[x] == 1 or k[x] == 1 else f"{x} #{k[x]}")
        assert len(set(out)) == len(out)
        return out
    n1 = dict(zip(gl, uniq([nname(g.split("/")[-1]) for g in gl]))); title = lambda d, c: (CH[c].get("title") or TITLE.get(d) or d).strip()
    byd = collections.defaultdict(list)
    for c in ids:
        byd[DOC[c]].append(c)

    src = {}

    def leaf(d, c):
        hs = [h.strip() for h in CH[c]["head"].split(" > ") if h.strip()]; hs = hs[1:] if hs and hs[0] == title(d, c) else hs
        src[c] = "head" if hs else "text"
        if hs:
            return nname(hs[-1])
        w = re.sub(r"\s+", " ", re.sub(r"[#*>`|\-]+", " ", CH[c]["text"])).strip()  # no heading: the first words
        return nname(w[:NPART].rsplit(" ", 1)[0] if len(w) > NPART and " " in w[:NPART] else w)
    tab, names = {}, {}
    for gi, g in enumerate(gl):
        docs = [d for d in G[g] if byd[d]]; n2 = dict(zip(docs, uniq([nname(title(d, byd[d][0])) for d in docs])))
        for di, d in enumerate(docs):
            for pi, (c, nl3) in enumerate(zip(byd[d], uniq([leaf(d, c) for c in byd[d]]))):
                tab[c] = [gi, di, pi]; names[c] = [n1[g], n2[d], nl3]
    native_tree.src = src  # leaf name from a heading | from the passage's first words (no heading: the audit's titleless units)
    return tab, names, {gi: GA[g] for gi, g in enumerate(gl)}


def unit_label(a, M, key):
    """the address of a unit at any level: a beginning (1 or 2 parts) or all of a passage's address, closed by ']'.
    path: "[보안팀 > 접근권한 관리 규정]"; digits: "[03-1]" (the widths of the table)"""
    k = len(key)
    if getattr(a, "label", "") == "path":
        c = M["unit_of"][tuple(key)]; return "[" + " > ".join(M["names"][c][:k]) + "]"
    wd = M["widths"][a.arm]; return "[" + "-".join(f"{x:0{w}d}" for x, w in zip(key, wd[:k])) + "]"


def pwords(s):
    """content words for the title-blind split: words / Korean runs of >= 2 characters, lower case, one ending or particle cut (stem)"""
    return {stem(w) for w in WR.findall(s.lower()) if len(w) >= 2} - {""}


def mark_overlap(M, S):
    """native maps: every test row gets ov = hit (it shares >= 1 content word with the path words of its gold: the gold passage's
    path, or every passage path of the gold documents) | blind (none: a title-blind question).  Groups ov=hit / ov=blind in the tables"""
    PW = {c: pwords(" ".join(M["names"][c])) for c in M["chunks"]}; byd = collections.defaultdict(set)
    for c in M["chunks"]:
        byd[M["doc"][c]] |= PW[c]
    n = collections.Counter()
    for s, rows in S.items():
        for r in rows:
            g = PW[r["chunk"]] if "chunk" in r else set().union(*[byd[d] for d in r["docs"]])
            r["ov"] = "hit" if pwords(r["q"]) & g else "blind"; n[(s, r["ov"])] += 1
    return {f"{s}|{o}": v for (s, o), v in sorted(n.items())}


def tree_stats(t, names=None):
    """fan-out of a (possibly unbalanced) tree: level-1 nodes, children per level-1 node, passages per level-2 node"""
    s1 = collections.Counter(v[0] for v in t.values()); s2 = collections.Counter(tuple(v[:2]) for v in t.values()); f1 = sorted(collections.Counter(k[0] for k in s2).values())
    q = lambda xs: dict(min=min(xs), median=sorted(xs)[len(xs) // 2], mean=round(sum(xs) / len(xs), 1), max=max(xs))
    o = dict(level1_nodes=len(s1), level2_nodes=len(s2), leaves=len(t), level2_per_level1=q(f1), leaves_per_level1=q(sorted(s1.values())), leaves_per_level2=q(sorted(s2.values())),
             level2_single_leaf=sum(v == 1 for v in s2.values()))
    if names:
        L = [len(ids_of("[" + " > ".join(names[c]) + "]")) for c in t]; o["path_tokens"] = q(L)
        o["suffixed_nodes"] = [len({tuple(names[c][:i + 1]) for c in t if " #" in names[c][i]}) for i in range(3)]
    return o


def native_units(a, M, CH, NG):
    """build --tree native: tree statistics, the path words, and the units of the tree with their content cards (cards.py:
    level 1 = the group card of the node's documents, level 2 = the document card, leaf = the passage card) and one held-out
    paraphrase of every card (cards.paraphrase, Claude haiku; memwork/cards_para_<corpus>.json) -> M["units"]"""
    import cards
    t, nm, DOC, ids = M["tables"]["native"], M["names"], M["doc"], M["chunks"]; st = tree_stats(t, nm); M["hist"]["native"]["tree"] = st
    print("native tree:", json.dumps(st, ensure_ascii=False))
    for c in ids[::max(1, len(ids) // 6)][:6]:
        print("  e.g.", t[c], "[" + " > ".join(nm[c]) + "]", "|", CH[c]["head"][:80])
    corp = "synth" if synth(a) else "real"; mw = os.path.join(HERE, "memwork")
    C = cards.ensure(os.path.join(mw, f"cards_{corp}.json"), CH, ids, DOC, {g: ds for g, ds in NG.items()})
    U = {}
    for c in ids:
        g, d, p = t[c]; U.setdefault((g,), ("g:" + "|".join(sorted(NG[g])), C["group"][g])); U.setdefault((g, d), ("d:" + DOC[c], C["doc"][DOC[c]])); U[(g, d, p)] = ("p:" + c, C["passage"][c])
    P = cards.paraphrase(os.path.join(mw, f"cards_para_{corp}.json"), {k: v for k, v in U.values()})
    M["units"] = [dict(key=list(k), id=i, card=v, para=P[i]) for k, (i, v) in sorted(U.items(), key=lambda z: (len(z[0]), z[0]))]
    same = collections.Counter(len(u["key"]) for u in M["units"] if norm(u["para"]) == norm(u["card"]))
    print(f"units: {collections.Counter(len(u['key']) for u in M['units'])} (level: count); paraphrase identical to its card: {dict(same)}; e.g. "
          + " || ".join(f"{u['card']} -> {u['para']}" for u in M["units"][::max(1, len(M['units']) // 4)][:4]), flush=True)
    M["hist"]["native"]["audit"] = au = native_audit(M); print("native audit (P0):", json.dumps(au, ensure_ascii=False), flush=True)


def native_audit(M):
    """P0 audit of a native tree, printed before any result: single-child share per level (a level that decides nothing), titleless
    leaves (named from the passage's first words: a leak of passage text into the address), multi-chunk sections (one heading over
    several passages, told apart only by ' #k'), paraphrase quality (still holds a word of the unit's own path / identical to the
    card), documents swappable between parents (another document under another level-1 node has as many leaves: digits cannot
    tell them apart by shape)"""
    t, nm = M["tables"]["native"], M["names"]; s2 = collections.Counter(tuple(v[:2]) for v in t.values()); f1 = collections.Counter(k[0] for k in s2)
    share = lambda xs: round(sum(xs) / max(1, len(xs)) * 100, 1)
    sec = collections.Counter((tuple(t[c][:2]), re.sub(r" #\d+$", "", nm[c][2])) for c in t)
    lc = collections.Counter(s2.values()); par = collections.defaultdict(set)
    for k, n in s2.items():
        par[n].add(k[0])
    o = dict(single_child_share=dict(level1_one_document=share([v == 1 for v in f1.values()]), level2_one_passage=share([v == 1 for v in s2.values()])),
             titleless_leaves=dict(n=sum(v == "text" for v in M.get("leaf_src", {}).values()), share=share([v == "text" for v in M.get("leaf_src", {}).values()])),
             multi_chunk_sections=dict(sections=sum(v > 1 for v in sec.values()), of_sections=len(sec), leaves_in_them=share([sec[(tuple(t[c][:2]), re.sub(r" #\d+$", "", nm[c][2]))] > 1 for c in t])),
             documents_swappable_between_parents=share([len(par[n]) > 1 for k, n in s2.items()]))
    if M.get("units"):
        uo = {}
        for c in M["chunks"]:
            for k in (1, 2, 3):
                uo.setdefault(tuple(t[c][:k]), c)
        pw = lambda u: pwords(" ".join(nm[uo[tuple(u["key"])]][:len(u["key"])]))
        for k, lv in ((1, "group"), (2, "doc"), (3, "passage")):
            us = [u for u in M["units"] if len(u["key"]) == k]
            o[f"paraphrase_{lv}"] = dict(n=len(us), has_own_path_word=share([bool(pwords(u["para"]) & pw(u)) for u in us]), card_has_own_path_word=share([bool(pwords(u["card"]) & pw(u)) for u in us]),
                                         identical_to_card=share([norm(u["para"]) == norm(u["card"]) for u in us]), para_card_charF1=round(sum(cf1(u["para"], u["card"]) for u in us) / max(1, len(us)) * 100, 1))
    return o


def arm_of(a, M):
    """the arm's address table (passage -> level tuple) and surface form (passage -> the string the model writes).
    --arm words: the levels of the `doc` table (document group or domain / document / passage) written as words the model can
    already read: "[document title > heading path]" (synth: "[domain > title > heading]"), " #k" added where several passages share
    it.  The closing bracket makes every label end where no other label continues."""
    if getattr(a, "label", "") == "path":  # --label path (native tree): "[organisation > document > section]", the names of build --tree native
        assert a.arm == "native" and "names" in M, "--label path needs --arm native on a map built with --tree native"
        S = {c: "[" + " > ".join(M["names"][c]) + "]" for c in M["chunks"]}; assert len(set(S.values())) == len(S), "path labels are not unique"
        return M["tables"]["native"], S
    if a.arm != "words":
        T, wd = M["tables"][a.arm], M["widths"][a.arm]
        return T, {c: astr(T[c], wd) for c in T}
    CH = passages(a); T = M["tables"]["doc"]; MF = json.load(open(os.path.join(SYN, "manifest.json"), encoding="utf-8")) if synth(a) else {}; raw = {}
    for c in M["chunks"]:
        d = M["doc"][c]; title = (CH[c].get("title") or TITLE[d]).strip(); cp = [h.strip() for h in CH[c]["head"].split(" > ") if h.strip()]
        cp = cp if cp and cp[0] == title else [title] + cp; cp = [cp[0][:40]] + [h[:30] for h in cp[1:][-2:]]
        raw[c] = re.sub(r"\s+", " ", " > ".join(([MF[d]["domain"]] if synth(a) else []) + cp).replace("[", "(").replace("]", ")")).strip()
    n = collections.Counter(raw.values()); k = collections.Counter(); S = {}
    for c in M["chunks"]:
        k[raw[c]] += 1; S[c] = f"[{raw[c]} #{k[raw[c]]}]" if n[raw[c]] > 1 else f"[{raw[c]}]"
    assert len(set(S.values())) == len(S), "word labels are not unique"
    return T, S


def trie_of(T, S, check=False):
    nxt = collections.defaultdict(set); leaf = {}; q = enc("q")
    for c, ad in T.items():
        s = tuple(ids_of(S[c])); leaf[s] = ad
        assert not check or tuple(ids_of(q + S[c])[-len(s):]) == s, "label tokenises differently after the prompt"  # digits: checked in build
        for i in range(len(s)):
            nxt[s[:i]].add(s[i])
    assert len(leaf) == len(T) and not any(s in nxt for s in leaf)  # one token sequence per passage, none a beginning of another
    return dict(next=nxt, leaf=leaf, L=max(len(s) for s in leaf))


def levels_of(trie):
    """for every beginning of an address: the level its next token is still deciding (1, 2, 3 = leaf)"""
    s1 = collections.defaultdict(set); s2 = collections.defaultdict(set)
    for s, ad in trie["leaf"].items():
        for i in range(len(s)):
            s1[s[:i]].add(ad[0]); s2[s[:i]].add(ad[:2])
    return lambda p: 1 if len(s1[p]) > 1 else 2 if len(s2[p]) > 1 else 3


@torch.no_grad()
def code_bits(model, items, trie, lev):
    """--bits: what an address costs to write, teacher-forced.  items = (prompt ids, address tokens) -> per item 6 numbers: bits spent
    on level 1 / level 2 / leaf with -log2 p over the whole vocabulary, then the same with p taken among the tokens the trie allows
    at that point (the cost when decoding is constrained: forced tokens are free)"""
    core = core_of(model); out = [None] * len(items); order = sorted(range(len(items)), key=lambda i: len(items[i][0]) + len(items[i][1])); ln2 = math.log(2)
    bs = max(1, min(32, 512 // trie["L"]))
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; x, m = pad([items[j][0] + list(items[j][1]) for j in idx], tok.pad_token_id); n = x.shape[1]
        h = core.model(input_ids=x, attention_mask=m).last_hidden_state
        at = [(r, n - len(items[j][1]) + k - 1) for r, j in enumerate(idx) for k in range(len(items[j][1]))]  # the position that predicts each address token
        lp = torch.log_softmax(core.lm_head(h[[r for r, _ in at], [p for _, p in at]]).float(), -1); q = 0
        for j in idx:
            s = items[j][1]; v = [0.0] * 6
            for k, t in enumerate(s):
                lv = lev(s[:k]) - 1; al = sorted(trie["next"][s[:k]]); f = lp[q, t].item(); v[lv] -= f / ln2
                v[3 + lv] -= (f - torch.logsumexp(lp[q, al], 0).item()) / ln2 if len(al) > 1 else 0.0; q += 1
            out[j] = v
    return out


BK = ("l1", "l2", "leaf", "c_l1", "c_l2", "c_leaf")
bits_mean = lambda vs: dict(n=len(vs), **{k: round(sum(v[i] for v in vs) / max(1, len(vs)), 3) for i, k in enumerate(BK)}, total=round(sum(sum(v[:3]) for v in vs) / max(1, len(vs)), 3), c_total=round(sum(sum(v[3:]) for v in vs) / max(1, len(vs)), 3))
gkeys = lambda r: ["all", "type=" + r["type"], "author=" + r["author"]] + (["src=" + r["src"]] if "src" in r else []) + (["lang=" + r["lang"], f"lang={r['lang']}|type={r['type']}"] if "lang" in r else []) + (["ov=" + r["ov"]] if "ov" in r else [])


def questions(a, M):
    """training / dev split of the elab items (fixed by --seed, the same for every arm) and the other-author test questions"""
    tr, dv = [], []; src = {}
    for j in train_lines(a):
        if j["chunk"] not in M["doc"]:
            continue
        its = [x for x in j["items"] if isinstance(x.get("q"), str) and len(x["q"]) > 3 and isinstance(x.get("a"), str)]
        hold = set(random.Random(f"dev|{a.seed}|{j['chunk']}|{j['src']}").sample(range(len(its)), min(a.dev_per_chunk, max(0, len(its) - 1))))
        src.setdefault(j["chunk"], set()).add(j["src"])
        for i, x in enumerate(its):
            (dv if i in hold else tr).append(dict(q=x["q"], a=x["a"], chunk=j["chunk"], type=x.get("t", "?"), author=j["src"]))
    known = {norm(r["q"]) for r in tr}; nd = len(dv); dv = [r for r in dv if norm(r["q"]) not in known]  # a held-out wording that is also a training wording is no test
    mt = []; bad = dup = 0
    if synth(a):  # questions that name documents: gold = a list of files
        AU = {d: v.get("author") for d, v in json.load(open(os.path.join(SYN, "manifest.json"), encoding="utf-8")).items()}; have = set(M["doc"].values())
        for f in sorted(glob.glob(os.path.join(a.maptest, "*.jsonl"))):
            for l in open(f, encoding="utf-8"):
                try:
                    j = json.loads(l); ds = [j["doc"]] if isinstance(j["doc"], str) else list(j["doc"])
                    r = dict(q=j["q"].strip(), a=str(j.get("a", "")), docs=[d for d in ds if d in have], type=j.get("type", "?"), author=j.get("author", "?"))
                except Exception:
                    bad += bool(l.strip()); continue
                if not r["docs"] or len(r["docs"]) < len(ds) or len(r["q"]) < 4:
                    bad += 1
                elif norm(r["q"]) in known:
                    dup += 1
                else:
                    known.add(norm(r["q"])); r["src"] = "same" if r["author"] in {AU.get(d) for d in ds} else "diff"; mt.append(r)
    for f in [] if synth(a) else sorted(glob.glob(os.path.join(a.maptest, "*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            try:
                j = json.loads(l); r = dict(q=j["q"].strip(), a=str(j.get("a", "")), chunk=j["chunk"], type=j.get("type", "?"), author=j.get("author", "?"))
            except Exception:
                bad += bool(l.strip()); continue
            if r["chunk"] not in M["doc"] or len(r["q"]) < 4:
                bad += 1
            elif norm(r["q"]) in known:
                dup += 1
            else:
                known.add(norm(r["q"])); r["src"] = "same" if r["author"] in src.get(r["chunk"], ()) else "diff"; mt.append(r)
    info = dict(train=len(tr), dev=len(dv), dev_dropped_as_trained=nd - len(dv), maptest=len(mt), maptest_bad=bad, maptest_dropped_as_seen=dup)
    print("questions", info, flush=True)
    return tr, dv, mt, info


def kept(a, tr):
    """--qdrop F: only a fraction F of each passage's training questions (fixed by --seed; at least one unless F = 0)"""
    F = getattr(a, "qdrop", 1.0)
    if F >= 1:
        return tr
    by = collections.defaultdict(list)
    for i, r in enumerate(tr):
        by[r["chunk"]].append(i)
    keep = {i for c, ix in by.items() for i in random.Random(f"qdrop|{a.seed}|{c}").sample(ix, min(len(ix), max(1, round(F * len(ix)))) if F > 0 else 0)}
    return [r for i, r in enumerate(tr) if i in keep]


def pool(a, M):
    """the training questions really used (+ dev, test, counts): the elab items, + --extra-train DIR (same line shape, items
    {p: persona, q, a}; --extra-only-personas 1,2 keeps those; never a wording that is in dev or test), then --qcap N questions per
    passage at most (seeded choice from the pooled ones), --qdrop, --limit"""
    tr, dv, mt, info = questions(a, M); xd = getattr(a, "extra_train", ""); cap = getattr(a, "qcap", 0)
    if xd:
        ps = {int(p) for p in str(getattr(a, "extra_only_personas", "") or "").split(",") if p.strip()}; held = {norm(r["q"]) for r in dv + mt + tr}; n0 = len(tr); bad = dup = 0
        for f in sorted(glob.glob(os.path.join(_paths.xp(xd), "*.jsonl"))):
            for l in open(f, encoding="utf-8"):
                try:
                    j = json.loads(l); its = [x for x in j["items"] if isinstance(x.get("q"), str) and len(x["q"]) > 3 and isinstance(x.get("a"), str)]; assert j["chunk"] in M["doc"]
                except Exception:  # also the half-written last line of a file that is still growing
                    bad += bool(l.strip()); continue
                for x in its:
                    if ps and x.get("p") not in ps and str(x.get("p")) not in {str(p) for p in ps}:
                        continue
                    if norm(x["q"]) in held:
                        dup += 1; continue
                    held.add(norm(x["q"])); tr.append(dict(q=x["q"], a=x["a"], chunk=j["chunk"], type=f"p{x.get('p', '?')}", author=j.get("src", "?")))
        info["extra"] = dict(added=len(tr) - n0, skipped_lines=bad, dropped_as_seen=dup, personas=sorted(ps)); print("extra-train", info["extra"], flush=True)
    if cap:
        by = collections.defaultdict(list)
        for i, r in enumerate(tr):
            by[r["chunk"]].append(i)
        keep = {i for c, ix in by.items() for i in random.Random(f"qcap|{a.seed}|{c}").sample(ix, min(len(ix), cap))}; tr = [r for i, r in enumerate(tr) if i in keep]
        info["qcap"] = dict(cap=cap, questions=len(tr)); print("qcap", info["qcap"], flush=True)
    return sub(a, kept(a, tr)), dv, mt, info


WR = re.compile(r"[0-9A-Za-z][0-9A-Za-z._\-]*|[가-힣]+")
SUF = sorted("으로부터 에서는 에게서 으로써 으로서 입니다 습니다 합니다 인가요 인가 나요 까요 에서 에게 으로 부터 까지 처럼 보다 이라는 라는 라고 이며 하며 하는 하고 해서 하여 했을 했던 되는 이다 이란 은 는 이 가 을 를 의 에 와 과 도 로 만 요".split(), key=len, reverse=True)
stem = lambda w: next((w[:-len(s)] for s in SUF if w.endswith(s) and len(w) - len(s) >= 2), w) if re.fullmatch(r"[가-힣]+", w) else w  # crude: cut one ending / particle


def content(a, M, cs):
    """per passage: its distinctive words (frequent here, rare in the other passages; top 24, fixed order), sentences, heading path"""
    CH = passages(a); wl = {c: [w for w in WR.findall(CH[c]["text"]) if len(w) > 1] for c in M["chunks"]}
    df = collections.Counter(w for ws in wl.values() for w in set(ws)); key, sent, head = {}, {}, {}
    for c in cs:
        tf = collections.Counter(wl[c]); key[c] = sorted(tf, key=lambda w: (-tf[w] * math.log(len(wl) / df[w] + 1), w))[:24]  # distinctive = frequent here, rare elsewhere
        sent[c] = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", CH[c]["text"]) if len(s.strip()) >= 15] or [CH[c]["text"][:220]]
        head[c] = [h for h in CH[c]["head"].split(" > ") if h.strip()]
    return key, sent, head


def noisy(q, key, R, P):
    """--qnoise P: with probability P the question loses its form: 20-40% of its words dropped / endings and particles cut /
    word order shuffled / the passage's distinctive words (at most half of the words) replaced by '그것'"""
    if R.random() >= P:
        return q
    ws = q.split(); op = R.randrange(4)
    if op == 3:
        ks = {stem(k) for k in key}; hit = [i for i, w in enumerate(ws) if any(stem(t) in ks for t in WR.findall(w))]
        hit = set(R.sample(hit, min(len(hit), max(1, len(ws) // 2)))) if hit else set(); ws = ["그것" if i in hit else w for i, w in enumerate(ws)]; op = 3 if hit else 0
    if op == 0 and len(ws) > 2:
        keep = set(R.sample(range(len(ws)), max(2, len(ws) - max(1, round(len(ws) * R.uniform(0.2, 0.4)))))); ws = [w for i, w in enumerate(ws) if i in keep]
    elif op == 1:
        ws = [x for x in (stem(w.strip("?.,!\"'()")) for w in ws) if x]
    elif op == 2:
        R.shuffle(ws)
    return " ".join(ws) or q


def filing(a, cs, key, sent, head, target):
    """--text-aug K: 'reading the passage and filing it'.  K examples per passage and pass whose user turn is a piece of the passage
    itself (45% one or two sentences, 40% 2-5 of its distinctive words, 15% its heading path + 1-2 such words), answer = the address.
    Pieces are drawn again every pass (seed, pass, passage)."""
    def make(ep):
        out = []
        for c in cs:
            R = random.Random(f"aug|{a.seed}|{ep}|{c}"); lab = target(c); kw = lambda lo, hi: " ".join(R.sample(key[c], min(len(key[c]), R.randint(lo, hi))))
            for _ in range(a.text_aug):
                u = R.random()
                if u < 0.45 or not key[c]:
                    i = R.randrange(len(sent[c])); x = " ".join(sent[c][i:i + R.choice((1, 1, 2))])[:300]
                elif u < 0.85 or not head[c]:
                    x = kw(2, 5)
                else:
                    x = " > ".join(head[c][-R.choice((1, 2)):]) + " " + kw(1, 2)
                p = ids_of(enc(x)); out.append((p + lab, [-100] * len(p) + lab))
        return out
    return make


def replay_pool():
    """general text for --replay: the unrelated texts of mem_lab WITHOUT the 200 that unrelated_text_loss is measured on and without
    any other piece of the documents those 200 come from (the file is one line per piece of a document)"""
    J = jl(_paths.xp("~/eag_runs/lora_ext/teacher_extra.jsonl")); hold = set(unrelated()[:200]); hd = {j["doc"] for j in J if j["text"][:900] in hold}
    pool = [j["text"][:900] for j in J if j["doc"] not in hd and j["text"][:900] not in hold]; assert pool and not hold & set(pool)
    return pool, len(hd), len({j["doc"] for j in J})


RECITE = "이 자리의 내용을 말하세요."; RC = 48  # --recite: the instruction after the address, and the longest recited span in tokens


def train(a, dry=False):
    M = load_map(a); T, S = arm_of(a, M); tr = pool(a, M)[0]; nl = lambda ex: sum(len(l) - l.count(-100) for _, l in ex)
    dyn = bool(a.text_aug or a.recite or a.qnoise); cs = []; key = {}
    if dyn or a.recall:
        cs = sorted({r["chunk"] for r in tr}) if a.limit and tr else M["chunks"][:a.limit or None]; key, sent, head = content(a, M, cs)
    # what the assistant writes for a passage: (--recall K: "열쇠말: w1, w2 →" its K most distinctive words, then) the address
    pre = lambda c: ids_of("열쇠말: " + ", ".join(key[c][:a.recall]) + " →") if a.recall else []
    target = lambda c, ans="": pre(c) + ids_of(S[c] + ans + END)[:200]
    ex = lambda q, c, ans="": (lambda p, b: (p + b, [-100] * len(p) + b))(ids_of(enc(q)), target(c, ans))
    qa_of = lambda ep: [ex(noisy(r["q"], key[r["chunk"]], random.Random(f"qn|{a.seed}|{ep}|{i}"), a.qnoise) if a.qnoise else r["q"], r["chunk"], " " + r["a"] if a.fmt == "addr_ans" else "") for i, r in enumerate(tr)]
    data = qa = qa_of(0); per = nl(data); aug = None; RW = 128  # replay window in tokens

    def recite(ep):  # --recite R: the reverse binding, address -> a 1-3 sentence span of the passage (at most RC tokens), drawn again every pass
        out = []
        for c in cs:
            R = random.Random(f"recite|{a.seed}|{ep}|{c}"); p = ids_of(enc(f"{S[c]} {RECITE}"))
            for _ in range(a.recite):
                i = R.randrange(len(sent[c])); b = ids_of(" ".join(sent[c][i:i + R.choice((1, 2, 3))]))[:RC] + ids_of(END); out.append((p + b, [-100] * len(p) + b))
        return out
    if a.text_aug:
        aug = filing(a, cs, key, sent, head, target); x = aug(0); data = qa + x
        per += nl(x)  # the same every pass: every address of a table has the same length
        print(f"text-aug {a.text_aug} x {len(cs)} passages = {len(x)} examples per pass, e.g. {[tok.decode(s).split('질문: ')[-1].split(END)[0][:60] for s, _ in x[:4]]}", flush=True)
    UC = []  # --unit-cards N: every unit of the native tree (level-1 node, document, passage), N times per pass each way:
    if getattr(a, "unit_cards", 0):  # "[its address] 이 위치에 있는 내용은?" -> its content card, and "card 이 내용이 있는 위치는?" -> its address
        assert a.arm == "native" and M.get("units"), "--unit-cards needs --arm native on a map built with --tree native"
        us = M["units"] if not a.limit else [u for u in M["units"] if M["unit_of"][tuple(u["key"])] in set(cs)]
        for u in us:
            ul = unit_label(a, M, u["key"])
            for p, b in ((ids_of(enc(f"{ul} {UNIT_ASK}")), ids_of(u["card"] + END)), (ids_of(enc(f"{u['card']} {UNIT_WHERE}")), ids_of(ul + END))):
                UC += [(p + b, [-100] * len(p) + b)] * a.unit_cards
        print(f"unit-cards {a.unit_cards}: {len(us)} units {dict(collections.Counter(len(u['key']) for u in us))} -> {len(UC)} examples per pass", flush=True)
    parts = lambda ep: [("questions", qa_of(ep) if a.qnoise else qa), ("text-aug", aug(ep) if aug else []), ("recite", recite(ep) if a.recite else [])] + ([("unit-cards", UC)] if UC else [])
    if a.recite or a.qnoise or a.recall or wordy(a) or UC or dry:
        P0 = parts(0); data = [e for _, x in P0 for e in x]; per = nl(data); tk = lambda x: sum(len(s) for s, _ in x)
        print("per pass: " + " | ".join(f"{k} {len(x)} examples, {nl(x)} label tokens, {tk(x)} forward tokens" for k, x in P0 if x) + f" | all {len(data)} examples = {len(data) // 16} steps, {per} label tokens (mean {per / max(1, len(data)) * 16:.0f} per batch of 16), {tk(data)} forward tokens"
              + (f" | replay {a.replay}: + {int(per * a.replay / (1 - a.replay))} label tokens" if a.replay else ""), flush=True)
        print("e.g. " + " || ".join(tok.decode(s).split("질문: ")[-1].replace("\n", " ")[:170] for k, x in P0 if x for s, _ in random.Random(0).sample(x, min(2, len(x)))), flush=True)
    if a.replay:
        RP, nh, nd = replay_pool(); RR = random.Random(f"replay|{a.seed}"); rate = a.replay / (1 - a.replay); debt = rseen = 0
        print(f"replay {a.replay}: {int(per * rate)} plain-text label tokens per pass on top (windows of {RW} tokens) from {len(RP)} texts; {nh} of {nd} documents kept out with the 200 damage-test texts", flush=True)
    budget = int(a.passes * per); BS, ACC = 16, 2; assert len(data) >= BS
    # label rows per backward pass drive the GPU memory (144 with digit addresses): longer targets are split into several passes
    cap = a.rowcap or (256 if a.recite or a.recall or wordy(a) or UC else 0)
    print(f"arm {a.arm} fmt {a.fmt}: {len(data)} examples, {per} label tokens per pass, budget {budget} | {vars(a)}", flush=True)
    if dry:
        return
    model =get_peft_model(base(), LoraConfig(r=a.r, lora_alpha=a.r * 2, target_modules="all-linear", lora_dropout=0.0)); core = core_of(model)
    tp = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(tp, lr=a.lr, weight_decay=0.0)
    print("trainable", sum(p.numel() for p in tp), flush=True)

    PQ = dict(l1=0.0, l2=0.0, leaf=0.0, other=0.0, addresses=0)
    if a.bits:  # the first pass is also a code (prequential): what every address token cost, in bits, before it had been learned
        trie = trie_of(T, S, check=wordy(a)); lev = levels_of(trie); nx, lf = trie["next"], trie["leaf"]

        def find(lab):  # where the address sits among the label tokens (after recalled words, before an answer)
            for i in range(len(lab)):
                p = (); j = i
                while j < len(lab) and lab[j] in nx[p]:
                    p += (lab[j],); j += 1
                if p in lf:
                    return i, p

    def loss_of(b, log=False):  # as mem_lab: vocabulary logits only at the label positions
        x, m = pad([s for s, _ in b], tok.pad_token_id); y, _ = pad([l for _, l in b], -100)
        h = core.model(input_ids=x, attention_mask=m).last_hidden_state[:, :-1]; t = y[:, 1:]; sel = t != -100
        lg = core.lm_head(h[sel]).float(); loss = torch.nn.functional.cross_entropy(lg, t[sel])
        if log:
            ce = (torch.nn.functional.cross_entropy(lg.detach(), t[sel], reduction="none") / math.log(2)).tolist(); k = 0
            for _, l in b:
                lab = [v for v in l if v != -100]; hit = find(lab); PQ["addresses"] += bool(hit)
                for q, v in enumerate(ce[k:k + len(lab)]):
                    PQ[("l1", "l2", "leaf")[lev(hit[1][:q - hit[0]]) - 1] if hit and hit[0] <= q < hit[0] + len(hit[1]) else "other"] += v
                k += len(lab)
        return loss, int(sel.sum())

    model.train(); seen = step = ep = 0; t0 = time.time()
    while seen < budget:
        if dyn:
            data = [e for _, x in parts(ep) for e in x]  # the pieces of the passages (and the noise on the questions) are drawn again every pass
        random.Random(ep).shuffle(data); ep += 1
        for i in range(0, len(data) - BS + 1, BS):
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1, (step + 1) / 60) * max(0.05, 1 - seen / budget)
            b = data[i:i + BS]; rows = nl(b) if cap else 0
            if rows <= cap:
                loss, n = loss_of(b, a.bits and ep == 1); (loss / ACC).backward()
            else:  # the same token-mean loss, in k backward passes
                k = math.ceil(rows / cap); n = 0
                for sub_b in (b[j::k] for j in range(k)):
                    loss, m = loss_of(sub_b, a.bits and ep == 1); (loss * (m / rows) / ACC).backward(); n += m
            step += 1; seen += n
            if a.replay:  # plain next-token prediction on general text, kept at the fraction --replay of all label tokens
                debt += n * rate
                while debt >= RW - 1:
                    w = ids_of(RR.choice(RP)); o = RR.randrange(max(1, len(w) - RW + 1)); w = w[o:o + RW]
                    rl, m = loss_of([(w, [-100] + w[1:])]); (rl / ACC).backward(); debt -= m; rseen += m
                if step % 200 == 0 or step == 10:
                    print(f"  replay loss {rl.item() if rseen else 0:.3f} replay tokens {rseen} = {rseen / (rseen + seen) * 100:.1f}% of all label tokens", flush=True)
            if step % ACC == 0:
                torch.nn.utils.clip_grad_norm_(tp, 1.0); opt.step(); opt.zero_grad()
            if step % 200 == 0 or step == 10:
                print(f"step {step} tokens {seen}/{budget} loss {loss.item():.3f} t={time.time() - t0:.0f}s peakGB {torch.cuda.max_memory_allocated() / 1e9 if DEV == 'cuda' else 0:.1f}", flush=True)
            if seen >= budget:
                break
    if a.bits:  # bits to LEARN the map: first-pass code length of the addresses, total, per address and per passage
        na = max(1, PQ["addresses"]); tb = PQ["l1"] + PQ["l2"] + PQ["leaf"]
        a.preq = dict(addresses=PQ["addresses"], passages=len(T), total_bits=round(tb), per_passage=round(tb / len(T), 1), other_label_bits=round(PQ["other"]),
                      per_address={k: round(PQ[k] / na, 3) for k in ("l1", "l2", "leaf")} | dict(total=round(tb / na, 3)), complete=ep > 1 or seen >= per)
        print("first-pass code length (bits)", a.preq, flush=True)
    out = os.path.join(a.dir, "lora_" + a.tag); model.save_pretrained(out); a.train_s = round(time.time() - t0)
    json.dump({k: v for k, v in vars(a).items() if k != "cmd"}, open(os.path.join(out, "map_args.json"), "w"))
    print("saved", out, f"{a.train_s}s", flush=True)
    return model


@torch.no_grad()
def decode(model, prompts, trie, K, bs=24):
    """beam search over the valid addresses only (K=1: constrained greedy); scores are full-vocabulary log-probabilities"""
    core = core_of(model); out = []
    for i in range(0, len(prompts), bs):
        P = prompts[i:i + bs]; beams = [[(0.0, ())] for _ in P]; nx, lf = trie["next"], trie["leaf"]
        for _ in range(trie["L"]):
            if K == 1:  # greedy: a token with no alternative needs no model (word labels are mostly such tokens)
                for B in beams:
                    s, p = B[0]
                    while p not in lf and len(nx[p]) == 1:
                        p += (next(iter(nx[p])),)
                    B[0] = (s, p)
            flat = [(j, s, p) for j, B in enumerate(beams) for s, p in B if p not in lf]  # finished labels (they differ in length) wait
            if not flat:
                break
            x, m = pad([P[j] + list(p) for j, _, p in flat], tok.pad_token_id)
            lp = torch.log_softmax(core.lm_head(core.model(input_ids=x, attention_mask=m).last_hidden_state[:, -1]).float(), -1)
            ext = [(r, t) for r, (_, _, p) in enumerate(flat) for t in sorted(trie["next"][p])]
            val = lp[[r for r, _ in ext], [t for _, t in ext]].tolist(); nb = [[z for z in B if z[1] in lf] for B in beams]
            for (r, t), v in zip(ext, val):
                j, s, p = flat[r]; nb[j].append((s + v, p + (t,)))
            beams = [sorted(B, key=lambda z: -z[0])[:K] for B in nb]
        out += [[trie["leaf"][p] for _, p in B] for B in beams]
    return out


@torch.no_grad()
def free(model, qs, n_new, bs=24):
    out = []; stop = list({tok.eos_token_id, tok.convert_tokens_to_ids(END)} - {None, tok.unk_token_id})
    for i in range(0, len(qs), bs):
        x = tok([enc(q) for q in qs[i:i + bs]], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
        o = model.generate(**x, max_new_tokens=n_new, do_sample=False, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


def agg(rows, preds, T, DOC):
    """preds: decoder -> one candidate list per row (addresses or None); a level counts when any candidate has it right"""
    inv = {v: c for c, v in T.items()}; N = len(T); n1 = collections.Counter(v[0] for v in T.values()); n2 = collections.Counter(v[:2] for v in T.values()); nd = collections.Counter(DOC[c] for c in T)
    G = collections.defaultdict(list)
    for i, r in enumerate(rows):
        for k in ["all", "type=" + r["type"], "author=" + r["author"]] + (["src=" + r["src"]] if "src" in r else []) + (["lang=" + r["lang"], f"lang={r['lang']}|type={r['type']}"] if "lang" in r else []) + (["ov=" + r["ov"]] if "ov" in r else []):
            G[k].append(i)
    hit = lambda c, p: dict(l1=p is not None and p[0] == T[c][0], l2=p is not None and p[:2] == T[c][:2], leaf=p == T[c], doc=p in inv and DOC[inv[p]] == DOC[c])
    out = {}
    for k, idx in G.items():
        g = [T[rows[i]["chunk"]] for i in idx]; mean = lambda xs: round(sum(xs) / len(xs) * 100, 1)
        o = dict(n=len(idx), chance=dict(l1=mean([n1[v[0]] / N for v in g]), l2=mean([n2[v[:2]] / N for v in g]), leaf=round(100 / N, 2),
                                         doc=mean([nd[DOC[rows[i]["chunk"]]] / N for i in idx]), l1_miss=mean([(n1[v[0]] - 1) / max(1, N - 1) for v in g])))
        for dec, C in preds.items():
            H = [[hit(rows[i]["chunk"], p) for p in C[i]] for i in idx]; any_ = lambda m: [any(h[m] for h in hs) for hs in H]
            o[dec] = {m: pct(any_(m)) for m in ("l1", "l2", "leaf", "doc")}; miss = [l for l, f in zip(any_("l1"), any_("leaf")) if not f]
            o[dec]["l1_miss"] = pct(miss) if miss else None
            if dec == "free":
                o[dec]["valid"] = pct([C[i][0] in inv for i in idx])
        out[k] = o
    return out


def agg_doc(rows, preds, T, DOC):
    """test questions that name documents (synth): doc / dom = the address's passage lies in a gold document / its domain,
    l1 / l2 = the address starts like some passage of a gold document, l1_miss = l1 right among the doc misses; no leaf"""
    inv = {v: c for c, v in T.items()}; N = len(T); G = collections.defaultdict(list); by = collections.defaultdict(list)
    for c, v in T.items():
        by[DOC[c]].append(v)
    for i, r in enumerate(rows):
        for k in ["all", "type=" + r["type"], "author=" + r["author"], "src=" + r["src"]] + (["ov=" + r["ov"]] if "ov" in r else []):
            G[k].append(i)
    gold = [({v[0] for d in r["docs"] for v in by[d]}, {v[:2] for d in r["docs"] for v in by[d]}, set(r["docs"]), {dom(d) for d in r["docs"]}) for r in rows]
    hit = lambda g, p: dict(l1=p is not None and p[0] in g[0], l2=p is not None and p[:2] in g[1], doc=p in inv and DOC[inv[p]] in g[2], dom=p in inv and dom(DOC[inv[p]]) in g[3])
    ch = [{m: sum(hit(g, v)[m] for v in inv) / N for m in ("l1", "l2", "doc", "dom")} for g in gold]  # a random valid leaf
    out = {}; mean = lambda xs: round(sum(xs) / len(xs) * 100, 1)
    for k, idx in G.items():
        o = dict(n=len(idx), chance={m: mean([ch[i][m] for i in idx]) for m in ("l1", "l2", "doc", "dom")})
        o["chance"]["l1_miss"] = mean([(ch[i]["l1"] - ch[i]["doc"]) / max(1e-9, 1 - ch[i]["doc"]) for i in idx])
        for dec, C in preds.items():
            H = [[hit(gold[i], p) for p in C[i]] for i in idx]; any_ = lambda m: [any(h[m] for h in hs) for hs in H]
            o[dec] = {m: pct(any_(m)) for m in ("l1", "l2", "doc", "dom")}; miss = [l for l, f in zip(any_("l1"), any_("doc")) if not f]
            o[dec]["l1_miss"] = pct(miss) if miss else None
            if dec == "free":
                o[dec]["valid"] = pct([C[i][0] in inv for i in idx])
        out[k] = o
    return out


score = lambda rows, preds, T, DOC: (agg_doc if "docs" in rows[0] else agg)(rows, preds, T, DOC)
MS = ("l1", "l2", "leaf", "doc", "dom")


def table(res):
    for s, G in res["sets"].items():
        decs = [d for d in next(iter(G.values())) if d not in ("n", "chance")]; ms = [m for m in MS if m in next(iter(G.values()))["chance"]]
        print(f"\n== {res.get('tag', '')} | {s} ==   cells: " + "  ".join(f"{d}: {'/'.join(ms)}" for d in ["chance"] + decs) + f"  | l1m = level 1 right among {'leaf' if 'leaf' in ms else 'doc'} misses (first decoder; chance)")
        for k, o in G.items():
            cell = lambda d: "/".join("-" if o[d].get(m) is None else f"{o[d][m]:.0f}" for m in ms)
            print(f"{k[:22]:22s} n={o['n']:<5d} " + "  ".join(f"{d} {cell(d)}" for d in ["chance"] + decs) + f"  | l1m {o[decs[0]]['l1_miss']} ({o['chance']['l1_miss']})" + (f"  valid {o['free']['valid']}" if "free" in o else ""))
    for s, G in (res.get("bits") or {}).items():  # --bits: code length of the gold address, full vocabulary (and among the valid tokens)
        if s == "train":
            print(f"\nbits left after training: {G}")
            continue
        print(f"\n== {res.get('tag', '')} | {s} | bits to write the gold address: l1 / l2 / leaf = total   (among valid tokens: ...) ==")
        for k, o in G.items():
            print(f"{k[:22]:22s} n={o['n']:<5d} {o['l1']:.2f} / {o['l2']:.2f} / {o['leaf']:.2f} = {o['total']:.2f}   ({o['c_l1']:.2f} / {o['c_l2']:.2f} / {o['c_leaf']:.2f} = {o['c_total']:.2f})")
    print({k: v for k, v in res.items() if k not in ("sets", "args", "bits")})


def sets_of(a, M):
    tr, dv, mt, info = pool(a, M); t3 = random.Random(5).sample(tr, min(300, len(tr)))
    S = dict(dev=dv, maptest=mt, train300=t3)
    # language of the gold passage (Hangul share of its letters; 16 of the 44 real documents are English while all questions are
    # Korean): a group lang=ko|en, only when the corpus has both
    CH = passages(a); hs = lambda t: len(re.findall(r"[가-힣]", t)) / max(1, len(re.findall(r"[가-힣A-Za-z]", t)))
    LG = {c: "ko" if hs(CH[c]["text"]) >= 0.1 else "en" for c in M["doc"]}
    if len(set(LG.values())) > 1:
        for v in S.values():
            for r in v:
                if "chunk" in r:
                    r["lang"] = LG[r["chunk"]]
        info["passages_ko_en"] = [sum(v == "ko" for v in LG.values()), sum(v == "en" for v in LG.values())]
    return {k: (v[:a.limit] if a.limit else v) for k, v in S.items() if v}, info


@torch.no_grad()
def evaluate(a, model=None):
    bo = getattr(a, "base_only", False)  # --base-only (B1): the untrained base model, the arm / label / split given on the command line
    targ = {k: v for k, v in vars(a).items() if k != "cmd"} if bo else json.load(open(os.path.join(a.dir, "lora_" + a.tag, "map_args.json")))
    a.arm, a.fmt, a.dev_per_chunk, a.seed = targ["arm"], targ["fmt"], targ["dev_per_chunk"], targ["seed"]  # the split the adapter was trained with
    a.qdrop = targ.get("qdrop", 1.0)  # train300 = questions it was really trained on
    a.recall, a.extra_train, a.extra_only_personas, a.qcap = targ.get("recall", 0), targ.get("extra_train", ""), targ.get("extra_only_personas", ""), targ.get("qcap", 0)
    a.label = targ.get("label", "digits")  # --label path: the address in words of the native tree
    M = load_map(a); DOC = M["doc"]; T, AS = arm_of(a, M); trie = trie_of(T, AS, check=wordy(a)); L2T = {AS[c]: T[c] for c in T}; S, info = sets_of(a, M)
    if "names" in M:  # a native map: title-blind split (groups ov=hit / ov=blind)
        info["overlap"] = mark_overlap(M, S); print("path-word overlap", info["overlap"], flush=True)
    if model is None:
        model = base() if bo else PeftModel.from_pretrained(base(), os.path.join(a.dir, "lora_" + a.tag))
    model.eval(); res = dict(tag=a.tag, args=targ, questions=info, sets={}); ans = []; t0 = time.time()

    def parse(x):
        """free text -> (address levels or None, the address as written, the text after it)"""
        if a.recall:
            if "→" not in x:
                return None, "", x.strip()
            x = x.split("→", 1)[1]
        m = re.match(r"\s*\[[^\]]*\]" if wordy(a) else r"\s*\[(\d+)-(\d+)-(\d+)\]", x)
        if not m:
            return None, "", x.strip()
        return L2T.get(m.group(0).strip()) if wordy(a) else tuple(int(v) for v in m.groups()), m.group(0).strip(), x[m.end():].strip()
    if a.recall:
        CH = passages(a); key = content(a, M, M["chunks"])[0]; res["recall"] = {}; by = collections.defaultdict(list)
        for c in M["chunks"]:
            by[DOC[c]].append(c)
    pre_ids = lambda c: ids_of("열쇠말: " + ", ".join(key[c][:a.recall]) + " →") if a.recall else []  # --bits under --recall: after the trained words
    if a.bits:
        lev = levels_of(trie); res["bits"] = {}; byd = collections.defaultdict(list); res["preq"] = targ.get("preq")
        for c in M["chunks"]:
            byd[DOC[c]].append(c)
    for s, rows in S.items():
        P = [ids_of(enc(r["q"])) for r in rows]
        if a.bits:  # bits to USE the map: code length of the gold address given the question (a question that names documents: its cheapest passage)
            cand = [[r["chunk"]] if "chunk" in r else [c for d in r["docs"] for c in byd[d]] for r in rows]
            v = iter(code_bits(model, [(p + pre_ids(c), tuple(ids_of(AS[c]))) for p, cs_ in zip(P, cand) for c in cs_], trie, lev)); G = collections.defaultdict(list)
            for r, cs_ in zip(rows, cand):
                best = min((next(v) for _ in cs_), key=lambda z: sum(z[:3]))
                for k in gkeys(r):
                    G[k].append(best)
            res["bits"][s] = {k: bits_mean(x) for k, x in G.items()}
        txt = free(model, [r["q"] for r in rows], (120 if a.fmt == "addr_ans" and s != "train300" else trie["L"] + 4) + (12 * a.recall + 8 if a.recall else 0))
        if a.recall:  # the model first writes the words it recalls; the constrained address is decoded after ITS words
            P = [p + ids_of(x[:x.index("→") + 1] if "→" in x else x.strip()[:100] + " →") for p, x in zip(P, txt)]
            said = [[w.strip() for w in x.split("→")[0].replace("열쇠말:", "").split(",") if w.strip()] for x in txt]
            gold = [[r["chunk"]] if "chunk" in r else [c for d in r["docs"] for c in by[d]] for r in rows]
            inw = [sum(any(w in CH[c]["text"] for c in g) for w in ws) / max(1, len(ws)) for ws, g in zip(said, gold)]
            res["recall"][s] = dict(arrow=pct(["→" in x for x in txt]), words_in_gold_passage=round(sum(inw) / max(1, len(inw)) * 100, 1),
                                    trained_words=pct([w in {k for c in g for k in key[c][:a.recall]} for ws, g in zip(said, gold) for w in ws]))
        b = decode(model, P, trie, 4); pm = [parse(x) for x in txt]
        preds = dict(g=decode(model, P, trie, 1), b1=[x[:1] for x in b], b4=b, free=[[p] for p, _, _ in pm])
        res["sets"][s] = score(rows, preds, T, DOC)
        if a.fmt == "addr_ans" and s != "train300":  # for the graders later: the answer the model gives after its own address
            ans += [dict(set=s, chunk=r["chunk"] if "chunk" in r else r["docs"], type=r["type"], author=r["author"], q=r["q"], gold=r["a"], addr_gold=AS[r["chunk"]] if "chunk" in r else "",
                         addr=m[1], ans=m[2]) for r, x, m in zip(rows, txt, pm)]
        print(f"{s}: {len(rows)} questions done {time.time() - t0:.0f}s", flush=True)
    if ans:
        with open(os.path.join(a.dir, f"ans_{a.tag}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in ans)
    if a.bits:  # what is left to pay per passage after training: its training questions + K pieces of its text (pass-0 pieces)
        tr = pool(a, M)[0]; K = targ.get("text_aug") or 8; cs = sorted({r["chunk"] for r in tr}) if a.limit and tr else M["chunks"][:a.limit or None]
        _, sent, head = content(a, M, cs); kk = content(a, M, cs)[0]; a.text_aug = K; pcs = filing(a, cs, kk, sent, head, lambda c: [])(0)
        v = code_bits(model, [(ids_of(enc(r["q"])) + pre_ids(r["chunk"]), tuple(ids_of(AS[r["chunk"]]))) for r in tr] + [(s_ + pre_ids(cs[i // K]), tuple(ids_of(AS[cs[i // K]]))) for i, (s_, _) in enumerate(pcs)], trie, lev)
        res["bits"]["train"] = dict(questions=len(tr), pieces=len(pcs), passages=len(cs), per_example=bits_mean(v), per_passage_total=round(sum(sum(x[:3]) for x in v) / max(1, len(cs)), 2),
                                    per_passage_c_total=round(sum(sum(x[3:]) for x in v) / max(1, len(cs)), 2))
    if getattr(a, "unitprobe", False):
        res["unitprobe"] = unitprobe(a, M, model, AS, trie); print(f"unitprobe done {time.time() - t0:.0f}s", flush=True)
    tot = n = 0  # damage check, exactly as mem_lab.py: loss on text the model was never given
    for t in unrelated()[:a.limit or 200]:
        x = torch.tensor([ids_of(t)[:384]]).to(DEV); tot += model(input_ids=x, labels=x).loss.item(); n += 1
    res["unrelated_text_loss"] = round(tot / n, 4); res["unrelated_n"] = n; res["train_s"] = targ.get("train_s"); res["limit"] = a.limit
    json.dump(res, open(os.path.join(a.dir, f"res_{a.tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); table(res)


def cf1(x, y):
    """character F1 (spaces ignored, multiset of characters)"""
    x, y = collections.Counter(re.sub(r"\s+", "", x)), collections.Counter(re.sub(r"\s+", "", y)); o = sum((x & y).values())
    return 2 * o / (sum(x.values()) + sum(y.values())) if o else 0.0


@torch.no_grad()
def unitprobe(a, M, model, AS, trie):
    """eval --unitprobe (a map built with --tree native, --arm native; any label, with or without --unit-cards).  Per level of the
    tree (1 = organisation / folder, 2 = document, 3 = passage), over its units:
      gen     "[its address] 이 위치에 있는 내용은?" -> free greedy text (<= 48 tokens), character F1 against its content card;
              gen_other = the same text against the card of another unit of that level (a derangement): what a generic text scores
      card    "card 이 내용이 있는 위치는?" -> greedy address among that level's addresses (trie of the level's beginnings, closed by
              ']'): right at level 1 .. k (the form --unit-cards trains on, with the trained card: a memorisation check)
      para    the same with the held-out paraphrase of the card (cards_para_<corpus>.json): the retrieval probe
      q       the paraphrase as a plain question -> the normal passage address (trie of all passages): its first k levels right
              (comparable for arms never trained on cards)
      chance  a random address of that level (card / para), a random passage (q)"""
    assert M.get("units") and a.arm == "native", "--unitprobe needs a map built with --tree native and an --arm native adapter"
    U = M["units"]; N3 = len(M["chunks"]); out = {}; t0 = time.time()
    for k in (1, 2, 3):
        allk = [u for u in U if len(u["key"]) == k]
        if not allk:
            continue
        us = random.Random(f"unitprobe|{k}").sample(allk, min(a.limit, len(allk))) if a.limit else allk
        TK = {i: tuple(u["key"]) for i, u in enumerate(allk)}; SK = {i: unit_label(a, M, u["key"]) for i, u in enumerate(allk)}; tk = trie_of(TK, SK, check=wordy(a))
        gold = [tuple(u["key"]) for u in us]
        gen = [x.strip() for x in free(model, [f"{unit_label(a, M, u['key'])} {UNIT_ASK}" for u in us], 48)]
        perm = list(range(len(us))); random.Random(f"derange|{k}").shuffle(perm); perm = perm[1:] + perm[:1] if len(us) > 1 else perm  # i -> another unit
        o = dict(n=len(us), nodes=len(allk), gen_f1=round(sum(cf1(g, u["card"]) for g, u in zip(gen, us)) / len(us) * 100, 1),
                 gen_f1_other=round(sum(cf1(gen[i], us[perm[i]]["card"]) for i in range(len(us))) / len(us) * 100, 1) if len(us) > 1 else None,
                 para_vs_card_f1=round(sum(cf1(u["para"], u["card"]) for u in us) / len(us) * 100, 1))
        lv = lambda P, G: {f"l{j}": pct([p is not None and p[:j] == g[:j] for p, g in zip(P, G)]) for j in range(1, k + 1)}
        # sibling contrast: the generated text against the cards of the same parent's other children (level 1: every other node)
        sib = [[v["card"] for v in allk if v is not u and v["key"][:-1] == u["key"][:-1]] for u in us]
        d = [(cf1(g, u["card"]) - max(cf1(g, s) for s in S_)) for g, u, S_ in zip(gen, us, sib) if S_]
        o["gen_minus_best_sibling"] = round(sum(d) / len(d) * 100, 1) if d else None; o["gen_beats_all_siblings"] = pct([x > 0 for x in d]) if d else None; o["n_with_siblings"] = len(d)
        # the paraphrase with every word of the unit's whole path taken out (stem match; the paraphrase itself when nothing is left)
        PWu = [pwords(" ".join(M["names"][M["unit_of"][tuple(u["key"])]])) for u in us]
        rm = [" ".join(w for w in u["para"].split() if not {stem(x) for x in WR.findall(w.lower())} & P_) or u["para"] for u, P_ in zip(us, PWu)]
        o["para_rm_changed"] = pct([r_ != u["para"] for r_, u in zip(rm, us)])
        pr = {}
        for form, txt in (("card", lambda i: f"{us[i]['card']} {UNIT_WHERE}"), ("para", lambda i: f"{us[i]['para']} {UNIT_WHERE}"), ("para_rm", lambda i: f"{rm[i]} {UNIT_WHERE}")):
            pr[form] = [C[0] for C in decode(model, [ids_of(enc(txt(i))) for i in range(len(us))], tk, 1)]; o[form] = lv(pr[form], gold)
        for form, xs in (("q", [u["para"] for u in us]), ("q_rm", rm)):
            pr[form] = [C[0][:k] for C in decode(model, [ids_of(enc(x)) for x in xs], trie, 1)]; o[form] = lv(pr[form], gold)
        # title-blind split: does the paraphrase share a content word with the unit's own path words?
        ov = ["hit" if pwords(u["para"]) & pwords(" ".join(M["names"][M["unit_of"][tuple(u["key"])]][:k])) else "blind" for u in us]
        for side in ("hit", "blind"):
            ix = [i for i, v in enumerate(ov) if v == side]; o[f"n_{side}"] = len(ix)
            for form in ("para", "q"):
                o[f"{form}_{side}"] = lv([pr[form][i] for i in ix], [gold[i] for i in ix]) if ix else None
        o["chance"] = {f"l{j}": round(sum(sum(v[:j] == g[:j] for v in TK.values()) / len(TK) for g in gold) / len(gold) * 100, 1) for j in range(1, k + 1)}
        o["chance_q"] = {f"l{j}": round(sum(sum(v[:j] == g[:j] for v in M["tables"]["native"].values()) / N3 for g in gold) / len(gold) * 100, 1) for j in range(1, k + 1)}
        o["e.g."] = [dict(addr=unit_label(a, M, u["key"]), card=u["card"], gen=g[:80], para=u["para"]) for u, g in list(zip(us, gen))[:3]]
        out[("group", "doc", "passage")[k - 1]] = o
        print(f"unitprobe level {k} ({len(us)} of {len(allk)} units, {time.time() - t0:.0f}s): gen char-F1 {o['gen_f1']} (other unit's card {o['gen_f1_other']}; paraphrase vs card {o['para_vs_card_f1']}) | "
              f"gen minus best sibling {o['gen_minus_best_sibling']} (beats all siblings {o['gen_beats_all_siblings']}% of {o['n_with_siblings']}) | "
              f"card->address {o['card']} | paraphrase->address {o['para']} | path words removed {o['para_rm']} (changed {o['para_rm_changed']}%) | paraphrase as a question {o['q']} / removed {o['q_rm']} | chance {o['chance']} / {o['chance_q']} | "
              f"title-blind n={o['n_blind']}: para {o['para_blind']} q {o['q_blind']} (sharing a path word n={o['n_hit']}: para {o['para_hit']} q {o['q_hit']})", flush=True)
    return out


@torch.no_grad()
def ref(a):
    M = load_map(a); T, DOC, ids = M["tables"]["sem"], M["doc"], M["chunks"]; Z = dict(np.load(os.path.join(a.dir, "map.npz"))); X = Z["emb"]
    tf = (M["args"].get("emb0") or M["args"].get("emb", "lm")) == "tfidf"; lm = not tf and not getattr(a, "no_lm", False)  # a tf-idf map needs no model at all
    S, info = sets_of(a, M); S.pop("train300", None); model = base().eval() if lm else None
    CH = passages(a); bm = BM25([f"{CH[c]['head']}\n{CH[c]['text']}" for c in ids])
    n1 = sorted({v[0] for v in T.values()}); n2 = {i: sorted({v[1] for v in T.values() if v[0] == i}) for i in n1}
    mem = collections.defaultdict(list)
    for i, c in enumerate(ids):
        mem[T[c][:2]].append(i)
    nolm = not (lm or tf)  # BM25 only: kept apart so that it never replaces the res_ref.json that has the model rows
    res = dict(tag="ref_nolm" if nolm else "ref", args=dict(layer=M["args"]["layer"], map=M["args"]), questions=info, sets={})
    for s, rows in S.items():
        bs = [[T[ids[j]] for j in np.argsort(-np.array(bm.scores(r["q"])), kind="stable")[:4]] for r in rows]
        if not (lm or tf):  # --no-lm on a map built from model embeddings: BM25 only
            res["sets"][s] = score(rows, dict(bm25=[x[:1] for x in bs], bm25_4=bs), T, DOC); continue
        Q = tfidf_embed([r["q"] for r in rows], Z) if tf else unit(embed(model, [r["q"] for r in rows], M["args"]["layer"], bs=24) - Z["mean"]); sim = Q @ X.T; cent = []
        for q in Q:  # route level by level: nearest level-1 centroid, nearest level-2 centroid inside it, nearest passage inside that
            i = n1[int(np.argmax(Z["c1"][n1] @ q))]; j = n2[i][int(np.argmax(Z["c2"][i][n2[i]] @ q))]; m = mem[(i, j)]
            cent.append([T[ids[m[int(np.argmax(X[m] @ q))]]]])
        nn = [[T[ids[j]] for j in np.argsort(-r, kind="stable")[:4]] for r in sim]
        res["sets"][s] = score(rows, dict(cent=cent, nn=[x[:1] for x in nn], nn4=nn, bm25=[x[:1] for x in bs], bm25_4=bs), T, DOC)
    json.dump(res, open(os.path.join(a.dir, f"res_{res['tag']}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); table(res)


@torch.no_grad()
def node_lp(model, P, trie, plens, bs=64):
    """per prompt, the log-probability of every address beginning of the lengths `plens` (in tokens), normalised among the tokens
    the trie allows at each step (a forced token costs nothing): one forward pass per prompt and branching point"""
    nx = trie["next"]; nodes = {L: sorted({s[:L] for s in trie["leaf"]}) for L in plens}
    inner = sorted({s[:i] for s in nodes[max(plens)] for i in range(len(s)) if len(nx[s[:i]]) > 1}); cond = cond_lp(model, P, [(i, p) for i in range(len(P)) for p in inner], trie, bs)
    lp = lambda i, s: sum(cond[(i, s[:j])][s[j]] for j in range(len(s)) if (i, s[:j]) in cond)
    return nodes, {L: [[round(lp(i, s), 4) for s in nodes[L]] for i in range(len(P))] for L in plens}


@torch.no_grad()
def cond_lp(model, P, jobs, trie, bs=64):
    """(prompt index, address beginning) -> {token the trie allows next: its log-probability among the allowed ones}"""
    core = core_of(model); out = {}; order = sorted(range(len(jobs)), key=lambda j: len(P[jobs[j][0]]) + len(jobs[j][1]))
    for k in range(0, len(order), bs):
        b = [jobs[j] for j in order[k:k + bs]]; x, m = pad([P[i] + list(p) for i, p in b], tok.pad_token_id)
        lg = core.lm_head(core.model(input_ids=x, attention_mask=m).last_hidden_state[:, -1]).float()
        for r, (i, p) in enumerate(b):
            ch = sorted(trie["next"][p]); out[(i, p)] = dict(zip(ch, torch.log_softmax(lg[r, ch], -1).tolist()))
    return out


JUDGE = "아래 글에 이 질문의 답이 들어 있나요? 예/아니오로만 답하세요."
SQ = (0, 0.1, 0.25, 0.5, 0.75, 1.0)


def stratified(rows, N, seed):
    """--max-q N: a seeded sample, proportional over type (x language of the gold passage)"""
    if not N or N >= len(rows):
        return rows
    by = collections.defaultdict(list); rank = []
    for i, r in enumerate(rows):
        by[(r["type"], r.get("lang", ""))].append(i)
    for k in sorted(by):
        ix = by[k]; random.Random(f"maxq|{seed}|{k}").shuffle(ix); rank += [((j + 0.5) / len(ix), i) for j, i in enumerate(ix)]
    return [rows[i] for i in sorted(i for _, i in sorted(rank)[:N])]


def blocks(tag, s, G, decs):
    """one block per measure: rows = methods, columns = question groups"""
    ks = [k for k in G if "|" not in k]  # the language x type groups are in the json only
    for m in [m for m in ("leaf", "doc", "dom") if m in G["all"]["chance"]]:
        print(f"\n== {tag} | {s} | {m} accuracy % ==\n{'':10s}" + " ".join(f"{k.replace('author=', 'au=').replace('type=', 't=')[-12:]:>12s}" for k in ks) + f"\n{'n':10s}" + " ".join(f"{G[k]['n']:12d}" for k in ks))
        for d in decs:
            print(f"{d:10s}" + " ".join(f"{G[k][d][m]:12.1f}" for k in ks))


@torch.no_grad()
def search(a):
    """eval --tag T --search: search like a person - skim, look, check, go back.  No training.
    skim / look: the adapter's --sa (2) most probable level-1 nodes, in each its --sb (2) most probable level-2 nodes, inside those
      the K most probable passages (K = 4, 8, 16 <= --sk; probabilities exact among the valid addresses).  Round r = 1, 2 ('go
      back') does the same in the NEXT --sa level-1 nodes.
    check: the BASE model (adapter disabled) reads each candidate - user turn = JUDGE + the passage (head + text, first --ptok 700
      tokens) + the question - and scores it two ways from ONE forward pass: chk = log p(예) - log p(아니오) as the first answer
      token; qlk = mean log p of the question's tokens after the passage.  The best-checked candidate is the answer.
    go back: when the best check score is below a threshold, the next round's K candidates are read too (best over all read).  The
      thresholds are the quantiles 0 / .1 / .25 / .5 / .75 / 1 of the round-0 best score (a curve, nothing is picked): share of
      questions that go back, accuracy with at most 1 / 2 retries, passages read per question.
    Rows: g adapter greedy | bm25 | orcK gold among the K candidates (upper bound) | chkK / qlkK | chkK+1, +2 = always 1 / 2 more
      rounds (orcK+2: their upper bound) | bmKorc / bmKchk / bmKqlk = BM25's top K, as they are / re-checked by the same judge.
    (this block needs the tools map and bm25; K = 4 / 8 / 16 up to --sk)
    Several tools (--stools map,bm25,tfidf,lmemb; each keeps its own ranks): map as above, bm25, tfidf = nearest passages in the
      map's tf-idf space (fitted here when the map has none), lmemb = nearest passages by the base model's mean-pooled state (as
      ref; search_lmemb.npz when the map has none).  One table per set, rows = configurations for the tool sets map / bm25 /
      map+bm25 / all:  (nothing) = ranks only, no reading (several tools: reciprocal-rank fusion) | +chk = the judge picks from the
      union of every tool's top --sk | +bonus = chk + --sbonus * sum over tools of 1 / rank | +widen = when the best chk is below
      --sth (0 = the judge leans to 'no' on every candidate) every tool goes twice as deep (the map: its next level-1 nodes) |
      (the whole table a second time with the question likelihood as the check score: its threshold = the --sqq 0.3 quantile of
      the first-look best scores, i.e. the weakest 30% go back) |
      +ask-where / +ask-word = when still below the threshold, ONE question to a simulated user and a fresh search (and check) with
      question + answer.  The simulated user KNOWS where the gold answer is (where: the organisation = common beginning of the
      domain's titles (synth) / the gold document's title (real); word: the gold passage's most distinctive word that is not in
      the question): an upper-bound style measure of what one clarifying question is worth.  Columns: all, by type, by language,
      passages read, % of questions that asked.  --sask '' = no asking.
    --fuse dev [--fuse-gold doc|leaf --qlk-ptok N --qlk-adapter]: one learned score instead of the hand-set bonus.  Features of a
      candidate inside its pool (union of every tool's top --sk): z-scored question likelihood (base model, --ptok; + one column per
      variant: b<N> = base model with --qlk-ptok N tokens of the passage, a<N> = the ADAPTER reading it), BM25 / best BM25, the
      map's path log-prob (1 + lp / 12, 0 when the map did not propose it), tf-idf cosine, 1 / rank in lmemb.  Weights (>= 0): softmax
      over the pool, gold = a passage of the gold document (leaf: the gold passage), fitted on the DEV questions only (the same
      --max-q sample size; added to the run by itself), 5-fold accuracy on dev printed, then applied unchanged to the other sets.
      CAUTION: dev questions come from the authors of the training questions, the test questions do not - the adapter-based
      features look better on dev than they are on the test.
    --ask-turns T (needs --fuse dev): up to T questions to a simulated user who KNOWS the gold location.  After every look: weak =
      best fused score below, or margin to the best passage of another document below, the --ask-q quantile of those values on
      dev (curve: --ask-qs).  Weak the first time: go back (every tool twice as deep), free.  Still weak: ask.  choose-group when
      the top documents span several organisations (synth) / document groups (real: level 1 of the doc table) and there are more
      candidate documents than one question shows; else choose-doc (the top 4 documents by title, '없음' allowed); word when one
      document is left or the last answer was '없음'.  The user picks the option that holds the gold, else '없음' (the shown ones
      are dropped, the search widens); word = the gold passage's most distinctive word not yet in the query -> the tools and the
      check run again on question + word(s).  Rows T0..T3, '*' = perfect asker (the gold is always among the options).
    --fuse xfold [--xk 5]: as dev (the dev weights and rows are still printed: all+fuse), plus weights calibrated on the TEST
      distribution without leaking: the questions of each reported set are split by gold DOCUMENT (real) / ORGANISATION (synth,
      the sDDD domain) into --xk folds (seeded by --seed), weights fitted on the other folds score the held-out fold (rows
      all+xfold, all+xfold+deep); the asking thresholds are the --ask-q quantiles over the other folds too, and T<t> then use the
      xfold weights.  A question whose gold documents lie in several groups goes with its first gold document.
    arctic in --stools (e.g. map,bm25,tfidf,lmemb,arctic): dense retrieval with snowflake-arctic-embed-l-v2.0-ko (mem_ctrl.encoder),
      top 2 x --sk like the others; with --fuse also a feature (cosine to the query).  Passage embeddings cached in
      search_arctic.npz, query embeddings in search_arctic_q.npz (dir of the map).  Extra configuration rows arctic, bm25+arctic.
    --ask-user llm [--ask-llm claude|codex|agy --ask-llm-model M --ask-batch 20 --ask-par 4]: also a REALISTIC user (ask_user.py):
      it does not know titles or IDs; it gets the question, the gold passage as something it half-remembers (synth: the gold
      document's passage closest to the question by BM25) and the clarifying question with its options, and answers an option
      number, '없음', '모름' (nothing is excluded, the next question asks for a word) or a short hint in its own words (word asks;
      tokens with digits dropped).  A wrong pick is followed like a right one.  Rows T<t>u next to the oracle rows (reported sets
      only, not the dev set added for the weights).  Answers cached in ask_llm_<corpus>.json (dir of the map); agy: synth only.
    --ask-policy new|both [--ask-pc est|P --ask-pn 0.3 --ask-conf 0.9 --soft-b 0 --soft-none 1 --hint-w 0.5 --word-rho 0.15
      --eig-beta 0.5] (needs --ask-user llm, --fuse xfold; default old = only the rows above): rows T<t>n, the realistic user under
      a NEW policy.  (1) content cards (cards.py: one-line Korean description per passage / document / document group by Claude
      haiku, cached in memwork/cards_<corpus>.json) are the options instead of titles / frequent title words.  (2) soft update: a
      posterior over the pool's units (real: passages, synth: documents) = softmax(fused score / tau) and a mass outside the pool;
      an answer multiplies, never filters: Bayes with the user model below (--soft-b B > 0 instead: the picked option x e^B,
      '없음' -> the shown x e^-soft-none); '모름' changes nothing; a word hint re-runs the tools on query + hint and the search's
      base becomes the geometric mix (1 - hint_w) before + hint_w after (the answers' factors stay).  (3) the question: among group
      (top 4 groups), doc (top 4 documents), passage (real: top 4 passages) and word, the one with the largest expected reduction
      of the uncertainty (synth H(document); real (1 - eig_beta) H(document) + eig_beta H(passage)).  User model per kind: gold
      shown -> its option w.p. pc, else uniformly one of the other answers; gold not shown -> '없음' w.p. pn, else uniformly an
      option; word = rho x the uncertainty.  Stop when the top unit's mass >= theta or after T questions.  Per xfold fold, from
      the OTHER folds only: tau (NLL of the gold), the mass outside the pool, theta (the centre of the highest window of 1/8 of the
      questions, sorted by top mass, whose top-1 is right < --ask-conf), and with --ask-pc est a second stage whose pc / pn / rho
      come from the first stage's answers (first stage: 0.7 / --ask-pn / --word-rho).  T0 is the old T0 (no question = the same
      pick).  Also the flips against T0 (right -> wrong, wrong -> right) for u and n.
    --ssets maptest[,dev]; --max-q N = seeded stratified sample.  Tool lists and judge scores are cached in search_cache_<tag>.json
    (saved as it goes; a second call continues and adds tools that were left out before; a complete cache needs no model;
    another --max-q or a larger --sk keeps every check already made, only --sa / --sb / --ptok start a new cache)
    -> search_res_<tag>.json"""
    targ = json.load(open(os.path.join(a.dir, "lora_" + a.tag, "map_args.json"))); assert targ["arm"] != "words" and targ.get("label") != "path" and not targ.get("recall"), "digit addresses without --recall only"
    for k, d in (("arm", 0), ("fmt", 0), ("dev_per_chunk", 1), ("seed", 0), ("qdrop", 1.0), ("extra_train", ""), ("extra_only_personas", ""), ("qcap", 0)):
        setattr(a, k, targ.get(k, d))
    M = load_map(a); DOC = M["doc"]; ids = M["chunks"]; T, AS = arm_of(a, M); wd = M["widths"][a.arm]; S, info = sets_of(a, M); NR = 3; K = a.sk; KS = [k for k in (4, 8, 16) if k <= K]
    TOOLS = [t for t in ("map", "bm25", "tfidf", "lmemb", "arctic") if t in a.stools.split(",")]; ASK = [k for k in ("where", "word") if k in a.sask.split(",")]; assert TOOLS
    AUTO = ["dev"] if a.fuse and "dev" not in a.ssets.split(",") else []  # --fuse dev: the weights are fitted on dev questions
    S = {s: stratified(S[s], a.max_q, a.seed) for s in a.ssets.split(",") + AUTO if s in S}; trie = trie_of(T, AS); pl = (1 + wd[0], 2 + wd[0] + wd[1]); back = {T[c]: i for i, c in enumerate(ids)}
    CH = passages(a); txt = [f"{CH[c]['head']}\n{CH[c]['text']}" for c in ids]; bm = BM25(txt); key = dict(sa=a.sa, sb=a.sb, sk=K, ptok=a.ptok, judge=JUDGE); ZN = dict(np.load(os.path.join(a.dir, "map.npz")))
    cf = os.path.join(a.dir, f"search_cache_{a.tag}.json"); cache = json.load(open(cf, encoding="utf-8")) if os.path.exists(cf) else {}; t0 = time.time(); st = {}; nx = trie["next"]
    ck = cache.get("key") or {}
    if {k: v for k, v in ck.items() if k != "sk"} == {k: v for k, v in key.items() if k != "sk"} and ck.get("sk", K) != K:
        if ck["sk"] < K:  # a deeper search than the cache holds: the checks made so far stay, the tools' lists are made again (deeper)
            for Z_ in cache["sets"].values():
                for e_ in Z_["base"] + [e_ for A_ in Z_.get("ask", {}).values() for e_ in A_.values()] + list(Z_.get("memo", {}).values()) + [e_ for v_ in Z_.get("spare", {}).values() for e_ in [v_["e"]] + list(v_["ask"].values())]:
                    for t_ in ("map", "bm25", "tfidf", "lmemb", "arctic"):
                        e_.pop(t_, None)
            cache["key"] = key
        else:  # the cache is deeper than asked: its lists are cut to --sk when they are read
            key = dict(key, sk=ck["sk"])
    if cache.get("key") != key:
        cache = dict(tag=a.tag, key=key, sets={})
    KD = key["sk"]  # how deep new lists are made (>= --sk)
    save = lambda: (json.dump(cache, open(cf + ".tmp", "w", encoding="utf-8"), ensure_ascii=False), os.replace(cf + ".tmp", cf))
    under = collections.defaultdict(list); inner = collections.defaultdict(set); byd = collections.defaultdict(list)  # level-2 node -> its leaves, and the branching points below it
    for t in trie["leaf"]:
        under[t[:pl[1]]].append(t); inner[t[:pl[1]]] |= {t[:j] for j in range(pl[1], len(t)) if len(nx[t[:j]]) > 1}
    for c in ids:
        byd[DOC[c]].append(c)

    def arc_enc():  # the arctic encoder of mem_ctrl.py (loaded only when an embedding is missing)
        if "arcf" not in st:
            sys.modules.setdefault("mem_map", sys.modules[__name__]); import mem_ctrl
            st["arcf"] = mem_ctrl.encoder("arctic"); st["arcmax"] = mem_ctrl.PMAX
        return st["arcf"]

    def arc_X():  # passage embeddings (unit), cached per map dir; the text hash guards against another passage list
        if "arcX" not in st:
            import hashlib
            f = os.path.join(a.dir, "search_arctic.npz"); hx = hashlib.sha1("\x00".join(txt).encode()).hexdigest()
            if os.path.exists(f) and str(np.load(f)["hash"]) == hx:
                st["arcX"] = np.load(f)["emb"]
            else:
                f_ = arc_enc(); st["arcX"] = f_(txt, maxlen=st["arcmax"]); np.savez(f, emb=st["arcX"], hash=np.array(hx))
                print(f"arctic: {len(txt)} passages embedded {time.time() - t0:.0f}s -> {f}", flush=True)
        return st["arcX"]

    def arc_Q(qs):  # query embeddings (unit), cached by text
        f = os.path.join(a.dir, "search_arctic_q.npz")
        if "arcQ" not in st:
            st["arcQ"] = dict(zip(np.load(f)["q"].tolist(), np.load(f)["emb"])) if os.path.exists(f) else {}
        miss = sorted({q for q in qs if q not in st["arcQ"]})
        if miss:
            st["arcQ"].update(zip(miss, arc_enc()(miss, True))); ks = list(st["arcQ"])
            np.savez(f + ".tmp.npz", q=np.array(ks), emb=np.stack([st["arcQ"][k] for k in ks])); os.replace(f + ".tmp.npz", f)
        return np.stack([st["arcQ"][q] for q in qs])

    def mdl():  # loaded only when something is missing in the cache
        if "m" not in st:
            st["m"] = PeftModel.from_pretrained(base(), os.path.join(a.dir, "lora_" + a.tag)).eval()
            tp = tok.apply_chat_template([{"role": "user", "content": f"{JUDGE}\n\n[글]\n@@P@@\n\n[질문]\n@@Q@@"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            st["tp"] = ids_of(tp.split("@@P@@")[0]), ids_of(tp.split("@@P@@")[1].split("@@Q@@")[0]), ids_of(tp.split("@@Q@@")[1]); st["yn"] = ids_of("예")[0], ids_of("아니오")[0]; st["ptk"] = {}
            assert st["yn"][0] != st["yn"][1]
        return st["m"]

    def lists(t, qs):
        """one tool: per query its ranked passages (2 x --sk deep; map: [passage, log p] for each of the NR rounds)"""
        top = lambda sim: [[int(j) for j in np.argsort(-np.asarray(r), kind="stable")[:2 * KD]] for r in sim]
        if t == "bm25":
            return top([bm.scores(q) for q in qs])
        if t == "tfidf":  # the map's own tf-idf space when it has one, else fitted here on the passages
            if "tf" not in st:
                st["tf"] = (ZN["emb"], ZN) if "vocab" in ZN else tfidf_fit(txt, a.svd)
            return top(tfidf_embed(qs, st["tf"][1]) @ st["tf"][0].T)
        if t == "arctic":  # dense retrieval, snowflake-arctic-embed-l-v2.0-ko (as mem_ctrl dense)
            return top(arc_Q(qs) @ arc_X().T)
        model = mdl(); core = core_of(model)
        if t == "lmemb":  # base model (adapter off), mean-pooled, centred: as `ref`
            with model.disable_adapter():
                if "lm" not in st:
                    f = os.path.join(a.dir, "search_lmemb.npz")
                    if (M["args"].get("emb0") or M["args"].get("emb", "lm")) == "lm":
                        st["lm"] = (ZN["emb"], ZN["mean"], M["args"]["layer"])
                    elif os.path.exists(f):
                        st["lm"] = (np.load(f)["emb"], np.load(f)["mean"], -1)
                    else:
                        E = embed(core.model, txt, -1, a.maxtok); mu = E.mean(0); st["lm"] = (unit(E - mu).astype(np.float32), mu, -1); np.savez(f, emb=st["lm"][0], mean=mu)
                        print(f"lmemb: {len(txt)} passages embedded {time.time() - t0:.0f}s -> {f}", flush=True)
                X, mu, layer = st["lm"]; return top(unit(embed(core.model, qs, layer, bs=24) - mu) @ X.T)
        # map = skim + look: the candidates of every round
        P = [ids_of(enc(q)) for q in qs]; nodes, lp = node_lp(model, P, trie, pl); n1, n2 = nodes[pl[0]], nodes[pl[1]]; l1, l2 = np.array(lp[pl[0]]), np.array(lp[pl[1]]); sel = []
        for i in range(len(qs)):
            o1 = np.argsort(-l1[i], kind="stable"); sel.append([[k for j in o1[r * a.sa:(r + 1) * a.sa] for k in sorted((k for k in range(len(n2)) if n2[k][:pl[0]] == n1[j]), key=lambda k: -l2[i][k])[:a.sb]] for r in range(NR)])
        cd = cond_lp(model, P, sorted({(i, p) for i, R in enumerate(sel) for cur in R for k in cur for p in inner[n2[k]]}), trie)
        path = lambda i, k, t: float(l2[i][k]) + sum(cd[(i, t[:j])][t[j]] for j in range(pl[1], len(t)) if (i, t[:j]) in cd)
        return [[[[back[trie["leaf"][t]], round(v, 4)] for v, t in sorted(((path(i, k, t), t) for k in cur for t in under[n2[k]]), reverse=True)[:KD]] for cur in R] for i, R in enumerate(sel)]

    def fill(E, what):
        for t in TOOLS:
            miss = [e for e in E if t not in e]
            if miss:
                for e, l in zip(miss, lists(t, [e["q"] for e in miss])):
                    e[t] = l
                save(); print(f"{what}: {t} for {len(miss)} queries {time.time() - t0:.0f}s", flush=True)

    # what gets read: base queries = every round of the map and 2 x --sk of the other tools (the widened search); after asking = --sk
    LT = ("bm25", "tfidf", "lmemb") + (("arctic",) if "arctic" in TOOLS else ())  # arctic lists count only when asked for (old commands read what they read before)
    want = lambda e, deep: sorted({p for R in e.get("map", [])[:NR if deep else 1] for p, _ in R} | {p for t in LT for p in e.get(t, [])[:K * (2 if deep else 1)]})

    def check(E, deep, what, var=None):
        """the judge reads the passages of `want`.  var None: base model, --ptok tokens of the passage -> e["judge"][p] = [yes/no, qlk];
        var (name, ptok, adapter on): only the question likelihood -> e["q2"][name][p]"""
        name, ptok, on = var or ("", a.ptok, False); got = lambda e: e.setdefault("q2", {}).setdefault(name, {}) if var else e["judge"]
        todo = [(e, p) for e in E for p in want(e, deep) if str(p) not in got(e)]
        if not todo:
            return
        model = mdl(); core = core_of(model); pre, mid, post = st["tp"]; YES, NO = st["yn"]; ptk = st["ptk"]; Q = {id(e): ids_of(e["q"]) for e in E}; t1 = last = time.time(); what = f"{what} {name}".strip()
        for p in {p for _, p in todo}:
            ptk[p, ptok] = ptk.get((p, ptok)) or ids_of(txt[p])[:ptok]
        todo.sort(key=lambda z: len(ptk[z[1], ptok]) + len(Q[id(z[0])]))
        print(f"{what}: {len(todo)} checks to do ({sum(len(pre) + len(ptk[p, ptok]) + len(mid) + len(Q[id(e)]) + len(post) for e, p in todo)} tokens), judge tokens {tok.decode([YES])!r} / {tok.decode([NO])!r}", flush=True)
        with (contextlib.nullcontext() if on else model.disable_adapter()):  # the check is the BASE model reading the passage (a variant: the adapter)
            for k in range(0, len(todo), a.jbs):
                b = todo[k:k + a.jbs]; x, m = pad([pre + ptk[p, ptok] + mid + Q[id(e)] + post for e, p in b], tok.pad_token_id); h = core.model(input_ids=x, attention_mask=m).last_hidden_state
                yn = torch.log_softmax(core.lm_head(h[:, -1]).float(), -1); L = x.shape[1]
                for r, (e, p) in enumerate(b):
                    q = Q[id(e)]; en = L - len(post); s0 = en - len(q)  # the question's tokens sit at s0 .. en-1; position j-1 predicts token j
                    ql = torch.log_softmax(core.lm_head(h[r, s0 - 1:en - 1]).float(), -1)[torch.arange(len(q)), torch.tensor(q).to(DEV)].mean().item()
                    got(e)[str(p)] = round(ql, 4) if var else [round(yn[r, YES].item() - yn[r, NO].item(), 4), round(ql, 4)]
                if time.time() - last > 300:
                    last = time.time(); save(); print(f"{what}: {k + len(b)} / {len(todo)} checks, {last - t1:.0f}s, about {(last - t1) / (k + len(b)) * (len(todo) - k - len(b)):.0f}s left", flush=True)
        save(); print(f"{what}: checks done {time.time() - t0:.0f}s", flush=True)

    # the tools a configuration uses, their lists, and how it picks
    SETS = list(dict.fromkeys(ts for ts in (("map",), ("bm25",), ("map", "bm25")) + ((("arctic",), ("bm25", "arctic")) if "arctic" in TOOLS else ()) + (tuple(TOOLS),) if all(t in TOOLS for t in ts))); sname = lambda ts: "all" if len(ts) > 2 else "+".join(ts)
    of = lambda e, ts, wide: [([p for R in e["map"][:2 if wide else 1] for p, _ in R[:K]] if t == "map" else e[t][:K * (2 if wide else 1)]) for t in ts]

    def pick(e, ts, wide, mode, w=0):
        """-> (passage, best check score, passages read).  rank: no reading, the tools' ranks only (several tools: reciprocal-rank
        fusion 1 / (60 + rank)); chk: the best-checked passage of the union; bonus: + --sbonus * sum over tools of 1 / rank.
        w: which check score, 0 = yes/no, 1 = question likelihood"""
        L = of(e, ts, wide); U = list(dict.fromkeys(p for l in L for p in l)); rr = lambda p, c: sum(1 / (c + l.index(p) + 1) for l in L if p in l)
        if mode == "rank":
            return max(U, key=lambda p: rr(p, 60)), None, 0
        J = e["judge"]; return max(U, key=lambda p: J[str(p)][w] + (a.sbonus * rr(p, 0) if mode == "bonus" else 0)), max(J[str(p)][w] for p in U), len(U)

    def run(Z, i, ts, mode, widen=False, ask="", w=0, th=0.0):
        """-> (passage, passages read, asked 0|1, still below the threshold after widening)"""
        p, best, read = pick(Z["base"][i], ts, False, mode, w)
        if widen and best < th:  # go back: every tool twice as deep (the map: its next level-1 nodes)
            p, best, read = pick(Z["base"][i], ts, True, mode, w)
        low = mode != "rank" and best < th
        if ask and low and str(i) in Z["ask"].get(ask, {}):  # one question to the (simulated) user, then a fresh search with question + answer
            p, _, r2 = pick(Z["ask"][ask][str(i)], ts, False, mode, w); return p, read + r2, 1, low
        return p, read, 0, low

    key_w = content(a, M, ids)[0]; ORG = {}
    if synth(a):  # ask-where: the organisation = the words every title of the domain starts with (else the domain's name)
        MF = json.load(open(os.path.join(SYN, "manifest.json"), encoding="utf-8")); tl = collections.defaultdict(list)
        for d, cs in byd.items():
            tl[dom(d)].append((CH[cs[0]].get("title") or CH[cs[0]]["head"]).split())
        for g, ts_ in tl.items():
            n_ = next((j for j in range(min(map(len, ts_)) + 1) if j == min(map(len, ts_)) or len({tuple(t[:j + 1]) for t in ts_}) > 1), 0)
            ORG[g] = " ".join(ts_[0][:n_]) if n_ and len(ts_) > 1 else next(MF[d]["domain"] for d in byd if dom(d) == g)

    def answer(kind, r):
        """the simulated user KNOWS where the answer is: where = the organisation (synth) / the gold document's title (real);
        word = the gold passage's most distinctive word that is not in the question (a question that names documents: of its first document)"""
        d = DOC[r["chunk"]] if "chunk" in r else r["docs"][0]
        if kind == "where":
            return ORG[dom(d)] if synth(a) else TITLE[d]
        sc = collections.Counter()
        for c in [r["chunk"]] if "chunk" in r else byd[d]:
            for j, w in enumerate(key_w[c]):
                sc[w] += 0 if w.lower() in r["q"].lower() else 1 / (j + 1)
        return max(sorted(sc), key=lambda w: sc[w]) if sc and max(sc.values()) > 0 else ""

    NOTE = "ask-where / ask-word: the simulated user knows where the gold answer is (names its organisation / document title, or one distinctive word of the gold passage): an upper-bound style measure of what ONE clarifying question is worth, not a result a real user is sure to give"
    res = dict(tag=a.tag, args=targ, questions=info, search=dict(key, tools=TOOLS, sth=a.sth, sbonus=a.sbonus, ask=ASK, note=NOTE), configs={}, sets={}, retry={}, read={}); ad = lambda p: T[ids[p]]
    for s, rows in S.items():
        Z = cache["sets"].get(s, {}); n = len(rows)
        if Z.get("q") != [r["q"] for r in rows]:  # another sample of the set: what the cache has for these questions is kept, the rest waits in `spare`
            qs = [r["q"] for r in rows]; old = dict(Z.get("spare", {}))
            for j, q in enumerate(Z.get("q", [])):
                old[q] = dict(e=Z["base"][j], g=(Z.get("g") or [None] * (j + 1))[j], ask={k: A_[str(j)] for k, A_ in Z.get("ask", {}).items() if str(j) in A_})
            Z = cache["sets"][s] = dict(q=qs, g=[old[q]["g"] if q in old else None for q in qs], base=[old[q]["e"] if q in old else dict(q=q, judge={}) for q in qs], ask={}, memo=Z.get("memo", {}),
                                        spare={q: v for q, v in old.items() if q not in set(qs)})
            for i, q in enumerate(qs):
                for k, e_ in (old[q]["ask"] if q in old else {}).items():
                    Z["ask"].setdefault(k, {})[str(i)] = e_
        fill(Z["base"], s); Z["g"] = Z["g"] or [None] * n; nog = [i for i in range(n) if Z["g"][i] is None]
        if nog:
            for i, x in zip(nog, decode(mdl(), [ids_of(enc(Z["q"][i])) for i in nog], trie, 1)):
                Z["g"][i] = list(x[0])
        check(Z["base"], True, s)
        # the threshold below which the search goes back / asks: yes/no score: --sth (0 = the judge leans to 'no' for every candidate);
        # question likelihood (no natural zero): the --sqq quantile of the first-look best scores of that set of tools
        TH = {(ts, w): a.sth if w == 0 else float(np.quantile([pick(e, ts, False, "chk", 1)[1] for e in Z["base"]], a.sqq)) for ts in SETS for w in (0, 1)}
        need = [i for i in range(n) if any(run(Z, i, ts, "chk", True, "", w, TH[ts, w])[3] for ts in SETS for w in (0, 1))]  # still weak after widening, for some tools and score
        for kind in [] if s in AUTO else ASK:
            A = Z["ask"].setdefault(kind, {})
            for i in need:
                if str(i) not in A:
                    ans = answer(kind, rows[i]); A[str(i)] = dict(q=f"{rows[i]['q']} {ans}".strip(), ans=ans, judge={})
            fill([A[str(i)] for i in need], f"{s} ask-{kind}"); check([A[str(i)] for i in need], False, f"{s} ask-{kind}")
        if "m" not in st:
            print(f"{s}: everything from {cf}", flush=True)
        # ---- the configurations: tools x (ranks only | + check | + rank bonus | + widen | + ask)
        res["configs"][s] = {}
        for w, wn in enumerate(("chk", "qlk")):
            preds = {}; meta = {}
            for ts in SETS:
                var = [("", "rank", False, ""), (f"+{wn}", "chk", False, "")] + ([(f"+{wn}+bonus", "bonus", False, "")] if len(ts) > 1 else []) + [(f"+{wn}+widen", "chk", True, "")] + [(f"+{wn}+widen+ask-{k}", "chk", True, k) for k in ASK]
                for suf, mode, widen, ask in var:
                    o = [run(Z, i, ts, mode, widen, ask, w, TH[ts, w]) for i in range(n)]; nm = sname(ts) + suf; preds[nm] = [[ad(x[0])] for x in o]
                    meta[nm] = dict(read=round(sum(x[1] for x in o) / n, 1), asked=pct([x[2] for x in o]), weak_after_widen=pct([x[3] for x in o]) if widen else None)
            G = score(rows, preds, T, DOC); ms = [m for m in ("leaf", "doc", "dom") if m in G["all"]["chance"]]; gs = [k for k in G if k.startswith(("type=", "lang=")) and "|" not in k]
            res["configs"][s][wn] = dict(rows={nm: dict(meta[nm], **{k: {m: G[k][nm][m] for m in ms} for k in ["all"] + gs}) for nm in preds}, groups=G, thresholds={sname(ts): round(TH[ts, w], 3) for ts in SETS}, asked_user=len(need))
            print(f"\n== {a.tag} | {s} | n {n} | check score: {'yes/no (chk)' if w == 0 else 'question likelihood (qlk)'} | top-1 accuracy %: all = {'/'.join(ms)}, the groups = doc | read = passages the judge read per question | asked = % of questions that asked the user ==\n"
                  f"   k per tool {K} (widen: x2, the map: its next {a.sa} level-1 nodes), go back / ask when the best check score < {res['configs'][s][wn]['thresholds']}, bonus {a.sbonus}\n   {NOTE}\n"
                  f"{'':30s} {'all':>11s} " + " ".join(f"{k.replace('type=', '').replace('lang=', 'lang ')[-8:]:>8s}" for k in gs) + "    read  asked")
            print(f"{'n':30s} {G['all']['n']:11d} " + " ".join(f"{G[k]['n']:8d}" for k in gs))
            for nm in preds:
                print(f"{nm:30s} " + "/".join(f"{G['all'][nm][m]:.1f}" for m in ms).rjust(11) + " " + " ".join(f"{G[k][nm]['doc']:8.1f}" for k in gs) + f" {meta[nm]['read']:7.1f} {meta[nm]['asked']:6.1f}")
        if not ("map" in TOOLS and "bm25" in TOOLS):
            continue
        # ---- the map's search by itself: K = 4 / 8 / 16, 0 / 1 / 2 more rounds, both check scores, the threshold curve
        J = [{int(p): v for p, v in e["judge"].items()} for e in Z["base"]]; RD = [e["map"] for e in Z["base"]]; BM = [e["bm25"] for e in Z["base"]]
        cand = lambda i, k, r: [p for R in RD[i][:r + 1] for p, _ in R[:k]]; best = lambda i, cs, w: max(cs, key=lambda p: J[i][p][w]) if cs else BM[i][0]
        preds = dict(g=[[tuple(x)] for x in Z["g"]], bm25=[[ad(BM[i][0])] for i in range(n)]); res["retry"][s] = {}; res["read"][s] = {}
        for k in KS:
            preds[f"orc{k}"] = [[ad(p) for p in cand(i, k, 0)] or [None] for i in range(n)]
            for w, nm in enumerate(("chk", "qlk")):
                preds[f"{nm}{k}"] = [[ad(best(i, cand(i, k, 0), w))] for i in range(n)]
            for r in (1, 2):
                preds[f"chk{k}+{r}"] = [[ad(best(i, cand(i, k, r), 0))] for i in range(n)]
            preds[f"orc{k}+2"] = [[ad(p) for p in cand(i, k, 2)] or [None] for i in range(n)]
            preds[f"bm{k}orc"] = [[ad(p) for p in BM[i][:k]] for i in range(n)]
            for w, nm in enumerate(("chk", "qlk")):
                preds[f"bm{k}{nm}"] = [[ad(best(i, BM[i][:k], w))] for i in range(n)]
            res["read"][s][k] = [round(sum(len(cand(i, k, r)) for i in range(n)) / n, 1) for r in range(NR)]
            for w, nm in enumerate(("chk", "qlk")):  # go back when the best check is weak: the curve over thresholds
                top = lambda i, cs: max((J[i][p][w] for p in cs), default=-1e9); s0 = [top(i, cand(i, k, 0)) for i in range(n)]; cur = res["retry"][s][f"{nm}{k}"] = []
                for q in SQ:
                    th = -1e9 if q == 0 else 1e9 if q == 1 else float(np.quantile(s0, q)); o = dict(quantile=q, threshold=round(th, 3), go_back=pct([v < th for v in s0]))
                    for mr in (1, 2):
                        rr = [next((r for r in range(mr) if top(i, cand(i, k, r)) >= th), mr) for i in range(n)]
                        o[f"max{mr}"] = dict(score(rows, dict(x=[[ad(best(i, cand(i, k, r), w))] for i, r in enumerate(rr)]), T, DOC)["all"]["x"], read=round(sum(len(cand(i, k, r)) for i, r in enumerate(rr)) / n, 1))
                    cur.append(o)
        res["sets"][s] = G = score(rows, preds, T, DOC); blocks(a.tag, s, G, list(preds))
        print(f"\n== {a.tag} | {s} | map search alone: passages read per question after 0 / 1 / 2 more rounds: {res['read'][s]} ==\n== go back when the best check score is below the threshold: go-back share % | at most 1 retry: {'/'.join(ms)} read | at most 2 retries ==")
        for nm, cur in res["retry"][s].items():
            for o in cur:
                print(f"{nm:6s} q={o['quantile']:<4} th {o['threshold']:>14.3f} back {o['go_back']:5.1f} | " + " | ".join("/".join(f"{o[k_][m]:.1f}" for m in ms) + f" read {o[k_]['read']}" for k_ in ("max1", "max2")))
    if a.fuse:  # ---------- one learned score (weights from dev), then asking the user over several turns
        VAR = ([(f"b{a.qlk_ptok}", a.qlk_ptok, False)] if a.qlk_ptok and a.qlk_ptok != a.ptok else []) + ([(f"a{a.qlk_ptok or a.ptok}", a.qlk_ptok or a.ptok, True)] if a.qlk_adapter else [])
        ALL = tuple(TOOLS); FE = {}; FN = [f"qlk_b{a.ptok}"] + [f"qlk_{v[0]}" for v in VAR] + ["bm25", "map", "tfidf", "lmemb"] + (["arctic"] if "arctic" in TOOLS else []); inf = float("inf")
        for s in S:
            for v in VAR:
                check(cache["sets"][s]["base"], True, s, v)
        if "arctic" in TOOLS:  # every query's embedding in one go (the feature needs the cosine to every passage of the pool)
            arc_Q(sorted({e["q"] for s in S for e in cache["sets"][s]["base"] + list(cache["sets"][s].get("memo", {}).values())}))
        pool_of = lambda e, wide: list(dict.fromkeys(p for l in of(e, ALL, wide) for p in l)); gdocs = lambda r: set(r["docs"]) if "docs" in r else {DOC[r["chunk"]]}
        isgold = lambda r, p: ids[p] == r["chunk"] if a.fuse_gold == "leaf" and "chunk" in r else DOC[ids[p]] in gdocs(r)
        complete = lambda e: all(t in e for t in TOOLS) and all(str(p) in e["judge"] and all(str(p) in e.get("q2", {}).get(v[0], {}) for v in VAR) for p in want(e, False))

        def aux(e):  # what needs no model: BM25 scores and tf-idf cosines of the query, the map's log-probs, lmemb ranks
            if id(e) not in FE:
                if "tf" not in st:
                    st["tf"] = (ZN["emb"], ZN) if "vocab" in ZN else tfidf_fit(txt, a.svd)
                FE[id(e)] = (np.array(bm.scores(e["q"])), (tfidf_embed([e["q"]], st["tf"][1]) @ st["tf"][0].T)[0], {p: lp for R in e.get("map", []) for p, lp in R}, {p: j for j, p in enumerate(e.get("lmemb", []))},
                             (arc_Q([e["q"]]) @ arc_X().T)[0] if "arctic" in TOOLS else None)
            return FE[id(e)]

        def feats(e, C):
            b, tf, mp, lm, ac = aux(e); z = lambda x: (x - x.mean()) / (x.std() + 1e-6)
            cols = [z(np.array([e["judge"][str(p)][1] for p in C]))] + [z(np.array([e["q2"][v[0]][str(p)] for p in C])) for v in VAR]
            cols += [b[C] / max(float(b[C].max()), 1e-9), np.array([max(mp.get(p, -12.0), -12.0) / 12 + 1 for p in C]), tf[C], np.array([1 / (1 + lm[p]) if p in lm else 0.0 for p in C])]
            cols += [ac[C]] if ac is not None else []
            return np.stack(cols, 1)

        def fit(data):  # softmax over each pool, the gold candidates on top; standardised features, a light L2
            mu = np.concatenate([x for x, _ in data]).mean(0); sd = np.concatenate([x for x, _ in data]).std(0) + 1e-6
            with torch.enable_grad():
                u = torch.ones(len(mu), dtype=torch.float64, requires_grad=True); opt = torch.optim.LBFGS([u], max_iter=200, line_search_fn="strong_wolfe")
                D_ = [(torch.tensor((x - mu) / sd), torch.tensor(g)) for x, g in data]

                def closure():  # w = u * u: no feature may count against a candidate (every one is 'more is better'); keeps a small dev set from fitting noise
                    opt.zero_grad(); w = u * u; loss = sum(torch.logsumexp(x @ w, 0) - torch.logsumexp((x @ w)[g], 0) for x, g in D_) / len(D_) + 1e-3 * (w ** 2).sum(); loss.backward(); return loss
                opt.step(closure)
            return (u * u).detach().numpy(), mu, sd
        fscore = lambda e, C, W: dict(zip(C, ((feats(e, C) - W[1]) / W[2]) @ W[0]))
        dv = S["dev"]; ZD = cache["sets"]["dev"]; data = []; top1 = lambda x, g, W: bool(g[int(np.argmax(((x - W[1]) / W[2]) @ W[0]))])
        for r, e in zip(dv, ZD["base"]):
            C = pool_of(e, False); g = np.array([isgold(r, p) for p in C])
            if g.any() and not g.all():
                data.append((feats(e, C), g))
        assert len(data) >= 10, "too few dev questions with the gold in the pool to fit the weights"
        W = fit(data); cv = [top1(x, g, fit([d for j, d in enumerate(data) if j % 5 != k])) for k in range(5) for x, g in data[k::5]]
        res["fuse"] = dict(features=FN, weights=[round(float(v), 3) for v in W[0]], gold=a.fuse_gold, dev_questions=len(dv), dev_fitted_on=len(data),
                           dev_top1_qlk_alone=pct([bool(g[int(np.argmax(x[:, 0]))]) for x, g in data]), dev_top1_fused_5fold=pct(cv), dev_top1_fused_refit=pct([top1(x, g, W) for x, g in data]),
                           note="weights on standardised features, fitted on dev questions only (same authors as the training questions: the map / adapter features look better there than on the test)")
        print(f"\n== {a.tag} | --fuse dev: weights fitted on {len(data)} of {len(dv)} dev questions (the others: gold not in the pool, or nothing but gold) ==\n   " + "  ".join(f"{k} {v:+.3f}" for k, v in zip(FN, W[0]))
              + f"\n   dev top-1 among those questions: question likelihood alone {res['fuse']['dev_top1_qlk_alone']} | fused, 5-fold {res['fuse']['dev_top1_fused_5fold']} | fused, refit {res['fuse']['dev_top1_fused_refit']}\n   {res['fuse']['note']}")

        def first(e, W_=None):  # first look: best fused score, margin to the best passage of another document
            sc = fscore(e, pool_of(e, False), W if W_ is None else W_); o = sorted(sc, key=lambda p: -sc[p]); oth = next((sc[p] for p in o[1:] if DOC[ids[p]] != DOC[ids[o[0]]]), None)
            return sc[o[0]], inf if oth is None else sc[o[0]] - oth
        d0 = [first(e) for e in ZD["base"]]; QS = sorted({float(x) for x in a.ask_qs.split(",") if x} | {a.ask_q})
        thr_of = lambda d0: {q: (float(np.quantile([b for b, _ in d0], q)), float(np.quantile([min(m, 1e6) for _, m in d0], q))) for q in QS}; THR = thr_of(d0)
        XF = {}  # --fuse xfold: set -> (fold of each question, per fold (weights, thresholds))
        if a.fuse == "xfold":
            res["fuse_xfold"] = {}
            for s in [s for s in S if s not in AUTO]:
                rows = S[s]; ZB = cache["sets"][s]["base"]; gk = lambda r: dom(sorted(gdocs(r))[0]) if synth(a) else sorted(gdocs(r))[0]
                G_ = sorted({gk(r) for r in rows}); random.Random(f"xfold|{a.seed}").shuffle(G_); fo = {g: j % a.xk for j, g in enumerate(G_)}; F = [fo[gk(r)] for r in rows]; per = []
                for k in range(a.xk):
                    dk = [(feats(e, C), g) for r, e, f_ in zip(rows, ZB, F) if f_ != k for C in [pool_of(e, False)] for g in [np.array([isgold(r, p) for p in C])] if g.any() and not g.all()]
                    Wk = fit(dk); per.append((Wk, thr_of([first(e, Wk) for e, f_ in zip(ZB, F) if f_ != k]), len(dk)))
                XF[s] = (F, per); fx = [top1(feats(e, C), g, per[f_][0]) for r, e, f_ in zip(rows, ZB, F) for C in [pool_of(e, False)] for g in [np.array([isgold(r, p) for p in C])] if g.any() and not g.all()]
                res["fuse_xfold"][s] = dict(k=a.xk, by="organisation" if synth(a) else "document", groups=len(G_), fold_questions=[F.count(k) for k in range(a.xk)], fitted_on=[x[2] for x in per],
                                            weights=[[round(float(v), 3) for v in x[0][0]] for x in per], top1_fused_among_gold_in_pool=pct(fx), gold_in_pool=len(fx),
                                            thresholds={q: [dict(best=round(x[1][q][0], 3), margin=round(x[1][q][1], 3)) for x in per] for q in QS})
                print(f"\n== {a.tag} | {s} | --fuse xfold: {a.xk} folds by {res['fuse_xfold'][s]['by']} ({len(G_)} groups; questions per fold {res['fuse_xfold'][s]['fold_questions']}), weights fitted on the other folds ==\n   "
                      + "\n   ".join(f"fold {k}: " + "  ".join(f"{n_} {v:+.3f}" for n_, v in zip(FN, x[0][0])) for k, x in enumerate(per))
                      + f"\n   top-1 (fused, held-out fold) among the {len(fx)} questions with gold in the pool: {pct(fx)}   (dev weights: {pct([top1(feats(e, C), g, W) for r, e in zip(rows, ZB) for C in [pool_of(e, False)] for g in [np.array([isgold(r, p) for p in C])] if g.any() and not g.all()])})")
        GD = {d: dom(d) if synth(a) else M["tables"]["doc"][cs[0]][0] for d, cs in byd.items()}; title = lambda d: (CH[byd[d][0]].get("title") or (TITLE.get(d, d) if not synth(a) else d)).strip()
        gname = {g: ORG[g] if synth(a) else " ".join(w for w, _ in collections.Counter(w for d in byd if GD[d] == g for w in WR.findall(title(d)) if len(w) > 1).most_common(4)) for g in set(GD.values())}

        def word_for(r, query):  # the gold passage's most distinctive word that the query does not have yet
            sc = collections.Counter()
            for c in [r["chunk"]] if "chunk" in r else byd[r["docs"][0]]:
                for j, w in enumerate(key_w[c]):
                    sc[w] += 0 if w.lower() in query.lower() else 1 / (j + 1)
            return max(sorted(sc), key=lambda w: sc[w]) if sc and max(sc.values()) > 0 else ""

        UL = None
        if a.ask_user == "llm":
            import ask_user
            UL = ask_user.User(os.path.join(a.dir, f"ask_llm_{a.corpus}.json"), a.corpus, a.ask_llm, a.ask_llm_model, a.ask_batch, a.ask_par); MEMO = {}

        def memory(r):  # what the realistic user half-remembers: the gold passage (synth: the gold document's passage nearest the question by BM25), text only, no heading
            if r["q"] not in MEMO:
                if "chunk" in r:
                    c = r["chunk"]
                else:
                    b = bm.scores(r["q"]); c = max(byd[r["docs"][0]], key=lambda c_: b[ids.index(c_)])
                MEMO[r["q"]] = CH[c]["text"]
            return MEMO[r["q"]]

        def sim(r, Z, i, TM, th, perfect, miss, Wq=None, user="oracle", pend=None):
            """one question, at most TM questions to the user -> dict(p, asks [(kind, shown, answer)], read, weak, wrong) or None (a query
            or a realistic user's answer is not in the cache yet).  user llm: the answers of ask_user.User (missing ones go to `pend`)"""
            Wq = W if Wq is None else Wq; wrong = 0
            e0 = Z["base"][i]; e = e0; wide = went = False; ad_ = ag = None; bd = set(); bg = set(); asks = []; read = set(); fw = False; query = r["q"]; gd = gdocs(r); gg = {GD[d] for d in gd}
            ok = lambda p: (ad_ is None or DOC[ids[p]] in ad_) and (ag is None or GD[DOC[ids[p]]] in ag) and DOC[ids[p]] not in bd and GD[DOC[ids[p]]] not in bg
            while True:
                C0 = pool_of(e, wide and e is e0); read |= {(id(e), p) for p in C0}; sc = fscore(e, C0, Wq); C = [p for p in C0 if ok(p)]
                if C:
                    o = sorted(C, key=lambda p: -sc[p]); best = sc[o[0]]; oth = next((sc[p] for p in o[1:] if ad_ is not None or DOC[ids[p]] != DOC[ids[o[0]]]), None); mg = inf if oth is None else best - oth
                    weak = mg < th[1] if ad_ is not None else best < th[0] or mg < th[1]  # the user has named the document: only the passage inside it is open
                    weak = weak and not (ad_ is not None and synth(a))  # synth: the document is the answer
                else:  # nothing of the pool fits the user's answers: BM25 inside what they allow
                    allp = [p for p in range(len(ids)) if ok(p)]; b = aux(e)[0]; o = [max(allp, key=lambda p: b[p])] if allp else C0[:1]; weak = not (ad_ is not None and synth(a))
                if not weak or (went and len(asks) >= TM):
                    break
                if not went:  # go back first (free): every tool twice as deep
                    went = wide = True; continue
                docs = list(dict.fromkeys(DOC[ids[p]] for p in o[:12]))[:4]; gs = list(dict.fromkeys(GD[d] for d in docs)); nd = len({DOC[ids[p]] for p in C})
                kind = "word" if fw or len(docs) < 2 or ad_ is not None else "group" if len(gs) >= 2 and ag is None and nd > len(docs) else "doc"
                if kind == "word":
                    if user == "llm":
                        it = dict(q=r["q"], kind="word", query=query, memory=memory(r)); an = UL.get(it)
                        if an is None:
                            pend[UL.key(it)] = it; return None
                        w = an["hint"]
                        if not w:  # '모름': the question was spent, nothing more to go on
                            asks.append(("word", [], "모름")); break
                    else:
                        w = word_for(r, query)
                        if not w:
                            break
                    query = f"{query} {w}"; e2 = Z.get("memo", {}).get(query)
                    if e2 is None or not complete(e2):
                        miss.add(query); return None
                    e = e2; fw = False; asks.append(("word", [], w)); continue
                opts = docs if kind == "doc" else gs; gold = gd if kind == "doc" else gg
                if perfect and not gold & set(opts):
                    opts = opts[:-1] + [sorted(gold)[0]]
                shown = [title(x) if kind == "doc" else gname[x] for x in opts]; dunno = False
                if user == "llm":  # the realistic user picks by what it remembers: possibly a wrong option, '없음' or '모름'
                    it = dict(q=r["q"], kind=kind, shown=shown, memory=memory(r)); an = UL.get(it)
                    if an is None:
                        pend[UL.key(it)] = it; return None
                    hit = [opts[an["pick"] - 1]] if an["pick"] >= 1 else []; dunno = an["pick"] < 0; wrong += bool(hit and hit[0] not in gold)
                else:
                    hit = [x for x in opts if x in gold]
                if hit and kind == "doc":
                    ad_ = {hit[0]}
                elif hit:
                    ag = {hit[0]}
                elif dunno:  # '모름': nothing is excluded, the next question asks for a word
                    fw = True
                else:  # '없음': the shown ones are out, the search widens, the next question asks for a word
                    (bd if kind == "doc" else bg).update(opts); fw = wide = True
                asks.append((kind, shown, shown[opts.index(hit[0])] if hit else "모름" if dunno else "없음"))
            return dict(p=o[0], asks=asks, read=len(read), weak=bool(weak), wrong=wrong)

        NEWP = a.ask_policy != "old"  # ---- the new asking policy (rows T<t>n): content cards, soft posterior, expected-information choice
        if NEWP:
            assert UL is not None and a.fuse == "xfold", "--ask-policy new|both needs --ask-user llm and --fuse xfold"
            import cards as cards_mod
            GRP = collections.defaultdict(list)
            for d in byd:
                GRP[GD[d]].append(d)
            CARD = cards_mod.ensure(os.path.join(HERE, "memwork", f"cards_{a.corpus}.json"), CH, ids, DOC, dict(GRP), a.ask_llm_model if a.ask_llm == "claude" else "", a.ask_batch, a.ask_par)
            PU = not synth(a); uof = (lambda p: p) if PU else (lambda p: DOC[ids[p]]); pix = {c: j for j, c in enumerate(ids)}
            gunits = lambda r: {pix[r["chunk"]]} if PU and "chunk" in r else {pix[c] for d in gdocs(r) for c in byd[d]} if PU else set(gdocs(r))
            KINDS = ("group", "doc", "passage")

            def lse(v):
                m_ = max(v); return m_ + math.log(sum(math.exp(x - m_) for x in v))

            def upost(lp, lo):  # -> unit -> mass, the mass outside the pool
                U = collections.defaultdict(list)
                for p, v in lp.items():
                    U[uof(p)].append(v)
                lu = {u: lse(v) for u, v in U.items()}; z = lse(list(lu.values()) + [lo])
                return {u: math.exp(v - z) for u, v in lu.items()}, math.exp(lo - z)
            ent = lambda xs: -sum(x * math.log(x) for x in xs if x > 1e-300)

            def start(e0, Wq, th):  # the old T0: first look, go back (every tool twice as deep) when weak -> scores of the pool
                sc = fscore(e0, pool_of(e0, False), Wq); o = sorted(sc, key=lambda p: -sc[p]); oth = next((sc[p] for p in o[1:] if DOC[ids[p]] != DOC[ids[o[0]]]), None)
                return fscore(e0, pool_of(e0, True), Wq) if sc[o[0]] < th[0] or (inf if oth is None else sc[o[0]] - oth) < th[1] else sc

            def init(sc, tau, pout):  # log masses: softmax(score / tau) over the pool scaled to 1 - pout, and log pout outside
                lp = {p: v / tau for p, v in sc.items()}; z = lse(list(lp.values())); return {p: v - z + math.log(1 - pout) for p, v in lp.items()}, math.log(pout)

            def calib(rows, S0, F, k):  # from the questions of the OTHER folds only: tau, the mass outside the pool, the stop threshold
                J = [j for j in range(len(rows)) if F[j] != k]; gu = [gunits(rows[j]) for j in J]
                pout = float(min(0.5, max(0.02, 1 - np.mean([any(uof(p) in g for p in S0[j]) for j, g in zip(J, gu)]))))

                def nll(tau):
                    t_ = 0.0
                    for j, g in zip(J, gu):
                        pu, po = upost(*init(S0[j], tau, pout)); m_ = sum(pu.get(u, 0.0) for u in g); t_ -= math.log(m_ if m_ > 0 else po)
                    return t_
                tau = float(min(np.exp(np.linspace(math.log(0.25), math.log(4.0), 25)), key=nll)); v = []
                for j, g in zip(J, gu):
                    pu, _ = upost(*init(S0[j], tau, pout)); u = max(pu, key=pu.get); v.append((pu[u], u in g))
                # theta: ask while the top mass lies where the top unit is right less than --ask-conf of the time.  Sliding windows of
                # w questions over the sorted top masses; theta = the centre of the highest window still below --ask-conf
                v.sort(key=lambda x: x[0]); w_ = max(10, len(v) // 8); fails = [x for x in range(len(v) - w_ + 1) if np.mean([c for _, c in v[x:x + w_]]) < a.ask_conf]
                th = 0.0 if not fails else 1.01 if fails[-1] + w_ >= len(v) else v[fails[-1] + w_ // 2][0]
                return dict(tau=round(tau, 4), pout=round(pout, 4), theta=round(float(th), 4), acc_t0=round(float(np.mean([c for _, c in v])), 4))

            def objf(pu, po):  # the uncertainty to reduce: synth H(document); real (1 - --eig-beta) H(document) + --eig-beta H(passage)
                if not PU:
                    return ent(list(pu.values()) + [po])
                dm_ = collections.defaultdict(float)
                for u, x in pu.items():
                    dm_[DOC[ids[u]]] += x
                return (1 - a.eig_beta) * ent(list(dm_.values()) + [po]) + a.eig_beta * ent(list(pu.values()) + [po])

            # the user model: gold among the options -> that option w.p. pc, else uniformly one of the other m answers (incl. '없음');
            # gold not among them -> '없음' w.p. pn, else uniformly one of the m options
            ulik = lambda o, ans, pc, pn, m_: (pc if o == ans else (1 - pc) / m_) if o > 0 else (pn if ans == 0 else (1 - pn) / m_)

            def eig(pu, po, sets, pc, pn):  # expected reduction of objf under the user model
                m_ = len(sets); oi = {u: j + 1 for j, S_ in enumerate(sets) for u in S_}; h = 0.0
                for ans in range(m_ + 1):
                    L_ = lambda u: ulik(oi.get(u, 0), ans, pc, pn, m_); w_ ={u: x * L_(u) for u, x in pu.items()}; wo = po * L_(None); P_ = sum(w_.values()) + wo
                    if P_ > 0:
                        h += P_ * objf({u: x / P_ for u, x in w_.items()}, wo / P_)
                return objf(pu, po) - h

            def simn(r, Z, i, TM, Wq, th, P, miss, pend):
                """the new policy, realistic user -> dict(p, asks, rec, read, weak, wrong) or None (a query / an answer not cached yet)"""
                sc = start(Z["base"][i], Wq, th); lb, lo = init(sc, P["tau"], P["pout"]); gu = gunits(r); query = r["q"]; asks = []; rec = []; seen = set(); wdead = False; wrong = 0; read = set(sc)
                AN = []  # the answers so far: (kind, options, log-likelihood per answer index 0..m): a passage's bump = sum over them of L[its option]
                oix = lambda kind, opts, p: next((j + 1 for j, x in enumerate(opts) if x == (GD[DOC[ids[p]]] if kind == "group" else DOC[ids[p]] if kind == "doc" else p)), 0)
                total = lambda: ({p: x + sum(L[oix(k, o, p)] for k, o, L in AN) for p, x in lb.items()}, lo + sum(L[0] for _, _, L in AN))
                lp, lt = total()
                while len(asks) < TM:
                    pu, po = upost(lp, lt)
                    if max(pu.values()) >= P["theta"]:
                        break
                    h0 = objf(pu, po); dm =collections.defaultdict(float); gm = collections.defaultdict(float); ps = sorted(lp, key=lambda p: -lp[p])
                    for p in lp:
                        dm[DOC[ids[p]]] += math.exp(lp[p])
                    for d, v in dm.items():
                        gm[GD[d]] += v
                    docs = sorted(dm, key=lambda d: -dm[d]); grs = sorted(gm, key=lambda g: -gm[g]); cands = []
                    if len(grs) >= 2:
                        cands.append(("group", grs[:4], [{uof(p) for p in lp if GD[DOC[ids[p]]] == g} for g in grs[:4]]))
                    if len(docs) >= 2:
                        cands.append(("doc", docs[:4], [{uof(p) for p in lp if DOC[ids[p]] == d} for d in docs[:4]]))
                    if PU and len(ps) >= 2:
                        cands.append(("passage", ps[:4], [{p} for p in ps[:4]]))
                    best = None
                    for kind, opts, sets in cands:
                        if (kind, tuple(opts)) not in seen:
                            v = eig(pu, po, sets, P["pc"][kind], P["pn"][kind])
                            if best is None or v > best[0] + 1e-12:
                                best = (v, kind, opts, sets)
                    if not wdead and (best is None or P["rho"] * h0 > best[0] + 1e-12):
                        best = (P["rho"] * h0, "word", None, None)
                    if best is None or best[0] <= 1e-4:
                        break
                    v, kind, opts, sets = best
                    if kind == "word":
                        it = dict(q=r["q"], kind="word", query=query, memory=memory(r)); an = UL.get(it)
                        if an is None:
                            pend[UL.key(it)] = it; return None
                        w = an["hint"]
                        if not w:  # '모름': nothing to go on, no second word question
                            wdead = True; asks.append(("word", [], "모름")); rec.append(dict(kind="word", eig=round(v, 4), h0=round(h0, 4), h1=round(h0, 4))); continue
                        q2 = f"{query} {w}"; e2 = Z["memo"].get(q2)
                        if e2 is None or not complete(e2):
                            miss.add(q2); return None
                        # a bump, not a replacement: the search's base becomes the geometric mix (1 - hint_w) x before + hint_w x the search on query + hint
                        query = q2; C2 = pool_of(e2, False); read |= set(C2); l2, _ = init(fscore(e2, C2, Wq), P["tau"], P["pout"]); f1 = min(lb.values()) - 1; f2 = min(l2.values()) - 1
                        for p in C2:
                            lb.setdefault(p, f1)
                        lb = {p: (1 - a.hint_w) * x + a.hint_w * l2.get(p, f2) for p, x in lb.items()}; lp, lt = total(); pu1, po1 = upost(lp, lt)
                        asks.append(("word", [], w)); rec.append(dict(kind="word", eig=round(v, 4), h0=round(h0, 4), h1=round(objf(pu1, po1), 4))); continue
                    seen.add((kind, tuple(opts)))
                    shown = [CARD["group"][g] for g in opts] if kind == "group" else [CARD["doc"][d] for d in opts] if kind == "doc" else [CARD["passage"][ids[p]] for p in opts]
                    gi = next((j + 1 for j, S_ in enumerate(sets) if S_ & gu), 0)
                    it = dict(q=r["q"], kind=kind, shown=shown, memory=memory(r)); an = UL.get(it)
                    if an is None:
                        pend[UL.key(it)] = it; return None
                    ai = an["pick"] if an["pick"] >= 0 else None
                    if ai is not None:  # soft update; '모름' (None) changes nothing
                        pc = P["pc"][kind]; pn = P["pn"][kind]; m_ = len(sets)
                        Lf = (lambda o: (a.soft_b if o == ai else 0.0) if ai > 0 else (-a.soft_none if o > 0 else 0.0)) if a.soft_b > 0 else (lambda o: math.log(ulik(o, ai, pc, pn, m_)))
                        AN.append((kind, opts, [Lf(o) for o in range(m_ + 1)])); lp, lt = total(); wrong += bool(ai > 0 and ai != gi)
                    pu1, po1 = upost(lp, lt)
                    asks.append((kind, shown, "모름" if ai is None else "없음" if ai == 0 else shown[ai - 1]))
                    rec.append(dict(kind=kind, eig=round(v, 4), h0=round(h0, 4), h1=round(objf(pu1, po1), 4), g=gi, a=-1 if ai is None else ai))
                pu, _ = upost(lp, lt)
                return dict(p=max(lp, key=lp.get), asks=asks, rec=rec, read=len(read), weak=max(pu.values()) < P["theta"], wrong=wrong)

            def est(o, F, k, d0=0.7, dn=0.3, r0=0.5, n0=5):  # the user model per kind (pc: gold shown -> picked; pn: gold not shown -> '없음') and rho (word),
                cnt = {kd: [0, 0] for kd in KINDS}; cnn = {kd: [0, 0] for kd in KINDS}; dh = []  # from the first stage's answers, OTHER folds only, smoothed; '모름' left out
                for j, x in enumerate(o):
                    if F[j] != k:
                        for rc in x["rec"]:
                            if rc["kind"] == "word":
                                dh.append(max(0.0, (rc["h0"] - rc["h1"]) / rc["h0"]) if rc["h0"] > 0 else 0.0)
                            elif rc["a"] >= 0:
                                c_ = cnt if rc["g"] > 0 else cnn; c_[rc["kind"]][0] += rc["a"] == rc["g"]; c_[rc["kind"]][1] += 1
                sm = lambda c, t_, d: round(min(0.95, max(0.3, (c + n0 * d) / (t_ + n0))), 4)
                return dict(pc={kd: sm(c, t_, d0) for kd, (c, t_) in cnt.items()}, pn={kd: sm(c, t_, dn) for kd, (c, t_) in cnn.items()}, rho=round(min(0.95, max(0.05, (sum(dh) + n0 * r0) / (len(dh) + n0))), 4),
                            n={kd: t_ for kd, (_, t_) in cnt.items()}, n_absent={kd: t_ for kd, (_, t_) in cnn.items()}, n_word=len(dh))

            def flips(rows, o0, o1):  # against T0: right -> wrong (hurt), wrong -> right (help); % of all questions and of T0-right ones
                out_ = {}
                for m_, ok_ in (("doc", lambda r, p: DOC[ids[p]] in gdocs(r)), ("leaf", lambda r, p: "chunk" in r and ids[p] == r["chunk"])):
                    if m_ == "leaf" and not PU:
                        continue
                    c0 = [ok_(r, x["p"]) for r, x in zip(rows, o0)]; c1 = [ok_(r, x["p"]) for r, x in zip(rows, o1)]
                    out_[m_] = dict(hurt=pct([x and not y for x, y in zip(c0, c1)]), help=pct([y and not x for x, y in zip(c0, c1)]), hurt_of_t0_right=pct([not y for x, y in zip(c0, c1) if x]))
                return out_
        HEAD ="the simulated user KNOWS where the gold answer is (picks the option that holds it, else '없음'; gives a distinctive word of the gold passage): what asking is worth at best, not what a real user is sure to give"
        res["ask"] = dict(note=HEAD, thresholds_from_dev={q: dict(best=round(t[0], 3), margin=round(t[1], 3)) for q, t in THR.items()}, sets={}); TS = list(range(a.ask_turns + 1))
        for s, rows in S.items():
            Z = cache["sets"][s]; n = len(rows); Z.setdefault("memo", {})
            for A_ in Z.get("ask", {}).get("word", {}).values():  # the one-question runs made before have the first word query already
                Z["memo"].setdefault(A_["q"], A_)
            conf = [(q, TM, pf) for q in QS for TM in TS for pf in (False, True) if TM or not pf]
            xf = s in XF; Wi = (lambda i: XF[s][1][XF[s][0][i]][0]) if xf else (lambda i: W); Ti = (lambda i, q: XF[s][1][XF[s][0][i]][1][q]) if xf else (lambda i, q: THR[q])
            confu = [(a.ask_q, TM, "u") for TM in TS[1:]] if UL is not None and s not in AUTO else []  # the realistic user: the main threshold only
            while True:
                miss = set(); pend = {}
                out = {c: [sim(r, Z, i, c[1], Ti(i, c[0]), c[2], miss, Wi(i)) for i, r in enumerate(rows)] for c in conf}
                out.update({c: [sim(r, Z, i, c[1], Ti(i, c[0]), False, miss, Wi(i), "llm", pend) for i, r in enumerate(rows)] for c in confu})
                if not miss and not pend:
                    break
                if pend:
                    UL.answer(list(pend.values()))
                if miss:
                    E = [Z["memo"].setdefault(q, dict(q=q, judge={})) for q in sorted(miss)]; fill(E, f"{s} ask"); check(E, False, f"{s} ask")
                    for v in VAR:
                        check(E, False, f"{s} ask", v)
            B0 = Z["base"]; one = lambda e, wide, f: (lambda C: max(C, key=f(e, C)))(pool_of(e, wide)); bysc = lambda e, C: (lambda sc: sc.get)(fscore(e, C, W))
            preds = {f"all+qlk_b{a.ptok}": [[ad(one(e, False, lambda e, C: lambda p: e["judge"][str(p)][1]))] for e in B0]}
            for v in VAR:
                preds[f"all+qlk_{v[0]}"] = [[ad(one(e, False, lambda e, C, v=v: lambda p: e["q2"][v[0]][str(p)]))] for e in B0]
            preds["all+fuse"] = [[ad(one(e, False, bysc))] for e in B0]; preds["all+fuse+deep"] = [[ad(one(e, True, bysc))] for e in B0]; meta = {}
            if xf:  # every question scored by the weights of the folds that do not hold its document / organisation
                xsc = lambda i: lambda e, C: (lambda sc: sc.get)(fscore(e, C, Wi(i)))
                preds["all+xfold"] = [[ad(one(e, False, xsc(i)))] for i, e in enumerate(B0)]; preds["all+xfold+deep"] = [[ad(one(e, True, xsc(i)))] for i, e in enumerate(B0)]
            for (q, TM, pf), o in out.items():
                if q == a.ask_q:
                    preds[f"T{TM}{'*' if pf is True else 'u' if pf == 'u' else ''}"] = [[ad(x["p"])] for x in o]
                na = sum(len(x["asks"]) for x in o); kinds = collections.Counter(k for x in o for k, _, _ in x["asks"])
                meta[q, TM, pf] = dict(asks=round(na / n, 2), asked=pct([bool(x["asks"]) for x in o]), read=round(sum(x["read"] for x in o) / n, 1), unresolved=pct([x["weak"] for x in o]),
                                       mix={k: round(v / max(1, na) * 100, 1) for k, v in sorted(kinds.items())}, none=round(sum(ans == "없음" for x in o for _, _, ans in x["asks"]) / max(1, na) * 100, 1))
                if pf == "u":  # the realistic user: '모름' share of answers, wrong picks per option question
                    nop = sum(k != "word" for x in o for k, _, _ in x["asks"])
                    meta[q, TM, pf].update(dunno=round(sum(ans == "모름" for x in o for _, _, ans in x["asks"]) / max(1, na) * 100, 1), wrong_pick=round(sum(x["wrong"] for x in o) / max(1, nop) * 100, 1))
            NPR = None
            if NEWP and confu:  # the new policy: calibration per fold, stage A (p_correct 0.7, rho 0.5), stage B (estimated from stage A)
                F = XF[s][0]; S0 = [start(Z["base"][i], Wi(i), Ti(i, a.ask_q)) for i in range(n)]; CAL = [calib(rows, S0, F, k) for k in range(a.xk)]; c0 = dict(UL.C["_meta"])

                def runn(Pk):
                    while True:
                        miss = set(); pend = {}
                        o = {TM: [simn(r, Z, i, TM, Wi(i), Ti(i, a.ask_q), Pk[F[i]], miss, pend) for i, r in enumerate(rows)] for TM in TS[1:]}
                        if not miss and not pend:
                            return o
                        if pend:
                            UL.answer(list(pend.values()))
                        if miss:
                            E = [Z["memo"].setdefault(q, dict(q=q, judge={})) for q in sorted(miss)]; fill(E, f"{s} ask-new"); check(E, False, f"{s} ask-new")
                            for v in VAR:
                                check(E, False, f"{s} ask-new", v)
                pc0 = 0.7 if a.ask_pc == "est" else float(a.ask_pc)
                PA = [dict(CAL[k], pc={kd: pc0 for kd in KINDS}, pn={kd: a.ask_pn for kd in KINDS}, rho=a.word_rho) for k in range(a.xk)]; outA = runn(PA); PB = PA; outB = outA; EST = None
                if a.ask_pc == "est" and TS[1:]:
                    EST = [est(outA[TS[-1]], F, k, d0=pc0, dn=a.ask_pn, r0=a.word_rho) for k in range(a.xk)]; PB = [dict(CAL[k], pc=EST[k]["pc"], pn=EST[k]["pn"], rho=EST[k]["rho"]) for k in range(a.xk)]; outB = runn(PB)
                o0 = out[a.ask_q, 0, False]
                for TM in TS[1:]:
                    o = outB[TM]; preds[f"T{TM}n"] = [[ad(x["p"])] for x in o]; na = sum(len(x["asks"]) for x in o); kinds = collections.Counter(k for x in o for k, _, _ in x["asks"]); nop = sum(k != "word" for x in o for k, _, _ in x["asks"])
                    meta[a.ask_q, TM, "n"] = dict(asks=round(na / n, 2), asked=pct([bool(x["asks"]) for x in o]), read=round(sum(x["read"] for x in o) / n, 1), unresolved=pct([x["weak"] for x in o]),
                                                  mix={k: round(v / max(1, na) * 100, 1) for k, v in sorted(kinds.items())}, none=round(sum(ans == "없음" for x in o for _, _, ans in x["asks"]) / max(1, na) * 100, 1),
                                                  dunno=round(sum(ans == "모름" for x in o for _, _, ans in x["asks"]) / max(1, na) * 100, 1), wrong_pick=round(sum(x["wrong"] for x in o) / max(1, nop) * 100, 1))
                c1 = UL.C["_meta"]
                NPR = dict(calib=CAL, stage_a=dict(params=PA, **{f"T{TM}": score(rows, dict(x=[[ad(x["p"])] for x in outA[TM]]), T, DOC)["all"]["x"] for TM in TS[1:]}), estimated=EST, params=PB,
                           flips=dict(u={f"T{TM}u": flips(rows, o0, out[a.ask_q, TM, "u"]) for TM in TS[1:]}, n={f"T{TM}n": flips(rows, o0, outB[TM]) for TM in TS[1:]}),
                           kind_eig={k: round(float(np.mean([rc["eig"] for TM in TS[1:] for x in outB[TM] for rc in x["rec"] if rc["kind"] == k] or [0])), 4) for k in KINDS + ("word",)},
                           llm_this_set=dict(calls=c1["calls"] - c0["calls"], dialogues=c1["dialogues"] - c0["dialogues"], cost_usd=round(c1["cost_usd"] - c0["cost_usd"], 6)), cards=CARD["meta"],
                           examples=[dict(q=r["q"], gold=sorted(gdocs(r)), asks=x["asks"], rec=x["rec"], picked=DOC[ids[x["p"]]], wrong=x["wrong"]) for r, x in zip(rows, outB[TS[-1]]) if x["asks"]][:12] if TS[1:] else [],
                           note="new policy: content-card options, soft (Bayes) update, question by expected entropy reduction, stop at top mass >= theta; all calibration from the other xfold folds")
            conf = conf + confu
            G = score(rows, preds, T, DOC); ms = [m for m in ("leaf", "doc", "dom") if m in G["all"]["chance"]]; gs_ = [k for k in G if k.startswith(("type=", "lang=")) and "|" not in k]
            mt = lambda nm: meta.get((a.ask_q, int(nm[1]), "u" if nm.endswith("u") else "n" if nm.endswith("n") else nm.endswith("*"))) if nm[0] == "T" else None
            curve = [dict(quantile=q, turns=TM, perfect=pf, **meta[q, TM, pf], **score(rows, dict(x=[[ad(x["p"])] for x in out[q, TM, pf]]), T, DOC)["all"]["x"]) for q, TM, pf in conf]
            res["ask"]["sets"][s] = dict(rows={nm: dict(mt(nm) or {}, **{k: {m: G[k][nm][m] for m in ms} for k in ["all"] + gs_}) for nm in preds}, groups=G, curve=curve,
                                         examples=[dict(q=r["q"], gold=sorted(gdocs(r)), asks=x["asks"], picked=DOC[ids[x["p"]]]) for r, x in zip(rows, out[a.ask_q, TS[-1], False]) if x["asks"]][:8])
            if confu:
                res["ask"]["sets"][s].update(user_llm=dict(backend=a.ask_llm, model=UL.model, prompt_version=ask_user.PV, usage=dict(UL.C["_meta"]),
                                                           note="realistic user: no titles/IDs; question + half-remembered gold passage + the clarifying question; option number / 없음 / 모름 / short hint"),
                                             examples_llm=[dict(q=r["q"], gold=sorted(gdocs(r)), asks=x["asks"], picked=DOC[ids[x["p"]]], wrong=x["wrong"]) for r, x in zip(rows, out[confu[-1]]) if x["asks"]][:12])
            if NPR is not None:
                res["ask"]["sets"][s]["new_policy"] = NPR
            if xf:
                res["ask"]["sets"][s]["weights"] =f"xfold: T<t> and their thresholds from the {a.xk} folds by {res['fuse_xfold'][s]['by']}; all+fuse = dev weights"
            print(f"\n== {a.tag} | {s} | n {n} | fused score, pool = every tool's top {K} | T<t> = at most t questions to the user, '*' = perfect asker (the gold is always among the options) ==\n   {HEAD}\n"
                  + (f"   T<t>u = the REALISTIC user ({a.ask_llm} {UL.model}): knows no titles/IDs, half-remembers the gold passage; answers an option number / 없음 / 모름 / a short hint; wrong picks are followed\n" if confu else "")
                  + (f"   --fuse xfold: all+xfold and every T<t> use weights fitted on the other {a.xk - 1} folds (split by {res['fuse_xfold'][s]['by']}); weak = below the {a.ask_q} quantiles of those folds' first looks"
                     f" (median over folds: best {np.median([x[1][a.ask_q][0] for x in XF[s][1]]):.3f}, margin {np.median([x[1][a.ask_q][1] for x in XF[s][1]]):.3f}); all+fuse = dev weights\n" if xf else
                     f"   weak = best fused < {THR[a.ask_q][0]:.3f} or margin < {THR[a.ask_q][1]:.3f} (the {a.ask_q} quantiles on dev); weak once: go back, free; still weak: ask\n")
                  + f"{'':18s} {'all ' + '/'.join(ms):>11s} " + " ".join(f"{k.replace('type=', '').replace('lang=', 'lang ')[-8:]:>8s}" for k in gs_) + "   asks/q asked%   read unres%  kinds of question % (없음 = share of answers)")
            for nm in preds:
                x = mt(nm); print(f"{nm:18s} " + "/".join(f"{G['all'][nm][m]:.1f}" for m in ms).rjust(11) + " " + " ".join(f"{G[k][nm]['doc']:8.1f}" for k in gs_)
                                  + (f" {x['asks']:8.2f} {x['asked']:6.1f} {x['read']:6.1f} {x['unresolved']:6.1f}  {x['mix']} 없음 {x['none']}" if x else "")
                                  + (f" 모름 {x['dunno']} wrong-pick {x['wrong_pick']}% of option answers" if x and "wrong_pick" in x else ""))
            print(f"   curve over the threshold quantile (dev): quantile, turns -> {'/'.join(ms)} | asks per question | asked % | unresolved %")
            for c in curve:
                if not c["perfect"] and c["turns"] in (0, TS[-1]):
                    print(f"   q={c['quantile']:<5} T{c['turns']}  " + "/".join(f"{c[m]:.1f}" for m in ms) + f" | {c['asks']:.2f} | {c['asked']:.1f} | {c['unresolved']:.1f}")
            if NPR is not None:
                print(f"\n== {a.tag} | {s} | NEW asking policy (rows T<t>n): content cards, soft Bayes update, expected-information question, stop at top mass >= theta ==\n"
                      f"   per fold (from the other folds): " + "  ".join(f"[tau {c['tau']} out {c['pout']} theta {c['theta']} acc0 {c['acc_t0']}]" for c in NPR["calib"]))
                if NPR["estimated"]:
                    print(f"   stage A (pc {pc0}, pn {a.ask_pn}, rho {a.word_rho}): " + "  ".join(f"T{TM} " + "/".join(f"{NPR['stage_a'][f'T{TM}'][m]:.1f}" for m in ms) for TM in TS[1:])
                          + "\n   estimated from stage A (other folds): " + "  ".join(f"[pc {e_['pc']} pn {e_['pn']} rho {e_['rho']} n {e_['n']} absent {e_['n_absent']} words {e_['n_word']}]" for e_ in NPR["estimated"]))
                print(f"   mean expected entropy reduction of the questions asked, by kind: {NPR['kind_eig']}")
                print(f"   flips against T0 (% of all questions; hurt_of_t0_right = % of the T0-right ones that turned wrong):")
                for pol in ("u", "n"):
                    for nm_, f_ in NPR["flips"][pol].items():
                        print(f"   {nm_:5s} " + " | ".join(f"{m_}: hurt {v['hurt']:.1f} help {v['help']:.1f} hurt_of_t0_right {v['hurt_of_t0_right']:.1f}" for m_, v in f_.items()))
                print(f"   LLM user this set: {NPR['llm_this_set']}; cards: {NPR['cards']}")
        save()
    json.dump(res, open(os.path.join(a.dir, f"search_res_{a.tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("saved", os.path.join(a.dir, f"search_res_{a.tag}.json"))


TSM, TSL = (1, 2, 4), (0, 0.5, 1, 2)


def twostage(a):
    """eval --tag T --twostage [--ts-level 1|2|both]: the map as a region filter in front of BM25.  Stage 1: the adapter's probability
    of every level-1 node and of every level-1+2 node (exact, among the valid addresses) -> its top m = 1, 2, 4 nodes.  Stage 2:
    BM25 (as `ref`) over the passages inside those nodes; score = BM25 / the best BM25 in the candidate set + lambda * log p(node),
    lambda 0 / 0.5 / 1 / 2 (m = 1: lambda changes nothing).  Rows: g = the adapter alone (constrained greedy leaf), bm25 = BM25 over
    everything, orc1 / orc2 = BM25 inside the gold level-1 / level-2 node (upper bound of a perfect stage 1), L<level>m<m>x<lambda>.
    Stage 1 is cached in ts_cache_<tag>.json (node log-probs + greedy leaf per question): with the cache the command needs no
    model.  Nothing is tuned here: every setting is reported.  -> ts_res_<tag>.json"""
    targ = json.load(open(os.path.join(a.dir, "lora_" + a.tag, "map_args.json"))); assert targ["arm"] != "words" and targ.get("label") != "path" and not targ.get("recall"), "digit addresses without --recall only"
    for k, d in (("arm", 0), ("fmt", 0), ("dev_per_chunk", 1), ("seed", 0), ("qdrop", 1.0), ("extra_train", ""), ("extra_only_personas", ""), ("qcap", 0)):
        setattr(a, k, targ.get(k, d))
    M = load_map(a); DOC = M["doc"]; ids = M["chunks"]; T, AS = arm_of(a, M); wd = M["widths"][a.arm]; S, info = sets_of(a, M); S.pop("train300", None)
    trie = trie_of(T, AS); pl = (1 + wd[0], 2 + wd[0] + wd[1]); name = {tuple(ids_of(AS[c]))[:L]: list(T[c][:k]) for c in ids for k, L in ((1, pl[0]), (2, pl[1]))}
    cf = os.path.join(a.dir, f"ts_cache_{a.tag}.json"); cache = json.load(open(cf, encoding="utf-8")) if os.path.exists(cf) else {}; t0 = time.time()
    if any(cache.get("sets", {}).get(s, {}).get("q") != [r["q"] for r in rows] for s, rows in S.items()):
        model = PeftModel.from_pretrained(base(), os.path.join(a.dir, "lora_" + a.tag)).eval(); cache = dict(tag=a.tag, arm=a.arm, sets={})
        for s, rows in S.items():
            P = [ids_of(enc(r["q"])) for r in rows]; nodes, lp = node_lp(model, P, trie, pl)
            cache["sets"][s] = dict(q=[r["q"] for r in rows], nodes1=[name[x] for x in nodes[pl[0]]], nodes2=[name[x] for x in nodes[pl[1]]], lp1=lp[pl[0]], lp2=lp[pl[1]],
                                    g=[list(x[0]) for x in decode(model, P, trie, 1)])
            print(f"stage 1 {s}: {len(rows)} questions {time.time() - t0:.0f}s", flush=True)
        json.dump(cache, open(cf, "w", encoding="utf-8"), ensure_ascii=False)
    else:
        print("stage 1 from", cf, flush=True)
    CH = passages(a); bm = BM25([f"{CH[c]['head']}\n{CH[c]['text']}" for c in ids]); byd = collections.defaultdict(list); mem = collections.defaultdict(list)
    for i, c in enumerate(ids):
        byd[DOC[c]].append(c); mem[T[c][:1]].append(i); mem[T[c][:2]].append(i)

    def pick(b, cand):  # cand: (node, bonus) -> the address of the best passage inside these nodes
        idx = [(i, w) for nd, w in cand for i in mem[nd]]; mx = max(b[i] for i, _ in idx)
        return T[ids[max(idx, key=lambda z: (b[z[0]] / mx if mx > 0 else 0.0) + z[1])[0]]]
    res = dict(tag=a.tag, args=targ, questions=info, twostage=dict(m=TSM, lambdas=TSL, levels=a.ts_level, score="BM25 / best BM25 among the candidates + lambda * log p(node)"), sets={})
    for s, rows in S.items():
        Z = cache["sets"][s]; B = [np.array(bm.scores(r["q"])) for r in rows]; preds = dict(g=[[tuple(x)] for x in Z["g"]], bm25=[[T[ids[int(np.argmax(b))]]] for b in B])
        for L in (1, 2) if a.ts_level == "both" else (int(a.ts_level),):
            nodes = [tuple(x) for x in Z[f"nodes{L}"]]; LP = np.array(Z[f"lp{L}"])
            gold = [sorted({T[c][:L] for c in ([r["chunk"]] if "chunk" in r else [c for d in r["docs"] for c in byd[d]])}) for r in rows]
            preds[f"orc{L}"] = [[pick(b, [(nd, 0.0) for nd in g])] for b, g in zip(B, gold)]
            for m in TSM:
                for lam in TSL if m > 1 else TSL[:1]:
                    preds[f"L{L}m{m}x{lam}"] = [[pick(b, [(nodes[j], lam * float(lp[j])) for j in np.argsort(-lp, kind="stable")[:m]])] for b, lp in zip(B, LP)]
        res["sets"][s] = G = score(rows, preds, T, DOC); ms = [m for m in ("leaf", "doc", "dom") if m in G["all"]["chance"]]; ks = list(G)
        for m in ms:  # one block per measure: rows = methods, columns = question groups
            print(f"\n== {a.tag} | {s} | {m} accuracy % ==\n{'':10s}" + " ".join(f"{k.replace('author=', 'au=').replace('type=', 't=')[-12:]:>12s}" for k in ks) + f"\n{'n':10s}" + " ".join(f"{G[k]['n']:12d}" for k in ks))
            for d in preds:
                print(f"{d:10s}" + " ".join(f"{G[k][d][m]:12.1f}" for k in ks))
    json.dump(res, open(os.path.join(a.dir, f"ts_res_{a.tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("saved", os.path.join(a.dir, f"ts_res_{a.tag}.json"))


def capped(S, cap, room=None, rows=None):
    """rows of the score matrix S take their best column that still has room; the rows with most to lose choose first"""
    k = S.shape[1]; room = list(room) if room is not None else [cap] * k; rows = list(range(len(S))) if rows is None else list(rows); lab = {}; top = np.sort(S, 1)
    for i in sorted(rows, key=lambda i: -(top[i, -1] - (top[i, -2] if k > 1 else 0))):
        j = next((j for j in np.argsort(-S[i], kind="stable") if room[j] > 0), int(np.argmax(room))); lab[i] = int(j); room[j] -= 1
    return lab


def node_purity(t, DOC, syn):
    """share of passages that sit in their node's largest document (synth: also domain), at level 1 and level 2"""
    pur = lambda L, key: round(sum(max(collections.Counter(key(DOC[c]) for c in t if tuple(t[c][:L]) == nd).values()) for nd in {tuple(v[:L]) for v in t.values()}) / len(t) * 100, 1)
    return dict(l1_doc=pur(1, str), l2_doc=pur(2, str), **(dict(l1_domain=pur(1, dom), l2_domain=pur(2, dom)) if syn else {}))


def probes(a, M, targ, held):
    """remap --mode hidden|confusion: views of every passage the adapter did NOT train on.  --probes K pieces of its text drawn as
    --text-aug draws them but with the seed 'probe<--probe-seed>' (a piece whose tokens are exactly a piece the adapter's training
    drew is dropped, unless the passage would be left with none); synth: + the passage's synth/train_div questions (never a wording
    of train / dev / test; refused when the adapter was trained with --extra-train, then give --no-div).  Never dev or test questions."""
    ids = M["chunks"]; key, sent, head = content(a, M, ids); P = {c: [] for c in ids}; nolab = lambda c: []; seen = set()
    old = argparse.Namespace(seed=targ.get("seed", 0), text_aug=targ.get("text_aug", 0)); new = argparse.Namespace(seed=f"probe{a.probe_seed}", text_aug=a.probes)
    for ep in range(math.ceil(targ.get("passes", 10)) + 1 if old.text_aug else 0):
        seen |= {tuple(s) for s, _ in filing(old, ids, key, sent, head, nolab)(ep)}
    drawn = filing(new, ids, key, sent, head, nolab)(0); drop = only = 0
    for i, c in enumerate(ids):
        x = list(dict.fromkeys(tuple(s) for s, _ in drawn[i * a.probes:(i + 1) * a.probes])); fresh = [s for s in x if s not in seen]
        drop += len(x) - len(fresh) if fresh else 0; only += not fresh; P[c] = [list(s) for s in (fresh or x)]
    info = dict(pieces=sum(len(v) for v in P.values()), pieces_dropped_as_trained=drop, passages_with_only_trained_pieces=only, div_questions=0)
    if synth(a) and not a.no_div:
        assert not targ.get("extra_train"), "this adapter was trained with --extra-train: its train_div questions are no fresh probes; give --no-div (text pieces only)"
        held = set(held)
        for j in jl(os.path.join(SYN, "train_div", "*.jsonl")):
            for x in j["items"] if j.get("chunk") in P else []:
                if isinstance(x.get("q"), str) and len(x["q"]) > 3 and norm(x["q"]) not in held:
                    held.add(norm(x["q"])); P[j["chunk"]].append(ids_of(enc(x["q"]))); info["div_questions"] += 1
    info["per_passage"] = [min(len(v) for v in P.values()), round(sum(len(v) for v in P.values()) / len(P), 1), max(len(v) for v in P.values())]
    return P, info


def matched(new, old, names):
    """new cluster id -> one of `names`: the clusters keep the old label they share most passages with (greedy, largest overlap first)"""
    cnt = collections.Counter((int(g), o) for g, o in zip(new, old)); m = {}; used = set()
    for (g, o), _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0][0], str(kv[0][1]))):
        if g not in m and o not in used and o in names:
            m[g] = o; used.add(o)
    free = [x for x in names if x not in used]
    return {g: m[g] if g in m else free.pop(0) for g in sorted({int(g) for g in new})}


@torch.no_grad()
def regroup(a, M, T, AS, targ):
    """remap --mode hidden | confusion: a new tree from how the adapter treats probes it never trained on (see probes()).
    hidden: passage = mean over its probes of the adapter's hidden state at the position that predicts the level-1 digit (after
      "[" in the assistant turn; the last layer, or --hlayer L = hidden_states[L]), centred + L2-normalised.
    confusion: every probe is routed (trie-constrained greedy leaf; --cbeam K: the K beam leaves, 1/K each); C[A, B] = share of A's
      probes that land on B; affinity = (C + C') / 2 + I; spectral embedding (the --sdim top eigenvectors of D^-1/2 A D^-1/2, rows
      L2-normalised).
    Both: the balanced k-means of `build` on that embedding (same k1 / k2 as the adapter's table, cap --cap, seed of the adapter),
    leaf by distance to the level-2 centroid.  New nodes take the digit of the old node they share most passages with, so
    moved_l1 / moved_l2 = passages whose node changed under the best relabelling; kept_pairs = share of the old node's passage pairs
    that are still together."""
    assert a.levels == "both", "--mode hidden / confusion rebuild both levels"
    ids = M["chunks"]; DOC = M["doc"]; n = len(ids); tr, dv, mt, _ = pool(a, M); P, info = probes(a, M, targ, {norm(r["q"]) for r in tr + dv + mt})
    flat = [(i, p) for i, c in enumerate(ids) for p in P[c]]; idx = np.array([i for i, _ in flat]); cnt = np.bincount(idx, minlength=n); assert cnt.min() > 0
    print(f"probes {info} | e.g. {[tok.decode(p).split('질문: ')[-1].split(END)[0][:50] for _, p in flat[:3]]}", flush=True)
    model = PeftModel.from_pretrained(base(), os.path.join(a.dir, "lora_" + a.tag)).eval(); core = core_of(model); ex = {}
    if a.mode == "hidden":
        seqs = [p + ids_of("[") for _, p in flat]; order = sorted(range(len(seqs)), key=lambda i: len(seqs[i])); E = None
        for i in range(0, len(order), 64):
            b = order[i:i + 64]; x, m = pad([seqs[j] for j in b], tok.pad_token_id); o = core.model(input_ids=x, attention_mask=m, output_hidden_states=a.hlayer != -1)
            h = (o.last_hidden_state if a.hlayer == -1 else o.hidden_states[a.hlayer])[:, -1].float().cpu().numpy()
            E = np.zeros((n, h.shape[1])) if E is None else E; np.add.at(E, idx[b], h)
        E /= cnt[:, None]; X = unit(E - E.mean(0)); ex = dict(hlayer=a.hlayer, dim=int(X.shape[1]))
    else:
        back = {tuple(T[c]): i for i, c in enumerate(ids)}; C = np.zeros((n, n))
        for (i, _), L in zip(flat, decode(model, [p for _, p in flat], trie_of(T, AS), a.cbeam, bs=64)):
            for ad in L:
                C[i, back[tuple(ad)]] += 1 / len(L)
        C /= cnt[:, None]; off = C - np.diag(np.diag(C)); A = (C + C.T) / 2 + np.eye(n); d = A.sum(1); w, V = np.linalg.eigh(A / np.sqrt(np.outer(d, d)))
        k = min(a.sdim, n - 1); X = unit(V[:, -k:]); same = lambda L: np.array([[T[x][:L] == T[y][:L] for y in ids] for x in ids])
        ex = dict(cbeam=a.cbeam, sdim=k, probe_self=round(float(np.diag(C).mean()) * 100, 1), probe_l1=round(float((C * same(1)).sum() / n) * 100, 1),
                  probe_l2=round(float((C * same(2)).sum() / n) * 100, 1), passages_never_confused=int(((off + off.T).sum(1) == 0).sum()),
                  confusion_outside_own_l1=round(float((off * ~same(1)).sum() / max(off.sum(), 1e-9)) * 100, 1))
    X = X.astype(np.float32); k1 = len({v[0] for v in T.values()}); k2 = len({v[1] for v in T.values()}); n1 = sorted({v[0] for v in T.values()}); n2 = sorted({v[1] for v in T.values()})
    l1, _ = bkm(X, k1, a.seed, a.cap); name1 = matched(l1, [T[c][0] for c in ids], n1); new = {}
    for g in sorted(name1):
        m = np.where(l1 == g)[0]; l2, c2 = bkm(X[m], k2, a.seed + 1 + g, a.cap); name2 = matched(l2, [T[ids[i]][1] if T[ids[i]][0] == name1[g] else None for i in m], n2)
        for j in sorted(name2):
            mm = m[l2 == j]
            for r, p in enumerate(mm[np.argsort(-(X[mm] @ c2[j]), kind="stable")]):
                new[ids[p]] = [name1[g], name2[j], r]
    assert len(new) == n and len({tuple(v) for v in new.values()}) == n
    c2n = lambda v: v * (v - 1) // 2; cell = lambda L: collections.Counter((tuple(T[c][:L]), tuple(new[c][:L])) for c in ids)
    kept = lambda L: round(sum(c2n(v) for v in cell(L).values()) / max(1, sum(c2n(v) for v in collections.Counter(tuple(T[c][:L]) for c in ids).values())) * 100, 1)
    st = dict(src=a.dir, tag=a.tag, arm=a.arm, mode=a.mode, cap=a.cap, probe_seed=a.probe_seed, probes=info, **ex, passages=n,
              moved_l1=sum(new[c][0] != T[c][0] for c in ids), moved_l2=sum(tuple(new[c][:2]) != tuple(T[c][:2]) for c in ids), kept_pairs_l1=kept(1), kept_pairs_l2=kept(2),
              purity_before=node_purity(T, DOC, synth(a)), purity_after=node_purity(new, DOC, synth(a)),
              purity_sem_table=node_purity(M["tables"]["sem"], DOC, synth(a)))  # the map's own sem tree, for scale (= before when the adapter is the sem arm)
    return new, st


@torch.no_grad()
def remap(a):
    """'sleep': reorganise the map with the trained adapter --tag.  Every passage is asked where the MODEL files it: the mean log-prob
    of each level-1 digit right after "[" over the passage's training questions + K pieces of its text (pass-0 pieces of --text-aug,
    K = --text-aug or 8), then of each level-2 digit after its new level 1.  Passages take their cheapest node under the size cap
    (ceil(n / k * --cap); most to lose first); --levels 1: only level 1 moves (movers get the best level-2 node with room, the others
    keep theirs), 2: only level 2, both.  Leaf order = by score.  --out DIR gets map.json (table `sem` = the reorganised tree whatever
    arm the adapter had, `rand` = a new permutation of it, `doc` as before) + map.npz (same embeddings, new centroids): then
    `train --dir DIR` learns it from scratch."""
    assert a.rounds == 1, "one round per call: the scores only change after retraining (remap -> train -> remap ...)"
    assert a.out and not os.path.exists(os.path.join(_paths.xp(a.out), "map.json")), "--out must be a folder without a map.json"
    targ = json.load(open(os.path.join(a.dir, "lora_" + a.tag, "map_args.json"))); assert targ["arm"] != "words" and targ.get("label") != "path" and not targ.get("recall"), "digit addresses without --recall only"
    for k, d in (("arm", 0), ("fmt", 0), ("dev_per_chunk", 1), ("seed", 0), ("qdrop", 1.0), ("extra_train", ""), ("extra_only_personas", ""), ("qcap", 0)):
        setattr(a, k, targ.get(k, d))  # the questions the adapter was trained on
    M = load_map(a); T, AS = arm_of(a, M); wd = M["widths"][a.arm]; ids = M["chunks"]; DOC = M["doc"]; n = len(ids); t0 = time.time()
    assert wd[0] == 1 and wd[1] == 1, "levels 1 and 2 must be one digit each"
    if a.mode != "bits":
        new, st = regroup(a, M, T, AS, targ); st["seconds"] = round(time.time() - t0)
        return save_remap(a, M, new, st, sorted({v[0] for v in new.values()}), sorted({v[1] for v in new.values()}), f"remap-{a.mode}:{a.tag}")
    tr = pool(a, M)[0]; K = a.text_aug = a.text_aug or 8; key, sent, head = content(a, M, ids); ex = collections.defaultdict(list)
    for r in tr:
        ex[r["chunk"]].append(ids_of(enc(r["q"])))
    for i, (s, _) in enumerate(filing(a, ids, key, sent, head, lambda c: [])(0)):
        ex[ids[i // K]].append(s)
    flat = [(i, p) for i, c in enumerate(ids) for p in ex[c]]; n1 = sorted({v[0] for v in T.values()}); n2 = sorted({v[1] for v in T.values()})
    model = PeftModel.from_pretrained(base(), os.path.join(a.dir, "lora_" + a.tag)).eval(); core = core_of(model)

    def nxt(seqs, toks, bs=64):  # log-prob of each of `toks` as the next token
        out = np.zeros((len(seqs), len(toks)), np.float32); order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]; x, m = pad([seqs[j] for j in idx], tok.pad_token_id)
            out[idx] = torch.log_softmax(core.lm_head(core.model(input_ids=x, attention_mask=m).last_hidden_state[:, -1]).float(), -1)[:, toks].cpu().numpy()
        return out

    def mean(L):  # per passage, over its examples
        acc = np.zeros((n, L.shape[1])); cnt = np.zeros(n)
        for r, (i, _) in enumerate(flat):
            acc[i] += L[r]; cnt[i] += 1
        return acc / np.maximum(cnt, 1)[:, None]
    S1 = mean(nxt([p + ids_of("[") for _, p in flat], [ids_of(str(i))[0] for i in n1])); old1 = [n1.index(T[c][0]) for c in ids]; old2 = [n2.index(T[c][1]) for c in ids]
    new1 = capped(S1, math.ceil(n / len(n1) * a.cap)) if a.levels in ("1", "both") else dict(enumerate(old1))
    S2 = mean(nxt([p + ids_of(f"[{n1[new1[i]]}-") for i, p in flat], [ids_of(str(j))[0] for j in n2])); new = {}; new2 = {}
    for g in range(len(n1)):
        mem = [i for i in range(n) if new1[i] == g]; cap2 = math.ceil(len(mem) / len(n2) * a.cap)
        if a.levels == "1":  # the passages that stay keep their level-2 node; the ones that arrive take the best one with room
            stay = [i for i in mem if old1[i] == g]; room = [cap2 - sum(old2[i] == j for i in stay) for j in range(len(n2))]
            new2.update({i: old2[i] for i in stay}); new2.update(capped(S2, cap2, room, [i for i in mem if old1[i] != g]))
        else:
            new2.update(capped(S2, cap2, rows=mem))
        for j in range(len(n2)):
            for r, i in enumerate(sorted((i for i in mem if new2[i] == j), key=lambda i: -(S1[i, g] + S2[i, j]))):
                new[ids[i]] = [n1[g], n2[j], r]
    ln2 = math.log(2); b1 = lambda lab: round(float(-np.mean([S1[i, lab[i]] for i in range(n)]) / ln2), 3)
    st = dict(src=a.dir, tag=a.tag, arm=a.arm, levels=a.levels, cap=a.cap, pieces=K, examples=len(flat), moved_l1=sum(new1[i] != old1[i] for i in range(n)),
              moved_l2=sum((new1[i], new2[i]) != (old1[i], old2[i]) for i in range(n)), passages=n, l1_bits_before=b1(old1), l1_bits_after=b1(new1),
              purity_before=node_purity(T, DOC, synth(a)), purity_after=node_purity(new, DOC, synth(a)), seconds=round(time.time() - t0))
    save_remap(a, M, new, st, n1, n2, f"remap:{a.tag}")


def save_remap(a, M, new, st, n1, n2, name):
    ids = M["chunks"]; DOC = M["doc"]
    R = random.Random(a.seed); perm = ids[:]; R.shuffle(perm); rand = {p: new[c] for c, p in zip(ids, perm)}; out = _paths.xp(a.out); os.makedirs(out, exist_ok=True)
    wn = [len(str(max(v[l] for v in new.values()))) for l in range(3)]; assert all(len(ids_of(astr(v, wn))) == len(astr(v, wn)) for v in new.values())
    hist = lambda t: dict(level1=sorted(collections.Counter(v[0] for v in t.values()).values()), level2=sorted(collections.Counter(tuple(v[:2]) for v in t.values()).values()))
    M2 = dict(args={**M["args"], "emb0": M["args"].get("emb0") or M["args"].get("emb", "lm"), "emb": name, "remap": st, "dir": out}, chunks=ids, doc=DOC,
              tables=dict(sem=new, rand=rand, doc={c: list(v) for c, v in M["tables"]["doc"].items()}), widths=dict(sem=wn, rand=wn, doc=M["widths"]["doc"]),
              hist=dict(sem=hist(new), rand=hist(rand), doc=M["hist"]["doc"]))
    Z = dict(np.load(os.path.join(a.dir, "map.npz"))); X = Z["emb"]; C1 = np.zeros((max(n1) + 1, X.shape[1]), np.float32); C2 = np.zeros((max(n1) + 1, max(n2) + 1, X.shape[1]), np.float32)
    for g in n1:
        mm_ = [i for i, c in enumerate(ids) if new[c][0] == g]; C1[g] = unit(X[mm_].mean(0)) if mm_ else 0
        for j in n2:
            m2 = [i for i in mm_ if new[ids[i]][1] == j]; C2[g, j] = unit(X[m2].mean(0)) if m2 else 0
    Z["c1"], Z["c2"] = C1, C2; np.savez(os.path.join(out, "map.npz"), **Z); json.dump(M2, open(os.path.join(out, "map.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("remap", json.dumps(st, ensure_ascii=False)); print(f"sem: level-1 sizes {M2['hist']['sem']['level1']} | level-2 nodes {len(M2['hist']['sem']['level2'])} max {M2['hist']['sem']['level2'][-1]} | widths {wn} | saved {out}/map.json")


def summary(a):
    ms = MS if synth(a) else MS[:4]
    print(f"{'tag':14s} {'set':9s} {'dec':7s} {'n':>5s} {' '.join(f'{m:>5s}' for m in ms)} {'l1miss':>6s} {'valid':>5s}   (chance row = a random valid leaf)   unrel = unrelated_text_loss")
    for f in sorted(glob.glob(os.path.join(a.dir, "res_*.json"))):
        r = json.load(open(f, encoding="utf-8")); f_ = lambda v: "    -" if v is None else f"{v:5.1f}"
        for s, o in [(s_, G[k]) for s_, G in r["sets"].items() for k in ["all"] + ["lang=ko", "ov=hit", "ov=blind"] * (s_ == "maptest") if k in G]:
            s = s if o is r["sets"][s]["all"] else "maptst-ko" if o is r["sets"][s].get("lang=ko") else "mt-" + next(k for k in ("ov=hit", "ov=blind") if r["sets"][s].get(k) is o)[3:]  # Korean passages: the main real comparison; native maps: title-blind split
            for d in ["chance"] + [d for d in o if d not in ("n", "chance")]:
                print(f"{r['tag'][:14]:14s} {s:9s} {d:7s} {o['n']:5d} " + " ".join(f_(o[d].get(m)) for m in ms) + f" {f_(o[d].get('l1_miss')):>6s} {f_(o[d].get('valid'))}")
        for s, G in (r.get("bits") or {}).items():  # --bits: bits to use the map (gold address given the question), to keep it, to learn it
            for k in [k for k in ("all", "lang=ko") if s != "train" and k in G]:
                o = G[k]; print(f"{r['tag'][:14]:14s} {s if k == 'all' else s[:6] + '-ko':9s} bits    {o['n']:5d} l1 {o['l1']:.2f} l2 {o['l2']:.2f} leaf {o['leaf']:.2f} total {o['total']:.2f} | among valid tokens {o['c_l1']:.2f} {o['c_l2']:.2f} {o['c_leaf']:.2f} = {o['c_total']:.2f}")
            if s == "train":
                print(f"{r['tag'][:14]:14s} train     bits left per passage {G['per_passage_total']} (per example {G['per_example']['total']}) over {G['questions']} questions + {G['pieces']} pieces")
        if r.get("preq"):
            print(f"{r['tag'][:14]:14s} learning  first-pass bits per passage {r['preq']['per_passage']}, per address {r['preq']['per_address']}")
        for lv_, o in (r.get("unitprobe") or {}).items():  # --unitprobe: per level of the native tree
            print(f"{r['tag'][:14]:14s} unit-{lv_:7s} {o['n']:5d} gen charF1 {o['gen_f1']} (other {o['gen_f1_other']}) | card->addr {o['card']} | para->addr {o['para']} | para as q {o['q']} | chance {o['chance']} | blind n={o.get('n_blind')} para {o.get('para_blind')} q {o.get('q_blind')} | path words removed {o.get('para_rm')} | gen-best sibling {o.get('gen_minus_best_sibling')}")
        if "unrelated_text_loss" in r:
            print(f"{r['tag'][:14]:14s} unrel {r['unrelated_text_loss']} (base 2.991)  arm {r['args']['arm']} fmt {r['args']['fmt']} passes {r['args']['passes']} train_s {r.get('train_s')}" + (f"  LIMIT {r['limit']}" if r.get("limit") else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", action="store_true"); ap.add_argument("--out", default=""); ap.add_argument("--levels", default="both", choices=["1", "2", "both"])
    ap.add_argument("--cap", type=float, default=1.25); ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--mode", default="bits", choices=["bits", "hidden", "confusion"]); ap.add_argument("--probe-seed", type=int, default=1); ap.add_argument("--probes", type=int, default=16)
    ap.add_argument("--twostage", action="store_true"); ap.add_argument("--ts-level", default="both", choices=["1", "2", "both"])
    ap.add_argument("--search", action="store_true"); ap.add_argument("--sa", type=int, default=2); ap.add_argument("--sb", type=int, default=2); ap.add_argument("--sk", type=int, default=8)
    ap.add_argument("--ptok", type=int, default=700); ap.add_argument("--jbs", type=int, default=16); ap.add_argument("--max-q", type=int, default=0); ap.add_argument("--ssets", default="maptest")
    ap.add_argument("--stools", default="map,bm25,tfidf,lmemb"); ap.add_argument("--sask", default="where,word"); ap.add_argument("--fuse", default="", choices=["", "dev", "xfold"]); ap.add_argument("--xk", type=int, default=5); ap.add_argument("--fuse-gold", default="doc", choices=["doc", "leaf"]); ap.add_argument("--qlk-ptok", type=int, default=0); ap.add_argument("--qlk-adapter", action="store_true")
    ap.add_argument("--ask-turns", type=int, default=0); ap.add_argument("--ask-q", type=float, default=0.5); ap.add_argument("--ask-qs", default="0.25,0.5,0.75")
    ap.add_argument("--ask-user", default="oracle", choices=["oracle", "llm"]); ap.add_argument("--ask-llm", default="claude", choices=["claude", "codex", "agy"]); ap.add_argument("--ask-llm-model", default="")
    ap.add_argument("--ask-batch", type=int, default=20); ap.add_argument("--ask-par", type=int, default=4)
    ap.add_argument("--ask-policy", default="old", choices=["old", "new", "both"]); ap.add_argument("--ask-pc", default="est"); ap.add_argument("--ask-conf", type=float, default=0.9)
    ap.add_argument("--soft-b", type=float, default=0.0); ap.add_argument("--soft-none", type=float, default=1.0); ap.add_argument("--hint-w", type=float, default=0.5); ap.add_argument("--word-rho", type=float, default=0.15); ap.add_argument("--eig-beta", type=float, default=0.5); ap.add_argument("--ask-pn", type=float, default=0.3)
    ap.add_argument("--sth", type=float, default=0.0); ap.add_argument("--sqq", type=float, default=0.3); ap.add_argument("--sbonus", type=float, default=0.5)
    ap.add_argument("--hlayer", type=int, default=-1); ap.add_argument("--no-div", action="store_true"); ap.add_argument("--cbeam", type=int, default=1); ap.add_argument("--sdim", type=int, default=32)
    ap.add_argument("cmd", choices=["build", "train", "eval", "ref", "summary", "budget", "remap"]); ap.add_argument("--dir", default=""); ap.add_argument("--corpus", default="real", choices=["real", "synth"])
    ap.add_argument("--maptest", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k1", type=int, default=8); ap.add_argument("--k2", type=int, default=0); ap.add_argument("--layer", type=int, default=-1); ap.add_argument("--maxtok", type=int, default=1024)
    ap.add_argument("--label", default="digits", choices=["digits", "words", "path"]); ap.add_argument("--recall", type=int, default=0); ap.add_argument("--recite", type=int, default=0)
    ap.add_argument("--qnoise", type=float, default=0.0); ap.add_argument("--rowcap", type=int, default=0); ap.add_argument("--qcap", type=int, default=0)
    ap.add_argument("--extra-train", default=""); ap.add_argument("--extra-only-personas", default="")
    ap.add_argument("--arm", default="sem", choices=["sem", "rand", "doc", "words", "native"]); ap.add_argument("--fmt", default="addr", choices=["addr", "addr_ans"]); ap.add_argument("--tag", default="")
    ap.add_argument("--passes", type=float, default=10); ap.add_argument("--r", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dev-per-chunk", type=int, default=1); ap.add_argument("--eval", action="store_true")
    ap.add_argument("--emb", default="lm", choices=["lm", "tfidf"]); ap.add_argument("--svd", type=int, default=256); ap.add_argument("--no-lm", action="store_true")
    ap.add_argument("--text-aug", type=int, default=0); ap.add_argument("--replay", type=float, default=0.0); ap.add_argument("--qdrop", type=float, default=1.0)
    ap.add_argument("--tree", default="", choices=["", "native"]); ap.add_argument("--unit-cards", type=int, default=0); ap.add_argument("--unitprobe", action="store_true"); ap.add_argument("--base-only", action="store_true")
    a = ap.parse_args(); a.arm = "words" if a.label == "words" else "native" if a.label == "path" else a.arm
    for k_, d_ in (("tree", ""), ("unit_cards", 0), ("unitprobe", False), ("base_only", False)):  # off: not in vars(a), so the args the older commands print and save stay as they were
        if getattr(a, k_) == d_:
            delattr(a, k_)
    a.tag = a.tag or f"{a.arm}_{a.fmt}"; a.k2 = a.k2 or (6 if synth(a) else 8)
    a.dir = _paths.xp(a.dir or os.path.join(MEM, "map_synth" if synth(a) else "map"))
    a.maptest = a.maptest or (os.path.join(SYN, "questions") if synth(a) else os.path.join(HERE, "memwork", "maptest"))
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.cmd == "build":
        build(a)
    elif a.cmd == "train":
        m = train(a)
        if a.eval:
            evaluate(a, m)
    elif a.cmd == "remap":
        remap(a)
    elif a.cmd == "budget":  # the examples and token counts `train` would use with these flags; no model
        train(a, dry=True)
    elif a.cmd == "eval":
        search(a) if a.search else twostage(a) if a.twostage else evaluate(a)
    elif a.cmd == "ref":
        ref(a)
    else:
        summary(a)
