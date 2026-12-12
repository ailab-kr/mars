# Checks for the synthetic corpus.
#   python check.py docs [lo hi]          documents of domains lo..hi (default all)
#   python check.py q <author> [lo hi]    question files of that author
#   python check.py all                   everything + stats.txt
import json, os, re, sys, statistics, collections
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(ROOT, "corpus")
Q = os.path.join(ROOT, "questions")
PER_DOC = {"exact": 2, "keyword": 1, "vague": 2, "para": 1, "why": 1}
MINC, MAXC = 800, 2500


def nchar(t):
    return len(re.sub(r"\s", "", t))


def sents(t):
    out = set()
    for line in t.split("\n"):
        for s in re.split(r"(?<=[.?!。])\s+", line):
            s = re.sub(r"\s+", " ", re.sub(r"^[\s\-*#>|0-9.)]+", "", s)).strip()
            if len(s) >= 18:
                out.add(s)
    return out


def load_docs():
    docs = {}
    for f in sorted(os.listdir(C)):
        if re.fullmatch(r"s\d{3}_\d\.md", f):
            docs[f] = open(os.path.join(C, f), encoding="utf-8").read()
    return docs


def check_docs(lo, hi):
    errs = []
    man = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
    docs = load_docs()
    want = [f"s{d:03d}_{k}.md" for d in range(lo, hi + 1) for k in range(8)]
    for f in want:
        if f not in docs:
            errs.append(f"{f}: missing"); continue
        t = docs[f]
        if not t.startswith("# "):
            errs.append(f"{f}: first line is not '# title'")
        n = nchar(t)
        if n < MINC or n > MAXC:
            errs.append(f"{f}: {n} chars (need {MINC}-{MAXC})")
        if f not in man or not all(man[f].get(x) for x in ("domain", "kind", "author")):
            errs.append(f"{f}: manifest entry incomplete")
        if len(re.findall(r"\d", t)) < 12:
            errs.append(f"{f}: very few digits, facts look thin")
        if re.search(r"s\d{3}_\d\.md", t):
            errs.append(f"{f}: mentions a file name")
    # shared sentences (against the whole corpus present)
    idx = collections.defaultdict(set)
    ss = {f: sents(t) for f, t in docs.items()}
    for f, s in ss.items():
        for x in s:
            idx[x].add(f)
    pair = collections.Counter()
    for x, fs in idx.items():
        fs = sorted(fs)
        for i in range(len(fs)):
            for j in range(i + 1, len(fs)):
                pair[(fs[i], fs[j])] += 1
    for (a, b), c in pair.items():
        if a in want or b in want:
            frac = c / max(1, min(len(ss[a]), len(ss[b])))
            if c >= 2 and frac > 0.05 or c >= 4:
                errs.append(f"{a} / {b}: {c} identical sentences ({frac:.0%})")
    titles = collections.defaultdict(list)
    for f, t in docs.items():
        titles[t.split("\n")[0].strip()].append(f)
    for k, v in titles.items():
        if len(v) > 1 and any(f in want for f in v):
            errs.append(f"same title: {v}")
    return errs


NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def nums(s):
    return [x.rstrip(",") for x in NUM.findall(s)]


def check_q(author, lo, hi, docs=None, seen=None):
    errs = []
    docs = docs or load_docs()
    seen = seen if seen is not None else {}
    for d in range(lo, hi + 1):
        fn = f"{author}_s{d:03d}.jsonl"
        p = os.path.join(Q, fn)
        if not os.path.exists(p):
            errs.append(f"{fn}: missing"); continue
        cnt = collections.defaultdict(collections.Counter)
        ncross = nover = 0
        for ln, line in enumerate(open(p, encoding="utf-8"), 1):
            if not line.strip():
                continue
            tag = f"{fn}:{ln}"
            try:
                o = json.loads(line)
            except Exception as e:
                errs.append(f"{tag}: bad JSON ({e})"); continue
            if not all(isinstance(o.get(k), str) and o.get(k).strip() for k in ("type", "q", "a", "author")):
                errs.append(f"{tag}: missing field"); continue
            if o["author"] != author:
                errs.append(f"{tag}: author is {o['author']}")
            t, dv = o["type"], o.get("doc")
            dl = dv if isinstance(dv, list) else [dv]
            bad = [x for x in dl if x not in docs or not str(x).startswith(f"s{d:03d}_")]
            if bad:
                errs.append(f"{tag}: bad doc {bad}"); continue
            if t in PER_DOC:
                if not isinstance(dv, str):
                    errs.append(f"{tag}: {t} needs a single doc")
                else:
                    cnt[dv][t] += 1
            elif t == "cross":
                ncross += 1
                if not (isinstance(dv, list) and len(set(dv)) == 2):
                    errs.append(f"{tag}: cross needs a list of two files")
            elif t == "overview":
                nover += 1
                if not (isinstance(dv, list) and len(set(dv)) >= 2):
                    errs.append(f"{tag}: overview needs a list of 2+ files")
            else:
                errs.append(f"{tag}: unknown type {t}")
            text = "\n".join(docs[x] for x in dl)
            flat = text.replace(",", "")
            for n in nums(o["a"]):
                if n not in text and n.replace(",", "") not in flat:
                    errs.append(f"{tag}: answer number {n} not in {dl}")
            if t == "vague" and re.search(r"\d", o["q"]):
                errs.append(f"{tag}: vague question has a digit")
            if t == "keyword":
                k = len(o["q"].split())
                if k < 2 or k > 5 or "?" in o["q"]:
                    errs.append(f"{tag}: keyword question must be 2-5 bare words")
            if len(o["a"]) > 160:
                errs.append(f"{tag}: answer too long ({len(o['a'])})")
            if re.search(r"이 문서|위 내용|해당 문서|위 문서|본 문서", o["q"]):
                errs.append(f"{tag}: question refers to 'this document'")
            key = re.sub(r"\W", "", o["q"])
            if key in seen:
                errs.append(f"{tag}: duplicate question of {seen[key]}")
            else:
                seen[key] = tag
        for k in range(8):
            f = f"s{d:03d}_{k}.md"
            for t, n in PER_DOC.items():
                if cnt[f][t] != n:
                    errs.append(f"{fn}: {f} has {cnt[f][t]} {t} (need {n})")
        if ncross != 4:
            errs.append(f"{fn}: {ncross} cross (need 4)")
        if nover != 2:
            errs.append(f"{fn}: {nover} overview (need 2)")
    return errs


def stats():
    docs = load_docs()
    man = json.load(open(os.path.join(ROOT, "manifest.json"), encoding="utf-8"))
    L = [nchar(t) for t in docs.values()]
    out = [f"documents: {len(docs)}",
           f"characters per document (no whitespace): min {min(L)}, median {int(statistics.median(L))}, max {max(L)}"]
    for a in ("claude", "codex"):
        La = [nchar(t) for f, t in docs.items() if man[f]["author"] == a]
        out.append(f"  {a}: n {len(La)}, min {min(La)}, median {int(statistics.median(La))}, max {max(La)}")
    kc = collections.Counter((man[f]["kind"], man[f]["author"]) for f in docs)
    out.append("documents per kind (claude / codex / total):")
    for k in sorted({k for k, _ in kc}):
        out.append(f"  {k:11s} {kc[(k, 'claude')]:3d} {kc[(k, 'codex')]:3d} {kc[(k, 'claude')] + kc[(k, 'codex')]:3d}")
    out.append("documents per author: " + ", ".join(f"{a} {sum(1 for f in docs if man[f]['author'] == a)}" for a in ("claude", "codex")))
    qc = collections.Counter()
    for fn in sorted(os.listdir(Q)):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(Q, fn), encoding="utf-8"):
                if line.strip():
                    o = json.loads(line); qc[(o["type"], o["author"])] += 1
    out.append("questions per type (claude / codex / total):")
    for t in ("exact", "keyword", "vague", "para", "why", "cross", "overview"):
        out.append(f"  {t:9s} {qc[(t, 'claude')]:4d} {qc[(t, 'codex')]:4d} {qc[(t, 'claude')] + qc[(t, 'codex')]:4d}")
    out.append("questions per author: " + ", ".join(f"{a} {sum(v for (t, x), v in qc.items() if x == a)}" for a in ("claude", "codex"))
               + f", total {sum(qc.values())}")
    open(os.path.join(ROOT, "stats.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "docs":
        lo, hi = (int(a[1]), int(a[2])) if len(a) >= 3 else (0, 29)
        errs = check_docs(lo, hi)
    elif a[0] == "q":
        lo, hi = (int(a[2]), int(a[3])) if len(a) >= 4 else ((0, 14) if a[1] == "codex" else (15, 29))
        errs = check_q(a[1], lo, hi)
    else:
        docs = load_docs(); seen = {}
        errs = check_docs(0, 29) + check_q("codex", 0, 14, docs, seen) + check_q("claude", 15, 29, docs, seen)
        if len(docs) != 240:
            errs.append(f"{len(docs)} documents (need 240)")
        stats()
    print("\n".join(errs) if errs else "OK")
    print(f"{len(errs)} problem(s)")
    sys.exit(1 if errs else 0)
