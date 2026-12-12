"""Split synth/corpus/*.md into passages with common.chunks -> synth/chunks/sDDD.jsonl (one line per passage)."""
import json, os, re, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import chunks  # noqa

CORPUS = os.path.join(HERE, "corpus")
OUT = os.path.join(HERE, "chunks")
os.makedirs(OUT, exist_ok=True)
by_dom = collections.defaultdict(list)
for f in sorted(os.listdir(CORPUS)):
    if not f.endswith(".md"):
        continue
    text = open(os.path.join(CORPUS, f), encoding="utf-8").read()
    m = re.search(r"^#\s+(.+)$", text, re.M)
    title = m.group(1).strip() if m else f
    for c in chunks(text, f):
        by_dom[f[:4]].append(dict(chunk=c["id"], doc=f, title=title, head=c["head"], text=c["text"]))
counts = []
for dom, rows in sorted(by_dom.items()):
    with open(os.path.join(OUT, dom + ".jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
per_doc = collections.Counter(r["doc"] for rows in by_dom.values() for r in rows)
v = sorted(per_doc.values())
print("domains", len(by_dom), "docs", len(per_doc), "passages", sum(v),
      "per doc min/med/max", v[0], v[len(v) // 2], v[-1])
lens = sorted(len(r["text"]) for rows in by_dom.values() for r in rows)
print("passage chars min/med/max", lens[0], lens[len(lens) // 2], lens[-1], "under300", sum(l < 300 for l in lens))
