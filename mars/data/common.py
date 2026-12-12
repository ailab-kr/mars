"""Shared helpers for the EAG real-document test: llama-server client, chunking, BM25 (char bigrams + words)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import json, math, os, re, time, collections, urllib.request

HERE = _paths.ROOT
CORPUS = os.path.join(HERE, "corpus")
URL = os.environ.get("EAG_LLM_URL", "http://127.0.0.1:8791")


def chat(messages, max_tokens=512, temperature=0.0, retries=3):
    body = dict(messages=messages, max_tokens=max_tokens, temperature=temperature,
                chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                j = json.loads(r.read())
            return j["choices"][0]["message"]["content"] or "", j.get("usage", {})
        except Exception as e:  # noqa
            if k == retries - 1:
                raise
            time.sleep(3)


def docs():
    out = {}
    for f in sorted(os.listdir(CORPUS)):
        if f.endswith(".md"):
            out[f] = open(os.path.join(CORPUS, f), encoding="utf-8").read()
    return out


def chunks(text, doc, max_chars=2400):
    """split on markdown headings, then pack paragraphs up to max_chars; keep heading path."""
    out, path, buf = [], [], []
    def flush():
        t = "\n".join(buf).strip()
        if len(t) > 40:
            out.append(dict(doc=doc, head=" > ".join(path), text=t))
        buf.clear()
    for line in text.split("\n"):
        m = re.match(r"^(#{1,4})\s+(.*)", line)
        if m:
            flush()
            lvl = len(m.group(1)); path[:] = path[:lvl - 1] + [m.group(2).strip()]
            continue
        if sum(len(x) + 1 for x in buf) + len(line) > max_chars:
            flush()
        buf.append(line)
    flush()
    for i, c in enumerate(out):
        c["id"] = f"{doc}#{i}"
    return out


def toks(s):
    s = s.lower()
    words = re.findall(r"[0-9a-z][0-9a-z._\-]*|[가-힣]+", s)
    out = list(words)
    for w in words:
        if re.match(r"[가-힣]", w):
            out += [w[i:i + 2] for i in range(len(w) - 1)]
    return out


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.docs = [collections.Counter(toks(t)) for t in texts]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = collections.Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

        self.post = collections.defaultdict(list)  # inverted index: word -> [(doc, tf)]
        for i, d in enumerate(self.docs):
            for w, f in d.items():
                self.post[w].append((i, f))

    def scores(self, q):
        out = [0.0] * len(self.docs)
        k1, b, avg, ln = self.k1, self.b, self.avg, self.len
        for w in set(toks(q)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, f in self.post[w]:
                out[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * ln[i] / avg))
        return out


def norm(s):
    return re.sub(r"\s+", "", s).lower()
