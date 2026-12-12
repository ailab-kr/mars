"""A realistic simulated user for `mem_map.py eval --search --fuse dev|xfold --ask-turns T --ask-user llm`.

The user does NOT know titles, file names or IDs.  It gets (a) the original question, (b) the gold passage text as something it
read a while ago and half-remembers, (c) the search assistant's clarifying question with its options.  It answers with an option
number, '없음' (none of these), '모름' (cannot tell) or - for a word question - a short free-text hint in its own words.

Batched (--ask-batch 20 dialogues per call, --ask-par 4 calls at once), every answer cached by (prompt version, model, question,
ask kind, options or current query) in ask_llm_<corpus>.json next to the search cache, so reruns are free.
Backends: claude (default: `claude -p --model claude-haiku-5-5`, the Windows CLI works from WSL through interop), codex
(`codex exec`), agy (`agy -p --model gemini-4-neon-low`, SYNTHETIC corpus only - the real corpus never goes to agy).

Two-phase fallback: when the backend cannot be called from where the search runs, the pending dialogues are written to
<cache>.pending.json and the run stops with exit code 3; then
    python ask_user.py answer --cache <cache> [--backend claude]
answers them (anywhere the CLI works), and the same search command run again continues from its caches.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, concurrent.futures as cf, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time

PV = "u1"  # prompt version: part of every cache key
MODELS = dict(claude="claude-haiku-5-5", codex="", agy="gemini-4-neon-low")
SYS = ("당신은 회사/기관 문서를 검색하는 실제 사용자 역할을 합니다. 각 대화마다 [원래 질문]과, 예전에 한 번 읽어서 어렴풋이만 기억하는 [기억] 글이 "
       "주어집니다. 검색 도우미가 되묻는 [되묻기]에 사용자로서 답하세요.\n"
       "규칙:\n"
       "- 당신은 문서 제목, 파일 이름, 문서 번호를 모릅니다. 선택지는 '주제가 기억과 맞아 보이는가'로만 판단하세요.\n"
       "- 선택지 질문: 기억과 맞아 보이는 선택지가 있으면 그 번호(숫자 하나), 분명히 다 아니면 \"없음\", 판단이 안 서면 \"모름\".\n"
       "- 단어 질문: 기억나는 내용을 당신 말로 2~6단어의 짧은 단서로. 정확한 숫자·날짜·금액·코드·고유한 문서 제목은 절대 쓰지 말고, "
       "[기억] 글의 긴 구절을 그대로 베끼지 마세요. 떠오르지 않으면 \"모름\".\n"
       "- 출력은 JSON 배열 하나만: [{\"id\": <대화 id>, \"answer\": \"<번호|없음|모름|단서>\"}, ...]. 다른 글은 쓰지 마세요.")
ASKTXT = dict(group="찾으시는 내용이 어느 쪽 자료에 있을까요?", doc="다음 문서 중 어느 문서에 있을까요?",
              word="찾는 내용에 대해 기억나는 단어나 짧은 표현을 하나 더 알려 주세요.",
              passage="다음 중 찾으시는 내용에 가장 가까운 것은 어느 것인가요?")  # passage: the new asking policy (content cards)


def key_of(it, model):
    return hashlib.sha1(json.dumps([PV, model, it["q"], it["kind"], it.get("shown") or it.get("query", "")], ensure_ascii=False).encode()).hexdigest()[:20]


def render(k, it, memmax=900):
    d = {"id": k, "원래 질문": it["q"], "기억": it["memory"][:memmax], "되묻기": ASKTXT[it["kind"]]}
    if it["kind"] != "word":
        d["선택지"] = [f"{j + 1}. {s}" for j, s in enumerate(it["shown"])]
    return d


def parse(kind, n, s):
    """-> dict(pick=1..n | 0 (없음) | -1 (모름)) or dict(hint=str ('' = 모름))"""
    s = str(s).strip().strip('"').strip()
    if kind == "word":
        if not s or "모름" in s[:4]:
            return dict(hint="")
        w = [t for t in s.split() if not re.search(r"\d", t)][:6]  # never exact numbers
        return dict(hint=" ".join(w))
    if s.startswith("없음"):
        return dict(pick=0)
    m = re.match(r"(\d+)", s)
    return dict(pick=int(m.group(1)) if m and 1 <= int(m.group(1)) <= n else -1)


def call(backend, model, prompt, sys_=SYS):
    """-> (text, cost usd or None).  Raises on failure.  sys_: the system prompt (cards.py passes its own)"""
    SYS = sys_
    if backend == "claude":
        exe = shutil.which("claude") or shutil.which("claude.exe") or os.environ.get("MARS_CLAUDE_EXE", "claude.exe")
        cmd = [exe, "-p", "--model", model, "--output-format", "json", "--tools", "", "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "", "--system-prompt", SYS]
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=600, cwd=tempfile.gettempdir())
        d = json.loads(p.stdout)
        if d.get("is_error"):
            raise RuntimeError(str(d.get("result"))[:300])
        return d["result"], d.get("total_cost_usd")
    if backend == "codex":
        exe = shutil.which("codex") or _paths.xp("~/.local/bin/codex")
        with tempfile.NamedTemporaryFile("r", suffix=".txt", delete=False, encoding="utf-8") as f:
            out = f.name
        cmd = [exe, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "-o", out] + (["-m", model] if model else []) + ["-"]
        subprocess.run(cmd, input=SYS + "\n\n" + prompt, capture_output=True, text=True, encoding="utf-8", timeout=900, cwd=tempfile.gettempdir(), check=True)
        return open(out, encoding="utf-8").read(), None
    if backend == "agy":
        exe = _paths.xp("~/.local/bin/agy")
        p = subprocess.run([exe, "-p", SYS + "\n\n" + prompt, "--model", model, "--output-format", "json"], capture_output=True, text=True, encoding="utf-8", timeout=900, cwd=tempfile.gettempdir())
        try:
            d = json.loads(p.stdout); return d.get("response") or d.get("result") or p.stdout, None
        except Exception:
            return p.stdout, None
    raise ValueError(backend)


class User:
    def __init__(self, cache, corpus, backend="claude", model="", batch=20, par=4):
        assert not (backend == "agy" and corpus != "synth"), "the real corpus never goes to agy (Claude or Codex only)"
        self.f, self.corpus, self.backend, self.model, self.batch, self.par = cache, corpus, backend, model or MODELS[backend], batch, par
        self.C = json.load(open(cache, encoding="utf-8")) if os.path.exists(cache) else {}
        self.C.setdefault("_meta", dict(calls=0, cost_usd=0.0, dialogues=0, failed=0))

    def key(self, it):
        return key_of(it, self.model)

    def get(self, it):
        return self.C.get(self.key(it), {}).get("a")

    def save(self):
        json.dump(self.C, open(self.f + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(self.f + ".tmp", self.f)

    def _one(self, items):
        prompt = "대화 목록(JSON). 각 대화에 사용자로서 답하세요.\n" + json.dumps([render(k, it) for k, it in enumerate(items)], ensure_ascii=False, indent=0)
        txt, cost = call(self.backend, self.model, prompt)
        m = re.search(r"\[.*\]", txt, re.S); got = {}
        for x in json.loads(m.group(0)) if m else []:
            try:
                got[int(x["id"])] = x["answer"]
            except Exception:
                pass
        return got, cost

    def answer(self, items, quiet=False):
        """answers every item not in the cache yet (several rounds: an id the model skipped is asked again, then '모름')"""
        todo = [it for it in {self.key(it): it for it in items}.values() if self.get(it) is None]; t0 = time.time(); n0 = len(todo); M = self.C["_meta"]
        for rnd in range(3):
            if not todo:
                break
            B = [todo[k:k + self.batch] for k in range(0, len(todo), self.batch)]; left = []
            with cf.ThreadPoolExecutor(self.par) as ex:
                futs = {ex.submit(self._one, b): b for b in B}
                errs = 0
                for fu in cf.as_completed(futs):
                    b = futs[fu]
                    try:
                        got, cost = fu.result()
                    except Exception as ex_:
                        errs += 1; left += b; print(f"ask-user: call failed ({type(ex_).__name__}: {str(ex_)[:200]})", flush=True); continue
                    M["calls"] += 1; M["cost_usd"] = round(M["cost_usd"] + (cost or 0.0), 6)
                    for k, it in enumerate(b):
                        if k in got:
                            self.C[self.key(it)] = dict(a=parse(it["kind"], len(it.get("shown") or []), got[k]), raw=str(got[k])[:200], kind=it["kind"], q=it["q"][:80]); M["dialogues"] += 1
                        else:
                            left.append(it)
            self.save(); todo = left
            if errs == len(B):  # the backend cannot be called from here: two-phase
                json.dump(dict(corpus=self.corpus, backend=self.backend, model=self.model, items=todo), open(self.f + ".pending.json", "w", encoding="utf-8"), ensure_ascii=False)
                print(f"ask-user: {self.backend} not callable here; {len(todo)} dialogues -> {self.f}.pending.json\n  answer them with: python ask_user.py answer --cache {self.f}\n  then run the same search command again", flush=True)
                sys.exit(3)
        for it in todo:  # skipped three times: the user says nothing useful
            self.C[self.key(it)] = dict(a=parse(it["kind"], 0, "모름"), raw="(no answer)", kind=it["kind"], q=it["q"][:80]); M["failed"] += 1
        self.save()
        if not quiet and n0:
            print(f"ask-user ({self.backend} {self.model}): {n0} dialogues answered {time.time() - t0:.0f}s | total so far: {M['calls']} calls, {M['dialogues']} dialogues, ${M['cost_usd']:.4f}, failed {M['failed']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["answer"]); ap.add_argument("--cache", required=True)
    ap.add_argument("--batch", type=int, default=20); ap.add_argument("--par", type=int, default=4); a = ap.parse_args()
    P = json.load(open(a.cache + ".pending.json", encoding="utf-8"))  # same backend and model as the search asked for: they are part of the cache keys
    U = User(a.cache, P["corpus"], P["backend"], P["model"], a.batch, a.par); U.answer(P["items"]); os.remove(a.cache + ".pending.json")
