"""Context-to-weight distillation (synthetic corpus only).
Teacher = frozen Qwen3.5-0.8B with the organisation's 8 documents in context (mem_state.py "full" prompt);
student = the same model + LoRA r32 all-linear that sees ONLY the question (mem_state.py "none" prompt: pre + HEAD + suffix).
Trained orgs: the 15 even orgs s000, s002, ..., s028.  Control: the 15 odd orgs (never trained on, should stay ~ no docs).
Arms (same step budget, same batches of training questions, bf16, LoRA r32 alpha 64 all-linear, AdamW 2e-4, warmup+linear decay):
  sft   : train/ + train_div/ questions -> their gold answer `a` (+ <|im_end|>), cross-entropy on answer tokens
  kd    : same questions; target = the teacher's own greedy answer (max 64 tokens, + stop token if it stopped); loss =
          KL(teacher || student) over the teacher's top-k (k=64, renormalised) at every target position (student = full softmax)
  both  : sft + kd summed on the same batch
  kdgen : kd on train questions + questions the base model itself wrote per passage (sampled, passage in context), answered by
          the teacher with the 8 documents in context (same step budget, so fewer passes over each question)
Every arm: on every 5th step (20% of steps) + KL(base || student) on 4 windows x 128 tokens of general text (teacher_extra.jsonl
pool exactly as mem_map.replay_pool: the 200 damage-test texts and every other piece of their documents are excluded).
Teacher answers + top-k log-probs are computed once (`teacher`) and cached (fp16 log-probs, int32 ids) in OUT/teacher/.
Generation never pads: rows are fed one token per step ("ragged" stepping, every row always at the same length), so the
linear-attention states never see a padding token; teacher-forced scoring uses right padding (after every scored token).
Evaluation (every arm, plus base none / full = docs in context / rag = arctic top-3 of all 578 passages in context):
  LL   : mean gold log-prob per token (gold[:64], teacher forced) on questions/ (opposite author) and questions_gemini/
         (third author, type none dropped), trained vs control orgs, by type
  gen  : greedy answers (max 64 tokens) on all gemini answerable questions + a fixed random 200 of trained-org questions/:
         contain / token F1 / char F1 (mem_state.gen_scores)
  unrelated_text_loss as mem_map.py (first 200 shuffled teacher_extra texts, 384 tokens; base 2.991)
  python mem_cdist.py teacher | train --arm sft|kd|both|kdgen | base | report | selfcheck   [--smoke]
v2 (additive; old commands unchanged):
  teacher --short --genq 0      : concise teacher (SHORT instruction line before the question) -> OUT/teacher_short/ (k, max 64 as before)
  train --arm kd_short|kd_short_sft : kd (or kd + sft) on the concise teacher cache, same step budget as kd
  lorarag [--arms a,b] [--wait a,b] : trained LoRAs evaluated WITH the base_rag context -> res_<arm>_rag.json, rag_hits.json
                                  (per-row gold-doc hit of arctic top-k); report adds the LoRA+RAG vs base RAG section (RAG_RULE)
v3 (additive; old commands unchanged): Tree-KD vs Flat-KD, one factor = the student's representation of the unit's location
  train --arm kd_tree|kd_flat : = kd_short (same concise teacher cache, questions, steps, rank, anchor), but the student prompt
        carries the gold passage's location before the question: tree `[조직 > 문서제목 > 절제목]`, flat `[절: .. | 문서: .. | 조직: ..]`
        (same names, fixed per-item shuffled order, no prefix path).  조직 = manifest domain of the org, 절 = heading after " > " in the
        chunk head, else "본문" (one-chunk doc) / "본문 k" (k-th chunk of a doc without section headings)
  treeflat [--models ...] [--wait kd_tree,kd_flat] : conditions a none | b oracle | c routed (arctic top-1, same retrieval as lorarag)
        | d sibling-swapped path, models base / kd_short (both formats) and kd_tree / kd_flat (own format) -> OUT/treeflat/, report
        with TF_RULE (pre-stated) -> OUT/treeflat/report_treeflat.{json,txt}
v4 (additive; old commands unchanged): strong-teacher distillation (hybrid soft targets)
  strong_teach.py (separate script) : Claude / Codex / Gemini read one org's 8 docs and answer its training questions (text only)
        -> memwork/strong_answers/<teacher>_<org>.jsonl (each trained org has exactly one teacher: teacher is confounded with org)
  teacher --strong [--wait-hours h] : the frozen base WITH the org's documents in context (concise-teacher prompt = suffix_short) is
        teacher-forced on each strong answer (<= STRONG_MAXTOK tokens, + <|im_end|> if not cut); its top-k (64) log-probs at every
        answer position = the soft targets -> OUT/teacher_strong/ (same cache format as teacher/); "문서에 없음" answers dropped
  train --arm kd_strong | sft_strong | kd_strong_mix : kd_short's step budget (ceil(epochs x teacher_short n_train / bs)), rank,
        lr, anchor; kd_strong = KL to the teacher_strong top-k along the strong answer tokens; sft_strong = CE on the strong answer
        tokens; kd_strong_mix = kd_strong + MIX_W x CE.  Same evaluate() as every arm; report adds the STRONG_RULE section
        (fact scores = the v3 fact_scores computed on each arm's generated answers) -> OUT/report_strong.{json,txt}
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, copy, glob, json, math, os, random, re, sys, time
import torch
import torch.nn.functional as F

HERE = _paths.ROOT; SYN = os.path.join(HERE, "synth")
MODEL = _paths.xp("~/models/hf/Qwen3.5-0.8B")
ARCTIC = _paths.xp("~/models/retr/snowflake-arctic-embed-l-v2.0-ko")
EXTRA = _paths.xp("~/eag_runs/lora_ext/teacher_extra.jsonl")
HEAD = "아래는 우리 조직의 문서들입니다. 문서 내용을 바탕으로 질문에 답하세요.\n\n"  # = mem_state.py
ASK = "문서에 근거해 짧게 답하세요."
SHORT = "답만 한국어 한두 문장으로 바로 쓰세요. '문서 내용을 바탕으로' 같은 머리말, 제목, 목록, 굵은 글씨 같은 마크다운은 쓰지 마세요."  # v2 concise teacher (--short)
GENQ = "위 글을 읽은 직원들이 실제로 물어볼 만한 질문 {n}개를 써 주세요. 사실, 이유, 관계, 흐릿한 기억 등 다양한 형태로, 한 줄에 질문 하나씩, 번호 없이 쓰세요."
ORGS = sorted({os.path.basename(f)[:4] for f in glob.glob(os.path.join(SYN, "corpus", "s*_*.md"))})
TRAIN = [o for o in ORGS if int(o[1:]) % 2 == 0]; CTRL = [o for o in ORGS if int(o[1:]) % 2 == 1]
jl = lambda pat: [json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f, encoding="utf-8") if l.strip()]
nrm = lambda s: re.sub(r"[\s\.,!?\"'“”‘’·:;()\[\]~\-]+", " ", s).strip().lower()
mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None


def f1(p, g):
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 0.0 if c == 0 else 2 * c / (len(p) + len(g))


def gen_scores(ans, gold):  # = mem_state.gen_scores (token/char F1 on the FIRST line) + char F1 on the whole answer (charf1_all)
    a, g = nrm(ans.split("\n")[0] if ans.strip() else ans), nrm(gold)
    return dict(contain=float(g.replace(" ", "") in nrm(ans).replace(" ", "")), tokf1=f1(a.split(), g.split()), charf1=f1(list(a.replace(" ", "")), list(g.replace(" ", ""))),
                charf1_all=f1(list(nrm(ans).replace(" ", "")), list(g.replace(" ", ""))))


# ---------------------------------------------------------------- data
def docs_of(o):
    return [open(f, encoding="utf-8").read().strip() for f in sorted(glob.glob(os.path.join(SYN, "corpus", f"{o}_*.md")), key=lambda f: int(re.search(r"_(\d+)\.md$", f).group(1)))]


def train_qs(orgs):
    """train/ + train_div/ items of these orgs (both written by the document's own author), deduplicated by normalised question"""
    out, seen = [], set()
    for d in ("train", "train_div"):
        for o in orgs:
            for j in jl(os.path.join(SYN, d, f"*_{o}.jsonl")):
                for it in j["items"]:
                    q, a = it.get("q", "").strip(), str(it.get("a", "")).strip()
                    if q and a and nrm(q) not in seen:
                        seen.add(nrm(q)); out.append(dict(org=o, q=q, a=a, src=d, chunk=j.get("chunk")))
    return out


def test_qs(orgs):
    """questions/ (opposite author; set q) and questions_gemini/ (third author, answerable only; set gem)"""
    rows = []
    for o in orgs:
        for j in jl(os.path.join(SYN, "questions", f"*_{o}.jsonl")):
            if j.get("q", "").strip() and str(j.get("a", "")).strip():
                rows.append(dict(set="q", org=o, type=j.get("type", "?"), q=j["q"].strip(), a=str(j["a"]).strip()))
        for j in jl(os.path.join(SYN, "questions_gemini", f"*_{o}.jsonl")):
            if j.get("type") != "none" and j.get("q", "").strip() and str(j.get("a", "")).strip():
                rows.append(dict(set="gem", org=o, type=j["type"], q=j["q"].strip(), a=str(j["a"]).strip()))
    for r in rows:
        r["trained"] = r["org"] in TRAIN
    return rows


def gen_subset(rows, n=200):
    """generation set: every gemini question + a fixed random n of the trained-org questions/ rows"""
    qi = [i for i, r in enumerate(rows) if r["set"] == "q" and r["trained"]]
    pick = set(random.Random(0).sample(qi, min(n, len(qi))))
    return {i for i, r in enumerate(rows) if r["set"] == "gem" or i in pick}


def unrelated():  # = mem_lab.unrelated
    t = [json.loads(l)["text"][:900] for l in open(EXTRA, encoding="utf-8")]; random.Random(3).shuffle(t); return t


def replay_pool():  # = mem_map.replay_pool
    J = jl(EXTRA); hold = set(unrelated()[:200]); hd = {j["doc"] for j in J if j["text"][:900] in hold}
    pool = [j["text"][:900] for j in J if j["doc"] not in hd and j["text"][:900] not in hold]; assert pool and not hold & set(pool)
    return pool


def passages():
    P = [dict(org=os.path.basename(f)[:4], **j) for f in sorted(glob.glob(os.path.join(SYN, "chunks", "s*.jsonl"))) for j in jl(f)]
    for p in P:
        p["txt"] = (p.get("head") or p.get("title") or "") + "\n" + p["text"]
    return P


# ---------------------------------------------------------------- model helpers
class Lab:
    def __init__(s, a):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from transformers.cache_utils import LinearAttentionCacheLayerMixin, DynamicLayer
        s.LIN, s.DYN, s.ACM = LinearAttentionCacheLayerMixin, DynamicLayer, AutoModelForCausalLM
        s.tok = AutoTokenizer.from_pretrained(MODEL)
        t = s.tok.apply_chat_template([{"role": "user", "content": "\x00SPLIT\x00"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        s.pre, s.post = t.split("\x00SPLIT\x00")
        s.ids = lambda x: s.tok(x, add_special_tokens=False)["input_ids"]
        s.endid = s.tok.convert_tokens_to_ids("<|im_end|>"); s.stop = {s.tok.eos_token_id, s.endid}; s.pad = s.tok.pad_token_id
        s.a = a

    def load(s):
        return s.ACM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()

    def suffix(s, q):
        return s.ids("\n\n질문: " + q + "\n" + ASK + s.post)

    def suffix_short(s, q):  # v2 concise-teacher prompt: one instruction line before the question (teacher only; students keep suffix)
        return s.ids("\n\n" + SHORT + "\n질문: " + q + "\n" + ASK + s.post)

    def suffix_path(s, q, path):  # v3 tree/flat student prompt: location line(s) before the question ("" -> exactly suffix)
        return s.ids("\n\n" + path + "\n질문: " + q + "\n" + ASK + s.post) if path else s.suffix(q)

    @torch.no_grad()
    def prefix_cache(s, m, text):
        x = torch.tensor([s.ids(s.pre + text)]).cuda()
        return m.model(input_ids=x, use_cache=True).cache, x.shape[1]

    def view(s, c, B):  # = mem_state.Lab.view(mode="full")
        n = copy.deepcopy(c)
        for L in n.layers:
            if isinstance(L, s.LIN):
                for i in L.conv_states:
                    if L.conv_states[i] is not None:
                        L.conv_states[i] = L.conv_states[i].repeat(B, *[1] * (L.conv_states[i].dim() - 1)).contiguous()
                    if L.recurrent_states[i] is not None:
                        L.recurrent_states[i] = L.recurrent_states[i].repeat(B, *[1] * (L.recurrent_states[i].dim() - 1)).contiguous()
            elif isinstance(L, s.DYN):
                L.keys = L.keys.repeat(B, 1, 1, 1); L.values = L.values.repeat(B, 1, 1, 1)
            else:
                raise RuntimeError(f"unexpected cache layer {type(L).__name__}")
        return n

    @torch.no_grad()
    def loglik(s, m, cache, prompts, golds, bs):
        """mean log-prob of gold tokens after each prompt (on top of cache, or from scratch), right padded"""
        out = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]) + len(golds[i]))
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]; rows = [(prompts[i] + golds[i], len(prompts[i]), len(golds[i])) for i in idx]; T = max(len(x) for x, _, _ in rows)
            x = torch.tensor([x + [s.pad] * (T - len(x)) for x, _, _ in rows]).cuda()
            h = (m.model(input_ids=x, cache=s.view(cache, len(idx)), use_cache=True) if cache is not None else m.model(input_ids=x)).last_hidden_state
            for r, (i, (seq, nq, na)) in enumerate(zip(idx, rows)):
                lg = m.lm_head(h[r, nq - 1:nq - 1 + na]).float().log_softmax(-1)
                out[i] = lg.gather(1, x[r, nq:nq + na, None]).mean().item()
        return out

    @torch.no_grad()
    def ragged(s, m, cache, prompts, max_new=64, topk=0, temp=0.0, bs=32, seed=0):
        """generation without padding: the shortest prompt is prefilled jointly, then every row gets exactly one token per step
        (its next prompt token while still reading, else its own last generated token) -> list of (ids incl. stop, topk ids, topk lp)"""
        out = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: len(prompts[i])); g = torch.Generator(device="cuda").manual_seed(seed)
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]; P = [prompts[i] for i in idx]; B = len(P); L0 = min(len(p) for p in P)
            x = torch.tensor([p[:L0] for p in P]).cuda()
            o = m.model(input_ids=x, cache=s.view(cache, B), use_cache=True) if cache is not None else m.model(input_ids=x, use_cache=True)
            c, h = o.cache, o.last_hidden_state[:, -1]; t = L0
            gen = [[] for _ in range(B)]; TI = [[] for _ in range(B)]; TL = [[] for _ in range(B)]; done = [False] * B
            while True:
                lp = m.lm_head(h).float().log_softmax(-1)
                if temp > 0:
                    pick = torch.multinomial((lp / temp).softmax(-1), 1, generator=g)[:, 0].tolist()
                else:
                    pick = lp.argmax(-1).tolist()
                if topk:
                    tv, ti = lp.topk(topk, -1); tv, ti = tv.half().cpu(), ti.int().cpu()
                nxt = []
                for r in range(B):
                    if t < len(P[r]):
                        nxt.append(P[r][t]); continue
                    if done[r]:
                        nxt.append(s.pad); continue
                    gen[r].append(pick[r])
                    if topk:
                        TI[r].append(ti[r]); TL[r].append(tv[r])
                    done[r] = pick[r] in s.stop or len(gen[r]) >= max_new; nxt.append(pick[r])
                if all(done):
                    break
                o = m.model(input_ids=torch.tensor(nxt).cuda()[:, None], cache=c, use_cache=True); c, h = o.cache, o.last_hidden_state[:, -1]; t += 1
            for r, i in enumerate(idx):
                out[i] = (gen[r], torch.stack(TI[r]) if topk else None, torch.stack(TL[r]) if topk else None)
            del c, o; torch.cuda.empty_cache()
        return out

    def text(s, ids):
        return s.tok.decode([t for t in ids if t not in s.stop], skip_special_tokens=True).strip()

    @torch.no_grad()
    def force_topk(s, m, cache, prompts, tgts, k, bs):
        """v4: teacher-forced top-k at every target position (on top of cache), right padded (pads only after the scored tokens)
        -> list of (topk ids int32 [n,k], topk log-probs fp16 [n,k], target-token log-prob [n], top-k mass [n])"""
        out = [None] * len(prompts); order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]) + len(tgts[i]))
        for j in range(0, len(order), bs):
            idx = order[j:j + bs]; rows = [(prompts[i] + tgts[i], len(prompts[i]), len(tgts[i])) for i in idx]; T = max(len(x) for x, _, _ in rows)
            x = torch.tensor([x + [s.pad] * (T - len(x)) for x, _, _ in rows]).cuda()
            h = (m.model(input_ids=x, cache=s.view(cache, len(idx)), use_cache=True) if cache is not None else m.model(input_ids=x)).last_hidden_state
            for r, (i, (seq, nq, na)) in enumerate(zip(idx, rows)):
                lp = m.lm_head(h[r, nq - 1:nq - 1 + na]).float().log_softmax(-1); tv, ti = lp.topk(k, -1)
                out[i] = (ti.int().cpu(), tv.half().cpu(), lp.gather(1, x[r, nq:nq + na, None])[:, 0].cpu(), tv.exp().sum(-1).cpu())
            del h; torch.cuda.empty_cache()
        return out


# ---------------------------------------------------------------- teacher cache
def out_dir(a):
    d = _paths.xp(a.out + ("_smoke" if a.smoke else "")); os.makedirs(os.path.join(d, "teacher"), exist_ok=True); return d


SHORT_ARMS = ("kd_short", "kd_short_sft")  # v2 arms trained on the concise teacher cache (OUT/teacher_short/)
PATH_ARMS = ("kd_tree", "kd_flat")  # v3: kd_short + the gold location in the student prompt (tree / flat format)
STRONG_ARMS = ("kd_strong", "sft_strong", "kd_strong_mix")  # v4: strong-teacher answer text + base-with-docs distribution (OUT/teacher_strong/)
STRONG_DIR = os.path.join(HERE, "memwork", "strong_answers"); STRONG_MAXTOK = 96; MIX_W = 0.3; STRONG_NONE = "문서에 없음"
# v5 (additive): local Qwen4-35B-A3B as the teacher (strong_teach.py q4ask / q4self).  Same machinery as kd_strong, other answer
# sets: kd_q4 = Qwen4's answers to the SAME training questions; kd_selfstudy = Qwen4's own verified self-study curriculum
# (its own questions + answers + verbatim evidence, re-answer checked); kd_selfstudy_unv = same count of unverified items.
Q4_ARMS = ("kd_q4", "kd_selfstudy", "kd_selfstudy_unv")
Q4_SRC = dict(qwen4=os.path.join(HERE, "memwork", "strong_answers_qwen4"), selfstudy=os.path.join(HERE, "memwork", "selfstudy_qwen4", "verified"),
              selfstudy_unv=os.path.join(HERE, "memwork", "selfstudy_qwen4", "unverified"))
ARM_SRC = dict(kd_q4="qwen4", kd_selfstudy="selfstudy", kd_selfstudy_unv="selfstudy_unv")


# ---------------------------------------------------------------- v3: unit locations (tree / flat)
def org_names():
    M = json.load(open(os.path.join(SYN, "manifest.json"), encoding="utf-8")); N = {}
    for k, v in M.items():
        N.setdefault(k[:4], v["domain"])
    assert len(set(N.values())) == len(N), "org domain names not unique"
    return N


def path_info(P):
    """chunk id -> (org name, document title, section title)"""
    N = org_names(); per_doc = collections.defaultdict(list)
    for p in P:
        per_doc[p["doc"]].append(p)
    out = {}
    for d, ps in per_doc.items():
        for k, p in enumerate(ps):
            h = p.get("head") or p.get("title") or ""; parts = [x.strip() for x in h.split(" > ")]
            sec = parts[-1] if len(parts) > 1 else ("본문" if len(ps) == 1 else f"본문 {k + 1}")
            out[p["chunk"]] = (N[p["org"]], (p.get("title") or parts[0]).strip(), sec)
    return out


def fmt_path(locs, fmt, key):
    """locs: list of (org, doc, sec) tuples, doc/sec may be None (org-only path); fmt tree|flat; key fixes the flat order per item"""
    lines = []
    for j, (o, d, s) in enumerate(locs):
        if fmt == "tree":
            lines.append("[" + " > ".join(x for x in (o, d, s) if x) + "]")
        else:
            parts = [(n, v) for n, v in (("절", s), ("문서", d), ("조직", o)) if v]; random.Random(f"flat|{key}|{j}").shuffle(parts)
            lines.append("[" + " | ".join(f"{n}: {v}" for n, v in parts) + "]")
    return "\n".join(lines)


def teacher_dir(D, short):
    TD = os.path.join(D, "teacher_short" if short else "teacher"); os.makedirs(TD, exist_ok=True); return TD


def teacher(a):
    D = out_dir(a); TD = teacher_dir(D, a.short)
    for f in ("meta.json", "FAILED"):
        if os.path.exists(os.path.join(TD, f)):
            os.remove(os.path.join(TD, f))
    try:
        _teacher(a, TD)
    except BaseException:
        open(os.path.join(TD, "FAILED"), "w").write(time.strftime("%H:%M")); raise


def _teacher(a, TD):
    lab = Lab(a); m = lab.load(); t0 = time.time(); orgs = TRAIN[:a.smoke_orgs] if a.smoke else TRAIN
    qs = train_qs(orgs)
    if a.smoke:
        qs = qs[:a.smoke_q]
    tq = {nrm(r["q"]) for r in test_qs(ORGS)}; ov = sum(nrm(r["q"]) in tq for r in qs)
    print(f"teacher: {len(qs)} train questions of {len(orgs)} orgs ({ov} also appear verbatim among test questions -> dropped) k={a.k}", flush=True)
    qs = [r for r in qs if nrm(r["q"]) not in tq]
    P = passages(); cache = dict(train=[], gen=[]); ans_f = open(os.path.join(TD, "answers.jsonl"), "w", encoding="utf-8"); genq = []
    for o in orgs:
        c, n = lab.prefix_cache(m, HEAD + "\n\n".join(docs_of(o)))
        rows = [r for r in qs if r["org"] == o]
        if a.genq:  # the base model writes questions about each passage (passage only in context, sampled), then the teacher answers them
            ps = [p for p in P if p["org"] == o][:a.smoke_q if a.smoke else None]
            G = lab.ragged(m, None, [lab.ids(lab.pre + p["txt"] + "\n\n" + GENQ.format(n=a.genq) + lab.post) for p in ps], max_new=400, temp=0.8, bs=16, seed=int(o[1:]))
            seen = {nrm(r["q"]) for r in rows} | tq
            for p, (ids, _, _) in zip(ps, G):
                got = 0
                for l in lab.text(ids).split("\n"):
                    q = re.sub(r"^\s*(\d+[\.\)]|[-*•])\s*", "", l).strip()
                    if 8 <= len(q) <= 100 and nrm(q) not in seen and got < a.genq:
                        seen.add(nrm(q)); got += 1; genq.append(dict(org=o, q=q, chunk=p["chunk"], src="gen"))
        for part, rs in (("train", rows), ("gen", [r for r in genq if r["org"] == o])):
            if not rs:
                continue
            sf = lab.suffix_short if a.short else lab.suffix
            t1 = time.time(); R = lab.ragged(m, c, [sf(r["q"]) for r in rs], max_new=64, topk=a.k, bs=a.bs)
            print(f"  {o} {part}: {len(rs)} answers {time.time() - t1:.0f}s", flush=True)
            for r, (ids, ti, tl) in zip(rs, R):
                cache[part].append(dict(org=o, q=r["q"], tgt=ids, ti=ti, tl=tl))
                ta = lab.text(ids); row = dict(part=part, org=o, q=r["q"], teacher=ta, stopped=bool(ids and ids[-1] in lab.stop), n=len(ids))
                if "a" in r:
                    row.update(gold=r["a"], **{k: round(v, 3) for k, v in gen_scores(ta, r["a"]).items()})
                ans_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        ans_f.flush()
        print(f"{o} doc_tokens={n} train={len(rows)} gen={sum(r['org'] == o for r in genq)} t={time.time() - t0:.0f}s peakGB={torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
        del c; torch.cuda.empty_cache()
    sz = {}
    for part, L in cache.items():
        fn = os.path.join(TD, f"cache_{part}.pt"); torch.save(L, fn); sz[part] = round(os.path.getsize(fn) / 1e6, 1)
    A = [json.loads(l) for l in open(os.path.join(TD, "answers.jsonl"), encoding="utf-8")]; tr = [x for x in A if x["part"] == "train"]
    meta = dict(orgs=orgs, k=a.k, n_train=len(cache["train"]), n_gen=len(cache["gen"]), dropped_overlap=ov, cache_MB=sz, seconds=round(time.time() - t0),
                positions=sum(len(x["tgt"]) for L in cache.values() for x in L), stopped=mean([float(x["stopped"]) for x in A]),
                teacher_vs_gold_on_train=dict(contain=mean([x["contain"] for x in tr]), tokf1=mean([x["tokf1"] for x in tr]), charf1=mean([x["charf1"] for x in tr]), charf1_all=mean([x["charf1_all"] for x in tr])))
    if a.short:  # v2 extras (only for the concise teacher, so the original meta.json format is unchanged)
        meta.update(short=True, instruction=SHORT, mean_answer_tokens=mean([float(x["n"]) for x in tr]),
                    preamble_rate=mean([float(bool(re.match(r"\s*(문서|제공된|주어진)", x["teacher"]))) for x in tr]),
                    markdown_rate=mean([float(bool(re.search(r"\*\*|^\s*[-*#]|\n\s*[-*#]|\n\s*\d+\.", x["teacher"]))) for x in tr]))
    json.dump(meta, open(os.path.join(TD, "meta.json"), "w"), indent=1); print(json.dumps(meta, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- v4: strong-teacher soft targets
def strong_answers(orgs, src=""):
    """org -> list of (q, strong answer, teacher) from memwork/strong_answers/<teacher>_<org>.jsonl (one teacher per org)
    (v5: src qwen4 | selfstudy | selfstudy_unv -> the same format from Q4_SRC[src])"""
    out = {}; SD = Q4_SRC[src] if src else STRONG_DIR
    for o in orgs:
        fs = [f for f in glob.glob(os.path.join(SD, f"*_{o}.jsonl")) if not os.path.basename(f).startswith("_")]
        if len(fs) != 1:
            return None
        out[o] = [(j["q"], j["a"], j["teacher"]) for j in jl(fs[0])]
    return out


def teacher_strong(a):
    D = out_dir(a); TD = os.path.join(D, "teacher_strong" + (f"_{a.strong_src}" if a.strong_src else "")); os.makedirs(TD, exist_ok=True)
    for f in ("meta.json", "FAILED"):
        if os.path.exists(os.path.join(TD, f)):
            os.remove(os.path.join(TD, f))
    try:
        _teacher_strong(a, TD)
    except BaseException:
        open(os.path.join(TD, "FAILED"), "w").write(time.strftime("%H:%M")); raise


def _teacher_strong(a, TD):
    orgs = TRAIN[:a.smoke_orgs] if a.smoke else TRAIN; t0 = time.time(); src = a.strong_src
    done_f = os.path.join(Q4_SRC[src], "_done.json") if src else os.path.join(STRONG_DIR, "_stats.json")  # v5: strong_teach.py q4ask / q4self write _done.json last
    while (not a.smoke and not os.path.exists(done_f)) or strong_answers(orgs, src) is None:  # strong_teach.py stats runs when every teacher is done
        if time.time() - t0 > a.wait_hours * 3600:
            sys.exit("strong answers never arrived")
        if time.time() - t0 < 1:
            print("waiting for memwork/strong_answers ...", flush=True)
        time.sleep(60)
    SA = strong_answers(orgs, src); lab = Lab(a); m = lab.load(); t0 = time.time(); tq = {nrm(r["q"]) for r in test_qs(ORGS)}; known = {nrm(r["q"]) for r in train_qs(orgs)}
    if src.startswith("selfstudy"):  # v5: self-study questions are Qwen4's own (never the training questions) -> no "known question" filter; test overlap still dropped
        known = {nrm(x[0]) for o in orgs for x in SA[o]}
    cache, ans_f, st = [], open(os.path.join(TD, "answers.jsonl"), "w", encoding="utf-8"), collections.Counter()
    for o in orgs:
        rows = SA[o][:a.smoke_q if a.smoke else None]; st["answers"] += len(rows)
        st["dropped_none"] += sum(x[1].strip().startswith(STRONG_NONE) for x in rows); st["dropped_overlap"] += sum(nrm(x[0]) in tq for x in rows)
        st["dropped_unknown_q"] += sum(nrm(x[0]) not in known for x in rows)
        rows = [x for x in rows if not x[1].strip().startswith(STRONG_NONE) and nrm(x[0]) in known and nrm(x[0]) not in tq]
        c, n = lab.prefix_cache(m, HEAD + "\n\n".join(docs_of(o)))
        P = [lab.suffix_short(q) for q, _, _ in rows]; TG = []
        for _, ans, _ in rows:
            t = lab.ids(ans); TG.append(t[:STRONG_MAXTOK] + ([lab.endid] if len(t) < STRONG_MAXTOK else [])); st["cut"] += len(t) >= STRONG_MAXTOK
        R = lab.force_topk(m, c, P, TG, a.k, a.bs)
        if a.smoke:  # consistency: teacher-forcing the base's own greedy answer must reproduce ragged()'s top-k (same prompt, same cache)
            G = lab.ragged(m, c, P[:4], max_new=24, topk=a.k, bs=4); F_ = lab.force_topk(m, c, P[:4], [g[0] for g in G], a.k, 4)
            print("smoke consistency: max|top-1 lp diff| ragged vs force =", max((g[2][:, 0].float() - f[1][:, 0].float()).abs().max().item() for g, f in zip(G, F_)),
                  "| same top-1 ids", mean([float((g[1][:, 0] == f[0][:, 0]).float().mean()) for g, f in zip(G, F_)]), flush=True)
        for (q, ans, tch), tg, (ti, tl, tlp, mass) in zip(rows, TG, R):
            cache.append(dict(org=o, q=q, tgt=tg, ti=ti, tl=tl, teacher=tch))
            inK = (ti == torch.tensor(tg, dtype=torch.int32)[:, None]).any(-1).float()
            ans_f.write(json.dumps(dict(org=o, q=q, strong=ans, teacher=tch, n=len(tg), tgt_lp=round(tlp.mean().item(), 4), tgt_in_topk=round(inK.mean().item(), 4),
                                        tgt_is_top1=round((ti[:, 0] == torch.tensor(tg, dtype=torch.int32)).float().mean().item(), 4), topk_mass=round(mass.mean().item(), 4)), ensure_ascii=False) + "\n")
        ans_f.flush(); print(f"{o} ({rows[0][2] if rows else '-'}) doc_tokens={n} items={len(rows)} t={time.time() - t0:.0f}s peakGB={torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
        del c; torch.cuda.empty_cache()
    fn = os.path.join(TD, "cache_train.pt"); torch.save(cache, fn); torch.save([], os.path.join(TD, "cache_gen.pt"))
    A = [json.loads(l) for l in open(os.path.join(TD, "answers.jsonl"), encoding="utf-8")]
    meta = dict(orgs=orgs, k=a.k, n_train=len(cache), n_gen=0, cache_MB=dict(train=round(os.path.getsize(fn) / 1e6, 1)), seconds=round(time.time() - t0), strong=True,
                max_tokens=STRONG_MAXTOK, prompt="suffix_short (concise teacher prompt) on top of HEAD + the org's 8 documents", positions=sum(len(x["tgt"]) for x in cache), **st,
                mean_answer_tokens=mean([float(x["n"]) for x in A]), tgt_lp=mean([x["tgt_lp"] for x in A]), tgt_in_topk=mean([x["tgt_in_topk"] for x in A]),
                tgt_is_top1=mean([x["tgt_is_top1"] for x in A]), topk_mass=mean([x["topk_mass"] for x in A]),
                by_teacher={t: dict(n=sum(x["teacher"] == t for x in A), tgt_lp=mean([x["tgt_lp"] for x in A if x["teacher"] == t]), tgt_is_top1=mean([x["tgt_is_top1"] for x in A if x["teacher"] == t]))
                            for t in sorted({x["teacher"] for x in A})})
    if src:
        meta["strong_src"] = src
    json.dump(meta, open(os.path.join(TD, "meta.json"), "w"), indent=1); print(json.dumps(meta, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- training
def wait_teacher(TD, hours=6):
    t0 = time.time()
    while not os.path.exists(os.path.join(TD, "meta.json")):
        if os.path.exists(os.path.join(TD, "FAILED")) or time.time() - t0 > hours * 3600:
            sys.exit("teacher cache failed or never arrived")
        if time.time() - t0 < 1:
            print("waiting for the teacher cache ...", flush=True)
        time.sleep(30)


def train(a):
    from peft import LoraConfig, get_peft_model
    D = out_dir(a); TD = os.path.join(D, "teacher_strong") if a.arm in STRONG_ARMS else teacher_dir(D, a.arm in SHORT_ARMS + PATH_ARMS); lab = Lab(a); torch.manual_seed(a.seed)
    if a.arm in Q4_ARMS:  # v5: same as the strong arms, cache OUT/teacher_strong_<src>/
        TD = os.path.join(D, f"teacher_strong_{ARM_SRC[a.arm]}")
    SA_ = STRONG_ARMS + Q4_ARMS
    if a.arm != "sft":
        wait_teacher(TD)
    orgs = TRAIN[:a.smoke_orgs] if a.smoke else TRAIN
    if a.arm == "sft":
        tq = {nrm(r["q"]) for r in test_qs(ORGS)}; qs = [r for r in train_qs(orgs) if nrm(r["q"]) not in tq][:a.smoke_q if a.smoke else None]
        items = [dict(q=r["q"], gold=lab.ids(r["a"])[:64]) for r in qs]
    elif a.arm in SA_:  # v4: the CE target is the strong answer itself (already + <|im_end|> unless cut)
        C = torch.load(os.path.join(TD, "cache_train.pt")); items = [dict(q=x["q"], gold=list(x["tgt"]), kd=(x["tgt"], x["ti"], x["tl"])) for x in C]
    else:
        C = torch.load(os.path.join(TD, "cache_train.pt")); gold = {nrm(r["q"]): r["a"] for r in train_qs(orgs)}
        items = [dict(q=x["q"], gold=lab.ids(gold[nrm(x["q"])])[:64], kd=(x["tgt"], x["ti"], x["tl"])) for x in C]
    if a.arm not in SA_:
        items =[dict(it, gold=it["gold"] + ([lab.endid] if len(it["gold"]) < 64 else [])) for it in items]
    n_steps = a.steps or math.ceil(a.epochs * len(items) / a.bs)  # the step budget is set by the train questions in every arm
    ref = os.path.join(D, "teacher_short", "meta.json")
    if a.arm in SA_ and not a.steps and os.path.exists(ref):  # v4: exactly kd_short's budget (some strong answers may be dropped)
        n_steps = math.ceil(a.epochs * json.load(open(ref))["n_train"] / a.bs)
    if a.arm == "kdgen":
        items += [dict(q=x["q"], gold=None, kd=(x["tgt"], x["ti"], x["tl"])) for x in torch.load(os.path.join(TD, "cache_gen.pt"))]
    base_p = lab.ids(lab.pre + HEAD)
    if a.arm in PATH_ARMS:  # v3: gold location of the training question's passage before the question
        PI = path_info(passages()); ch = {nrm(r["q"]): r["chunk"] for r in train_qs(orgs)}; fmt = a.arm[3:]
        for it in items:
            it["p"] = base_p + lab.suffix_path(it["q"], fmt_path([PI[ch[nrm(it["q"])]]], fmt, it["q"]))
        print(f"{a.arm}: e.g. {lab.tok.decode(items[0]['p'][len(base_p):])!r}; mean prompt tokens {mean([float(len(it['p'])) for it in items])}", flush=True)
    for it in items:
        it.setdefault("p", base_p + lab.suffix(it["q"]))
    pool = replay_pool(); RR = random.Random(f"anchor|{a.seed}")
    model = get_peft_model(lab.load(), LoraConfig(r=a.r, lora_alpha=2 * a.r, target_modules="all-linear", lora_dropout=0.0)); core = model.base_model.model
    core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()  # bs 32: ~14 GB -> ~3 GB
    tp =[p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(tp, lr=a.lr, weight_decay=0.0)
    print(f"arm {a.arm}: {len(items)} items, {n_steps} steps x bs {a.bs}, trainable {sum(p.numel() for p in tp)} | {vars(a)}", flush=True)

    def fwd(seqs):  # right padded with mask; returns hidden states
        T = max(len(x) for x in seqs); x = torch.tensor([x + [lab.pad] * (T - len(x)) for x in seqs]).cuda()
        mk = torch.tensor([[1] * len(x) + [0] * (T - len(x)) for x in seqs]).cuda()
        return core.model(input_ids=x, attention_mask=mk).last_hidden_state

    from torch.utils.checkpoint import checkpoint

    def chunked(fn, H, *xs, n=256):  # mean over positions of fn's per-chunk SUM; vocab-sized logits live one chunk at a time (recomputed in backward)
        return sum(checkpoint(fn, H[i:i + n], *[x[i:i + n] for x in xs], use_reentrant=False) for i in range(0, H.shape[0], n)) / H.shape[0]

    def ce_sum(h, y):
        return F.cross_entropy(core.lm_head(h).float(), y, reduction="sum")

    def kd_sum(h, ti, pt):  # KL(teacher top-k renormalised || student full softmax), summed
        return (pt.exp() * (pt - core.lm_head(h).float().log_softmax(-1).gather(1, ti))).sum()

    def anchor_sum(h, hb):  # KL(base || student) over the full vocabulary, summed (lm_head carries no LoRA, so base logits = lm_head(base hidden))
        with torch.no_grad():
            pb = core.lm_head(hb).float().log_softmax(-1)
        return (pb.exp() * (pb - core.lm_head(h).float().log_softmax(-1))).sum()

    def sft_loss(b):
        h = fwd([it["p"] + it["gold"] for it in b]); H, Y = [], []
        for r, it in enumerate(b):
            n = len(it["p"]); H.append(h[r, n - 1:n - 1 + len(it["gold"])]); Y += it["gold"]
        return chunked(ce_sum, torch.cat(H), torch.tensor(Y).cuda())

    def kd_loss(b):
        h = fwd([it["p"] + it["kd"][0] for it in b]); H, TI, TL = [], [], []
        for r, it in enumerate(b):
            n = len(it["p"]); tg, ti, tl = it["kd"]; H.append(h[r, n - 1:n - 1 + len(tg)]); TI.append(ti); TL.append(tl)
        return chunked(kd_sum, torch.cat(H), torch.cat(TI).cuda().long(), torch.cat(TL).cuda().float().log_softmax(-1))

    def anchor_loss():
        W = []
        while len(W) < 4:
            w = lab.ids(RR.choice(pool)); o = RR.randrange(max(1, len(w) - 128 + 1)); w = w[o:o + 128]
            if len(w) >= 32:
                W.append(w)
        mk = torch.tensor([[1] * len(w) + [0] * (max(map(len, W)) - len(w)) for w in W]).cuda().bool()
        with torch.no_grad(), model.disable_adapter():
            hb = fwd(W)[mk]
        return chunked(anchor_sum, fwd(W)[mk], hb)

    model.train(); t0 = time.time(); order = []; ep = 0; log = collections.defaultdict(float); nl = 0
    for step in range(n_steps):
        if len(order) < a.bs:
            nx = list(range(len(items))); random.Random(f"{a.seed}|{ep}").shuffle(nx); order += nx; ep += 1
        b = [items[i] for i in order[:a.bs]]; order = order[a.bs:]
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 60) * max(0.05, 1 - step / n_steps)
        loss = 0
        if a.arm in ("sft", "both", "kd_short_sft", "sft_strong", "kd_strong_mix"):
            l = sft_loss(b); loss = loss + (MIX_W if a.arm == "kd_strong_mix" else 1.0) * l; log["sft"] += l.item()
        if a.arm in ("kd", "both", "kdgen", "kd_short", "kd_short_sft", "kd_strong", "kd_strong_mix") + PATH_ARMS + Q4_ARMS:
            l = kd_loss(b); loss = loss + l; log["kd"] += l.item()
        if step % 5 == 4:
            l = anchor_loss(); loss = loss + a.anchor_w * l; log["anchor"] += l.item() * 5
        loss.backward(); torch.nn.utils.clip_grad_norm_(tp, 1.0); opt.step(); opt.zero_grad(); nl += 1
        if (step + 1) % 100 == 0 or step == 9 or step == n_steps - 1:
            print(f"step {step + 1}/{n_steps} ep {ep} " + " ".join(f"{k} {v / nl:.3f}" for k, v in log.items()) + f" t={time.time() - t0:.0f}s peakGB={torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
            log.clear(); nl = 0
    train_s = round(time.time() - t0); od = os.path.join(D, f"lora_{a.arm}"); model.save_pretrained(od); print("saved", od, f"{train_s}s", flush=True)
    m = model.merge_and_unload().eval(); m.gradient_checkpointing_disable(); del opt; torch.cuda.empty_cache()
    res = evaluate(a, lab, m, "none"); res.update(arm=a.arm, train_s=train_s, steps=n_steps, items=len(items), args=vars(a))
    json.dump(res, open(os.path.join(D, f"res_{a.arm}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(a)


# ---------------------------------------------------------------- evaluation
def eval_rows(a):
    rows = test_qs(TRAIN[:a.smoke_orgs] + CTRL[:a.smoke_orgs] if a.smoke else ORGS)
    if a.smoke:
        rows = [r for i, r in enumerate(rows) if i % max(1, len(rows) // a.smoke_q) == 0]
    return rows


def evaluate(a, lab, m, mode):
    """mode none (question only; also every trained arm) | full (the org's 8 documents) | rag (arctic top-3 of all passages)"""
    rows = eval_rows(a)
    gi = gen_subset(rows, 20 if a.smoke else 200); t0 = time.time()
    golds = [lab.ids(r["a"])[:64] for r in rows]; sfx = [lab.suffix(r["q"]) for r in rows]; LL = [None] * len(rows); GEN = {}
    if mode == "none":
        c, _ = lab.prefix_cache(m, HEAD); groups = [(c, list(range(len(rows))), sfx)]
    elif mode == "full":
        groups = []
        for o in sorted({r["org"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["org"] == o]; groups.append((o, idx, [sfx[i] for i in idx]))
    else:
        P = passages(); idx = retrieve(rows, P, a.rag_k)
        ctx = [lab.ids(lab.pre + HEAD + "\n\n".join(P[j]["txt"] for j in idx[i])) for i in range(len(rows))]
        groups = [(None, list(range(len(rows))), [ctx[i] + sfx[i] for i in range(len(rows))])]
    for c, idx, pr in groups:
        if mode == "full":
            c, _ = lab.prefix_cache(m, HEAD + "\n\n".join(docs_of(c)))
        ll = lab.loglik(m, c, pr, [golds[i] for i in idx], a.bs if mode != "rag" else max(1, a.bs // 4))
        for i, v in zip(idx, ll):
            LL[i] = v
        gsel = [k for k, i in enumerate(idx) if i in gi]
        G = lab.ragged(m, c, [pr[k] for k in gsel], max_new=64, bs=a.bs if mode != "rag" else max(1, a.bs // 2))
        for k, (ids, _, _) in zip(gsel, G):
            GEN[idx[k]] = lab.text(ids)
        del c; torch.cuda.empty_cache()
    out = []
    for i, r in enumerate(rows):
        x = dict(r, ll=round(LL[i], 4))
        if i in GEN:
            x["gen"] = dict(ans=GEN[i], **{k: round(v, 3) for k, v in gen_scores(GEN[i], r["a"]).items()})
        out.append(x)
    tot = n = 0
    with torch.no_grad():
        for t in unrelated()[:20 if a.smoke else 200]:
            x = torch.tensor([lab.ids(t)[:384]]).cuda(); tot += m(input_ids=x, labels=x).loss.item(); n += 1
    print(f"eval {mode}: {len(rows)} rows, {len(GEN)} generated, {time.time() - t0:.0f}s", flush=True)
    return dict(mode=mode, rows=out, unrelated_text_loss=round(tot / n, 4), eval_s=round(time.time() - t0), summary=summarize(out))


_RET = {}  # v2: retrieval memo (deterministic for a given question list), so lorarag scores several arms with one arctic pass


def retrieve(rows, P, k):
    key = (k, len(P), tuple(r["q"] for r in rows))
    if key not in _RET:
        _RET[key] = _retrieve(rows, P, k)
    return _RET[key]


@torch.no_grad()
def _retrieve(rows, P, k):
    from transformers import AutoTokenizer, AutoModel
    tk = AutoTokenizer.from_pretrained(ARCTIC); e = AutoModel.from_pretrained(ARCTIC, dtype=torch.float16, add_pooling_layer=False).cuda().eval()

    def enc(texts, ml):
        V = []
        for i in range(0, len(texts), 16):
            x = tk(texts[i:i + 16], padding=True, truncation=True, max_length=ml, return_tensors="pt").to("cuda")
            V.append(F.normalize(e(**x).last_hidden_state[:, 0].float(), dim=-1))
        return torch.cat(V)
    X = enc([p["txt"] for p in P], 1024); Q = enc(["query: " + r["q"] for r in rows], 256); top = (Q @ X.T).topk(k, -1).indices.tolist()
    hit = mean([float(any(P[j]["org"] == r["org"] for j in t)) for r, t in zip(rows, top)])
    print(f"arctic top-{k}: org of the question among the passages {hit}", flush=True)
    del e; torch.cuda.empty_cache(); return top


def summarize(rows):
    S = {}
    for st in ("q", "gem"):
        for tr in (True, False):
            rs = [r for r in rows if r["set"] == st and r["trained"] == tr]; g = [r for r in rs if "gen" in r]
            S[f"{st}|{'trained' if tr else 'control'}"] = dict(
                n=len(rs), ll=mean([r["ll"] for r in rs]), by_type={t: dict(n=sum(r["type"] == t for r in rs), ll=mean([r["ll"] for r in rs if r["type"] == t])) for t in sorted({r["type"] for r in rs})},
                n_gen=len(g), gen={k: mean([r["gen"][k] for r in g]) for k in ("contain", "tokf1", "charf1", "charf1_all")} if g else None)
    return S


def base(a):
    D = out_dir(a); lab = Lab(a); m = lab.load()
    for mode in a.modes.split(","):
        res = evaluate(a, lab, m, mode); res.update(arm="base_" + mode, args=vars(a))
        json.dump(res, open(os.path.join(D, f"res_base_{mode}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(a)


# ---------------------------------------------------------------- v2: trained LoRA + retrieval
def gold_docs():
    """(set, org, q) -> (gold doc ids without .md, evidence) read from the same question files test_qs reads"""
    G, dn = {}, lambda d: [x.strip()[:-3] if x.strip().endswith(".md") else x.strip() for x in (d if isinstance(d, list) else str(d or "").split(",")) if x.strip()]
    for o in ORGS:
        for j in jl(os.path.join(SYN, "questions", f"*_{o}.jsonl")):
            G.setdefault(("q", o, j.get("q", "").strip()), (dn(j.get("doc")), ""))
        for j in jl(os.path.join(SYN, "questions_gemini", f"*_{o}.jsonl")):
            G.setdefault(("gem", o, j.get("q", "").strip()), (dn(j.get("doc")), j.get("evidence") or ""))
    return G


def rag_hits(a, D):
    """per evaluation row: did arctic top-k bring a passage of a gold document?  hit = >=1 retrieved passage from a gold doc
    (org-level when the question names no doc: gemini overview); hit_all = every gold doc present; hit_evid = gemini evidence
    sentence contained in a retrieved passage (whitespace/punctuation-insensitive)"""
    rows = eval_rows(a); P = passages(); idx = retrieve(rows, P, a.rag_k); G = gold_docs(); out = []
    sq = lambda s: nrm(s).replace(" ", "")
    for r, t in zip(rows, idx):
        docs, ev = G.get((r["set"], r["org"], r["q"]), ([], "")); got = [P[j]["doc"][:-3] if P[j]["doc"].endswith(".md") else P[j]["doc"] for j in t]
        hit = any(d in docs for d in got) if docs else any(P[j]["org"] == r["org"] for j in t)
        out.append(dict(q=r["q"], set=r["set"], org=r["org"], type=r["type"], trained=r["trained"], docs=docs, top=[P[j]["chunk"] for j in t], hit=hit,
                        hit_all=all(d in got for d in docs) if docs else hit, hit_evid=(any(sq(ev)[:60] in sq(P[j]["txt"]) for j in t) if ev else None)))
    json.dump(out, open(os.path.join(D, "rag_hits.json"), "w", encoding="utf-8"), ensure_ascii=False)
    for st in ("q", "gem"):
        rs = [x for x in out if x["set"] == st and x["trained"]]
        print(f"rag hits {st} trained: n={len(rs)} hit={mean([float(x['hit']) for x in rs])} hit_all={mean([float(x['hit_all']) for x in rs])}", flush=True)
    return out


def lorarag(a):
    """evaluate the trained LoRAs WITH the base_rag context (arctic top-k passages); skips arms whose lora/res is missing, and arms
    already done (unless --force); --wait arm1,arm2 first waits for res_<arm>.json (or FAILED_<arm>)"""
    from peft import PeftModel
    D = out_dir(a); lab = Lab(a); t0 = time.time(); wait = [x for x in a.wait.split(",") if x]
    while wait:
        left = [w for w in wait if not os.path.exists(os.path.join(D, f"res_{w}.json")) and not os.path.exists(os.path.join(D, f"FAILED_{w}"))]
        if not left:
            break
        if time.time() - t0 > a.wait_hours * 3600:
            print(f"gave up waiting for {left}", flush=True); break
        if time.time() - t0 < 1:
            print(f"waiting for {left} ...", flush=True)
        time.sleep(60)
    rag_hits(a, D)
    for arm in [x for x in a.arms.split(",") if x]:
        ld, rf = os.path.join(D, f"lora_{arm}"), os.path.join(D, f"res_{arm}_rag.json")
        if not (os.path.isdir(ld) and os.path.exists(os.path.join(D, f"res_{arm}.json"))):
            print(f"skip {arm}: lora/res missing", flush=True); continue
        if os.path.exists(rf) and not a.force:
            print(f"skip {arm}: {os.path.basename(rf)} exists", flush=True); continue
        m = PeftModel.from_pretrained(lab.load(), ld).merge_and_unload().eval()
        res = evaluate(a, lab, m, "rag"); res.update(arm=f"{arm}_rag", lora=ld, args=vars(a))
        json.dump(res, open(rf + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=1); os.replace(rf + ".tmp", rf)
        del m; torch.cuda.empty_cache(); print(f"{arm}+rag done t={time.time() - t0:.0f}s", flush=True)
    report(a)


RAG_RULE = ("PRE-STATED (v2, written 2026-12-10 before any LoRA+RAG result): memory adds to retrieval if kd(+short)+RAG (any of kd, kd_short, "
            "kd_short_sft evaluated with the base_rag context) has gemini trained-org gold LL >= base RAG + 0.15 nats/token AND whole-answer char-F1 "
            "(charf1_all) >= base RAG + 3p AND, on rag-miss questions (trained orgs, questions/ + gemini pooled; miss = no arctic top-3 passage from a "
            "gold document, org-level when the question names none), gold LL >= base RAG + 0.3. sft/both/kdgen + RAG are reported as references.")


def rag_section(D, R, g):
    if "base_rag" not in R:
        return {}, []
    B = R["base_rag"]["rows"]; hf = os.path.join(D, "rag_hits.json"); H = json.load(open(hf, encoding="utf-8")) if os.path.exists(hf) else None
    if H is not None and (len(H) != len(B) or any(h["q"] != b["q"] for h, b in zip(H, B))):
        H = None
    T = ("exact", "keyword", "vague", "para", "why", "cross", "overview"); out = {}
    lines = [f"LoRA + RAG vs base RAG (trained orgs; dLL = arm - base_rag, nats/token; hit/miss = arctic top-3 has a gold doc)",
             f"{'arm':16s} {'gemLL':>7s} {'dGem':>6s} {'dCF1':>6s} {'dQ':>6s} {'dCtrl':>6s} {'hit d(n)':>13s} {'miss d(n)':>13s}  " + " ".join(f"{t:>8s}" for t in T) + "  pass"]
    for k in sorted(R):
        if not k.endswith("_rag") or k == "base_rag":
            continue
        X = R[k]["rows"]
        if len(X) != len(B) or any(x["q"] != b["q"] for x, b in zip(X, B)):
            out[k[:-4]] = "rows not aligned with base_rag"; continue
        tr = [i for i, x in enumerate(X) if x["trained"]]

        def d(I):
            return dict(n=len(I), ll=mean([X[i]["ll"] for i in I]), base=mean([B[i]["ll"] for i in I]), d=round(mean([X[i]["ll"] - B[i]["ll"] for i in I]), 4) if I else None)
        C = dict(gem_ll=g(k, "gem", "ll"), gem_ll_minus_base_rag=round(g(k, "gem", "ll") - g("base_rag", "gem", "ll"), 4),
                 gem_charf1_all_minus_base_rag=round((g(k, "gem", "charf1_all") or 0) - (g("base_rag", "gem", "charf1_all") or 0), 4),
                 gem_charf1_first_minus_base_rag=round((g(k, "gem", "charf1") or 0) - (g("base_rag", "gem", "charf1") or 0), 4),
                 q_ll_minus_base_rag=round(g(k, "q", "ll") - g("base_rag", "q", "ll"), 4),
                 control=d([i for i, x in enumerate(X) if not x["trained"]]), by_type={t: d([i for i in tr if X[i]["type"] == t]) for t in T},
                 arm_without_rag_gem_ll=g(k[:-4], "gem", "ll") if k[:-4] in R else None, damage=R[k]["unrelated_text_loss"])
        if H is not None:
            C["split"] = {f"{st}|{'hit' if hv else 'miss'}": d([i for i in tr if H[i]["hit"] == hv and st in ("all", X[i]["set"])]) for st in ("all", "q", "gem") for hv in (True, False)}
            C["split_evid_gem"] = {("hit" if hv else "miss"): d([i for i in tr if X[i]["set"] == "gem" and H[i]["hit_evid"] == hv]) for hv in (True, False)}
        miss = (C.get("split") or {}).get("all|miss", {}).get("d")
        C["passed"] = bool(C["gem_ll_minus_base_rag"] >= 0.15 and C["gem_charf1_all_minus_base_rag"] >= 0.03 and miss is not None and miss >= 0.3)
        C["criterion_applies"] = k[:-4] in ("kd",) + SHORT_ARMS
        out[k[:-4]] = C; sp = C.get("split") or {}
        f = lambda z: f"{z['d']:+.3f}({z['n']})" if z and z.get("d") is not None else "-"
        lines.append(f"{k[:-4]:16s} {C['gem_ll']:7.3f} {C['gem_ll_minus_base_rag']:+6.3f} {C['gem_charf1_all_minus_base_rag']:+6.3f} {C['q_ll_minus_base_rag']:+6.3f} "
                     f"{C['control']['d'] if C['control']['d'] is not None else float('nan'):+6.3f} {f(sp.get('all|hit')):>13s} {f(sp.get('all|miss')):>13s}  "
                     + " ".join(f"{C['by_type'][t]['d']:+8.3f}" if C["by_type"][t]["d"] is not None else f"{'':8s}" for t in T)
                     + f"  {C['passed'] if C['criterion_applies'] else '(ref) ' + str(C['passed'])}")
    if H is not None:
        out["_rag_hit_rate_trained"] = {st: mean([float(h["hit"]) for h in H if h["trained"] and h["set"] == st]) for st in ("q", "gem")}
    return out, lines


# ---------------------------------------------------------------- v3: tree vs flat evaluation
TF_RULE = ("PRE-STATED (v3, written 2026-12-10 before any tree/flat result): fact score = per generated answer (greedy, 64 tok) on trained-org "
           "generation rows (gemini + the fixed 200 questions/), reference = the gemini `evidence` quote, else the gold answer (overview and "
           "questions/ rows have no evidence); fact_f1 = whole-answer char-F1 vs reference >= 0.4 (PRIMARY); fact_kw = >= 50% of the gold "
           "answer's content words (>= 2 chars) appear in the answer (contains-answer rule, reported with strict contain). Tree-structure "
           "helps iff, in condition b (oracle path, each arm's own format): kd_tree - kd_flat >= +4p fact_f1 on cross+overview pooled AND "
           "(org-cluster bootstrap 95% CI lower > 0 OR per-org win rate >= 75%) AND each of cross / overview point estimate >= 0 AND "
           "control-org gold LL (condition a) of kd_tree >= base - 0.10 nat/tok AND kd_tree fact_f1 (all trained gen rows) drops by >= 3p "
           "from b to d (sibling-swapped path: the path is actually used). Condition c (routed = arctic top-1) is reported with the same "
           "numbers as the practical setting; fact_kw is reported with the same rule as a second reading.")
TF_CONDS = ("a", "b", "c", "d")


def test_paths(a, rows, P):
    """per row: gold (b), routed (c) and sibling-swapped (d) location lists, each a list of (org, doc, sec)"""
    PI = path_info(P); G = gold_docs(); N = org_names(); sq = lambda s: nrm(s).replace(" ", "")
    by_doc = collections.defaultdict(list); by_org = collections.defaultdict(list)
    for p in P:
        d = p["doc"][:-3] if p["doc"].endswith(".md") else p["doc"]; by_doc[d].append(p); by_org[p["org"]].append(p)
    bg = lambda s: collections.Counter(s[i:i + 2] for i in range(len(s) - 1))
    top = retrieve(rows, P, a.rag_k); out = []
    for r, t in zip(rows, top):
        docs, ev = G.get((r["set"], r["org"], r["q"]), ([], "")); gold, sib = [], []; R = random.Random(f"sib|{r['q']}")
        for d in docs:
            ps = by_doc.get(d) or []
            if not ps:
                continue
            hit = [p for p in ps if ev and sq(ev)[:60] in sq(p["txt"])]
            if hit:
                g = hit[0]
            else:
                qb = bg(sq(r["q"] + r["a"])); g = max(ps, key=lambda p: sum((bg(sq(p["txt"])) & qb).values()))
            gold.append(PI[g["chunk"]])
            alt = [p for p in ps if PI[p["chunk"]] != PI[g["chunk"]]] or [p for p in by_org[r["org"]] if p["doc"] != g["doc"]]  # same doc, else same org
            sib.append(PI[R.choice(alt)["chunk"]])
        if not gold:  # overview (no document named): org-only path; sibling = another org of the same group (trained / control)
            gold = [(N[r["org"]], None, None)]
            sib = [(N[R.choice([o for o in (TRAIN if r["trained"] else CTRL) if o != r["org"]])], None, None)]
        out.append(dict(b=gold, c=[PI[P[t[0]]["chunk"]]], d=sib, c_correct=PI[P[t[0]]["chunk"]] in gold or (gold[0][1] is None and P[t[0]]["org"] == r["org"])))
    return out


def fact_scores(ans, r, ev):
    ref = ev or r["a"]; A = nrm(ans).replace(" ", "")
    kw = [w for w in nrm(r["a"]).split() if len(w) >= 2]
    return dict(fact_f1=float(f1(list(A), list(nrm(ref).replace(" ", ""))) >= 0.4), fact_kw=float(bool(kw) and sum(w in A for w in kw) / len(kw) >= 0.5), ref="evid" if ev else "gold")


def treeflat(a):
    from peft import PeftModel
    D = out_dir(a); TFD = os.path.join(D, "treeflat"); os.makedirs(TFD, exist_ok=True); lab = Lab(a); t0 = time.time()
    wait = [x for x in a.wait.split(",") if x]
    while wait:
        left = [w for w in wait if not os.path.exists(os.path.join(D, f"res_{w}.json")) and not os.path.exists(os.path.join(D, f"FAILED_{w}"))]
        if not left or time.time() - t0 > a.wait_hours * 3600:
            print(f"waiting done; still missing {left}" if left else "all awaited arms present", flush=True); break
        if time.time() - t0 < 1:
            print(f"waiting for {left} ...", flush=True)
        time.sleep(60)
    rows = eval_rows(a); P = passages(); TP = test_paths(a, rows, P); G = gold_docs(); gi = gen_subset(rows, 20 if a.smoke else 200)
    golds = [lab.ids(r["a"])[:64] for r in rows]
    json.dump([dict(q=r["q"], set=r["set"], org=r["org"], type=r["type"], **{k: [list(x) for x in tp[k]] for k in "bcd"}, c_correct=tp["c_correct"]) for r, tp in zip(rows, TP)],
              open(os.path.join(TFD, "paths.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"routed top-1 = gold location: {mean([float(t['c_correct']) for t in TP])}", flush=True)
    plan = [(m, c, f) for m in a.models.split(",") if m for c, f in
            ([("a", None)] + [(c, f) for f in (("tree", "flat") if m in ("base", "kd_short") else (m[3:],)) for c in "bcd"])]
    for name in dict.fromkeys(m for m, _, _ in plan):
        todo = [(c, f) for m, c, f in plan if m == name and (a.force or not os.path.exists(os.path.join(TFD, f"{name}__{c}{'_' + f if f else ''}.json")))]
        if not todo:
            continue
        if name == "base":
            m = lab.load()
        else:
            ld = os.path.join(D, f"lora_{name}")
            if not os.path.isdir(ld):
                print(f"skip {name}: {ld} missing", flush=True); continue
            m = PeftModel.from_pretrained(lab.load(), ld).merge_and_unload().eval()
        tot = n = 0
        with torch.no_grad():
            for t in unrelated()[:20 if a.smoke else 200]:
                x = torch.tensor([lab.ids(t)[:384]]).cuda(); tot += m(input_ids=x, labels=x).loss.item(); n += 1
        c0, _ = lab.prefix_cache(m, HEAD)
        for cond, fmt in todo:
            t1 = time.time()
            pr = [lab.suffix(r["q"]) if cond == "a" else lab.suffix_path(r["q"], fmt_path(tp[cond], fmt, r["q"])) for r, tp in zip(rows, TP)]
            LL = lab.loglik(m, c0, pr, golds, a.bs); gsel = sorted(gi)
            GEN = {i: lab.text(ids) for i, (ids, _, _) in zip(gsel, lab.ragged(m, c0, [pr[i] for i in gsel], max_new=64, bs=a.bs))}
            out = []
            for i, r in enumerate(rows):
                x = dict(r, ll=round(LL[i], 4))
                if i in GEN:
                    ev = G.get((r["set"], r["org"], r["q"]), ([], ""))[1] if r["set"] == "gem" else ""
                    x["gen"] = dict(ans=GEN[i], **{k: round(v, 3) for k, v in gen_scores(GEN[i], r["a"]).items()}, **fact_scores(GEN[i], r, ev))
                out.append(x)
            fn = os.path.join(TFD, f"{name}__{cond}{'_' + fmt if fmt else ''}.json")
            json.dump(dict(model=name, cond=cond, fmt=fmt, rows=out, unrelated_text_loss=round(tot / n, 4), prompt_tokens=mean([float(len(p)) for p in pr]),
                           summary=summarize(out), eval_s=round(time.time() - t1)), open(fn + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(fn + ".tmp", fn); print(f"{name} {cond} {fmt or ''}: {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
        del m, c0; torch.cuda.empty_cache()
    treeflat_report(a)


def boot_org(diff_by_org, B=10000, seed=0):
    """cluster bootstrap over organisations of the pooled row mean of a paired difference -> [lo, hi] (p.p.)"""
    orgs = sorted(diff_by_org); R = random.Random(seed); vals = []
    if not orgs:
        return None
    for _ in range(B):
        s = n = 0
        for o in (R.choice(orgs) for _ in orgs):
            s += sum(diff_by_org[o]); n += len(diff_by_org[o])
        vals.append(s / n)
    vals.sort(); return [round(100 * vals[int(0.025 * B)], 1), round(100 * vals[int(0.975 * B) - 1], 1)]


def treeflat_report(a):
    D = out_dir(a); TFD = os.path.join(D, "treeflat"); E = {}
    for f in sorted(glob.glob(os.path.join(TFD, "*__*.json"))):
        j = json.load(open(f, encoding="utf-8")); E[os.path.basename(f)[:-5]] = j
    if not E:
        return print("no tree/flat results yet")
    T3 = ("cross", "overview", "why"); lines = [TF_RULE, "",
                                               f"{'model__cond':22s} {'ptok':>5s} {'trLL':>7s} {'ctLL':>7s} {'gemLL':>7s} {'cF1al':>6s} {'tokF1':>6s} | fact_f1: {'all':>5s} " + " ".join(f"{t:>8s}" for t in T3)
                                               + f" {'cr+ov':>6s} | fact_kw: {'all':>5s} {'cr+ov':>6s} | {'damage':>6s}"]
    def fs(k, key, types=None):
        g = [r["gen"][key] for r in E[k]["rows"] if r["trained"] and "gen" in r and (types is None or r["type"] in types)]
        return mean(g), len(g)
    for k in E:
        rs = E[k]["rows"]; tr = mean([r["ll"] for r in rs if r["trained"]]); ct = mean([r["ll"] for r in rs if not r["trained"]]); s = E[k]["summary"]["gem|trained"]
        gg = s["gen"] or {}; f = lambda v: f"{100 * v:5.1f}" if v is not None else "    -"
        lines.append(f"{k:22s} {E[k]['prompt_tokens']:5.1f} {tr:7.3f} {ct if ct is not None else float('nan'):7.3f} {s['ll'] if s['ll'] is not None else float('nan'):7.3f} {f(gg.get('charf1_all')):>6s} {f(gg.get('tokf1')):>6s} | "
                     f"         {f(fs(k, 'fact_f1')[0])} " + " ".join(f"{f(fs(k, 'fact_f1', (t,))[0]):>8s}" for t in T3) + f" {f(fs(k, 'fact_f1', ('cross', 'overview'))[0]):>6s} | "
                     f"         {f(fs(k, 'fact_kw')[0])} {f(fs(k, 'fact_kw', ('cross', 'overview'))[0]):>6s} | {E[k]['unrelated_text_loss']:6.3f}")
    rep = dict(rule=TF_RULE, n_gen_trained={t: fs(next(iter(E)), "fact_f1", (t,))[1] for t in T3 + ("exact", "vague", "para", "keyword")}, conditions={})
    for k in E:
        rs = E[k]["rows"]
        rep["conditions"][k] = dict(ll_trained_by_type={t: mean([r["ll"] for r in rs if r["trained"] and r["type"] == t]) for t in sorted({r["type"] for r in rs})},
                                    ll_control=mean([r["ll"] for r in rs if not r["trained"]]), damage=E[k]["unrelated_text_loss"], prompt_tokens=E[k]["prompt_tokens"],
                                    fact={key: dict({t: fs(k, key, (t,))[0] for t in T3}, all=fs(k, key)[0], **{"cr+ov": fs(k, key, ("cross", "overview"))[0]})
                                          for key in ("fact_f1", "fact_kw", "contain")})

    def paired(A, B, key, types):
        if A not in E or B not in E:
            return None
        X, Y = E[A]["rows"], E[B]["rows"]; assert all(x["q"] == y["q"] for x, y in zip(X, Y)); by = collections.defaultdict(list)
        for x, y in zip(X, Y):
            if x["trained"] and "gen" in x and "gen" in y and (types is None or x["type"] in types):
                by[x["org"]].append(x["gen"][key] - y["gen"][key])
        allv = [v for L in by.values() for v in L]
        if not allv:
            return None
        po = {o: sum(L) / len(L) for o, L in by.items()}
        return dict(n=len(allv), orgs=len(by), diff_p=round(100 * sum(allv) / len(allv), 1), ci95=boot_org(by), org_wins=sum(v > 0 for v in po.values()),
                    org_ties=sum(v == 0 for v in po.values()), org_win_rate=round(sum(v > 0 for v in po.values()) / len(po), 3))
    C = rep["comparisons"] = {}
    for cond in ("a", "b", "c", "d"):
        sfx = lambda m: f"{m}__{cond}" + ("" if cond == "a" else "_" + m[3:])
        for key in ("fact_f1", "fact_kw"):
            C[f"tree-flat|{cond}|{key}"] = {t: paired(sfx("kd_tree"), sfx("kd_flat"), key, None if t == "all" else ((t,) if t != "cr+ov" else ("cross", "overview"))) for t in ("cr+ov", "cross", "overview", "why", "all")}
    for m, f_ in (("kd_tree", "tree"), ("kd_flat", "flat"), ("kd_short", "tree"), ("kd_short", "flat"), ("base", "tree"), ("base", "flat")):
        for key in ("fact_f1", "fact_kw"):
            C[f"sibling_drop(b-d)|{m}|{f_}|{key}"] = paired(f"{m}__b_{f_}", f"{m}__d_{f_}", key, None)
            C[f"oracle_gain(b-a)|{m}|{f_}|{key}"] = paired(f"{m}__b_{f_}", f"{m}__a", key, None)
    crit = {}
    for key in ("fact_f1", "fact_kw"):
        t = C.get(f"tree-flat|b|{key}", {}); s = C.get(f"sibling_drop(b-d)|kd_tree|tree|{key}")
        ctl = (rep["conditions"].get("kd_tree__a", {}).get("ll_control"), rep["conditions"].get("base__a", {}).get("ll_control"))
        if t.get("cr+ov") and s and None not in ctl:
            co = t["cr+ov"]
            crit[key] = dict(tree_minus_flat_crov=co["diff_p"], ci95=co["ci95"], org_win_rate=co["org_win_rate"], cross=(t.get("cross") or {}).get("diff_p"), overview=(t.get("overview") or {}).get("diff_p"),
                             control_ll_tree_minus_base=round(ctl[0] - ctl[1], 4), sibling_drop_tree=s["diff_p"],
                             passed=bool(co["diff_p"] >= 4 and (co["ci95"][0] > 0 or co["org_win_rate"] >= 0.75) and all((t.get(x) or {}).get("diff_p", -1) >= 0 for x in ("cross", "overview"))
                                         and ctl[0] - ctl[1] >= -0.10 and s["diff_p"] >= 3), primary=key == "fact_f1")
    rep["criterion"] = crit
    rf = os.path.join(D, "report.json")
    if os.path.exists(os.path.join(D, "res_kd.json")) and os.path.exists(os.path.join(D, "res_kd_short.json")):  # short-teacher effect (question only)
        g_ = lambda f, x: (json.load(open(os.path.join(D, f), encoding="utf-8"))["summary"]["gem|trained"]["gen"] or {}).get(x)
        rep["short_teacher_effect_gem_trained"] = {x: dict(kd=g_("res_kd.json", x), kd_short=g_("res_kd_short.json", x)) for x in ("charf1", "charf1_all", "tokf1")}
    json.dump(rep, open(os.path.join(TFD, "report_treeflat.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    txt = "\n".join(lines) + "\n\n" + json.dumps({k: v for k, v in rep.items() if k not in ("rule", "conditions")}, ensure_ascii=False, indent=1) + "\n"
    open(os.path.join(TFD, "report_treeflat.txt"), "w", encoding="utf-8").write(txt); print(txt, flush=True)


# ---------------------------------------------------------------- v4: strong-teacher report
STRONG_RULE = ("PRE-STATED (v4, written 2026-12-10 before any strong-teacher result): kd_strong beats kd_short iff, on gemini trained-org "
               "questions of types cross+overview+why (generated rows pooled; question-only prompt, greedy 64 tok), kd_strong - kd_short >= +5p "
               "fact_f1 (v3 fact score: whole-answer char-F1 vs gemini evidence quote, else gold, >= 0.4) OR >= +0.05 whole-answer char-F1 "
               "(charf1_all), AND kd_strong's control-org gold LL (questions/ + gemini control rows pooled) >= base_none - 0.10 nat/tok. "
               "sft_strong (and kd_strong_mix) are reported with the same numbers; sft_strong's control-org damage is expected to be worse. "
               "Caveat fixed in advance: each trained org has exactly one strong teacher (Claude s000-s008, Codex s010-s018, Gemini s020-s028), "
               "so teacher is confounded with org; per-teacher-group numbers are descriptive only.")
STRONG_GROUPS = dict(claude=TRAIN[0:5], codex=TRAIN[5:10], gemini=TRAIN[10:15])
Q4_RULE = ("PRE-STATED (v5, written 2026-12-10 ~08:50 before any Qwen4 result): (1) teacher quality: Qwen4 answers to the given training "
           "questions (q4_given) reach char-F1 vs gold >= 0.60 (Claude 0.74 / Codex 0.65 / Gemini 0.64 / 0.8B concise teacher 0.36). "
           "(2) self-study works iff kd_selfstudy fact_f1 on ALL gemini trained-org generated rows >= kd_q4 - 2p, AND kd_selfstudy fact_f1 on "
           "cross+overview+why >= kd_short + 5p, AND kd_selfstudy control-org gold LL >= base_none - 0.10 nat/tok. (3) verification matters "
           "(if run): kd_selfstudy vs kd_selfstudy_unv (same item count per org), descriptive. Caveats fixed in advance: Qwen4's tokenizer "
           "differs from the 0.8B's, so only Qwen4's TEXT is used (soft targets = 0.8B base with docs, teacher-forced); the self-study question "
           "mix (fact/why/cross/overview) differs from the test types (exact/keyword/vague/para/why/cross/overview); self-study may have fewer "
           "items per org than the given set (same step budget = kd_short's).")


def strong_report(D, R):
    names = [k for k in ("base_none", "kd_short", "kd_short_sft", "sft", "kd_strong", "sft_strong", "kd_strong_mix") + Q4_ARMS if k in R]
    G = gold_docs(); T3 = ("cross", "overview", "why")
    base = R.get("base_none", {}).get("rows")
    for k in names:
        X = R[k]["rows"]
        if base is not None and (len(X) != len(base) or any(x["q"] != b["q"] for x, b in zip(X, base))):
            return dict(error=f"{k} rows not aligned with base_none"), [f"strong report: {k} rows not aligned with base_none"]
        for r in X:
            if "gen" in r and "fact_f1" not in r["gen"]:
                ev = G.get((r["set"], r["org"], r["q"]), ([], ""))[1] if r["set"] == "gem" else ""
                r["gen"].update(fact_scores(r["gen"]["ans"], r, ev))

    def sel(k, types=None, orgs=None, st="gem"):
        return [r for r in R[k]["rows"] if r["trained"] and r["set"] == st and "gen" in r and (types is None or r["type"] in types) and (orgs is None or r["org"] in orgs)]
    out = dict(rule=STRONG_RULE, models={}); f = lambda v: f"{100 * v:5.1f}" if v is not None else "    -"
    lines = [STRONG_RULE, "", f"{'model':14s} {'n3':>4s} {'fF1_3':>6s} {'cross':>6s} {'overv':>6s} {'why':>6s} {'cF1al3':>6s} {'fKW3':>6s} {'fF1all':>6s} {'gemLL':>7s} {'ctrlLL':>7s} {'dCtrl':>6s} {'damage':>6s}"
             + "".join(f" {t[:6]:>6s}" for t in STRONG_GROUPS)]
    ctrl = lambda k: mean([r["ll"] for r in R[k]["rows"] if not r["trained"]])
    for k in names:
        rs3 = sel(k, T3)
        M = out["models"][k] = dict(n_crovwhy=len(rs3), fact_f1_crovwhy=mean([r["gen"]["fact_f1"] for r in rs3]), fact_kw_crovwhy=mean([r["gen"]["fact_kw"] for r in rs3]),
                                    charf1_all_crovwhy=mean([r["gen"]["charf1_all"] for r in rs3]), fact_f1_by_type={t: mean([r["gen"]["fact_f1"] for r in sel(k, (t,))]) for t in T3},
                                    fact_f1_type_mean=mean([x for x in (mean([r["gen"]["fact_f1"] for r in sel(k, (t,))]) for t in T3) if x is not None]),
                                    fact_f1_all_gem=mean([r["gen"]["fact_f1"] for r in sel(k)]), fact_f1_q200=mean([r["gen"]["fact_f1"] for r in sel(k, st="q")]),
                                    gem_ll=R[k]["summary"]["gem|trained"]["ll"], control_ll=ctrl(k), control_ll_minus_base=round(ctrl(k) - ctrl("base_none"), 4) if "base_none" in R else None,
                                    damage=R[k]["unrelated_text_loss"],
                                    fact_f1_crovwhy_by_teacher_group={g: mean([r["gen"]["fact_f1"] for r in sel(k, T3, set(os_))]) for g, os_ in STRONG_GROUPS.items()})
        lines.append(f"{k:14s} {M['n_crovwhy']:4d} {f(M['fact_f1_crovwhy']):>6s} " + " ".join(f"{f(M['fact_f1_by_type'][t]):>6s}" for t in T3)
                     + f" {f(M['charf1_all_crovwhy']):>6s} {f(M['fact_kw_crovwhy']):>6s} {f(M['fact_f1_all_gem']):>6s} {M['gem_ll']:7.3f} {M['control_ll']:7.3f} "
                     + f"{M['control_ll_minus_base'] if M['control_ll_minus_base'] is not None else float('nan'):+6.3f} {M['damage']:6.3f}"
                     + "".join(f" {f(M['fact_f1_crovwhy_by_teacher_group'][g]):>6s}" for g in STRONG_GROUPS))

    def paired(A, B, key):
        if A not in R or B not in R:
            return None
        by = collections.defaultdict(list)
        for x, y in zip(R[A]["rows"], R[B]["rows"]):
            if x["trained"] and x["set"] == "gem" and x["type"] in T3 and "gen" in x and "gen" in y:
                by[x["org"]].append(x["gen"][key] - y["gen"][key])
        allv = [v for L in by.values() for v in L]
        if not allv:
            return None
        po = {o: sum(L) / len(L) for o, L in by.items()}
        return dict(n=len(allv), diff_p=round(100 * sum(allv) / len(allv), 1), ci95=boot_org(by), org_win_rate=round(sum(v > 0 for v in po.values()) / len(po), 3),
                    by_teacher_group={g: round(100 * mean([v for o in os_ for v in by.get(o, [])]), 1) if any(by.get(o) for o in os_) else None for g, os_ in STRONG_GROUPS.items()})
    out["comparisons"] = {f"{A}-{B}|{key}": paired(A, B, key) for A, B in (("kd_strong", "kd_short"), ("sft_strong", "kd_short"), ("kd_strong_mix", "kd_short"), ("kd_strong", "sft_strong"))
                          for key in ("fact_f1", "charf1_all", "fact_kw")}
    if {"kd_strong", "kd_short", "base_none"} <= set(R):
        A_, B_ = out["models"]["kd_strong"], out["models"]["kd_short"]
        dfact, dcf = 100 * (A_["fact_f1_crovwhy"] - B_["fact_f1_crovwhy"]), A_["charf1_all_crovwhy"] - B_["charf1_all_crovwhy"]
        out["criterion"] = dict(fact_f1_diff_p=round(dfact, 1), charf1_all_diff=round(dcf, 4), control_ll_minus_base=A_["control_ll_minus_base"],
                                passed=bool((dfact >= 5 or dcf >= 0.05) and A_["control_ll_minus_base"] >= -0.10),
                                sft_strong_control_ll_minus_base=(out["models"].get("sft_strong") or {}).get("control_ll_minus_base"),
                                sft_strong_damage=(out["models"].get("sft_strong") or {}).get("damage"))
    if any(k in R for k in Q4_ARMS):  # v5 section (absent -> v4 report unchanged)
        out["rule_q4"] = Q4_RULE; lines += ["", Q4_RULE]
        out["comparisons_q4"] = {f"{A}-{B}|{key}": paired(A, B, key) for A, B in (("kd_q4", "kd_short"), ("kd_selfstudy", "kd_short"), ("kd_selfstudy", "kd_q4"),
                                                                                 ("kd_q4", "kd_strong"), ("kd_selfstudy", "kd_selfstudy_unv")) for key in ("fact_f1", "charf1_all")}
        M_ = out["models"]; C5 = out["criterion_q4"] = {}
        qs = os.path.join(Q4_SRC["qwen4"], "_stats.json")
        if os.path.exists(qs):
            C5["teacher_q4_given_charf1_vs_gold"] = json.load(open(qs, encoding="utf-8")).get("charf1")
            C5["teacher_quality_passed"] = bool(C5["teacher_q4_given_charf1_vs_gold"] is not None and C5["teacher_q4_given_charf1_vs_gold"] >= 0.60)
        if {"kd_selfstudy", "kd_q4", "kd_short", "base_none"} <= set(M_):
            S_, Q_, K_ = M_["kd_selfstudy"], M_["kd_q4"], M_["kd_short"]
            d_all = 100 * (S_["fact_f1_all_gem"] - Q_["fact_f1_all_gem"]); d3 = 100 * (S_["fact_f1_crovwhy"] - K_["fact_f1_crovwhy"])
            C5.update(selfstudy_minus_q4_fact_all_gem_p=round(d_all, 1), selfstudy_minus_kdshort_fact_crovwhy_p=round(d3, 1),
                      selfstudy_control_ll_minus_base=S_["control_ll_minus_base"], kd_q4_control_ll_minus_base=Q_["control_ll_minus_base"],
                      selfstudy_works_passed=bool(d_all >= -2 and d3 >= 5 and S_["control_ll_minus_base"] >= -0.10))
        if {"kd_selfstudy", "kd_selfstudy_unv"} <= set(M_):
            C5["verified_minus_unverified_fact_all_gem_p"] = round(100 * (M_["kd_selfstudy"]["fact_f1_all_gem"] - M_["kd_selfstudy_unv"]["fact_f1_all_gem"]), 1)
            C5["verified_minus_unverified_fact_crovwhy_p"] = round(100 * (M_["kd_selfstudy"]["fact_f1_crovwhy"] - M_["kd_selfstudy_unv"]["fact_f1_crovwhy"]), 1)
        for s_ in Q4_SRC:
            tm_ = os.path.join(D, f"teacher_strong_{s_}", "meta.json")
            if os.path.exists(tm_):
                out[f"teacher_strong_{s_}_meta"] = {k: v for k, v in json.load(open(tm_)).items() if k != "orgs"}
        ss = os.path.join(os.path.dirname(Q4_SRC["selfstudy"]), "_stats.json")
        if os.path.exists(ss):
            out["selfstudy_stats"] = json.load(open(ss, encoding="utf-8"))
        lines += ["criterion_q4: " + json.dumps(C5, ensure_ascii=False)]
    tm = os.path.join(D, "teacher_strong", "meta.json")
    if os.path.exists(tm):
        out["teacher_strong_meta"] = {k: v for k, v in json.load(open(tm)).items() if k != "orgs"}
    sf = os.path.join(STRONG_DIR, "_stats.json")
    if os.path.exists(sf):
        out["strong_answer_stats"] = {t: {k: v for k, v in x.items() if k != "orgs"} for t, x in json.load(open(sf, encoding="utf-8")).items()}
    json.dump(out, open(os.path.join(D, "report_strong.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(D, "report_strong.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n\n" + json.dumps({k: v for k, v in out.items() if k not in ("rule", "models")}, ensure_ascii=False, indent=1) + "\n")
    return out, lines


# ---------------------------------------------------------------- report
HARD = ("why", "cross", "overview")


def report(a):
    D = out_dir(a); R = {}
    for f in sorted(glob.glob(os.path.join(D, "res_*.json"))):
        R[os.path.basename(f)[4:-5]] = json.load(open(f, encoding="utf-8"))
    if not R:
        return print("no results yet")
    S = {k: v["summary"] for k, v in R.items()}
    lines = [f"{'model':12s} {'set':12s} {'n':>4s} {'LL':>7s} {'nG':>4s} {'cont':>5s} {'tokF1':>5s} {'chrF1':>5s} {'cF1al':>5s}   damage   " + " ".join(f"{t:>8s}" for t in ("exact", "keyword", "vague", "para", "why", "cross", "overview"))]
    for k, s in S.items():
        for g, b in s.items():
            gm = b["gen"] or {}; f = lambda v: f"{v:5.3f}" if v is not None else "    -"
            lines.append(f"{k:12s} {g:12s} {b['n']:4d} {b['ll'] if b['ll'] is not None else float('nan'):7.3f} {b['n_gen']:4d} {f(gm.get('contain'))} {f(gm.get('tokf1'))} {f(gm.get('charf1'))} {f(gm.get('charf1_all'))}   {R[k]['unrelated_text_loss']:.3f}   "
                         + " ".join(f"{b['by_type'][t]['ll']:8.3f}" if t in b["by_type"] and b["by_type"][t]["ll"] is not None else f"{'':8s}" for t in ("exact", "keyword", "vague", "para", "why", "cross", "overview")))
    hard = lambda k: mean([r["ll"] for r in R[k]["rows"] if r["trained"] and r["type"] in HARD]) if k in R else None
    rep = dict(table=lines, models=list(R), unrelated_text_loss={k: v["unrelated_text_loss"] for k, v in R.items()}, hard_types_ll_trained={k: hard(k) for k in R})
    g = lambda k, st, x: S[k][f"{st}|trained"]["ll"] if x == "ll" else (S[k][f"{st}|trained"]["gen"] or {}).get(x)
    rep["rule"] = ("PRE-STATED: arm(kd) - sft >= +0.3 nats/token gold LL AND >= +5p char-F1 on gemini trained-org questions, damage(arm) <= damage(sft), "
                   "AND on why+cross+overview (trained orgs, questions/ + gemini pooled) arm closes >= 30% of the base none->full gap. char-F1 = whole-answer "
                   "char F1 (charf1_all; fixed before any result because the teacher's answers often open with a preamble line); first-line char F1 (mem_state) reported too")
    rep["criterion"] = {}
    for arm in ("kd", "both", "kdgen") + SHORT_ARMS:
        if not ({arm, "sft", "base_none", "base_full"} <= set(R)):
            continue
        dll, dcf, dcf1 = g(arm, "gem", "ll") - g("sft", "gem", "ll"), g(arm, "gem", "charf1_all") - g("sft", "gem", "charf1_all"), g(arm, "gem", "charf1") - g("sft", "gem", "charf1")
        clo = (hard(arm) - hard("base_none")) / (hard("base_full") - hard("base_none")) if hard("base_full") != hard("base_none") else None
        po = collections.defaultdict(lambda: [0, 0])
        for x, y in zip(R[arm]["rows"], R["sft"]["rows"]):
            if x["set"] == "gem" and x["trained"]:
                po[x["org"]][0] += x["ll"]; po[x["org"]][1] += y["ll"]
        C = rep["criterion"][arm] = dict(
            gem_ll_minus_sft=round(dll, 4), gem_charf1_all_minus_sft=round(dcf, 4), gem_charf1_firstline_minus_sft=round(dcf1, 4),
            damage=R[arm]["unrelated_text_loss"], damage_sft=R["sft"]["unrelated_text_loss"], hard_gap_closed=round(clo, 4) if clo is not None else None,
            hard_gap_closed_sft=round((hard("sft") - hard("base_none")) / (hard("base_full") - hard("base_none")), 4) if clo is not None else None,
            orgs_arm_gt_sft_gem_ll=f"{sum(v[0] > v[1] for v in po.values())}/{len(po)}",
            control_ll_shift_q=round(S[arm]["q|control"]["ll"] - S["base_none"]["q|control"]["ll"], 4) if S[arm]["q|control"]["ll"] is not None else None,
            passed=bool(dll >= 0.3 and dcf >= 0.05 and R[arm]["unrelated_text_loss"] <= R["sft"]["unrelated_text_loss"] and clo is not None and clo >= 0.30))
        if "base_rag" in R:
            C["gap_to_rag"] = dict(gem_ll=round(g(arm, "gem", "ll") - g("base_rag", "gem", "ll"), 4), gem_charf1_all=round(g(arm, "gem", "charf1_all") - g("base_rag", "gem", "charf1_all"), 4),
                                   q_ll=round(g(arm, "q", "ll") - g("base_rag", "q", "ll"), 4))
    rag_lines = []
    if any(k.endswith("_rag") and k != "base_rag" for k in R) or os.path.isdir(os.path.join(D, "teacher_short")):  # v2 sections (absent -> old report unchanged)
        rep["rule_rag"] = RAG_RULE; rep["rag_memory"], rag_lines = rag_section(D, R, g)
        rep["teachers_vs_gold_on_train"] = {t: {k: v for k, v in json.load(open(os.path.join(D, t, "meta.json"))).items() if k in ("teacher_vs_gold_on_train", "stopped", "mean_answer_tokens", "preamble_rate", "markdown_rate")}
                                            for t in ("teacher", "teacher_short") if os.path.exists(os.path.join(D, t, "meta.json"))}
        lines = lines + [""] + rag_lines
    if any(k in R for k in STRONG_ARMS + Q4_ARMS):  # v4 section (absent -> old report unchanged); v5 arms share it
        rep["strong"], st_lines = strong_report(D, R); lines = lines + [""] + st_lines
    json.dump(rep, open(os.path.join(D, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(D, "report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n\n" + json.dumps({k: v for k, v in rep.items() if k != "table"}, ensure_ascii=False, indent=1) + "\n")
    print("\n".join(lines)); print(json.dumps(rep.get("criterion"), ensure_ascii=False, indent=1), flush=True)


# ---------------------------------------------------------------- selfcheck
@torch.no_grad()
def selfcheck(a):
    """ragged generation on top of a document prefix must equal a plain forward over prefix + suffix + generated tokens"""
    lab = Lab(a); m = lab.load(); o = TRAIN[0]; qs = train_qs([o])[:4]; txt = HEAD + "\n\n".join(docs_of(o))
    c, n = lab.prefix_cache(m, txt); G = lab.ragged(m, c, [lab.suffix(r["q"]) for r in qs], max_new=24, topk=a.k, bs=4); p = lab.ids(lab.pre + txt)
    for r, (ids, ti, tl) in zip(qs, G):
        sx = lab.suffix(r["q"]); x = torch.tensor([p + sx + ids]).cuda()
        lp = m.lm_head(m.model(input_ids=x).last_hidden_state[0, len(p) + len(sx) - 1:-1]).float().log_softmax(-1)
        plain = lp.gather(1, torch.tensor(ids).cuda()[:, None])[:, 0]; via = tl[:, 0].float().cuda()  # greedy token = top-1
        same = (lp.argmax(-1).cpu() == torch.tensor(ids)).float().mean().item()
        print(f"doc_tokens={n} n={len(ids)} max|lp diff|={(plain - via).abs().max().item():.3f} greedy agree={same:.2f} | {lab.text(ids)[:80]} | gold: {r['a'][:60]}", flush=True)
    print(f"peakGB={torch.cuda.max_memory_allocated() / 1e9:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teacher", "train", "base", "report", "selfcheck", "lorarag", "treeflat", "treeflat_report"])
    ap.add_argument("--arm", default="kd", choices=["sft", "kd", "both", "kdgen", *SHORT_ARMS, *PATH_ARMS, *STRONG_ARMS, *Q4_ARMS]); ap.add_argument("--out", default="~/eag_runs/mem/cdist")
    ap.add_argument("--strong", action="store_true", help="teacher: base-with-docs top-k along the strong teachers' answers -> OUT/teacher_strong/ (v4)")
    ap.add_argument("--strong-src", dest="strong_src", default="", choices=["", *Q4_SRC], help="teacher --strong: answer set (v5: qwen4 | selfstudy | selfstudy_unv) -> OUT/teacher_strong_<src>/")
    ap.add_argument("--models", default="base,kd_short,kd_tree,kd_flat", help="treeflat: models (base / LoRA arms) to evaluate (v3)")
    ap.add_argument("--short", action="store_true", help="teacher: concise 1-2 sentence prompt, cache in OUT/teacher_short/ (v2)")
    ap.add_argument("--arms", default="sft,kd,both,kdgen", help="lorarag: LoRA arms to evaluate with the RAG context")
    ap.add_argument("--wait", default="", help="lorarag: wait for res_<arm>.json of these arms first"); ap.add_argument("--wait-hours", dest="wait_hours", type=float, default=6)
    ap.add_argument("--force", action="store_true", help="lorarag: redo arms whose res_<arm>_rag.json exists")
    ap.add_argument("--k", type=int, default=64); ap.add_argument("--genq", type=int, default=10, help="questions the base model writes per passage (0 = none)")
    ap.add_argument("--r", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--epochs", type=float, default=10); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--anchor-w", dest="anchor_w", type=float, default=1.0)
    ap.add_argument("--modes", default="none,full,rag"); ap.add_argument("--rag-k", dest="rag_k", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--smoke-orgs", dest="smoke_orgs", type=int, default=1); ap.add_argument("--smoke-q", dest="smoke_q", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "teacher" and a.strong:  # v4
        return teacher_strong(a)
    if a.cmd == "train" and a.arm in SHORT_ARMS + PATH_ARMS + STRONG_ARMS + Q4_ARMS:  # v2/v3/v4 arms leave FAILED_<arm> on a crash so a waiting lorarag does not wait for hours
        fm = os.path.join(out_dir(a), f"FAILED_{a.arm}")
        if os.path.exists(fm):
            os.remove(fm)
        try:
            return train(a)
        except BaseException:
            open(fm, "w").write(time.strftime("%H:%M")); raise
    dict(teacher=teacher, train=train, base=base, report=report, selfcheck=selfcheck, lorarag=lorarag, treeflat=treeflat, treeflat_report=treeflat_report)[a.cmd](a)


if __name__ == "__main__":
    main()
