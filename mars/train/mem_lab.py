"""Internal-memory experiment M1: write the user's 44 documents INTO a 0.8B model and test it with NO text supplied.
Arms:
  rote : the source text itself (600-char chunks, plain language-model loss)
  qa   : anticipated question -> fact (the cards)
  elab : qa + the connections an understanding reader holds (why / reverse / implication / relation / context / vague phrasing)
  base : nothing written (lower bound)
Knobs for the 0.8B study (one changed at a time against qa --passes 10):
  --passes P   P passes over the arm's own pool (otherwise --epochs x the qa pool's label tokens, the M1 budget)
  --docs N     only N of the 44 documents (written and tested): is it the amount that breaks it?
  --asks K     question wordings per fact (default 3)
  --fmt route  the answer first names where it comes from: "[document > section] fact" (recall the place, then the detail)
  --replay K   every K-th step also trains on unrelated text (keep what the model already had)
  --r / --lr   adapter size / step size;  --full  all weights instead of an adapter (embeddings frozen)
Tests (closed book): sealed fact questions in three forms (string check), the understanding test (answers saved for the
graders + a key-phrase string check as a quick proxy), recall of the training questions themselves, loss on unrelated text.
  python mem_lab.py train --arm qa --passes 10 --tag qa_p10 --eval     |     python mem_lab.py eval --arm qa
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, contextlib, json, os, random, re, sys, time
pass  # MARS: code dirs are put on sys.path by _paths
from common import docs, chunks, norm, HERE
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel

W = _paths.xp("~/eag_runs/mem"); os.makedirs(W, exist_ok=True)
MODEL = _paths.xp(os.environ.get("EAG_MODEL", "~/models/hf/Qwen3.5-0.8B"))  # a larger model: EAG_MODEL=~/models/midm/mini-hf
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
P = "사용자 문서에 대해 기억하는 내용으로 답하세요.\n질문: {q}"
SYS = [{"role": "system", "content": os.environ["EAG_SYS"]}] if os.environ.get("EAG_SYS") else []  # replaces a long default system prompt
enc = lambda q: tok.apply_chat_template(SYS + [{"role": "user", "content": P.replace("{q}", q)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
# what this model's chat template puts after an assistant turn (the stop marker the answer must end with)
END = tok.apply_chat_template([{"role": "user", "content": "q"}, {"role": "assistant", "content": "@@"}], tokenize=False).split("@@")[-1].split("\n")[0] or tok.eos_token
ids_of = lambda s: tok(s, add_special_tokens=False)["input_ids"]
D = docs()
TITLE = {d: (re.search(r"^#\s+(.*)", t, re.M).group(1).strip() if re.search(r"^#\s+(.*)", t, re.M) else d) for d, t in D.items()}
strip_route = lambda s: s.split("]", 1)[1].strip() if s.lstrip().startswith("[") and "]" in s else s
unrelated = lambda: (lambda t: (random.Random(3).shuffle(t), t)[1])([json.loads(l)["text"][:900] for l in open(_paths.xp("~/eag_runs/lora_ext/teacher_extra.jsonl"), encoding="utf-8")])


def docset(a):
    return set(random.Random(7).sample(sorted(D), a.docs)) if a.docs else set(D)


def pools(a):
    """each pool item: (question, answer, doc) or, for rote, the text"""
    DS = docset(a)
    route = lambda d, head, s: f"[{TITLE[d]}{' > ' + head.split(' > ')[-1] if head else ''}] {s}" if a.fmt == "route" else s
    cards = [json.loads(l) for l in open(os.path.join(HERE, "store", "cards2.jsonl"), encoding="utf-8")]
    qa = [(q, route(c["doc"], c.get("head", ""), c["fact"]), c["doc"]) for c in cards if c["doc"] in DS for q in c.get("asks", [])[:a.asks] if isinstance(q, str) and len(q) > 3]
    rote = [f"[{TITLE[d]} / {c['head']}]\n{c['text']}" for d, t in D.items() if d in DS for c in chunks(t, d, 600)]
    el = []
    fn = os.path.join(W, "elab_all.jsonl")
    if os.path.exists(fn):
        for l in open(fn, encoding="utf-8"):
            j = json.loads(l)
            if j["doc"] in DS:
                el += [(x["q"], route(j["doc"], "", x["a"]), j["doc"]) for x in j["items"]]
    return dict(rote=rote, qa=qa, elab=qa + el)


def examples(arm, pool):
    """token ids and labels; rote = every token is a label, pairs = only the answer is"""
    out = []
    for x in pool:
        if arm == "rote":
            i = ids_of(x)[:512]; out.append((i, [-100] + i[1:]))  # the first token has nothing to be predicted from
        else:
            a = ids_of(enc(x[0])); b = ids_of(x[1] + END)[:200]
            out.append((a + b, [-100] * len(a) + b))
    return out


def train(a):
    PL = pools(a)
    data = examples(a.arm, PL[a.arm])
    per = sum(len(l) - l.count(-100) for _, l in data)
    # --passes: passes of the arm's own pool. Otherwise the M1 budget: --epochs passes of the qa pool's label tokens for every arm
    # (--own: of the arm's own pool)
    budget = int(a.passes * per) if a.passes else int(a.epochs * (per if a.own else sum(len(l) - l.count(-100) for _, l in examples("qa", PL["qa"]))))
    # this model needs about 0.15 GB per 100 tokens of batch with gradients: small batches, several per optimizer step
    BS, ACC = (4, 2) if a.arm == "rote" else (4, 8) if a.full else (16, 2)
    print(f"arm {a.arm}: pool {len(data)} examples, {per} label tokens per pass, budget {budget} label tokens = {budget / per:.2f} passes | {vars(a)}", flush=True)
    if a.full:  # all weights except the (tied) embeddings, float32 weights, bf16 arithmetic
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda()
        for n, p in model.named_parameters():
            p.requires_grad = not ("embed" in n or "lm_head" in n)
        core = model
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
        model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.r * 2, target_modules="all-linear", lora_dropout=0.0))
        core = model.base_model.model  # the causal LM under the PEFT wrapper (LoRA layers are injected in place)
    tr = [p for p in model.parameters() if p.requires_grad]
    print("trainable", sum(p.numel() for p in tr), "dtype", tr[0].dtype, flush=True)
    ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if a.full else contextlib.nullcontext
    opt = torch.optim.AdamW(tr, lr=a.lr, weight_decay=0.0)
    RP = [(i, [-100] + i[1:]) for i in (ids_of(t)[:384] for t in unrelated()[200:])] if a.replay else []  # [:200] is the damage test

    def loss_of(b):
        L = max(len(x) for x, _ in b)
        x = torch.tensor([[tok.pad_token_id] * (L - len(s)) + s for s, _ in b]).cuda()
        y = torch.tensor([[-100] * (L - len(s)) + l for s, l in b]).cuda()
        m = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s, _ in b]).cuda()
        with ctx():
            # vocabulary logits only at the label positions (all positions x full vocabulary filled a 16 GB GPU by itself)
            h = core.model(input_ids=x, attention_mask=m).last_hidden_state[:, :-1]
            t = y[:, 1:]; sel = t != -100
            return torch.nn.functional.cross_entropy(core.lm_head(h[sel]).float(), t[sel]), int(sel.sum())

    model.train(); seen = 0; step = 0; ep = 0; t0 = time.time()
    while seen < budget:
        random.Random(ep).shuffle(data); ep += 1
        for i in range(0, len(data) - BS + 1, BS):
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1, (step + 1) / 60) * max(0.05, 1 - seen / budget)
            loss, n = loss_of(data[i:i + BS])
            (loss / ACC).backward(); step += 1; seen += n
            if a.replay and step % a.replay == 0:
                k = step // a.replay
                lr_, _ = loss_of([RP[(k * 4 + j) % len(RP)] for j in range(4)]); (lr_ / ACC).backward()
            if step % ACC == 0:
                torch.nn.utils.clip_grad_norm_(tr, 1.0); opt.step(); opt.zero_grad()
            if step % 200 == 0 or step == 10:
                print(f"step {step} tokens {seen}/{budget} loss {loss.item():.3f} t={time.time() - t0:.0f}s peakGB {torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
            if seen >= budget:
                break
    if not a.full:
        model.save_pretrained(os.path.join(W, "lora_" + a.tag))
    print("saved", a.tag, f"{time.time() - t0:.0f}s", flush=True)
    a.train_s = round(time.time() - t0)
    return model


@torch.no_grad()
def evaluate(a, model=None):
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
        if a.arm != "base":
            model = PeftModel.from_pretrained(model, os.path.join(W, "lora_" + a.tag))
    model.eval(); res = dict(args={k: v for k, v in vars(a).items() if k != "cmd"}); flags = []
    DS = docset(a); src_doc = lambda r: next((s.split("#")[0] for s in r.get("sources", []) if s.split("#")[0] in D), None)

    def gen(qs):
        out = []
        for i in range(0, len(qs), 24):
            x = tok([enc(q) for q in qs[i:i + 24]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            stop = list({tok.eos_token_id, tok.convert_tokens_to_ids(END)} - {None, tok.unk_token_id})
            o = model.generate(**x, max_new_tokens=128 if a.fmt == "route" else 96, do_sample=False, eos_token_id=stop, pad_token_id=tok.pad_token_id)
            out += tok.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
        return out

    def ok(r, ans):
        n = norm(ans); acc = r.get("accept") or []
        return all(norm(m) in n or any(norm(v) in n for v in (acc[i] if i < len(acc) else [])) for i, m in enumerate(r["must_include"]))

    def placed(ans, d):  # route format: did the answer name the right document
        return d is not None and ans.lstrip().startswith("[") and norm(TITLE[d]) in norm(ans.split("]", 1)[0])

    for evn in ("eval.jsonl", "eval2.jsonl"):
        EV = [r for r in (json.loads(l) for l in open(os.path.join(HERE, "sealed", evn), encoding="utf-8")) if r["type"] in ("fact", "exact", "cross")]
        if a.docs:
            EV = [r for r in EV if src_doc(r) in DS]
        VAR = {}
        for l in open(os.path.join(HERE, "sealed", "qvar_" + evn), encoding="utf-8"):
            j = json.loads(l); VAR[j["id"]] = j
        for form in ("orig", "kw", "vague"):
            rs = [r for r in EV if form == "orig" or VAR.get(r["id"], {}).get(form)]
            ans = gen([r["question"] if form == "orig" else VAR[r["id"]][form] for r in rs])
            hit = [ok(r, strip_route(x)) for r, x in zip(rs, ans)]
            res[f"{evn}|{form}"] = round(sum(hit) / max(1, len(hit)) * 100, 1); res[f"{evn}|n"] = len(rs)
            if a.fmt == "route":
                res[f"{evn}|{form}|doc"] = round(sum(placed(x, src_doc(r)) for r, x in zip(rs, ans)) / max(1, len(rs)) * 100, 1)
            flags += [dict(set=evn, form=form, id=r["id"], ok=h) for r, h in zip(rs, hit)]
    uf = os.path.join(HERE, "sealed", "und_open.jsonl")
    if os.path.exists(uf):  # open-ended understanding test: answers are saved for the graders (mem_grade.py)
        U = [u for u in (json.loads(l) for l in open(uf, encoding="utf-8")) if u["doc"] in DS]
        ans = gen([u["q"] for u in U])
        with open(os.path.join(W, f"ans_{a.tag}.jsonl"), "w", encoding="utf-8") as f:
            for u, x in zip(U, ans):
                f.write(json.dumps(dict(id=u["id"], ans=strip_route(x)), ensure_ascii=False) + "\n")
        res["understanding_n"] = len(U)
        # quick proxy until the graders run: the key phrase appears in the answer
        res["und_key"] = round(sum(norm(u["key"]) in norm(strip_route(x)) for u, x in zip(U, ans)) / max(1, len(U)) * 100, 1)
        if a.fmt == "route":
            res["und_doc"] = round(sum(placed(x, u["doc"]) for u, x in zip(U, ans)) / max(1, len(U)) * 100, 1)
    # did it at least keep what it was taught: 300 of the training questions, asked exactly as trained
    a0 = argparse.Namespace(**{**vars(a), "fmt": "plain"})
    TQ = pools(a0)["qa"]; random.Random(5).shuffle(TQ); TQ = TQ[:300]
    ans = [norm(strip_route(x)) for x in gen([q for q, _, _ in TQ])]
    big = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}
    cov = [len(big(norm(f)) & big(x)) / max(1, len(big(norm(f)))) for (_, f, _), x in zip(TQ, ans)]
    nums = [(re.findall(r"\d+(?:\.\d+)?", f), x) for (_, f, _), x in zip(TQ, ans) if re.search(r"\d", f)]
    res["train_recall_text"] = round(sum(c >= 0.6 for c in cov) / len(cov) * 100, 1)   # 60% of the fact's character pairs are in the answer
    res["train_recall_nums"] = round(sum(all(n in x for n in ns) for ns, x in nums) / max(1, len(nums)) * 100, 1)  # every number of the fact is
    # damage check: loss on text the model was never given (synthetic work documents from the scale ladder)
    tot = n = 0
    for t in unrelated()[:200]:
        x = torch.tensor([ids_of(t)[:384]]).cuda()
        tot += model(input_ids=x, labels=x).loss.item(); n += 1
    res["unrelated_text_loss"] = round(tot / n, 4)
    print(a.tag, json.dumps(res, ensure_ascii=False))
    json.dump(res, open(os.path.join(W, f"res_{a.tag}.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(W, f"flags_{a.tag}.jsonl"), "w") as f:  # ids and right/wrong only
        for x in flags:
            f.write(json.dumps(x) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--arm", default="qa"); ap.add_argument("--tag", default="")
    ap.add_argument("--own", action="store_true"); ap.add_argument("--r", type=int, default=32); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--passes", type=float, default=0); ap.add_argument("--docs", type=int, default=0); ap.add_argument("--asks", type=int, default=3)
    ap.add_argument("--fmt", default="plain"); ap.add_argument("--replay", type=int, default=0); ap.add_argument("--full", action="store_true"); ap.add_argument("--eval", action="store_true")
    a = ap.parse_args(); a.tag = a.tag or a.arm
    if a.cmd == "train":
        m = train(a)
        if a.eval:
            with (torch.autocast("cuda", dtype=torch.bfloat16) if a.full else contextlib.nullcontext()):
                evaluate(a, m)
    else:
        evaluate(a)
