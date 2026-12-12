"""Experiment STATE phase 1: do the linear-attention (Gated DeltaNet) states left after READING an organisation's documents work
as memory, with no training at all?
Qwen3.5-0.8B has 24 layers: 18 linear-attention layers (fixed-size state: conv window [1, 6144, 4] + recurrent matrix
[1, 16, 128, 128] fp32) and 6 full-attention layers (KV grows with the text). Per organisation of synth/ (8 documents,
about 9k tokens) the prompt is split in two:
  prefix = "<|im_start|>user\n" + HEAD + the 8 documents          (run once, its cache kept)
  suffix = "\n\n질문: {q}\n" + ASK + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"   (+ the gold answer when scoring)
Conditions (cache the suffix starts from):
  none        : prefix without documents, full cache                     (lower bound)
  state0      : prefix without documents, attention KV dropped          (lower bound with the same "attention sees only the suffix" handicap)
  state       : this org's prefix, linear conv+recurrent states kept, all 6 attention layers' KV dropped (length 0)
  state_wrong : another org's prefix, same as state                     (control: does any read text help?)
  full        : this org's prefix, everything kept = documents in context (upper bound)
  full_wrong  : another org's prefix, everything kept                   (log-likelihood only)
With the attention KV dropped the suffix starts at position 0: RoPE only sees relative distances, and there are no cached keys,
so this is exact (no position mismatch); the linear layers have no positions.  Right padding is used when scoring (padding comes
after every scored token, so it can not leak into states), and generation runs one question at a time (left padding would push
padding tokens through the recurrent states).
Scores per question: mean log-prob of the gold answer tokens (teacher forced) and, for the first --gen questions per org, a
greedy answer (max 40 tokens) scored by containment of the gold, whitespace-token F1 and character F1 (no spaces).
Pre-stated criterion: recovery = (LL_state - LL_none) / (LL_full - LL_none) >= 0.30 AND LL_state > LL_state_wrong (also checked
per-org sign test), else the state decays too fast to serve as memory.
  python mem_state.py [--orgs 30] [--gen 20] [--bs 16] [--out ~/eag_runs/mem/state]
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, copy, glob, json, math, os, random, re, time
import torch

HERE = _paths.ROOT; SYN = os.path.join(HERE, "synth")
MODEL = _paths.xp("~/models/hf/Qwen3.5-0.8B")
HEAD = "아래는 우리 조직의 문서들입니다. 문서 내용을 바탕으로 질문에 답하세요.\n\n"
ASK = "문서에 근거해 짧게 답하세요."


def load_org(o):
    docs = [open(f, encoding="utf-8").read().strip() for f in sorted(glob.glob(os.path.join(SYN, "corpus", f"{o}_*.md")), key=lambda f: int(re.search(r"_(\d+)\.md$", f).group(1)))]
    qs = []
    for f in sorted(glob.glob(os.path.join(SYN, "questions", f"*_{o}.jsonl"))):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                j = json.loads(l)
                if str(j.get("a", "")).strip() and j.get("q", "").strip():
                    qs.append(dict(q=j["q"].strip(), a=str(j["a"]).strip(), type=j.get("type", "?"), doc=j.get("doc"), author=j.get("author", "?")))
    return docs, qs


nrm = lambda s: re.sub(r"[\s\.,!?\"'“”‘’·:;()\[\]~\-]+", " ", s).strip().lower()


def f1(p, g):
    c = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 0.0 if c == 0 else 2 * c / (len(p) + len(g))


def gen_scores(ans, gold):
    a, g = nrm(ans.split("\n")[0] if ans.strip() else ans), nrm(gold)
    return dict(contain=float(g.replace(" ", "") in nrm(ans).replace(" ", "")), tokf1=f1(a.split(), g.split()), charf1=f1(list(a.replace(" ", "")), list(g.replace(" ", ""))))


class Lab:
    def __init__(s, a):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from transformers.cache_utils import LinearAttentionCacheLayerMixin, DynamicLayer
        s.LIN, s.DYN = LinearAttentionCacheLayerMixin, DynamicLayer
        s.tok = AutoTokenizer.from_pretrained(MODEL)
        s.m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
        t = s.tok.apply_chat_template([{"role": "user", "content": "\x00SPLIT\x00"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        s.pre, s.post = t.split("\x00SPLIT\x00")  # '<|im_start|>user\n' | '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        s.ids = lambda x: s.tok(x, add_special_tokens=False)["input_ids"]
        s.stop = {s.tok.eos_token_id, s.tok.convert_tokens_to_ids("<|im_end|>")}
        s.a = a

    @torch.no_grad()
    def prefix_cache(s, docs):
        """the cache after reading pre + HEAD + documents (one forward, batch 1)"""
        x = torch.tensor([s.ids(s.pre + HEAD + "\n\n".join(docs))]).cuda()
        o = s.m.model(input_ids=x, use_cache=True)
        return o.cache, x.shape[1]

    def view(s, c, B, mode):
        """a fresh copy of cache c for a batch of B: mode full = all kept, state = attention KV dropped (linear states kept)"""
        n = copy.deepcopy(c)
        for L in n.layers:
            if isinstance(L, s.LIN):
                for i in L.conv_states:
                    if L.conv_states[i] is not None:
                        L.conv_states[i] = L.conv_states[i].repeat(B, *[1] * (L.conv_states[i].dim() - 1)).contiguous()
                    if L.recurrent_states[i] is not None:
                        L.recurrent_states[i] = L.recurrent_states[i].repeat(B, *[1] * (L.recurrent_states[i].dim() - 1)).contiguous()
            elif isinstance(L, s.DYN):
                if mode == "state":
                    L.keys = L.values = None; L.is_initialized = False  # = DynamicLayer.reset(): length 0, lazily re-created by the suffix
                else:
                    L.keys = L.keys.repeat(B, 1, 1, 1); L.values = L.values.repeat(B, 1, 1, 1)
            else:
                raise RuntimeError(f"unexpected cache layer {type(L).__name__}")
        return n

    @torch.no_grad()
    def loglik(s, c, mode, qs):
        """mean log-prob (nats) of the gold answer tokens per question, teacher forced, suffix + answer run on top of cache c"""
        out = []
        for i in range(0, len(qs), s.a.bs):
            b = qs[i:i + s.a.bs]; rows = []
            for r in b:
                q = s.ids("\n\n질문: " + r["q"] + "\n" + ASK + s.post); ans = s.ids(r["a"])[:64]
                rows.append((q + ans, len(q), len(ans)))
            T = max(len(x) for x, _, _ in rows)
            x = torch.tensor([x + [s.tok.pad_token_id] * (T - len(x)) for x, _, _ in rows]).cuda()  # right padding: never before a scored token
            h = s.m.model(input_ids=x, cache=s.view(c, len(b), mode), use_cache=True).last_hidden_state
            for j, (seq, nq, na) in enumerate(rows):
                lg = s.m.lm_head(h[j, nq - 1:nq - 1 + na]).float().log_softmax(-1)
                out.append(lg.gather(1, x[j, nq:nq + na, None]).mean().item())
        return out

    @torch.no_grad()
    def generate(s, c, mode, q, max_new=40):
        cc = s.view(c, 1, mode)
        x = torch.tensor([s.ids("\n\n질문: " + q + "\n" + ASK + s.post)]).cuda(); out = []
        for _ in range(max_new):
            h = s.m.model(input_ids=x, cache=cc, use_cache=True).last_hidden_state[:, -1]
            t = int(s.m.lm_head(h).argmax(-1))
            if t in s.stop:
                break
            out.append(t); x = torch.tensor([[t]]).cuda()
        return s.tok.decode(out, skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orgs", type=int, default=30); ap.add_argument("--gen", type=int, default=20, help="greedy answers per org (first N questions, all types mixed)")
    ap.add_argument("--qmax", type=int, default=0, help="cap questions per org for scoring (0 = all)"); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default="~/eag_runs/mem/state"); ap.add_argument("--tag", default="p1"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selfcheck", action="store_true", help="check cache continuation against one plain forward, then stop")
    a = ap.parse_args(); a.out = _paths.xp(a.out); os.makedirs(a.out, exist_ok=True)
    orgs = sorted({os.path.basename(f)[:4] for f in glob.glob(os.path.join(SYN, "corpus", "s*_*.md"))})[:a.orgs]
    allorgs = sorted({os.path.basename(f)[:4] for f in glob.glob(os.path.join(SYN, "corpus", "s*_*.md"))})
    wrong = {o: allorgs[(allorgs.index(o) + 7) % len(allorgs)] for o in orgs}  # a fixed different org (offset 7)
    lab = Lab(a); t0 = time.time()
    if a.selfcheck:  # cache continuation (batched, right padded) must equal one plain forward over prefix + suffix + answer
        docs, qs = load_org(orgs[0]); qs = qs[:3]; c, n = lab.prefix_cache(docs)
        via = lab.loglik(c, "full", qs); plain = []
        with torch.no_grad():
            for r in qs:
                p = lab.ids(lab.pre + HEAD + "\n\n".join(docs)); q = lab.ids("\n\n질문: " + r["q"] + "\n" + ASK + lab.post); an = lab.ids(r["a"])[:64]
                x = torch.tensor([p + q + an]).cuda(); lg = lab.m.lm_head(lab.m.model(input_ids=x).last_hidden_state[0, len(p) + len(q) - 1:-1]).float().log_softmax(-1)
                plain.append(lg.gather(1, x[0, len(p) + len(q):, None]).mean().item())
        st = lab.loglik(c, "state", qs); nc, _ = lab.prefix_cache([]); no = lab.loglik(nc, "full", qs)
        print("selfcheck via-cache", [round(v, 3) for v in via], "plain", [round(v, 3) for v in plain], "state", [round(v, 3) for v in st], "none", [round(v, 3) for v in no])
        print("gen full:", lab.generate(c, "full", qs[0]["q"]), "| state:", lab.generate(c, "state", qs[0]["q"]), "| gold:", qs[0]["a"])
        return
    none_c, _ = lab.prefix_cache([]); rows = []; per_org = {}
    fo = open(os.path.join(a.out, f"rows_{a.tag}.jsonl"), "w", encoding="utf-8")
    for o in orgs:
        docs, qs = load_org(o)
        if a.qmax:
            qs = qs[:a.qmax]
        R = random.Random(f"{a.seed}|{o}"); gi = set(R.sample(range(len(qs)), min(a.gen, len(qs))))
        c, n = lab.prefix_cache(docs); cw, nw = lab.prefix_cache(load_org(wrong[o])[0])
        conds = dict(none=(none_c, "full"), state0=(none_c, "state"), state=(c, "state"), state_wrong=(cw, "state"), full=(c, "full"), full_wrong=(cw, "full"))
        ll = {k: lab.loglik(cc, md, qs) for k, (cc, md) in conds.items()}
        for i, r in enumerate(qs):
            row = dict(org=o, wrong=wrong[o], doc_tokens=n, **r, ll={k: round(v[i], 4) for k, v in ll.items()})
            if i in gi:
                row["gen"] = {}
                for k in ("none", "state0", "state", "state_wrong", "full"):
                    g = lab.generate(*conds[k], r["q"]); row["gen"][k] = dict(ans=g, **gen_scores(g, r["a"]))
            rows.append(row); fo.write(json.dumps(row, ensure_ascii=False) + "\n")
        fo.flush()
        m = {k: sum(v) / len(v) for k, v in ll.items()}; gap = m["full"] - m["none"]
        per_org[o] = dict(n=len(qs), doc_tokens=n, ll=m, recovery=(m["state"] - m["none"]) / gap if gap > 0 else None)
        print(f"{o} tok={n} n={len(qs)} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()) + f" rec={per_org[o]['recovery']} t={time.time() - t0:.0f}s"
              f" mem={torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
        del c, cw; torch.cuda.empty_cache()
    res = summarize(rows, per_org); res.update(args=vars(a), seconds=round(time.time() - t0))
    json.dump(res, open(os.path.join(a.out, f"res_{a.tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_org"}, ensure_ascii=False, indent=1))


def summarize(rows, per_org):
    C = ["none", "state0", "state", "state_wrong", "full", "full_wrong"]
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None

    def block(rs):
        ll = {k: mean([r["ll"][k] for r in rs]) for k in C}; gap = ll["full"] - ll["none"]
        g = [r for r in rs if "gen" in r]
        gen = {k: {m: mean([r["gen"][k][m] for r in g]) for m in ("contain", "tokf1", "charf1")} for k in ("none", "state0", "state", "state_wrong", "full")} if g else None
        return dict(n=len(rs), n_gen=len(g), ll=ll, recovery=round((ll["state"] - ll["none"]) / gap, 4) if gap > 0 else None,
                    recovery_vs_state0=round((ll["state"] - ll["state0"]) / (ll["full"] - ll["state0"]), 4) if ll["full"] > ll["state0"] else None,
                    state_minus_wrong=round(ll["state"] - ll["state_wrong"], 4), q_state_gt_wrong=mean([float(r["ll"]["state"] > r["ll"]["state_wrong"]) for r in rs]), gen=gen)

    res = dict(all=block(rows), by_type={t: block([r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})})
    orgs_better = sum(v["ll"]["state"] > v["ll"]["state_wrong"] for v in per_org.values())
    res["orgs_state_gt_wrong"] = f"{orgs_better}/{len(per_org)}"
    A = res["all"]; res["criterion"] = dict(rule="recovery >= 0.30 and LL_state > LL_state_wrong (mean) and in most orgs",
                                            recovery=A["recovery"], state_minus_wrong=A["state_minus_wrong"],
                                            passed=bool(A["recovery"] is not None and A["recovery"] >= 0.30 and A["state_minus_wrong"] > 0 and orgs_better > len(per_org) / 2))
    res["per_org"] = per_org
    return res


if __name__ == "__main__":
    main()
