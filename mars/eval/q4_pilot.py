"""P3 pilot (memwork/strategy/s2s3_plan.md): Qwen4-35B-A3B NF4 (q4_lora loader), trained orgs s000/s010/s020, controls
s001/s011/s021.  One process, one model load:
  retrieval (arctic top-3 over all 578 synth passages, = mem_cdist.retrieve, before the 35B is loaded)
  B0 none (question only) | B1 docs (the org's 8 documents) | B2 rag (top-3 passages)
  L1 = LoRA on the verified self-study items of the 3 trained orgs -> L1 none, L1+RAG
  L2 = LoRA on the unverified items (same count per org, same steps) -> L2 none
Evaluation rows = mem_cdist.test_qs of the 6 orgs (synth/questions + questions_gemini, type none dropped); every row is generated
(greedy, 64 tokens, batched ragged decoding) and scored with mem_cdist.gen_scores + fact_scores (v3); gold log-prob per row;
unrelated-text loss on mem_cdist.unrelated()[:200] (384 tokens).  Results -> ~/eag_runs/q4lora/pilot/res_<arm>.json, report.
  python q4_pilot.py run [--arms B0,B1,B2,L1,L2] [--wait-hours 3] [--smoke]   |   python q4_pilot.py report
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, json, math, os, random, sys, time

import torch

HERE = _paths.ROOT
import q4_lora as Q
import mem_cdist as MC

TRAINED = ["s000", "s010", "s020"]; CONTROL = ["s001", "s011", "s021"]
SS = os.path.join(HERE, "memwork", "selfstudy_qwen4"); OUT = _paths.xp("~/eag_runs/q4lora/pilot")
HARD = ("why", "cross", "overview")
P3_RULE = ("PRE-STATED (P3 pilot, written 2026-12-10 09:50 before any 35B LoRA result): fact score = mem_cdist v3 fact_f1 (whole-answer "
           "char-F1 vs the gemini evidence quote, else the gold answer, >= 0.4) on greedy 64-token answers, every evaluation row of the 6 pilot "
           "orgs. HARD = types why+cross+overview of the trained orgs (s000,s010,s020), questions/ + gemini rows pooled. PASS iff "
           "(1) recovery (L1 - B0) / (B1 - B0) on HARD >= 0.50, with B1 - B0 >= 5p (else the gap is too small: inconclusive); "
           "(2) control orgs (s001,s011,s021), all types: L1 fact_f1 >= B0 - 1p AND control gold LL >= B0 - 0.10 nat/tok; "
           "(3) general text: unrelated-text loss (200 texts x 384 tok) L1 <= B0 x 1.01. "
           "Descriptive only: L2 (unverified, same item count and steps) vs L1, L1+RAG vs B2, per-org values, fact_kw. 3 orgs: no CI claims.")


def rows_pilot(smoke=False):
    rows = MC.test_qs(TRAINED + CONTROL); G = MC.gold_docs()
    for r in rows:
        r["ev"] = G.get((r["set"], r["org"], r["q"]), ([], ""))[1] if r["set"] == "gem" else ""
    if smoke:
        rows = [r for i, r in enumerate(rows) if i % 12 == 0]
    return rows


def wait_pilot(hours):
    fn = os.path.join(SS, "_pilot_done.json"); t0 = time.time()
    while not os.path.exists(fn):
        if time.time() - t0 > hours * 3600:
            sys.exit("pilot self-study data never arrived")
        if time.time() - t0 < 1:
            Q.log("waiting for", fn)
        time.sleep(60)
    return json.load(open(fn, encoding="utf-8"))


def org_test_questions(o):
    """every test question of org o (synth/questions + questions_gemini, all types incl. none), normalized, no spaces"""
    qs = set()
    for sub in ("questions", "questions_gemini"):
        for j in MC.jl(os.path.join(MC.SYN, sub, f"*_{o}.jsonl")):
            if j.get("q", "").strip():
                qs.add(MC.nrm(j["q"].strip()).replace(" ", ""))
    return qs


def near_test(q, tq, thr=0.8):
    """normalized exact match or char-F1 >= thr against any same-org test question (12-10 P4 leak filter)"""
    c = MC.nrm(q).replace(" ", "")
    return c in tq or any(MC.f1(list(c), list(t)) >= thr for t in tq)


def items_for(P, kind, tok, smoke=False, orgs=None):
    tq = {MC.nrm(r["q"]) for r in MC.test_qs(MC.ORGS)}; out, st = [], collections.Counter()
    for o in orgs or TRAINED:
        fn = P[kind].get(o)
        if not fn or not os.path.exists(fn):
            sys.exit(f"missing {kind} self-study file for {o}")
        tqo = org_test_questions(o)
        for l in open(fn, encoding="utf-8"):
            if not l.strip():
                continue
            j = json.loads(l); st[o] += 1
            if MC.nrm(j["q"]) in tq or str(j["a"]).strip().startswith(MC.STRONG_NONE):
                st["dropped"] += 1; continue
            if near_test(j["q"], tqo):
                st["dropped_near_test"] += 1; continue
            y = tok.ids(str(j["a"]).strip())
            out.append(dict(org=o, q=j["q"], t=j.get("t"), p=tok.prompt(j["q"]), y=y[:Q.MAXA] + ([tok.endid] if len(y) < Q.MAXA else [])))
    if smoke:
        out = out[:24]
    return out, dict(st)


@torch.no_grad()
def unrelated_loss(core, tok, d0, n):
    tot = k = 0
    for t in MC.unrelated()[:n]:
        ids = tok.ids(t)[:384]; h = core.model(input_ids=torch.tensor([ids], device=d0)).last_hidden_state[0]
        y = torch.tensor(ids[1:], device=h.device); s = 0.0
        for i in range(0, len(ids) - 1, 128):
            s += torch.nn.functional.cross_entropy(core.lm_head(h[i:min(i + 128, len(ids) - 1)]).float(), y[i:i + 128], reduction="sum").item()
        tot += s / (len(ids) - 1); k += 1
    return round(tot / k, 4)


def evaluate(core, tok, d0, rows, mode, R, a):
    """mode none | docs | rag -> rows with ll + gen"""
    t0 = time.time(); golds = [tok.ids(r["a"])[:64] for r in rows]; LL = [None] * len(rows); GEN = [None] * len(rows)
    groups = []
    if mode == "none":
        pre, _ = tok.prefix_suffix("", None); groups.append((pre, list(range(len(rows))), None))
    elif mode == "docs":
        for o in sorted({r["org"] for r in rows}):
            pre, _ = tok.prefix_suffix("", Q.docs_of(o)); groups.append((pre, [i for i, r in enumerate(rows) if r["org"] == o], None))
    else:
        P = R["P"]; groups.append((None, list(range(len(rows))), [tok.ids(tok.pre + Q.HEAD + "\n\n".join(P[j]["txt"] for j in R["top"][i])) for i in range(len(rows))]))
    for pre, idx, full in groups:
        sfx = [tok.prefix_suffix(rows[i]["q"])[1] for i in idx]
        if full is None:
            c, _ = Q.prefill(core, pre, d0); prompts = sfx
        else:
            c = None; prompts = [full[i] + s for i, s in zip(idx, sfx)]
        bsg = a.bs_docs if mode != "none" else a.bs
        if full is not None:  # rag: no shared prefix, every row carries its passages -> cap tokens per forward (~4k)
            bsg = max(1, min(bsg, a.rag_tok_budget // max(len(p) for p in prompts)))
            Q.log(f"rag: max prompt {max(len(p) for p in prompts)} tok, mean {sum(map(len, prompts)) / len(prompts):.0f} -> bs {bsg}")
        for i, v in zip(idx, Q.loglik(core, tok, d0, c, prompts, [golds[i] for i in idx], bs=max(1, bsg // 2))):
            LL[i] = v
        for i, g in zip(idx, Q.ragged(core, tok, d0, c, prompts, max_new=64, bs=bsg)):
            GEN[i] = tok.text(g)
        del c; torch.cuda.empty_cache()
    out = []
    for r, ll, ans in zip(rows, LL, GEN):
        x = {k: r[k] for k in ("set", "org", "type", "q", "a", "trained")}; x["ll"] = round(ll, 4)
        x["gen"] = dict(ans=ans, **{k: round(v, 3) for k, v in MC.gen_scores(ans, r["a"]).items()}, **MC.fact_scores(ans, r, r["ev"]))
        out.append(x)
    Q.log(f"eval {mode}: {len(rows)} rows {time.time() - t0:.0f}s peak {Q.gpu_peaks()}")
    return out


def save(arm, rows, extra):
    os.makedirs(OUT, exist_ok=True); fn = os.path.join(OUT, f"res_{arm}.json")
    json.dump(dict(arm=arm, rows=rows, **extra), open(fn + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(fn + ".tmp", fn)
    s = summary(rows); Q.log(f"saved {arm}: HARD fact_f1 {s['hard']} | all trained {s['trained']} | control {s['control']} | ctrl LL {s['ctrl_ll']}")


def train_lora(model, tok, devs, items, n_steps, a, tag):
    pm, core = Q.attach_lora(model, a.r, 2 * a.r, "attn_shared")
    A = argparse.Namespace(lr=a.lr, anchor_n=4, anchor_len=128, anchor_w=1.0)
    tr = Q.Trainer(A, pm, core, tok, devs); rr = random.Random("anchor|0"); order, ep = [], 0; pm.train(); t0 = time.time(); hist = []
    for step in range(n_steps):
        if len(order) < a.bs_train:
            nx = list(range(len(items))); random.Random(f"0|{ep}").shuffle(nx); order += nx; ep += 1
        b = [items[i] for i in order[:a.bs_train]]; order = order[a.bs_train:]
        lr = a.lr * min(1, (step + 1) / max(1, int(0.1 * n_steps))) * max(0.05, 1 - step / n_steps)
        loss, an, _ = tr.step(b, lr, rr, step % 5 == 4, a.mb); hist.append((round(loss, 4), an and round(an, 4)))
        if (step + 1) % 20 == 0 or step == n_steps - 1:
            Q.log(f"{tag} step {step + 1}/{n_steps} loss {sum(h[0] for h in hist[-20:]) / len(hist[-20:]):.4f} t={time.time() - t0:.0f}s peak {Q.gpu_peaks()}")
    pm.save_pretrained(os.path.join(OUT, f"lora_{tag}")); pm.eval(); core.gradient_checkpointing_disable()
    return pm, core, dict(train_s=round(time.time() - t0), steps=n_steps, items=len(items), first_loss=hist[0][0], last_loss=sum(h[0] for h in hist[-20:]) / len(hist[-20:]))


def run(a):
    arms = a.arms.split(","); os.makedirs(OUT, exist_ok=True)
    rows = rows_pilot(a.smoke); tok = Q.Tok(Q.MODEL)
    Q.log(f"{len(rows)} evaluation rows ({collections.Counter((r['set'], r['trained']) for r in rows)}) arms {arms}")
    devs = Q.setup_devices(a); d0 = torch.device(devs[0]); R = None
    if any(x in arms for x in ("B2", "L1")):  # retrieval first (GPU still free of the 35B)
        P = MC.passages(); R = dict(P=P, top=MC.retrieve(rows, P, 3))
        json.dump([dict(q=r["q"], top=[P[j]["chunk"] for j in t]) for r, t in zip(rows, R["top"])], open(os.path.join(OUT, "rag_top3.json"), "w"), ensure_ascii=False)
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, not a.dense_bf16); Q.log("loaded", st, Q.gpu_peaks())
    for arm, mode in (("B0", "none"), ("B1", "docs"), ("B2", "rag")):
        if arm in arms and (a.redo or not os.path.exists(os.path.join(OUT, f"res_{arm}.json"))):
            out = evaluate(model, tok, d0, rows, mode, R, a)
            save(arm, out, dict(mode=mode, unrelated_loss=unrelated_loss(model, tok, d0, 20 if a.smoke else 200) if arm == "B0" else None))
    if not any(x in arms for x in ("L1", "L2")):
        return
    P_ = wait_pilot(a.wait_hours)
    L1_items, st1 = items_for(P_, "verified", tok, a.smoke); L2_items, st2 = items_for(P_, "unverified", tok, a.smoke)
    n_steps = 20 if a.smoke else math.ceil(a.epochs * len(L1_items) / a.bs_train)  # same budget for L1 and L2
    Q.log(f"L1 {len(L1_items)} items {st1} | L2 {len(L2_items)} items {st2} | {n_steps} steps x bs {a.bs_train}")
    for arm, items, stats in (("L1", L1_items, st1), ("L2", L2_items, st2)):
        if arm not in arms or (not a.redo and os.path.exists(os.path.join(OUT, f"res_{arm}.json"))):
            continue
        pm, core, info = train_lora(model, tok, devs, items, n_steps, a, arm); info["data"] = stats
        save(arm, evaluate(core, tok, d0, rows, "none", R, a), dict(mode="none", train=info, unrelated_loss=unrelated_loss(core, tok, d0, 20 if a.smoke else 200)))
        if arm == "L1" and R is not None:
            save("L1_RAG", evaluate(core, tok, d0, rows, "rag", R, a), dict(mode="rag", train=info))
        model = pm.unload(); torch.cuda.empty_cache()  # back to the plain base for the next arm
    report(a)


def summary(rows, orgs=None):
    g = lambda f: [r for r in rows if f(r) and (orgs is None or r["org"] in orgs)]
    ff = lambda rs: MC.mean([r["gen"]["fact_f1"] for r in rs])
    return dict(hard=ff(g(lambda r: r["trained"] and r["type"] in HARD)), trained=ff(g(lambda r: r["trained"])), control=ff(g(lambda r: not r["trained"])),
                ctrl_ll=MC.mean([r["ll"] for r in g(lambda r: not r["trained"])]), hard_kw=MC.mean([r["gen"]["fact_kw"] for r in g(lambda r: r["trained"] and r["type"] in HARD)]),
                n_hard=len(g(lambda r: r["trained"] and r["type"] in HARD)))


def overlap_excluded(eval_rows, thr=0.8):
    """eval rows (org, nrm q) of trained orgs whose question is an exact (normalized) or near (char F1 >= thr) match of ANY
    training question of the same org, over every arm's training set (verified + unverified).  Added 12-10 after the
    coordinator's overlap check (2 near-duplicates in s020) - applied to reporting only; the excluded view is primary."""
    fn = os.path.join(SS, "_pilot_done.json")
    if not os.path.exists(fn):
        return set(), {}
    P = json.load(open(fn, encoding="utf-8")); train_q = collections.defaultdict(set)
    for kind in ("verified", "unverified"):
        for o in TRAINED:
            f = P.get(kind, {}).get(o)
            if f and os.path.exists(f):
                for l in open(f, encoding="utf-8"):
                    if l.strip():
                        train_q[o].add(MC.nrm(json.loads(l)["q"]))
    ex, info = set(), []
    seen = set()
    for r in eval_rows:
        q = MC.nrm(r["q"])
        if r["org"] not in TRAINED or (r["org"], q) in seen:
            continue
        seen.add((r["org"], q)); cq = list(q.replace(" ", "")); best = 0.0
        for t in train_q[r["org"]]:
            best = 1.0 if t == q else max(best, MC.f1(cq, list(t.replace(" ", ""))))
            if best >= 1.0:
                break
        if best >= thr:
            ex.add((r["org"], q)); info.append(dict(org=r["org"], q=r["q"], best_charf1=round(best, 3)))
    return ex, info


def verdict_of(S, R):
    if not all(k in S for k in ("B0", "B1", "L1")):
        return None
    b0, b1, l1 = S["B0"], S["B1"], S["L1"]; gap = b1["hard"] - b0["hard"]
    rec = (l1["hard"] - b0["hard"]) / gap if gap > 0 else None
    c1 = gap >= 0.05 and rec is not None and rec >= 0.50
    c2 = l1["control"] >= b0["control"] - 0.01 and l1["ctrl_ll"] >= b0["ctrl_ll"] - 0.10
    ub, ul = R["B0"].get("unrelated_loss"), R["L1"].get("unrelated_loss"); c3 = ub is not None and ul is not None and ul <= ub * 1.01
    return dict(gap_B1_B0=round(gap, 4), recovery=rec and round(rec, 3), c1_recovery=c1, c2_control=c2, c3_general=c3,
                PASS=bool(c1 and c2 and c3) if gap >= 0.05 else "inconclusive (B1-B0 < 5p)")


def report(a=None):
    R = {}
    for arm in ("B0", "B1", "B2", "L1", "L1_RAG", "L2"):
        fn = os.path.join(OUT, f"res_{arm}.json")
        if os.path.exists(fn):
            R[arm] = json.load(open(fn, encoding="utf-8"))
    ex, ex_info = overlap_excluded(next(iter(R.values()))["rows"] if R else [])
    keep = lambda rows: [r for r in rows if (r["org"], MC.nrm(r["q"])) not in ex]
    lines = [P3_RULE, "", f"overlap exclusion (primary view): {len(ex)} eval questions of trained orgs with char-F1 >= 0.8 / exact "
             f"to a training question of the same org: {json.dumps(ex_info, ensure_ascii=False)}"]
    out = {}
    for view, f in (("excluded (primary)", keep), ("all rows", lambda rows: rows)):
        S = {k: summary(f(v["rows"])) for k, v in R.items()}
        lines += ["", f"== {view}", f"{'arm':7s} {'nHARD':>5s} {'HARD':>6s} {'HARDkw':>6s} {'train':>6s} {'ctrl':>6s} {'ctrlLL':>7s} {'unrel':>7s}"]
        for k, s in S.items():
            p = lambda v: f"{100 * v:6.1f}" if v is not None else "     -"
            lines.append(f"{k:7s} {s['n_hard']:5d} {p(s['hard'])} {p(s['hard_kw'])} {p(s['trained'])} {p(s['control'])} {s['ctrl_ll']:7.3f} {str(R[k].get('unrelated_loss') or '-'):>7s}")
        lines.append("per org HARD fact_f1: " + json.dumps({k: {o: summary(f(v["rows"]), [o])["hard"] for o in TRAINED} for k, v in R.items()}))
        verdict = verdict_of(S, R)
        if verdict:
            lines.append("VERDICT " + json.dumps(verdict))
        out[view] = dict(summary=S, verdict=verdict)
    txt = "\n".join(lines); print(txt)
    os.makedirs(OUT, exist_ok=True); open(os.path.join(OUT, "report_pilot.txt"), "w", encoding="utf-8").write(txt)
    json.dump(dict(rule=P3_RULE, excluded=ex_info, views=out), open(os.path.join(OUT, "report_pilot.json"), "w"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--arms", default="B0,B1,B2,L1,L2"); ap.add_argument("--wait-hours", dest="wait_hours", type=float, default=3)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--bs_docs", type=int, default=12)
    ap.add_argument("--r", type=int, default=16); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs_train", type=int, default=8); ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--redo", action="store_true", help="recompute arms whose res file exists")
    ap.add_argument("--force", action="store_true", help="start although GPUs show other jobs"); ap.add_argument("--one_gpu", action="store_true")
    ap.add_argument("--dense_bf16", action="store_true", help="keep attention/shared-expert linears bf16 (P1 revised gate setting)")
    ap.add_argument("--rag_tok_budget", type=int, default=49152, help="rag mode: rows per batch so that bs x longest prompt <= this (KV only; forwards are time-chunked in Q.ragged/loglik)")
    a = ap.parse_args()
    if a.smoke:
        global OUT
        OUT = OUT + "_smoke"
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
