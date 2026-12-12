"""P9 R1 model run (roadmap_p8_p13.md 'R1 세트 사전 등록' + 'R1 기준 확정'): the fixed-passage stop / sufficiency set (q4q_r1set.py,
~/eag_runs/q4lora/r1/r1set.jsonl, 600 items) answered zero-shot by B0g (no adapter), P7 and optionally F (P8 step-2 adapter).
  lens   (CPU)  tokenise every prompt, report prompt token lengths (max / p95 / median) -> pick a safe batch size
  gen    (GPU)  --arms B0g,P7[,F]: ONE model load, adapters switched (PeftModel set_adapter / disable_adapter, logit-effect check per
                adapter like q4q_r0 gen); shared prefix (chat head + PROMPT_HEAD) cached once; greedy, max 160 new, forced JSON start;
                -> r1/pred_<arm>.jsonl in the scorer format {id, action, answer, evidence_ids, next_query, missing, confidence} + raw text
                parse failures -> action CLARIFY, confidence 0.5 (counted in pred_<arm>.meta.json); refuses busy GPUs (q4_lora.setup_devices)
         --fake (CPU, writes to r1_dry/): random raw generations (incl. malformed ones) through the SAME parser / writer
  score  (CPU)  q4q_r1set score per arm (pred_<arm>.r1score.json / .r1report.txt) + combined r1/report.txt: paired differences
                P7-B0g (primary), F-B0g, F-P7 (exploratory) with org-cluster bootstrap 95% on the primary metrics and the
                pre-registered verdict (roadmap 'R1 기준 확정').
--dry: everything under ~/eag_runs/q4lora/r1_dry (set read from r1/). Never reads sealed/, memwork/test, memwork/grade."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, json, os, random, re, sys, time

HERE = _paths.ROOT
import q4q_r1set as RS

RUN = RS.RUN; OUTD = dict(R1=RS.R1)
ADAPTERS = dict(P7=os.path.join(RUN, "p7", "p7_P7", "lora"), F=os.path.join(RUN, "p8", "F", "p8_F", "lora"))
FORCE = '{"action": "'
ASK = ('\n반드시 JSON 객체 하나만 출력하세요: {"action": "ANSWER|SEARCH_MORE|UNANSWERABLE|CLARIFY", "answer": "...", '
       '"evidence_ids": ["E1"], "next_query": "...", "confidence": 0.0}')
MAX_NEW = 160
PRIMARY = ["false_stop", "unnecessary_search"]
SECONDARY = ["answer_correct", "stale_rate", "unans_f1", "brier", "task_success"]
# pre-registered rule (roadmap 'R1 기준 확정', fixed 12-12 before any model output): P7 vs B0g
RULE = dict(fs_drop=0.05, us_tol=0.03)


def P(*x):
    return os.path.join(OUTD["R1"], *x)


def split_prompt(item):
    """render_prompt(item) = PROMPT_HEAD + per-item part; the head is the shared (cached) prefix"""
    full = RS.render_prompt(item) + ASK
    assert full.startswith(RS.PROMPT_HEAD)
    return RS.PROMPT_HEAD, full[len(RS.PROMPT_HEAD):]


# ================================================================ parsing (shared by gen and --fake)
ACT_ALIASES = [("UNANSWERABLE", "UNANSWERABLE"), ("SEARCH_MORE", "SEARCH_MORE"), ("SEARCH", "SEARCH_MORE"), ("CLARIFY", "CLARIFY"), ("ANSWER", "ANSWER")]


def norm_action(x):
    s = re.sub(r"[^A-Z_]", "", str(x or "").upper().replace(" ", "_"))
    for k, v in ACT_ALIASES:
        if s.startswith(k):
            return v
    return None


def parse_pred(raw, item_id):
    """raw model text (after the forced start) -> scorer row + parse tag. Failure (no valid action) -> CLARIFY, confidence 0.5."""
    s = FORCE + (raw or ""); j, how = None, "fail"
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            j = json.loads(m.group(0)); how = "json"
        except Exception:
            j = None
    if j is None:  # truncated / malformed JSON: field-wise regex
        g = lambda k: (re.search(rf'"{k}"\s*:\s*"((?:[^"\\]|\\.)*)"', s) or [None, None])[1]
        conf = re.search(r'"confidence"\s*:\s*([0-9.]+)', s)
        ev = re.search(r'"evidence_ids"\s*:\s*\[([^\]]*)\]?', s)
        j = dict(action=g("action"), answer=g("answer"), next_query=g("next_query"), missing=g("missing"),
                 confidence=float(conf.group(1)) if conf else None, evidence_ids=re.findall(r"E\d+", ev.group(1)) if ev else [])
        how = "regex"
    act = norm_action(j.get("action")) if isinstance(j, dict) else None
    if act is None:
        return dict(id=item_id, action="CLARIFY", answer="", evidence_ids=[], next_query="", missing="", confidence=0.5, parse="fail"), "fail"
    try:
        cf = float(j.get("confidence"))
        cf = min(1.0, max(0.0, cf)) if cf == cf else 0.5
        cf_ok = True
    except Exception:
        cf, cf_ok = 0.5, False
    ev = j.get("evidence_ids") or []
    ev = [str(e).strip() for e in (ev if isinstance(ev, list) else [ev])]
    row = dict(id=item_id, action=act, answer=str(j.get("answer") or "")[:400], evidence_ids=ev[:5], next_query=str(j.get("next_query") or "")[:200],
               missing=str(j.get("missing") or "")[:200], confidence=round(cf, 4), parse=how if cf_ok else how + "_noconf")
    return row, row["parse"]


def write_preds(arm, items, raws, extra_meta):
    rows, tags = [], collections.Counter()
    for x, (raw, n) in zip(items, raws):
        r, t = parse_pred(raw, x["id"]); tags[t] += 1
        rows.append(dict(r, raw=raw, n_new=n, hit_max=n >= MAX_NEW))
    sha = RS.R0M.wjl(P(f"pred_{arm}.jsonl"), rows)
    meta = dict(arm=arm, rows=len(rows), parse=dict(tags), parse_fail=tags["fail"], hit_max=sum(r["hit_max"] for r in rows),
                actions=dict(collections.Counter(r["action"] for r in rows)), sha256=sha, set_sha=json.load(open(os.path.join(RS.R1, "r1set.meta.json")))["sha256"],
                prompt=dict(head=RS.PROMPT_HEAD, ask=ASK, force=FORCE), max_new=MAX_NEW, **extra_meta)
    json.dump(meta, open(P(f"pred_{arm}.meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"pred_{arm}: {len(rows)} rows, parse {dict(tags)}, actions {meta['actions']}, hit_max {meta['hit_max']}", flush=True)


# ================================================================ lens (CPU)
def cmd_lens(a):
    import q4_lora as Q
    items = RS.load_set(); tok = Q.Tok(Q.MODEL)
    pre = len(tok.ids(tok.pre + RS.PROMPT_HEAD))
    L = sorted(len(tok.ids(split_prompt(x)[1] + tok.post + FORCE)) for x in items)
    st = dict(prefix=pre, n=len(L), suffix_min=L[0], suffix_median=L[len(L) // 2], suffix_p95=L[int(0.95 * len(L))], suffix_max=L[-1],
              total_max=pre + L[-1] + MAX_NEW)
    print(json.dumps(st)); return st


# ================================================================ gen (GPU) / fake (CPU)
def cmd_gen(a):
    items = RS.load_set()
    if a.limit:
        items = items[:a.limit]
    arms = a.arms.split(",")
    for arm in [x for x in arms if x != "B0g"]:
        if arm not in ADAPTERS:
            sys.exit(f"unknown arm {arm}")
        if not a.fake and not os.path.exists(os.path.join(ADAPTERS[arm], "adapter_config.json")):
            print(f"SKIP arm {arm}: no adapter_config.json at {ADAPTERS[arm]}", flush=True); arms.remove(arm)
    todo = [x for x in arms if a.redo or not os.path.exists(P(f"pred_{x}.jsonl"))]
    if not todo:
        return print("nothing to do")
    if a.fake:
        assert a.dry, "--fake only with --dry"
        rng = random.Random("r1run-fake")
        for arm in todo:
            raws = []
            for x in items:
                k = rng.random(); act = rng.choice(RS.ACTIONS); ev = rng.choice(x["passages"])["pid"]
                if k < 0.08:
                    raw = "잘 모르겠습니다"  # no JSON at all -> parse fail
                elif k < 0.16:
                    raw = f'{act}", "answer": "{(x["gold_answer"] or "")}", "evidence_ids": ["{ev}'  # truncated -> regex path
                else:
                    raw = (f'{act}", "answer": "{x["gold_answer"] if rng.random() < 0.5 and x["gold_answer"] else "모름"}", "evidence_ids": ["{ev}"], '
                           f'"next_query": "{" ".join(x["q"].split()[:3])}", "confidence": {rng.random():.2f}}}')
                raws.append((raw, len(raw) // 2))
            write_preds(arm, items, raws, dict(fake=True, note="FAKE random generations (no model)"))
        return
    import torch
    import q4_lora as Q
    from peft import PeftModel
    tok = Q.Tok(Q.MODEL); devs = Q.setup_devices(a); d0 = torch.device(devs[0])
    head = tok.ids(tok.pre + RS.PROMPT_HEAD); sfx = [tok.ids(split_prompt(x)[1] + tok.post + FORCE) for x in items]
    Q.log(f"r1 prompts: prefix {len(head)} tok, suffix max {max(map(len, sfx))} median {sorted(map(len, sfx))[len(sfx) // 2]}")
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, False, offload=a.offload, resident=a.resident); Q.log("r1 loaded", st, Q.gpu_peaks())
    need = [x for x in todo if x != "B0g"]; pm = None  # PeftModel wrapper only when an adapter arm is asked
    for k, arm in enumerate(need):
        if k == 0:
            pm = PeftModel.from_pretrained(model, ADAPTERS[arm], adapter_name=arm)
        else:
            pm.load_adapter(ADAPTERS[arm], adapter_name=arm)
    core = (pm.base_model.model if pm is not None else model); core.eval()

    @torch.no_grad()
    def last_logits():
        ids = head + sfx[0]
        return core.lm_head(core.model(input_ids=torch.tensor([ids], device=d0)).last_hidden_state[:, -1]).float()
    gaps = {}
    if pm is not None:
        with pm.disable_adapter():
            l0 = last_logits()
        for arm in need:
            pm.set_adapter(arm); gaps[arm] = round((l0 - last_logits()).abs().max().item(), 4)
            Q.log(f"r1 adapter check {arm}: max |logit(base) - logit({arm})| = {gaps[arm]}")
            assert gaps[arm] > 1e-3, f"adapter {arm} has no effect (wrong adapter or not applied)"

    def run(arm):
        t0 = time.time(); c, _ = Q.prefill(core, head, d0)
        gen = Q.ragged(core, tok, d0, c, sfx, max_new=MAX_NEW, bs=a.bs, tok_budget=a.tok_budget)
        del c; torch.cuda.empty_cache(); sec = time.time() - t0
        write_preds(arm, items, [(tok.text(g), len(g)) for g in gen],
                    dict(fake=False, adapter=ADAPTERS.get(arm), adapter_check_gap=gaps.get(arm), sec=round(sec), s_per_item=round(sec / len(items), 3),
                         bs=a.bs, tok_budget=a.tok_budget, peak=Q.gpu_peaks()))
        Q.log(f"r1 gen {arm}: {sec:.0f}s ({sec / len(items):.2f} s/item) peak {Q.gpu_peaks()}")
    for arm in todo:
        if arm == "B0g":
            if pm is not None:
                with pm.disable_adapter():
                    run(arm)
            else:
                run(arm)
        else:
            pm.set_adapter(arm); run(arm)
    with open(os.path.join(RUN, "ENGINE_MANIFEST.txt"), "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} q4q_r1run gen {','.join(todo)} -> {OUTD['R1']} : HF bf16 dense, adapters {[ADAPTERS[x] for x in need]}, greedy {MAX_NEW}\n")


# ================================================================ score (CPU)
def cmd_score(a):
    import numpy as np, warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    items = RS.load_set(); ids = sorted(x["id"] for x in items); X = {x["id"]: x for x in items}
    arms = [x for x in ("B0g", "P7", "F") if os.path.exists(P(f"pred_{x}.jsonl"))]
    if "B0g" not in arms or "P7" not in arms:
        sys.exit("need pred_B0g.jsonl and pred_P7.jsonl")
    for arm in arms:  # per-arm report through the pre-registered scorer (stops on missing / malformed rows)
        RS.cmd_score(argparse.Namespace(pred=P(f"pred_{arm}.jsonl"), boot=a.boot))
    PG, BM = RS.bm_for(items); comp = {}
    for arm in arms:
        pr = {r["id"]: r for r in RS.R0M.jl(P(f"pred_{arm}.jsonl"))}
        C = [RS.components(X[k], pr[k], BM, PG) for k in ids]; comp[arm] = C
    keys = sorted({k for C in comp.values() for c in C for k in c})
    M = {arm: np.array([[c.get(k, 0.0) for k in keys] for c in C]) for arm, C in comp.items()}
    met = lambda arm, idx=None: RS.metrics(dict(zip(keys, (M[arm] if idx is None else M[arm][idx]).sum(0))))
    orgs = [X[k]["org"] for k in ids]; G = collections.defaultdict(list)
    for i, o in enumerate(orgs):
        G[o].append(i)
    G = [np.array(v) for v in G.values()]; rng = np.random.default_rng(0)
    boots = []
    for _ in range(a.boot):  # same resample for every arm (paired), org -> items within org
        pick = rng.integers(0, len(G), len(G))
        boots.append(np.concatenate([G[j][rng.integers(0, len(G[j]), len(G[j]))] for j in pick]))
    fake = any(json.load(open(P(f"pred_{x}.meta.json"))).get("fake") for x in arms if os.path.exists(P(f"pred_{x}.meta.json")))
    levels = {arm: met(arm) for arm in arms}; BA = {arm: [met(arm, idx) for idx in boots] for arm in arms}
    pairs = [("P7", "B0g")] + ([("F", "B0g"), ("F", "P7")] if "F" in arms else [])
    diff = {}
    for x, y in pairs:
        for m in PRIMARY + SECONDARY:
            d = np.array([bx[m] - by[m] for bx, by in zip(BA[x], BA[y])])
            diff[f"{x}-{y}|{m}"] = dict(est=round(levels[x][m] - levels[y][m], 4), org_lo95=round(float(np.nanpercentile(d, 2.5)), 4),
                                        org_hi95=round(float(np.nanpercentile(d, 97.5)), 4))
    fs, us = diff["P7-B0g|false_stop"], diff["P7-B0g|unnecessary_search"]
    ok = fs["est"] <= -RULE["fs_drop"] and fs["org_hi95"] < 0 and us["org_hi95"] <= RULE["us_tol"]
    meta = {arm: json.load(open(P(f"pred_{arm}.meta.json"))) for arm in arms if os.path.exists(P(f"pred_{arm}.meta.json"))}
    out = dict(fake=fake, arms=arms, levels={a_: {m: round(v, 4) for m, v in L.items()} for a_, L in levels.items()}, diff=diff,
               verdict=dict(success=bool(ok), rule="P7-B0g false_stop <= -5p AND org hi95 < 0 AND unnecessary_search org hi95 <= +3p",
                            note="zero-shot baseline: no arm was trained for this task (map / stop training comes later)"),
               parse={arm: dict(fail=m.get("parse_fail"), hit_max=m.get("hit_max")) for arm, m in meta.items()}, boot=a.boot)
    json.dump(out, open(P("score.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pc = lambda v: "  nan" if v != v else f"{100 * v:5.1f}"; dp = lambda v: "  nan" if v != v else f"{100 * v:+5.1f}"
    L = (["#" * 70, "# FAKE DRY RUN - predictions are random placeholders, NOT model output. Do not interpret.", "#" * 70] if fake else [])
    L.append(f"R1 retrieval-state set (600 items, fixed 5 passages), zero-shot arms {arms}; org-cluster bootstrap {a.boot} (paired)")
    L.append("CAVEAT: dev facts were all trained by P7/F; no arm was trained to stop / search -> baseline measurement.")
    L.append("\nlevels            " + " ".join(f"{m[:14]:>14s}" for m in PRIMARY + SECONDARY))
    for arm in arms:
        L.append(f"  {arm:14s}  " + " ".join(f"{(pc(levels[arm][m]) if m != 'brier' else f'{levels[arm][m]:.3f}'):>14s}" for m in PRIMARY + SECONDARY))
    L.append("  parse failures / hit max_new: " + json.dumps(out["parse"]))
    L.append("\npaired differences (est [org-cluster 95%])" + ("  -- PRIMARY = P7-B0g false_stop / unnecessary_search" ))
    for k, v in diff.items():
        f = (lambda z: f"{z:+.3f}") if k.endswith("brier") else dp
        L.append(f"  {k:32s} {f(v['est'])} [{f(v['org_lo95'])}, {f(v['org_hi95'])}]" + ("  PRIMARY" if k.startswith("P7-B0g|") and k.split("|")[1] in PRIMARY else ""))
    L.append(f"\nVERDICT (pre-registered 'R1 기준 확정'): {'SUCCESS' if ok else 'NOT MET'} -- {out['verdict']['rule']}" + ("  [FAKE]" if fake else ""))
    txt = "\n".join(L); print(txt); open(P("report.txt"), "w", encoding="utf-8").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["lens", "gen", "score"])
    ap.add_argument("--arms", default="B0g,P7"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--fake", action="store_true")
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--tok_budget", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--redo", action="store_true")
    ap.add_argument("--one_gpu", action="store_true"); ap.add_argument("--offload", action="store_true"); ap.add_argument("--resident", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="gen: start although GPUs look busy (only when the owners agreed)")
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    if a.dry:
        OUTD["R1"] = RS.R1D
    os.makedirs(OUTD["R1"], exist_ok=True)
    dict(lens=cmd_lens, gen=cmd_gen, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    main()
