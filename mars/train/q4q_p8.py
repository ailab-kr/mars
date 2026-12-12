"""P8 step 1: scaled factor screening (memwork/strategy/p8_plan.md, pre-registered 12-12 ~07:20 before any P8 result).
All facts of P7 (~3.5k, 9x P6), equal item budget and equal steps per arm; dev = P6 dev_v2 (h + x) with P6 studied/control facts.
Training items come from P7's train file (drill / para / backfill / cross / replay) and P5 L1c (connect items), every item filtered
against P6 dev questions, P6 control values and test questions (P6 rules).
  data  (CPU) --arm G0|G1|G2|G3   -> p8/scr/train_<arm>.jsonl + .flags + data_<arm>.json
  eval  (GPU) --arm X --adapter D -> p8/scr/eval/res_<arm>.json (P6 cmd_eval unchanged)
  score (CPU)                     -> P6 cmd_score on p8/scr (A0 = G0) + P8 rule -> p8/scr/screen/p8_decision.json
Never reads memwork/test, memwork/grade, sealed/."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, json, math, os, random, shutil, sys

HERE = _paths.ROOT
import q4q_p6 as P6M
import q4_pilot as QP
import mem_cdist as MC

RUN = _paths.xp("~/eag_runs/q4lora"); SCR = os.path.join(RUN, "p8", "scr")
P7F = os.path.join(RUN, "p7", "train_P7.jsonl"); L1C = os.path.join(RUN, "p5", "train_L1c.jsonl")
N_STUDY = 18964      # = P7 study items (without replay): equal budget for every arm
REPLAY = 948         # = P7 replay items, identical in every arm
LEN_CAP = 290        # tokens (prompt + answer), = P7 amendment A4
BS = 16; EPOCHS = 1.0; SEED = "p8-screen-2026-12-12"
FLAGS = "--dense_bf16 --no_pad_mask --anchor_cache 32 --mb 8 --bs 16"
ARMS = dict(G0="drills only, repeated to the budget (volume control)", G1="drills + paraphrase (= P7 study mix)",
            G2="drills + L1c connect/why items, drills repeated to fill", G3="drills + half paraphrase + half connect")
DRILL_T = ("drill", "backfill_drill", "cross_l1f2")


def build(arm):
    P = P6M.load_pool(); assert not P["meta"].get("full"), "p6/pool.json must be the SCREENING pool (with control facts)"
    devrows = P6M.dev_rows(); st = collections.Counter()
    devq = collections.defaultdict(list)
    for r in devrows:
        devq[r["org"]].append(MC.nrm(r["q"]).replace(" ", ""))
    ctrl = {o: [e["f"] for e in Po["C"]] for o, Po in P["orgs"].items()}; tq = {}

    def ok(x):
        o = x["org"]
        if o == "general":
            return True
        if o not in tq:
            tq[o] = QP.org_test_questions(o)
        if P6M.near(x["q"], devq.get(o, [])):
            st["drop_near_dev"] += 1; return False
        if QP.near_test(x["q"], tq[o]):
            st["drop_near_test"] += 1; return False
        if any(P6M.ctrl_in(x["q"] + " " + x["a"], v) for v in ctrl.get(o, [])):
            st["drop_control_leak"] += 1; return False
        return True
    import q4_lora as Q
    tok = Q.Tok(Q.MODEL)

    def short(x):
        if len(tok.ids(x["prompt"] + x["answer"])) > LEN_CAP:
            st["drop_len"] += 1; return False
        return True
    src = P6M.jl(P7F); conn = [x for x in P6M.jl(L1C)]
    drills = [x for x in src if x["t"] in DRILL_T and ok(x)]
    para = [x for x in src if x["t"] == "para" and ok(x)]
    replay = [x for x in src if x["t"] == "replay"]
    cn = [x for x in conn if ok(x) and short(x)]
    r = random.Random(SEED + arm)
    r.shuffle(para); r.shuffle(cn)
    if arm == "G0":
        extra = []
    elif arm == "G1":
        extra = para
    elif arm == "G2":
        extra = cn
    elif arm == "G3":
        h = (N_STUDY - len(drills)) // 2; extra = para[:h] + cn[:N_STUDY - len(drills) - h]
    else:
        sys.exit("unknown arm")
    extra = extra[:N_STUDY - len(drills)]
    fill = N_STUDY - len(drills) - len(extra)
    rep = [dict(x, t="repeat_drill") for x in (r.sample(drills, len(drills)) * 2)[:fill]]
    rows = drills + extra + rep + replay; r.shuffle(rows)
    comp = collections.Counter(x["t"] for x in rows)
    os.makedirs(SCR, exist_ok=True); fn = os.path.join(SCR, f"train_{arm}.jsonl"); sha = P6M.wjl(fn, rows)
    steps = math.ceil(EPOCHS * len(rows) / BS)
    open(os.path.join(SCR, f"train_{arm}.flags"), "w").write(f"{FLAGS} --steps {steps} --seed 0 --preflight 20 --preflight_mb_fallback 4 "
                                                             f"--preflight_log {os.path.join(SCR, 'p8.log')}\n")
    meta = dict(arm=arm, desc=ARMS[arm], items=len(rows), steps=steps, sha256=sha, composition=dict(comp), filters=dict(st),
                facts=len({(x["org"], x.get("fid")) for x in rows if x.get("fid") is not None}),
                mean_answer_chars=round(sum(len(x["a"]) for x in rows) / len(rows), 1))
    json.dump(meta, open(os.path.join(SCR, f"data_{arm}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


def cmd_eval(a):
    # 12-12 fix (Astra review 2.5): an arm is never evaluated without its own adapter
    if a.arm != "B0g" and not os.path.exists(os.path.join(a.adapter, "adapter_config.json")):
        sys.exit(f"eval {a.arm}: adapter missing ({a.adapter!r})")
    P6M.OUTD["P6"] = SCR; P6M.cmd_eval(a)


def cmd_score(a):
    P6M.OUTD["P6"] = SCR; d = os.path.join(SCR, "eval")
    b = os.path.join(RUN, "p6", "eval", "res_B0g.json")
    # 12-12 fix (Astra review 2.3): always refresh the copies so A0 can never be a stale G0
    shutil.copy(b, os.path.join(d, "res_B0g.json"))
    if not os.path.exists(os.path.join(d, "res_G0.json")):
        sys.exit("no res_G0.json: the baseline arm must be evaluated first")
    shutil.copy(os.path.join(d, "res_G0.json"), os.path.join(d, "res_A0.json"))
    P6M.cmd_score(a)
    S = json.load(open(os.path.join(SCR, "screen", "score.json")))
    # P8 rule (p8_plan.md 1단계): vs G0 under grader v2.2 est >= +3p and lo90 > 0, v1 same sign, unrelated loss <= G0 x 1.01
    D = {}
    for arm in ("G1", "G2", "G3"):
        v2 = S["vs_A0_v2"].get(arm); v1 = S["vs_A0"].get(arm)
        if not v2:
            continue
        g0, gx = S["general"].get("A0"), S["general"].get(arm)
        gen_ok = g0 is not None and gx is not None and gx <= g0 * 1.01  # 12-12 fix (Astra review 2.4): missing loss = fail, not pass
        D[arm] = dict(v2=v2, v1_est=v1["est"], general_ok=gen_ok, ok=v2["est"] >= 0.03 and v2["lo90"] > 0 and v1["est"] > 0 and gen_ok)
    win = sorted([k for k in D if D[k]["ok"]], key=lambda k: -D[k]["v2"]["est"])
    json.dump(dict(decision=D, winners=win), open(os.path.join(SCR, "screen", "p8_decision.json"), "w"), indent=1)
    print("P8 DECISION", json.dumps({k: (round(100 * v["v2"]["est"], 1), round(100 * v["v2"]["lo90"], 1), v["ok"]) for k, v in D.items()}), "winners", win)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--arm", default=""); ap.add_argument("--adapter", default="")
    ap.add_argument("--redo", action="store_true"); ap.add_argument("--one_gpu", action="store_true"); ap.add_argument("--offload", action="store_true")
    ap.add_argument("--resident", type=int, default=12); ap.add_argument("--force", action="store_true")
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--bs_docs", type=int, default=12)
    ap.add_argument("--rag_tok_budget", type=int, default=49152)
    a = ap.parse_args()
    if a.cmd == "data":
        build(a.arm)
    elif a.cmd == "eval":
        cmd_eval(a)
    elif a.cmd == "score":
        cmd_score(a)
