"""P5 training file (memwork/strategy/p5_plan.md): wraps verified fact-binding items in the B0g no-document prompt exactly like
q4p4_data.py (G_HEAD + '질문: ' + q + '\\n' + G_ASK), and fixes the step count from the ADOPTED batch size.
  synth (P5B): same leak filter as q4p4_data.build (exact normalized test question / none answer / near_test)
  real  (P5A): items were already filtered against every sealed question form inside q4q_factbind (in-process, counts only)
Batch flags: ~/eag_runs/q4lora/train_flags_next.txt (speed lane, post-P4 check), else '--mb 8 --bs 8'.
  python q4q_p5_data.py --src DIR/verified --orgs s000,... --arm L1f2 --epochs 5 [--corpus real]
  -> ~/eag_runs/q4lora/p5/train_<arm>.jsonl, train_<arm>.flags (the full q4_lora.py train flag string), data_<arm>.json"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, json, math, os, re
import mem_cdist as MC
import q4_pilot as QP
import q4q_b0g as B

OUT = _paths.xp("~/eag_runs/q4lora/p5"); FLAGS = _paths.xp("~/eag_runs/q4lora/train_flags_next.txt")
FIXED = "--dense_bf16 --no_pad_mask --anchor_cache 32"
OPS_FROZEN = {"L1f2"}  # arms trained before the 12-11 operations amendment keep their exact flags


def batch_flags():
    s = open(FLAGS).read().strip() if os.path.exists(FLAGS) else ""
    s = s or "--mb 8 --bs 8"
    m = re.search(r"--bs\s+(\d+)", s)
    if not m:
        raise SystemExit(f"no --bs in {FLAGS}: {s!r}")
    for x in ("--steps", "--epochs", "--data", "--tag", "--out"):  # P5 fixes these itself
        if x in s.split():
            raise SystemExit(f"{FLAGS} must hold batch/packing flags only, found {x}")
    return s, int(m.group(1)), os.path.exists(FLAGS)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--orgs", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--epochs", type=float, required=True); ap.add_argument("--corpus", choices=["synth", "real"], default="synth")
    ap.add_argument("--steps_as", default="", help="take the step count of this arm (data_<arm>.json), e.g. L1c uses L1f2's")
    ap.add_argument("--exclude_dev", default="", help="dev jsonl (q4q_dev_split.py): drop items whose normalized q is a dev question (iteration rounds)"); a = ap.parse_args()
    devq = {MC.nrm(json.loads(l)["q"]) for l in open(_paths.xp(a.exclude_dev), encoding="utf-8") if l.strip()} if a.exclude_dev else set()
    os.makedirs(OUT, exist_ok=True); tq = {MC.nrm(r["q"]) for r in MC.test_qs(MC.ORGS)} if a.corpus == "synth" else set()
    rows, st, per = [], collections.Counter(), {}
    for o in a.orgs.split(","):
        fn = os.path.join(_paths.xp(a.src), f"selfstudy_{o}.jsonl")
        if not os.path.exists(fn):
            per[o] = None; st["missing_orgs"] += 1; continue
        tqo = QP.org_test_questions(o) if a.corpus == "synth" else []; c = collections.Counter()
        for l in open(fn, encoding="utf-8"):
            if not l.strip():
                continue
            j = json.loads(l); c["read"] += 1
            if devq and MC.nrm(j["q"]) in devq:
                c["dropped_dev"] += 1; continue
            if a.corpus == "synth" and (MC.nrm(j["q"]) in tq or str(j["a"]).strip().startswith(MC.STRONG_NONE)):
                c["dropped_exact_or_none"] += 1; continue
            if a.corpus == "synth" and QP.near_test(j["q"], tqo):
                c["dropped_near_test"] += 1; continue
            rows.append(dict(org=o, t=j.get("t"), q=j["q"], a=str(j["a"]).strip(), prompt=B.G_HEAD + "질문: " + j["q"] + "\n" + B.G_ASK, answer=str(j["a"]).strip()))
            c["used"] += 1
        per[o] = dict(c); st.update(c)
    bf, bs, adopted = batch_flags(); steps = math.ceil(a.epochs * len(rows) / bs)
    if a.steps_as:  # L1c: same steps (and batch flags) as the branch's main arm
        ref = json.load(open(os.path.join(OUT, f"data_{a.steps_as}.json")))
        if ref["batch_flags"] != bf:
            raise SystemExit(f"batch flags changed since {a.steps_as}: {ref['batch_flags']!r} -> {bf!r}")
        steps = ref["steps"]
    with open(os.path.join(OUT, f"train_{a.arm}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    flags = f"{FIXED} {bf} --steps {steps}"
    if a.arm not in OPS_FROZEN:  # 12-11 operations amendment (p5_plan.md section 8): preflight + epoch checkpoints, no effect on the trained weights
        flags += f" --save_epochs --preflight 20 --preflight_mb_fallback 4 --preflight_log {os.path.join(OUT, 'p5.log')}" + (" --preflight_stage l1c_train" if a.arm == "L1c" else "")
    open(os.path.join(OUT, f"train_{a.arm}.flags"), "w").write(flags + "\n")
    json.dump(dict(arm=a.arm, corpus=a.corpus, src=a.src, items=len(rows), epochs=a.epochs, bs=bs, steps=steps, batch_flags=bf, flags_from_file=adopted,
                   total=dict(st), per_org=per, by_type=dict(collections.Counter(r["t"] for r in rows))),
              open(os.path.join(OUT, f"data_{a.arm}.json"), "w"), ensure_ascii=False, indent=1)
    print(f"{a.arm}: {len(rows)} items, bs {bs} ({'train_flags_next.txt' if adopted else 'default mb8_ac'}), {a.epochs} epochs -> {steps} steps; flags: {flags}")
    if not rows:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
