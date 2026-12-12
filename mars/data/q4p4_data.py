"""P4 v2 training files (memwork/strategy/p4_v2_design.md section 2/3): the 15 even synthetic orgs, one jsonl per arm,
every item wrapped in the B0g no-document prompt (q4q_b0g.G_HEAD + '질문: ' + q + '\\n' + G_ASK) as a raw "prompt" field, so
q4_lora.py train uses it verbatim (tok.pre + prompt + tok.post).  Same leak filter as q4_pilot.items_for (exact normalized test
question / none answer / char-F1 >= 0.8 vs a same-org test question).  Counts only in the stats (no question text).
  L1  <- memwork/selfstudy_qwen4/verified/selfstudy_<o>.jsonl
  L1f <- memwork/selfstudy_qwen4_fb/verified/selfstudy_<o>.jsonl   (quality lane, q4q_factbind.py)
  python q4p4_data.py [--arms L1,L1f] [--epochs 3 --bs 8] -> ~/eag_runs/q4lora/p4/train_<arm>.jsonl + data_stats.json (steps = L1 budget)"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, json, math, os
import mem_cdist as MC
import q4_pilot as QP
import q4q_b0g as B

HERE = _paths.ROOT; OUT = _paths.xp("~/eag_runs/q4lora/p4")
SRC = dict(L1=os.path.join(HERE, "memwork", "selfstudy_qwen4", "verified"), L1f=os.path.join(HERE, "memwork", "selfstudy_qwen4_fb", "verified"))
ORGS = [f"s{i:03d}" for i in range(0, 30, 2)]


def build(arm, tq):
    rows, st = [], collections.Counter(); per = {}
    for o in ORGS:
        fn = os.path.join(SRC[arm], f"selfstudy_{o}.jsonl")
        if not os.path.exists(fn):
            st["missing_orgs"] += 1; per[o] = None; continue
        tqo = QP.org_test_questions(o); c = collections.Counter()
        for l in open(fn, encoding="utf-8"):
            if not l.strip():
                continue
            j = json.loads(l); c["read"] += 1
            if MC.nrm(j["q"]) in tq or str(j["a"]).strip().startswith(MC.STRONG_NONE):
                c["dropped_exact_or_none"] += 1; continue
            if QP.near_test(j["q"], tqo):
                c["dropped_near_test"] += 1; continue
            rows.append(dict(org=o, t=j.get("t"), q=j["q"], prompt=B.G_HEAD + "질문: " + j["q"] + "\n" + B.G_ASK, answer=str(j["a"]).strip()))
            c["used"] += 1
        per[o] = dict(c); st.update(c)
    return rows, dict(st), per


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="L1,L1f"); ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs", type=int, default=8); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); tq = {MC.nrm(r["q"]) for r in MC.test_qs(MC.ORGS)}; S = dict(orgs=ORGS, prompt=dict(head=B.G_HEAD, ask=B.G_ASK), arms={})
    for arm in a.arms.split(","):
        rows, st, per = build(arm, tq)
        with open(os.path.join(OUT, f"train_{arm}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        S["arms"][arm] = dict(total=st, per_org=per, by_type=dict(collections.Counter(r["t"] for r in rows)))
        print(arm, st)
    if "L1" in S["arms"]:
        S["steps"] = math.ceil(a.epochs * S["arms"]["L1"]["total"].get("used", 0) / a.bs); S["bs"] = a.bs; S["epochs"] = a.epochs
        print("steps (L1 budget, used for every arm):", S["steps"])
    json.dump(S, open(os.path.join(OUT, "data_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
