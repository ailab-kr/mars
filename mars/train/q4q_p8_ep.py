"""P8 step 0 (pre-registered 12-12 ~07:00 in memwork/strategy/p8_plan.md): evaluate the saved P7 epoch checkpoints (ep1, ep2)
with exactly the P7 confirm eval + OOD drift probe + P7 scoring, each into ~/eag_runs/q4lora/p8/ep{n} (P7 outputs untouched).
usage: python q4q_p8_ep.py eval|drift|score --ep 1"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, os, sys
import q4q_p7 as P7

ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--ep", type=int, required=True); a = ap.parse_args()
P7.OUTD["P7"] = os.path.join(P7.RUN, "p8", f"ep{a.ep}"); os.makedirs(P7.P("eval"), exist_ok=True)
adp = os.path.join(P7.RUN, "p7", "p7_P7", f"lora_ep{a.ep}")
ns = argparse.Namespace(adapter=adp, dry=False, now="", p6_score="", orgs=",".join(P7.ORGS), arm="")
{"eval": P7.cmd_eval, "drift": P7.cmd_drift_ood, "score": P7.cmd_score}[a.cmd](ns)
