"""J1 evaluation (docs/strategy/j1_plan.md, pre-registered 12-13 before any J1 model output). Wraps existing code, edits none of it.
  r1gen   (GPU) R1 set (unchanged, r1/r1set.jsonl) answered by P7J through q4q_r1run gen. P7J is run under q4q_r1run's spare arm
                slot "F" (ADAPTERS["F"] := j1/p7_P7J/lora, output dir := j1/r1); B0g / P7 predictions are linked from r1/ (same greedy
                setup, no rerun).
  r1score (CPU) q4q_r1run score in j1/r1 (pairs F-B0g, F-P7 there read as P7J-B0g, P7J-P7) + j1/verdict.json by the J1 rule.
  eval / drift (GPU) confirm-set eval + OOD drift of P7J (q4q_p7 code, output dir j1/)
  compare (CPU) memory retention P7J vs P7s on the re-used confirm set (P7 scoring code with labels P7 := P7J, L1f2 := P7s).
Never reads memwork/test, memwork/grade, sealed/."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap
import argparse, json, os, sys

RUN = os.path.join(os.path.expanduser(os.environ.get("MARS_RUNS", "~/eag_runs/q4lora")))
J = os.path.join(RUN, "j1"); ADP = os.path.join(J, "p7_P7J", "lora")
RULE = dict(ts_gain=0.15, fs_tol=0.05, us_tol=0.05, mem_tol=-0.02)


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    if os.path.exists(src):
        os.symlink(src, dst)


def r1_setup():
    import q4q_r1run as RR
    RR.ADAPTERS["F"] = ADP; RR.OUTD["R1"] = os.path.join(J, "r1"); os.makedirs(RR.OUTD["R1"], exist_ok=True)
    for arm in ("B0g", "P7"):
        for suf in (".jsonl", ".meta.json"):
            link(os.path.join(RUN, "r1", f"pred_{arm}{suf}"), os.path.join(RR.OUTD["R1"], f"pred_{arm}{suf}"))
    return RR


def verdict():
    S = json.load(open(os.path.join(J, "r1", "score.json"), encoding="utf-8"))
    L, D = S["levels"], S["diff"]; ts = D["F-P7|task_success"]
    mem = None
    cp = os.path.join(J, "compare.json")
    if os.path.exists(cp):
        mem = json.load(open(cp))["v2_P7J_minus_P7s"]
    c = {"1_task_success_P7J-P7": dict(est=ts["est"], lo95=ts["org_lo95"], ok=ts["est"] >= RULE["ts_gain"] and ts["org_lo95"] > 0),
         "2_false_stop_P7J<=B0g+5p": dict(P7J=L["F"]["false_stop"], B0g=L["B0g"]["false_stop"], ok=L["F"]["false_stop"] <= L["B0g"]["false_stop"] + RULE["fs_tol"]),
         "3_unnecessary_search_P7J<=B0g+5p": dict(P7J=L["F"]["unnecessary_search"], B0g=L["B0g"]["unnecessary_search"],
                                                  ok=L["F"]["unnecessary_search"] <= L["B0g"]["unnecessary_search"] + RULE["us_tol"]),
         "4_memory_v2_P7J-P7s>=-2p": dict(est=mem, ok=(mem is not None and mem >= RULE["mem_tol"]))}
    ok = all(v["ok"] for v in c.values())
    out = dict(rule="docs/strategy/j1_plan.md section 4 (all four)", criteria=c, success=ok,
               levels={"B0g": L["B0g"], "P7": L["P7"], "P7J": L["F"]}, note="arm F in j1/r1/score.json = P7J")
    json.dump(out, open(os.path.join(J, "verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def p7_setup():
    import q4q_p7 as P7
    P7.OUTD["P7"] = J; os.makedirs(P7.P("eval"), exist_ok=True)
    return P7


def compare():
    import q4q_p7 as P7
    T = os.path.join(J, "cmp"); [os.makedirs(os.path.join(T, s, "eval"), exist_ok=True) for s in ("p4", "p5", "X")]
    links = {os.path.join(T, "p4", "eval", "res_B0g.json"): os.path.join(RUN, "p4", "eval", "res_B0g.json"),
             os.path.join(T, "p5", "eval", "res_L1f2.json"): os.path.join(RUN, "p7s", "eval", "res_P7.json"),
             os.path.join(T, "p5", "eval", "res_L1c.json"): os.path.join(RUN, "p7s", "eval", "res_P7.json"),
             os.path.join(T, "X", "eval", "res_P7.json"): os.path.join(J, "eval", "res_P7.json"),
             os.path.join(T, "X", "eval", "drift_ood.json"): os.path.join(J, "eval", "drift_ood.json")}
    for dst, src in links.items():
        link(src, dst)
    P7.RUN = T; P7.OUTD["P7"] = os.path.join(T, "X")
    P7.cmd_score(argparse.Namespace(dry=False))
    rep = open(os.path.join(T, "X", "eval", "report.txt"), encoding="utf-8").read()
    rep = rep.replace("P7-L1f2", "P7J-P7s").replace("P7-B0g", "P7J-B0g").replace("L1f2 ", "P7s  ")
    hdr = "== P7J vs P7s - memory retention on the RE-USED confirm set (equivalence check); P7-L1c rows are a dummy (L1c := P7s)\n"
    open(os.path.join(J, "compare_report.txt"), "w", encoding="utf-8").write(hdr + rep); print(hdr + rep)
    v = None
    for line in rep.splitlines():
        if line.strip().startswith("P7J-P7s|v2 "):
            v = float(line.split()[1]) / 100
    json.dump(dict(v2_P7J_minus_P7s=v), open(os.path.join(J, "compare.json"), "w"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "r1gen":
        RR = r1_setup(); assert os.path.exists(os.path.join(ADP, "adapter_config.json")), ADP
        sys.argv = [sys.argv[0], "gen", "--arms", "F"] + sys.argv[2:]; RR.main()
    elif cmd == "r1score":
        RR = r1_setup(); sys.argv = [sys.argv[0], "score"]; RR.main(); verdict()
    elif cmd == "verdict":
        verdict()
    elif cmd == "eval":
        P7 = p7_setup(); P7.cmd_eval(argparse.Namespace(adapter=ADP))
    elif cmd == "drift":
        P7 = p7_setup(); P7.cmd_drift_ood(argparse.Namespace(adapter=ADP))
    elif cmd == "compare":
        compare()
    else:
        sys.exit(__doc__)
