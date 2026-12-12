"""P8 step 2 (p8_plan.md amendment B1 + B2, registered before any F result): additive fusion F vs volume control F-vol vs P7.
  F     = P7 train file (drills + paraphrase + cross + replay) + ALL P5 L1c connect/why items (test-near + length filtered) + replay to keep 5 %
  Fvol  = P7 train file + the SAME number of extra items as repeated drills of P7 (no new format) + the same extra replay
  Both 3 epochs, mb8/bs16, seed 0, --save_epochs. Evaluation = the P7 confirm eval (re-used confirm set, labelled) + OOD drift + P7 scoring.
  compare (CPU): P7 scoring code with the arms relabelled through a symlinked tree: "P7" := F, "L1f2" := P7, "L1c" := Fvol, "B0g" := B0g
                 -> F-P7 (primary), F-Fvol (format value), per type; written to p8/F/compare_report.txt.
Never reads memwork/test, memwork/grade, sealed/ (eval/score code runs as in P7; HQ reads aggregates only)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, json, math, os, random, re, sys

HERE = _paths.ROOT
import q4q_p7 as P7
import q4q_p6 as P6M
import q4_pilot as QP
import mem_cdist as MC

RUN = P7.RUN; P8 = os.path.join(RUN, "p8"); SEED = "p8-fusion-2026-12-12"; BS = 16; EPOCHS = 3; LEN_CAP = 290
FLAGS = "--dense_bf16 --no_pad_mask --anchor_cache 32 --mb 8 --bs 16"


def build():
    import q4_lora as Q
    tok = Q.Tok(Q.MODEL); L = lambda p, y: len(tok.ids(p + y))
    base = P6M.jl(os.path.join(RUN, "p7", "train_P7.jsonl")); study = [x for x in base if x["t"] != "replay"]; rep0 = [x for x in base if x["t"] == "replay"]
    tq = {}; st = {"drop_near_test": 0, "drop_len": 0}; conn = []
    for x in P6M.jl(os.path.join(RUN, "p5", "train_L1c.jsonl")):
        o = x["org"]
        if o not in tq:
            tq[o] = QP.org_test_questions(o)
        if QP.near_test(x["q"], tq[o]):
            st["drop_near_test"] += 1; continue
        if L(x["prompt"], x["answer"]) > LEN_CAP:
            st["drop_len"] += 1; continue
        # amendment B3 (12-12 15:0x, before F training; item audit item_audit_1212.md: update 32% strict-correct with circular or
        # invented reasons, link items comparing with other organisations get invented norms): update answers keep the value only,
        # link questions about other organisations / general practice are dropped. Core values were 95-100% correct and are kept.
        if x["t"] == "update" and "이유:" in x["answer"]:
            v = x["answer"].split("이유:")[0].strip()
            x = dict(x, a=v, answer=v); st["update_reason_stripped"] = st.get("update_reason_stripped", 0) + 1
        if x["t"] == "link" and re.search(r"다른\s*(조직|기관|병원|학교|회사|곳)|타\s*(기관|조직)|일반적으로|업계|보통의", x["q"]):
            st["drop_link_other_org"] = st.get("drop_link_other_org", 0) + 1; continue
        conn.append(x)
    n_add = len(conn)
    # extra replay so that replay stays ~5 % of the larger study set (same windows scheme as P7, texts not used before)
    used = {x["q"] for x in rep0}; pool = MC.replay_pool(); random.Random(SEED + "|replay").shuffle(pool)
    n_rep = round(len(rep0) / len(study) * (len(study) + n_add)) - len(rep0); rep = []
    for off in (0, 300, 600):
        for t in pool:
            if len(rep) >= n_rep:
                break
            p, y = t[off:off + 160].strip(), t[off + 160:off + 280].strip()
            if p not in used and len(p) >= 80 and len(y) >= 40 and L(p, y) <= LEN_CAP:
                rep.append(dict(org="general", fid=None, t="replay", q=p, a=y, prompt=p, answer=y)); used.add(p)
    drills = [x for x in study if x["t"] in ("drill", "backfill_drill")]; r = random.Random(SEED + "|vol")
    vol = [dict(x, t="repeat_drill") for x in (r.sample(drills, len(drills)) * 2)[:n_add]]
    for arm, extra in (("F", conn), ("Fvol", vol)):
        rows = base + extra + rep; random.Random(SEED + arm).shuffle(rows)
        d = os.path.join(P8, arm); os.makedirs(d, exist_ok=True); sha = P6M.wjl(os.path.join(d, f"train_{arm}.jsonl"), rows)
        steps = math.ceil(EPOCHS * len(rows) / BS)
        open(os.path.join(d, f"train_{arm}.flags"), "w").write(f"{FLAGS} --steps {steps} --seed 0 --save_epochs --preflight 20 --preflight_mb_fallback 4 "
                                                               f"--preflight_log {os.path.join(d, 'p8f.log')}\n")
        comp = {}
        for x in rows:
            comp[x["t"]] = comp.get(x["t"], 0) + 1
        meta = dict(arm=arm, items=len(rows), steps=steps, epochs=EPOCHS, sha256=sha, added=n_add, extra_replay=len(rep), composition=comp, filters=st,
                    mean_answer_chars=round(sum(len(x["answer"]) for x in rows) / len(rows), 1))
        json.dump(meta, open(os.path.join(d, f"data_{arm}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(meta, ensure_ascii=False))


def setup(arm):
    P7.OUTD["P7"] = os.path.join(P8, arm); os.makedirs(P7.P("eval"), exist_ok=True)
    return os.path.join(P8, arm, f"p8_{arm}", "lora")


def compare():
    """relabelled P7 scoring: P7 := F, L1f2 := P7, L1c := Fvol (only when present), B0g := B0g"""
    T = os.path.join(P8, "cmp"); os.makedirs(os.path.join(T, "p4", "eval"), exist_ok=True); os.makedirs(os.path.join(T, "p5", "eval"), exist_ok=True)
    os.makedirs(os.path.join(T, "F", "eval"), exist_ok=True)
    links = {os.path.join(T, "p4", "eval", "res_B0g.json"): os.path.join(RUN, "p4", "eval", "res_B0g.json"),
             os.path.join(T, "p5", "eval", "res_L1f2.json"): os.path.join(RUN, "p7", "eval", "res_P7.json"),
             os.path.join(T, "p5", "eval", "res_L1c.json"): os.path.join(P8, "Fvol", "eval", "res_P7.json"),
             os.path.join(T, "F", "eval", "res_P7.json"): os.path.join(P8, "F", "eval", "res_P7.json"),
             os.path.join(T, "F", "eval", "drift_ood.json"): os.path.join(P8, "F", "eval", "drift_ood.json")}
    for dst, src in links.items():
        if os.path.lexists(dst):
            os.remove(dst)
        if os.path.exists(src):
            os.symlink(src, dst)
    P7.RUN = T; P7.OUTD["P7"] = os.path.join(T, "F")
    P7.cmd_score(argparse.Namespace(dry=False))
    rep = open(os.path.join(T, "F", "eval", "report.txt"), encoding="utf-8").read()
    rep = "\n".join(("F    " + l[5:]) if l.startswith("P7    kf_v1") else l for l in rep.split("\n"))  # the F arm's level line
    rep = rep.replace("P7-L1f2", "F-P7").replace("P7-L1c", "F-Fvol").replace("P7-B0g", "F-B0g").replace("L1f2 ", "P7   ").replace("L1c  ", "Fvol ")
    hdr = "== P8 step 2 compare (labels: F = fusion, P7 = comparator, Fvol = volume control; confirm set is RE-USED, see roadmap)\n"
    open(os.path.join(P8, "F", "compare_report.txt"), "w", encoding="utf-8").write(hdr + rep); print(hdr + rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--arm", default="F"); a = ap.parse_args()
    if a.cmd == "data":
        build()
    elif a.cmd == "eval":
        adp = setup(a.arm); assert os.path.exists(os.path.join(adp, "adapter_config.json")), adp
        P7.cmd_eval(argparse.Namespace(adapter=adp))
    elif a.cmd == "drift":
        adp = setup(a.arm); P7.cmd_drift_ood(argparse.Namespace(adapter=adp))
    elif a.cmd == "compare":
        compare()
