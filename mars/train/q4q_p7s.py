"""P7s = P7 retrained with a SYNTHETIC-ONLY general-text replay (12-12 user decision: adapters go to private HF only when every
training text is synthetic). Identical to P7 except the replay rows whose text comes from real workspace notes (teacher_extra docs
'ws/...') are replaced, in place, by windows of synthetic replay texts (docs 'synth/...') built with the same window scheme.
Same steps (3,734), flags, seed. The anchor-KL pool (general_texts_gt400.parquet) is unchanged (KL target only, no text learned).
  data  (CPU) -> p7s/train_P7s.jsonl, data_P7s.json (counts, sha256)
  eval / drift (GPU) -> p7s/eval/res_P7.json, drift_ood.json (P7 eval code, OUTD patched)
  compare (CPU) -> p7s/compare_report.txt : P7s vs P7 on the re-used confirm set (same scoring code; equivalence check, not a new claim)
Never reads memwork/test, memwork/grade, sealed/."""
import argparse, json, os, random, sys

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
HERE = _paths.ROOT
import q4q_p7 as P7
import q4q_p6 as P6M
import mem_cdist as MC

RUN = P7.RUN; D = os.path.join(RUN, "p7s"); SEED = "p7s-synth-replay-2026-12-12"; LEN_CAP = 230
FLAGS = "--dense_bf16 --no_pad_mask --anchor_cache 32 --mb 8 --bs 16 --steps 3734 --seed 0 --save_epochs"


def build():
    import q4_lora as Q
    tok = Q.Tok(Q.MODEL); L = lambda p, y: len(tok.ids(p + y))
    J = MC.jl(MC.EXTRA); hold = set(MC.unrelated()[:200]); hd = {j["doc"] for j in J if j["text"][:900] in hold}
    real = [j["text"][:900] for j in J if not str(j["doc"]).startswith("synth")]
    syn = [j["text"][:900] for j in J if str(j["doc"]).startswith("synth") and j["doc"] not in hd and j["text"][:900] not in hold]
    base = P6M.jl(os.path.join(RUN, "p7", "train_P7.jsonl"))
    bad = [i for i, x in enumerate(base) if x["t"] == "replay" and any(x["q"] in t for t in real)]
    used = {x["q"] for x in base if x["t"] == "replay"}; random.Random(SEED).shuffle(syn); new = []
    for off in (0, 300, 600):
        for t in syn:
            if len(new) >= len(bad):
                break
            p, y = t[off:off + 160].strip(), t[off + 160:off + 280].strip()
            if p not in used and len(p) >= 80 and len(y) >= 40 and L(p, y) <= LEN_CAP:
                new.append(dict(org="general", fid=None, t="replay", q=p, a=y, prompt=p, answer=y)); used.add(p)
    assert len(new) == len(bad), (len(new), len(bad))
    rows = list(base)
    for i, x in zip(bad, new):
        rows[i] = x
    left = sum(1 for x in rows if x["t"] == "replay" and any(x["q"] in t for t in real))
    assert left == 0, left
    os.makedirs(D, exist_ok=True); sha = P6M.wjl(os.path.join(D, "train_P7s.jsonl"), rows)
    open(os.path.join(D, "train_P7s.flags"), "w").write(f"{FLAGS} --preflight 20 --preflight_mb_fallback 4 --preflight_log {os.path.join(D, 'p7s.log')}\n")
    meta = dict(arm="P7s", items=len(rows), replay=sum(x["t"] == "replay" for x in rows), replaced_real_replay=len(bad), real_replay_left=left,
                sha256=sha, base_sha256=__import__("hashlib").sha256(open(os.path.join(RUN, "p7", "train_P7.jsonl"), "rb").read()).hexdigest(),
                steps=3734, note="identical to P7 except replay rows from real workspace notes replaced by synthetic windows")
    json.dump(meta, open(os.path.join(D, "data_P7s.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(json.dumps(meta, ensure_ascii=False))


def setup():
    P7.OUTD["P7"] = D; os.makedirs(P7.P("eval"), exist_ok=True)
    return os.path.join(D, "p7_P7s", "lora")


def compare():
    """P7 scoring with labels P7 := P7s, L1f2 := P7 (comparator), L1c := P7 too (unused), B0g := B0g"""
    T = os.path.join(D, "cmp"); [os.makedirs(os.path.join(T, s, "eval"), exist_ok=True) for s in ("p4", "p5", "X")]
    links = {os.path.join(T, "p4", "eval", "res_B0g.json"): os.path.join(RUN, "p4", "eval", "res_B0g.json"),
             os.path.join(T, "p5", "eval", "res_L1f2.json"): os.path.join(RUN, "p7", "eval", "res_P7.json"),
             os.path.join(T, "p5", "eval", "res_L1c.json"): os.path.join(RUN, "p7", "eval", "res_P7.json"),
             os.path.join(T, "X", "eval", "res_P7.json"): os.path.join(D, "eval", "res_P7.json"),
             os.path.join(T, "X", "eval", "drift_ood.json"): os.path.join(D, "eval", "drift_ood.json")}
    for dst, src in links.items():
        if os.path.lexists(dst):
            os.remove(dst)
        if os.path.exists(src):
            os.symlink(src, dst)
    P7.RUN = T; P7.OUTD["P7"] = os.path.join(T, "X")
    P7.cmd_score(argparse.Namespace(dry=False))
    rep = open(os.path.join(T, "X", "eval", "report.txt"), encoding="utf-8").read()
    rep = rep.replace("P7-L1f2", "P7s-P7").replace("P7-B0g", "P7s-B0g").replace("L1f2 ", "P7   ")
    hdr = "== P7s (synthetic-only replay) vs P7 - equivalence check on the RE-USED confirm set; P7-L1c rows are a dummy (L1c := P7)\n"
    open(os.path.join(D, "compare_report.txt"), "w", encoding="utf-8").write(hdr + rep); print(hdr + rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); a = ap.parse_args()
    if a.cmd == "data":
        build()
    elif a.cmd == "eval":
        adp = setup(); assert os.path.exists(os.path.join(adp, "adapter_config.json")), adp
        P7.cmd_eval(argparse.Namespace(adapter=adp))
    elif a.cmd == "drift":
        adp = setup(); P7.cmd_drift_ood(argparse.Namespace(adapter=adp))
    elif a.cmd == "compare":
        compare()
