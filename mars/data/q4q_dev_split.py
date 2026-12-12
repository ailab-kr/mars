"""Fixed DEV subset for autonomous iteration rounds (12-11), disjoint from the confirmatory eval rows.
Confirm = the 2,340 test rows (q4q_p4eval.rows_all: mem_cdist.test_qs, 30 orgs) -> only for pre-registered verdicts.
Dev     = held-out self-generated items of the 15 TRAINED orgs (memwork/selfstudy_qwen4_fb2/verified, vLLM, document-grounded):
          per org, 12 single-fact facts with >= 3 verified items (seeded); ONE item per fact is held out, preferring the most
          test-like forms (vague > keyword > para > direct > cloze > reverse). The other items of that fact stay trainable, so dev
          measures recall of a studied fact under an unseen phrasing (same idea as the confirm set, different questions).
          Dropped if the question equals / is near a test question (QP.near_test) or repeats another item's question.
Rules: future training files must exclude dev items (q4q_p5_data.py --exclude_dev); adapters trained on fb2 WITHOUT that
exclusion (P5 L1f2, L1c) have seen the dev items -> dev is NOT valid for them. Never reads memwork/test, memwork/grade, sealed/.
Dev has no control orgs: report adapter - B0g on dev rows (B0g floor on the same rows) and keep control subtraction for confirm.
  python q4q_dev_split.py   -> ~/eag_runs/q4lora/dev/dev_v1.jsonl + dev_v1.json (ids, sha, counts)"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import collections, hashlib, json, os, random, sys

HERE = _paths.ROOT
import mem_cdist as MC
import q4_pilot as QP

SRC = os.path.join(HERE, "memwork", "selfstudy_qwen4_fb2", "verified"); OUT = _paths.xp("~/eag_runs/q4lora/dev")
ORGS = [f"s{2 * k:03d}" for k in range(15)]; PER_ORG = 12; SEED = "eag-dev-v1-2026-12-11"
PREF = ["vague", "keyword", "para", "direct", "cloze", "reverse"]


def main():
    os.makedirs(OUT, exist_ok=True); tq = {MC.nrm(r["q"]) for r in MC.test_qs(MC.ORGS)}; dev, st = [], collections.Counter()
    for o in ORGS:
        items = [json.loads(l) for l in open(os.path.join(SRC, f"selfstudy_{o}.jsonl"), encoding="utf-8") if l.strip()]
        tqo = QP.org_test_questions(o); seen = collections.Counter(MC.nrm(j["q"]) for j in items); F = collections.defaultdict(list)
        for j in items:
            if j.get("form") != "cross" and len(j.get("f") or []) == 1:
                F[j["f"][0]].append(j)
        facts = sorted(k for k, v in F.items() if len(v) >= 3); random.Random(f"{SEED}|{o}").shuffle(facts); n = 0
        for k in facts:
            if n >= PER_ORG:
                break
            cand = sorted(F[k], key=lambda j: (PREF.index(j["form"]) if j["form"] in PREF else 99, j["i"]))
            for j in cand:
                q = MC.nrm(j["q"])
                if q in tq or QP.near_test(j["q"], tqo):
                    st["drop_near_test"] += 1; continue
                if seen[q] > 1:
                    st["drop_dup_q"] += 1; continue
                dev.append(dict(org=o, i=j["i"], form=j["form"], t=j.get("t"), q=j["q"], a=j["a"], f=j["f"], kf=j.get("kf"))); n += 1; break
        st[f"facts_{o}"] = n
    fn = os.path.join(OUT, "dev_v1.jsonl")
    with open(fn, "w", encoding="utf-8") as f:
        for d in dev:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(open(fn, "rb").read()).hexdigest()
    meta = dict(name="dev_v1", created=__import__("time").strftime("%F %T"), seed=SEED, n=len(dev), per_org=PER_ORG, src=SRC, sha256=sha,
                by_form=dict(collections.Counter(d["form"] for d in dev)), stats=dict(st),
                exclude_key="(org, i) and normalized q", note=__doc__.split("Rules:")[1].strip())
    json.dump(meta, open(os.path.join(OUT, "dev_v1.json"), "w"), ensure_ascii=False, indent=1)
    print(f"dev_v1: {len(dev)} items over {len({d['org'] for d in dev})} orgs, forms {meta['by_form']}, sha256 {sha[:16]}, {dict((k, v) for k, v in st.items() if k.startswith('drop'))}")


if __name__ == "__main__":
    main()
