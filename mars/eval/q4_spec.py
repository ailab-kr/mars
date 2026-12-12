"""P3 specificity diagnosis (CPU, from ~/eag_runs/q4lora/pilot/res_<arm>.json):
(1) pairing / domain similarity of trained vs control orgs (manifest; doc word-vocab Jaccard; paired gold-answer char-F1)
(2) strict key-fact metric: numbers / times / dates / codes of the gold answer present in the generated answer
(3) wrong-org swap: answers scored against the paired org's gold (same set/type/rank) vs their own gold
(4) side-by-side examples
Primary: org-specific gain = (arm - B0) on trained orgs minus (arm - B0) on the paired control org, per pair, mean with t-CI
over the 3 org pairs (df 2) - wide by construction.  Overlap-excluded rows (q4_pilot.overlap_excluded) are dropped.
  python q4_spec.py   -> prints + ~/eag_runs/q4lora/pilot/spec.json"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import collections, json, os, re, sys

HERE = _paths.ROOT
import mem_cdist as MC
import q4_pilot as QP

OUT = QP.OUT; PAIRS = list(zip(QP.TRAINED, QP.CONTROL))
KEY = re.compile(r"[A-Za-z]*-?\d[\d.,:/~\-]*\s*(?:시|분|일|월|년|명|개|건|회|원|만원|%|층|번|호|km|kg|L|ml|mm|cm)?|[A-Z]{2,}[A-Za-z\-]*")


def keyfacts(t):
    return sorted({re.sub(r"\s+", "", m.group(0)).strip(".,") for m in KEY.finditer(t) if re.search(r"[0-9A-Z]", m.group(0))} - {""})


def kf_hit(ans, gold):
    ks = keyfacts(gold)
    if not ks:
        return None
    a = re.sub(r"\s+", "", ans)
    return sum(k in a for k in ks) / len(ks)


def charf1(ans, gold):
    return MC.gen_scores(ans, gold)["charf1_all"]


def first_sentence(ans):
    """length control: first non-empty line, markdown stripped, cut at the first sentence end"""
    t = next((l for l in ans.split("\n") if l.strip() and not set(l.strip()) <= set("#-*|= ")), "")
    t = re.sub(r"[*#`>]|^\s*[-\d.]+\s", "", t).strip()
    m = re.search(r"(.+?(?:니다|어요|아요|다|요)[.!?])", t)
    return m.group(1) if m else t


def char_recall(ans, gold):
    a, g = collections.Counter(MC.nrm(ans).replace(" ", "")), collections.Counter(MC.nrm(gold).replace(" ", ""))
    return sum((a & g).values()) / max(1, sum(g.values()))


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def tci(d):
    """mean and 95% t-interval over org pairs"""
    d = [v for v in d if v is not None]; n = len(d)
    if n < 2:
        return dict(mean=d[0] if d else None, n=n)
    m = sum(d) / n; sd = (sum((v - m) ** 2 for v in d) / (n - 1)) ** 0.5; t = {2: 4.303, 3: 3.182, 4: 2.776}.get(n - 1, 2.0)
    return dict(mean=round(m, 4), lo=round(m - t * sd / n ** 0.5, 4), hi=round(m + t * sd / n ** 0.5, 4), per_pair=[round(v, 4) for v in d], n=n)


def main():
    R = {a: json.load(open(os.path.join(OUT, f"res_{a}.json"), encoding="utf-8")) for a in ("B0", "B1", "B2", "L1", "L1_RAG", "L2")
         if os.path.exists(os.path.join(OUT, f"res_{a}.json"))}
    ex, _ = QP.overlap_excluded(R["B0"]["rows"])
    rows = {a: [r for r in v["rows"] if (r["org"], MC.nrm(r["q"])) not in ex] for a, v in R.items()}
    out = dict(arms=list(R), excluded=len(ex))
    # (1) pairing / similarity
    M = json.load(open(os.path.join(MC.SYN, "manifest.json"), encoding="utf-8"))
    meta = {o: M.get(f"{o}_0.md") for o in QP.TRAINED + QP.CONTROL}
    vocab = {o: set(re.findall(r"[가-힣A-Za-z0-9]{2,}", " ".join(MC.docs_of(o)))) for o in meta}
    jac = lambda a, b: round(len(vocab[a] & vocab[b]) / len(vocab[a] | vocab[b]), 3)
    golds = collections.defaultdict(list)
    for r in rows["B0"]:
        golds[r["org"]].append(r["a"])
    cross_gold = lambda a, b: round(mean([max(charf1(x, y) for y in golds[b]) for x in golds[a]]), 3)
    out["pairs"] = [dict(trained=t, control=c, meta_t=meta[t], meta_c=meta[c], doc_vocab_jaccard=jac(t, c),
                         gold_best_charf1_t_vs_c=cross_gold(t, c), gold_best_charf1_t_vs_t2=cross_gold(t, QP.TRAINED[(QP.TRAINED.index(t) + 1) % 3]))
                    for t, c in PAIRS]
    # (2) metrics per arm x org
    def org_metrics(rs):
        hard = [r for r in rs if r["type"] in QP.HARD]
        return dict(n=len(rs), fact_f1=mean([r["gen"]["fact_f1"] for r in rs]), contain=mean([r["gen"]["contain"] for r in rs]),
                    keyfact=mean([kf_hit(r["gen"]["ans"], r["a"]) for r in rs]), n_keyfact=sum(kf_hit(r["gen"]["ans"], r["a"]) is not None for r in rs),
                    ll=mean([r["ll"] for r in rs]), hard_fact_f1=mean([r["gen"]["fact_f1"] for r in hard]),
                    ans_len=mean([len(r["gen"]["ans"]) for r in rs]))
    EV = {(r["set"], r["org"], r["q"]): r for r in QP.rows_pilot()}

    def length_ctrl(rs):
        f1s, rec, hard_first, kw = [], [], [], []
        for r in rs:
            src = EV.get((r["set"], r["org"], r["q"]), dict(a=r["a"], ev="")); fs = first_sentence(r["gen"]["ans"])
            v = MC.fact_scores(fs, src, src.get("ev", ""))["fact_f1"]; f1s.append(v)
            if r["type"] in QP.HARD:
                hard_first.append(v)
            rec.append(char_recall(r["gen"]["ans"], r["a"])); kw.append(r["gen"].get("fact_kw"))
        return dict(first_fact_f1=mean(f1s), hard_first_fact_f1=mean(hard_first), gold_char_recall=mean(rec), fact_kw=mean(kw),
                    first_len=mean([len(first_sentence(r["gen"]["ans"])) for r in rs]))

    per = {a: {o: dict(org_metrics(x := [r for r in rs if r["org"] == o]), **length_ctrl(x)) for o in QP.TRAINED + QP.CONTROL} for a, rs in rows.items()}
    out["per_org"] = per
    KS = ("fact_f1", "hard_fact_f1", "first_fact_f1", "hard_first_fact_f1", "keyfact", "contain", "gold_char_recall", "fact_kw", "ll", "ans_len", "first_len")
    agg = lambda a, orgs, k: mean([per[a][o][k] for o in orgs])
    out["table"] = {a: {f"{g}_{k}": round(agg(a, orgs, k), 4) if agg(a, orgs, k) is not None else None
                        for g, orgs in (("trained", QP.TRAINED), ("control", QP.CONTROL)) for k in KS}
                    for a in rows}
    # primary: org-specific gain per pair
    out["specific_gain_vs_B0"] = {a: {k: tci([(per[a][t][k] - per["B0"][t][k]) - (per[a][c][k] - per["B0"][c][k]) for t, c in PAIRS])
                                      for k in ("fact_f1", "hard_fact_f1", "first_fact_f1", "keyfact", "contain", "gold_char_recall", "ll")}
                                  for a in rows if a != "B0"}
    # L1_RAG vs B2 (same retrieved passages): per-pair difference on trained orgs, and the same on control orgs
    if "L1_RAG" in rows and "B2" in rows:
        out["L1RAG_minus_B2"] = {g: {k: tci([per["L1_RAG"][o][k] - per["B2"][o][k] for o in orgs])
                                     for k in ("fact_f1", "first_fact_f1", "keyfact", "contain", "gold_char_recall")}
                                 for g, orgs in (("trained", QP.TRAINED), ("control", QP.CONTROL))}
    # (3) wrong-org swap: pair rows by (set, type, rank) between trained org t and control org c
    def keyed(rs, o):
        d, cnt = {}, collections.Counter()
        for r in rs:
            if r["org"] == o:
                k = (r["set"], r["type"]); d[k + (cnt[k],)] = r; cnt[k] += 1
        return d
    sw = {}
    for a, rs in rows.items():
        own, swap, kown, kswap = [], [], [], []
        for t, c in PAIRS:
            for direction in ((t, c), (c, t)):
                A, B = keyed(rs, direction[0]), keyed(rs, direction[1])
                for k, r in A.items():
                    if k in B:
                        own.append(charf1(r["gen"]["ans"], r["a"])); swap.append(charf1(r["gen"]["ans"], B[k]["a"]))
                        kown.append(kf_hit(r["gen"]["ans"], r["a"])); kswap.append(kf_hit(r["gen"]["ans"], B[k]["a"]))
        sw[a] = dict(n=len(own), charf1_own=round(mean(own), 4), charf1_swapped=round(mean(swap), 4),
                     keyfact_own=round(mean(kown), 4), keyfact_swapped=round(mean(kswap), 4))
    out["swap"] = sw
    # (4) examples: 5 trained (HARD first) + 5 control, same rows across B1 / L1
    ex_rows = []
    if "L1" in rows:
        idx = {a: {(r["org"], r["q"]): r for r in rs} for a, rs in rows.items()}
        cand_t = [r for r in rows["L1"] if r["trained"] and r["type"] in QP.HARD][::7][:5]
        cand_c = [r for r in rows["L1"] if not r["trained"]][::23][:5]
        for r in cand_t + cand_c:
            k = (r["org"], r["q"])
            ex_rows.append(dict(org=r["org"], trained=r["trained"], type=r["type"], q=r["q"], gold=r["a"],
                                **{a: idx[a][k]["gen"]["ans"][:160] for a in ("B1", "B2", "L1", "L1_RAG", "L2") if a in idx and k in idx[a]}))
    out["examples"] = ex_rows
    fn = os.path.join(OUT, "spec.json"); json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out.get(k) for k in ("table", "specific_gain_vs_B0", "L1RAG_minus_B2", "swap")}, ensure_ascii=False))
    for e in ex_rows:
        print(json.dumps(e, ensure_ascii=False))
    print("->", fn)


if __name__ == "__main__":
    main()
