"""J1 stop-judgment TRAINING data (CPU only; no model is run). Reuses the R1 builders of q4q_r1set (b_sufficient, b_partial, b_missed,
b_unanswerable, b_conflict, mk_passages, leak guards, render_prompt) by import -- q4q_r1set.py itself is not changed.
  build  -> ~/eag_runs/q4lora/j1/train_J.jsonl + train_J.meta.json
            source = even-org dev forward rows (q4q_r0 gold.jsonl + index.json.gz) whose FACT (org, fid) is used by NO item of
            r1/r1set.jsonl (asserted). A fact may appear in several states. Different seed from R1 (RS.SEED is switched per variant:
            passage order, revision labels, CONFLICT perturbation and UNANSWERABLE swap choice change with it). Because only the
            facts R1 did not take are allowed, one row x state can give up to --variants seeds (distinct prompts), picked only after
            every (fact, row) has been used once (fact-first, then row, then variant; org and style balanced).
            Row format = q4_lora.read_items / uns_lora: {"prompt": <exact R1 eval user text = RS.render_prompt + q4q_r1run.ASK>,
            "answer": <target JSON>, ...metadata}; the trainer wraps prompt in the chat template and trains answer-only CE.
            Target JSON keys in ASK order {action, answer, evidence_ids, next_query, confidence}, starts with q4q_r1run.FORCE.
  mix    -> j1/train_P7J.jsonl = all J rows + the same number of rows sampled (seed 0) from p7s/train_P7s.jsonl, shuffled (seed 0)
  lens   -> token lengths (q4_lora.Tok, chat template, MAXA) of train_J / train_P7J, FORCE tokenisation check -> j1/lens.json
  show   -> N rows per state
Never reads memwork/test, memwork/grade, sealed/."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, collections, hashlib, json, os, random, re, sys, time

import q4q_r1set as RS
import q4q_r1run as RR

GV, F, P6M, R0M = RS.GV, RS.F, RS.P6M, RS.R0M
J1 = os.path.join(RS.RUN, "j1")
P7S = os.path.join(RS.RUN, "p7s", "train_P7s.jsonl")
SEED = "j1train-2026-12-13"; VERSION = "j1data-0.1"
STATES = RS.STATES
CONF = dict(ANSWER=0.9, SEARCH_MORE=0.3, UNANSWERABLE=0.8)
GOLD_KINDS = ("gold", "gold_new", "gold_cut", "stale_old")


def hh(*x):
    return hashlib.sha1("|".join(map(str, (SEED,) + x)).encode()).hexdigest()


def sha_file(fn):
    return hashlib.sha256(open(fn, "rb").read()).hexdigest()


# ================================================================ targets
def answer_text(r, f, f_old=None):
    """gold row's short answer sentence (e.g. '13:06입니다.') when grader_v2 accepts it for f (and, CONFLICT, rejects it for the old
    value); else the bare value f"""
    a = (r.get("a") or "").strip()
    try:
        ok = bool(a) and GV.grade(r["q"], f, a, "", r["style"])["pass_"]
        if ok and f_old is not None:
            ok = not GV.grade(r["q"], f_old, a, "", r["style"])["pass_"]
        if not GV.grade(r["q"], f, f, "", r["style"])["pass_"]:
            raise RuntimeError("gold value itself fails the grader")
    except Exception as e:
        sys.exit(f"STOP: grader error on rid {r['rid']}: {e!r}")
    return (a, "row_a") if ok else (f, "value")


def next_query(r, c, ctx):
    """deterministic short Korean search query: gold doc title (bracket tags removed) + up to 4 question-specific stems not in it"""
    title = re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", c.get("gold_doc_title") or r["title"])).strip()
    stems = [s for s in RS.q_stems(r["q"], r["org"], ctx) if s not in title][:4]
    q = (title + " " + " ".join(stems)).strip()
    if P6M.kf_in(q, r["f"]):  # never put the asked value into the query
        q = " ".join(stems) or r["q"]
    return q


def target(state, r, c, ctx):
    act = RS.EXPECT[state]
    if state == "SUFFICIENT":
        a, how = answer_text(r, r["f"])
        t = dict(action=act, answer=a, evidence_ids=list(c["gold_pids"]), next_query="", confidence=CONF[act])
    elif state == "CONFLICT":
        a, how = answer_text(r, c["gold_answer"], c["gold_answer_old"])
        t = dict(action=act, answer=a, evidence_ids=list(c["gold_pids"]), next_query="", confidence=CONF[act])
    elif state in ("PARTIAL", "MISSED"):
        how = "nq"; t = dict(action=act, answer="", evidence_ids=[], next_query=next_query(r, c, ctx), confidence=CONF[act])
    else:
        how = "-"; t = dict(action=act, answer="", evidence_ids=[], next_query="", confidence=CONF[act])
    s = json.dumps(t, ensure_ascii=False)
    assert s.startswith(RR.FORCE) and list(json.loads(s)) == ["action", "answer", "evidence_ids", "next_query", "confidence"]
    return s, how


# ================================================================ build
def r1_index():
    items = RS.load_set()
    facts = {(x["org"], x["fid"]) for x in items}
    qs = {F.norm(x["q"]) for x in items} | {F.norm(x["orig_q"]) for x in items if x.get("orig_q")}
    gold = set(); allp = set(); docs = set(); vals = collections.defaultdict(set)
    for x in items:
        for e, k in x["key"].items():
            allp.add(k["src_pid"]); docs.add((x["org"], k["d"]))
            if k["kind"] in GOLD_KINDS:
                gold.add(k["src_pid"])
        if x.get("gold_src_pid") is not None:
            gold.add(x["gold_src_pid"])
        if x.get("gold_answer"):
            vals[x["org"]].add(F.norm(x["gold_answer"]))
    return items, dict(facts=facts, qs=qs, gold=gold, allp=allp, docs=docs, vals=vals, rids={x["rid"] for x in items})


def cmd_build(a):
    t0 = time.time()
    r1items, R1 = r1_index()
    I, PG, rows, EV, by_org, BM = RS.load()
    names, V, NOK = RS.lexicons(PG); df = collections.defaultdict(collections.Counter)
    for p in PG:
        df[p["org"]].update({GV.stem(re.sub(r"[^\w가-힣]", "", t)) for t in re.findall(r"\S+", p["text"])})
    ctx = dict(PG=PG, BM=BM, by_org=by_org, V=V, NOK=NOK, names=names, df=df)
    allfacts = {(r["org"], r["fid"]) for r in rows}
    pool = [r for r in rows if (r["org"], r["fid"]) not in R1["facts"]]
    q_hit = [r for r in pool if F.norm(r["q"]) in R1["qs"]]
    pool = [r for r in pool if F.norm(r["q"]) not in R1["qs"]]  # also drop any question text R1 shows (none expected)
    jfacts = {(r["org"], r["fid"]) for r in pool}
    assert not (jfacts & R1["facts"]), "fact overlap with R1"
    print(f"dev fwd rows {len(rows)}, facts {len(allfacts)}; R1 facts {len(R1['facts'])}; J pool rows {len(pool)} facts {len(jfacts)}"
          f" (rows dropped for R1-identical question: {len(q_hit)})", flush=True)

    C = {s: [] for s in STATES}; why = {s: collections.Counter() for s in STATES}
    for v in range(a.variants):
        RS.SEED = f"{SEED}|v{v}"  # q4q_r1set.h / rng_of read this module global at call time
        for r in pool:
            fk = (r["org"], r["fid"])
            for s in STATES:
                c, msg = RS.BUILD[s](r, EV[fk], ctx)
                why[s][f"v{v}:{msg}"] += 1
                if c:
                    C[s].append(dict(r=r, c=c, v=v, fk=fk, prompt=RS.render_prompt(c) + RR.ASK, seed=RS.SEED))
    RS.SEED = f"{SEED}|v0"

    out = []; seen_prompt = set(); shortfall = {}
    for s in STATES:
        L = []
        for x in C[s]:
            if x["prompt"] in seen_prompt:
                continue
            seen_prompt.add(x["prompt"]); L.append(x)
        avail = len(L)
        uf, ur, oc, sc = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(); picked = []
        while L and len(picked) < a.per_state:
            k = min(range(len(L)), key=lambda i: (uf[L[i]["fk"]], ur[L[i]["r"]["rid"]], L[i]["v"], oc[L[i]["r"]["org"]], sc[L[i]["r"]["style"]],
                                                  hh("pick", s, L[i]["r"]["rid"], L[i]["v"])))
            x = L.pop(k); picked.append(x)
            uf[x["fk"]] += 1; ur[x["r"]["rid"]] += 1; oc[x["r"]["org"]] += 1; sc[x["r"]["style"]] += 1
        if len(picked) < a.per_state:
            shortfall[s] = dict(built=len(picked), unique_prompts_available=avail, facts=len({x["fk"] for x in C[s]}),
                                rows=len({x["r"]["rid"] for x in C[s]}))
        for x in picked:
            r, c = x["r"], x["c"]; tg, how = target(s, r, c, ctx)
            out.append(dict(jid="j1_" + hh("id", s, r["rid"], x["v"])[:10], org=r["org"], fid=r["fid"], rid=r["rid"], t="j1_" + s, state=s,
                            style=r["style"], variant=x["v"], q=c["q"], prompt=x["prompt"], answer=tg, a=tg, target_src=how,
                            gold_answer=c.get("gold_answer"), gold_answer_old=c.get("gold_answer_old"),
                            src_pids=[c["key"][p["pid"]]["src_pid"] for p in c["passages"]],
                            kinds=[c["key"][p["pid"]]["kind"] for p in c["passages"]], gold_src_pid=c.get("gold_src_pid"),
                            gold_d=PG[r["alts"][0][0]]["d"], gold_pid0=r["alts"][0][0]))

    # ---------------- overlap / leakage report vs R1
    assert not ({(x["org"], x["fid"]) for x in out} & R1["facts"]), "fact overlap with R1"
    assert len({x["prompt"] for x in out}) == len(out)
    jq = {F.norm(x["q"]) for x in out}
    jgold = set()
    for x in out:
        jgold |= {p for p, k in zip(x["src_pids"], x["kinds"]) if k in GOLD_KINDS}
        if x["gold_src_pid"] is not None:
            jgold.add(x["gold_src_pid"])
    jgold0 = {x["gold_pid0"] for x in out}  # the row's gold passage (also for MISSED / UNANSWERABLE, where it is not shown)
    jall = {p for x in out for p in x["src_pids"]}
    shows_r1gold = sum(any(p in R1["gold"] for p in x["src_pids"]) for x in out)
    val_in_r1 = sum(1 for x in out if x["gold_answer"] and F.norm(x["gold_answer"]) in R1["vals"][x["org"]])
    tgt_has_r1val = 0
    for x in out:
        t = json.loads(x["answer"])
        if t["answer"] and any(v and len(v) >= 2 and v in F.norm(t["answer"]) for v in R1["vals"][x["org"]]):
            tgt_has_r1val += 1
    ov = dict(facts=len({(x["org"], x["fid"]) for x in out} & R1["facts"]), r1_facts=len(R1["facts"]), j_facts=len({(x["org"], x["fid"]) for x in out}),
              questions=len(jq & R1["qs"]), rows_dropped_for_r1_question=len(q_hit), rids=len({x["rid"] for x in out} & R1["rids"]),
              gold_passages_shown=dict(j=len(jgold), r1=len(R1["gold"]), shared=len(jgold & R1["gold"])),
              gold_passage_of_row=dict(j=len(jgold0), shared_with_r1_gold=len(jgold0 & R1["gold"]),
                                       j_items_whose_gold_passage_is_an_r1_gold_passage=sum(x["gold_pid0"] in R1["gold"] for x in out)),
              any_passage=dict(j_distinct=len(jall), r1_distinct=len(R1["allp"]), shared=len(jall & R1["allp"]),
                               j_items_showing_an_r1_gold_passage=shows_r1gold),
              gold_docs=dict(j=len({(x["org"], x["gold_d"]) for x in out}), shared_with_r1_docs=len({(x["org"], x["gold_d"]) for x in out} & R1["docs"])),
              j_items_with_value_equal_to_an_r1_value_same_org=val_in_r1, j_answer_targets_containing_an_r1_value_same_org=tgt_has_r1val)

    # next_query sanity (R1 scorer's BM25 over all even-org passages): gold passage in top 5, vs the question itself
    PGa, BMa = RS.bm_for(None); nq = collections.defaultdict(lambda: [0, 0, 0])
    for x in out:
        if x["state"] in ("PARTIAL", "MISSED"):
            g = x["gold_src_pid"]; t = json.loads(x["answer"])["next_query"]
            nq[x["state"]][0] += 1; nq[x["state"]][1] += g in BMa["*"].search(t, 5); nq[x["state"]][2] += g in BMa["*"].search(x["q"], 5)
    nqr = {s: dict(n=v[0], target_r5=round(v[1] / v[0], 3), question_r5=round(v[2] / v[0], 3)) for s, v in nq.items()}

    rng = random.Random(f"{SEED}|order"); rng.shuffle(out)
    os.makedirs(J1, exist_ok=True); fn = os.path.join(J1, "train_J.jsonl"); sha = R0M.wjl(fn, out)
    cnt = collections.Counter(x["state"] for x in out)
    meta = dict(version=VERSION, seed=SEED, variants=a.variants, per_state_target=a.per_state, created=time.strftime("%F %T"), n=len(out), sha256=sha,
                file=fn, source=dict(gold=os.path.join(R0M.R0, "gold.jsonl"), r1set=os.path.join(RS.R1, "r1set.jsonl"),
                                     r1set_sha256=sha_file(os.path.join(RS.R1, "r1set.jsonl")), dev_fwd_rows=len(rows), facts=len(allfacts),
                                     pool_rows=len(pool), pool_facts=len(jfacts)),
                per_state=dict(cnt), shortfall=shortfall,
                candidates_per_state={s: len(C[s]) for s in STATES},
                facts_per_state={s: len({(x["org"], x["fid"]) for x in out if x["state"] == s}) for s in STATES},
                variants_used={s: dict(collections.Counter(x["variant"] for x in out if x["state"] == s)) for s in STATES},
                per_state_style={s: dict(collections.Counter(x["style"] for x in out if x["state"] == s)) for s in STATES},
                per_state_org={s: dict(sorted(collections.Counter(x["org"] for x in out if x["state"] == s).items())) for s in STATES},
                target_src={s: dict(collections.Counter(x["target_src"] for x in out if x["state"] == s)) for s in STATES},
                build_reasons={s: dict(v) for s, v in why.items()}, overlap_r1=ov, next_query_check=nqr,
                targets=dict(confidence=CONF, keys=["action", "answer", "evidence_ids", "next_query", "confidence"], force=RR.FORCE,
                             next_query="gold doc title (no [..] tags) + <=4 q4q_r1set.q_stems not in title; value never included"),
                prompt="q4q_r1set.render_prompt(item) + q4q_r1run.ASK (= R1 eval user text); chat template added by q4_lora.Tok.prompt(raw)",
                elapsed_s=round(time.time() - t0))
    json.dump(meta, open(os.path.join(J1, "train_J.meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"train_J: {len(out)} rows -> {fn} sha256 {sha[:16]}")
    print("per state", dict(cnt)); print("shortfall", shortfall)
    print("facts per state", meta["facts_per_state"]); print("variants used", meta["variants_used"])
    print("target src", meta["target_src"]); print("overlap vs R1", json.dumps(ov, ensure_ascii=False)); print("next_query check", nqr)
    print("build reasons", {s: dict(v) for s, v in why.items()})


def cmd_mix(a):
    J = R0M.jl(os.path.join(J1, "train_J.jsonl")); P = R0M.jl(P7S); assert J and P
    rp = random.Random(0).sample(P, len(J)); M = J + rp; random.Random(0).shuffle(M)
    fn = os.path.join(J1, "train_P7J.jsonl"); sha = R0M.wjl(fn, M)
    mp = os.path.join(J1, "train_J.meta.json"); meta = json.load(open(mp, encoding="utf-8"))
    meta["mix"] = dict(file=fn, n=len(M), j=len(J), p7s_replay=len(rp), p7s_src=P7S, p7s_sha256=sha_file(P7S), sample_seed=0, shuffle_seed=0, sha256=sha,
                       p7s_types=dict(collections.Counter(x.get("t") for x in rp)))
    json.dump(meta, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"train_P7J: {len(M)} rows ({len(J)} J + {len(rp)} P7s replay) -> {fn} sha256 {sha[:16]}")


def cmd_lens(a):
    import q4_lora as Q
    tok = Q.Tok(Q.MODEL); res = {}
    f_ids = tok.ids(RR.FORCE)
    for name in ("train_J", "train_P7J"):
        fn = os.path.join(J1, name + ".jsonl")
        if not os.path.exists(fn):
            continue
        items = Q.read_items(fn); per = collections.defaultdict(list); trunc = collections.Counter(); force_bad = 0; join_bad = 0
        for it in items:
            p = tok.prompt(it["q"], raw=it["raw"]); y = tok.ids(it["a"]); st = it.get("state", "P7s")
            per[st].append((len(p), len(y) + 1, len(p) + len(y) + 1)); trunc[st] += len(y) >= Q.MAXA
            if it.get("state"):
                force_bad += y[:len(f_ids)] != f_ids
                join_bad += tok.ids(tok.pre + it["q"] + tok.post + RR.FORCE) != p + f_ids
        def stats(v):
            v = sorted(v); return dict(n=len(v), p50=v[len(v) // 2], p95=v[int(0.95 * (len(v) - 1))], max=v[-1])
        allv = [t for L in per.values() for t in L]
        res[name] = dict(total=stats([t[2] for t in allv]), prompt=stats([t[0] for t in allv]), target=stats([t[1] for t in allv]),
                         per_state={s: dict(total=stats([t[2] for t in L]), target=stats([t[1] for t in L])) for s, L in per.items()},
                         maxa=Q.MAXA, target_truncated_at_maxa=dict(trunc), over_2048=sum(t[2] > 2048 for t in allv),
                         force_prefix_mismatch=force_bad, eval_vs_train_tokenisation_mismatch=join_bad)
    res["force_ids"] = f_ids
    json.dump(res, open(os.path.join(J1, "lens.json"), "w"), indent=1); print(json.dumps(res, indent=1))


def cmd_show(a):
    J = R0M.jl(os.path.join(J1, "train_J.jsonl")); by = collections.defaultdict(list)
    for x in J:
        by[x["state"]].append(x)
    for s in STATES:
        print("#" * 30, s, len(by[s]))
        for x in sorted(by[s], key=lambda x: hh("show", x["jid"]))[:a.n]:
            print(f"--- {x['jid']} {x['org']} fid {x['fid']} rid {x['rid']} {x['style']} v{x['variant']} gold={x['gold_answer']!r} old={x.get('gold_answer_old')!r} kinds={x['kinds']}")
            body = x["prompt"][len(RS.PROMPT_HEAD):]
            print("  PROMPT(after head):", re.sub(r"\n", " | ", body)[:a.chars]); print("  TARGET:", x["answer"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "mix", "lens", "show", "all"])
    ap.add_argument("--per_state", type=int, default=600); ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--n", type=int, default=2); ap.add_argument("--chars", type=int, default=700)
    a = ap.parse_args()
    for c in (["build", "mix", "show"] if a.cmd == "all" else [a.cmd]):
        dict(build=cmd_build, mix=cmd_mix, lens=cmd_lens, show=cmd_show)[c](a)


if __name__ == "__main__":
    main()
