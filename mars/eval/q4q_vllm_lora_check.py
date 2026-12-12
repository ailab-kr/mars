"""vLLM LoRA evaluation check (12-11 operations amendment, p5_plan.md section 8; prepared, run only after the GPU queue drains).
Question: can the P4 eval (HF loader + LoRA, greedy 64 tokens, B0g prompt) be replaced by vLLM NVFP4 + LoRA without changing results?
Run by ~/eag_runs/q4lora/vllm_lora_check.sh (starts vLLM :8793 with --enable-lora, 15360 MiB watchdog), client is CPU-only:
  python q4q_vllm_lora_check.py run --port 8793 [--lora l1f] [--tag with_lora|base_only]
  python q4q_vllm_lora_check.py finding "<text>"        (records a failure as a finding instead of hacking around it)
Rows: the fixed stratified 200 rows (p5/eval_subsets/vcheck_200.json). Prompt = the exact token ids of the HF eval
(tok.pre + G_HEAD, then '질문: ' + q + '\\n' + G_ASK + tok.post), temperature 0, max 64 tokens, stop = im_end/eos.
Compares per row: key-fact hit (first 60 chars) of vLLM vs HF res_L1f.json (adapter) and res_B0g.json (base).
Pre-registered equivalence (adopt vLLM eval only if ALL hold): row agreement >= 90 %, |mean kf diff| <= 2p with the paired
bootstrap 95 % CI inside +-5p, for the adapter AND for the LoRA effect (L1f - B0g) per row. Otherwise keep the HF eval.
-> ~/eag_runs/q4lora/vcheck/result_<tag>.json"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import json, os, random, sys, time, urllib.request
import concurrent.futures as cf

HERE = _paths.ROOT
import q4q_p4eval as PE
import q4_spec as SP

Q = _paths.xp("~/eag_runs/q4lora"); OUT = os.path.join(Q, "vcheck"); P4E = os.path.join(Q, "p4", "eval")
SUBF = os.path.join(Q, "p5", "eval_subsets", "vcheck_200.json")


def kf(ans, gold):
    return SP.kf_hit(PE.strip_md(ans)[:PE.CUT], gold)


def boot(d, n=10000):
    rng = random.Random(0); m = sum(d) / len(d); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return dict(mean=round(m, 4), lo=round(bs[n // 40], 4), hi=round(bs[n - n // 40 - 1], 4), n=len(d))


def ask(port, model, ids, stop):
    body = dict(model=model, prompt=ids, max_tokens=64, temperature=0, top_p=1.0, stop_token_ids=sorted(stop), skip_special_tokens=True)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for k in range(3):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["text"].strip()
        except Exception as e:
            err = e; time.sleep(5)
    raise err


def run(a):
    import q4_lora as QL
    os.makedirs(OUT, exist_ok=True); tok = QL.Tok(QL.MODEL); rows = PE.rows_all(); S = json.load(open(SUBF))
    idx = [x["i"] for x in S["ids"]]
    for x in S["ids"]:
        assert rows[x["i"]]["org"] == x["org"] and rows[x["i"]]["type"] == x["type"]
    HF = {n: json.load(open(os.path.join(P4E, f"res_{n}.json"), encoding="utf-8"))["rows"] for n in ("L1f", "B0g")}
    pre = tok.ids(tok.pre + PE.G_HEAD); P = [pre + tok.ids("질문: " + rows[i]["q"] + "\n" + PE.G_ASK + tok.post) for i in idx]
    models = [("B0g", "qwen4")] + ([("L1f", a.lora)] if a.lora else [])
    res = dict(tag=a.tag, at=time.strftime("%F %T"), n=len(idx), engine="vLLM NVFP4 (kenwaylabs) + LoRA" if a.lora else "vLLM NVFP4 base only", arms={})
    V = {}
    for arm, model in models:
        t0 = time.time()
        with cf.ThreadPoolExecutor(12) as ex:
            V[arm] = list(ex.map(lambda p: ask(a.port, model, p, tok.stop), P))
        hf = [HF[arm][i] for i in idx]; assert all(h["q"] == rows[i]["q"] for h, i in zip(hf, idx))
        keep = [j for j, h in enumerate(hf) if kf(h["a"], h["a"]) is not None]  # rows with key facts (kf_hit None = no key fact, as in the HF scorer)
        kv = [kf(V[arm][j], hf[j]["a"]) for j in keep]; kh = [kf(hf[j]["ans"], hf[j]["a"]) for j in keep]
        res["arms"][arm] = dict(secs=round(time.time() - t0), kf_vllm=sum(kv) / len(kv), kf_hf=sum(kh) / len(kh), agree=sum(int(x == y) for x, y in zip(kv, kh)) / len(kv),
                                exact_text=sum(int(v.strip() == h["ans"].strip()) for v, h in zip(V[arm], hf)) / len(hf), n_kf_rows=len(keep),
                                diff=boot([x - y for x, y in zip(kv, kh)]))
        res["arms"][arm]["_kv"], res["arms"][arm]["_kh"] = kv, kh
    if "L1f" in V:
        A, B = res["arms"]["L1f"], res["arms"]["B0g"]
        ev = [x - y for x, y in zip(A["_kv"], B["_kv"])]; eh = [x - y for x, y in zip(A["_kh"], B["_kh"])]
        res["lora_effect"] = dict(vllm=sum(ev) / len(ev), hf=sum(eh) / len(eh), diff=boot([x - y for x, y in zip(ev, eh)]))
        ok = lambda d: abs(d["mean"]) <= 0.02 and d["lo"] >= -0.05 and d["hi"] <= 0.05
        res["equivalent"] = bool(A["agree"] >= 0.90 and ok(A["diff"]) and ok(res["lora_effect"]["diff"]))
        near = A["agree"] >= 0.90 and all(abs(d["mean"]) <= 0.02 for d in (A["diff"], res["lora_effect"]["diff"]))
        res["verdict"] = "equivalent" if res["equivalent"] else ("unconfirmed (CI wider than +-5p; rerun on 600 rows)" if near else "not equivalent (keep HF eval)")
    for arm in res["arms"].values():
        arm.pop("_kv"); arm.pop("_kh")
    json.dump(dict(res, answers={k: [dict(i=i, ans=v) for i, v in zip(idx, x)] for k, x in V.items()}), open(os.path.join(OUT, f"result_{a.tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items()}, ensure_ascii=False))


def finding(text):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "findings.md"), "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%F %T')} {text}\n")
    print("finding:", text)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "finding"]); ap.add_argument("text", nargs="?", default="")
    ap.add_argument("--port", type=int, default=8793); ap.add_argument("--lora", default="l1f"); ap.add_argument("--tag", default="with_lora"); a = ap.parse_args()
    run(a) if a.cmd == "run" else finding(a.text)
