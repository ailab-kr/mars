"""Preflight before a GPU job (memwork/strategy/self_study_methodology.md "효율·운영"; added 12-11).  Fails fast; never changes results.
  python preflight.py stage l1c_gen | l1c_train | vcheck   static: scripts exist (+exec bit for shell scripts), inputs exist, C: free
  python preflight.py check --exec a.sh --files x y --dirs d
  python preflight.py vllm                                  (b) = vllm_serve.sh start + PROBE_OK (leaves the server up for the step)
  python preflight.py train-dry --flags "<q4_lora train flags>" --data D [--steps 20 --cap_gib 14.5 --tag T]
     (a) 20-step training dry run on the LONGEST items of D (steps x bs items, by prompt+answer tokens) with the same flags,
         in a child process; nvidia-smi sampled every 0.5 s; FAIL if any card > cap (default 14.5 GiB) or the child fails;
         watchdog kills the child above 15360 MiB.  q4_lora.py train --preflight N calls train_dry() itself before loading.
Exit 0 = ok, 3 = failed.  One line per check; summary json in ~/eag_runs/q4lora/preflight/."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import json, os, shlex, subprocess, sys, threading, time

HERE = _paths.ROOT
Q = _paths.xp("~/eag_runs/q4lora"); P5 = os.path.join(Q, "p5"); P4E = os.path.join(Q, "p4", "eval"); PF = os.path.join(Q, "preflight")
ORGS = [f"s{2 * k:03d}" for k in range(15)]
# 12-11 16:40 user: "use the GPU maximum" -> per-run override via env (P7 sets 15.0 GiB / 15,872 MiB; 16,303 MiB cards). Default unchanged for P6 comparability.
# 12-11 17:40: default raised too — long-item P6 arms (A0R, A4) fell back to mb4 at 14.5 GiB, which *breaks* comparability with mb8 A0;
# at 15.0 GiB they stay at mb8 like A0 (L1c-length items peaked 15,050 MiB at mb8). Applies from P6 arm A3 on.
CAP_GIB = float(os.environ.get("PREFLIGHT_CAP_GIB", 15.0)); KILL_MIB = int(os.environ.get("PREFLIGHT_KILL_MIB", 15872))
STRIP = {"--preflight": 1, "--preflight_stage": 1, "--save_epochs": 0, "--steps": 1, "--data": 1, "--tag": 1, "--out": 1, "--epochs": 1,
         "--preflight_mb_fallback": 1, "--preflight_log": 1}


def say(ok, what):
    print(f"preflight {'OK  ' if ok else 'FAIL'} {what}", flush=True); return ok


def note(logf, msg):
    """decision line to stdout and (if given) the chain log, same format as the P5 chain's log()"""
    line = f"{time.strftime('%m-%d_%T')} PREFLIGHT {msg}"; print(line, flush=True)
    if logf:
        with open(_paths.xp(logf), "a", encoding="utf-8") as f:
            f.write(line + "\n")


def check(execs=(), files=(), dirs=(), min_free_gb=20):
    ok = True
    for f in execs:
        f = _paths.xp(f); ok &= say(os.path.isfile(f) and os.access(f, os.X_OK), f"exec {f}")
    for f in files:
        f = _paths.xp(f); ok &= say(os.path.isfile(f) and os.path.getsize(f) > 0, f"file {f}")
    for d in dirs:
        d = _paths.xp(d); ok &= say(os.path.isdir(d), f"dir  {d}")
    if min_free_gb and os.path.isdir("/mnt/c"):  # the WSL vhdx lives on Windows C: (WSL df of / is misleading)
        st = os.statvfs("/mnt/c"); free = st.f_bavail * st.f_frsize / 2**30
        ok &= say(free >= min_free_gb, f"Windows C: free {free:.0f} GiB >= {min_free_gb}")
    return ok


def stage(name):
    R = lambda *x: [_paths.script(f) for f in x]
    common = R("q4_lora.py", "q4q_p5eval.py", "q4q_p5x.py", "q4q_p4eval.py", "q4q_p5_data.py", "mem_cdist.py", "q4_spec.py", "q4q_b0g.py", "q4_pilot.py", "preflight.py")
    fb2 = os.path.join(HERE, "memwork", "selfstudy_qwen4_fb2")
    sub = [os.path.join(P5, "eval_subsets", f) for f in ("rag_subset_L1c.json", "epoch_subset_300.json")]
    if name == "l1c_gen":
        return check(execs=[os.path.join(Q, "vllm_serve.sh")], files=common + R("q4q_connect.py") + sub + [
            os.path.join(Q, "train_flags_next.txt"), os.path.join(P5, "data_L1f2.json"), os.path.join(P4E, "res_B0g.json"), os.path.join(P4E, "res_B2.json")]
            + [os.path.join(fb2, f"_stats_{o}.json") for o in ORGS] + [os.path.join(fb2, f"items_{o}.jsonl") for o in ORGS],
            dirs=["~/venv-train/bin", "~/pylib/tf527", "~/models/qwen4/kenwaylabs-NVFP4"])
    if name == "l1c_train":
        return check(files=common + sub + [os.path.join(P5, "train_L1c.jsonl"), os.path.join(P5, "train_L1c.flags"),
                                           os.path.join(P4E, "res_B0g.json"), os.path.join(P4E, "res_B2.json")], dirs=["~/pylib/tf527"])
    if name == "vcheck":
        return check(execs=[os.path.join(Q, "vllm_lora_check.sh")], files=R("q4q_vllm_lora_check.py", "q4q_p4eval.py") + [
            os.path.join(P4E, "res_L1f.json"), os.path.join(P4E, "res_B0g.json"), os.path.join(Q, "p4", "p4_L1f", "lora", "adapter_config.json"),
            os.path.join(Q, "p4", "p4_L1f", "lora", "adapter_model.safetensors"), os.path.join(P5, "eval_subsets", "vcheck_200.json")],
            dirs=["~/venv-vllm/bin", "~/models/qwen4/kenwaylabs-NVFP4"])
    raise SystemExit(f"unknown stage {name}")


def vllm():
    r = subprocess.run([os.path.join(Q, "vllm_serve.sh"), "start"], capture_output=True, text=True); out = r.stdout + r.stderr
    return say("PROBE_OK" in out, "vLLM start + probe: " + out.strip().splitlines()[-1][:160] if out.strip() else "no output")


def smi():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return [int(x) for x in o.split()]
    except Exception:
        return []


def strip_flags(flags):
    t, out, i = shlex.split(flags) if isinstance(flags, str) else list(flags), [], 0
    while i < len(t):
        if t[i] in STRIP:
            i += 1 + STRIP[t[i]]; continue
        out.append(t[i]); i += 1
    return out


def longest(data, n, tok=None):
    """the n longest items of a training jsonl by prompt+answer tokens (tokenizer of q4_lora if given, else characters)"""
    L = [l for l in open(_paths.xp(data), encoding="utf-8") if l.strip()]
    def ln(l):
        j = json.loads(l); p = j.get("prompt") or j.get("q") or ""; a = str(j.get("answer") or j.get("a") or "")
        return len(tok.ids(p)) + len(tok.ids(a)) if tok else len(p) + len(a)
    S = sorted(((ln(l), i) for i, l in enumerate(L)), reverse=True)[:n]
    return [L[i] for _, i in S], [s for s, _ in S]


def train_dry(flags, data, steps=20, cap_gib=CAP_GIB, tag="dry", tok=None):
    fl = strip_flags(flags); bs = int(fl[fl.index("--bs") + 1]) if "--bs" in fl else 8
    os.makedirs(PF, exist_ok=True); sel, lens = longest(data, steps * bs, tok)
    fn = os.path.join(PF, f"longest_{tag}.jsonl"); open(fn, "w", encoding="utf-8").writelines(x if x.endswith("\n") else x + "\n" for x in sel)
    cmd = [sys.executable, "-u", _paths.script("q4_lora.py"), "train", *fl, "--steps", str(steps), "--data", fn, "--tag", f"preflight_{tag}", "--out", PF]
    say(True, f"train-dry {tag}: {len(sel)} longest items (len {lens[-1] if lens else 0}..{lens[0] if lens else 0} tok), {steps} steps: {' '.join(cmd[3:])}")
    log = open(os.path.join(PF, f"train_{tag}.log"), "w"); t0 = time.time()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE); peak = [0, 0]; killed = [False]

    def watch():
        while p.poll() is None:
            m = smi()
            for i, v in enumerate(m[:2]):
                peak[i] = max(peak[i], v)
            if any(v > KILL_MIB for v in m):
                p.kill(); killed[0] = True; return
            time.sleep(0.5)
    th = threading.Thread(target=watch, daemon=True); th.start(); rc = p.wait(); th.join(2); log.close()
    rj = os.path.join(PF, f"preflight_{tag}", "run.json"); R = json.load(open(rj)) if rc == 0 and os.path.exists(rj) else {}
    torch_peak = R.get("peak_gib")
    # card measure (12-11): per card max(nvidia-smi sampled peak, torch max_memory_reserved + non-torch overhead [smi - reserved at the end]).
    # reserved (not allocated) is what the caching allocator holds; + overhead (CUDA context, workspaces) ~= what nvidia-smi shows,
    # and it catches peaks shorter than the 0.5 s sampling. This is the quantity the 15 GiB card cap is about.
    rv, ov = R.get("peak_reserved_gib") or {}, R.get("overhead_mib") or {}
    est = [round(rv[f"cuda:{i}"] * 1024 + max(0, ov.get(f"cuda:{i}", 0))) if f"cuda:{i}" in rv else 0 for i in range(2)]
    card = [max(a, b) for a, b in zip(peak, est)]
    ok = rc == 0 and not killed[0] and torch_peak is not None and max(card) <= cap_gib * 1024
    res = dict(tag=tag, ok=ok, rc=rc, killed=killed[0], card_peak_mib=card, smi_peak_mib=peak, reserved_plus_overhead_mib=est, cap_mib=cap_gib * 1024,
               torch_alloc_peak_gib=torch_peak, torch_reserved_peak_gib=rv or None, overhead_mib=ov or None, items=len(sel),
               max_len=lens[0] if lens else 0, steps=steps, secs=round(time.time() - t0), cmd=cmd, at=time.strftime("%F %T"),
               measure="per card max(nvidia-smi 0.5 s sampled peak, torch max_memory_reserved + (nvidia-smi - memory_reserved) at end)")
    json.dump(res, open(os.path.join(PF, f"preflight_{tag}.json"), "w"), indent=1)
    say(ok, f"train-dry {tag}: rc {rc} card peak MiB {card} (smi {peak}, reserved+overhead {est}; cap {cap_gib * 1024:.0f}) torch alloc {torch_peak} killed {killed[0]} {res['secs']}s"
        + ("" if ok else f" -> see {PF}/train_{tag}.log"))
    return ok


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["stage", "check", "vllm", "train-dry"]); ap.add_argument("name", nargs="?")
    ap.add_argument("--exec", nargs="*", default=[]); ap.add_argument("--files", nargs="*", default=[]); ap.add_argument("--dirs", nargs="*", default=[])
    ap.add_argument("--flags", default=""); ap.add_argument("--data", default=""); ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cap_gib", type=float, default=CAP_GIB); ap.add_argument("--tag", default="dry"); a = ap.parse_args()
    if a.cmd == "stage":
        ok = stage(a.name)
    elif a.cmd == "check":
        ok = check(a.exec, a.files, a.dirs)
    elif a.cmd == "vllm":
        ok = vllm()
    else:
        sys.path.insert(0, HERE); import q4_lora as QL
        ok = train_dry(a.flags, a.data, a.steps, a.cap_gib, a.tag, QL.Tok(QL.MODEL))
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
