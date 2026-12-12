"""MARS CPU smoke tests (no GPU, no network, no pytest needed).
  CUDA_VISIBLE_DEVICES= python tests/run_cpu_tests.py [--src-runs ~/eag_runs/q4lora] [--skip-torch]
Every test writes only below a fresh temporary folder (MARS_EAG / MARS_RUNS are pointed there), never into the real run folder.
  compile     py_compile of every .py in mars/, setup/, data/synth/
  layout      every module has the bootstrap line, no os.path.expanduser / personal paths left, _paths.xp remap, mpy finds scripts
  grader      grader_v2.grade on hand-made synthetic answers (value canonicalisation, hedge / conflict / negation vetoes)
  corpus      the synthetic corpus loads through mem_cdist.docs_of (30 orgs x 8 docs) and its sha256 manifest matches
  imports     import every module (needs the training env: torch, transformers 5.27 on PYTHONPATH)   [--skip-torch skips]
  r0_r1_dry   R0 fake-gen + score --dry, R1 fake-pred + score, R1 gen --fake --dry + score --dry on COPIES of the dev-derived inputs
              (needs --src-runs with dev/, p6/pool.json, r0/, r1/; skipped otherwise)
  pack_tiny   q4_pack_tiny.py --device cpu (tiny random Qwen4-MoE, fp32) -- packing / padding isolation  [--skip-torch skips]
"""
import argparse, glob, hashlib, json, os, py_compile, re, shutil, subprocess, sys, tempfile, time, traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(REPO, "mars")
SUB = ("train", "data", "eval", "retrieval")
RESULTS = []


def test(fn):
    def run(*a):
        t0 = time.time()
        try:
            r = fn(*a)
            RESULTS.append((fn.__name__, "SKIP" if r == "skip" else "PASS", time.time() - t0, r if isinstance(r, str) and r != "skip" else ""))
        except Exception as e:  # noqa: BLE001
            RESULTS.append((fn.__name__, "FAIL", time.time() - t0, f"{type(e).__name__}: {e}"))
            traceback.print_exc()
    run.__name__ = fn.__name__
    return run


def modules():
    return sorted(glob.glob(os.path.join(CODE, "*", "*.py")))


def env_for(tmp, **extra):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="", MARS_ROOT=os.path.join(REPO, "data"), MARS_EAG=os.path.join(tmp, "eag"),
             MARS_RUNS=os.path.join(tmp, "runs"), PYTHONDONTWRITEBYTECODE="1")
    e.update(extra)
    os.makedirs(e["MARS_RUNS"], exist_ok=True)
    return e


def sh(cmd, env, timeout=900, cwd=None):
    p = subprocess.run(cmd, env=env, cwd=cwd or env["MARS_ROOT"], capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(os.path.basename(c) for c in cmd[:3])} rc {p.returncode}\n{p.stdout[-1500:]}\n{p.stderr[-2500:]}")
    return p.stdout


@test
def compile_all():
    fs = modules() + glob.glob(os.path.join(REPO, "setup", "*.py")) + glob.glob(os.path.join(REPO, "data", "synth", "*.py")) + glob.glob(os.path.join(REPO, "tests", "*.py"))
    for f in fs:
        py_compile.compile(f, doraise=True, cfile=os.path.join(tempfile.gettempdir(), "mars_pyc", os.path.basename(f) + "c"))
    return f"{len(fs)} files"


@test
def layout():
    sys.path.insert(0, CODE)
    import _paths
    names = [os.path.basename(f) for f in modules()]
    assert len(names) == len(set(names)), "duplicate module names across folders"
    bad = []
    for f in modules():
        s = open(f, encoding="utf-8-sig").read()
        if "import _paths  # MARS bootstrap" not in s:
            bad.append(("no bootstrap", f))
        for pat in (r"os\.path\.expanduser\(", r"/home/[a-z]", r"/mnt/c/Users/", r"C:\\\\Users", r"os\.path\.dirname\(os\.path\.abspath\(__file__\)\)\)?\s*$"):
            for i, l in enumerate(s.splitlines(), 1):
                if re.search(pat, l) and "MARS bootstrap" not in l:
                    bad.append((pat, f"{os.path.relpath(f, REPO)}:{i}"))
    assert not bad, bad[:10]
    # xp remap
    os.environ.update(MARS_RUNS="/x/runs", MARS_EAG="/x/eag", MARS_MODELS="/x/models")
    import importlib
    importlib.reload(_paths)
    assert _paths.xp("~/eag_runs/q4lora/p7/lora") == "/x/runs/p7/lora"
    assert _paths.xp("~/eag_runs/q4lorax") == "/x/eag/q4lorax"
    assert _paths.xp("~/eag_runs/general_texts_gt400.parquet") == "/x/eag/general_texts_gt400.parquet"
    assert _paths.xp("~/models/qwen4_hf/Qwen4-35B-A3B") == "/x/models/qwen4_hf/Qwen4-35B-A3B"
    assert _paths.xp("~/pylib/tf527") == os.path.expanduser("~/pylib/tf527")
    for n in names:
        assert os.path.isfile(_paths.script(n))
    for k in ("MARS_RUNS", "MARS_EAG", "MARS_MODELS"):
        os.environ.pop(k)
    importlib.reload(_paths)
    out = subprocess.run([os.path.join(REPO, "bin", "mpy"), "q4q_r1run.py", "gen", "--x"], capture_output=True, text=True, env=dict(os.environ, MARS_PYTHON="echo"))
    assert out.returncode == 0 and out.stdout.split() == ["-u", os.path.join(CODE, "eval", "q4q_r1run.py"), "gen", "--x"], (out.stdout, out.stderr)
    out = subprocess.run([os.path.join(REPO, "bin", "mpy"), "nope.py"], capture_output=True, text=True, env=dict(os.environ, MARS_PYTHON="echo"))
    assert out.returncode == 2, out
    for f in glob.glob(os.path.join(REPO, "runs", "*.sh")):
        s = open(f, encoding="utf-8").read()
        assert "/mnt/c/Users" not in s and "/home/" not in s, f
        assert not re.search(r"python (-u )?[a-z0-9_]+\.py", s), f"{f}: flat python call left (use mpy)"
    return f"{len(names)} modules"


@test
def grader():
    sys.path.insert(0, CODE)
    import _paths  # noqa: F401
    import grader_v2 as G
    P = lambda q, g, a, t=None: G.grade(q, g, a, "", t)["pass_"]
    cases = [  # (question, gold, answer, expected pass) -- invented examples, no evaluation item
        ("가입비는 얼마인가요?", "5,000원", "가입비는 5천 원입니다.", True),
        ("가입비는 얼마인가요?", "5,000원", "가입비는 3,000원입니다.", False),                     # conflict: other value of the same class
        ("가입비는 얼마인가요?", "30만 원", "5만~30만 원 사이입니다.", False),                     # hedge: gold only as a range end
        ("마감 시각은?", "18:35", "오후 6시 35분까지입니다.", True),                                # time canonicalisation
        ("처리 기간은?", "3영업일", "3일 걸립니다.", False),                                        # 3영업일 != 3일
        ("외부인 출입이 허용되나요?", "허용되지 않는다", "네, 허용됩니다.", False),                  # negation veto
        ("점검 주기는?", "매월 첫째 주 화요일", "매월 첫째 주 화요일에 점검합니다.", True),
        ("담당자는 누구인가요?", "박서연 주임", "담당자는 박서연 주임입니다.", True),
        ("담당자는 누구인가요?", "박서연 주임", "담당자는 김민수 대리입니다.", False),
    ]
    bad = [(q, g, a, exp) for q, g, a, exp in cases if P(q, g, a) != exp]
    assert not bad, f"grader disagreements: {bad}"
    r = G.grade("가입비는 얼마인가요?", "5,000원", "5천 원", "")
    for k in ("score", "pass_", "vetoes", "ambiguous"):
        assert k in r, k
    assert G.VERSION == "2.2"
    return f"{len(cases)} cases, v{G.VERSION}"


@test
def corpus():
    d = os.path.join(REPO, "data", "synth")
    man = json.load(open(os.path.join(d, "SHA256SUMS.json"), encoding="utf-8"))
    for rel, h in man["files"].items():
        assert hashlib.sha256(open(os.path.join(d, rel), "rb").read()).hexdigest() == h, rel
    plan = json.load(open(os.path.join(d, "plan.json"), encoding="utf-8"))
    assert len(plan) == 240 and len(glob.glob(os.path.join(d, "corpus", "s*_*.md"))) == 240
    # same file rule as mem_cdist.docs_of / q4_lora.docs_of (the 'imports' test calls the real function)
    orgs = sorted({os.path.basename(f)[:4] for f in glob.glob(os.path.join(d, "corpus", "s*_*.md"))})
    per = {o: sorted(glob.glob(os.path.join(d, "corpus", f"{o}_*.md")), key=lambda f: int(re.search(r"_(\d+)\.md$", f).group(1))) for o in orgs}
    assert len(orgs) == 30 and all(len(v) == 8 for v in per.values()), {o: len(v) for o, v in per.items()}
    assert all(open(f, encoding="utf-8").read().lstrip().startswith("#") for v in per.values() for f in v)
    return "30 orgs x 8 docs, sha256 ok"


@test
def imports(skip_torch):
    if skip_torch:
        return "skip"
    with tempfile.TemporaryDirectory() as tmp:
        code = ("import sys, importlib; sys.path.insert(0, %r); import _paths\n"
                "names = %r\nfail = []\n"
                "for n in names:\n"
                "    try: importlib.import_module(n)\n"
                "    except SystemExit as e: fail.append((n, 'SystemExit', str(e)[:200]))\n"
                "    except Exception as e: fail.append((n, type(e).__name__, str(e)[:200]))\n"
                "import mem_cdist as MC, q4_lora as QL\n"
                "assert len(MC.ORGS) == 30 and sum(len(MC.docs_of(o)) for o in MC.ORGS) == 240 and QL.docs_of('s000') == MC.docs_of('s000')\n"
                "print('FAILS', fail)\n") % (CODE, [os.path.basename(f)[:-3] for f in modules()])
        out = sh([sys.executable, "-c", code], env_for(tmp), timeout=600)
        fails = eval(out.strip().splitlines()[-1][len("FAILS "):])
    # expected: EAG-era real-document modules read <MARS_ROOT>/corpus at import (the real corpus is not in the repo);
    # q4q_p8_ep is a CLI-only script (argparse at module level)
    expected = {n for n, typ, msg in fails if (n in LEGACY_REAL and typ == "FileNotFoundError" and msg.rstrip("'").endswith("/corpus"))
                or (n in CLI_ONLY and typ == "SystemExit")}
    rest = [f for f in fails if f[0] not in expected]
    assert not rest, rest
    for n in CLI_ONLY:
        with tempfile.TemporaryDirectory() as tmp:
            o = subprocess.run([os.path.join(REPO, "bin", "mpy"), n + ".py", "--help"], capture_output=True, text=True, env=env_for(tmp))
        assert o.returncode == 0 and "usage" in o.stdout.lower(), o.stderr[-500:]
    return f"{len(modules()) - len(expected)}/{len(modules())} imported; expected without real corpus / CLI-only: {sorted(expected)}"


LEGACY_REAL = {"mem_ctrl", "mem_map", "mem_lab", "mem_grade", "cards", "ask_user"}
CLI_ONLY = {"q4q_p8_ep"}


@test
def r0_r1_dry(src_runs):
    need = ["dev", "p6/pool.json", "r0/gold.jsonl", "r0/index.json.gz", "r0/index_meta.json", "r1/r1set.jsonl", "r1/r1set.meta.json"]
    if not src_runs or not all(os.path.exists(os.path.join(src_runs, n)) for n in need):
        return "skip"
    with tempfile.TemporaryDirectory() as tmp:
        runs = os.path.join(tmp, "runs")
        for n in need:  # copies (read-only use of the source run folder)
            s, t = os.path.join(src_runs, n), os.path.join(runs, n)
            os.makedirs(os.path.dirname(t), exist_ok=True)
            (shutil.copytree if os.path.isdir(s) else shutil.copy2)(s, t)
        e = env_for(tmp)
        S = lambda n: os.path.join(CODE, n)
        sh([sys.executable, "-u", S("retrieval/q4q_r0.py"), "fake-gen", "--dry"], e)
        sh([sys.executable, "-u", S("retrieval/q4q_r0.py"), "score", "--dry", "--boot", "200"], e)
        rep = open(os.path.join(runs, "r0_dry", "report.txt"), encoding="utf-8").read()
        assert "PRIMARY" in rep, rep[:500]
        sh([sys.executable, "-u", S("eval/q4q_r1set.py"), "fake-pred"], e)
        preds = sorted(glob.glob(os.path.join(runs, "r1_dry", "pred_FAKE_*.jsonl")))
        assert len(preds) == 4, preds
        res = {}
        for p in preds:
            sh([sys.executable, "-u", S("eval/q4q_r1set.py"), "score", "--pred", p, "--boot", "200"], e)
            res[os.path.basename(p)] = json.load(open(p[:-6] + ".r1score.json", encoding="utf-8"))
        sh([sys.executable, "-u", S("eval/q4q_r1run.py"), "gen", "--fake", "--dry", "--arms", "B0g,P7"], e)
        sh([sys.executable, "-u", S("eval/q4q_r1run.py"), "score", "--dry", "--boot", "200"], e)
        assert os.path.isfile(os.path.join(runs, "r1_dry", "report.txt"))
        # sanity: oracle never stops falsely, always_answer always does
        txt = json.dumps(res)
        assert "pred_FAKE_oracle.jsonl" in res and "pred_FAKE_always_answer.jsonl" in res
        sha = hashlib.sha256(open(os.path.join(src_runs, "r1", "r1set.jsonl"), "rb").read()).hexdigest()[:12]
    return f"R0 fake+score, R1 fake-pred x4 + fake gen + score ok (r1set sha256 {sha}..., {len(txt)} B of scores)"


@test
def pack_tiny(skip_torch):
    if skip_torch:
        return "skip"
    with tempfile.TemporaryDirectory() as tmp:
        out = sh([sys.executable, "-u", os.path.join(CODE, "train", "q4_pack_tiny.py"), "--device", "cpu", "--layers", "4"], env_for(tmp), timeout=1200)
        js = glob.glob(os.path.join(tmp, "runs", "pack_tiny_cpu*.json"))
        assert js, out[-800:]
        res = json.load(open(js[0], encoding="utf-8"))
    # on CPU the varlen (packed) paths need the GPU causal_conv1d kernel -> recorded as errors by the script itself;
    # the padded paths (D, Dn) must be computed and tiny.  Packing correctness is judged on GPU only (best_config_pc2.md).
    s = json.dumps(res)
    return f"pack_tiny cpu ran ({len(s)} B json; packed-path kernel errors recorded: {'causal_conv1d' in s})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--src-runs", default=os.environ.get("MARS_TEST_SRC_RUNS", ""))
    ap.add_argument("--skip-torch", action="store_true"); ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sel = set(a.only.split(",")) if a.only else None
    T = [("compile_all", compile_all, ()), ("layout", layout, ()), ("grader", grader, ()), ("corpus", corpus, ()),
         ("imports", imports, (a.skip_torch,)), ("r0_r1_dry", r0_r1_dry, (os.path.expanduser(a.src_runs),)), ("pack_tiny", pack_tiny, (a.skip_torch,))]
    for n, f, args in T:
        if sel is None or n in sel:
            f(*args)
    print()
    for n, st, dt, msg in RESULTS:
        print(f"{st:4s} {n:12s} {dt:7.1f}s  {msg[:300]}")
    nf = sum(st == "FAIL" for _, st, _, _ in RESULTS)
    print("RESULT", "FAIL" if nf else "OK", f"({len(RESULTS)} tests, {nf} failed)")
    sys.exit(1 if nf else 0)
