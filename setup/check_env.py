"""MARS environment check (CPU only; never allocates GPU memory).
  source setup/env.sh && python setup/check_env.py
Prints OK / WARN / FAIL per line; exit 0 when no FAIL.  Expected versions = the ones the P4-P9 runs used (setup/README.md)."""
import importlib, os, platform, shutil, subprocess, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mars"))
import _paths  # noqa: E402

EXPECT = {  # module -> (expected version prefix, required)
    "torch": ("2.14.1", True), "transformers": ("5.27.0", True), "peft": ("0.22.0", True), "accelerate": ("1.16", True),
    "bitsandbytes": ("0.50", True), "safetensors": ("0.8", True), "causal_conv1d": ("1.7.0", True), "fla": ("0.6.0", True),
    "numpy": ("2.", True), "pandas": ("3.", False), "pyarrow": ("26.", False), "tokenizers": ("0.23", True),
}
bad = 0


def say(level, msg):
    global bad
    bad += level == "FAIL"
    print(f"{level:4s} {msg}")


v = sys.version_info
say("OK" if (v.major, v.minor) == (3, 14) else "WARN", f"python {platform.python_version()} (runs used 3.14.4)")
for m, (want, req) in EXPECT.items():
    try:
        mod = importlib.import_module(m)
        got = getattr(mod, "__version__", "?")
        lvl = "OK" if str(got).startswith(want) else ("FAIL" if m == "transformers" else "WARN")
        extra = f"  ({os.path.dirname(mod.__file__)})" if m == "transformers" else ""
        say(lvl, f"{m} {got} (want {want}){extra}")
    except Exception as e:  # noqa: BLE001
        say("FAIL" if req else "WARN", f"{m} not importable: {type(e).__name__}: {str(e)[:120]}")
try:
    import transformers.models.qwen4_moe.modeling_qwen4_moe  # noqa: F401
    say("OK", "transformers has qwen4_moe")
except Exception as e:  # noqa: BLE001
    say("FAIL", f"transformers qwen4_moe missing ({type(e).__name__}) -> PYTHONPATH must start with $MARS_TF (transformers 5.27)")
try:
    import torch
    say("OK", f"torch CUDA build {torch.version.cuda}")
except Exception:  # noqa: BLE001
    pass
if shutil.which("nvidia-smi"):
    o = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=20).stdout.strip()
    for l in o.splitlines():
        say("OK", f"gpu {l}")
else:
    say("WARN", "nvidia-smi not found (CPU-only machine: tests still run)")
for k, p in _paths.describe().items():
    say("OK" if os.path.exists(p) else "WARN", f"{k:6s} {p}{'' if os.path.exists(p) else '  (missing)'}")
for rel in ("qwen4_hf/Qwen4-35B-A3B", "qwen4/kenwaylabs-NVFP4"):
    p = os.path.join(_paths.MODELS, rel)
    say("OK" if os.path.isdir(p) else "WARN", f"model {rel}{'' if os.path.isdir(p) else ' missing (needed for GPU runs only)'}")
if os.path.isdir("/mnt/c"):
    st = os.statvfs("/mnt/c"); free = st.f_bavail * st.f_frsize / 2**30
    say("OK" if free >= 20 else "WARN", f"Windows C: free {free:.0f} GiB (WSL vhdx lives there; preflight wants >= 20)")
syn = os.path.join(_paths.ROOT, "synth", "corpus")
n = len([f for f in os.listdir(syn) if f.endswith(".md")]) if os.path.isdir(syn) else 0
say("OK" if n == 240 else "FAIL", f"synthetic corpus {n}/240 documents in {syn}")
print("RESULT", "FAIL" if bad else "OK")
sys.exit(1 if bad else 0)
