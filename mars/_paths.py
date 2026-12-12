"""MARS path configuration (one place for every machine-specific path).

Every module in mars/{train,data,eval,retrieval} starts with one bootstrap line that puts mars/ on sys.path and imports this
module.  Importing it
  1. puts the four code folders on sys.path, so the historical flat imports (`import q4_lora as Q`, `import mem_cdist as MC`, ...)
     keep working no matter which folder a module lives in;
  2. defines the data / run / model roots from environment variables (defaults = the layout the experiments were run with);
  3. provides xp(path): os.path.expanduser plus a remap of the historical prefixes ~/eag_runs/q4lora, ~/eag_runs and ~/models
     to MARS_RUNS, MARS_EAG and MARS_MODELS.  With no MARS_* variable set, xp(p) == os.path.expanduser(p) (unchanged behaviour).

Environment variables (see setup/env.sh):
  MARS_ROOT    data root that holds synth/ (synthetic corpus), memwork/ (generated self-study data), sealed/ (never in git).
               Default: <repo>/data.  The historical location on the training PC was the 'realdoc' folder of the EAG workspace.
  MARS_EAG     parent run folder (default ~/eag_runs): general_texts_gt400.parquet, lora_ext/teacher_extra.jsonl, mem/ ...
  MARS_RUNS    run folder of the 35B experiments (default $MARS_EAG/q4lora): p6/ p7/ p8/ r0/ r1/ grader/ dev/ ...
  MARS_MODELS  model folder (default ~/models): qwen4_hf/Qwen4-35B-A3B, qwen4/kenwaylabs-NVFP4, hf/Qwen3.5-0.8B, retr/ ...
"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))            # <repo>/mars
REPO = os.path.dirname(CODE)
SUBDIRS = ("train", "data", "eval", "retrieval")
for _d in reversed(SUBDIRS):
    _p = os.path.join(CODE, _d)
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
if CODE not in sys.path:
    sys.path.insert(len(SUBDIRS), CODE)


def _env(k, default):
    return os.path.abspath(os.path.expanduser(os.environ.get(k) or default))


ROOT = _env("MARS_ROOT", os.path.join(REPO, "data"))
EAG = _env("MARS_EAG", "~/eag_runs")
RUNS = _env("MARS_RUNS", os.path.join(EAG, "q4lora"))
MODELS = _env("MARS_MODELS", "~/models")
_MAP = (("~/eag_runs/q4lora", RUNS), ("~/eag_runs", EAG), ("~/models", MODELS))


def xp(p):
    """os.path.expanduser + remap of ~/eag_runs/q4lora, ~/eag_runs, ~/models to MARS_RUNS / MARS_EAG / MARS_MODELS"""
    if isinstance(p, str):
        for a, b in _MAP:
            if p == a or p.startswith(a + "/"):
                return b + p[len(a):]
    return os.path.expanduser(p)


def script(name):
    """absolute path of a MARS script by file name (the code lives in four folders)"""
    for d in SUBDIRS:
        f = os.path.join(CODE, d, name)
        if os.path.isfile(f):
            return f
    raise FileNotFoundError(f"{name} not found in mars/{{{','.join(SUBDIRS)}}}")


def describe():
    return dict(REPO=REPO, ROOT=ROOT, EAG=EAG, RUNS=RUNS, MODELS=MODELS)


if __name__ == "__main__":
    for k, v in describe().items():
        print(f"{k:7s} {v}  {'(exists)' if os.path.exists(v) else '(missing)'}")
