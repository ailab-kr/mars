# MARS environment -- `source setup/env.sh` (bash). Every variable can be exported before sourcing to override the default.
# Defaults = the layout the experiments ran with on the training PC (WSL2 Ubuntu, 2x RTX 5070 Ti 16 GB, 64 GB RAM).
export MARS_REPO=${MARS_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export MARS_ROOT=${MARS_ROOT:-$MARS_REPO/data}          # synth/ (in git) + memwork/ + sealed/ (never in git)
export MARS_EAG=${MARS_EAG:-$HOME/eag_runs}              # general_texts_gt400.parquet, lora_ext/, mem/
export MARS_RUNS=${MARS_RUNS:-$MARS_EAG/q4lora}          # p6/ p7/ p8/ r0/ r1/ dev/ grader/ ... (adapters, logs, HOLD/DONE files)
export MARS_MODELS=${MARS_MODELS:-$HOME/models}          # qwen4_hf/Qwen4-35B-A3B, qwen4/kenwaylabs-NVFP4, hf/Qwen3.5-0.8B, retr/
export MARS_VENV=${MARS_VENV:-$HOME/venv-train}          # training venv (setup/requirements-train.txt)
export MARS_TF=${MARS_TF:-$HOME/pylib/tf527}             # transformers 5.27.0 (+ kernels 0.19.1) installed with --target, put first on PYTHONPATH
# optional: MARS_CLAUDE_EXE / MARS_CODEX_EXE (strong_teach.py / ask_user.py teacher CLIs), VLLM_PORT (runs/vllm_serve.sh)
if [ -f "$MARS_VENV/bin/activate" ]; then source "$MARS_VENV/bin/activate"; else echo "env.sh: no venv at $MARS_VENV (set MARS_VENV)" >&2; fi
export PYTHONPATH=$MARS_TF:$MARS_REPO/mars
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$MARS_REPO/bin:$PATH                         # bin/mpy <script.py> args = python -u mars/<dir>/<script.py> args
