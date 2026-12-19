#!/bin/bash
# P7s with the Unsloth NVFP4 trainer (12-12 user decision: resume MARS, train P7s with Unsloth; verification ladder steps 4-5).
# Same data/recipe as p7s_run.sh (q4_lora flags: bs 16, mb 8, 3,734 steps, seed 0, anchor cache 32, save epochs) ->
# confirm eval -> OOD drift -> compare vs P7. Waits for R1_DONE and idle GPUs; HOLD_P7S stops it before training.
source "${MARS_REPO:?export MARS_REPO=<path of the mars repo>}/setup/env.sh" && cd "$MARS_ROOT"  # MARS template
export PYTHONPATH=~/pylib/tf527 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=$MARS_RUNS; D=$Q/p7s; L=$D/p7s.log; mkdir -p $D
UPY=${UNSLOTH_PY:-$HOME/venv-uns2/bin/python}
log(){ echo "$(date +%m-%d_%T) $*" | tee -a $L; }
watchdog(){ local lf=$1; shift; "$@" > $lf 2>&1 & local pid=$! peak=0 m av
  while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m
    if [ -n "$m" ] && [ "$m" -gt 15872 ]; then pkill -9 -P $pid; kill -9 $pid; log "WATCHDOG_KILL GPU $m"; break; fi
    if [ "$av" -lt 4096 ]; then pkill -9 -P $pid; kill -9 $pid; log "WATCHDOG_KILL RAM ${av} MiB"; break; fi; sleep 2; done
  wait $pid; local rc=$?; log "watchdog: $(basename $lf) rc $rc peak $peak"; return $rc; }
gpus_idle(){ local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ -n "$m" ] && [ "$m" -lt 1500 ]; }
log "P7s(Unsloth) waiting for R1_DONE"
while [ ! -e $Q/r1/R1_DONE ]; do [ -e $Q/HOLD_P7S ] && { log "HOLD_P7S -> stop"; exit 0; }; sleep 60; done
n=0; until gpus_idle; do sleep 60; n=$((n+1)); [ $n -gt 180 ] && { log "GPUs busy 3 h -> stop"; exit 1; }; done
[ -e $Q/HOLD_P7S ] && { log "HOLD_P7S -> stop"; exit 0; }
ADP=$D/p7_P7s/lora
if [ ! -s $ADP/adapter_config.json ]; then
  log "TRAIN P7s with Unsloth NVFP4 (mars/train/uns_lora.py)"
  watchdog $D/train_P7s.log timeout 21600 $UPY -u $MARS_REPO/mars/train/uns_lora.py --data $D/train_P7s.jsonl --tag p7_P7s --out $D \
    --bs 16 --mb 8 --steps 3734 --seed 0 --anchor_cache 32 --save_epochs --ref_adapter $Q/p7/p7_P7/lora
fi
[ -s $ADP/adapter_config.json ] || { log "P7s: no final adapter"; exit 1; }
[ -s $D/eval/res_P7.json ] || watchdog $D/eval_P7s.log mpy q4q_p7s.py eval
[ -s $D/eval/drift_ood.json ] || watchdog $D/drift_P7s.log mpy q4q_p7s.py drift
CUDA_VISIBLE_DEVICES= mpy q4q_p7s.py compare > $D/compare_stdout.txt 2>&1; log "compare rc $?"
touch $D/P7S_DONE; log "P7s DONE"
