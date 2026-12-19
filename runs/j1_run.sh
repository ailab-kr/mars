#!/bin/bash
# J1 stop-judgment training (docs/strategy/j1_plan.md, pre-registered 12-13). Waits for the Basalt P7s swap test to finish and idle GPUs,
# trains P7J from the P7s adapter (Unsloth NVFP4, J-train + P7s replay, 1 epoch, lr 1e-4, mb 2), then R1 gen -> confirm eval ->
# drift -> compare -> R1 score + J1 verdict. HOLD_J1 stops it before training.
source "${MARS_REPO:?export MARS_REPO=<path of the mars repo>}/setup/env.sh" && cd "$MARS_ROOT"
export PYTHONPATH=~/pylib/tf527 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=$MARS_RUNS; D=$Q/j1; L=$D/j1.log; mkdir -p $D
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
log "J1 waiting for the Basalt P7s swap test"
while [ ! -e ~/basalt/lora_swap/P7S_SWAP_DONE ]; do [ -e $Q/HOLD_J1 ] && { log "HOLD_J1 -> stop"; exit 0; }; sleep 30; done
n=0; until gpus_idle; do sleep 30; n=$((n+1)); [ $n -gt 360 ] && { log "GPUs busy 3 h -> stop"; exit 1; }; done
[ -e $Q/HOLD_J1 ] && { log "HOLD_J1 -> stop"; exit 0; }
ADP=$D/p7_P7J/lora
if [ ! -s $ADP/adapter_config.json ]; then
  log "TRAIN P7J (uns_lora_j.py, init P7s)"
  watchdog $D/train_P7J.log timeout 21600 $UPY -u $MARS_REPO/mars/train/uns_lora_j.py --data $D/train_P7J.jsonl --tag p7_P7J --out $D \
    --bs 16 --mb 2 --epochs 1 --lr 1e-4 --seed 0 --anchor_cache 32 --init_adapter $Q/p7s/p7_P7s/lora --ref_adapter $Q/p7s/p7_P7s/lora
fi
[ -s $ADP/adapter_config.json ] || { log "J1: no final adapter"; exit 1; }
[ -s $D/r1/pred_F.jsonl ] || watchdog $D/r1gen.log mpy q4q_j1eval.py r1gen
[ -s $D/eval/res_P7.json ] || watchdog $D/eval_P7J.log mpy q4q_j1eval.py eval
[ -s $D/eval/drift_ood.json ] || watchdog $D/drift_P7J.log mpy q4q_j1eval.py drift
CUDA_VISIBLE_DEVICES= mpy q4q_j1eval.py compare > $D/compare_stdout.txt 2>&1; log "compare rc $?"
CUDA_VISIBLE_DEVICES= mpy q4q_j1eval.py r1score > $D/r1score_stdout.txt 2>&1; log "r1score rc $?"
touch $D/J1_DONE; log "J1 DONE"
