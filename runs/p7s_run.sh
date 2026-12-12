#!/bin/bash
# P7s chain (12-12): after the overnight chain (R1_DONE) and the Basalt bench (BENCH_DONE or bench launcher gone) and idle GPUs:
# train P7s (synthetic-only replay) -> confirm eval -> OOD drift -> compare vs P7. HOLD_P7S stops it before training.
cd "${MARS_ROOT:?set MARS_ROOT}" && source "${MARS_VENV:-$HOME/venv-train}/bin/activate"
export PYTHONPATH=~/pylib/tf527 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PREFLIGHT_CAP_GIB=15.0 PREFLIGHT_KILL_MIB=15872
Q=~/eag_runs/q4lora; D=$Q/p7s; L=$D/p7s.log; mkdir -p $D
log(){ echo "$(date +%m-%d_%T) $*" | tee -a $L; }
watchdog(){ local lf=$1; shift; "$@" > $lf 2>&1 & local pid=$! peak=0 m
  while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m
    if [ -n "$m" ] && [ "$m" -gt 15872 ]; then pkill -9 -P $pid; kill -9 $pid; log "WATCHDOG_KILL $m"; break; fi; sleep 1; done
  wait $pid; local rc=$?; log "watchdog: $(basename $lf) rc $rc peak $peak"; return $rc; }
gpus_idle(){ local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ -n "$m" ] && [ "$m" -lt 1500 ]; }
log "P7s waiting for R1_DONE"
while [ ! -e $Q/r1/R1_DONE ]; do sleep 60; done
log "R1_DONE seen; waiting for Basalt bench to finish"
while [ ! -e ~/basalt/BENCH_DONE ] && pgrep -f bench_run.sh > /dev/null; do sleep 60; done
n=0; until gpus_idle; do sleep 60; n=$((n+1)); [ $n -gt 180 ] && { log "GPUs busy 3 h -> stop"; exit 1; }; done
[ -e $Q/HOLD_P7S ] && { log "HOLD_P7S -> stop"; exit 0; }
[ -s $D/train_P7s.jsonl ] || CUDA_VISIBLE_DEVICES= python -u q4q_p7s.py data >> $L 2>&1
ADP=$D/p7_P7s/lora
if [ ! -s $ADP/adapter_config.json ]; then
  log "TRAIN P7s: $(cat $D/train_P7s.flags)"
  watchdog $D/train_P7s.log timeout 30000 python -u q4_lora.py train $(cat $D/train_P7s.flags) --data $D/train_P7s.jsonl --tag p7_P7s --out $D
fi
[ -s $ADP/adapter_config.json ] || { log "P7s: no final adapter"; exit 1; }
[ -s $D/eval/res_P7.json ] || watchdog $D/eval_P7s.log python -u q4q_p7s.py eval
[ -s $D/eval/drift_ood.json ] || watchdog $D/drift_P7s.log python -u q4q_p7s.py drift
CUDA_VISIBLE_DEVICES= python -u q4q_p7s.py compare > $D/compare_stdout.txt 2>&1; log "compare rc $?"
touch $D/P7S_DONE; log "P7s DONE"
