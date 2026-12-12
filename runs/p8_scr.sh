#!/bin/bash
# P8 step 1 screening chain: waits for step 0 (EP_DONE), then G0..G3: train -> dev eval; then score.
source "${MARS_REPO:?export MARS_REPO=<path of the mars repo>}/setup/env.sh" && cd "$MARS_ROOT"  # MARS template
export PYTHONPATH=${MARS_TF:-~/pylib/tf527}:$MARS_REPO/mars PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PREFLIGHT_CAP_GIB=15.0 PREFLIGHT_KILL_MIB=15872
Q=${MARS_RUNS:-~/eag_runs/q4lora}; S=$Q/p8/scr; L=$S/p8.log; mkdir -p $S/eval
log(){ echo "$(date +%m-%d_%T) $*" | tee -a $L; }
watchdog(){ local lf=$1; shift; "$@" > $lf 2>&1 & local pid=$! peak=0 m
  while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m
    if [ -n "$m" ] && [ "$m" -gt 15872 ]; then pkill -9 -P $pid; kill -9 $pid; log "WATCHDOG_KILL $m"; break; fi; sleep 1; done
  wait $pid; local rc=$?; log "watchdog: $(basename $lf) rc $rc peak $peak"; return $rc; }
while [ ! -e $Q/p8/EP_DONE ]; do sleep 30; done
touch $Q/P8_RUNNING; log "P8 step1 start"
for A in G0 G1 G2 G3; do
  [ -e $Q/HOLD_P8 ] && { log "HOLD_P8 -> stop"; break; }
  [ -s $S/eval/res_$A.json ] && { log "$A done already"; continue; }
  ADP=$S/p8_$A/lora
  if [ ! -s $ADP/adapter_config.json ]; then
    log "TRAIN $A: $(cat $S/train_$A.flags)"
    watchdog $S/train_$A.log mpy q4_lora.py train $(cat $S/train_$A.flags) --data $S/train_$A.jsonl --tag p8_$A --out $S
  fi
  [ -s $ADP/adapter_config.json ] || { log "$A: no adapter, skip"; continue; }
  watchdog $S/eval_$A.log mpy q4q_p8.py eval --arm $A --adapter $ADP
  log "$A: $(grep -E 'saved|step [0-9]+/' $S/train_$A.log | tail -n 1 | cut -c1-160)"
  CUDA_VISIBLE_DEVICES= mpy q4q_p8.py score > $S/score.txt 2>&1; log "$(grep 'P8 DECISION' $S/score.txt)"
done
rm -f $Q/P8_RUNNING; touch $S/SCR_DONE; log "P8 step1 DONE"
