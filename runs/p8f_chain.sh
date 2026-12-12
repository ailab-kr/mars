#!/bin/bash
# P8 step 2 chain: wait for step 1 (SCR_DONE) -> F -> Fvol: train (watchdog) -> confirm eval -> OOD drift -> compare (CPU)
source "${MARS_REPO:?export MARS_REPO=<path of the mars repo>}/setup/env.sh" && cd "$MARS_ROOT"  # MARS template
export PYTHONPATH=${MARS_TF:-~/pylib/tf527}:$MARS_REPO/mars PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PREFLIGHT_CAP_GIB=15.0 PREFLIGHT_KILL_MIB=15872
Q=${MARS_RUNS:-~/eag_runs/q4lora}; P8=$Q/p8; L=$P8/p8f.log
log(){ echo "$(date +%m-%d_%T) $*" | tee -a $L; }
watchdog(){ local lf=$1; shift; "$@" > $lf 2>&1 & local pid=$! peak=0 m
  while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m
    if [ -n "$m" ] && [ "$m" -gt 15872 ]; then pkill -9 -P $pid; kill -9 $pid; log "WATCHDOG_KILL $m"; break; fi; sleep 1; done
  wait $pid; local rc=$?; log "watchdog: $(basename $lf) rc $rc peak $peak"; return $rc; }
while [ ! -e $P8/scr/SCR_DONE ]; do sleep 30; done
touch $Q/P8F_RUNNING; log "P8 step2 start"
for A in F Fvol; do
  [ -e $Q/HOLD_P8F ] && { log "HOLD_P8F -> stop"; break; }
  D=$P8/$A; ADP=$D/p8_$A/lora
  if [ ! -s $ADP/adapter_config.json ]; then
    log "TRAIN $A: $(cat $D/train_$A.flags)"
    watchdog $D/train_$A.log timeout 30000 mpy q4_lora.py train $(cat $D/train_$A.flags) --data $D/train_$A.jsonl --tag p8_$A --out $D
  fi
  [ -s $ADP/adapter_config.json ] || { log "$A: no final adapter (see train log)"; continue; }
  [ -s $D/eval/res_P7.json ] || watchdog $D/eval_$A.log mpy q4q_p8f.py eval --arm $A
  [ -s $D/eval/drift_ood.json ] || watchdog $D/drift_$A.log mpy q4q_p8f.py drift --arm $A
  CUDA_VISIBLE_DEVICES= mpy q4q_p8f.py compare > $P8/F/compare_stdout.txt 2>&1; log "compare after $A rc $?: $(grep -E '^F-P7\|v2 |^F-Fvol\|v2 ' $P8/F/compare_report.txt 2>/dev/null | tr -s ' ' | tr '\n' ';')"
done
rm -f $Q/P8F_RUNNING; touch $P8/P8F_DONE; log "P8 step2 DONE"
