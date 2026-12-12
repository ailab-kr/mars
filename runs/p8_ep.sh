#!/bin/bash
# P8 step 0: P7 epoch curve (ep2 first, then ep1)
source "${MARS_REPO:?export MARS_REPO=<path of the mars repo>}/setup/env.sh" && cd "$MARS_ROOT"  # MARS template
export PYTHONPATH=${MARS_TF:-~/pylib/tf527}:$MARS_REPO/mars PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PREFLIGHT_CAP_GIB=15.0 PREFLIGHT_KILL_MIB=15872
Q=${MARS_RUNS:-~/eag_runs/q4lora}; O=$Q/p8; mkdir -p $O; L=$O/p8.log
log(){ echo "$(date +%m-%d_%T) $*" | tee -a $L; }
watchdog(){ local lf=$1; shift; "$@" > $lf 2>&1 & local pid=$! peak=0 m
  while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m
    if [ -n "$m" ] && [ "$m" -gt 15872 ]; then pkill -9 -P $pid; kill -9 $pid; log "WATCHDOG_KILL $m"; break; fi; sleep 1; done
  wait $pid; local rc=$?; log "watchdog: $(basename $lf) rc $rc peak $peak"; return $rc; }
touch $Q/P8_RUNNING
for e in 2 1; do
  log "P8 ep$e eval start"
  watchdog $O/eval_ep$e.log mpy q4q_p8_ep.py eval --ep $e
  watchdog $O/drift_ep$e.log mpy q4q_p8_ep.py drift --ep $e
  CUDA_VISIBLE_DEVICES= mpy q4q_p8_ep.py score --ep $e > $O/score_ep$e.txt 2>&1
  log "P8 ep$e: $(grep -E '^P7 +kf_v1|P7-L1f2\|v2 |type=why' $O/score_ep$e.txt | tr -s ' ' | tr '\n' ';')"
done
rm -f $Q/P8_RUNNING; touch $O/EP_DONE; log "P8 step0 DONE"
