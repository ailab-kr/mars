#!/bin/bash
# P9 R0 launcher (prepared 12-12, NOT started automatically): wait for P8 step 2 (P8F_DONE) and idle GPUs ->
# gen B0g + P7 (one model load, adapter switched; GPU watchdog 15872 MiB like p8f_chain.sh) -> score (CPU).
# Stop before start: touch ~/eag_runs/q4lora/HOLD_R0
source "${MARS_REPO:?export MARS_REPO=<path of the mars repo>}/setup/env.sh" && cd "$MARS_ROOT"  # MARS template
export PYTHONPATH=${MARS_TF:-~/pylib/tf527}:$MARS_REPO/mars PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=${MARS_RUNS:-~/eag_runs/q4lora}; R=$Q/r0; L=$R/r0.log; mkdir -p $R
log(){ echo "$(date +%m-%d_%T) $*" | tee -a $L; }
watchdog(){ local lf=$1; shift; "$@" > $lf 2>&1 & local pid=$! peak=0 m
  while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m
    if [ -n "$m" ] && [ "$m" -gt 15872 ]; then pkill -9 -P $pid; kill -9 $pid; log "WATCHDOG_KILL $m"; break; fi; sleep 1; done
  wait $pid; local rc=$?; log "watchdog: $(basename $lf) rc $rc peak $peak"; return $rc; }
gpus_idle(){ local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ -n "$m" ] && [ "$m" -lt 1500 ]; }
log "R0 waiting for $Q/p8/P8F_DONE"
while [ ! -e $Q/p8/P8F_DONE ]; do sleep 60; done
[ -e $Q/HOLD_R0 ] && { log "HOLD_R0 -> stop"; exit 0; }
n=0; while ! gpus_idle; do sleep 60; n=$((n+1)); [ $n -ge 120 ] && { log "GPUs not idle after 2 h -> stop"; exit 3; }; done
[ -s $R/gold.jsonl ] || { CUDA_VISIBLE_DEVICES= mpy q4q_r0.py index >> $L 2>&1 || { log "index failed"; exit 1; }; }
touch $Q/R0_RUNNING; log "R0 gen start (B0g, P7)"
watchdog $R/gen.log timeout 10800 mpy q4q_r0.py gen --arms B0g,P7
rc=$?
if [ -s $R/gen_B0g.jsonl ] && [ -s $R/gen_P7.jsonl ]; then
  CUDA_VISIBLE_DEVICES= mpy q4q_r0.py score > $R/score_stdout.txt 2>&1; log "score rc $?: $(grep -E '^PRIMARY' $R/report.txt)"
else
  log "gen rc $rc: generations missing (see $R/gen.log) -> no score"
fi
rm -f $Q/R0_RUNNING; touch $R/R0_DONE; log "R0 DONE"
