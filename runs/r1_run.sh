#!/bin/bash
# P9 R1 launcher (prepared 12-12, NOT started automatically): wait for R0 (r0/R0_DONE) and idle GPUs ->
# gen B0g + P7 (+ F if its adapter exists; one model load, adapters switched; GPU watchdog 15872 MiB like r0_run.sh) -> score (CPU).
# Stop before start: touch ~/eag_runs/q4lora/HOLD_R1
source "${MARS_REPO:?export MARS_REPO=<path of the mars repo>}/setup/env.sh" && cd "$MARS_ROOT"  # MARS template
export PYTHONPATH=${MARS_TF:-~/pylib/tf527}:$MARS_REPO/mars PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=${MARS_RUNS:-~/eag_runs/q4lora}; R=$Q/r1; L=$R/r1.log; mkdir -p $R
log(){ echo "$(date +%m-%d_%T) $*" | tee -a $L; }
watchdog(){ local lf=$1; shift; "$@" > $lf 2>&1 & local pid=$! peak=0 m
  while kill -0 $pid 2>/dev/null; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m
    if [ -n "$m" ] && [ "$m" -gt 15872 ]; then pkill -9 -P $pid; kill -9 $pid; log "WATCHDOG_KILL $m"; break; fi; sleep 1; done
  wait $pid; local rc=$?; log "watchdog: $(basename $lf) rc $rc peak $peak"; return $rc; }
gpus_idle(){ local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ -n "$m" ] && [ "$m" -lt 1500 ]; }
[ -s $R/r1set.jsonl ] || { log "no $R/r1set.jsonl (run q4q_r1set.py build) -> stop"; exit 1; }
log "R1 waiting for $Q/r0/R0_DONE"
while [ ! -e $Q/r0/R0_DONE ]; do [ -e $Q/HOLD_R1 ] && { log "HOLD_R1 -> stop"; exit 0; }; sleep 60; done
[ -e $Q/HOLD_R1 ] && { log "HOLD_R1 -> stop"; exit 0; }
n=0; while ! gpus_idle; do sleep 60; n=$((n+1)); [ $n -ge 120 ] && { log "GPUs not idle after 2 h -> stop"; exit 3; }; done
[ -e $Q/HOLD_R1 ] && { log "HOLD_R1 -> stop"; exit 0; }
touch $Q/R1_RUNNING; log "R1 gen start (B0g, P7, F if present)"
watchdog $R/gen.log timeout 10800 mpy q4q_r1run.py gen --arms B0g,P7,F
rc=$?; grep -E "SKIP arm|r1 prompts|adapter check|r1 gen" $R/gen.log | while read -r l; do log "  $l"; done
if [ -s $R/pred_B0g.jsonl ] && [ -s $R/pred_P7.jsonl ]; then
  CUDA_VISIBLE_DEVICES= mpy q4q_r1run.py score > $R/score_stdout.txt 2>&1; log "score rc $?: $(grep -E '^VERDICT' $R/report.txt)"
else
  log "gen rc $rc: predictions missing (see $R/gen.log) -> no score"
fi
rm -f $Q/R1_RUNNING; touch $R/R1_DONE; log "R1 DONE"