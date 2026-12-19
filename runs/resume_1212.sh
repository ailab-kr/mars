#!/bin/bash
# MARS resume (12-12 ~23:30, user: "MARS를 재개"): Basalt bench (running) -> Unsloth trainer smoke -> optional Basalt LoRA-swap
# test slot -> R0 -> R1 -> P7s (Unsloth). F / F-vol stay held (HOLD_P8F). Stop at any gate: touch $MARS_RUNS/HOLD_RESUME.
source "${MARS_REPO:?export MARS_REPO=<path of the mars repo>}/setup/env.sh" && cd "$MARS_ROOT"
export PYTHONPATH=~/pylib/tf527 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q=$MARS_RUNS; L=$Q/resume_1212.log
log(){ echo "$(date +%m-%d_%T) $*" | tee -a $L; }
held(){ [ -e $Q/HOLD_RESUME ] && { log "HOLD_RESUME -> stop"; exit 0; }; return 0; }
log "resume: waiting for Basalt bench (~/basalt/BENCH_DONE)"
while [ ! -e ~/basalt/BENCH_DONE ]; do held; sleep 60; done
log "bench done: $(cat ~/basalt/BENCH_DONE)"; sleep 30
held
# 1) smoke: 20 steps, adapter layout check against P7
S=$Q/p7s/smoke; mkdir -p $S
log "smoke: uns_lora.py 20 steps"
timeout 1800 $HOME/venv-uns2/bin/python -u $MARS_REPO/mars/train/uns_lora.py --data $Q/p7s/train_P7s.jsonl --tag uns --out $S \
  --smoke --anchor_every 5 --anchor_cache 8 --ref_adapter $Q/p7/p7_P7/lora > $S/smoke.log 2>&1
rc=$?; log "smoke rc $rc: $(grep -E 'preflight|step 20/|adapter saved|Error' $S/smoke.log | tail -3 | tr '\n' ' ')"
[ $rc -eq 0 ] || { log "smoke failed -> stop (R0/R1/P7s not started)"; exit 1; }
# 2) Basalt LoRA-swap test slot: if the swap tool is ready, ~/basalt/lora_swap/RUN_TEST exists -> wait for SWAP_DONE (max 2 h)
if [ -e ~/basalt/lora_swap/RUN_TEST ]; then
  log "waiting for Basalt swap test (SWAP_DONE)"; n=0
  while [ ! -e ~/basalt/lora_swap/SWAP_DONE ] && [ $n -lt 120 ]; do held; sleep 60; n=$((n+1)); done
fi
held
# 3) R0 -> R1 -> P7s
rm -f $Q/HOLD_R0 $Q/HOLD_R1 $Q/HOLD_P7S
[ -e $Q/p8/P8F_DONE ] || { touch $Q/p8/P8F_DONE; log "P8F_DONE touched (R0 standalone; F/F-vol stay held)"; }
log "R0 start"; bash $MARS_REPO/runs/r0_run.sh > $Q/r0/run.out 2>&1; log "R0 rc $? $(ls $Q/r0/R0_DONE 2>/dev/null)"
held
log "R1 start"; bash $MARS_REPO/runs/r1_run.sh > $Q/r1/run.out 2>&1; log "R1 rc $? $(ls $Q/r1/R1_DONE 2>/dev/null)"
held
log "P7s(Unsloth) start"; bash $MARS_REPO/runs/p7s_uns_run.sh > $Q/p7s/run_uns.out 2>&1; log "P7s rc $?"
touch $Q/RESUME_1212_DONE; log "resume chain DONE"
