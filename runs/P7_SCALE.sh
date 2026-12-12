#!/bin/bash
# P7 data-volume scale-up chain (memwork/strategy/p7_scale_plan.md, pre-registered 12-11 ~10:00 before any P6 result).
# Called by p6/P6_SCREEN.sh after the P6 screening (also after a P6 failure); HOLD_P7 in ~/eag_runs/q4lora skips it.
# Order: decide (P6 rule) -> vLLM: third fact pass + format generations for ALL facts -> stop -> data (CPU) -> preflight (mb 8, fallback 4)
#        -> plan (epochs to fit <= 5 h and the 08:50 deadline) -> train (15,360 MiB watchdog) -> confirm eval (no RAG) -> score -> optional judge.
# Engine rule: new data only from vLLM NVFP4 (vllm_serve.sh); on a vLLM failure stop, never fall back to llama.cpp.
# Success = output files exist (not rc).  P7_DRY=1: offline dry run (stub model, *_dry paths, no GPU, fake eval).
set -u
source "${MARS_REPO:?export MARS_REPO=<path of the mars repo>}/setup/env.sh" && cd "$MARS_ROOT"  # MARS template
export PREFLIGHT_CAP_GIB=15.0 PREFLIGHT_KILL_MIB=15872  # 12-11 16:40 amendment A4
Q=${MARS_RUNS:-~/eag_runs/q4lora}; DRY=${P7_DRY:-0}
if [ "$DRY" = 1 ]; then P7=$Q/p7_dry; DF="--dry"; SF="--dry --stub"; else P7=$Q/p7; DF=""; SF=""; fi
L=$P7/p7.log; mkdir -p $P7/eval; rm -f $P7/P7_FAILED $P7/P7_DONE $P7/P7_DEFERRED
ORGS=${P7_ORGS:-s000,s002,s004,s006,s008,s010,s012,s014,s016,s018,s020,s022,s024,s026,s028}
P6SCORE=${P7_P6SCORE:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log(){ echo "$(date +%m-%d_%T) $*" | tee -a $L; }
VLLM_UP=0
vstart(){ [ "$DRY" = 1 ] && return 0; $Q/vllm_serve.sh start > $P7/vllm_start_$1.txt 2>&1; cat $P7/vllm_start_$1.txt >> $L; grep -q PROBE_OK $P7/vllm_start_$1.txt && VLLM_UP=1; }
vstop(){ [ "$DRY" = 1 ] && return 0; [ $VLLM_UP = 1 ] && { $Q/vllm_serve.sh stop >> $L 2>&1; VLLM_UP=0; }; return 0; }
fail(){ log "P7 FAILED: $*"; echo "$(date +%m-%d_%T) $*" > $P7/P7_FAILED; vstop; exit 1; }
waitx(){ [ "$DRY" = 1 ] && return 0; while [ -e $Q/TIMING_EXCLUSIVE ] || [ -e $Q/P5_CHAIN_RUNNING ]; do sleep 30; done; }
watchdog(){  # $1 log file, rest = command; kill the job if any card > 15872 MiB (15.5 GiB/card hard cap, 12-11 16:40 user: use GPU max)
  local lf=$1; shift; "$@" > $lf 2>&1 & local pid=$! peak=0 killed=0 m
  while kill -0 $pid 2>/dev/null; do
    if [ "$DRY" != 1 ]; then
      m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
      if [ -n "$m" ]; then [ "$m" -gt "$peak" ] && peak=$m
        if [ "$m" -gt 15872 ]; then pkill -9 -P $pid; kill -9 $pid; killed=1; log "WATCHDOG_KILL at $m MiB (> 15872)"; break; fi; fi
    fi; sleep 1; done
  wait $pid; local rc=$?; log "watchdog: $(basename $lf) rc $rc peak $peak MiB killed $killed"; return $rc; }
PY="mpy q4q_p7.py"
[ -e $Q/HOLD_P7 ] && { log "HOLD_P7 present -> P7 not started"; exit 0; }
touch $Q/P7_CHAIN_RUNNING; trap 'rm -f $Q/P7_CHAIN_RUNNING' EXIT
log "P7 start (dry=$DRY, deadline 2026-12-12 08:50; P6 done=$(ls $Q/p6/P6_SCREEN_DONE 2>/dev/null) failed=$(cat $Q/p6/P6_FAILED 2>/dev/null))"
# 0. static preflight (scripts, inputs, Windows C: >= 20 GiB)
CUDA_VISIBLE_DEVICES= python - >> $L 2>&1 <<EOF || fail "static preflight"
import os, sys, preflight as P
H = os.getcwd(); fb2 = os.path.join(H, "memwork", "selfstudy_qwen4_fb2"); O = "$ORGS".split(","); Q = os.path.expanduser("$Q")
ok = P.check(execs=[] if "$DRY" == "1" else [Q + "/vllm_serve.sh"],
             files=[os.path.join(H, f) for f in ("q4q_p7.py", "q4q_p6.py", "q4q_connect.py", "q4q_factbind.py", "q4_lora.py", "q4q_p4eval.py", "preflight.py",
                                                  "grader_v2.py", "grader_v2_rescore.py", "grader_v2_judge.py", "q4q_b0g.py")]
             + [Q + "/p5/eval/res_L1f2.json", Q + "/p4/eval/res_B0g.json"] + [os.path.join(fb2, f"_stats_{o}.json") for o in O],
             dirs=["~/pylib/tf527", "~/models/qwen4/kenwaylabs-NVFP4"])
sys.exit(0 if ok else 3)
EOF
# 1. decision (pre-registered rule, p7_scale_plan.md section 3)
SC=""; [ -n "$P6SCORE" ] && SC="--p6_score $P6SCORE"
CUDA_VISIBLE_DEVICES= $PY decide $DF $SC >> $P7/steps.out 2>&1 || fail "decide"
GENS=$(CUDA_VISIBLE_DEVICES= $PY decide $DF $SC --print_gens) || fail "decide gens"
# 2. generation on vLLM (third fact pass, pool, format generations for all facts)
waitx; vstart gen; [ "$DRY" = 1 ] || [ $VLLM_UP = 1 ] || fail "vLLM start/probe"
CUDA_VISIBLE_DEVICES= $PY facts-gen $SF --orgs $ORGS --port 8790 --concurrency 12 > $P7/gen_facts.log 2>&1 || fail "facts-gen (see $P7/gen_facts.log)"
CUDA_VISIBLE_DEVICES= $PY pool $DF --orgs $ORGS >> $P7/steps.out 2>&1 || fail "pool"
for g in $GENS; do
  CUDA_VISIBLE_DEVICES= $PY gen $SF --arm $g --orgs $ORGS --port 8790 --concurrency 12 > $P7/gen_$g.log 2>&1 || fail "gen $g (see $P7/gen_$g.log)"
done
vstop
# 3. training file (CPU)
CUDA_VISIBLE_DEVICES= $PY data $DF >> $P7/steps.out 2>&1 || fail "data"
[ -s $P7/train_P7.jsonl ] || fail "no train_P7.jsonl"
# 4. preflight (20 steps on the longest items, --mb 8 then --mb 4) + epoch plan
waitx
$PY preflight $DF >> $P7/steps.out 2>&1 || fail "preflight failed at --mb 8 and --mb 4"
CUDA_VISIBLE_DEVICES= $PY plan $DF >> $P7/steps.out 2>&1; rc=$?
if [ $rc = 2 ]; then touch $P7/P7_DEFERRED; log "P7 DEFERRED (does not fit before the deadline; data kept)"; exit 0; fi
[ $rc = 0 ] || fail "plan"
# 5. train
export PYTHONPATH=${MARS_TF:-~/pylib/tf527}:$MARS_REPO/mars
F=$(cat $P7/train_P7.flags); TS=$(python -c "import json; print(json.load(open('$P7/plan_P7.json'))['timeout_s'])")
ADP=$P7/p7_P7/lora; TAG=""
if [ "$DRY" = 1 ]; then log "DRY: training skipped (would run: q4_lora.py train $F --data $P7/train_P7.jsonl --tag p7_P7 --out $P7, timeout ${TS}s)"
else
  waitx; log "TRAIN p7_P7: $F (timeout ${TS}s)"
  watchdog $P7/train_P7.log timeout $TS mpy q4_lora.py train $F --data $P7/train_P7.jsonl --tag p7_P7 --out $P7
  if [ ! -s $ADP/adapter_config.json ]; then  # timeout / crash: the last epoch checkpoint is evaluated, labelled exploratory
    E=$(ls -d $P7/p7_P7/lora_ep* 2>/dev/null | sort -V | tail -1)
    [ -n "$E" ] || fail "train: no adapter and no epoch checkpoint (see $P7/train_P7.log)"
    ADP=$E; TAG="EXPLORATORY: final adapter missing, evaluating $(basename $E)"; log "$TAG"; echo "$TAG" > $P7/EVAL_IS_EPOCH_CHECKPOINT
  fi
fi
# 6. confirm eval (2,340 rows, no RAG; RAG arm skipped by plan) + score
if [ "$DRY" = 1 ]; then CUDA_VISIBLE_DEVICES= $PY fake-eval $DF >> $P7/steps.out 2>&1 || fail "fake eval"
else watchdog $P7/eval_P7.log mpy q4q_p7.py eval --adapter $ADP; fi
[ -s $P7/eval/res_P7.json ] || fail "eval (see $P7/eval_P7.log)"
CUDA_VISIBLE_DEVICES= $PY score $DF > $P7/score.txt 2>&1 || fail "score"
log "P7 score: $(grep VERDICT $P7/score.txt | cut -c1-400)"
# 6b. exploratory out-of-distribution drift probe (base / L1f2 / P7, one load, ~4 min) if >= 15 min remain
if [ "$DRY" != 1 ] && [ "$($PY left)" -ge 15 ] && [ -s $ADP/adapter_config.json ]; then
  watchdog $P7/drift_ood.log mpy q4q_p7.py drift-ood --adapter $ADP && CUDA_VISIBLE_DEVICES= $PY score > $P7/score.txt 2>&1
fi
# 7. optional: LLM judge on the ambiguous P7 rows (only if the judge was adopted and >= 20 min remain)
if CUDA_VISIBLE_DEVICES= $PY judge-gate $DF >> $P7/steps.out 2>&1 && [ "$DRY" != 1 ]; then
  waitx; vstart judge && { CUDA_VISIBLE_DEVICES= $PY judge --port 8790 >> $P7/steps.out 2>&1; vstop; CUDA_VISIBLE_DEVICES= $PY score > $P7/score.txt 2>&1; log "P7 re-scored with judge"; }
  vstop
fi
touch $P7/P7_DONE; log "P7 DONE"
