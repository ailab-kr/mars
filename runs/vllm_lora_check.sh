#!/bin/bash
# vLLM LoRA eval check (p5_plan.md section 8, item 5). Prepared 12-11; run by vcheck_after_queue.sh once the GPU queue has drained.
# Starts vLLM NVFP4 TP=2 on :8793 with the P4 L1f adapter (same server flags as vllm_serve.sh + --enable-lora), 15360 MiB watchdog,
# runs q4q_vllm_lora_check.py on the fixed 200 rows, stops. If vLLM cannot load the Qwen4 MoE LoRA: record a finding (no workaround),
# then measure the base model only (engine/quantization effect vs the HF eval) so the engine question still gets a number.
set -u
Q=${MARS_RUNS:-~/eag_runs/q4lora}; V=$Q/vcheck; mkdir -p $V; LOG=$V/vllm_8793.log; PORT=8793; R=${MARS_ROOT:?export MARS_ROOT}
ADP=$Q/p4/p4_L1f/lora
lg(){ echo "$(date +%m-%d_%T) $*" | tee -a $V/vcheck.log; }
health(){ curl -sf --max-time 5 http://127.0.0.1:$PORT/health >/dev/null; }
stopv(){ [ -n "${WD:-}" ] && kill $WD 2>/dev/null; [ -n "${VP:-}" ] && kill $VP 2>/dev/null; sleep 8; pkill -9 -f "[v]llm serve .*--port $PORT"; pkill -9 -f '[V]LLM::'; sleep 3; }
startv(){ # $1 = extra flags
  ( unset PYTHONPATH VIRTUAL_ENV VIRTUAL_ENV_PROMPT PYTORCH_CUDA_ALLOC_CONF; export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venv-train/' | paste -sd:)
    export VLLM_ENGINE_READY_TIMEOUT_S=900 NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 VLLM_WORKER_MULTIPROC_METHOD=spawn; cd $V
    exec ~/venv-vllm/bin/vllm serve ~/models/qwen4/kenwaylabs-NVFP4 --served-model-name qwen4 --host 127.0.0.1 --port $PORT --trust-remote-code \
      --tensor-parallel-size 2 --max-model-len 16384 --max-num-seqs 32 --max-num-batched-tokens 2048 \
      --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --kv-cache-memory-bytes 1717986918 \
      --cudagraph-capture-sizes 1 2 4 8 16 24 32 --gpu-memory-utilization 0.90 \
      --engram-config '{"disk_offload": true}' --language-model-only --reasoning-parser qwen4 $1 ) >> $LOG 2>&1 < /dev/null &
  VP=$!
  ( while true; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' '); echo "$m" >> $V/mem.log
      if echo "$m" | awk '{exit !($1>15360||$2>15360)}'; then echo "$(date +%T) WATCHDOG_KILL $m" >> $LOG; pkill -9 -f "[v]llm serve .*--port $PORT"; pkill -9 -f '[V]LLM::'; exit 0; fi; sleep 1; done ) &
  WD=$!
  for i in $(seq 1 300); do health && return 0; kill -0 $VP 2>/dev/null || break; sleep 3; done; return 1; }
cd $R && source "${MARS_REPO:?}/setup/env.sh"
CUDA_VISIBLE_DEVICES= mpy preflight.py stage vcheck >> $V/vcheck.log || { lg "preflight FAILED (see vcheck.log)"; exit 3; }
lg "start with LoRA ($ADP)"; echo "===== $(date +%T) with LoRA" >> $LOG
if startv "--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules l1f=$ADP"; then
  lg "vLLM+LoRA up; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
  CUDA_VISIBLE_DEVICES= timeout 3600 mpy q4q_vllm_lora_check.py run --port $PORT --lora l1f --tag with_lora >> $V/vcheck.log 2>&1 || \
    CUDA_VISIBLE_DEVICES= mpy q4q_vllm_lora_check.py finding "vLLM started with the LoRA but requests failed: $(tail -2 $V/vcheck.log | tr '\n' ' ' | cut -c1-300)"
  stopv
else
  ERR=$(grep -E 'Error|error|not supported|NotImplemented|unexpected|target' $LOG | grep -v NVML | tail -3 | tr '\n' ' ' | cut -c1-500)
  stopv; CUDA_VISIBLE_DEVICES= mpy q4q_vllm_lora_check.py finding "vLLM 0.35.0rc1.dev731 could NOT start/load the Qwen4-35B-A3B NVFP4 + LoRA (P4 L1f, r16 attn_shared): $ERR (watchdog: $(grep -c WATCHDOG $LOG))"
  lg "LoRA load failed -> finding recorded; base-only run"; echo "===== $(date +%T) base only" >> $LOG
  if startv ""; then CUDA_VISIBLE_DEVICES= timeout 3600 mpy q4q_vllm_lora_check.py run --port $PORT --lora '' --tag base_only >> $V/vcheck.log 2>&1; fi
  stopv
fi
lg "done; peak MiB $(awk '{if($1>a)a=$1; if($2>b)b=$2} END{print a, b}' $V/mem.log); GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
