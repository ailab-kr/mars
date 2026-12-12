#!/bin/bash
# vLLM generation server for Qwen4-35B-A3B on 2x RTX 5070 Ti (2-GPU TP=2), drop-in for llama-server :8790.
# usage: vllm_serve.sh start|stop|health|status        (measured 12-10, memwork/strategy/q4_speed_knowhow.md)
#  - model kenwaylabs/Qwen4-35B-A3B-NVFP4 (NVFP4 experts, FP8 n-gram table via disk_offload), vLLM nightly 0.35.0rc1.dev731 in ~/venv-vllm
#  - KV 1.6 GiB/card fp8, CUDA graphs 1..32, batched 2048, max-model-len 16384, max-num-seqs 32, trust-remote-code (official Qwen tokenizer code)
#  - watchdog: kills vLLM if any card > 15360 MiB (15 GiB cap)
#  - client calls: /v1/chat/completions with chat_template_kwargs {"enable_thinking": false} work (same prompt rendering as llama.cpp).
#    Not available vs llama.cpp: "timings" (cache_n, *_per_second) and /slots. Unknown fields like cache_prompt are ignored.
#  - DIFFERENT quantization from llama.cpp Q4_K_M: greedy outputs differ (0/10 identical) -> record the engine per org in ENGINE_MANIFEST.txt
set -u
Q=${MARS_RUNS:-~/eag_runs/q4lora}; T=$Q/vllm; mkdir -p $T
PORT=${VLLM_PORT:-8790}; PIDF=$T/vllm_$PORT.pid; WDF=$T/watchdog_$PORT.pid; LOG=$T/vllm_$PORT.log
MODEL=${MARS_MODELS:-~/models}/qwen4/kenwaylabs-NVFP4
health(){ curl -sf --max-time 5 http://127.0.0.1:$PORT/health >/dev/null; }
probe(){ # one real request exactly like strong_teach.q4_chat (no "model" field)
  curl -s --max-time 120 http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":16,"temperature":0,"top_p":1.0,"cache_prompt":true,"chat_template_kwargs":{"enable_thinking":false}}' \
    | python3 -c 'import sys,json
d=json.load(sys.stdin)
print("PROBE_OK", repr(d["choices"][0]["message"].get("content"))) if "choices" in d else print("PROBE_FAIL", str(d)[:300])'; }
stop(){
  [ -f $WDF ] && kill $(cat $WDF) 2>/dev/null; rm -f $WDF
  [ -f $PIDF ] && kill $(cat $PIDF) 2>/dev/null
  for i in $(seq 1 20); do pgrep -f "[v]llm serve .*--port $PORT" >/dev/null || break; sleep 1; done
  pkill -9 -f "[v]llm serve .*--port $PORT"; pkill -9 -f '[V]LLM::'; rm -f $PIDF; sleep 2
  echo "stopped; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"; }
case "${1:-}" in
start)
  if health || ss -ltn | grep -q ":$PORT "; then echo "port $PORT already in use (llama-server or vLLM running?) -> not starting"; exit 1; fi
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1500' | wc -l)
  [ "$busy" = 0 ] || { echo "GPUs not free ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')) -> not starting"; exit 1; }
  export VLLM_ENGINE_READY_TIMEOUT_S=900 NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
  cd $T
  # 12-11: start from a clean env like the 12-10 measurements. vLLM enables FlashInfer only if `ninja` is on PATH
  # (vllm/utils/flashinfer.py has_flashinfer); ~/venv-train/bin has ninja, so an activated venv-train switched linear+MoE
  # to FlashInfer fp4 kernels that JIT-compile (nvcc OOM 01:24; fused_moe_120 = 96 objects). Clean env = prebuilt CUTLASS.
  unset PYTHONPATH VIRTUAL_ENV VIRTUAL_ENV_PROMPT PYTORCH_CUDA_ALLOC_CONF
  PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venv-train/' | paste -sd:)
  setsid nohup ~/venv-vllm/bin/vllm serve $MODEL --served-model-name qwen4 --host 127.0.0.1 --port $PORT --trust-remote-code \
    --tensor-parallel-size 2 --max-model-len 16384 --max-num-seqs 32 --max-num-batched-tokens 2048 \
    --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --kv-cache-memory-bytes 1717986918 \
    --cudagraph-capture-sizes 1 2 4 8 16 24 32 --gpu-memory-utilization 0.90 \
    --engram-config '{"disk_offload": true}' --language-model-only --reasoning-parser qwen4 >> $LOG 2>&1 < /dev/null &
  echo $! > $PIDF; disown
  setsid nohup bash -c "while true; do m=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ');
    if echo \"\$m\" | awk '{exit !(\$1>15360||\$2>15360)}'; then echo \"\$(date +%T) WATCHDOG_KILL \$m\" >> $LOG; kill -9 \$(cat $PIDF); pkill -9 -f '[V]LLM::'; exit 0; fi; sleep 1; done" > /dev/null 2>&1 < /dev/null &
  echo $! > $WDF; disown
  for i in $(seq 1 200); do health && break; kill -0 $(cat $PIDF) 2>/dev/null || break; sleep 3; done
  if health; then echo "vLLM up on :$PORT (pid $(cat $PIDF)); $(grep -E 'GPU KV cache size' $LOG | tail -1 | sed 's/.*GPU KV/GPU KV/'); GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"; probe
  else echo "vLLM FAILED to start, see $LOG: $(grep -E 'Error' $LOG | grep -v NVML | tail -2 | cut -c1-200)"; stop; exit 1; fi ;;
stop) stop ;;
health) health && { echo "healthy :$PORT"; probe; } || { echo "not healthy :$PORT"; exit 1; } ;;
status) health && echo "up" || echo "down"; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '; echo; grep -c WATCHDOG $LOG 2>/dev/null ;;
*) echo "usage: $0 start|stop|health|status   (VLLM_PORT=8791 to use another port)"; exit 2 ;;
esac
