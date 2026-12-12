# 하드웨어 가이드 — RTX 5070 Ti 16 GB × 2 + RAM 64 GB

세부 근거: `docs/strategy/best_config_pc2.md`, `docs/strategy/q4_speed_knowhow.md`, Ledger C-0021.

## 기계
- GPU: RTX 5070 Ti 16 GB × 2 (드라이버 621.01, CUDA 13.0 torch 빌드). OS: Windows 11 + WSL2 Ubuntu 26.04 (커널 6.18).
- RAM 64 GB 중 WSL에 약 50 GB. CPU 24 스레드. WSL 디스크(vhdx)는 Windows C:에 있다 → `df /`가 아니라 **Windows C: 여유**를 본다(preflight ≥ 20 GiB).

## 메모리 안전선 (필수)
- 카드당 **15.0 GiB 사전 점검 상한**(`PREFLIGHT_CAP_GIB=15.0`), **15,872 MiB 감시 종료**(`PREFLIGHT_KILL_MIB=15872`, runs/*.sh의 watchdog).
  BSOD 여유를 남기기 위한 값이다. 더 올리지 않는다.
- 학습 전 `q4_lora.py train ... --preflight 20`: 가장 긴 문항으로 20단계를 돌려 피크를 재고, 넘으면 `--preflight_mb_fallback 4`로 내린다.
- vLLM은 1초 감시(15,360 MiB)와 깨끗한 환경으로 띄운다(`runs/vllm_serve.sh`; PATH에 ninja가 있으면 FlashInfer JIT → nvcc OOM).

## 학습 (q4_lora.py, Qwen4-35B-A3B 4비트 + LoRA r16)
- 2장 기본: `mpy q4_lora.py train --dense_bf16 --mb 8 --bs 16 --anchor_cache 32 --no_pad_mask --save_epochs --data <jsonl> --tag <name> --out <dir>`
  - 전문가 grouped 계산(6.45 → 2.52 s/step), 닻 KL 미리 계산(+32–68%), gradient checkpointing reentrant.
  - P5 L1f2: mb 16은 OOM, mb 8·bs 16에서 피크 torch 13.65 GiB / nvidia-smi 약 14.2 GiB, 약 4.5 s/step.
- 1장: `--one_gpu --offload_experts --resident_layers 12` (pinned host 약 16 GB).
- 피할 것: 2장에서 pack ≥ 4096(OOM), 2장 + 일부 오프로드(장치 불일치 버그), 1장 오프로드 학습 2개 동시(대역폭 경합), CPU 작은 모델로 packing 정확성 판단.
- 성공 판정은 rc가 아니라 `run.json`·단계 수·어댑터 파일로.

## 생성 (자기학습 자료)
- vLLM nightly 0.35.0rc1.dev731 (`~/venv-vllm`), `kenwaylabs/Qwen4-35B-A3B-NVFP4`, TP=2, fp8 KV 1.6 GiB/카드, CUDA graph 1–32,
  max-model-len 16384, batched 2048, 동시 8–16. llama.cpp Q4_K_M 대비 3–5배 처리량.
- 양자화가 다른 엔진은 greedy 출력이 다르다 → 한 실험 안에서 엔진 혼용 금지, `ENGINE_MANIFEST.txt`에 조직별 엔진 기록.

## 평가
- PyTorch(학습 로더 + LoRA), greedy 64토큰, 생각 끔. RAG 없는 팔 2,340행 약 15–25분, RAG 팔 4–6배.

## 운영
- 한 단계(생성 / 학습 / 평가)가 GPU 2장을 통째로 쓴다. GPU 사용 중에는 다른 GPU 작업을 넣지 않는다(체인이 `gpus_idle` 확인).
- 긴 작업은 `setsid nohup ... &`로 띄우고 HOLD/DONE 파일로 제어한다 → [../runs/README.md](../runs/README.md).
