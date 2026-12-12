# PC2 (RTX 5070 Ti 16GB × 2, WSL RAM 50GB) 최선 옵션 조합 — 12-10 19:20 기준

상태 표기: **확정** = 같은 조건 단독 측정 + 정확성 확인 / **대기** = 측정은 있으나 실제 모델 확인 전 / **추정** = 계산·외삽.

## 1. 학습 (Qwen4-35B-A3B QLoRA, q4_lora.py)

| 옵션 | 2장 | 1장 | 근거 |
|---|---|---|---|
| 전문가 grouped 계산 | 사용 | 사용 | 6.45→2.52 s/step (2.6×), 확정 |
| `--anchor_cache 32` (닻 KL 미리 계산, 상위 64토큰) | 사용 | 사용 | 1장 42.2→55.5, 2장 54.4→91.2 (+32~68%), 확정 |
| `--no_pad_mask` | 사용 | 사용 | 손해 없음 |
| gradient checkpointing reentrant | 사용 | 사용 | use_reentrant=False는 라우터 재계산 메타데이터 오류 기록 |
| 이어 붙이기 | `--pack 2048 --bs 16` (분리 끔 또는 `--pack_iso fast`) | `--pack 4096 --bs 32`, 분리 끔 | GPU 네이티브 커널(fla 0.6.0, causal-conv1d 1.7.0)이 cu_seqlens/seq_idx로 경계를 지킴: GPU 작은 모델 maxP 3.95e-4 ≈ 패딩 4.41e-4. **대기**: 실제 모델 n=32 손실 분포 확인(P4 뒤 자동) |
| 전문가 상주 | 전부 GPU | `--offload_experts --resident_layers 6` | 1장 pk4k 피크 14.35 GiB |
| 답 tok/s | 기본 mb8_ac 91~103 (확정) → pack 133~136 (대기) | 기본 mb8_ac 55.5 (확정) → pk4k 90~98 (대기) | 6단계 측정은 흔들림 큼(같은 실행 6단계 101.7 vs 20단계 136.1) → 채택은 20단계 이상으로 |

현재 확정 기본 명령
- 2장: `python q4_lora.py train --dense_bf16 --mb 8 --anchor_cache 32 --no_pad_mask --data <jsonl> --tag <name>`
- 1장: `python q4_lora.py train --dense_bf16 --one_gpu --offload_experts --resident_layers 12 --mb 8 --anchor_cache 32 --no_pad_mask --data <jsonl> --tag <name>` (pinned host ~16GB, RAM 64GB 권장)

피할 것
- 2장에서 pack 4096 이상: OOM(전문가 전부 상주). 2장 + 일부 오프로드(`--resident_layers 26`): cuda:1 층에서 deq 장치 불일치 버그.
- 1장 오프로드 학습 2개 동시 실행: host 대역폭 경합으로 각 2.0~3.4× 느려짐.
- CPU 작은 모델로만 packing 정확성 판단: CPU는 torch 대체 경로라 GPU와 다름. 정확성 검사는 학습과 같은 장치·커널에서.
- 대기열 로그 rc 값으로 성공 판정: 크래시·OOM도 rc 0으로 찍힌 사례 → run.json 존재/단계 수로 판정.

## 2. 대량 생성 (자기 학습 데이터)

| 옵션 | 값 |
|---|---|
| 엔진 | vLLM nightly 0.35.0rc1.dev731 (`~/venv-vllm`), TP=2 |
| 모델 | `~/models/qwen4/kenwaylabs-NVFP4` (전문가 NVFP4, n-gram 표 FP8 → 디스크/호스트) |
| KV | `--kv-cache-dtype fp8`, `--kv-cache-memory-bytes` 직접 지정 1.6~1.8 GiB (자동 결정은 1.85~2.2 GiB를 따로 남겨 KV 부족) |
| 그래프 | CUDA graph 켬(캡처 크기 1~32). eager는 요청당 ~10 tok/s로 느림 |
| 기타 | `--trust-remote-code`(토크나이저 코드; 없으면 chat 400), `--max-model-len 16384`, `--max-num-batched-tokens 2048`, 동시 8~16 |
| 메모리 | 카드당 14.75~14.95 GiB — 15 GiB 상한에 근접, 장시간은 KV 1.6 GiB 권장 + 1초 감시 |

공정 비교(18:34, 2장, 같은 스크립트·프롬프트·512토큰·첫 배치 버림; llama 1회 측정 = 관찰):

| 셀 | N | llama.cpp Q4_K_M | vLLM NVFP4 |
|---|---|---|---|
| short_cold 1k | 8 / 16 | 112 / 236 | 501 / 783 |
| long_cold 8.2k | 8 / 16 | 67 / 168 | 284 / 275 |
| long_warm 8k 캐시 + 질문 | 8 / 16 | 92 / 267 | 464 / 487 |

- 첫 토큰: long_warm N8 llama 11.1 s vs vLLM 0.9 s.
- 교란: 양자화가 달라 greedy 출력 0/10 일치 → 한 실험 안에서 엔진 혼용 금지, `ENGINE_MANIFEST.txt`에 조직별 엔진 기록.
- llama 측정 흔들림: 같은 셀 167(갓 재시작) → 67(장시간 후). 유휴 슬롯 저장(`--cache-idle-slots`, `-cram`) 정지 추정 → 설정 수정판과 재비교 예정(L1f 학습 뒤 창).
- 사용자 1~2명 앱 / 1장 환경: llama.cpp (vLLM은 16GB 1장에 안 들어감; 저동시 구간은 미측정).

## 3. 평가

- PyTorch(학습 로더 + LoRA), greedy, 최대 64토큰, 생각 끔, B0g 프롬프트("추측이라도 좋으니 한 문장으로 짧게").
- 2장으로 팔(arm)별 순차. 1장 2개 병렬은 pinned 합계 ~32GB로 상한(24GB) 초과.
- (12-11 추가) 비용: RAG 없는 팔은 2,340행에 905~1,514초, RAG 팔은 5,309~6,037초(4~6배).
  - L1c부터 RAG 팔은 RAG 없는 C1이 통과할 때만, 고정 층화 1/3(780행)에서 돌린다. C4는 같은 id에서 B2와 비교한다(`p5_plan.md` §8-2).
  - vLLM + LoRA 평가는 200행 동등성 검사(`q4q_vllm_lora_check.py`)를 통과하기 전에는 쓰지 않는다.

## 4. 운영

- 한 사이클 = 생성 → 학습 → 평가, 각 단계가 GPU 2장을 통째로 사용.
- 타이밍 측정은 담당 하나가 `TIMING_EXCLUSIVE`로 독점. 클라이언트는 슬롯을 잡는 순간에도 깃발 재확인 + 서버 재시작 시 백오프 재시도(12-10: 실패 13건 전부 회복).
- 결과는 이 문서와 `q4_speed_knowhow.md`에, 2시간마다 Training Ledger로 정리.
- (12-11 추가) **GPU 작업 전 사전 점검** `realdoc/preflight.py`:
  - 학습: `q4_lora.py train ... --preflight 20 [--preflight_stage <단계>]` → 가장 긴 문항으로 20단계, nvidia-smi 카드당 ≤ 14.5 GiB.
  - vLLM: 기동 + PROBE_OK.
  - 공통: 스크립트 실행 비트, 입력 파일, Windows C: 여유 ≥ 20 GiB.
  - 밤 연쇄 12-11에 시작 실패로 약 1시간 40분을 잃었다: FlashInfer JIT, 실행 비트 분실, mb16 OOM.
- (12-11 추가) mb는 **가장 긴 문항** 기준으로 고른다. P5 L1f2(문항 평균 약 160토큰)는 `--mb 16 --bs 16`에서 OOM이 났고, `--mb 8 --bs 16`에서 피크 torch 13.65 GiB, nvidia-smi 약 14.2 GiB, 4.5초/단계(벽시계)였다.
- (12-11 추가) vLLM은 깨끗한 환경에서 띄운다(`vllm_serve.sh`가 venv-train PATH·PYTHONPATH를 지움). PATH에 ninja가 있으면 FlashInfer fp4 JIT로 바뀌어 nvcc OOM이 난다.
- (12-11 추가) 에폭 체크포인트는 `--save_epochs`(lora_ep<k>, 하나에 약 74 MB)로 저장한다. 학습 결과에는 영향이 없다.

## 5. 예상 효과 (P4 규모 1사이클, 추정)

| 단계 | 12-10 실제 | 최선 조합 |
|---|---|---|
| 생성 (L1 + L1f) | ~3.5 h | ~1.2–2 h |
| 학습 (2팔) | ~2 h | ~1.5 h |
| 평가 (6팔) | ~2.5 h | ~2.5 h (다음 병목) |
| 합계 | ~8 h | ~5–6 h |

## 6. 남은 확인 (자동 대기열 / 다음 창)

1. 실제 모델 n=32: 분리 끔·fast 손실 분포 vs 패딩 잡음 → 이어 붙이기 채택 결정 (`postp4.sh`).
2. 20단계 속도: 2장 pk2k noiso vs fast, 1장 pk4k noiso.
3. llama.cpp 수정판(T1~T4) vs vLLM 재비교, 장시간 저하 확인.
4. 평가 가속(이어 붙인 평가, 팔 축소).
