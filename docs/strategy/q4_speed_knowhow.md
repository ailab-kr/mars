# Qwen4-35B-A3B 학습·추론 속도 노하우 (PC2, 2026-12-10)

장비: PC2, RTX 5070 Ti 16 GB × 2 (PyTorch 상한 카드당 15 GiB), RAM 50 GB(공유), WSL.
경로: `realdoc/q4_lora.py` (직접 만든 로더) + `realdoc/q4_bench.py`. 측정 파일은 PC2 WSL `~/eag_runs/q4lora/`.
계획·구조 설명: [s2_q4_lora_plan.md](s2_q4_lora_plan.md).

## 1. 측정한 속도 차이

| 바꾼 것 | 전 → 후 | 배수 | 출처 |
|---|---|---|---|
| transformers 5.24.1 → 5.27 (QSA 인덱서의 질의별 Python 반복 → 벡터화) | 학습 8×256: 69 → 820 tok/s (29.65 → 2.50 s/step) | 11.9× | bench_p1.json → bench_p1_527.json |
| 〃 | 프리필 9,205토큰: 161 → 2,667 tok/s (57.05 → 3.45 s) | 16.6× | 〃 |
| 전문가 계산: 전문가별 Python 반복 → 정렬 + grouped_mm (5.27, dense bf16) | 학습 8×256: 6.45 → 2.52 s/step (317 → 812 tok/s), 최대 메모리 같음(13.8 GiB) | 2.6× | bench_sp_loop.json → bench_sp_grouped.json |
| 〃 | 프리필 512: 186 → 836 tok/s | 4.5× | 〃 |
| 묶음 생성(docs 없음, 32토큰) | bs1 7.3 · bs8 19.8 · bs16 59.0 · bs32 114.7 · bs48 129.9 tok/s (합계) | bs48 ≈ 18× | decode_bench.json |
| 묶음 생성(문서 9,205토큰 접두) | bs4 23.6 · bs8 42.8 · bs12 45.1 tok/s, bs16 OOM | — | decode_bench.json |
| GPU 2장 → 1장 + 전문가 RAM 대기(`--one_gpu --offload_experts`) | 같은 63단계 학습: 262 s → 612 s (4.2 → 9.7 s/step), GPU 최대 12.7 → 8.42 GiB | 0.43× | p2.log, g1.log |
| 〃 묶음 생성 | bs32 114.7 → 28.9 tok/s, bs1 7.3 → 4.2 | 0.25–0.58× | decode_bench.json, decode_bench_g1.json |

- PC1도 따로 전문가별 eager 반복이 grouped_mm보다 32배 느린 것을 봄(그쪽 설정 기준, 이 표의 2.6×와 조건 다름).
- 5.27로 바꿔도 수치는 같음(diag: 5.24와 동일한 top-1·ppl). 속도만 달라짐.
- 첫 bs1 생성은 3.6 tok/s(예열 포함), 두 번째부터 7.3 tok/s → 생성 측정은 예열 한 번 버린 뒤 잼.

### GPU 1장 학습(G1) vs 2장(P2), 같은 데이터·seed·일정 (s000, 166문항, 63단계 × bs8)
| 단계 | 10 | 20 | 30 | 40 | 50 | 60 | 63 |
|---|---|---|---|---|---|---|---|
| P2 손실 (2장) | 1.4571 | 1.6008 | 1.6969 | 1.4192 | 1.0719 | 0.9988 | 1.0457 |
| G1 손실 (1장+오프로드) | 1.4523 | 1.6052 | 1.7095 | 1.3867 | 1.1151 | 0.9953 | 1.0219 |
- 손실 곡선이 ±0.04 안에서 겹침 → 오프로드가 계산 결과를 바꾸지 않음.
- G1: 적재 56 s(2장 17–19 s), GPU 최대 8.42 GiB(torch) / 9,242 MiB(nvidia-smi), 시스템 RAM 사용 최대 25.1 GB(시작 전 1.6 GB, 다른 프로세스 포함, g1_mon.log 5초 간격), GPU 사용률 평균 39%.
- G1 bench 8×256: 6.78 s/step(302 tok/s, 2장 grouped 2.52 s/step의 2.7배), GPU 최대 9.99 GiB, 단계당 호스트→GPU 34.2 GB, 실효 5.1 GB/s(pinned 단독 10.0 GB/s), 프로세스 RSS 22.4 GiB. 프리필 2,048토큰 463 tok/s (bench_g1.json)
- G1 생성(decode_bench_g1.json): bs1 4.2 · bs8 11.3 · bs32 28.9 tok/s, 문서 접두 bs8 17.8 tok/s (2장: 7.3 · 19.8 · 114.7 · 42.8), GPU 최대 6.8–9.3 GiB. 큰 묶음일수록 차이가 커짐(bs32 4배) → 1장 오프로드는 학습·소량 생성용, 대량 평가는 2장으로.

### GPU 1장 오프로드 학습 속도 사다리 (같은 s000 데이터, 20단계, 지표 = 학습한 답 토큰/초) — 오후 측정
| 설정 | 20단계 | 답 tok/s | GPU 최대 | 실행 |
|---|---|---|---|---|
| mb4, 상주 0 (전문가 전부 RAM) | 328 s | 15.6 | 8.42 GiB | st_mb4 |
| mb8 한 번에, 상주 0 | 256 s | 20.0 | 9.25 GiB | st_mb8 |
| mb8 한 번에 + 전문가 12층 GPU 상주 | 121 s | 42.2 | 14.05 GiB | m1_mb8 |
| pack 2048, bs16, 상주 12 | 171 s | 59.3 | 14.81 GiB | m1_pk2k_bs16 |
| pack 4096, bs32, 상주 6 | 225 s | **90.2** | 14.35 GiB | m1_pk4k_bs32 |
- 5.8배. 1장 90.2가 2장 기본 설정(P2, 63단계 기준 60.9)보다 빠름. **가장 큰 지렛대는 단계당 토큰(packing)** — B70의 L-0182(16k 묶음 2.5배)와 같은 결론. 출처: `~/eag_runs/q4lora/<실행>/run.json`, matrix.log, g1study*.log.
- packing 주의: causal_conv1d가 없으면 transformers 대체 conv가 묶음 분리를 거부함(13:45 분리 검사 실패) → q4_lora.py에 묶음을 섞지 않는 conv를 직접 넣음(13:47). → **packing 정합성 확인 완료(14:40–15:20, 아래 "packing 분리 검증")**: GPU 경로에서 문항 사이 새어 듦 없음, packing 수치는 유효.
- **벤치 vs 실제 단계 차이의 분해**: 벤치 8×256(2,048토큰, 상주 12)은 3.19 s/step인데 실제 단계는 약 1천 토큰(질문 92 + 답 32 × 8)이고 기본 설정에서 마이크로배치 2개로 나뉨 → 패스마다 드는 고정 비용(층마다 전문가 256개 NF4 해제, 체크포인트 재계산, 오프로드 전송)을 절반 토큰에 두 번 냄. 단계당 전송 mb4 47.9 GB → mb8 24.0 GB.
  - KL 닻 단계(5단계마다)는 일반 단계의 2.0–2.7배(대부분 2.0–2.4), 전체 시간의 34–39% → 약 +25%.
  - 닻 목표 미리 계산(`--anchor_cache 32`, 준비 61 s): 309 vs 346 s(약 11% 빠름, 단 두 학습 동시 실행 중 측정).
  - 패딩 마스크 끔 139 → 134 s(−3.6%), + reentrant 133 s(−4.3%): 무시할 수준.
- **오프로드 학습 2개 동시 실행(GPU0·GPU1 하나씩)**: 346·309 s(혼자 121 s, 2.6–2.9배 느림), 합계 31.3 < 혼자 42.2 답 tok/s. n-gram 읽기·전송 대기가 240·218 s(혼자 39 s). 오프로드는 호스트↔GPU 대역폭에 묶임(WSL pinned 10–10.7 GB/s, 학습 중 실효 5–7.6 GB/s; 8×256 상주 0은 단계당 34 GB). → 동시에 돌리지 않는다. 2장이면 층 분할(오프로드 없음) + packing. 호스트 전문가를 공유하는 데이터 병렬 복제도 같은 벽에 부딪힐 것(추정).
- **측정 규칙**: 같은 설정(mb8, 상주 12)이 215 s(GPU0에 다른 작업 13.3 GB 동시) vs 139 s(재실행). 공유 PCIe·RAM 때문 → 같은 조건끼리만 비교하고 동시 작업을 기록한다.

### packing 분리 검증 (12-10 오후, q4_pack_tiny.py · q4_qsa_pad.py · q4_pack_diag.py)
- **작은 무작위 모델, fp32 (잡음 ~1e-6)**, 문항 5개를 한 줄로 묶음(P) vs 혼자(U), 층마다 최대 차이:
  - CPU(참조 torch 경로): 묶음 그대로면 오류(대체 conv가 seq_idx 거부). Gated DeltaNet을 묶음 조각별로 따로 돌리면(`--split dn`) DeltaNet층은 1e-7로 일치, QSA층에서만 차이 0.08. QSA도 조각별(`dn,qsa`)이면 **모든 문항 ≤1.3e-6 = 완전 분리**.
  - QSA 차이의 원인: 다른 문항 키를 고른 질의는 0개(item 1 질의가 item 0 키를 고른 경우 0). ReLU 점수가 정확히 0인 그룹끼리 동점일 때 top-k가 길이에 따라 다른 쪽을 고름 → **정보 새어 듦이 아니라 동점 깨기**. 같은 현상이 오른쪽 패딩 배치(D)에서도 남(item 3, 0.057, 마스크 유무 무관).
  - **GPU(fla + causal_conv1d 원래 커널, 둘 다 설치돼 있음)**: 아무 패치 없이도 P vs U 최대 ~3e-4, 패딩 D와 같은 수준(TF32 잡음) → GPU 경로는 cu_seqlens·seq_idx로 문항을 제대로 분리.
- **실제 모델(bf16 + NF4, 1장 오프로드), 문항 32개, 답 손실 |차이| vs 혼자**: 반복 R 0.000 · varlen 혼자 S 0.102 · 패딩 2행 D 0.103 · 묶음 P 0.115 · 역순 묶음 Q 0.093. P−D = +0.012 → **묶음은 보통 패딩과 같은 잡음 바닥**. 평균 손실 U 3.450 / D 3.448 / P 3.484(+0.035, n=32에서 약 1.7σ, 유의하지 않음). 조각별 패치(dn,qsa)를 켜면 P와 Q가 정확히 같아짐(순서 무관 = 분리 확인).
- 큰 잡음 바닥(0.1 nat)의 이유: 배치 모양이 바뀌면 bf16 반올림이 조금 달라지고, QSA top-k 근접 동점·MoE 라우팅 뒤집힘이 40층에 걸쳐 증폭. 6문항 검사의 0.34 차이는 이 잡음(13:45 판단 "새어 듦"은 철회). GPU에서 0.01 허용치는 비현실적 → fp32 작은 모델로 분리를, 실제 모델은 D 분포 대비로 본다.
- **채택 (12-10 사용자 결정): packing + 조각별 분리를 학습 기본값으로.**
  - 근거(n=32, 답 손실 |차이| vs 혼자, 평균/중앙값): **조각별 분리 묶음 0.118/0.114** · 보통 패딩 배치 0.103/0.082 · 위치만 바꾼 것(varlen 혼자) 0.102/0.075 = GPU 잡음 바닥. fp32 작은 모델에서는 분리 묶음 = 혼자(≤1.3e-6).
  - 코드: `q4_lora.patch_pack_isolation()`. Gated DeltaNet(short conv + chunk 규칙)과 QSA(색인기 + 희소 주의)를 cu_seq_lens 조각마다 따로 돌림. MoE·dense·PLE는 묶은 채(PLE = masked_dilated_conv + seq_idx). `--pack`일 때 자동으로 켜짐. 끄려면 `--no_pack_isolate`. q4_prof도 같음.
  - ~~기본값: `--pack 4096`~~ → **15:45 m7 결과로 `--pack` 기본값은 다시 0**(아래 "12-10 15:45 m7" 참고). `--anchor_cache 32`는 기본값 유지. 실시간 닻은 `--anchor_cache 0`.
  - 회귀 시험(CPU, 비차단): `CUDA_VISIBLE_DEVICES= python q4_pack_tiny.py --device cpu --split q4`. 12-10 결과: 문항 5개 × 8층 모두 P−U ≤9e-7 (`~/eag_runs/q4lora/pack_tiny_cpu_split-q4.json`).
  - 1장 후보 (미확정): `python q4_lora.py train --dense_bf16 --one_gpu --offload_experts --resident_layers 6 --pack 4096 --bs 32 --no_pad_mask --data <jsonl> --tag <이름>`.
    - 14.35 GiB, 90.2 답 tok/s는 분리 패치 전 측정. 분리 패치를 넣고 mb8_ac(55.5)와 다시 비교한 뒤 정함.
  - 2장 기본 명령: 아래 "12-10 15:45 m7" 참고.
- 정정: **causal_conv1d 1.7.0과 flash-linear-attention 0.6.0은 venv-train에 이미 설치돼 있음**. "느린 참조 경로" 경고는 PLE의 dilated conv(패키지가 dilation 미지원)에서 나오며, 그 conv는 q4_lora의 masked_dilated_conv가 처리. CPU(참조 경로)에서 packing을 쓰려면 `q4_pack_diag.split_linear_attn/split_qsa` 패치 필요.

### 12-10 15:45 m7: 2장(층 분할, 오프로드 없음) packing 매트릭스 — 마일스톤
- 조건: 같은 s000 데이터·시드, 20단계, anchor_cache 32, 독점 측정(TIMING_EXCLUSIVE). 출처: `~/eag_runs/q4lora/<실행>/run.json`, matrix.log.
- 결과 (확정):

| 실행 | 묶음 | 분리 | items/s | s/단계 | GPU 최대 (0, 1) | 손실 @20 |
|---|---|---|---|---|---|---|
| m2_mb8_ac | 없음, mb8 | – | 2.84 | 2.18 | 13.3, 13.2 GiB | 1.7152 |
| m2_pk2k_bs16_ac | 2048, bs16 | 켬 | 2.09 | 6.80 | 13.6, 13.6 GiB | 1.5782 |
| m2_pk2k_bs16_ac_noiso | 2048, bs16 | 끔 | **4.30** | 2.85 | 13.6, 13.5 GiB | 1.5848 |

- pack 4096/bs32, pack 8192/bs64, 층 분할 18·22(pk4k)는 **모두 OOM**(분리 켬·끔 둘 다): 2장은 전문가 전체가 상주해 4096토큰 줄을 담을 여유가 없음. 1장 오프로드는 전문가를 RAM에 두므로 4096이 들어감.
- 지표 환산: 답 tok/s(코디네이터 기준) mb8_ac 91.2, pk2k 분리 켬 64.5. 분리 끔은 items/s 비율로 약 138(**추정**, items/s × 문항당 답 토큰).
- 프로파일: pk4k는 프로파일러 아래 GPU1 OOM. pk2k는 profiler_start 뒤 10분 넘게 멈춰서 종료함. 결과 없음(**미측정**).
- **2장 기본 명령 (15:45 확정, 분리 패치 정합성 검증된 패딩 방식)**: `python q4_lora.py train --dense_bf16 --mb 8 --no_pad_mask --data <jsonl> --tag <이름>` (anchor_cache 32는 기본값, pack 0이 기본값).
- 교훈:
  - 조각별 분리 패치(파이썬 반복, 40층 × 조각 수)가 2장 packing을 2.1배 느리게 만듦. 손실은 분리 켬·끔이 잡음 안(1.5782 vs 1.5848). 묶음 손실은 1장 비분리(1.5782)와도 같음.
  - GPU 원래 커널(fla·causal_conv1d·QSA varlen)은 작은 fp32 시험에서 패치 없이도 묶음을 분리함(P−U ~3e-4 = 패딩 D와 같음). 그래서 GPU에서는 `--no_pack_isolate` 묶음(약 1.5배 빠름)도 정합성 근거가 있음. 다만 채택된 것은 분리판이므로 쓰려면 결정이 필요함.
  - 16:00 결정(코디네이터): P4에서는 분리 없는 묶음을 쓰지 않음. 대체 경로 코드가 cu_seqlens를 무시하고, "원래 커널이 분리한다"는 근거가 충분히 강하지 않음. P4는 2장 mb8_ac로 학습.
  - 16:05 `--pack_iso batch` 구현: DeltaNet 30층은 조각을 오른쪽 패딩 [n_seg, max_len]으로 한 번에 돌림. QSA 10층은 패딩하면 동점 깨기가 바뀌므로 조각별 반복 유지.
    - fp32 CPU 작은 모델(`q4_pack_tiny.py --split q4batch`): 문항 5개 × 8층 모두 P−U ≤1.1e-6 = 분리 확인.
    - 2장 속도는 **미측정**(P4 생성 뒤, 비교 대상: 분리 끔 약 138 답 tok/s 추정).
  - 다음 할 일(원래 계획): 분리를 벡터화(조각을 [n_seg, max_len]으로 채워 DN·conv만 한 번에), 또는 CUDA에서는 원래 커널에 맡기고 패치는 CPU/대체 경로에서만 켜기.

### 12-11 01:21 P4 뒤 packing 채택 판정 — 마일스톤
- 조건: 2장, s000, anchor_cache 32, 20단계, 같은 시간대(01:10–01:21) 독점 측정. 답 tok/s는 2–20단계. 판정 규칙은 미리 고정(`q4_next_pick.py`): 손실 조건(P 평균 ≤ D 평균+0.02, P p90 ≤ D p90+0.05)과, 같은 bs16의 가장 빠른 비묶음 대비 1.15배 이상.
- 속도 (확정):

| 설정 | bs | 답 tok/s | GPU 최대 | 손실 @20 |
|---|---|---|---|---|
| mb8_ac (P4 설정) | 8 | 86.1 | 13.29 / 13.20 GiB | 1.712 |
| mb8 × 2 (비묶음) | 16 | 105.2 | 13.31 / 13.23 GiB | 1.592 |
| **mb16 (비묶음)** | 16 | **140.3** | 14.63 / 14.46 GiB | 1.587 |
| pack 2048 분리 끔 | 16 | 135.0 | 13.64 / 13.55 GiB | 1.578 |
| pack 2048 fast | 16 | 125.9 | 13.65 / 13.56 GiB | 1.575 |

- 실제 모델 GPU n=32, 문항 답 손실 |차이| vs 혼자 (확정):

| 경로 | 평균 | p90 | 평균 손실 |
|---|---|---|---|
| 패딩 D | 0.1033 | 0.2032 | 3.448 |
| 분리 끔 P | 0.1151 | 0.2343 | 3.484 |
| fast P | 0.1052 | 0.1991 | 3.437 |

  - 기준 U(혼자)의 평균 손실은 3.450.
  - 두 묶음 경로 모두 손실 조건 통과. fast는 패딩과 거의 같음.
  - GPU 작은 모델 fast: maxP 7.4e-4, maxD 4.4e-4로 TF32 잡음 수준.
- 판정: 묶음 둘 다 속도 조건 탈락(135.0, 125.9 < 1.15 × 140.3) → **다음 학습 설정 = `--mb 16 --bs 16 --anchor_cache 32`** (`~/eag_runs/q4lora/train_flags_next.txt`). lr은 2e-4 그대로, P4(bs8)와는 단계당 문항 수가 다름.
- 교훈:
  - 2장(전문가 상주)에서는 짧은 문항(약 130토큰)을 묶어도 이득이 없음. 같은 문항 수면 패딩한 mb16 한 번이 가장 빠름. 앞서 본 "묶음 1.5배"는 단계당 문항 수가 커진 효과였음.
  - 같은 bs로 비교해야 함: mb8 × 2(105)와 mb16(140)의 차이가 마이크로배치 수의 고정 비용을 보여 줌.
  - packing은 정합성 문제가 풀렸으므로(GPU 네이티브 + fast), 긴 문서나 1장 오프로드처럼 길이 편차가 큰 경우에 다시 볼 것.

### 12-11 01:32 P5 시작 실패 (vLLM)
- P5 분기 B(불확정)로 `P5_CMDS.sh` 시작 → vLLM 시작 단계에서 실패(01:24–01:32).
- 원인: flashinfer 0.7.6이 sm120용 fp4 cutlass GEMM을 JIT 컴파일하는데, nvcc 작업 여러 개가 `code=137`(SIGKILL)로 죽음 → 호스트 메모리 부족으로 강제 종료된 것으로 보임.
- 해결 후보 (vLLM 레인 판단): `MAX_JOBS`를 낮춰 GPU 창 밖에서 미리 한 번 컴파일해 캐시(`~/.cache/flashinfer`) 채우기, 또는 fp4 GEMM 경로를 쓰지 않는 설정.
- 진짜 원인 (01:44 확인): vLLM은 PATH에 `ninja`가 있을 때만 FlashInfer를 켠다(`vllm/utils/flashinfer.py` has_flashinfer). 연쇄 스크립트가 `~/venv-train`을 활성화했고, 그 `bin/`에 ninja가 있어서 linear와 MoE가 FlashInfer fp4로 바뀜 → JIT 컴파일(fp4_gemm 18개, fused_moe_120 96개). 12-10 측정 때는 깨끗한 환경이라 vLLM 내장 CUTLASS(`CutlassNvFp4LinearKernel`, `CutlassExpertsFp4`)를 썼고 컴파일이 없었음.
- 해결: `vllm_serve.sh start`가 venv-train을 PATH에서 빼고 PYTHONPATH, VIRTUAL_ENV, PYTORCH_CUDA_ALLOC_CONF를 지운 뒤 실행. 기동 약 1분, GPU 15.0/14.8 GiB(12-10과 같음). `MAX_JOBS=2`만으로는 부족했음(fused_moe가 96개라 기동 제한 10분을 넘김). 01:44 P5 재시작.

### 12-11 02:48 P5 학습 OOM → 마이크로배치 8로 변경
- P5 생성은 끝남(6,978문항 / 목표 7,004). 학습 p5_L1f2가 `--mb 16 --bs 16`에서 OOM(GPU0 남은 메모리 0).
- 원인: P5 문항이 20단계 시험 자료(P4 L1, 약 130토큰)보다 길어서, mb16 한 번에 올라가는 토큰 수가 16 GiB 카드에 맞지 않음.
- 변경: `train_flags_next.txt` = `--mb 8 --bs 16 --anchor_cache 32`(측정: 문항 답 105.2 tok/s, 최대 13.3 GiB). 이전 값은 `.mb16_bak`.
- bs는 16 그대로라서 단계 수(2,181)와 사전 등록 내용이 바뀌지 않음. P5 팔끼리(L1f2, L1c) 같은 설정이라 비교 가능. 학습 파일은 다시 만들었고 md5가 같음.
- 03:04 재시작은 학습 단계부터(생성은 다시 하지 않음). B1(참고용 팔)은 `--bs_docs 12`에서 GPU0 15,751 MiB로 15 GiB 한도를 넘었음 → P5 뒤에 `--bs_docs 6` + 15,360 MiB 감시로 다시 줄 세움.

### 12-10 20:46 P4 학습 완료 — 마일스톤
- 설정: 2장 mb8_ac(`--mb 8 --bs 8 --anchor_cache 32`), 15개 짝수 기관, B0g 프롬프트로 감싼 문항, 1,314단계(L1 3,502문항 × 3에폭 ÷ bs 8). L1·L1f 같은 설정.
- 결과 (확정, run.json):

| 팔 | 학습 시간 | s/단계 | GPU 최대 | 마지막 손실 |
|---|---|---|---|---|
| p4_L1 | 3,557 s (59분) | 2.71 | 13.90 / 13.76 GiB | 1.23 |
| p4_L1f | 3,240 s (54분) | 2.47 | 13.54 / 13.47 GiB | 0.37 |

- 어댑터: `~/eag_runs/q4lora/p4/p4_L1/lora`, `p4_L1f/lora`. 평가(품질 레인 EVAL_CMDS.sh)는 20:46 시작.
- 교훈:
  - s000 20단계 측정(2.18 s/단계)보다 실제가 느림(2.5–2.7). B0g 머리말로 프롬프트가 길어졌고, 새 기관 문항도 더 긺. 예상 시간은 실제 데이터의 토큰 수로 잡아야 함.
  - L1f 손실이 훨씬 낮음(0.37 vs 1.23). 사실 결속형 답이 짧고 형식이 고정이라 그런 것이고, 일반화 판단은 평가로.

### 12-10 18:49 FASTCHECK (P4 학습 직전, GPU 독점, 기록만 — P4는 mb8_ac 그대로)
- **GPU에서 실제로 도는 구현** (q4_pack_tiny 구현 탐색):
  - DeltaNet chunk = `fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule`
  - conv = `causal_conv1d.causal_conv1d_interface.causal_conv1d_fn`
  - 대체 경로로 가는 조건은 `dilation≠1`(PLE conv)뿐이고, 묶음 학습에서는 그 conv를 q4_lora의 `patch_ple_packing`이 처리.
  - 대체 경로로 가면서 cu_seqlens·seq_idx가 있으면 `hub_kernels.py`가 조용히 무시하지 않고 오류를 냄 → 오류 없이 돈 GPU 묶음 학습은 네이티브 분리 경로를 탔다는 뜻.
- **GPU 작은 모델** (fp32, 문항 5개 × 8층, 혼자 대비 최대 차이):

| 경로 | 묶음 maxP | 패딩 maxD (같은 실행) |
|---|---|---|
| 분리 끔 (none) | 3.95e-4 | 4.41e-4 |
| 안정 top-k만 (topk) | 3.95e-4 | 4.41e-4 |
| fast | – | – |

  - none과 topk는 묶음이 패딩과 같은 수준(TF32 잡음) → **GPU 네이티브 커널은 패치 없이도 묶음을 분리함**.
  - fast 행이 빈 이유는 크래시. fast 패치 뒤 모듈 함수가 일반 함수가 되어, 제가 넣은 탐색 코드가 `type(f).forward`에서 AttributeError로 측정 전에 죽음. 고친 뒤 CPU 재실행은 최대 5.1e-6으로 정상, GPU 재실행은 P4 뒤.
  - 대기열 로그의 rc는 믿을 수 없음(크래시도 rc 0으로 찍힘).
- **2장 pack 2048 bs16 속도** (6단계, 2–6단계 측정, 짧은 표본):
  - fast: 답 133.2 tok/s, 최대 13.65 / 13.55 GiB
  - 기준 mb8_ac (같은 2–6단계): 103.1
  - 주의: 분리 끔 실행을 같은 2–6단계로 계산하면 101.7이고, 같은 실행의 20단계 전체는 136.1. 6단계 표본은 초반 변동이 커서 ±10%보다 더 흔들릴 수 있음 → 확정에는 20단계 재측정 필요.
- 교훈:
  - **packing 정합성 검사는 학습과 같은 장치·커널에서 돌려야 함.** CPU 대체 경로는 GPU 경로와 다름.
  - 앞서 "분리 패치가 필요하다"던 결론은 CPU에서만 맞음. GPU에서 남는 차이는 QSA top-k 동점 깨기뿐이고, 이는 패딩 배치에도 똑같이 있음.
- P4 뒤 할 일:
  1. 실제 모델 GPU n=32 손실 분포를 분리 끔과 fast로 확인.
  2. 패딩 잡음 안이면 이후 학습에 채택(분리 끔 136, fast 약 133 — 20단계 재측정 후 확정).
  3. GPU에서 tiny q4fast 재실행.

### 12-10 18:00 `--pack_iso fast` (반복 없는 분리) — CPU 증명 완료, GPU 측정 대기
- 구현 (`q4_lora._patch_pack_fast`): 모듈 수준 함수 세 개만 바꾸고, 조각별 반복은 없음.
  1. short conv: seq_idx로 탭을 가림(`masked_dilated_conv`, 탭 4개 elementwise).
  2. gated delta rule: 각 조각 첫 토큰의 log-decay g = −30. cu_seqlens 등 묶음 키는 백엔드에 넘기지 않음.
  3. QSA top-k: 안정 정렬(`deterministic=True`, 동점이면 앞쪽 그룹).
  4. PLE n-gram: 원래 코드가 seq_idx로 리셋(841–846행).
- 넘침 점검: chunked delta rule의 exp 항은 모두 0 이하 수의 exp. pairwise는 위삼각을 −inf로 가림, exp(cum), exp(cum_last − cum), chunk_decay도 모두 0 이하 → 넘침 없음. 경계를 넘는 항은 e^−30 ≈ 9e-14배.
- 정확성 근거:
  - 조각 첫 토큰의 g는 혼자일 때 0 상태에 곱해지는 값이라, 덮어써도 그 문항 계산은 그대로.
  - QSA는 원래 varlen 마스크가 앞 조각 그룹을 −inf로 막고, 뽑힌 −inf 자리는 −1로 처리 → 새어 듦 없음. 남은 차이는 동점 깨기뿐이었음.
- fp32 CPU 작은 모델 (`q4_pack_tiny.py --split q4fast`), 문항 5개 × 8층, 혼자 대비:
  - 묶음 P ≤5.1e-6
  - varlen 혼자 S ≤1.2e-6
  - 패딩 D ≤1.1e-6 → 안정 top-k로 예전 QSA 동점 차이(item 3 0.057)도 사라짐
- GPU(fla 커널에 g=−30) 정합성과 2장 pk2k 6단계 속도: P4 학습 직전 대기열에서 측정(기록만, P4 설정은 mb8_ac 그대로). **미측정**.

### 12-10 17:36 P4 학습 설정 빠른 점검 (6단계, 2–6단계 측정 = 짧은 표본 추정 ±10%)
- 조건: s000, anchor_cache 32, 독점(서버 :8790 내림 → 같은 명령으로 재시작, health ok). 판정 규칙은 미리 고정: 답 tok/s ≥110이고 쓴 카드 모두 ≤15 GiB인 것 중 가장 빠른 것, 없으면 mb8_ac.

| 설정 | 답 tok/s (2–6단계) | GPU 최대 | 비고 |
|---|---|---|---|
| 기준 2장 mb8_ac (m2_mb8_ac, 같은 2–6단계) | 103.1 (20단계 전체 90.8) | 13.3 / 13.2 GiB | |
| 2장 pack 2048 bs16 `--pack_iso batch` | 90.0 | 13.8 / 13.7 GiB | 기준보다 느림 |
| 2장 pack 4096 bs32 batch + 일부 오프로드(상주 26) | – | – | **미지원**: `deq()`에서 `q[idx]` 장치 불일치 오류. 2장 오프로드 경로는 cuda:1 층에 대해 동작하지 않음 |
| 1장 pack 4096 bs32 batch, 상주 6 | 61.9 | 14.58 GiB | 분리 전 90.2(20단계)보다 느림 |

- 판정: 통과 없음 → **P4 L1·L1f = 2장 mb8_ac** (`--mb 8 --bs 8 --anchor_cache 32`).
- 교훈:
  - DeltaNet만 묶어도 분리판 packing은 여전히 느림. 2장 pk2k 기준 분리 끔 136 → batch 90 → loop 66. 남은 비용은 QSA 조각 반복과 패딩 낭비로 추정(미측정).
  - 1장에서도 분리하면 묶음 이득이 사라짐(90.2 → 61.9). 1장 기본도 당분간 mb8_ac(55.5)와 비슷한 수준.
  - 다음 단계: QSA를 cu_seqlens varlen 경로로 처리하되 동점 깨기를 혼자일 때와 같게 맞추기, 또는 분리판의 프로파일부터.
- 부수 효과: factbind가 TIMING_EXCLUSIVE에 멈추지 않음(5분 동안 슬롯 12개 모두 바쁨) → 서버를 바쁜 채로 내림. 품질 레인 요청 일부 재시도 필요할 수 있음.

### 12-10 17:15 P4 자기 공부 자료 생성 완료 — 마일스톤
- 설정: llama-server b12973, 2장 층 분할, UD-Q4_K_M, `-c 196608 -np 12 -fit on -fitt 1536,1536`(카드당 14.3–14.5 GiB). `strong_teach.py q4self --par 6 --vpar 4`로 11개 기관 생성 → q4select로 15개 짝수 기관 선별.
- 결과 (확정):
  - 11개 기관에 15:43–17:12, 약 90분.
  - 15개 기관 합계: 생성 4,343 → 검증 통과 3,538(81.5%). 기관당 157–309문항.
  - 버린 문항: 근거 부족 486, 재답변 불일치 212, 인용 불일치 52, 근접 중복 50.
  - 시험 질문 겹침 필터: 36문항 제외 → 학습 3,502문항, L1 1,314단계(bs 8, 3에폭).
- 비용 (누적, 파일럿 포함 확정): 호출 5,355, 입력 266만 토큰, 출력 70.6만 토큰, 긴 생성 평균 34.3 tok/s(요청당, 동시 요청 6개 + 품질 레인 factbind와 서버 공유).
- 백업: q4select 전 verified·unverified·pilot 파일 → `memwork/selfstudy_qwen4/backup_before_p4select_1210_1715`.
- 교훈:
  - 새 기관은 P3 때(약 160)보다 문항이 많음(189–309). 같은 단계 예산이면 기관당 노출이 달라지므로 L1f도 기관별 문항 수를 L1에 맞춤.
  - q4self 하나로는 서버 슬롯 12개를 다 못 채움(par 6) → 품질 레인 생성과 서버를 같이 써서 포화.

### Unsloth + transformers 5.27 (작은 Qwen4 4층 시험, ~/oss/bench/all.log·tf527_oom.log)
- **정정**: "Unsloth는 transformers ≤5.18이라 5.27과 같이 못 쓴다"는 틀림. ≤5.18 고정은 pip 메타데이터일 뿐, unsloth 2026.12.5 + zoo 2026.12.4가 5.27(PYTHONPATH)에서 정상 학습. 손실은 5.18과 최대 1.5e-4 차이.
- 단 길이 4096에서 5.27은 QSA dense 마스크 경로로 메모리 약 2배: BS2 3.5–3.9 GB(5.18) vs 7.1–7.8 GB(5.27), BS4 5.8–6.6 GB vs OOM(8 GiB float32 마스크 버퍼). → Unsloth로 긴 시퀀스는 5.18 유지.

### Strata로 LoRA 서빙·평가 (strata_eval_setup.md 요약)
- Strata 엔진에는 일반 `--lora`가 없음 → LoRA를 dense 트렁크 GGUF에 합쳐(Q8_0) `--native-dense-gguf`로. PC1이 이미 이 합침 경로로 평가(원장 P-0125·P-0127, PC1).
- HF 델타를 바로 더하지 말 것: llama.cpp 변환기가 GDN value 헤드 순서를 바꿈(PC1 보고: 짝수 다음 홀수) → `convert_lora_to_gguf` 출력을 합친다.
- llama-server `--lora` 경로에 드라이브 콜론(C:)이 있으면 `FNAME:SCALE` 해석이 깨짐(PC1 보고) → 작업 폴더에서 상대 이름.
- Strata v0.2.29는 logprobs(top-20) 지원(문서 기준; 예전 "logprobs 없음" 기록은 낡음). 첫 실행 때 확인.

### 12-10 생성 서버 튜닝 (llama.cpp, 계획만 → vLLM 시험으로 대체)
- 실제 부하(16:35 기준, 서버 로그 마지막 2,000건): 요청 대부분은 캐시된 프롬프트(평균 새 프롬프트 267토큰)에 짧은 출력(중앙값 30, 평균 146토큰). 합계 생성 약 115 tok/s + 프롬프트 처리 약 211 tok/s. 서버 시작 직후 7슬롯에서는 슬롯당 55 tok/s(합 약 385)였는데, 11슬롯에서는 슬롯당 15.8로 떨어짐.
- `-fit on`은 이 명령에서 실제로는 동작하지 않음: 로그에 "n_gpu_layers already set by user to 99, abort".
- 이 빌드(b12973)에서 쓸 수 있는 후보: `-fa on`, `-b 4096 -ub 1024`, `-sm tensor`(새 모드), `--spec-type draft-mtp`(GGUF에 nextn 텐서가 있음, 원장에서는 B70에서 오히려 느렸음), `-kvu`. 시험 창은 사용자 지시로 vLLM 시험으로 대체되어 **아직 측정하지 않음**.
- 같은 벤치로 잰 기준선(합성 8.2k 프롬프트 + 512토큰 고정 출력, 생각 끔, 17:47 독점, 서버 명령은 창 이전과 같음): N=8 → 합계 166.9 tok/s(디코드 구간 합 275), N=12 → 151.5 tok/s(디코드 합 316). 벤치 스크립트: scratchpad `bench.py`.

### 12-10 생성 엔진: vLLM 시험 (17:36–17:48, 서버 중단 약 10분)
- 설치: `~/venv-vllm`(9.5 GB). PyPI 0.35.0 정식판에는 Qwen4 MoE(`Qwen4MoeForConditionalGeneration`)가 **없음** → nightly `0.35.0rc1.dev731+gd4167fa44`(torch 2.14.0+cu132, sm_120 인식). pip는 nightly(rc1.dev)를 0.35.0보다 낮은 버전으로 보므로 버전을 정확히 지정해야 함.
- 체크포인트 선택(헤더만 읽어 크기 확인):
  - Intel `intel-ai/Qwen4-35B-A3B-W4A16-AutoRound`(33.2 GiB): 메모리는 맞음(카드당 약 10.6 GiB). 그러나 n-gram(PLE) 표가 INT4이고, vLLM의 PLE 로더는 BF16/FP8/NVFP4만 지원해서 제외함.
  - 채택: `kenwaylabs/Qwen4-35B-A3B-NVFP4`(42 GB, `~/models/qwen4/kenwaylabs-NVFP4`). FP8 표는 `disk_offload`로 처리.
- 결과:
  - TP=2(`NCCL_P2P_DISABLE=1`)에서 정상 적재. 가중치 카드당 10.67 GiB, 적재 약 1분, CUDA 그래프 3초.
  - 카드당 15 GiB 제한 안에서는 **KV 자리가 거의 없음**. util 0.90일 때 0.18 GiB로 16k 1개도 못 받음. util 0.94 + seqs 16 + batched 2048일 때 KV 20,284토큰(16k 기준 동시 1.24개). 이유는 extensible KV cache가 순간 활성용으로 1.85–2.2 GiB를 따로 남기기 때문. 최대 사용 12.9 GiB.
  - **요청은 모두 400 오류**: "The qwen4 tokenizer mode requires native chat encoding". `chat_template_kwargs`(생각 끔) 방식이 이 nightly의 qwen4 토크나이저 모드와 맞지 않음. 그래서 속도는 **측정하지 못함**.
- 판정: 지금 상태로는 no-go.
  - 15 GiB 제한에서는 12×12k 동시 처리가 불가능함. 필요한 KV는 약 2 GiB/카드인데 남는 것은 0.3 GiB.
  - 클라이언트 요청 형식도 그대로는 통하지 않음.
  - 다시 시도한다면: `--tokenizer-mode` 변경 또는 생각 끄는 요청 형식 확인(서버 없이 먼저 확인), `--enforce-eager`(그래프 0.41 GiB 절약), 카드 제한 완화 여부를 사용자와 상의.
- 엔진 일관성: P4 데이터는 전부 llama.cpp Q4_K_M으로 생성. vLLM으로 생성된 문항은 0개(`~/eag_runs/q4lora/ENGINE_MANIFEST.txt`).
- 운영 교훈: `wsl -e bash -c "setsid nohup … &"`로 띄운 프로세스는 wsl 세션이 끝날 때 같이 죽음. 분리 실행은 scratchpad의 `bg.sh`(setsid + disown + sleep)로.

### 12-10 18:34–18:46 공정 비교: llama.cpp(2-GPU 층 분할) vs vLLM(2-GPU TP=2) — 마일스톤
- **같게 맞춘 조건**
  - 같은 벤치 `bench3.py`: 스트리밍, `/v1/chat/completions`, 생각 끔, temp 0, ignore_eos로 정확히 512토큰(모든 요청에서 확인). 합성 텍스트.
  - 첫 배치는 버림. 카드당 ≤15 GiB.
  - cold: 요청마다 맨 앞에 nonce를 붙여 접두사 재사용이 없게 함(llama는 cache_prompt=false도 지정).
  - warm: 고정 8k 문서를 공유하고 질문만 다름. 같은 N의 데우기 배치는 버림. 실제 작업 형태와 같음.
- **엔진 설정**
  - llama: b12973 UD-Q4_K_M, `-sm layer -c 196608 -np 12 -cram 2048`, f16 KV 196,608토큰(슬롯당 16,384), 카드당 14.5 / 14.6 GiB.
  - vLLM: nightly 0.35.0rc1.dev731, kenwaylabs NVFP4. 옵션: `--trust-remote-code --tensor-parallel-size 2 --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --engram-config '{"disk_offload": true}' --language-model-only --kv-cache-memory-bytes 1932735283 --max-num-batched-tokens 2048 --cudagraph-capture-sizes 1 2 4 8 16 24 32 --max-num-seqs 32 --max-model-len 16384 --gpu-memory-utilization 0.90`. 환경 변수 `NCCL_P2P_DISABLE=1`.
  - vLLM 결과: KV 131,072토큰, 카드당 최대 14.95 / 14.75 GiB, 컴파일 캐시가 있을 때 기동 약 60초.
- **결과**
  - vLLM은 반복 2회(괄호는 범위), llama는 시간 부족으로 1회.
  - 생성/전체 = 생성 토큰 ÷ 전체 시간. 디코드 합 = 요청별 (n−1)/(끝−첫 토큰)의 합.

| 셀 | N | llama 생성/전체 | vLLM 생성/전체 | llama 디코드 합 | vLLM 디코드 합 | TTFT 중앙값 llama / vLLM (s) |
|---|---|---|---|---|---|---|
| short_cold (1k) | 8 | 112 | 501 (498–504) | 127 | 546 | 4.5 / 0.7 |
| short_cold | 16 | 236* | 783 (779–786) | –* | 879 | 14.2* / 1.1 |
| long_cold (8.2k) | 8 | 67 | 284 (282–287) | 83 | 428 | 10.5 / 4.4 |
| long_cold | 16 | 168* | 275 (273–276) | –* | 459 | 16.3* / 7.8 |
| long_warm (8k 캐시 + 질문) | 8 | 92 | 464 (463–465) | 122 | 522 | 11.1 / 0.9 |
| long_warm | 16 | 267* | 487 (485–488) | –* | 714 | 9.6* / 1.8 |

  - \* llama는 슬롯이 12개라 N=16이면 4개가 대기함. 그래서 디코드 합과 TTFT는 비교할 수 없고, 생성/전체만 의미가 있음.
  - prefill(cold, 새 토큰 ÷ 최대 TTFT): llama 1.8k(1k 프롬프트), 4.2k(8k) tok/s; vLLM 8.7–9.4k tok/s.
  - warm 첫 토큰: llama는 캐시 7,699토큰을 재사용했는데도 TTFT가 11초(N=8). vLLM은 0.9초.
- **결론**: 같은 2-GPU, 15 GiB 조건에서 vLLM(CUDA 그래프)의 생성 처리량은 llama.cpp의 1.8–5배. 우리 실제 작업 형태(long_warm)에서는 N=8 5배, N=16 1.8배.
- **주의할 교란 변수**
  - 양자화가 다름: Q4_K_M(약 4.5 bpw) vs NVFP4 전문가 + FP8 KV/표. 같은 10개 프롬프트의 greedy 출력은 0/10 일치, 갈라지는 지점은 첫 0–37글자, 비슷한 정도 0.09–0.93. → 엔진을 바꾸면 데이터 분포가 달라지므로 기관 단위로 ENGINE_MANIFEST에 기록할 것.
  - llama는 반복 1회. 또 같은 서버에서 측정값이 크게 흔들림: long N=8이 17:47(갓 재시작) 167 tok/s, 18:36(오래 돈 뒤) 67 tok/s. **가설(미검증)**: `-cram 2048`과 `--cache-idle-slots`(기본 켜짐) 때문에, 새 작업이 올 때마다 쉬는 슬롯 상태(200–600 MiB)를 호스트 캐시에 저장하는 동안 디코드가 멈춤(로그의 "making room for prompt cache entry" 다수). 다음 llama 튜닝 1순위는 `--no-cache-idle-slots` 또는 `-cram 0`.
  - vLLM eager(`--enforce-eager`)는 요청당 약 10 tok/s로 고정되어 llama보다 느렸음(18:04 창). CUDA 그래프는 필수. KV 2.0 GiB + 그래프 조합은 카드0이 15,381 MiB로 제한 초과.
- **바로 쓰는 스크립트**: `~/eag_runs/q4lora/vllm_serve.sh start|stop|health|status`
  - 기본 포트 :8790(`VLLM_PORT`로 변경). 설정: KV 1.6 GiB fp8, 그래프 1–32, batched 2048, ctx 16384, seqs 32, trust-remote-code.
  - 15 GiB 감시: 넘으면 vLLM을 강제 종료(감시 동작은 가짜 프로세스로 시험함).
  - 시작 전에 포트·GPU가 비어 있는지 확인하고, 시작 후 strong_teach와 같은 형식의 요청(model 필드 없음)으로 확인. 로그: `~/eag_runs/q4lora/vllm/`.
  - llama와 다른 점: 응답에 `timings`(cache_n 등)가 없고 `/slots`도 없음.
- 미측정(P4 뒤 별도 창): llama `-sm row`, GPU별 llama 2대(데이터 병렬, `--n-cpu-moe`), vLLM PP=2(코드상 SupportsPP 있음).

## 2. 16 GB GPU에서 35B-A3B를 빠르게 돌리는 방법
1. **transformers ≥ 5.27** (QSA 인덱서 벡터화). venv를 건드리지 않으려면 `pip install --no-deps --target ~/pylib/tf527 transformers==5.27.0 kernels==0.19.1` 후 `PYTHONPATH=~/pylib/tf527`. 5.18/5.24는 질의마다 Python 반복이라 12–16배 느림.
   - Unsloth의 transformers ≤5.18 고정은 설치 메타데이터일 뿐 5.27과 함께 돈다(위 Unsloth 절; 긴 시퀀스 메모리 주의). 또 unsloth-zoo가 이미 묶음 QSA 인덱서를 넣어 둠(temporary_patches/qwen4_exp.py, sparse_attention.py; zoo PR #1456, #2565). 단 왼쪽 패딩 배치는 반복 경로로 돌아감. 우리가 낸 unslothai/unsloth#22516은 이 사실을 반영해 정정 중(결과 대기).
2. **전문가 NF4 직접 양자화**: 3차원 묶음 전문가(256개, top-8 + 공유)는 bitsandbytes가 못 바꿈 → `NF4Experts`. dense 층은 bf16(`--dense_bf16`, GGUF 일치율 0.79 → 0.85).
3. **전문가 계산은 grouped**(토큰을 전문가별로 정렬 + grouped_mm). 전문가별 반복 금지.
4. **배치**: 2장 층 분할(0–19 / 20–39). MTP·비전 안 올림, n-gram 표 38 GiB는 메모리 매핑. 적재 17 s.
5. **평가 생성은 묶음으로**, 묶음 크기는 최대 프롬프트 길이로 정함: 짧은 질문 bs 32–48, 긴 문맥(RAG 최대 4,158토큰) bs 11. 기본 묶음으로 RAG 평가 시 GPU0 OOM(10:58). RAG 평가 468행 ≈ 1,751–1,800 s, 문서 없는 평가 255–303 s.
6. **GPU 1장만 있을 때**: `--one_gpu --offload_experts`(NF4 전문가를 pinned 호스트 RAM에 두고 필요할 때 GPU로). 기본(mb4, 상주 0)은 GPU 8.4 GiB, 2장보다 2.3배 느림, 결과 같음. 빠르게: `--mb 8`(배치를 한 번에) + `--resident_layers 12` + 짧은 문답은 `--pack 4096 --bs 32 --resident_layers 6` → 답 토큰 90.2 tok/s, 최대 14.8 GiB. `--anchor_cache 32`. **오프로드 학습은 한 번에 하나만.**
7. **운영**: PowerShell → WSL 한 줄 명령은 `$`·따옴표가 깨짐 → .sh 파일로 쓰고 `wsl -e bash 파일`. 돌고 있는 bash 스크립트는 고치지 않음(bash가 실행 중 파일을 다시 읽음). `pkill -f 패턴`은 내 셸 명령줄에도 걸려 자기 셸을 죽일 수 있음 → PID로 끄거나 `pgrep` 결과 확인 후.

## 3. 남은 일 (미측정)
- ~~causal_conv1d 미설치~~ → 정정: 설치돼 있음(1.7.0). 경고는 PLE dilated conv 때문(위 packing 분리 검증).
- **2장 층 분할의 GPU 사용률이 낮음**: 메모리는 카드당 약 14 GB인데 계산은 14–23%(nvidia-smi 관찰, 로그 파일 없음). 두 장이 번갈아 쉼(파이프라인 거품) + 생성은 메모리 대역 한계. 마이크로배치 파이프라이닝은 미시험.
- #22516 정정/종료(5.27 동작·zoo 묶음 인덱서 반영), 왼쪽 패딩 PR은 차이가 측정되면.
- 1장 오프로드 전송 실효 5–7.6 GB/s(pinned 한계 10–10.7 GB/s): 다음 층 미리 받기는 들어가 있으나(single_gpu_35b.md) 계산과 다 겹치지 못함.
- packing 묶음 분리 검사 재실행, 2장 층 분할 + packing 행렬(matrix3) 결과.
