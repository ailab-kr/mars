# 35B LoRA 학습: 16GB GPU 1장 (12-10)

방식: 라우팅 전문가(NF4, 15.9 GiB)는 고정(pinned) 호스트 RAM에 두고, 층마다 GPU로 보낸다. 다음 층은 옆 스트림에서 미리 받는다. 나머지(dense bf16 + LoRA)는 GPU에 둔다.
- `q4_lora.py --one_gpu --offload_experts [--resident_layers N]`
- 작은 배치(생성)는 실제로 고른 전문가만 보낸다.

## 기본 학습 설정 (12-10 채택, 사용자 결정)
후보 (미확정, 분리 패치 넣고 재측정 뒤 확정): `python q4_lora.py train --dense_bf16 --one_gpu --offload_experts --resident_layers 6 --pack 4096 --bs 32 --no_pad_mask --data <jsonl> --tag <이름>`
- `--pack 4096`: 문항을 4096토큰 줄로 묶음. Gated DeltaNet·QSA는 조각별로 분리해서 돌림(`patch_pack_isolation`).
  - 15:45부터 `--pack` 기본값은 0이라 명시해야 함. 2장에서 분리 패치가 묶음을 2.1배 느리게 만들어서 되돌림.
- `--anchor_cache 32`는 기본값.
- 비교 대상: 1장 mb8_ac 55.5 답 tok/s. 묶음이 이보다 빠를 때만 기본으로 정함.
- 측정: GPU 최대 14.35 GiB, 답 90.2 tok/s. 분리 패치 전 측정이라 재측정 예정.
- 손실 동등성 근거(n=32, |차이| 평균/중앙값): 분리 묶음 0.118/0.114 · 패딩 0.103/0.082 · 위치만 0.102/0.075 = GPU 잡음 바닥.
- 되돌리기: `--pack 0`(패딩), `--anchor_cache 0`, `--no_pack_isolate`.
- 자세한 내용은 q4_speed_knowhow.md "packing 분리 검증".

## 결과

### 2장 기준 (transformers 5.27, dense bf16)
- 조직 1개 63단계: 262 s
- 8×256: 2.52 s/step (812 tok/s, grouped_mm). 전문가 반복문 방식은 6.45 s (317 tok/s)라 grouped가 2.6배 빠르다.

### 1장 (GPU1, 상주 0)
- **된다.** 63단계 612 s로 2장의 2.3배.
- 최대 GPU 8.42 GiB, pinned 약 17 GB.
- 손실이 같은 시드의 2장 결과와 일치:

  | 단계 | 1장 | 2장 |
  |---|---|---|
  | 10 | 1.452 | 1.457 |
  | 20 | 1.605 | 1.601 |
  | 63 | 1.022 | 1.046 |

### 병목은 PCIe 전송
- WSL에서 pinned 전송이 10–10.7 GB/s.
- 층당 전문가 0.43 GB. 체크포인팅 때문에 순전파와 재계산으로 마이크로배치마다 2번 보낸다. 역전파는 재계산 때 저장한 가중치를 쓴다.
- 8×256 기준 단계당 34 GB를 보내고 6.78 s/step, 실효 5.1 GB/s.

### 개선 (GPU0에 다른 작업이 있어 절대값은 느림. 상대 비교, 20단계, 같은 시드, 손실 노이즈 안에서 같음)

| 설정 | 20단계 | 줄어든 비율 | 최대 GPU |
|---|---|---|---|
| 마이크로배치 4 (기준) | 328 s | – | 8.42 GiB |
| 마이크로배치 8 (전송 절반) | 256 s | −22% | 9.25 GiB |
| + 전문가 12개 층 GPU 상주 | 215 s | −34% | 14.03 GiB |

- 벤치 8×256에 상주 12층: 3.19 s/step (642 tok/s) → **2장의 1.27배**까지 줄었다. 16×256, 8×512는 메모리 부족이다.

### 미해결
실제 학습 단계(약 1천 토큰, 패딩 있음)가 벤치(2천 토큰, 같은 배치 반복)보다 느리다(8.95 s vs 3.19 s). 2장에서도 3.41 s vs 2.52 s로 같은 현상이다.

후보는 두 가지다.
- (a) 패딩 마스크가 attention·인덱서의 느린 경로를 탄다. → `--no_pad_mask`: 오른쪽 패딩이라 실제 토큰 결과는 같음
- (b) n-gram 표(38 GiB memmap)를 매 단계 새로 읽느라 디스크 접근이 생긴다. → 단계별 `ngram_s` 기록

측정용 코드는 넣어 두었다. GPU1이 다른 에이전트에 잡혀(13:21) 아직 돌리지 못했다.

다음 명령 (GPU1이 비면, `CUDA_VISIBLE_DEVICES=1`):
`python q4_lora.py train --dense_bf16 --one_gpu --offload_experts --resident_layers 12 --mb 8 --steps 20 --data memwork/selfstudy_qwen4/verified/selfstudy_s000.jsonl --tag st2_nomask --no_pad_mask [--gc_reentrant]`

### 생성 속도 (1장 / 2장)

| 조건 | 1장 | 2장 |
|---|---|---|
| 배치 1 | 4.2 tok/s | 7.3 tok/s |
| 배치 32 | 28.9 tok/s | 115 tok/s |
| 문서 9k 접두 + 배치 8 | 17.8 tok/s | 42.8 tok/s |

### 16GB PC 한 대에서의 실용성
- 학습은 가능하다. 조직 하나(약 160문항, 3에폭)가 10분 안팎이다.
- 단, 호스트 RAM이 넉넉해야 한다. pinned 11–17 GB에 n-gram 표 캐시가 더해진다. 64 GB 이상을 권하고, 32 GB는 빠듯하다.
- PCIe 대역폭이 속도를 정하므로 PCIe 5.0 x16 보드와 네이티브 리눅스가 유리하다(WSL은 약 10 GB/s).
- 생성은 2장의 1/2–1/4 속도다.
