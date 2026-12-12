# S2 준비: Qwen4-35B-A3B 자기 학습(QLoRA) 가능성 — PC2 (12-10 09:30)

스크립트: `realdoc/q4_lora.py` (본 경로), `realdoc/q4_bench.py` (메모리·속도 측정), `realdoc/q4_unsloth.py` (비교 경로, 아직 실행 불가).
CPU 자체 시험 결과: `memwork/strategy/q4_selftest.json`.

## 1. 모델 구조 (config.json, README, 받은 shard 머리말로 확인)
- `Qwen4MoeForConditionalGeneration` (model_type `qwen4_moe`). 텍스트 부분: 40층 = 10 × (Gated DeltaNet 3층 + Qwen Sparse Attention 1층), hidden 2048, 어휘 248,320.
- MoE: 층마다 전문가 256개 중 8개 + 공유 전문가 1개, 전문가 중간 크기 512. **체크포인트에 전문가가 3차원 묶음으로 저장됨** (`mlp.experts.gate_up_proj [256,1024,2048]`, `down_proj [256,2048,512]`, bf16).
- Hyper-connection(잔차 4갈래, rank 256), **n-gram 임베딩(PLE, 2번째 층)**: 행 1억 6천만 × 128 = 20.5B 파라미터(38.1 GiB), 128조각(조각당 1,250,028행). MTP 1층(2B), 비전 타워 있음.
- 파라미터(메타 장치에서 실제 구성해 셈): 전문가 32.2B, n-gram 20.5B, 임베딩·lm_head 각 0.51B, linear attention 1.01B, QSA 0.29B, 공유 전문가 0.13B, hyper-connection 0.34B, 라우터 0.02B. n-gram 빼면 35.0B.
- 설치된 transformers 5.24.1에는 `qwen4_moe`가 없고 `qwen4_exp`가 있음. 상류의 `qwen4_moe`는 `qwen4_exp`를 그대로 상속한 얇은 껍데기(MTP 설정만 추가)라서 **설정 이름만 바꿔 `qwen4_exp` 클래스로 올릴 수 있음** (업그레이드 없이 가능).

## 2. 실현 가능성 (수치)
| 항목 | 값 |
|---|---|
| 전문가 NF4 (블록 64, fp16 absmax = 4.25비트) | 15.9 GiB 전체 → GPU당 8.0 GiB (20층씩) |
| 나머지 dense: LoRA 대상 선형층 NF4(1.41B), 나머지 bf16(1.42B: 임베딩, lm_head, hyper-connection 등) | GPU당 약 1.6 GiB |
| **GPU당 가중치 합** | **cuda:0 9.6 GiB / cuda:1 9.6 GiB** |
| 학습 중 추가 | 한 층의 전문가 역양자화 임시 1.5 GiB + LoRA·Adam 약 0.15 GiB + 활성값(gradient checkpointing) |
| n-gram 표 38 GiB | GPU·RAM에 올리지 않음: safetensors를 메모리 매핑해서 배치에 필요한 행만 읽음 (페이지 캐시만 씀) |
| MTP·비전 | 안 올림 (학습·평가에 불필요) |
| 적재 중 RAM | 텐서 하나씩 흘려 넣음(전문가는 32개씩 잘라 GPU에서 양자화) → 프로세스 RAM 수 GB |
| LoRA (r16, 어텐션 q/k/v/o + DeltaNet in_proj_qkv/in_proj_z/out_proj + 공유 전문가 gate/up/down, 250개 선형층) | 19.2M 학습 파라미터. 라우터·전문가·hyper-connection·PLE는 고정 |

- **GPU 2장 분할(층 0–19 / 20–39) 방식이 맞음.** 한 장(16 GB)에는 전문가만 15.9 GiB라 안 들어감. 한 장으로 하려면 전문가 일부(약 22층, 8.8 GiB)를 RAM에 두고 매 단계 흘려 보내야 함(단계당 약 18 GiB 전송, 아직 구현 안 함).
- 예상 속도(추정, 12:30 이후 실측 필요): 배치 8 × 약 110토큰(질문 70 + 답 40)에서 단계당 1.5–3초. 조직 1개 공부 세트(약 400문항, 3 epoch = 150단계)는 학습 4–8분 + 적재 약 5분. **S2 기준(≤60분)은 넉넉히 통과할 것으로 예상.**
- 생성 속도(평가): 배치 1 탐욕 생성은 토큰당 전문가 8개만 풀면 되므로 약 10–20 토큰/초로 추정. 문서 9.5k 토큰 프리필은 조직당 1회만 하고 캐시를 복사해 씀.

## 3. 막힐 수 있는 점 (블로커 목록)
1. **bitsandbytes는 nn.Linear만 4비트로 만듦** → 3차원 묶음 전문가를 `from_pretrained(load_in_4bit)`로 올리면 전문가가 bf16(60 GiB)로 남아 메모리가 넘침. → q4_lora.py는 전문가 전용 NF4 모듈(`NF4Experts`)과 직접 만든 로더로 해결 (CPU 시험 통과).
2. **n-gram 표 38 GiB**: 일반 로더나 Unsloth가 RAM에 올리면 50 GB RAM(이 중 llama-server가 약 17–24 GB 사용)이 넘침. → 메모리 매핑으로 해결 (시험 통과).
3. transformers에 `qwen4_moe` 없음 → `qwen4_exp`로 대응. 5.24.1의 `qwen4_exp`와 상류 최신 코드 사이에 버그 수정 차이가 있을 수 있음 → **S2a 정확성 관문**(아래)으로 확인. n-gram 해시 seed(1234), `norm_topk_prob`은 config에 없어 기본값을 씀. 틀리면 조용히 품질만 떨어지므로 관문이 꼭 필요함.
4. 커널: fla 0.6.0(Gated DeltaNet)과 causal-conv1d 1.7.0은 설치되어 있고 import도 됨. torch 2.14.1은 sm_120 지원. 다만 **RTX 5070 Ti(sm_120)에서 fla Triton 커널이 실제로 도는지는 GPU 없이는 확인 불가**. 안 되면 torch 참조 경로로 자동 전환(느림, 메모리 더 씀).
5. QSA 인덱서는 2048토큰을 넘을 때만 실제로 고르기 시작함 → 학습(짧은 문항)에서는 일반 attention과 같음. 문서를 펼친 평가(약 9.5k)에서는 인덱서 경로가 처음으로 쓰임(GPU 미검증).
6. 토크나이저: 참조 구현은 tiktoken + trust_remote_code가 필요(미설치). 호환용 `tokenizer-compat/`(tokenizers)을 사용함. 문서상 같은 글을 만들지만 제어 토큰 ID가 다를 수 있음. 학습·평가가 같은 토크나이저를 쓰므로 실험에는 문제없고, `inspect` 모드가 다운로드 후 특수 토큰을 점검함.
7. **두 GPU 모두 비어야 함** (GPU0 llama-server, GPU1 0.8B 실험). q4_lora.py는 다른 작업이 GPU에 1.5 GB 넘게 있으면 시작을 거부함.

## 4. CPU에서 해 본 것 (GPU 안 씀, 전체 가중치 안 올림)
- `q4_lora.py inspect`: 메타 장치에 실제 크기 모델 구성 → 모듈 이름, 종류별 파라미터, LoRA 대상, GPU별 메모리 계획 (위 수치의 출처).
- 받은 shard 머리말만 읽어 실제 키 구조 확인: 접두사 `model.language_model.`, 전문가 묶음 형태와 모양, n-gram 128조각. 로더의 가정과 정확히 일치함.
- `q4_lora.py selftest`: 작은 무작위 Qwen4 모델을 실제와 같은 체크포인트 형태로 저장한 뒤(전문가 묶음형·전문가별 형 둘 다, n-gram 조각, MTP·비전 키 포함) 로더로 올림.
  - 같은 역양자화 가중치를 쓴 기준 모델과 출력 상대오차 0.25–1.1%, 최상위 토큰 일치 100% (로더, NF4 전문가 순전파, 메모리 매핑 n-gram, 버퍼 재계산 모두 정상).
  - LoRA 6단계 학습: 손실 6.21 → 4.10 (KL 닻 포함, gradient checkpointing 포함).
  - 어댑터 저장 후 다시 올렸을 때 출력 차이 0.
  - 캐시를 쓴 탐욕 생성 = 캐시 없는 생성 = 접두 캐시 재사용 생성 (동일).

## 5. 승인이 필요한 설치 (아직 안 함)
- (선택) 상류 `qwen4_moe`를 그대로 쓰려면 transformers 5.27을 별도 폴더에 (venv-train은 건드리지 않음):
  `~/venv-train/bin/pip install --no-deps --target ~/pylib/tf527 transformers==5.27.0 kernels==0.19.1` → 실행할 때 `PYTHONPATH=~/pylib/tf527`. 필수는 아님 (qwen4_exp로 됨).
- (선택) 참조 토크나이저: `~/venv-train/bin/pip install tiktoken`
- **Unsloth 비교 경로용 venv** (아래 6절):
  ```
  python3.14 -m venv ~/venv-uns
  echo ~/venv-train/lib/python3.14/site-packages > ~/venv-uns/lib/python3.14/site-packages/_train.pth   # torch 2.14.1 등 재사용 (재다운로드 없음)
  ~/venv-uns/bin/pip install "unsloth @ git+https://github.com/unslothai/unsloth" "unsloth_zoo==2026.12.4" "transformers==5.18.0" "trl==1.15.0"
  grep -n "_chunked_bytes" ~/venv-uns/lib/python3.14/site-packages/unsloth_zoo/block_swap.py   # #3378 포함 여부 확인
  ```
  PyPI 최신 unsloth 2026.12.5는 transformers ≤5.17로 묶여 있음. qwen4_exp가 있는 5.18을 쓰려면 git main(≤5.18 허용)이 필요함. #3378은 12-07에 병합(a731105)되었고, zoo 2026.12.4(12-08 배포)에 들어 있을 가능성이 높지만 설치 후 위 grep으로 확인.

## 6. 두 번째 경로: Unsloth 층 오프로드(block_swap) — 비교 계획
- 현재 상태: **PC2에 Unsloth가 없음**. 예전 `~/dev/gptoss-train/.venv`는 사라졌고 `~/dev/unsloth_compiled_cache`(12-01)만 남음. 그래서 "#3378 포함 여부"는 지금 확인할 수 없고, 위 venv 설치 후 grep으로 확인.
- 참고 레시피(27B dense, Unsloth SFT script from another project): offload_layers="auto" + offload_embedding + "unsloth" checkpointing, 27B·길이 5120·r16에서 약 67초/단계, GPU 12.4 GB, RAM 16 GB. 함정: `SFTConfig(dataset_num_proc=1)`과 `UNSLOTH_DATASET_NUM_PROC=1`을 둘 다 설정, `--gc true`와 오프로드를 같이 쓰지 않기, GPU ≤15 GB.
- 비교 묶음 (같은 데이터 순서, 같은 lr 일정, 같은 LoRA 대상·r, 같은 20단계):
  - **(A) GPU 1장 + block_swap** (`q4_unsloth.py --one_gpu`): 나머지 한 장은 평가나 llama-server용으로 비워 둠.
  - **(B) GPU 2장 device_map 분할** (`q4_unsloth.py`, 필요할 때만 오프로드).
  - **(C) 본 경로 q4_lora.py** (2장 분할, 전문가 NF4).
  - 비교 지표: 단계 시간, 카드별 최대 VRAM, 프로세스 RSS, 20단계 손실 곡선 차이(같은 배치·같은 토큰 가중), 단계당 호스트→GPU 전송량(`nvidia-smi dmon -s t`로 rxpci 적분).
- Unsloth 경로의 MoE 특유 위험:
  1. Unsloth의 4비트 적재가 3차원 전문가 묶음을 양자화하지 못하면 전문가가 bf16 60 GiB가 됨 → RAM(50 GB, 공유)에 못 들어가 디스크 계층(#3378이 계획을 고친 부분)까지 내려감 → 매우 느릴 것. q4_unsloth.py가 적재 직후 0층 전문가의 dtype을 기록함.
  2. n-gram 표 38 GiB를 RAM에 올리면 바로 메모리 초과.
  3. transformers 버전 고정(≤5.17/5.18) 때문에 shadow 폴더에서 model_type을 qwen4_exp로 바꿔 올려야 함 (스크립트에 포함).
- **block swap이 전문가 전체를 옮기는가?** 상류 코드를 읽은 결과: 교체 단위는 디코더 층 전체이고, 고정된 파라미터를 모두 한 묶음으로 옮김. 라우팅을 보고 전문가를 고르는 로직은 없음. 단계당 전송량 추정(정방향 + 역방향 재계산 = 층마다 2번, 상주하는 층 제외):
  | 전문가 형식 | 층당 | 40층 전부 교체 시 단계당 |
  |---|---|---|
  | bf16 (4비트 안 될 때) | 1.58 GiB | 약 126 GiB (WSL pageable 약 10 GB/s → 단계당 12초 이상, 디스크 계층이면 훨씬 느림) |
  | NF4 | 0.43 GiB | 약 34 GiB (약 2–3초) |
- **전문가 인식 교체(라우팅된 전문가만 미리 가져오기)를 상류에 기여할 가치:** 학습 배치에서는 거의 없음. 한 층에서 전문가 하나가 한 번도 안 쓰일 확률은 (1−8/256)^T임. T=배치 토큰 수 880이면 약 1e-12라서 **사실상 256개 전부가 매 단계 쓰임**. T=64면 87%, T=16이면 40%가 쓰임. 따라서 이득은 생성(배치 1 디코딩: 3%만 필요, 약 32배 감소)이나 아주 작은 배치에서만 남. 기여한다면 "추론·평가용 전문가 단위 지연 로딩"으로 범위를 좁혀 제안하는 것이 맞음. 측정으로 확인할 값: (A)의 rxpci 적분 ÷ 단계 수.

## 7. S2 진행 순서 (12:30 이후, GPU 둘 다 빈 뒤)
1. `python q4_lora.py inspect` (다운로드 완료 후: index 키 누락 0인지, 토크나이저·특수 토큰 점검). 
2. **S2a 정확성 관문** `python q4_bench.py --gguf_url http://127.0.0.1:<llama-server 포트>`: llama-server는 GPU를 쓰므로 GPU 시간 조율 필요. 대안은 bench를 먼저 돌리고 llama-server를 나중에 띄워 top-1만 비교. 일반 글 perplexity가 정상 범위이고 GGUF(Q4_K_M)와 다음 토큰 일치 ≥0.90이면 통과. 미달이면 transformers 5.27 설치(승인)로 상류 코드를 비교.
3. 같은 bench에서 단계 시간·최대 메모리(그리드 1x256 … 2x1024), KL 닻 비용, 9.5k 프리필, 배치 1 생성 속도.
4. `python q4_lora.py train --smoke --data <조직 1개 공부 세트>` → 20단계 + 4문항 답.
5. **S2 본 측정**: 조직 1개 약 400문항, 3 epoch 전체 학습 → 시간 ≤60분, 메모리 초과 없음(카드당 ≤15 GB 유지).
6. (승인 시) Unsloth (A)/(B)를 같은 20단계로 비교.

## 8. S3 본 실험 계획
**데이터**
- 학습 조직 15개 = 짝수 s000–s028, 대조 조직 15개 = 홀수 (mem_cdist와 같은 분할).
- 공부 자료(읽기만): `memwork/selfstudy_qwen4/verified/*_<org>.jsonl` (`{q, a, t, ev}`), 비교용 `unverified/`(같은 개수), 주어진 문제 답 `memwork/strong_answers_qwen4/qwen4_<org>.jsonl`. 다른 에이전트가 만드는 중 → `_done.json`이 생긴 뒤 시작. 시험 질문과 정규화 문장이 같은 항목은 제외(mem_cdist와 동일).
- 평가 질문: `synth/questions` (1860행) + `synth/questions_gemini` (660행, type none 제외), 30개 조직 전체. 생성 평가는 gemini 전체 + 학습 조직 questions 200개 고정(mem_cdist gen_subset과 같음). 사실 점수는 mem_cdist v3 fact_scores로 계산.

**묶음 (같은 질문·같은 생성 예산, 탐욕, 최대 64토큰)**
| 묶음 | 내용 | 예상 시간 |
|---|---|---|
| B0 문서 없이 | 기본 35B(NF4), 질문만 | 평가 약 1시간 |
| B1 문서 펼침 | 조직 문서 8개 + 질문 | 약 1–1.5시간 |
| B2 검색 | arctic 상위 3개 조각 + 질문 (mem_cdist retrieve와 동일) | 약 1시간 |
| L1 자기 공부 LoRA | verified 전체(15개 조직, 약 6000문항), r16, 3 epoch, KL 닻(5단계마다 일반 글 4×128) | 학습 1.3–2.5시간 + 평가 1시간 |
| L1+검색 | L1 + B2 문맥 | 약 1시간 |
| L2 검증 안 한 공부 (대조) | unverified 같은 개수, 나머지 L1과 동일 | 학습 1.3–2.5시간 + 평가 1시간 |
| (선택) L3 주어진 문제 | strong_answers_qwen4, 같은 단계 수 | 같은 수준 |
- 평가 시간은 배치 1 생성 추정치(약 860문항 × 약 4초). S2 측정 후 mem_cdist의 ragged 배치 생성을 옮기면 5–10배 줄어들 것으로 예상. 이 작업을 S3 전에 하는 것을 권함.
- 합계(배치 1 기준): 약 10–14시간 → 밤 시간대에 L1·L2 학습, 낮에 평가.

**지표와 미리 정한 기준 (strategy/selfstudy_35b.md S3)**
- 주 지표: 연결·이유·개관 유형의 사실 점수. 회복률 = (L1 − B0) / (B1 − B0) **≥ 0.50**. 조직 단위 군집 부트스트랩 95% CI의 하한도 보고.
- 일반 능력 저하 **≤1p**: 일반 글 200개(unrelated, mem_cdist와 같은 표본) 손실 변화, 그리고 일반 문항 세트 정답률(S0/S1에서 쓰는 세트, 없으면 고정 200문항을 정해서 사용) B0 대비 −1p 이내.
- 학습 안 한 조직 손상 없음: 대조 조직의 사실 점수와 gold log-prob가 B0 대비 떨어지지 않음 (CI가 −1p를 넘지 않음).
- 부가: L1 vs L2(검증 효과), L1+검색 vs B2(LoRA가 검색 위에 더해 주는 것), 정확한 수치 문항은 검색 담당이라 따로 보고.
- 모든 비교는 같은 문항, 같은 예산, 군집 부트스트랩, 기준은 실행 전에 고정.

- 속도 실측과 16 GB GPU 운용법(12-10): [q4_speed_knowhow.md](q4_speed_knowhow.md)
- 정정(12-10 오후): 5절의 Unsloth transformers 버전 고정은 pip 메타데이터일 뿐, unsloth 2026.12.5는 transformers 5.27에서도 학습됨(손실 1.5e-4 안 일치, 단 4096 길이 메모리 약 2배) — [q4_speed_knowhow.md](q4_speed_knowhow.md)
