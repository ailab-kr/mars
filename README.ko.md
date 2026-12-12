<div align="center">

# MARS

### Memory-Augmented Reasoning & Search

**조직의 문서를 스스로 공부한 로컬 LLM이 더 잘 찾고, 근거가 충분한지 판단하고, 출처와 함께 답합니다.**

[English](README.md) · [현재 상태](docs/STATUS.md) · [결과](docs/RESULTS.md) · [경험 기록](docs/EXPERIENCE.md) · [교훈](docs/LESSONS.md)

![status](https://img.shields.io/badge/status-paused%20(2026--12--12)-orange)
![model](https://img.shields.io/badge/base-Qwen4--35B--A3B-blue)
![hardware](https://img.shields.io/badge/hardware-2×%20RTX%205070%20Ti%2016GB-76B900)
![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

</div>

---

## 왜 MARS인가

실무에서는 검색 증강 생성(RAG)을 피할 수 없습니다. 값은 바뀌고, 문서는 개정되고, 답에는 근거가 필요하기 때문입니다.
하지만 일반적인 RAG는 자기가 일하는 조직을 모릅니다. 내부 용어도, 어떤 정보가 어디에 있는지도, 언제 충분히 찾았는지도 모릅니다.

MARS는 **"고급 RAG + α"** 를 연구합니다. 모델이 먼저 조직 문서를 스스로 만든 문제와 검증으로 공부하고(QLoRA),
그렇게 얻은 지식을 검색을 **대신하는 데가 아니라 돕는 데** 씁니다.

| 구성 요소 | 공부한 모델이 하는 일 |
|---|---|
| **α1 조직 지도** | 어떤 정보가 어느 문서에 있는지, 내부 용어, 구조를 압니다 |
| **α2 기억 기반 검색어** | 모호한 질문을 조직의 용어로 바꿉니다 |
| **α3 초안 + 검증** | 기억으로 초안을 쓰고 검색한 원문으로 확인합니다(항상 원문 우선) |
| **α4 근거 선택** | 검색 결과 중 실제로 답을 뒷받침하는 문단을 고릅니다 |
| **α5 멈춤과 확신도** | 답할지, 더 찾을지, 문서에 없다고 할지, 얼마나 확실한지 판단합니다 |

```mermaid
flowchart LR
    D[조직 문서] --> S[자기학습<br/>생성 · 검증 · QLoRA]
    S --> M[(공부한 모델<br/>지도 · 용어)]
    Q[질문] --> M
    M -->|더 나은 검색어| R[검색기<br/>BM25 / dense]
    R --> E[근거]
    E --> J{판단<br/>충분한가?}
    J -->|더 찾기| M
    J -->|없음| N[“문서에 없습니다”]
    J -->|답하기| A[답 + 출처]
```

## 지금까지 알게 된 것

모든 수치는 **가상 조직 30곳**(합성 한국어 문서 240개, 15곳 학습, 15곳 대조) 기준입니다.
채점은 사람 라벨 420개와 92.9% 일치하는 자동 채점기(v2.2)로 했습니다. 판정 기준은 결과를 보기 전에 정했고, 신뢰구간은 조직 쌍 단위로 계산했습니다.

| 발견 | 근거 | 확실도 |
|---|---|---|
| 자기학습으로 **사실이 모델에 들어갑니다** | 학습한 조직의 문서 없이 답하기 정확도 4.1% → **17.7%**, 대조 조직은 그대로(3.8 → 3.5%) | 확정 |
| **자료의 양과 범위가 효과가 있습니다** | P7(19,912문항, 3에폭)이 이전 최고 대비 **+5.4p [2.3, 8.5]**, 사전 기준 통과 | 확정 |
| **3에폭까지 포화되지 않고**, 일반 능력 이탈은 마지막 에폭에 몰립니다 | 7.4 → 13.8 → 17.7%, 이탈은 3에폭째에 집중(누적 +1.1%) | 확정 |
| **같은 학습량에서 문제 형식만 바꾸는 것은 효과가 없습니다** | 독립 비교 4번(바꿔 말하기, 설명·연결, 둘 다 등) 모두 0 이하 | 확정 |
| **"왜"에 대한 이해는 거의 늘지 않습니다** | 이유를 묻는 질문 +0.7p | 확정 |
| 스스로 만든 문항은 **값은 맞지만 이유는 자주 지어냅니다** | 260문항 감사: 값 오류 0, 이유의 엄격 정확도 32–70% | 표본 감사 |

**정직한 한계:** 문서 없이 답하는 절대 정확도는 아직 낮습니다(17.7%). 바로 그래서 MARS는 외우기가 아니라 *검색을 돕는 쪽*을 목표로 합니다.
합성 조직에서만 시험했고, 시드는 1개이며, 확인 세트는 여러 번 재사용했습니다.
검색(R0)과 멈춤 판단(R1) 실험은 만들고 사전 등록까지 했지만 **아직 실행하지 않았습니다**. 자세한 내용은 [docs/RESULTS.md](docs/RESULTS.md)를 보세요.

## 16GB 소비자 GPU 2장으로 35B MoE 학습하기

| | |
|---|---|
| 모델 | Qwen4-35B-A3B(MoE, 활성 약 3B), QLoRA r16 / α32, NF4 전문가 + bf16 dense |
| 하드웨어 | RTX 5070 Ti 16GB × 2(층 분할, NVLink 없음), RAM 64GB, Windows 11 + WSL2 |
| 처리량 | 단계당 약 5.3초(mb 8, bs 16) → 2만 문항 × 3에폭에 **5.5–7시간**, 카드당 최대 약 14 GiB |
| 큰 개선 | transformers 5.24 → 5.27 QSA 인덱서 벡터화(**11.9배**), 전문가 계산 정렬 + grouped GEMM(**2.6배**), KL 닻 캐시(54 → 91 tok/s) |
| 안전장치 | 가장 긴 배치로 20단계 사전 점검, 15.0 GiB 상한, 15,872 MiB 감시 종료, 에폭별 저장 |
| GPU 1장일 때 | 전문가를 pinned RAM으로 오프로드: 2.3–2.7배 느리지만 손실 곡선은 같습니다 |

전체 기록: [docs/EXPERIENCE.md](docs/EXPERIENCE.md) · 하드웨어 안내: [docs/HARDWARE.md](docs/HARDWARE.md)

## 빠른 시작

```bash
git clone https://github.com/ailab-kr/mars.git && cd mars
source setup/env.sh                 # 경로는 MARS_ROOT / MARS_RUNS / MARS_MODELS 환경 변수로 지정
python setup/check_env.py           # 버전, 경로, 모델, 디스크 확인
CUDA_VISIBLE_DEVICES= python tests/run_cpu_tests.py   # CPU 테스트 (GPU 불필요)
```

학습 요구 사항: 카드당 16GB 이상 NVIDIA GPU(2장 권장), RAM 64GB, CUDA 12.8+/13, Python 3.12+,
`transformers 5.27`, `causal-conv1d 1.7.0`, `flash-linear-attention 0.6.0`. 정확한 버전은 [setup/](setup/)에 있습니다.

```bash
# 학습 (GPU 2장, 층 분할)
mpy q4_lora.py train --dense_bf16 --mb 8 --bs 16 --anchor_cache 32 --no_pad_mask \
    --preflight 20 --preflight_mb_fallback 4 --save_epochs --data <items.jsonl> --tag <name>
```

긴 작업은 [runs/](runs/)의 템플릿(감시, HOLD/DONE 파일)으로 이어서 실행합니다.

## 저장소 구성

```
mars/train/       35B QLoRA 학습기·로더(q4_lora.py), 사전 점검, 단계별 실행기(P6–P8)
mars/data/        자기학습 문항 생성·검증(사실, 바꿔 말하기, 설명·연결, 갱신·함정)
mars/eval/        채점기 v2.2, 문서 없이 답하기 평가, R1 멈춤·충분성 세트와 실행기
mars/retrieval/   R0 검색어·초안 → 근거 찾기(자체 BM25), 기억 지도 실험
data/synth/       합성 조직 문서 240개 + 생성기(시험 문제·정답은 없음)
runs/             GPU 작업 템플릿(감시, 사전 점검, HOLD/DONE)
setup/            정확한 환경, env.sh, check_env.py
tests/            CPU 테스트
tools/            Basalt 추론 엔진 벤치(서비스용, 준비 완료)
docs/             상태, 결과, 경험, 교훈, 사전 등록, 전략 문서
```

## 로드맵

- [x] P3–P7 자기학습 파이프라인, 채점기 감사, 규모 확대(+5.4p)
- [x] P8 에폭(3 유지), 같은 학습량 형식 비교(승자 없음)
- [ ] P8 더하기 융합 F vs 같은 양 대조 F-vol: *학습 중 정지*
- [ ] **P9 R0**: 공부한 모델이 더 잘 찾는가(사전 등록: 정답 문단 Recall@5 +3p)
- [ ] **P9 R1**: 600개 상황에서 멈춤·충분성 판단(충분, 일부, 누락, 답 없음, 옛 규정 충돌)
- [ ] MARS 1주차 판단 학습(α5), 2주차 조직 지도 + 검색 루프를 강한 RAG 기준선과 비교
- [ ] 실제 문서(승인 후), 연속 학습, 무인 자기학습

다시 시작하는 방법: [docs/STATUS.md](docs/STATUS.md)

## 연구 원칙

- 모든 실험은 결과를 보기 전에 **사전 등록**하고, 등록한 규칙으로만 판정합니다.
- **채점기부터 검증합니다.** 틀린 채점기는 없는 결과를 만들어 냅니다(첫 채점기는 사람 라벨 감사 후 교체했습니다).
- **봉인 평가 자료는** 저장소, 생성기, 외부 서비스 어디에도 들어가지 않습니다.
- 학습에 쓰는 글은 합성이거나 공개 허가된 것이어야 합니다([docs/DATA.md](docs/DATA.md)).

## 인용

```bibtex
@misc{mars2026,
  title  = {MARS: Memory-Augmented Reasoning and Search for Organisation-Aware RAG},
  author = {unamedkr and AI Lab (ailab-kr)},
  year   = {2026},
  url    = {https://github.com/ailab-kr/mars}
}
```

## 라이선스

코드와 문서는 [Apache License 2.0](LICENSE)으로 공개합니다.

기본 모델 가중치(Qwen4-35B-A3B)는 포함하지 않으며, 해당 모델의 라이선스를 따릅니다.
`data/synth/`의 합성 문서는 이 프로젝트를 위해 만든 것으로, 실제 조직이 들어 있지 않습니다.

## 감사의 말

Qwen4, Hugging Face Transformers, bitsandbytes, flash-linear-attention, causal-conv1d, vLLM, llama.cpp 위에서 만들었습니다.
이 작업에서 나온 업스트림 수정: [LLVM #246644](https://github.com/llvm/llvm-project/pull/246644), [unsloth-zoo #3378](https://github.com/unslothai/unsloth-zoo/pull/3378)
