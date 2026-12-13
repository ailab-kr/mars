<div align="center">

# Scanning

### 언어 모델에게 정보의 *내용*이 아니라 *위치*를 가르칩니다.

**Scan → Map → Fetch** — 로컬 모델이 내 문서·기록·회사 자료를 계속 훑으며
무엇이 어디 있는지 스스로 지도를 정리하고, 질문을 받으면 원문을 찾아와 답합니다.

[English](README.md) · [현재 상태](docs/STATUS.md) · [결과](docs/RESULTS.md) · [사전 등록](docs/PREREGISTRATIONS.md) · [교훈](docs/LESSONS.md) · [추론 엔진: Hexa](https://github.com/ailab-kr/hexa)

![stage](https://img.shields.io/badge/stage-research%20preview-8A2BE2)
![model](https://img.shields.io/badge/base-Qwen4--35B--A3B-blue)
![hardware](https://img.shields.io/badge/runs%20on-2×%2016GB%20consumer%20GPUs-76B900)
![license](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

</div>

---

## 한 문단 요약

일 잘하는 동료는 모든 문서의 숫자를 외우지 않습니다. 답이 **어느 문서, 어느 부분, 어느 팀, 어느 버전**에 있는지 알고 가서 확인합니다.
*Scanning*은 읽기 교육의 scanning(필요한 정보가 어디 있는지 찾으며 훑어 읽기)에서 이름을 딴 **모델 학습 방법론**으로,
언어 모델에게 같은 습관을 가르칩니다. 모델은 계속 바뀌는 자료를 꾸준히 훑고, **스스로 정리한, 사람이 열어 볼 수 있는 위치 지도**를
유지하며, 질문을 받으면 그 지도로 원문을 찾아와 출처와 함께 답합니다. 자료에 답이 없으면 없다고 분명히 말합니다.

## RAG, 긴 문맥, 미세조정과 무엇이 다른가

| 방식 | 모델이 아는 것 | 약점 |
|---|---|---|
| 일반 RAG | 조직에 대해 아무것도 모름. 눈 감고 검색 | 모호한 질문은 빗나감. 내부 명칭·용어를 모름. "근거가 충분한지" 감각이 없음 |
| 긴 문맥 | 이번에 창에 넣은 것만 | 질문마다 비용이 듦. 수년 치 기록으로 확장 불가 |
| 사실 값 미세조정 | 학습 시점에 고정된 값 | 값이 낡음. 회상이 불안정. 자신 있게 지어냄 |
| **Scanning** | **무엇이 어디 있는지** — 문서, 부분, 담당, 기준 시점, 내부 용어 | 지도를 최신으로 유지해야 함 — 바로 이것이 방법론의 핵심 |

위치는 값보다 훨씬 덜 바뀌고, 확인이 쉽고(문서를 열어 보면 됨), 틀려도 다시 찾으면 됩니다. 반면 틀린 값은 조용히 틀립니다.
**진실의 원본은 언제나 모델 밖, 원문에 있습니다.**

## 작동 방식

```mermaid
flowchart LR
    subgraph Scan["① Scan — 상시"]
      S1[새로 생기거나 바뀌거나<br/>사라진 문서·기록]
    end
    subgraph Map["② Map — 스스로 정리"]
      M1[(위치 지도<br/>문서 · 부분 · 담당 · 기준 시점 · 별칭)]
      M2[모델이 지도를 공부<br/>한가할 때 짧게 갱신]
    end
    subgraph Fetch["③ Fetch — 질문 시"]
      F1[질문] --> F2[모델: 어디를 봐야 하지?]
      F2 --> F3[원문 단락 가져오기]
      F3 --> F4{근거 충분?}
      F4 -->|예| F5[답 + 출처]
      F4 -->|아니오| F2
      F4 -->|자료에 없음| F6["없다고 답함"]
    end
    S1 --> M1 --> M2 --> F2
```

| 단계 | 하는 일 | 결과물 |
|---|---|---|
| **Scan** | 문서·메모·기록·시스템의 추가, 수정, 삭제를 감지하고 바뀐 부분만 처리 | 변경 목록 |
| **Map** | 모델이 위치 지도를 쓰고 유지: 문서가 다루는 내용, 문서 안 위치, 담당, 기준 시점, 사람들이 부르는 이름. 지도는 사람이 읽고 고칠 수 있는 결과물 | 버전 관리되는 지도 + 이를 공부한 가벼운 어댑터 |
| **Fetch** | 질문을 "어디를 볼지"로 바꾸고, 원문을 가져와 충분한지 확인한 뒤 출처와 함께 답하거나, 답을 보류 | 근거 있는 답 |

### 설계 원칙

1. **값보다 위치.** 모델은 *어디*를, 문서는 *무엇*을 담당합니다.
2. **원문 우선.** 가져온 원문은 언제나 모델의 기억보다 우선합니다.
3. **열어 볼 수 있는 지도.** 지도는 가중치 속에만 있지 않고, 읽고 비교하고 고칠 수 있는 데이터입니다.
4. **기본은 증분.** 자료는 매일 바뀝니다. 처음부터 다시 학습하지 않고 바뀐 부분만 다시 훑습니다.
5. **멈출 줄 앎.** 답하기, 더 찾기, "자료에 없음"이 모두 정식 결과입니다.
6. **로컬·비공개.** 일반 소비자 GPU에서 돌고, 조직 자료가 밖으로 나갈 필요가 없습니다.
7. **객관 채점 우선.** 모든 주장은 사전 등록되고 검수된, 대부분 정확 일치 방식의 채점기로 잽니다.

## 평가: 작은 문제, 정확한 채점기

Scanning은 좁은 능력을 하나씩 잰 사다리로 평가합니다. 각 단계에 객관적인 채점기가 있어서, 실패하면 원인 하나를 가리킵니다.

| 시험 | 묻는 것 | 채점 |
|---|---|---|
| **Where** | 이 정보는 어느 문서(어느 부분)에 있나? | 문서·부분 ID 정확 일치 |
| **Fresh** | 자료가 바뀐 뒤에도 위치를 맞히나? | 새 버전 기준 ID 정확 일치 |
| **Fetch** | 모델의 검색이 근거 단락을 찾나? | 정답 단락 Recall@k |
| **Ground** | 답이 가져온 원문으로 뒷받침되나? | 유형별 값 일치 + 출처 확인 |
| **Abstain** | 자료에 없을 때 "없다"고 하나? | 결과 라벨 정확 일치 |
| **Stop** | 너무 이르지도 늦지도 않게 검색을 멈추나? | 근거 상태별 결과 라벨 |

## 지금까지의 결과

**가상 조직 30곳**(한국어 문서 240개, 15곳 학습 + 15곳 대조군)의 합성 벤치마크입니다. 모든 기준은 사전 등록했고,
구간은 조직 단위 짝지은 부트스트랩 95% 신뢰구간입니다.

| 발견 | 근거 | 상태 |
|---|---|---|
| 공부한 모델은 조직에 맞는 **검색어를 더 잘 씀** | 단락 Recall@5 **+5.6점 [+3.6, +7.8]** (기준 +3점) | ✅ 사전 등록 기준 통과 |
| **사실 값 암기는 불안정** | 공부한 사실 정확 회상 31.4%, 34.8%는 자신 있게 틀림. 공부 안 한 조직은 92.8% 지어냄, 답 보류 0% | ✅ 측정 — *Scanning*의 출발점 |
| 사실 공부로는 **멈출 때를 배우지 못함** | 성급한 멈춤 +65점, 과제 성공 −27.2점 | ❌ 사전 등록 기준 미달 |
| 학습을 **같은 품질로 2.4배 빠르게** | Unsloth NVFP4: 1.9초/스텝, 품질 −0.4점 [−2.8, +1.9] | ✅ 기본값 채택 |
| 공부한 모델을 **빠른 엔진으로 옮겨도 품질 유지** | Hexa/Basalt 팩 −0.8점 [−2.4, +0.8], 16GB GPU 1장에서 약 220 tok/s | ✅ |
| 숫자 채점기를 **믿을 수 있음** | 채점기 v3, 사람 판정과 136건 중 98.5% 일치 | ✅ 검수 완료 |

**한계.** 가상 조직, 단일 시드, 한국어만입니다. Scanning의 핵심인 *Where*·*Fresh* 시험은 다음 실험이며 아직 결과가 없습니다.
자세한 내용: [docs/RESULTS.md](docs/RESULTS.md).

## 로드맵

- [x] 자기 학습 파이프라인, 검수된 채점기, 16GB GPU 2장에서 35B 학습
- [x] 검색 지원(R0) 통과 · 멈춤 판단(R1) 실패와 원인 진단
- [x] 빠른 학습 경로(Unsloth NVFP4)와 빠른 서비스 경로([Hexa](https://github.com/ailab-kr/hexa)), 재현 가능한 평가를 위한 결정적 디코딩
- [ ] **Where** — 위치 회상 기준선 대 공부한 모델
- [ ] **Map** — 모델이 쓰고 사람이 읽는 위치 지도, 사실 대신 지도를 공부
- [ ] **Fresh** — 문서 수정 뒤 증분 재스캔, 낡음과 갱신 비용 측정
- [ ] **Abstain / Stop** — "자료에 없음"과 근거 충분 판단을 따로, 작게 학습
- [ ] 조직 트랙과 함께 개인 기록 트랙(메모, 메일, 파일)
- [ ] 공개 벤치마크: 버전별 수정과 정확한 위치 라벨을 가진 가상 조직

## 빠른 시작

```bash
git clone https://github.com/ailab-kr/scanning.git && cd scanning
source setup/env.sh                 # 경로: MARS_ROOT / MARS_RUNS / MARS_MODELS
python setup/check_env.py           # 버전, 경로, 모델, 디스크 확인
CUDA_VISIBLE_DEVICES= python tests/run_cpu_tests.py   # CPU 스모크 테스트 — GPU 불필요
```

학습에는 16GB 이상 NVIDIA GPU(2장 권장), RAM 64GB, CUDA 12.8+/13, Python 3.12+가 필요합니다.
정확한 버전은 [setup/](setup/), 장시간 실행 템플릿은 [runs/](runs/)에 있습니다.
하드웨어·속도 정리: [docs/HARDWARE.md](docs/HARDWARE.md) · [docs/EXPERIENCE.md](docs/EXPERIENCE.md)

> 파이썬 패키지와 환경 변수는 아직 예전 이름(`mars/`, `MARS_*`)을 씁니다. 호환성을 지키는 별도 변경에서 바꿉니다.

## 저장소 구조

```
mars/train/       35B LoRA 학습기 (QLoRA, Unsloth NVFP4), 사전 점검, 단계별 실행
mars/data/        문서에서 문항 생성·검증
mars/eval/        채점기 (v2.2 자유 서술, v3 유형별 숫자), 무자료 평가, 멈춤·충분성 실행기
mars/retrieval/   질문 → 근거 (자체 BM25), 지도 실험
data/synth/       가상 조직 문서 240개 + 생성기 (시험 문항·정답 없음)
runs/             GPU 실행 템플릿 (감시, 사전 점검, HOLD/DONE)
setup/            정확한 환경, env.sh, check_env.py
tests/            CPU 스모크 테스트
docs/             상태, 결과, 교훈, 사전 등록, 전략 문서
```

## 연구 원칙

- 모든 실험은 **사전 등록**하고, 등록한 규칙으로만 판정합니다.
- **결과를 믿기 전에 채점기부터 검수합니다.** 첫 채점기는 사람 판정 검수 뒤 교체했습니다.
- **봉인된 평가 자료는 저장소, 생성기, 외부 서비스 어디에도 들어가지 않습니다.**
- 학습 텍스트는 모두 합성이거나 공개 허가된 것입니다([docs/DATA.md](docs/DATA.md)).
- 실패를 포함한 모든 결과를 공개 학습 원장에 기록합니다.

## 인용

```bibtex
@misc{scanning2026,
  title  = {Scanning: Teaching Language Models Where Information Lives},
  author = {unamedkr and AI Lab (ailab-kr)},
  year   = {2026},
  url    = {https://github.com/ailab-kr/scanning}
}
```

## 라이선스

코드와 문서: [Apache License 2.0](LICENSE). 기본 모델 가중치(Qwen4-35B-A3B)는 포함하지 않으며 해당 라이선스를 따릅니다.
`data/synth/`의 합성 문서에는 실제 조직이 없습니다.

## 감사의 말

Qwen4, Hugging Face Transformers, Unsloth, bitsandbytes, flash-linear-attention, causal-conv1d, Basalt 추론 엔진 위에서 만들었습니다.
이 작업에서 나온 상위 프로젝트 수정: [LLVM #246644](https://github.com/llvm/llvm-project/pull/246644),
[unsloth-zoo #3378](https://github.com/unslothai/unsloth-zoo/pull/3378), [unsloth #23149](https://github.com/unslothai/unsloth/pull/23149).
