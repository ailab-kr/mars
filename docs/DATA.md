# 데이터 출처와 저장소 포함 범위 (Data provenance)

## 학습 문서 = 합성 조직 문서 (저장소에 포함)
- `data/synth/corpus/sDDD_K.md` — **완전히 가상의** 한국어 조직 30개 × 문서 8개 = 240개(약 1.5 MB).
  `mem_cdist.docs_of(org)` / `q4_lora.docs_of(org)`가 읽는 바로 그 파일이다 (`$MARS_ROOT/synth/corpus`).
- 만든 방법: `data/synth/make_plan.py`(시드 20261209)가 분야·문서 종류·분량·구성을 배정(`plan.json`, `manifest.json`)하고,
  LLM 작성자(분야 0–14 Claude, 15–29 Codex)가 `TASK_docs.md` 규칙(실제 회사·인물·상품 이름 금지, 숫자·날짜·규칙도 지어냄)대로 썼다.
  `check.py docs`로 분량·형식을 검사했다. 실제 조직 문서·고객 자료는 들어 있지 않다.
- 무결성: `data/synth/SHA256SUMS.json` (tests/run_cpu_tests.py `corpus`가 확인).
- 짝수 조직(s000, s002, …, s028) = 학습 조직, 홀수 조직 = 대조(학습에 쓰지 않음).

## 저장소에 넣지 않은 것 (sha256만 `data/EXCLUDED_SHA256.json`)
| 무엇 | 위치(학습 PC) | 이유 |
|---|---|---|
| 봉인 평가 자료 | `$MARS_ROOT/sealed/`, `memwork/test/`, `memwork/grade/` | 봉인. 열지도 복사하지도 않음 (.gitignore) |
| 합성 조직 시험·학습 질문과 정답 | `synth/questions`, `questions_gemini`, `train`, `train_div`, `chunks` | 시험 질문·정답 포함 → 코드와 해시만 |
| 자기학습 생성 자료 | `memwork/selfstudy_*`, `strong_answers*` | 생성물(재생성 가능), dev 문항 포함 |
| dev / 확인 / R0·R1 세트 | `$MARS_RUNS/dev/*.jsonl`, `p6/pool.json`, `r0/gold.jsonl`, `r1/r1set.jsonl` | 평가 세트 → 만드는 코드(q4q_dev_split, q4q_p6, q4q_r0 index, q4q_r1set build)와 해시만 |
| 학습 파일 | `$MARS_RUNS/p7/train_P7.jsonl`, `p8/F/train_F.jsonl`, `p8/Fvol/train_Fvol.jsonl` | 생성물 + 아래 '재생' 문제 |
| 실제 문서 코퍼스 (EAG 시기) | `$MARS_ROOT/corpus/`, `manifest.json` | 사내 보고서·연구 노트(실제 문서) → 제외. `mem_map`/`mem_ctrl`/`mem_lab`(EAG 시기 모듈)은 이것이 없으면 import 단계에서 멈춘다 |
| 일반 글 풀 | `$MARS_EAG/lora_ext/teacher_extra.jsonl`, `$MARS_EAG/general_texts_gt400.parquet` | 아래 참조 |

## 주의: '재생(replay)' 일반 글에 실제 문서 조각이 섞여 있다 → 어댑터 공개 업로드 보류
- P7(그리고 P7 파일을 그대로 포함하는 P8 F / F-vol) 학습 파일의 5%는 '일반 글 재생' 문항이다(`q4q_p7.py` → `mem_cdist.replay_pool()`
  = `mem_map.replay_pool()` → `$MARS_EAG/lora_ext/teacher_extra.jsonl`).
- 이 풀은 문서 335개: 합성 업무 문서 300개(`synth/…`, 모델이 생성) + **작업 공간의 실제 메모·보고서 35개(`ws/…`)**.
- 확인(12-12, 개수만 셈): P7 재생 948문항 중 **882개는 합성, 66개는 실제 작업 공간 문서의 280자 조각**(P7 전체 19,912문항의 0.33%).
- 따라서 P7 어댑터는 "학습 문서가 분명히 합성"이라는 공개 조건을 만족하지 않아 Hugging Face 업로드를 하지 않았다.
- 고치는 법(다음 라운드): 재생 풀을 `doc`이 `synth/`로 시작하는 조각만으로 제한(`replay_pool()`에 필터 한 줄)하고 다시 학습하면
  학습 자료 전부가 합성이 된다. 그 어댑터부터 HF 비공개 저장소(`P7/`, `F/`, `Fvol/` 하위 폴더 계획)에 올린다.
- 닻 KL(anchor) 풀 `general_texts_gt400.parquet`(일반 글, KL 목표로만 사용)의 출처도 업로드 전에 함께 기록할 것.
