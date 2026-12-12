# 일시 정지 기록 — 2026-12-12 18:43 (KST)

사용자 결정으로 모든 실험을 멈췄다. 이 문서 하나로 "어디까지 했고, 무엇이 남았고, 어떻게 다시 시작하는지"를 알 수 있게 적는다.
숫자의 원본은 Training Ledger(비공개, [LEDGER.md](LEDGER.md)), 요약은 [RESULTS.md](RESULTS.md), 경험·교훈은 [EXPERIENCE.md](EXPERIENCE.md)·[LESSONS.md](LESSONS.md).

## 1. 멈춘 시점의 상태

| 작업 | 상태 | 남은 것 |
|---|---|---|
| P7 (자기학습 규모 확대) | **완료·판정** (+5.4p, 사전 기준 통과) | – |
| P8 0단계 (에폭 곡선) | **완료** — 3 에폭 유지 | – |
| P8 1단계 (같은 예산 형식 G0–G3) | **완료** — 승자 없음 (v2: G1 −2.4, G2 −3.0, G3 −3.0) | – |
| P8 2단계 F (P7 + 연결·이유 4,892) | **중단** — 2,150 / 4,697단계(2 에폭 중간)에서 정지 | 처음부터 다시 학습(이어 학습 기능 없음). `lora_ep1`(1 에폭)은 남아 있음 |
| P8 2단계 F-vol (P7 + 같은 양 드릴) | **시작 전** | 학습·평가 |
| P9 R0 (검색어·초안 → 근거 찾기) | 코드·사전 등록·가짜 검증 완료, **실행 전** | 생성·채점 약 1 h |
| P9 R1 (멈춤·충분성 600문항) | 세트·실행 코드·기준 확정, **실행 전** | 생성·채점 약 2 h |
| P7s (재생을 합성 글만으로 바꾼 P7 재학습) | 자료 생성 완료(`train_P7s.jsonl`, sha256 `c02c4298…`, 실제 메모 조각 66 → 0), **학습 전** | 학습 약 5.5 h + 평가 → HF 비공개 업로드 |
| Basalt v0.7.3 엔진 실측 (서비스용, LoRA 미지원) | 설치·모델 팩(34.4 GB, sha256 확인)·벤치 스크립트 완료, **실측 전** | 약 1.5 h (`tools/basalt-bench/`) |

중단 방법(기록): HOLD 파일 생성 → 대기 중이던 실행기(r0/r1/p7s/bench) 종료 → P8 체인 종료 → F 학습 프로세스 종료. `P8F_DONE`은 쓰이지 않았다.
학습 PC에 남아 있는 HOLD 파일: `$MARS_RUNS/HOLD_P8F`, `HOLD_R0`, `HOLD_R1`, `HOLD_P7S`, `~/basalt/HOLD`, 표시 파일 `$MARS_RUNS/STOPPED_1212`.

## 2. 학습 PC(PC2)에 남아 있는 산출물

| 무엇 | 위치 (`$MARS_RUNS` = `~/eag_runs/q4lora`) |
|---|---|
| P7 어댑터 (현재 최고, 업로드 보류) | `p7/p7_P7/lora`, 에폭별 `lora_ep1..3` |
| F 1 에폭 어댑터 (중단본) | `p8/F/p8_F/lora_ep1` |
| F / F-vol 학습 자료 (각 25,049문항) | `p8/F/train_F.jsonl`, `p8/Fvol/train_Fvol.jsonl` + `.flags` |
| P8 1단계 G0–G3 어댑터·점수 | `p8/scr/`, `p8/scr/score.txt` |
| P7s 학습 자료 | `p7s/train_P7s.jsonl`, `p7s/data_P7s.json`, `p7s/train_P7s.flags` |
| R0 색인·정답 매핑 | `r0/index.json.gz`, `r0/gold.jsonl` |
| R1 세트 | `r1/r1set.jsonl` (sha256 `e983586f…`) |
| 학습 문항 감사 | `audit/` (260문항 판정) |
| Basalt | `~/basalt/v0.7.3/…`, `~/basalt/models/qwen4/Qwen4-35B-A3B-NVFP4.basalt` |
| 기본 모델 | `~/models/qwen4_hf/Qwen4-35B-A3B`(학습), `~/models/qwen4/kenwaylabs-NVFP4`(vLLM 생성), `~/models/qwen4/UD-Q4_K_M`(llama.cpp) |

디스크(정지 시점): Windows C: 여유 약 140 GB. WSL 디스크 파일이 C:에 있으므로 WSL `df`가 아니라 C: 여유를 본다.

## 3. 다시 시작하는 순서 (권장)

1. **환경 확인** — `source setup/env.sh && python setup/check_env.py`, `nvidia-smi`(두 카드 < 1.5 GB), C: 여유 ≥ 50 GB.
2. **HOLD 해제** — 시작할 단계의 HOLD 파일만 지운다: `rm $MARS_RUNS/HOLD_P8F` 등.
3. **방향 선택** (아래 4절). 기본 권장: 먼저 R0·R1(약 3 h)로 "공부한 모델이 검색·판단을 돕는가"를 본 뒤, MARS 1주차로 간다.
   F / F-vol(합계 약 15 h)은 "더하기 융합이 양 이상인가"를 묻는 마지막 외우기 실험이라 우선순위가 낮다.
4. **실행** — 체인은 앞 단계의 DONE 파일을 기다리도록 되어 있다. 단독 실행 시 대기 줄을 건너뛰거나 DONE 파일을 만든다.
   - R0만: `touch $MARS_RUNS/p8/P8F_DONE` 후 `setsid nohup bash runs/r0_run.sh > $MARS_RUNS/r0/run.out 2>&1 < /dev/null & disown`
   - R1: R0 뒤 자동(`runs/r1_run.sh`, `r0/R0_DONE` 대기). F 어댑터가 없으면 F 팔은 건너뛴다.
   - P7s: `runs/p7s_run.sh`(R1_DONE·Basalt 벤치 종료 대기) — 단독이면 대기 줄을 지우고 실행.
   - F/F-vol: `runs/p8f_chain.sh` (`p8/scr/SCR_DONE` 대기 — 이미 있음). F는 처음부터 다시 학습된다.
   - Basalt: `tools/basalt-bench/README.md`.
5. **판정과 기록** — 사전 등록 기준대로만(PREREGISTRATIONS.md, strategy/roadmap_p8_p13.md의 R0-A1·R1 기준). 결과는 Training Ledger → RESULTS.md.

## 4. 남은 결정 / 다음 방향

- **MARS 1차 검증(2주, 제안 상태)**: 1주차 판단 학습(R1의 5상태 — 충분·일부·누락·답 없음·옛 규정 충돌 — 정답 있는 대량 자료로
  "답/더 찾기/없음 + 다음 검색어 + 확신도" 학습, 평가는 R1), 2주차 조직 지도(문서 위치·용어·구조) + 검색→판단→재검색 통합 시험을
  기본 고급 RAG와 비교. 중단 기준(제안): 최종 정답률 +5p 또는 근거 없는 답 −30% → 계속 / 판단만 개선 → "모르면 모른다" 기능만 제품화 /
  둘 다 없음 → 종료. **아직 사전 등록 전** — 시작 전에 strategy/에 등록할 것.
- **데이터 규칙(다음부터 필수)**: 일반 글 재생은 합성 글(`teacher_extra.jsonl`의 `doc`이 `synth/`로 시작)만. 새 형식은 학습 전 형식당 40개 원문 대조 감사.
  이유가 붙는 문항은 원문에 인과 문장이 있을 때만(L-0307).
- **측정**: 확인 세트 2,340행은 재사용됨 → 새 확인 세트(60조직 계획) 필요. 15쌍은 +3p 검출력 약 50%.
- **어댑터 업로드**: P7s 학습 후, P7과 같은 결과인지 확인하고 HF 비공개 저장소에 올린다. 기존 P7·F·F-vol은 올리지 않는다.
- **Basalt**: AI MAX 서비스 엔진 후보(5070 Ti 사용자 보고 최고 298.6 tok/s vs llama.cpp 약 73, 통제되지 않은 비교). 한국어 품질·긴 입력 실측 필요.

## 5. 지키던 규칙 (그대로 유지)
- 봉인·시험·채점 자료(`sealed/`, `memwork/test/`, `memwork/grade/`)는 열지 않고 외부로 보내지 않는다.
- GPU: 사전 점검 15.0 GiB, 감시 종료 15,872 MiB(블루스크린 여유). 오프로드 학습은 동시에 하나만.
- 실행 중인 bash 스크립트는 고치지 않는다. 긴 작업은 `setsid nohup … < /dev/null & disown; sleep 2`.
- 모델·어댑터 삭제는 목록을 보이고 승인 후.
