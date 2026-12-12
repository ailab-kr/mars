# MARS — Memory-Augmented Reasoning & Search

**조직의 문서를 스스로 공부한 35B 모델이, 그 지식으로 더 적게·더 정확하게 찾고, 근거가 충분한지 판단해 멈추고, 근거와 함께 답한다.**
EAG / '이해 기억' 자기학습 실험(2026-12-08–)의 후속 프로젝트. 비공개(proprietary) — 라이선스 파일 없음.

*English: MARS studies an organisation's documents with self-generated, verified QLoRA training (Qwen4-35B-A3B, 2× RTX 5070 Ti 16 GB),
then uses that knowledge to plan searches, judge evidence sufficiency / when to stop, and answer with citations. Research code + pre-registrations;
results so far are on 30 synthetic organisations only.*

## 지금 상태 — ⏸ 일시 정지 (2026-12-12 18:43)

> 모든 실험을 멈춘 상태입니다. 어디까지 했고 어떻게 다시 시작하는지는 **[docs/STATUS.md](docs/STATUS.md)** 한 장에 정리했습니다.

| 단계 | 내용 | 상태 |
|---|---|---|
| P3–P6 | 35B QLoRA 로더·속도, 자기학습 자료 형식(사실 묶기, 연결·갱신, 형식 스크리닝), 채점기 v2.2 | 완료 |
| **P7** | 자기학습 규모 ×2.85 (19,912문항, 3 에폭) | **완료: 학습 조직 17.7% vs 대조 3.5%, L1f2 대비 +5.4p [2.3, 8.5]** |
| P8 | 학습 구성 최적화: 0단계 에폭(3 유지), 1단계 형식(승자 없음), 2단계 F vs F-vol | 2단계 F 학습 중 정지(2,150/4,697), F-vol 시작 전 |
| P9 | R0 검색어·초안 → 근거 찾기, R1 멈춤·충분성 600문항 | 코드·사전 등록·가짜 검증 완료, 실행 전 |
| P7s | 재생을 합성 글만으로 바꾼 P7 재학습(HF 업로드용) | 자료 완료, 학습 전 |
| MARS 1차 | 판단 학습(1주) + 조직 지도·통합 루프(2주) | 제안(사전 등록 전) |
| P10–P13 | 오답 중심 재학습, 연속 학습, 실제 기업 문서, 무인 자율 학습 | 계획 (`docs/strategy/roadmap_p8_p13.md`) |

결과와 **한계**: [docs/RESULTS.md](docs/RESULTS.md) — 절대 정확도는 아직 낮고(17.7%), 확인 세트는 재사용, 시드 1회, 합성 조직만.

## 저장소 구성
```
mars/_paths.py        경로 설정 (MARS_ROOT / MARS_EAG / MARS_RUNS / MARS_MODELS), 네 폴더를 sys.path에 올림
mars/train/           q4_lora.py(35B QLoRA 학습·로더), preflight.py, q4q_p6/p7/p8/p8f/p8_ep.py(단계 드라이버), q4_pack_tiny.py …
mars/data/            자기학습 자료 생성: strong_teach.py, q4q_factbind.py, q4q_connect.py, q4q_p5_data.py, q4q_dev_split.py …
mars/eval/            grader_v2.py(채점기 v2.2), q4q_p4eval/p5eval.py, q4q_r1set.py + q4q_r1run.py(R1) …
mars/retrieval/       q4q_r0.py(R0, 자체 BM25), mem_map.py / mem_ctrl.py(EAG 시기 검색 지도 실험)
data/synth/           합성 조직 문서 240개 + 생성·검사 스크립트 (시험 질문·정답은 없음) — docs/DATA.md
runs/                 GPU 체인 템플릿 (watchdog 15,872 MiB, preflight, HOLD/DONE, setsid nohup) — runs/README.md
setup/                정확한 환경(pip freeze, transformers 5.27 PYTHONPATH, causal_conv1d 1.7.0, fla 0.6.0), env.sh, check_env.py
tests/                CPU 스모크 테스트 (GPU 사용 안 함)
docs/                 RESULTS, DATA(출처), HARDWARE, PREREGISTRATIONS, LEDGER(원본 기록 링크), strategy/(계획·사전 등록 원문)
```
모듈 이름과 CLI는 실험 때 그대로다(`python q4_lora.py train …` → `mpy q4_lora.py train …`). 모든 모듈 첫 줄의 부트스트랩이
`mars/_paths.py`를 불러 경로를 환경 변수로 바꾼다. 환경 변수를 안 주면 실험 때와 같은 경로(`~/eag_runs/q4lora`, `~/models`)를 쓴다.

## 빠른 시작
```bash
git clone git@github.com:ailab-kr/mars.git ~/mars && cd ~/mars
source setup/env.sh                      # MARS_ROOT 기본 = ./data (합성 코퍼스만). 실험 자료가 있는 폴더면 export MARS_ROOT=... 먼저
python setup/check_env.py                # 버전·경로·모델·디스크 확인
CUDA_VISIBLE_DEVICES= python tests/run_cpu_tests.py --src-runs $MARS_RUNS   # CPU 테스트 7개
```

## 다시 시작하는 법 (한 장)
0. **먼저 [docs/STATUS.md](docs/STATUS.md)** — 정지 시점 상태, 남은 HOLD 파일, 권장 재개 순서.
1. **어디까지 됐나** — `ls $MARS_RUNS/p8/P8F_DONE $MARS_RUNS/r0/R0_DONE $MARS_RUNS/r1/R1_DONE`; 로그 `$MARS_RUNS/p8/p8f.log`, `r0/r0.log`, `r1/r1.log`.
   GPU 사용 중인지 `nvidia-smi` (두 카드 < 1.5 GB면 유휴). 진행 중인 체인은 `pgrep -af "q4_lora|q4q_|runs/"`.
2. **환경** — `export MARS_REPO=~/mars MARS_ROOT=<synth/·memwork/ 가 있는 폴더>`; `source setup/env.sh`; `python setup/check_env.py`.
   학습 PC에서는 기존 실험 폴더(EAG 작업 공간의 realdoc)를 `MARS_ROOT`로 주면 memwork/ 생성 자료를 그대로 쓴다.
   새 기계라면 `MARS_ROOT=./data`에서 시작해 자기학습 자료를 다시 만든다(`mars/data/` → `docs/strategy/p7_scale_plan.md` 순서).
3. **다음 단계 실행** — 순서: P8 2단계(F→F-vol) → R0 → R1. 각 체인은 앞 단계의 DONE 파일을 기다린다.
   `setsid nohup bash runs/r0_run.sh > $MARS_RUNS/r0/run.out 2>&1 < /dev/null &` (세부: runs/README.md).
   멈추기: `touch $MARS_RUNS/HOLD_R0` (R1은 HOLD_R1, P8 2단계는 HOLD_P8F).
4. **판정** — 사전 등록 기준(docs/PREREGISTRATIONS.md)대로만. 결과는 먼저 Training Ledger에 기록하고 docs/RESULTS.md에 요약·링크.
5. **새 실험** — 결과 보기 전에 `docs/strategy/`에 계획·기준을 등록 → dev로 조정 → 확인 세트로 판정. GPU 작업 전 preflight, watchdog 15,872 MiB.
6. **봉인 자료** — `sealed/`, `memwork/test/`, `memwork/grade/`는 열지 않는다. 평가 세트·정답은 git에 넣지 않는다(.gitignore, data/EXCLUDED_SHA256.json).

## 어댑터 (LoRA)
- P7 어댑터는 학습 PC의 `$MARS_RUNS/p7/p7_P7/lora`에만 있다(sha256: data/EXCLUDED_SHA256.json). 에폭별 `lora_ep1..3`.
- **Hugging Face 업로드 보류**: P7 학습 파일의 재생 문항 948개 중 66개가 실제 작업 공간 문서 조각이라 "학습 자료가 분명히 합성" 조건을
  만족하지 않는다(docs/DATA.md). 재생 풀을 합성 문서로만 제한해 다시 학습한 어댑터부터 비공개 HF 모델 저장소에 올린다.
- 올릴 때 구조: `P7/`, `F/`, `Fvol/` 하위 폴더(각각 `adapter_config.json`, `adapter_model.safetensors`, sha256), 모델 카드에 기본 모델
  (Qwen4-35B-A3B, 4비트 QLoRA r16 / alpha 32), 합성 조직 자료 설명(조직 이름 없이), 결과와 한계를 적는다.
  F / F-vol은 P8 2단계 학습·평가가 끝난 뒤(현재 학습 중) 같은 조건을 확인하고 더한다.

## 기록
경험치 종합: [docs/EXPERIENCE.md](docs/EXPERIENCE.md)(5070 Ti ×2 + 64GB 전 과정), 교훈 모음: [docs/LESSONS.md](docs/LESSONS.md).
Training Ledger(비공개)가 원본: [docs/LEDGER.md](docs/LEDGER.md) — research 기록, X-0015, X-0016, C-0021, C-0022.
