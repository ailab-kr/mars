# runs/ — GPU 체인 템플릿

12-11–12-12에 실제로 돈 체인 스크립트를 경로만 바꿔 옮긴 것이다(원본 `$MARS_RUNS/*.sh`).
모두 `source $MARS_REPO/setup/env.sh` → `cd $MARS_ROOT` → `mpy <script.py>`(= `python -u mars/<dir>/<script.py>`)로 실행한다.

| 파일 | 하는 일 | 기다리는 것 → 남기는 것 |
|---|---|---|
| `P7_SCALE.sh` | P7: 결정 → 생성(vLLM) → 자료 → 학습 → 확인 평가 → OOD 이탈 → 채점 | P6 끝 → `p7/P7_DONE` (HOLD_P7) |
| `p8_ep.sh` | P8 0단계: P7 에폭 체크포인트 평가 | → `p8/EP_DONE` |
| `p8_scr.sh` | P8 1단계: G0–G3 학습 → dev 평가 → 채점 | `p8/EP_DONE` → `p8/scr/SCR_DONE` (HOLD_P8) |
| `p8f_chain.sh` | P8 2단계: F, F-vol 학습 → 확인 평가 → 이탈 → 비교 | `p8/scr/SCR_DONE` → `p8/P8F_DONE` (HOLD_P8F) |
| `r0_run.sh` | P9 R0: 색인(CPU) → 생성 B0g/P7 → 채점(CPU) | `p8/P8F_DONE` + GPU 유휴 → `r0/R0_DONE` (HOLD_R0) |
| `r1_run.sh` | P9 R1: 생성 B0g/P7/(F) → 채점(CPU) | `r0/R0_DONE` + GPU 유휴 → `r1/R1_DONE` (HOLD_R1) |
| `vllm_serve.sh` | 생성 서버 start/stop/health/status (TP=2, 15,360 MiB 감시) | `$MARS_RUNS/vllm/` |
| `vllm_lora_check.sh` | vLLM + LoRA 동등성 검사 | `vcheck/` |

## 공통 장치
- **watchdog**: 자식 프로세스를 1초마다 감시, 어느 카드든 nvidia-smi 사용량 > **15,872 MiB**이면 즉시 kill (`WATCHDOG_KILL` 로그).
  학습은 `PREFLIGHT_CAP_GIB=15.0`, `PREFLIGHT_KILL_MIB=15872`로 사전 점검(20단계)까지 한다.
- **HOLD 파일**: `touch $MARS_RUNS/HOLD_<단계>` → 다음 팔/단계 시작 전에 멈춤(진행 중인 학습은 끝까지 감).
- **RUNNING / DONE 파일**: `$MARS_RUNS/<단계>_RUNNING`(실행 중 표시), `<dir>/<단계>_DONE`(다음 체인의 시작 신호).
- **GPU 유휴 확인**: `gpus_idle` = 두 카드 모두 < 1,500 MiB일 때만 시작, 2시간 기다려도 안 비면 종료(exit 3).
- 이미 있는 결과(`adapter_config.json`, `res_*.json`)는 건너뛴다 → 중단 후 같은 명령으로 이어서 실행 가능.

## 띄우는 법 (터미널을 닫아도 계속 돌게)
```bash
export MARS_REPO=~/mars MARS_ROOT=<synth/ + memwork/ 가 있는 폴더>   # MARS_RUNS 기본 ~/eag_runs/q4lora
mkdir -p $MARS_RUNS/r0
setsid nohup bash $MARS_REPO/runs/r0_run.sh > $MARS_RUNS/r0/run.out 2>&1 < /dev/null &
tail -f $MARS_RUNS/r0/r0.log
```
- 멈추기: 시작 전이면 `touch $MARS_RUNS/HOLD_R0`. 실행 중이면 `pkill -f q4q_r0.py`(체인은 결과가 없으면 채점을 건너뜀).
- 주의: `P7_SCALE.sh`의 `python -` here-doc은 현재 폴더(`$MARS_ROOT`)를 sys.path 맨 앞에 둔다. `$MARS_ROOT`에 옛 .py 파일이 있으면
  그쪽이 먼저 import된다 → 실행 전 확인(다른 템플릿은 스크립트 경로로 실행하므로 해당 없음).
