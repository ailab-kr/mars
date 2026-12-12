# Basalt v0.7.3 실측 도구 (준비 완료, 실측 전)

Blackwell 전용 추론 엔진 Basalt(github.com/jesdga95/basalt, MIT)를 AI MAX 서비스 엔진 후보로 llama.cpp와 비교하는 벤치. LoRA 미지원이라 연구 평가용은 아님.

- 설치(학습 PC에 완료): `~/basalt/v0.7.3/basalt-v0.7.3-linux-x64` (릴리스 tar sha256 `800395a6…`), 서버용 venv `~/basalt/venv` (requirements.txt).
- 모델 팩: `hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt` (34,384,266,513 B, sha256 `09bc931b…`).
- `basalt_config.json`: GPU 0, int8 KV, 문맥 32K, 동시 4, 127.0.0.1:18080, ram-reserve 6144 MiB, checkpoint pool 1024 MiB, ple-io direct.
- `bench.py`: 속도(콜드·웜 단일, 동시 4; TTFT·디코드 tok/s), 한국어 일반 질문 60개(문자열 검사), 긴 문맥 3개(16K, 30K 끝·앞 숨은 사실), VRAM·RAM 최대치. llama.cpp(b12973, UD-Q4_K_M, AI MAX 플래그, :18081)에도 같은 벤치.
- `bench_run.sh`: 모델 팩 확인 → (원래) R1_DONE 대기 → GPU 유휴 대기 → probe → Basalt 서버·벤치 → llama.cpp 서버·벤치 → 보고서. 감시 15,872 MiB, 호스트 여유 RAM 4 GB 미만 시 종료, 전체 2.5 h 제한, HOLD 파일(`~/basalt/HOLD`)로 정지.
  단독 실행 시 R1_DONE 대기 줄을 건너뛰도록 고친 뒤 `rm ~/basalt/HOLD; setsid nohup bash bench_run.sh > ~/basalt/bench/launcher.out 2>&1 < /dev/null & disown`.
- 주의: 양자화가 다름(NVFP4 vs Q4_K_M) — 같은 조건 비교가 아님. 5070 Ti 사용자 보고: Basalt 최고 298.6 tok/s vs llama.cpp 약 73(통제 안 됨).
