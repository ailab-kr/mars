# setup/ — 실행 환경 (정확한 버전)

| 항목 | 값 |
|---|---|
| OS | Windows 11 + WSL2 Ubuntu 26.04.1 (kernel 6.18.58 WSL2) |
| Python | 3.14.4 (`~/venv-train`) |
| torch | 2.14.1+cu130 (CUDA 13.0 빌드), triton 3.8.0 |
| transformers | **5.27.0** — venv에는 5.24.1이 깔려 있고, 5.27.0을 `pip install --target ~/pylib/tf527 transformers==5.27.0`(kernels 0.19.1 포함)으로 따로 두고 `PYTHONPATH=$MARS_TF`로 앞에 둔다 (Qwen4-MoE `qwen4_moe` 지원) |
| peft | 0.22.0 |
| bitsandbytes | 0.50.2 (4비트 로더) |
| causal_conv1d | 1.7.0, flash-linear-attention (fla) 0.6.0 — GPU 네이티브 커널(packing 경계 보존) |
| accelerate / safetensors / tokenizers | 1.16.0 / 0.8.0 / 0.23.3 |
| 생성 서버 | vLLM nightly 0.35.0rc1.dev731, 별도 `~/venv-vllm` (학습 venv와 섞지 않음) |
| GPU | RTX 5070 Ti 16 GB × 2, 드라이버 621.01 |
| 모델 | `~/models/qwen4_hf/Qwen4-35B-A3B`(학습·평가, 로드 시 4비트), `~/models/qwen4/kenwaylabs-NVFP4`(vLLM 생성) |

파일
- `pip_freeze_venv_train.txt` — `~/venv-train` 전체 freeze (로컬 wheel 경로는 `file://~/…`로 가림).
- `requirements-train.txt` — 위에서 로컬 wheel(gguf, liger_kernel) 두 줄을 뺀 것. torch는 cu130 인덱스에서 설치.
- `env.sh` — `MARS_*` 경로, venv 활성화, `PYTHONPATH=$MARS_TF:$MARS_REPO/mars`, `bin/` PATH.
- `check_env.py` — 버전·경로·모델·C: 여유·합성 코퍼스 확인 (GPU 메모리를 잡지 않음).

새 기계에서
```bash
python3.14 -m venv ~/venv-train && source ~/venv-train/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1
pip install -r setup/requirements-train.txt            # causal_conv1d / fla 는 GPU 빌드 필요(CUDA 13 toolkit)
pip install --target ~/pylib/tf527 transformers==5.27.0 kernels==0.19.1 --no-deps
source setup/env.sh && python setup/check_env.py
CUDA_VISIBLE_DEVICES= python tests/run_cpu_tests.py --src-runs $MARS_RUNS
```
CPU 테스트만 할 때(`--skip-torch`)는 표준 라이브러리만 있으면 된다.
