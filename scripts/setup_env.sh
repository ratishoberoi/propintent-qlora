#!/usr/bin/env bash
# Creates two virtualenvs (vLLM and Unsloth pin different torch builds, so they are kept apart):
#   .venv-serve : vLLM + FastAPI + eval + data generation
#   .venv-train : Unsloth + TRL + PEFT + bitsandbytes (QLoRA training)
# Override locations with VENV_SERVE / VENV_TRAIN.
set -euo pipefail

VENV_SERVE="${VENV_SERVE:-$HOME/.venvs/propintent-serve}"
VENV_TRAIN="${VENV_TRAIN:-$HOME/.venvs/propintent-train}"
PY="${PY:-3.12}"

echo ">> serve env: $VENV_SERVE"
uv venv --python "$PY" "$VENV_SERVE" --allow-existing
VIRTUAL_ENV="$VENV_SERVE" uv pip install --python "$VENV_SERVE/bin/python" \
  "vllm" "fastapi" "uvicorn[standard]" "pydantic>=2" "datasketch" "sentence-transformers" \
  "pandas" "matplotlib" "scikit-learn" "python-dateutil" "python-dotenv" "pytest" "httpx"

echo ">> train env: $VENV_TRAIN"
uv venv --python "$PY" "$VENV_TRAIN" --allow-existing
VIRTUAL_ENV="$VENV_TRAIN" uv pip install --python "$VENV_TRAIN/bin/python" \
  "unsloth" "pydantic>=2" "python-dateutil" "matplotlib" "pandas" "python-dotenv"

for v in "$VENV_SERVE" "$VENV_TRAIN"; do
  "$v/bin/python" - <<'EOF'
import sys, torch
print(sys.prefix, "torch", torch.__version__, "cuda", torch.version.cuda,
      "gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
x = torch.randn(256, 256, device="cuda"); print("matmul ok", float((x @ x).sum()) is not None)
EOF
done
