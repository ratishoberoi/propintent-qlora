#!/usr/bin/env bash
# Merge adapter -> bf16 HF model -> GGUF (f16) -> Q4_K_M, using llama.cpp (CPU build).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; not on PATH in non-login shells
cd "$(dirname "$0")/.."
LLAMA_CPP="${LLAMA_CPP:-$HOME/llama.cpp}"
VENV_TRAIN="${VENV_TRAIN:-$HOME/.venvs/propintent-train}"
VENV_GGUF="${VENV_GGUF:-$HOME/.venvs/propintent-gguf}"
OUT=outputs/gguf
mkdir -p "$OUT"

[ -d outputs/merged ] || "$VENV_TRAIN/bin/python" scripts/merge_adapter.py outputs/merged

if [ ! -d "$LLAMA_CPP" ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP"; fi
uv venv --python 3.12 "$VENV_GGUF" --allow-existing -q
uv pip install --python "$VENV_GGUF/bin/python" -q -r "$LLAMA_CPP/requirements/requirements-convert_hf_to_gguf.txt" cmake ninja
export PATH="$VENV_GGUF/bin:$PATH"
if [ ! -x "$LLAMA_CPP/build/bin/llama-quantize" ]; then
  cmake -S "$LLAMA_CPP" -B "$LLAMA_CPP/build" -G Ninja -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$LLAMA_CPP/build" --target llama-quantize llama-server llama-cli -j"$(nproc)"
fi

"$VENV_GGUF/bin/python" "$LLAMA_CPP/convert_hf_to_gguf.py" outputs/merged --outtype f16 \
  --outfile "$OUT/Llama-PropIntent-Qwen2.5-3B-F16.gguf"
"$LLAMA_CPP/build/bin/llama-quantize" "$OUT/Llama-PropIntent-Qwen2.5-3B-F16.gguf" \
  "$OUT/Llama-PropIntent-Qwen2.5-3B-Q4_K_M.gguf" Q4_K_M
ls -la "$OUT"
