#!/usr/bin/env bash
# Fastest Day-0 Qwen4-35B-A3B recipe on a single NVIDIA DGX Spark GB10 (128 GB)
# Engine: ggml-org/llama.cpp CUDA SM121 (PR #33626, tested on commit 59b7165) + draft-mtp
# Measured decode (131K ctx, tool PASS):
#   Q4_K_M + MTP Q8: 85.8 ON / 88.7 OFF tok/s (+43% from MTP)
#   Q6_K   + MTP Q8: 77.7 ON / 77.7 OFF tok/s
#   Q8_0   + MTP Q8: 68.0 ON / 67.8 OFF tok/s
# Credits: Qwen, ggml-org/llama.cpp
set -euo pipefail

QUANT="${1:-Q4_K_M}"     # Pass Q4_K_M, Q6_K, or Q8_0
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp-qwen4}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/qwen4-35b-a3b/gguf}"
PORT="${PORT:-18101}"
CTX="${CTX:-131072}"

case "$QUANT" in
  Q4_K_M|Q6_K|Q8_0) ;;
  *) echo "Usage: $0 [Q4_K_M|Q6_K|Q8_0]"; exit 1 ;;
esac

echo "=== 1. Clone / update & build llama.cpp for DGX Spark (CUDA SM121) ==="
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$LLAMA_DIR/build" --target llama-server -j"$(nproc)"

echo "=== 2. Download ggml-org/Qwen4-35B-A3B-GGUF ($QUANT + MTP Q8_0 draft) ==="
mkdir -p "$MODEL_DIR"
MAIN_GGUF="Qwen4-35B-A3B-${QUANT}.gguf"
MTP_GGUF="mtp-Qwen4-35B-A3B-Q8_0.gguf"

if command -v hf >/dev/null 2>&1; then
  hf download ggml-org/Qwen4-35B-A3B-GGUF "$MAIN_GGUF" "$MTP_GGUF" --local-dir "$MODEL_DIR"
else
  python3 - "$MODEL_DIR" "$MAIN_GGUF" "$MTP_GGUF" <<'PY'
import sys
from huggingface_hub import hf_hub_download
out_dir, main_f, mtp_f = sys.argv[1:4]
for fn in (main_f, mtp_f):
    hf_hub_download("ggml-org/Qwen4-35B-A3B-GGUF", filename=fn, local_dir=out_dir)
PY
fi

echo "=== 3. Serve Qwen4-35B-A3B-$QUANT + MTP Q8_0 on http://0.0.0.0:$PORT/v1 ==="
exec "$LLAMA_DIR/build/bin/llama-server" \
  -m "$MODEL_DIR/$MAIN_GGUF" \
  --alias "qwen4-${QUANT,,}-mtp" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --jinja \
  -ngl 99 \
  -c "$CTX" \
  -fa on \
  -np 1 \
  --no-warmup \
  --spec-type draft-mtp \
  --spec-draft-model "$MODEL_DIR/$MTP_GGUF" \
  --spec-draft-ngl 99 \
  --spec-draft-n-max 3
