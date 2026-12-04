#!/usr/bin/env bash
# Fastest Day-0 Qwen4-35B-A3B recipe on Apple Silicon (Mac Studio M4 Max 128 GB)
# Engine: oMLX 0.8.5 + MTP (173.8 tok/s ON on oQ4e-mtp, 158.4 tok/s ON on oQ6e-mtp, tool PASS)
# Credits: Qwen, Jundot (oMLX 0.8.5), mlx-community
set -euo pipefail

QUANT="${1:-oQ6e-mtp}"   # Pass "oQ4e-mtp" (35.2 GB, 173.8 tok/s) or "oQ6e-mtp" (48.7 GB, 158.4 tok/s)
MODEL_ROOT="${MODEL_ROOT:-$HOME/models/qwen4-mlx}"
PORT="${PORT:-18105}"

case "$QUANT" in
  oQ4e-mtp) HF_REPO="mlx-community/Qwen4-35B-A3B-oQ4e-mtp" ;;
  oQ6e-mtp) HF_REPO="mlx-community/Qwen4-35B-A3B-oQ6e-mtp" ;;
  *) echo "Usage: $0 [oQ4e-mtp|oQ6e-mtp]"; exit 1 ;;
esac

echo "=== 1. Install / upgrade oMLX 0.8.5 via Homebrew ==="
brew list omlx >/dev/null 2>&1 || brew install jundot/tap/omlx || brew install omlx

echo "=== 2. Day-0 Fix #1: install xgrammar into Homebrew oMLX's embedded Python ==="
OMLX_PY="$(brew --prefix omlx)/libexec/bin/python"
if [ ! -x "$OMLX_PY" ]; then
  OMLX_PY="$(ls /opt/homebrew/Cellar/omlx/*/libexec/bin/python | tail -n 1)"
fi
"$OMLX_PY" -m pip install -q xgrammar
"$OMLX_PY" -c "import xgrammar; print('xgrammar OK:', xgrammar.__file__)"

echo "=== 3. Download $HF_REPO -> $MODEL_ROOT/$QUANT ==="
mkdir -p "$MODEL_ROOT/$QUANT"
if command -v hf >/dev/null 2>&1; then
  hf download "$HF_REPO" --local-dir "$MODEL_ROOT/$QUANT"
else
  "$OMLX_PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$HF_REPO', local_dir='$MODEL_ROOT/$QUANT')"
fi

echo "=== 4. Day-0 Fix #2: enable trust_remote_code + mtp_enabled in ~/.omlx/model_settings.json ==="
mkdir -p "$HOME/.omlx"
/usr/bin/python3 - "$QUANT" <<'PY'
import json, os, sys
quant = sys.argv[1]
path = os.path.expanduser("~/.omlx/model_settings.json")
data = json.load(open(path)) if os.path.exists(path) else {"version": 1, "models": {}}
data.setdefault("models", {})
entry = data["models"].setdefault(quant, {})
entry["trust_remote_code"] = True
entry["mtp_enabled"] = True
entry.setdefault("specprefill_enabled", False)
json.dump(data, open(path, "w"), indent=2)
print(f"Updated {path} for {quant}: trust_remote_code=True, mtp_enabled=True")
PY

echo "=== 5. Serve $QUANT on http://127.0.0.1:$PORT/v1 ==="
exec "$(brew --prefix omlx)/bin/omlx" serve \
  --model-dir "$MODEL_ROOT" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --headless \
  --no-hf-cache
