#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/home/zeus/miniconda3/envs/cloudspace/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Lightning Python was not found at: $PYTHON" >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y --no-install-recommends ffmpeg
fi

# Repair Lightning's Python 3.12 ABI conflict without replacing CUDA PyTorch.
"$PYTHON" -m pip install --disable-pip-version-check --no-cache-dir --upgrade \
  "numpy==1.26.4" \
  "opencv-python-headless==4.10.0.84" \
  "transformers==4.49.0" \
  "urllib3==2.5.0"

"$PYTHON" -m pip install --disable-pip-version-check --no-cache-dir --upgrade -e ".[dev]"
hash -r

"$PYTHON" -m shorts3d.cli doctor
"$PYTHON" -m pytest -q

if [[ "${1:-}" == "--render" ]]; then
  "$PYTHON" -m shorts3d.cli resume
elif [[ -n "${1:-}" ]]; then
  echo "Usage: bash scripts/lightning.sh [--render]" >&2
  exit 2
else
  echo "Setup complete. Render with: bash scripts/lightning.sh --render"
fi

