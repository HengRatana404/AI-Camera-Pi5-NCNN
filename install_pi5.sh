#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" && "$ARCH" != "arm64" ]]; then
    echo "This package requires 64-bit Raspberry Pi OS (aarch64); found: $ARCH" >&2
    exit 1
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip python3-opencv python3-picamera2 libopenblas-dev

python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel

PY_TAG="cp$(.venv/bin/python -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')"
NCNN_WHEEL="$(find wheels -maxdepth 1 -name "ncnn-*-${PY_TAG}-${PY_TAG}-*aarch64.whl" -print -quit)"
LAPX_WHEEL="$(find wheels -maxdepth 1 -name "lapx-*-${PY_TAG}-${PY_TAG}-*aarch64.whl" -print -quit)"

if [[ -z "$NCNN_WHEEL" || -z "$LAPX_WHEEL" ]]; then
    echo "No bundled ARM64 wheels for Python tag $PY_TAG. Supported tags: cp311, cp312, cp313." >&2
    exit 1
fi

.venv/bin/python -m pip install "$NCNN_WHEEL" "$LAPX_WHEEL"
.venv/bin/python -m pip install -r requirements-pi.txt
.venv/bin/python verify_install.py

echo
echo "Installation complete. Start with: ./run_pi5.sh"
