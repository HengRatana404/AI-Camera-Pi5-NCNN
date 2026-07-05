#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -x .venv/bin/waitress-serve ]]; then
    echo "Run ./install_pi5.sh first." >&2
    exit 1
fi

export FLASK_HOST="${FLASK_HOST:-0.0.0.0}"

if [[ -n "${FLASK_PORT:-}" ]]; then
    exec .venv/bin/waitress-serve --listen="${FLASK_HOST}:${FLASK_PORT}" --threads=4 app:app
fi

if .venv/bin/python - <<'PY'
import socket

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", 80))
PY
then
    echo "Starting on http://0.0.0.0"
    exec .venv/bin/waitress-serve --listen="${FLASK_HOST}:80" --threads=4 app:app
fi

echo "Port 80 is busy or unavailable. Starting on http://0.0.0.0:5000"
exec .venv/bin/waitress-serve --listen="${FLASK_HOST}:5000" --threads=4 app:app
