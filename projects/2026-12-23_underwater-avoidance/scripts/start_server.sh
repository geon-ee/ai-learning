#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"

pkill -f "uvicorn src.app:app" || true
sleep 1

nohup .venv/bin/uvicorn src.app:app --host 0.0.0.0 --port 8000 </dev/null >outputs/server.log 2>&1 &
echo $! > outputs/server.pid

echo "[START] Waiting for FastAPI on 0.0.0.0:8000 (PID $(cat outputs/server.pid))..."
for _ in $(seq 1 40); do
  if curl -sf http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo "[READY] FastAPI is up on http://0.0.0.0:8000"
    exit 0
  fi
  sleep 1
done

echo "[ERROR] Server failed to start. Last 30 lines of outputs/server.log:"
tail -n 30 outputs/server.log || true
exit 1
