#!/usr/bin/env bash
set -e
ollama serve &
for i in $(seq 1 30); do
  if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then break; fi
  sleep 1
done
exec uvicorn server:app --host 0.0.0.0 --port 8000
