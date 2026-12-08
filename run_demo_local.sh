#!/usr/bin/env bash
# Docker-free local demo: runs the FastAPI gateway and the Vite dashboard
# directly on the host. Use this when Docker is unavailable.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

API_PORT="${API_PORT:-8000}"
DASHBOARD_PORT="${DASHBOARD_PORT:-3000}"
# Skip the heavy SweRank load by default so the local demo starts fast.
export SWITCHBOARD_FORCE_MOCK="${SWITCHBOARD_FORCE_MOCK:-1}"
export SWITCHBOARD_MOCK_FALLBACK="${SWITCHBOARD_MOCK_FALLBACK:-1}"

mkdir -p logs data/providers release/v1 datasets/raw datasets/processed

if [[ ! -f release/v1/router.txt ]]; then
  echo "Missing release/v1/router.txt — create the release snapshot first."
  exit 1
fi

if [[ ! -f release/latest.json ]]; then
  cat > release/latest.json <<'EOF'
{
  "current": "v1",
  "path": "release/v1"
}
EOF
fi

PIDS=()
cleanup() {
  echo ""
  echo "Shutting down Switchboard demo..."
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Ensuring API dependencies are installed..."
"$PYTHON_BIN" -m pip install -e ".[api]" >/tmp/switchboard_api_install.log 2>&1 || {
  echo "API dependency install failed — see /tmp/switchboard_api_install.log"
  exit 1
}

# Reload keeps the demo in sync with edits; set API_RELOAD=0 for a static run.
API_RELOAD="${API_RELOAD:-1}"
UVICORN_ARGS=(--host 0.0.0.0 --port "$API_PORT")
if [[ "$API_RELOAD" == "1" ]]; then
  UVICORN_ARGS+=(--reload --reload-dir api --reload-dir switchboard)
fi

echo "Starting API on http://localhost:${API_PORT} (mock_mode=${SWITCHBOARD_FORCE_MOCK}, reload=${API_RELOAD})"
if [[ "${SWITCHBOARD_FORCE_MOCK}" == "1" ]]; then
  echo "  NOTE: mock mode — scores are a stand-in, not the trained router."
  echo "        Set SWITCHBOARD_FORCE_MOCK=0 to serve the real LambdaRank model."
fi
"$PYTHON_BIN" -m uvicorn api.main:app "${UVICORN_ARGS[@]}" &
PIDS+=("$!")

if command -v npm >/dev/null 2>&1; then
  echo "Preparing dashboard dependencies..."
  ( cd dashboard && [[ -d node_modules ]] || npm install )
  echo "Starting dashboard on http://localhost:${DASHBOARD_PORT}"
  ( cd dashboard && VITE_API_BASE="http://localhost:${API_PORT}" \
      npm run dev -- --host 0.0.0.0 --port "$DASHBOARD_PORT" ) &
  PIDS+=("$!")
else
  echo "npm not found — skipping dashboard. API only."
fi

echo ""
echo "Switchboard v1 (local, no Docker) is starting..."
echo "  Dashboard: http://localhost:${DASHBOARD_PORT}"
echo "  API:       http://localhost:${API_PORT}"
echo "  Docs:      http://localhost:${API_PORT}/docs"
echo "Press Ctrl+C to stop."

wait
