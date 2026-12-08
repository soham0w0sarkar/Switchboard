#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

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

echo "Starting Switchboard v1..."
echo "  Dashboard: http://localhost:3000"
echo "  API:       http://localhost:8000"
echo "  Docs:      http://localhost:8000/docs"

docker compose up --build
