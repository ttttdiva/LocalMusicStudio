#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./start.sh [--help|-h|--dry-run]

Starts the local FastAPI WebUI and opens its browser URL.
  --dry-run   Print the launch command without requiring .venv or starting anything.
EOF
}

for arg in "$@"; do
  case "$arg" in
    --help|-h) usage; exit 0 ;;
    --dry-run)
      echo "MiniMax Music 3 start dry run (no server/browser will be started)"
      echo "  command: .venv/bin/python scripts/launch_server.py"
      exit 0
      ;;
    *) echo "[ERROR] Unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
VENV_PY="$ROOT/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "[ERROR] .venv is missing. Run ./setup.sh first." >&2
  exit 1
fi
HOST="${MINIMAX_HOST:-127.0.0.1}"
PORT="${MINIMAX_PORT:-8000}"
URL="http://${HOST}:${PORT}"
echo "Starting MiniMax Music 3 WebUI at $URL"
"$VENV_PY" "$ROOT/scripts/launch_server.py" &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT
ATTEMPTS=0
until curl -fsS --max-time 2 "$URL/api/health" >/dev/null 2>&1; do
  ATTEMPTS=$((ATTEMPTS + 1))
  if [ "$ATTEMPTS" -ge 60 ]; then
    echo "[ERROR] Server did not become healthy within 60 seconds. Check the server output for errors." >&2
    exit 1
  fi
  sleep 1
done
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then
  open "$URL" >/dev/null 2>&1 || true
fi
wait "$SERVER_PID"
