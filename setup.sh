#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./setup.sh [--help|-h|--dry-run]

Creates .venv, installs non-PyTorch dependencies, installs the pinned
Diffusers/Transformers/Accelerate packages with --no-deps, and builds the
frontend. Existing PyTorch is never replaced or downgraded.

  --dry-run   Print planned actions without creating a venv or installing anything.
EOF
}

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --help|-h) usage; exit 0 ;;
    --dry-run) DRY_RUN=1 ;;
    *) echo "[ERROR] Unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$DRY_RUN" -eq 1 ]; then
  cat <<'EOF'
MiniMax Music 3 setup dry run (no files, venv, or packages will be changed)
  Python venv      : .venv
  Base dependencies: requirements-base.txt (normal resolution, no torch)
  ML dependencies  : requirements.txt with --no-deps
  Frontend         : npm --prefix frontend install/ci, then npm run build
  CUDA torch       : never selected or replaced; install explicitly from pytorch.org
EOF
  exit 0
fi

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] Python 3.10+ was not found (set PYTHON_BIN to the interpreter to use)." >&2
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "[setup] Creating .venv with $PYTHON_BIN ..."
  "$PYTHON_BIN" -m venv .venv
fi
VENV_PY="$ROOT/.venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

# requirements-base.txt deliberately has no torch package. Install it with
# normal dependency resolution first; this does not select a PyTorch wheel.
echo "[setup] Installing non-PyTorch runtime dependencies ..."
"$VENV_PY" -m pip install --upgrade -r requirements-base.txt

# Never choose, replace, or downgrade PyTorch here. Install the ML packages
# without dependency resolution in either case; requirements-base.txt already
# supplied non-torch dependencies. This keeps an existing CUDA wheel untouched.
if ! "$VENV_PY" -c 'import torch' >/dev/null 2>&1; then
  echo "[setup] PyTorch is not installed in this venv."
  echo "[setup] Installing Diffusers/Transformers/Accelerate without pulling a torch wheel ..."
  cat <<'EOF'
[ACTION REQUIRED] Install a CUDA-enabled PyTorch wheel selected for your NVIDIA driver:
                  https://pytorch.org/get-started/locally/
                  Then rerun ./setup.sh.
EOF
else
  echo "[setup] Existing PyTorch detected; it will not be replaced."
fi
"$VENV_PY" -m pip install --upgrade --no-deps -r requirements.txt

if ! command -v npm >/dev/null 2>&1; then
  echo "[ERROR] npm was not found. Install Node.js 20+ and rerun setup.sh." >&2
  exit 1
fi
if [ -f frontend/package-lock.json ]; then
  npm --prefix frontend ci
else
  npm --prefix frontend install
fi
npm --prefix frontend run build

"$VENV_PY" scripts/check_environment.py || echo "[WARN] Environment diagnostic reported an issue; see output above."
echo
echo "Setup complete. Start with ./start.sh, then open http://127.0.0.1:8000"
