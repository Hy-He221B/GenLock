#!/usr/bin/env bash
set -euo pipefail

# Input: status/wait/cancel plus one launcher run directory.
# Output: machine-readable process status JSON.
# Core logic: delegate exact process identity handling to the Python supervisor.
# Side effects: cancel writes a request and signals only the recorded PID/PGID.

if (($# < 2)); then
  echo "usage: bash scripts/runctl.sh <status|wait|cancel> <launcher_run_dir> [options]" >&2
  exit 2
fi

case "$1" in
  status|wait|cancel) ;;
  *)
    echo "unsupported runctl action: $1" >&2
    exit 2
    ;;
esac

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd -- "$REPO_DIR"
DUALKEY_CONTROL_PYTHON="${DUALKEY_CONTROL_PYTHON:-$(command -v python3 || command -v python || true)}"
if [[ ! -x "$DUALKEY_CONTROL_PYTHON" ]]; then
  echo "control Python is not executable: $DUALKEY_CONTROL_PYTHON" >&2
  exit 2
fi

exec "$DUALKEY_CONTROL_PYTHON" \
  -m dualkey.frontend.execution.common.process_supervisor \
  "$@"
