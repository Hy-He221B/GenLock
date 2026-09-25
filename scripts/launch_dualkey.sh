#!/usr/bin/env bash
set -euo pipefail

# Input: canonical `python -m dualkey` arguments with an explicit output path.
# Output: canonical run directory, supervisor PID, and evidence paths.
# Core logic: detach the formal Python supervisor; it owns queueing and launch.
# Side effects: creates one launcher evidence directory and starts one process.

if (($# < 1)); then
  echo "usage: bash scripts/launch_dualkey.sh <train|resume|evaluate> ..." >&2
  exit 2
fi

case "$1" in
  train|resume|evaluate) ;;
  *)
    echo "unsupported canonical command: $1" >&2
    exit 2
    ;;
esac

REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
DUALKEY_CONTROL_PYTHON="${DUALKEY_CONTROL_PYTHON:-$(command -v python3 || command -v python || true)}"
GPU_LOCK_ROOT="${GPU_LOCK_ROOT:-/tmp/dualkey-gpu-scheduler}"
case "$1" in
  train|resume) target_option="--run-dir" ;;
  evaluate) target_option="--output-dir" ;;
esac

LAUNCH_RUN_DIR=""
expect_target_value=0
for argument in "$@"; do
  if ((expect_target_value)); then
    if [[ -n "$LAUNCH_RUN_DIR" ]]; then
      echo "duplicate canonical target option: $target_option" >&2
      exit 2
    fi
    LAUNCH_RUN_DIR="$argument"
    expect_target_value=0
  elif [[ "$argument" == "$target_option" ]]; then
    expect_target_value=1
  elif [[ "$argument" == "$target_option="* ]]; then
    if [[ -n "$LAUNCH_RUN_DIR" ]]; then
      echo "duplicate canonical target option: $target_option" >&2
      exit 2
    fi
    LAUNCH_RUN_DIR="${argument#*=}"
  fi
done
if ((expect_target_value)) || [[ -z "$LAUNCH_RUN_DIR" ]]; then
  echo "canonical $1 launch requires explicit $target_option <path>" >&2
  exit 2
fi

if [[ ! -f "$REPO_DIR/dualkey/__main__.py" ]]; then
  echo "REPO_DIR is not a GenLock workspace: $REPO_DIR" >&2
  exit 2
fi
if [[ ! -x "$DUALKEY_CONTROL_PYTHON" ]]; then
  echo "control Python is not executable: $DUALKEY_CONTROL_PYTHON" >&2
  exit 2
fi

cd "$REPO_DIR"
mkdir -p -- "$(dirname -- "$LAUNCH_RUN_DIR")"
if ! mkdir -- "$LAUNCH_RUN_DIR"; then
  echo "launcher run directory already exists; refusing to reuse it: $LAUNCH_RUN_DIR" >&2
  exit 2
fi
SUPERVISOR_LOG="$LAUNCH_RUN_DIR/supervisor.log"

supervisor_args=(
  -m dualkey.frontend.execution.common.process_supervisor
  supervise
  --run-dir "$LAUNCH_RUN_DIR"
  --lock-root "$GPU_LOCK_ROOT"
)
if [[ -n "${SUPERVISOR_POLL_SECONDS:-}" ]]; then
  supervisor_args+=(--poll-seconds "$SUPERVISOR_POLL_SECONDS")
fi
if [[ -n "${SUPERVISOR_TIMEOUT_SECONDS:-}" ]]; then
  supervisor_args+=(--timeout-seconds "$SUPERVISOR_TIMEOUT_SECONDS")
fi

nohup "$DUALKEY_CONTROL_PYTHON" "${supervisor_args[@]}" -- \
  "$DUALKEY_CONTROL_PYTHON" -m dualkey "$@" \
  >"$SUPERVISOR_LOG" 2>&1 < /dev/null &
supervisor_pid=$!

printf 'LAUNCH_RUN_DIR=%s\n' "$LAUNCH_RUN_DIR"
printf 'SUPERVISOR_PID=%s\n' "$supervisor_pid"
printf 'SUPERVISOR_LOG=%s\n' "$SUPERVISOR_LOG"
printf 'TERMINAL_LOG=%s\n' "$LAUNCH_RUN_DIR/terminal.log"
printf 'PROCESS_MANIFEST=%s\n' "$LAUNCH_RUN_DIR/process_manifest.json"
printf 'GPU_ALLOCATION_MANIFEST=%s\n' "$LAUNCH_RUN_DIR/gpu_allocation.json"
