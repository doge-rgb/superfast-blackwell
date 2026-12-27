#!/usr/bin/env bash
# superfast-blackwell/scripts/run_head_to_head.sh
# Safe, reproducible head-to-head benchmark orchestrator for superfast-blackwell vs Basalt v0.10.0.
# Enforces 120 GiB UMA mutual exclusion (never loads two 33 GiB models simultaneously)
# and stops only servers started by the benchmark harness.
#
# Usage:
#   ./scripts/run_head_to_head.sh superfast              # managed-http benchmark of ./bin/superfast vs Basalt baseline
#   ./scripts/run_head_to_head.sh cli                    # bare-metal ./bin/superfast-bench CLI run
#   ./scripts/run_head_to_head.sh basalt                 # live Basalt v0.10.0 run (auto-stopped afterward!)
#   ./scripts/run_head_to_head.sh both                   # sequential live Basalt -> stop -> superfast head-to-head!
#   ./scripts/run_head_to_head.sh self-test              # zero-GPU harness self-test
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env_cuda.sh"
export PYTHONDONTWRITEBYTECODE=1

TARGET="${1:-superfast}"
shift || true

PORT="${PORT:-8000}"
URL="http://127.0.0.1:$PORT"
MODEL_ALIAS="${MODEL_ALIAS:-qwen4-35b-a3b}"
RESULTS_DIR="$SF_ROOT/bench/results"
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULTS_DIR"

if [[ "$TARGET" == "self-test" ]]; then
  exec python3 "$SF_ROOT/bench/bench_compare.py" --self-test "$@"
fi

run_superfast_http() {
  "$SCRIPT_DIR/gpu_guard.sh" check --min-avail-gib 45 || return 1
  SF_BIN="${SF_BIN:-$SF_ROOT/bin/superfast}"
  if [[ ! -x "$SF_BIN" ]]; then
    echo "[head_to_head] ERROR: $SF_BIN not built yet. Run 'make' first." >&2
    exit 1
  fi
  SF_CMD="${SF_SERVER_CMD:-$(printf %q "$SF_BIN") serve --model $(printf %q "$SF_MODEL") --alias $MODEL_ALIAS --host 127.0.0.1 --port $PORT --kv int8 --drafter hybrid --spec ${SF_SPEC:-24} --spec-chain 24 --no-two-block-df --vram-reserve-mib 24576 --fit-max-tokens --max-running ${SF_MAX_RUNNING:-32}}"
  if [[ -n "${SF_MAX_CONTEXT:-}" && -z "${SF_SERVER_CMD:-}" ]]; then
    SF_CMD+=" --max-context $SF_MAX_CONTEXT"
  fi
  echo "[head_to_head] Benchmarking superfast-blackwell HTTP server: $SF_CMD"
  python3 "$SF_ROOT/bench/bench_compare.py" \
    --mode managed-http \
    --label "superfast-blackwell" \
    --url "$URL" \
    --model "$MODEL_ALIAS" \
    --server-cmd "$SF_CMD" \
    --out-json "$RESULTS_DIR/superfast_http_${STAMP}.json" \
    --out-md "$RESULTS_DIR/superfast_http_${STAMP}.md" \
    "$@"
}

run_superfast_cli() {
  "$SCRIPT_DIR/gpu_guard.sh" check --min-avail-gib 45
  CLI_BIN="${SF_BENCH_BIN:-$SF_ROOT/bin/superfast-bench}"
  if [[ ! -x "$CLI_BIN" ]]; then
    echo "[head_to_head] ERROR: $CLI_BIN not built yet. Run 'make' first." >&2
    exit 1
  fi
  CLI_CMD="${SF_CLI_CMD:-$(printf %q "$CLI_BIN") --model $(printf %q "$SF_MODEL")}"
  echo "[head_to_head] Benchmarking superfast-blackwell bare-metal CLI: $CLI_CMD"
  python3 "$SF_ROOT/bench/bench_compare.py" \
    --mode cli \
    --label "superfast-bench-cli" \
    --cli-cmd "$CLI_CMD" \
    --out-json "$RESULTS_DIR/superfast_cli_${STAMP}.json" \
    "$@"
}

run_basalt_http() {
  "$SCRIPT_DIR/gpu_guard.sh" check --min-avail-gib 60 || return 1
  local lib
  for lib in "$SF_BASALT_ROOT"/.venv/lib/python*/site-packages/nvidia/cu13/lib; do
    if [[ -d $lib ]]; then local -x LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"; break; fi
  done
  [[ -x "$BASALT_BIN" ]] || { echo "Set BASALT_BIN to the Basalt executable" >&2; return 1; }
  BASALT_CMD="$(printf %q "$BASALT_BIN") serve $(printf %q "$SF_MODEL") --alias $MODEL_ALIAS --host 127.0.0.1 --port $PORT --max-context ${BASALT_MAX_CONTEXT:-1048576} --kv int8 --drafter dflash2 --spec 8 --ple-io ram --vram-reserve-mib 24576 --max-running ${BASALT_MAX_RUNNING:-1} --fit-max-tokens --image-remote-only --totals-file off"
  echo "[head_to_head] Benchmarking Basalt v0.10.0 (will auto-stop immediately after)..."
  python3 "$SF_ROOT/bench/bench_compare.py" \
    --mode managed-http \
    --label "basalt-v0.10.0" \
    --url "$URL" \
    --model "$MODEL_ALIAS" \
    --server-cmd "$BASALT_CMD" \
    --out-json "$RESULTS_DIR/basalt_http_${STAMP}.json" \
    --out-md "$RESULTS_DIR/basalt_http_${STAMP}.md" \
    "$@"
  local rc=$?
  sleep 2
  return "$rc"
}

case "$TARGET" in
  superfast)
    run_superfast_http "$@"
    ;;
  cli)
    run_superfast_cli "$@"
    ;;
  basalt)
    run_basalt_http "$@"
    ;;
  both)
    RC_A=0
    RC_B=0
    run_basalt_http "$@" || RC_A=$?
    "$SCRIPT_DIR/gpu_guard.sh" check --min-avail-gib 45
    sleep 3
    run_superfast_http "$@" || RC_B=$?
    if [[ -f "$RESULTS_DIR/basalt_http_${STAMP}.json" && -f "$RESULTS_DIR/superfast_http_${STAMP}.json" ]]; then
      python3 "$SF_ROOT/bench/bench_compare.py" \
        --mode diff \
        --diff-a "$RESULTS_DIR/basalt_http_${STAMP}.json" \
        --diff-b "$RESULTS_DIR/superfast_http_${STAMP}.json" \
        --out-md "$RESULTS_DIR/head_to_head_${STAMP}.md"
    fi
    [[ "$RC_A" -eq 0 && "$RC_B" -eq 0 ]]
    ;;
  *)
    echo "Usage: $0 {superfast|cli|basalt|both|self-test} [extra bench_compare.py flags]" >&2
    exit 2
    ;;
esac
