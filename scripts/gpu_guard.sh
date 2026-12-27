#!/usr/bin/env bash
# Read-only preflight. Refuse overlapping model processes on unified memory.
set -euo pipefail
usage() {
  echo "Usage: $0 check [--min-avail-gib N]" >&2
  exit 2
}
[[ "${1:-check}" == check ]] || usage
if (( $# )); then shift; fi
minimum=45
if (( $# )); then
  [[ $# == 2 && $1 == --min-avail-gib && $2 =~ ^[0-9]+$ ]] || usage
  minimum=$2
fi
free_mib=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
printf '[gpu_guard] Available memory %s MiB\n' "$free_mib"
if [[ -z "$free_mib" ]] || (( free_mib < 10#$minimum * 1024 )); then
  echo "[gpu_guard] Need at least $minimum GiB available" >&2
  exit 1
fi
heavy=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
  awk -F, '$NF+0 > 4096 {print $1, $NF " MiB"}')
if [[ -n "$heavy" ]]; then
  printf '[gpu_guard] GPU processes over 4 GiB (PID and memory)\n%s\n' "$heavy" >&2
  exit 1
fi
if pgrep -x 'superfast|superfast-bench|superfast-profi|test_engine|test_pack|test_attn_gpu|test_gemm_gpu|test_engine_spe|roofline_probe|basalt' >/dev/null; then
  echo '[gpu_guard] Another model process is running' >&2
  exit 1
fi
