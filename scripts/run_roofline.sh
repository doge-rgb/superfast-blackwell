#!/usr/bin/env bash
# Build the standalone sm_121a probe and run it on an idle GPU.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env_cuda.sh"
cd "$SF_ROOT"
make roofline_probe
"$SF_ROOT/scripts/gpu_guard.sh" check
exec "${BIN_DIR:-bin}/roofline_probe" "$@"
