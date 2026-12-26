#!/usr/bin/env bash
# Static checks for the two shipping binaries. No CUDA context is created.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env_cuda.sh"
cd "$SF_ROOT"
BUILD_DIR="${BUILD_DIR:-build}"
BIN_DIR="${BIN_DIR:-bin}"
mkdir -p "$BUILD_DIR"
for name in superfast superfast-bench; do
  binary="$BIN_DIR/$name"
  sass="$BUILD_DIR/$name.sass"
  deps="$BUILD_DIR/$name.ldd"
  echo "Checking $binary"
  ldd "$binary" >"$deps"
  awk '
    /not found/ { print; fail=1; next }
    $1 == "libcuda.so.1" { driver=1; next }
    $1 ~ /^(libstdc\+\+\.so\.6|libgcc_s\.so\.1|lib(c|m|rt|dl|pthread)\.so\.[0-9]+|linux-vdso\.so\.1|\/lib\/ld-linux-aarch64\.so\.1)$/ {next}
    { print "Unexpected dependency", $1; fail=1 }
    END { exit(fail || !driver) }
  ' "$deps"
  "$CUOBJDUMP" --dump-sass "$binary" >"$sass"
  grep -q 'arch = sm_121a' "$sass"
  grep -q 'OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X' "$sass"
  grep -q 'IMMA.16832.S8.S8' "$sass"
  grep -q 'HMMA.16816.F32.BF16' "$sass"
  if grep -En '\b(LDL|STL|DFMA|DADD|DMUL|DSETP|DSET|DMMA|DABS|DMNMX|F64)\b' "$sass"; then
    echo "Unexpected local memory or FP64 instruction in $name" >&2
    exit 1
  fi
  printf '  %s functions, %s block-scaled NVFP4 MMA instructions, no LDL/STL or FP64 matches\n' \
    "$(grep -c 'Function :' "$sass")" "$(grep -c 'OMMA.SF.16864' "$sass")"
done
