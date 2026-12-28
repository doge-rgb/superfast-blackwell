#!/usr/bin/env bash
# Static dependency, launch-image and SASS audit. No GPU context is created.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env_cuda.sh"
cd "$SF_ROOT"
BACKEND="${BACKEND:-direct}"
case "$BACKEND" in
  direct) BUILD_DIR="${BUILD_DIR:-build/direct}"; BIN_DIR="${BIN_DIR:-bin}" ;;
  cuda) BUILD_DIR="${BUILD_DIR:-build/cuda-ref}"; BIN_DIR="${BIN_DIR:-bin/cuda-ref}" ;;
  *) echo "Unknown backend $BACKEND" >&2; exit 1 ;;
esac
mkdir -p "$BUILD_DIR"

check_sass() {
  local sass="$1"
  grep -Eq '(arch =|code for) sm_121a' "$sass"
  grep -q 'OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X' "$sass"
  grep -q 'IMMA.16832.S8.S8' "$sass"
  grep -q 'HMMA.16816.F32.BF16' "$sass"
  if grep -En '\b(LDL|STL|DFMA|DADD|DMUL|DSETP|DSET|DMMA|DABS|DMNMX|F64)\b' "$sass"; then
    echo "Unexpected local memory or FP64 instruction in $sass" >&2
    exit 1
  fi
  printf '  %s functions, %s block-scaled NVFP4 MMA instructions, no LDL/STL or FP64 matches\n' \
    "$(grep -c 'Function :' "$sass")" "$(grep -c 'OMMA.SF.16864' "$sass")"
}

if [[ $BACKEND == direct ]]; then
  # Device-only objects may include toolkit headers. Host objects must not.
  find "$BUILD_DIR" -name '*.o.d' -exec cat {} + >"$BUILD_DIR/host.deps"
  if grep -E '/(cuda|cuda_runtime|cuda_runtime_api|driver_types)\.h([[:space:]]|$)' "$BUILD_DIR/host.deps"; then
    echo 'Host compilation included CUDA headers' >&2
    exit 1
  fi
  sass="$BUILD_DIR/direct.sass"
  : >"$sass"
  for cubin in "$BUILD_DIR"/device/{kernels/{attn,gemm},src/{engine,direct}}/*.cubin; do
    "$CUOBJDUMP" --dump-sass "$cubin" >>"$sass"
  done
  check_sass "$sass"
fi

for name in superfast superfast-bench; do
  binary="$BIN_DIR/$name"
  deps="$BUILD_DIR/$name.ldd"
  echo "Checking $binary"
  ldd "$binary" >"$deps"
  awk -v backend="$BACKEND" -v program="$name" '
    $1 == "libz.so.1" && program == "superfast" {next}
    /not found/ { print; fail=1; next }
    $1 == "libcuda.so.1" && backend == "cuda" { driver=1; next }
    $1 ~ /^lib(rt|dl|pthread)\.so\.[0-9]+$/ && backend == "cuda" {next}
    $1 ~ /^(libstdc\+\+\.so\.6|libgcc_s\.so\.1|lib(c|m)\.so\.6|linux-vdso\.so\.1|\/lib\/ld-linux-aarch64\.so\.1)$/ {next}
    { print "Unexpected dependency", $1; fail=1 }
    END { exit(fail || (backend == "cuda" && !driver)) }
  ' "$deps"
  if [[ $BACKEND == cuda ]]; then
    sass="$BUILD_DIR/$name.sass"
    "$CUOBJDUMP" --dump-sass "$binary" >"$sass"
    check_sass "$sass"
    continue
  fi

  nm -D "$binary" >"$BUILD_DIR/$name.dynsym"
  nm "$binary" >"$BUILD_DIR/$name.symbols"
  readelf -SWd "$binary" >"$BUILD_DIR/$name.elf"
  test -s "$binary.map"
  if grep -En '(^|[[:space:]])(cu[A-Z]|cuda|__cuda|dlopen|dlmopen|dlsym)|libcuda|libnvidia|\.nv_fatbin|\.nvFatBinSegment|__cudaRegister' \
      "$BUILD_DIR/$name".{dynsym,symbols,elf} "$binary.map"; then
    echo "Unexpected CUDA dependency or dynamic loader in $binary" >&2
    exit 1
  fi
  python3 -B - "$BUILD_DIR/generated" "$binary" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
root, binary = map(Path, sys.argv[1:])
image = (root / 'image.bin').read_bytes()
manifest = json.loads((root / 'image.json').read_text())
if (manifest['arch'] != 'sm_121a' or manifest['abi'] != 8 or
    hashlib.sha256(image).hexdigest() != manifest['sha256'] or
    binary.read_bytes().count(image) != 1):
    sys.exit(f'{binary}: missing, stale or duplicate embedded image')
print(f"  {len(manifest['kernels'])} entries, {manifest['parameters']} arguments, {len(image)} bytes verified")
PY
done
