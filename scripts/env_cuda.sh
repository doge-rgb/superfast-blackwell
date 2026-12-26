#!/usr/bin/env bash
# Source from any directory. Explicit environment settings take precedence.
export SF_ROOT="${SF_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export SF_BASALT_ROOT="${SF_BASALT_ROOT:-$SF_ROOT/../basalt}"
export BASALT_BIN="${BASALT_BIN:-$SF_BASALT_ROOT/bin/basalt}"
sf_cuda_paths() {
  local path candidate
  if [[ -z "${CUDA_HOME:-}" ]]; then
    if path=$(command -v "${NVCC:-nvcc}"); then
      CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$path")")")
    else
      CUDA_HOME=/usr/local/cuda
      for candidate in "$SF_ROOT"/../.venv-vllm/lib/python*/site-packages/nvidia/cu13; do
        if [[ -x "$candidate/bin/nvcc" ]]; then CUDA_HOME="$candidate"; break; fi
      done
    fi
  fi
  export CUDA_HOME
  export NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
  if [[ -z "${CUOBJDUMP:-}" ]]; then
    CUOBJDUMP=cuobjdump
    if [[ -x "$CUDA_HOME/bin/cuobjdump" ]]; then
      CUOBJDUMP="$CUDA_HOME/bin/cuobjdump"
    elif ! command -v cuobjdump >/dev/null; then
      for candidate in "$SF_ROOT"/../.venv-vllm/lib/python*/site-packages/triton/backends/nvidia/bin/cuobjdump; do
        if [[ -x "$candidate" ]]; then CUOBJDUMP="$candidate"; break; fi
      done
    fi
  fi
  export CUOBJDUMP
  local pack=Qwen4-35B-A3B-Uncensored-Basalt/Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt
  candidate="$SF_ROOT/../models/$pack"
  if [[ ! -f "$candidate" && -f "$SF_ROOT/models/$pack" ]]; then candidate="$SF_ROOT/models/$pack"; fi
  export SF_MODEL="${SF_MODEL:-${SF_MODEL_PATH:-$candidate}}"
  export SF_MODEL_PATH="$SF_MODEL"
}
sf_cuda_paths
unset -f sf_cuda_paths
export CXX="${CXX:-g++}"
export GCC16_COMPAT_HEADER="${GCC16_COMPAT_HEADER:-$SF_ROOT/include/compat/nvcc-gcc16-compat.h}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SF_NVCC_FLAGS="-std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -allow-unsupported-compiler -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_XOPEN_SOURCE=700 -include $GCC16_COMPAT_HEADER --cudart static"
export SF_CXXFLAGS="-std=c++20 -O3 -mcpu=native -Wall -Wextra -pthread"
