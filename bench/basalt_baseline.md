# Basalt v0.10.0 Baseline & RTX Spark N1X (`sm_121a`) Hardware Roofline

Recorded on **2026-12-26**.

## 1. Hardware & Toolchain Profile
- **GPU**: NVIDIA RTX Spark N1X (`sm_121a`, 48 SMs / 6,144 CUDA cores @ up to 2,346 MHz)
- **CPU**: ARM64 20-core Grace/Spark SoC (`10x Cortex-X925 @ 4.00 GHz` + `10x Cortex-A725 @ 2.81 GHz`)
- **Unified Memory**: `120.28 GiB` 256-bit LPDDR5X @ 8,533 MT/s (`273.06 GB/s` theoretical peak)
- **L2 Cache**: `24.00 MiB` (`18.00 MiB` max persisting window)
- **Driver / Toolkit**: NVIDIA Driver `620.85.02` (CUDA UMD `13.5`), `nvcc` `13.0` (`V13.0.88`), Host `g++` `16.1.1`

### Verified `nvcc` Flags (`sm_121a` + GCC 16.1.1 + glibc 2.42)
```bash
source scripts/env_cuda.sh
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
  -allow-unsupported-compiler -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_XOPEN_SOURCE=700 \
  -include include/compat/nvcc-gcc16-compat.h --cudart static \
  bench/roofline_probe.cu -o bench/roofline_probe
```

## 2. Measured Hardware Roofline (`bench/roofline_probe.cu`, `<256 MiB` GPU RAM)

| Metric | Measured Value | Notes |
|---|---:|---|
| `cudaMalloc` Sustained Read BW | **253.1 – 265.3 GB/s** | 93%–97% of 273.1 GB/s LPDDR5X peak |
| `cudaHostAlloc(Mapped \| WC)` Zero-Copy Read BW | **253.1 GB/s** | Matches `cudaMalloc` with direct host `pread` |
| `cudaHostAlloc(Mapped)` Zero-Copy Read BW | **251.5 GB/s** | Full UMA bandwidth |
| `cudaHostRegister(Mapped)` Read BW | **131.3 – 141.6 GB/s** | ~1.9x slower due to CPU cache snooping |
| `cudaHostRegister(Mapped \| ReadOnly)` | **Error 801** | `cudaErrorNotSupported` on Driver 620.85.02 |
| `cudaMalloc` Read+Write Copy BW | **217.1 GB/s** | 64 MiB -> 64 MiB streaming copy |
| **L2 Cache Sustained Read BW** | **2,007 – 2,060 GB/s** | `ld.global.cg` (L1 bypassed), cliff >24–32 MiB |
| **NVFP4 Tensor Core** (`e2m1 x e2m1`, `ue4m3` blk16) | **452.54 TFLOPS** | `mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` |
| **MXFP4 Tensor Core** (`e2m1 x e2m1`, `ue8m0` blk32) | **413.69 TFLOPS** | `mxf4nvf4.block_scale.scale_vec::2X.m16n8k64` |
| **MXFP8 Tensor Core** (`e4m3 x e4m3`, `ue8m0` blk32) | **205.87 – 210.23 TFLOPS** | `mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` |
| **MXFP8xMXFP4 Tensor Core** (`e4m3 x e2m1`, `ue8m0`) | **193.58 – 228.46 TFLOPS** | `mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` |
| **INT8 Tensor Core** (`s8 x s8 -> s32`) | **205.73 TOPS** | `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` |
| **BF16 Tensor Core** (`bf16 x bf16 -> f32`) | **104.56 TFLOPS** | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` |
| Raw Kernel Launch (pipelined) | **1.59 us / launch** | Empty kernel on non-blocking stream |
| **CUDA Graph Launch (1-node)** | **2.45 us** (`6.18 us` sync) | Minimal graph overhead |
| **CUDA Graph Launch (64-node)** | **33.40 us** (`0.52 us/node`) | Single-layer / draft-pass scale |
| **CUDA Graph Launch (320-node)** | **156.11 us** (`0.49 us/node`) | Full 40-layer forward pass graph overhead floor |

---

## 3. Basalt v0.10.0 Baseline (`Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt`)

### Basalt launch arguments
```bash
../basalt/bin/basalt serve \
  ../models/Qwen4-35B-A3B-Uncensored-Basalt/Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt \
  --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 8000 \
  --max-context 1048576 \
  --kv int8 \
  --drafter dflash2 \
  --spec 8 \
  --ple-io ram \
  --vram-reserve-mib 24576 \
  --max-running 1 \
  --fit-max-tokens \
  --image-remote-only \
  --totals-file off
```

### Memory footprint

The Basalt process group used **55.2 GiB** at peak. The GPU process reported **20,415 MiB** in `nvidia-smi`.
The 47.0 GiB model placement comprised 18.9 GiB on the GPU, 17.4 GiB of CPU-side experts and 10.7 GiB of n-gram tables. The elastic KV reservation was 11.9 GiB.
Available unified memory rose from 52 GiB to 104 GiB when the server exited.

### Historical performance
| Workload / Metric | Basalt v0.10.0 | Log Evidence |
|---|---:|---|
| Cold Weight Load Time | **20.6 s** | `loaded 47.0GiB 20.6s cuda0=18.9GiB ram=17.4GiB n-gram table=10.7GiB` (`15.4–17.5s` warm) |
| Cold Prompt Prefill (`~10K–43K` tok) | **4,894 tok/s** | `pp=10739/0c 2.2s 4894t/s` (range `3,477 – 5,373 tok/s`; `41.5K` TTFT = `8.3s`) |
| Short Chat / General Decode | **119.4 – 143.1 tok/s** | `tg=285 119.4–120.8t/s acc=53-54% dl=2.2` |
| Reasoning (`thinking budget 240`) | **169.9 – 171.0 tok/s** | `tg=512 171.0t/s acc=72% dl=3.5` |
| Peak Code / High-Accept Decode | **260.2 – 268.0 tok/s** | `tg=512 268.0t/s acc=85% dl=6.0` |
| **10K–11.5K Long-Context Decode** | **81.7 – 83.0 tok/s** | `pp=11087 tg=389 83.0t/s acc=46% dl=1.7`; `pp=11547 tg=14798 82.6t/s acc=52% dl=1.9` |
| 30K–52K Prefix-Cached Decode | **100.2 – 168.8 tok/s** | `pp=52607/52252c tg=4699 100.2t/s acc=58% dl=2.3` |
| Multi-Stream Concurrency | **1 slot (`max-running=1`)** | `slots 1 x up to 1048576 ctx, others queue` |
