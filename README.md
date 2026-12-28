# superfast-blackwell

**English** | [简体中文](README.zh-CN.md)

[Basalt](https://github.com/jesdga95/basalt) is the fastest open-source framework for local LLM inference we’ve tested on NVIDIA Blackwell. **superfast-blackwell** defaults to **Zero-CUDA Direct-Blackwell**, driving `sm_121a` through OpenRM/UVM, GPFIFO, QMD v5.0 and a user-mode MMIO doorbell without `libcudart` or `libcuda.so.1`. It supports Qwen4-35B-A3B NVFP4, DFlash2 and a native **1M-token (1,048,576) context**, and covers [all 28 OpenAPI paths and 79 server flag names](bench/results/round8/compatibility.json) from Basalt 0.10.0.

RTX Spark N1X, 1M context, 64 slots, INT8 KV, Hybrid `--spec 12 --spec-chain 63`. Direct uses the Round 8 build with deferred GDN state updates. CUDA Graph and Basalt use archived runs of the same requests on this machine. The geomean covers eight first requests. Concurrent throughput uses total tokens divided by batch wall time. [137 requests](bench/results/round8/ab-direct.json) · [Tool calls](bench/results/round8/tools-direct.json) · [Methods and limits](docs/round8.md)

<!-- round8-paired -->

| Workload | Zero-CUDA Direct | CUDA Graph | Basalt 0.10.0 | Speedup vs CUDA / Basalt |
| --- | ---: | ---: | ---: | ---: |
| Startup to ready, s | **1.87** | 2.12 | 23.96 | 1.131× / 12.80× |
| Peak memory, GiB | 57.32 | **56.99** | 67.33 | 0.994× / 1.17× |
| Cold C1 geomean E2E, tok/s | **200.15** | 177.36 | 121.80 | 1.128× / 1.64× |
| Story · first E2E, tok/s | **90.66** | 82.45 | 64.16 | 1.100× / 1.41× |
| Story · first TTFT, ms | 66.09 | **63.58** | 211.10 | 0.962× / 3.19× |
| Story · cached repeat E2E, tok/s | **95.39** | 84.33 | 69.25 | 1.131× / 1.38× |
| Story · cached repeat TTFT, ms | 2.66 | **1.49** | 76.06 | 0.56× / 28.56× |
| Short chat E2E, tok/s | **118.02** | 103.60 | 83.03 | 1.139× / 1.42× |
| Short chat TTFT, ms | 75.65 | **75.17** | 269.64 | 0.994× / 3.56× |
| Code Rename · first E2E, tok/s | **666.56** | 500.32 | 214.83 | 1.33× / 3.10× |
| Code Rename · first TTFT, ms | **221.66** | 253.55 | 477.67 | 1.144× / 2.15× |
| Code Rename · cached repeat E2E, tok/s | **877.83** | 578.86 | 251.33 | 1.52× / 3.49× |
| Code Rename · cached repeat TTFT, ms | 2.40 | **2.11** | 62.78 | 0.879× / 26.14× |
| Refactor E2E, tok/s | **598.03** | 483.52 | 209.79 | 1.24× / 2.85× |
| Python E2E, tok/s | **146.98** | 125.00 | 94.84 | 1.18× / 1.55× |
| Long code E2E, tok/s | **148.56** | 139.58 | 111.06 | 1.064× / 1.34× |
| JSON / SQL E2E, tok/s | **139.21** | 135.91 | 104.17 | 1.024× / 1.34× |
| Reasoning E2E, tok/s | 198.59 | **199.87** | 183.81 | 0.994× / 1.080× |
| C=1 E2E, tok/s | **104.79** | 102.86 | 70.59 | 1.019× / 1.48× |
| C=2 E2E, tok/s | **135.68** | 132.35 | 93.59 | 1.025× / 1.45× |
| C=4 E2E, tok/s | **185.78** | 174.40 | 124.79 | 1.065× / 1.49× |
| C=8 E2E, tok/s | **231.98** | 212.87 | 148.81 | 1.090× / 1.56× |
| C=16 E2E, tok/s | **312.04** | 283.18 | 173.22 | 1.102× / 1.80× |
| C=32 E2E, tok/s | **417.92** | 381.25 | 195.91 | 1.096× / 2.13× |
| C=64 E2E, tok/s | **511.37** | 458.49 | 217.19 | 1.115× / 2.35× |
| Accuracy | 5/5 | 5/5 | 5/5 | — |
| Agent tool calls | 13/13 | — | — | — |
| Outputs matching Direct | — | 137/137, 137/137 | 3/137 | — |

<!-- /round8-paired -->

## Cross-Device Comparison vs Apple M5 Max (128 GiB)

We reran [portable](bench/results/round8/m5/direct-portable.json), [C=16](bench/results/round8/m5/direct-c16.json) and [long128](bench/results/round8/m5/direct-long128.json) on **Zero-CUDA Direct** using the exact `paired_m5.py` client and `m5-1227-1448` prompt suite from `superfast` (`feat/m5-max-128g-bf16-ll12`, 28 batches / 80 matched requests), alongside the archived CUDA build (`8d73939`) and Apple M5 Max (40-core GPU · 128 GiB) `MLX-8bit` and `Full BF16 LL12` baselines. [Detailed four-table report](bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md)

<!-- round8-m5 -->

| Workload | N1X Zero-CUDA | N1X CUDA 8d73939 | M5 MLX-8bit | M5 BF16 LL12 | Zero-CUDA Speedup (CUDA / 8-bit / BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Startup to ready (portable), s | 1.97 | **1.63** | 1.65 | 4.45 | 0.83× / 0.83× / 2.26× |
| Peak process RSS (portable), GiB | 57.53 | **57.04** | 59.71 | 65.83 | 0.992× / 1.038× / 1.144× |
| llm/C1 E2E, tok/s | 145.10 | **160.23** | 133.70 | 54.00 | 0.906× / 1.085× / 2.69× |
| llm/C1 TTFT, ms | 65.51 | **56.84** | 68.58 | 186.93 | 0.868× / 1.047× / 2.85× |
| sf/C1 E2E, tok/s | 109.22 | 113.82 | **131.42** | 53.72 | 0.960× / 0.83× / 2.03× |
| sf/C1 TTFT, ms | 73.17 | **66.25** | 101.00 | 262.43 | 0.905× / 1.38× / 3.59× |
| Story · first TTFT, ms | 65.31 | **57.62** | 69.85 | 95.63 | 0.882× / 1.070× / 1.46× |
| Story ×3 E2E, tok/s | 92.94 | 101.06 | **125.79** | 47.82 | 0.920× / 0.74× / 1.94× |
| Story ×3 TTFT, ms | 3.18 | 2.70 | **2.07** | 4.65 | 0.850× / 0.65× / 1.46× |
| Code Rename · first E2E, tok/s | **622.05** | 582.41 | 248.63 | 153.34 | 1.068× / 2.50× / 4.06× |
| Code Rename · first TTFT, ms | 241.85 | **233.74** | 556.26 | 1,263.46 | 0.966× / 2.30× / 5.22× |
| Code Rename · cached repeat E2E, tok/s | **831.24** | 756.04 | 314.14 | 210.25 | 1.099× / 2.65× / 3.95× |
| Code Rename · cached repeat TTFT, ms | 3.79 | 2.50 | **2.28** | 4.26 | 0.66× / 0.60× / 1.125× |
| llm/C2 E2E, tok/s | 181.02 | **208.70** | 175.35 | 65.16 | 0.867× / 1.032× / 2.78× |
| llm/C2 TTFT, ms | **35.01** | 73.08 | 42.26 | 106.21 | 2.09× / 1.21× / 3.03× |
| llm/C4 E2E, tok/s | 261.67 | **292.62** | 220.68 | 86.59 | 0.894× / 1.19× / 3.02× |
| llm/C4 TTFT, ms | 43.96 | 71.13 | **42.68** | 110.41 | 1.62× / 0.971× / 2.51× |
| llm/C8 E2E, tok/s | 253.31 | **287.93** | 260.67 | 107.42 | 0.880× / 0.972× / 2.36× |
| llm/C8 TTFT, ms | 97.61 | 79.55 | **75.62** | 126.29 | 0.81× / 0.77× / 1.29× |
| llm/C16 E2E, tok/s | 344.28 | **431.66** | 342.85 | 130.38 | 0.80× / 1.004× / 2.64× |
| llm/C16 TTFT, ms | **197.49** | 315.88 | 568.83 | 758.82 | 1.60× / 2.88× / 3.84× |
| sf/C2 E2E, tok/s | 136.40 | **157.60** | 144.93 | 57.19 | 0.865× / 0.941× / 2.38× |
| sf/C2 TTFT, ms | 35.76 | **31.41** | 45.82 | 111.45 | 0.878× / 1.28× / 3.12× |
| sf/C4 E2E, tok/s | 194.95 | **218.12** | 210.19 | 88.09 | 0.894× / 0.927× / 2.21× |
| sf/C4 TTFT, ms | 54.76 | 80.51 | **50.91** | 129.47 | 1.47× / 0.930× / 2.36× |
| sf/C8 E2E, tok/s | 232.96 | **287.87** | 233.05 | 102.12 | 0.81× / ≈1× / 2.28× |
| sf/C8 TTFT, ms | 107.25 | **88.72** | 114.11 | 275.25 | 0.83× / 1.064× / 2.57× |
| sf/C16 E2E, tok/s | 310.27 | **394.39** | 303.04 | 115.77 | 0.79× / 1.024× / 2.68× |
| sf/C16 TTFT, ms | 414.41 | **386.52** | 668.92 | 1,621.33 | 0.933× / 1.61× / 3.91× |
| 7.5K cold TTFT, ms | 2,122.33 | **1,880.05** | 5,412.49 | 7,984.18 | 0.886× / 2.55× / 3.76× |
| 7.5K cold prefill, tok/s | 3,569.19 | **4,029.14** | 1,399.54 | 948.75 | 0.886× / 2.55× / 3.76× |
| 29.3K cold TTFT, ms | 7,895.24 | **7,188.70** | 20,980.17 | 32,190.36 | 0.911× / 2.66× / 4.08× |
| 29.3K cold prefill, tok/s | 3,720.34 | **4,086.00** | 1,400.04 | 912.48 | 0.911× / 2.66× / 4.08× |
| 127.5K cold TTFT, ms | 37,558.98 | **35,002.43** | 126,614.49 | 159,703.61 | 0.932× / 3.37× / 4.25× |
| 127.5K cold prefill, tok/s | 3,395.03 | **3,643.00** | 1,007.10 | 798.44 | 0.932× / 3.37× / 4.25× |
| 29.3K exact repeat TTFT, ms | 3.13 | 3.10 | **2.10** | 4.31 | 0.988× / 0.67× / 1.37× |
| 127.5K exact repeat TTFT, ms | 5.89 | **1.56** | 2.87 | 3.67 | 0.26× / 0.49× / 0.62× |
| 7.5K changed question TTFT, ms | 52.51 | **46.45** | 372.02 | 368.14 | 0.885× / 7.08× / 7.01× |
| 29.3K changed question TTFT, ms | 50.39 | **48.47** | 164.14 | 325.58 | 0.962× / 3.26× / 6.46× |
| 127.5K changed question TTFT, ms | 65.28 | **56.75** | 202.00 | 325.30 | 0.869× / 3.09× / 4.98× |
| 29.3K follow-up TTFT, ms | 62.24 | **55.49** | 70.41 | 167.71 | 0.892× / 1.131× / 2.69× |
| Outputs matching Zero-CUDA | — | 32/80 | 2/80 | 2/80 | — |

<!-- /round8-m5 -->

## Core Optimizations over Basalt

1. **Shared 1M KV pool**
   The 64 slots share `1,077,248` tokens of physical INT8 KV storage in 64-token pages. Idle slots retain just two pages each, so one request can use the full context window.
2. **Prefix caching for document Q&A**
   The engine checkpoints GDN state and copy-on-write QSA pages before a question or at a turn boundary. Exact repeats reuse the final hidden vector or the full target’s saved greedy result.
3. **Tensor Core prefill**
   The GPU packs HC8 into FP16 tiles and caches INT8 attention projections for prefill above 256 rows. Verification and shorter slices retain Q6_K. From 512 rows, BF16 residuals and expert outputs reduce memory traffic. Quantization changes rounding. Use `--scalar-order` for the original one-row reductions.
4. **MTP steering and target verification**
   Single-stream Hybrid blends native MTP and DFlash2 root scores at 3 to 1, then scores transitions across 32 candidates per position. The neural tree has a 12-row budget. Edits and suffix matches can propose up to 63 tokens. The verifier retains Q6_K projections, two-term NVFP4 activations and the full 248,320-row Q8_0 head.

## Serving features

- Open `/` for streaming chat, Answer Now, request inspection, live logs and cost totals. View the API at `/docs`, `/redoc` or `/openapi.json`. Scrape `/metrics?format=prometheus` for metrics.
- Chat, Responses, Messages and KoboldCpp share extended sampling and support inline documents. Constrained output supports a JSON Schema subset, GBNF and strict tool arguments. Enable the on-demand vision tower with `--vision dynamic` and reuse image embeddings with `--media-cache`.
- Register multiple models and switch on demand with one resident model on N1X. Use `--lazy`, idle sleep or unload, an independent tokenizer, or GPU-free protocol replay with `--mock-engine --script`.
- See [single-device and built-in provider limits](docs/round6.md) and [standalone MTP measurements](docs/round5-mtp.md). Optional `--kv nvfp4` uses lossy KV compression.

## Quickstart (Dual-Backend: Zero-CUDA Direct & CUDA Mode)

A single shared C++20 / `sm_121a` codebase compiles cleanly into both backends behind `include/sf_gpu.hpp`, with side-by-side build and binary directories that never overwrite each other:
- **`BACKEND=direct` (default, Zero-CUDA Direct-Blackwell)**: outputs to `build/direct` and `bin/superfast`, driving `sm_121a` directly via OpenRM/UVM, GPFIFO, QMD v5.0 and user-mode MMIO doorbells with zero `libcudart` or `libcuda.so.1` dependency (requires ARM64 Linux, GB10B and OpenRM `620.85.02`).
- **`BACKEND=cuda` (standard CUDA Graph mode)**: outputs to `build/cuda-ref` and `bin/cuda-ref/superfast`, linking `libcudart_static` and `libcuda.so.1`.

Put the model pack in `../models/Qwen4-35B-A3B-Uncensored-Basalt/` or set `SF_MODEL`. Tokenizer tests use the Basalt fixtures under `SF_BASALT_ROOT` (default `../basalt`) and Python’s `regex` package. [Runtime architecture](docs/direct-blackwell.md) · [Round 3 tables](docs/round3.md)

```bash
# 1a. Build and audit the default Zero-CUDA Direct backend (outputs ./bin/superfast)
source scripts/env_cuda.sh && make -j8 all && make audit

# 1b. Build and audit the CUDA backend side-by-side (outputs ./bin/cuda-ref/superfast)
source scripts/env_cuda.sh && make -j8 BACKEND=cuda all && make BACKEND=cuda audit

# 2. Run the full test and 1M KV verification suite (requires exclusive GPU)
./scripts/gpu_guard.sh check && SF_TEST_1M=1 make -j8 check && make check-direct
# Or for the CUDA backend: ./scripts/gpu_guard.sh check && SF_TEST_1M=1 make -j8 BACKEND=cuda check

# 3. Serve (use ./bin/superfast for Zero-CUDA Direct, or ./bin/cuda-ref/superfast for CUDA mode)
./scripts/gpu_guard.sh check && ./bin/superfast serve --model "$SF_MODEL" \
    --alias qwen4-35b-a3b --host 127.0.0.1 --port 8000 --kv int8 \
    --max-context 1048576 --kv-pool-tokens 1048576 --max-running 64 \
    --drafter hybrid --spec 12 --spec-chain 63 --no-two-block-df \
    --vram-reserve-mib 24576 --fit-max-tokens
```

- **Endpoints** include `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/tokenize`, `/detokenize`, `/health` and `/metrics`.
- **Tools and agents** can use `qwen4-35b-a3b` through Anthropic Messages (Claude Code) or OpenAI Chat and Responses (Orca and Codex). Clients execute tools and send the results back.

## Reproduce benchmarks

Build both executables, keep the GPU exclusive and run these commands from the project root. The harness starts each server on loopback, checks its library mappings and stops it before the next run. For `M5_REF`, use a local copy of [superfast at a7a6226](https://github.com/doge-rgb/superfast/tree/a7a6226) with `bench/paired_m5.py` and the two golden JSON files named in [the runner](bench/round3_m5.py). Output must be a fresh directory. The paired report uses the archived Basalt JSON and does not launch Basalt.

```bash
source scripts/env_cuda.sh
make -j8 all && make audit
out="build/round8-$(date +%Y%m%d-%H%M%S)"
python3 -B bench/round8_run.py --reference "$M5_REF" --out "$out"
python3 -B bench/round8_report.py --out "$out"
```

For the interleaved comparison, add `--r7 "$R7_BIN"` to the runner command. Supply the archived R7 `superfast` alongside its `superfast-bench` sibling. The runner checks both SHA-256 digests. See [per-workload results and limits](docs/round8.md).

The [tool checks](bench/results/round8/tools-direct.json) cover 11 HTTP cases and two fixed-file read round trips via Messages and Responses. The latter cover the protocol without invoking agent CLIs. The [historical CLI run](bench/results/live_agent_tools.json) is separate.

To validate the published tables offline, run `python3 -B bench/round8_report.py`. The [older 151-request comparison](bench/results/paired_1m/), [M5 archive](bench/results/m5_horizontal/) and [greedy parity test](bench/results/paired_1m/parity.json) remain available.
