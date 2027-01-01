# superfast-blackwell

**English** | [简体中文](README.zh-CN.md)

[Basalt](https://github.com/jesdga95/basalt) is the fastest open-source framework for local LLM inference we’ve tested on NVIDIA Blackwell. **superfast-blackwell** defaults to **Zero-CUDA Direct-Blackwell**, driving `sm_121a` through OpenRM/UVM, GPFIFO, QMD v5.0 and a user-mode MMIO doorbell without `libcudart` or `libcuda.so.1`. It supports Qwen4-35B-A3B NVFP4, DFlash2 and a native **1M-token (1,048,576) context**, and covers [all 28 OpenAPI paths and 79 server flag names](bench/results/round9/compatibility.json) from Basalt 0.10.0.

RTX Spark N1X, 1M context, 64 slots, INT8 KV, Hybrid `--spec 12 --spec-chain 63`. Direct uses the Round 9 build (coalesced GDN verify + fused Q6 slabs, MTP commit/root fusion + INT8 KV ring, QMD slab sub-allocation + `Commit -> Draft` PDL merge, narrow HC fused Q8 output and 3-gram logit recycling). CUDA Graph and Basalt use archived runs of the same requests on this machine. The geomean covers eight first requests. Concurrent throughput uses total tokens divided by batch wall time. [137 requests](bench/results/round9/ab-direct.json) · [Tool calls](bench/results/round9/tools-direct.json) · [Methods and roofline](docs/round9.md)

<!-- round9-paired -->

| Workload | Zero-CUDA Direct | CUDA Graph | Basalt 0.10.0 | Speedup vs CUDA / Basalt |
| --- | ---: | ---: | ---: | ---: |
| Startup to ready, s | **1.87** | 2.12 | 23.96 | 1.132× / 12.82× |
| Peak memory, GiB | 57.13 | **56.99** | 67.33 | 0.998× / 1.18× |
| Cold C1 geomean E2E, tok/s | **201.26** | 177.36 | 121.80 | 1.135× / 1.65× |
| Story · first E2E, tok/s | **93.70** | 82.45 | 64.16 | 1.137× / 1.46× |
| Story · first TTFT, ms | 65.26 | **63.58** | 211.10 | 0.974× / 3.23× |
| Story · cached repeat E2E, tok/s | **94.63** | 84.33 | 69.25 | 1.122× / 1.37× |
| Story · cached repeat TTFT, ms | 1.66 | **1.49** | 76.06 | 0.900× / 45.81× |
| Short chat E2E, tok/s | **120.07** | 103.60 | 83.03 | 1.16× / 1.45× |
| Short chat TTFT, ms | 79.05 | **75.17** | 269.64 | 0.951× / 3.41× |
| Code Rename · first E2E, tok/s | **651.31** | 500.32 | 214.83 | 1.30× / 3.03× |
| Code Rename · first TTFT, ms | **221.79** | 253.55 | 477.67 | 1.143× / 2.15× |
| Code Rename · cached repeat E2E, tok/s | **884.19** | 578.86 | 251.33 | 1.53× / 3.52× |
| Code Rename · cached repeat TTFT, ms | 3.34 | **2.11** | 62.78 | 0.63× / 18.78× |
| Refactor E2E, tok/s | **583.35** | 483.52 | 209.79 | 1.21× / 2.78× |
| Python E2E, tok/s | **145.16** | 125.00 | 94.84 | 1.16× / 1.53× |
| Long code E2E, tok/s | **148.70** | 139.58 | 111.06 | 1.065× / 1.34× |
| JSON / SQL E2E, tok/s | **145.26** | 135.91 | 104.17 | 1.069× / 1.39× |
| Reasoning E2E, tok/s | **200.86** | 199.87 | 183.81 | 1.005× / 1.093× |
| C=1 E2E, tok/s | **104.27** | 102.86 | 70.59 | 1.014× / 1.48× |
| C=2 E2E, tok/s | **138.02** | 132.35 | 93.59 | 1.043× / 1.47× |
| C=4 E2E, tok/s | **192.00** | 174.40 | 124.79 | 1.101× / 1.54× |
| C=8 E2E, tok/s | **230.48** | 212.87 | 148.81 | 1.083× / 1.55× |
| C=16 E2E, tok/s | **317.56** | 283.18 | 173.22 | 1.121× / 1.83× |
| C=32 E2E, tok/s | **418.33** | 381.25 | 195.91 | 1.097× / 2.14× |
| C=64 E2E, tok/s | **505.21** | 458.49 | 217.19 | 1.102× / 2.33× |
| Accuracy | 5/5 | 5/5 | 5/5 | — |
| Agent tool calls | 13/13 | — | — | — |
| Outputs matching Direct | — | 137/137, 137/137 | 3/137 | — |

<!-- /round9-paired -->

## Cross-Device Comparison vs Apple M5 Max (128 GiB)

We reran [portable](bench/results/round9/m5/direct-portable.json), [C=16](bench/results/round9/m5/direct-c16.json) and [long128](bench/results/round9/m5/direct-long128.json) on **Zero-CUDA Direct** using the exact `paired_m5.py` client and `m5-1227-1448` prompt suite from `superfast` (`feat/m5-max-128g-bf16-ll12`, 28 batches / 80 matched requests), alongside the archived CUDA build (`8d73939`) and Apple M5 Max (40-core GPU · 128 GiB) `MLX-8bit` and `Full BF16 LL12` baselines. [Detailed four-table report](bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md)

<!-- round9-m5 -->

| Workload | N1X Zero-CUDA | N1X CUDA 8d73939 | M5 MLX-8bit | M5 BF16 LL12 | Zero-CUDA Speedup (CUDA / 8-bit / BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Startup to ready (portable), s | 2.01 | **1.63** | 1.65 | 4.45 | 0.81× / 0.82× / 2.21× |
| Peak process RSS (portable), GiB | 57.29 | **57.04** | 59.71 | 65.83 | 0.996× / 1.042× / 1.149× |
| llm/C1 E2E, tok/s | 145.00 | **160.23** | 133.70 | 54.00 | 0.905× / 1.085× / 2.69× |
| llm/C1 TTFT, ms | 66.71 | **56.84** | 68.58 | 186.93 | 0.852× / 1.028× / 2.80× |
| sf/C1 E2E, tok/s | 106.12 | 113.82 | **131.42** | 53.72 | 0.932× / 0.81× / 1.98× |
| sf/C1 TTFT, ms | 77.85 | **66.25** | 101.00 | 262.43 | 0.851× / 1.30× / 3.37× |
| Story · first TTFT, ms | 63.52 | **57.62** | 69.85 | 95.63 | 0.907× / 1.100× / 1.51× |
| Story ×3 E2E, tok/s | 94.29 | 101.06 | **125.79** | 47.82 | 0.933× / 0.75× / 1.97× |
| Story ×3 TTFT, ms | 2.47 | 2.70 | **2.07** | 4.65 | 1.096× / 0.84× / 1.88× |
| Code Rename · first E2E, tok/s | **614.29** | 582.41 | 248.63 | 153.34 | 1.055× / 2.47× / 4.01× |
| Code Rename · first TTFT, ms | 243.85 | **233.74** | 556.26 | 1,263.46 | 0.959× / 2.28× / 5.18× |
| Code Rename · cached repeat E2E, tok/s | **821.61** | 756.04 | 314.14 | 210.25 | 1.087× / 2.62× / 3.91× |
| Code Rename · cached repeat TTFT, ms | 3.82 | 2.50 | **2.28** | 4.26 | 0.66× / 0.60× / 1.117× |
| llm/C2 E2E, tok/s | 180.22 | **208.70** | 175.35 | 65.16 | 0.864× / 1.028× / 2.77× |
| llm/C2 TTFT, ms | **37.65** | 73.08 | 42.26 | 106.21 | 1.94× / 1.122× / 2.82× |
| llm/C4 E2E, tok/s | 265.83 | **292.62** | 220.68 | 86.59 | 0.908× / 1.20× / 3.07× |
| llm/C4 TTFT, ms | 43.01 | 71.13 | **42.68** | 110.41 | 1.65× / 0.992× / 2.57× |
| llm/C8 E2E, tok/s | 251.22 | **287.93** | 260.67 | 107.42 | 0.873× / 0.964× / 2.34× |
| llm/C8 TTFT, ms | 80.89 | 79.55 | **75.62** | 126.29 | 0.983× / 0.935× / 1.56× |
| llm/C16 E2E, tok/s | 346.80 | **431.66** | 342.85 | 130.38 | 0.80× / 1.012× / 2.66× |
| llm/C16 TTFT, ms | 356.42 | **315.88** | 568.83 | 758.82 | 0.886× / 1.60× / 2.13× |
| sf/C2 E2E, tok/s | 136.27 | **157.60** | 144.93 | 57.19 | 0.865× / 0.940× / 2.38× |
| sf/C2 TTFT, ms | 34.92 | **31.41** | 45.82 | 111.45 | 0.899× / 1.31× / 3.19× |
| sf/C4 E2E, tok/s | 196.64 | **218.12** | 210.19 | 88.09 | 0.902× / 0.936× / 2.23× |
| sf/C4 TTFT, ms | 92.05 | 80.51 | **50.91** | 129.47 | 0.875× / 0.55× / 1.41× |
| sf/C8 E2E, tok/s | 230.42 | **287.87** | 233.05 | 102.12 | 0.80× / 0.989× / 2.26× |
| sf/C8 TTFT, ms | 120.61 | **88.72** | 114.11 | 275.25 | 0.74× / 0.946× / 2.28× |
| sf/C16 E2E, tok/s | 311.75 | **394.39** | 303.04 | 115.77 | 0.79× / 1.029× / 2.69× |
| sf/C16 TTFT, ms | 450.36 | **386.52** | 668.92 | 1,621.33 | 0.858× / 1.49× / 3.60× |
| 7.5K cold TTFT, ms | 2,161.84 | **1,880.05** | 5,412.49 | 7,984.18 | 0.870× / 2.50× / 3.69× |
| 7.5K cold prefill, tok/s | 3,503.96 | **4,029.14** | 1,399.54 | 948.75 | 0.870× / 2.50× / 3.69× |
| 29.3K cold TTFT, ms | 7,905.95 | **7,188.70** | 20,980.17 | 32,190.36 | 0.909× / 2.65× / 4.07× |
| 29.3K cold prefill, tok/s | 3,715.30 | **4,086.00** | 1,400.04 | 912.48 | 0.909× / 2.65× / 4.07× |
| 127.5K cold TTFT, ms | 38,549.33 | **35,002.43** | 126,614.49 | 159,703.61 | 0.908× / 3.28× / 4.14× |
| 127.5K cold prefill, tok/s | 3,307.81 | **3,643.00** | 1,007.10 | 798.44 | 0.908× / 3.28× / 4.14× |
| 29.3K exact repeat TTFT, ms | 3.54 | 3.10 | **2.10** | 4.31 | 0.876× / 0.59× / 1.22× |
| 127.5K exact repeat TTFT, ms | 5.50 | **1.56** | 2.87 | 3.67 | 0.28× / 0.52× / 0.67× |
| 7.5K changed question TTFT, ms | 54.65 | **46.45** | 372.02 | 368.14 | 0.85× / 6.81× / 6.74× |
| 29.3K changed question TTFT, ms | 52.62 | **48.47** | 164.14 | 325.58 | 0.921× / 3.12× / 6.19× |
| 127.5K changed question TTFT, ms | 65.19 | **56.75** | 202.00 | 325.30 | 0.871× / 3.10× / 4.99× |
| 29.3K follow-up TTFT, ms | 64.68 | **55.49** | 70.41 | 167.71 | 0.858× / 1.089× / 2.59× |
| Outputs matching Zero-CUDA | — | 32/80 | 2/80 | 2/80 | — |

<!-- /round9-m5 -->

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
out="build/round9-$(date +%Y%m%d-%H%M%S)"
python3 -B bench/round9_run.py --reference "$M5_REF" --out "$out"
python3 -B bench/round9_report.py --out "$out"
```

For the interleaved comparison, add `--r8 "$R8_BIN"` to the runner command. Supply the archived R8 `superfast` alongside its `superfast-bench` sibling. The runner checks both SHA-256 digests. See [per-workload results and roofline](docs/round9.md).

The [tool checks](bench/results/round9/tools-direct.json) cover 11 HTTP cases and two fixed-file read round trips via Messages and Responses. The latter cover the protocol without invoking agent CLIs. The [historical CLI run](bench/results/live_agent_tools.json) is separate.

To validate the published tables offline, run `python3 -B bench/round9_report.py`. The [Round 8 report](docs/round8.md), [older 151-request comparison](bench/results/paired_1m/), [M5 archive](bench/results/m5_horizontal/) and [greedy parity test](bench/results/paired_1m/parity.json) remain available.
