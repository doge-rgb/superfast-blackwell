# superfast-blackwell

**English** | [简体中文](README.zh-CN.md)

[Basalt](https://github.com/jesdga95/basalt) is the fastest open-source framework for local LLM inference we’ve tested on NVIDIA Blackwell. **superfast-blackwell** defaults to **Zero-CUDA Direct-Blackwell**, driving `sm_121a` through OpenRM/UVM, GPFIFO, QMD v5.0 and a user-mode MMIO doorbell without `libcudart` or `libcuda.so.1`. It supports Qwen4-35B-A3B NVFP4, DFlash2 and a native **1M-token (1,048,576) context**, and covers [all 28 OpenAPI paths and 79 server flag names](bench/results/round11/compatibility.json) from Basalt 0.10.0.

RTX Spark N1X, 1M context, 64 slots, INT8 KV, Hybrid `--spec 12 --spec-chain 63`. Direct uses the Round 11 build (double-buffered 4-warp swizzled BF16 router at 3 CTAs/SM with width-adaptive shared-expert L2 prefetch, `M=32..64` warp-coalesced `gdn_roots_stripe_kernel<true>` at 8 CTAs/SM, 100% Direct MoE PDL linearization + GateUp EarlyTransfer / Max8, PLE BF16 pre-swizzle single-pack, GDN narrow conv + pre-wait state load, and double-buffered DFlash2/QSA KV + dense-fast QSA graphs). CUDA Graph and Basalt use archived runs of the same requests on this machine. The geomean covers eight first requests. Concurrent throughput uses total tokens divided by batch wall time. [137 requests](bench/results/round11/ab-direct.json) · [Tool calls](bench/results/round11/tools-direct.json) · [Methods and roofline](docs/round11.md)

<!-- round11-paired -->

| Workload | Zero-CUDA Direct | CUDA Graph | Basalt 0.10.0 | Speedup vs CUDA / Basalt |
| --- | ---: | ---: | ---: | ---: |
| Startup to ready, s | **2.01** | 2.12 | 23.96 | 1.052× / 11.91× |
| Peak memory, GiB | 57.21 | **56.99** | 67.33 | 0.996× / 1.18× |
| Cold C1 geomean E2E, tok/s | **210.54** | 177.36 | 121.80 | 1.19× / 1.73× |
| Story · first E2E, tok/s | **100.61** | 82.45 | 64.16 | 1.22× / 1.57× |
| Story · first TTFT, ms | 64.61 | **63.58** | 211.10 | 0.984× / 3.27× |
| Story · cached repeat E2E, tok/s | **102.62** | 84.33 | 69.25 | 1.22× / 1.48× |
| Story · cached repeat TTFT, ms | 1.96 | **1.49** | 76.06 | 0.76× / 38.87× |
| Short chat E2E, tok/s | **124.48** | 103.60 | 83.03 | 1.20× / 1.50× |
| Short chat TTFT, ms | **73.42** | 75.17 | 269.64 | 1.024× / 3.67× |
| Code Rename · first E2E, tok/s | **624.03** | 500.32 | 214.83 | 1.25× / 2.90× |
| Code Rename · first TTFT, ms | **252.46** | 253.55 | 477.67 | 1.004× / 1.89× |
| Code Rename · cached repeat E2E, tok/s | **843.82** | 578.86 | 251.33 | 1.46× / 3.36× |
| Code Rename · cached repeat TTFT, ms | 2.66 | **2.11** | 62.78 | 0.79× / 23.63× |
| Refactor E2E, tok/s | **567.73** | 483.52 | 209.79 | 1.17× / 2.71× |
| Python E2E, tok/s | **160.89** | 125.00 | 94.84 | 1.29× / 1.70× |
| Long code E2E, tok/s | **163.48** | 139.58 | 111.06 | 1.17× / 1.47× |
| JSON / SQL E2E, tok/s | **156.61** | 135.91 | 104.17 | 1.15× / 1.50× |
| Reasoning E2E, tok/s | **211.23** | 199.87 | 183.81 | 1.057× / 1.149× |
| C=1 E2E, tok/s | **116.73** | 102.86 | 70.59 | 1.135× / 1.65× |
| C=2 E2E, tok/s | **151.32** | 132.35 | 93.59 | 1.143× / 1.62× |
| C=4 E2E, tok/s | **206.88** | 174.40 | 124.79 | 1.19× / 1.66× |
| C=8 E2E, tok/s | **244.07** | 212.87 | 148.81 | 1.147× / 1.64× |
| C=16 E2E, tok/s | **333.22** | 283.18 | 173.22 | 1.18× / 1.92× |
| C=32 E2E, tok/s | **432.64** | 381.25 | 195.91 | 1.135× / 2.21× |
| C=64 E2E, tok/s | **537.76** | 458.49 | 217.19 | 1.17× / 2.48× |
| Accuracy | 5/5 | 5/5 | 5/5 | — |
| Agent tool calls | 13/13 | — | — | — |
| Outputs matching Direct | — | 137/137, 137/137 | 3/137 | — |

<!-- /round11-paired -->

## Cross-Device Comparison vs Apple M5 Max (128 GiB)

We reran [portable](bench/results/round11/m5/direct-portable.json), [C=16](bench/results/round11/m5/direct-c16.json) and [long128](bench/results/round11/m5/direct-long128.json) on **Zero-CUDA Direct** using the exact `paired_m5.py` client and `m5-1227-1448` prompt suite from `superfast` (`feat/m5-max-128g-bf16-ll12`, 28 batches / 80 matched requests), alongside the archived CUDA build (`8d73939`) and Apple M5 Max (40-core GPU · 128 GiB) `MLX-8bit` and `Full BF16 LL12` baselines. [Detailed four-table report](bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md)

<!-- round11-m5 -->

| Workload | N1X Zero-CUDA | N1X CUDA 8d73939 | M5 MLX-8bit | M5 BF16 LL12 | Zero-CUDA Speedup (CUDA / 8-bit / BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Startup to ready (portable), s | 1.88 | **1.63** | 1.65 | 4.45 | 0.871× / 0.877× / 2.37× |
| Peak process RSS (portable), GiB | 57.50 | **57.04** | 59.71 | 65.83 | 0.992× / 1.038× / 1.145× |
| llm/C1 E2E, tok/s | 159.31 | **160.23** | 133.70 | 54.00 | 0.994× / 1.19× / 2.95× |
| llm/C1 TTFT, ms | 63.95 | **56.84** | 68.58 | 186.93 | 0.889× / 1.072× / 2.92× |
| sf/C1 E2E, tok/s | 115.84 | 113.82 | **131.42** | 53.72 | 1.018× / 0.881× / 2.16× |
| sf/C1 TTFT, ms | 74.16 | **66.25** | 101.00 | 262.43 | 0.893× / 1.36× / 3.54× |
| Story · first TTFT, ms | 60.07 | **57.62** | 69.85 | 95.63 | 0.959× / 1.16× / 1.59× |
| Story ×3 E2E, tok/s | 101.80 | 101.06 | **125.79** | 47.82 | 1.007× / 0.81× / 2.13× |
| Story ×3 TTFT, ms | 3.79 | 2.70 | **2.07** | 4.65 | 0.71× / 0.55× / 1.23× |
| Code Rename · first E2E, tok/s | **631.79** | 582.41 | 248.63 | 153.34 | 1.085× / 2.54× / 4.12× |
| Code Rename · first TTFT, ms | 244.75 | **233.74** | 556.26 | 1,263.46 | 0.955× / 2.27× / 5.16× |
| Code Rename · cached repeat E2E, tok/s | **839.69** | 756.04 | 314.14 | 210.25 | 1.111× / 2.67× / 3.99× |
| Code Rename · cached repeat TTFT, ms | 3.04 | 2.50 | **2.28** | 4.26 | 0.82× / 0.75× / 1.40× |
| llm/C2 E2E, tok/s | 193.53 | **208.70** | 175.35 | 65.16 | 0.927× / 1.104× / 2.97× |
| llm/C2 TTFT, ms | **36.16** | 73.08 | 42.26 | 106.21 | 2.02× / 1.17× / 2.94× |
| llm/C4 E2E, tok/s | 284.92 | **292.62** | 220.68 | 86.59 | 0.974× / 1.29× / 3.29× |
| llm/C4 TTFT, ms | 44.25 | 71.13 | **42.68** | 110.41 | 1.61× / 0.965× / 2.50× |
| llm/C8 E2E, tok/s | 269.23 | **287.93** | 260.67 | 107.42 | 0.935× / 1.033× / 2.51× |
| llm/C8 TTFT, ms | 83.24 | 79.55 | **75.62** | 126.29 | 0.956× / 0.908× / 1.52× |
| llm/C16 E2E, tok/s | 366.13 | **431.66** | 342.85 | 130.38 | 0.85× / 1.068× / 2.81× |
| llm/C16 TTFT, ms | **191.20** | 315.88 | 568.83 | 758.82 | 1.65× / 2.98× / 3.97× |
| sf/C2 E2E, tok/s | 148.47 | **157.60** | 144.93 | 57.19 | 0.942× / 1.024× / 2.60× |
| sf/C2 TTFT, ms | 33.15 | **31.41** | 45.82 | 111.45 | 0.948× / 1.38× / 3.36× |
| sf/C4 E2E, tok/s | 213.45 | **218.12** | 210.19 | 88.09 | 0.979× / 1.016× / 2.42× |
| sf/C4 TTFT, ms | **48.81** | 80.51 | 50.91 | 129.47 | 1.65× / 1.043× / 2.65× |
| sf/C8 E2E, tok/s | 246.82 | **287.87** | 233.05 | 102.12 | 0.857× / 1.059× / 2.42× |
| sf/C8 TTFT, ms | 143.43 | **88.72** | 114.11 | 275.25 | 0.62× / 0.80× / 1.92× |
| sf/C16 E2E, tok/s | 328.75 | **394.39** | 303.04 | 115.77 | 0.83× / 1.085× / 2.84× |
| sf/C16 TTFT, ms | 408.72 | **386.52** | 668.92 | 1,621.33 | 0.946× / 1.64× / 3.97× |
| 7.5K cold TTFT, ms | 2,085.81 | **1,880.05** | 5,412.49 | 7,984.18 | 0.901× / 2.59× / 3.83× |
| 7.5K cold prefill, tok/s | 3,631.69 | **4,029.14** | 1,399.54 | 948.75 | 0.901× / 2.59× / 3.83× |
| 29.3K cold TTFT, ms | 7,775.29 | **7,188.70** | 20,980.17 | 32,190.36 | 0.925× / 2.70× / 4.14× |
| 29.3K cold prefill, tok/s | 3,777.74 | **4,086.00** | 1,400.04 | 912.48 | 0.925× / 2.70× / 4.14× |
| 127.5K cold TTFT, ms | 37,610.89 | **35,002.43** | 126,614.49 | 159,703.61 | 0.931× / 3.37× / 4.25× |
| 127.5K cold prefill, tok/s | 3,390.35 | **3,643.00** | 1,007.10 | 798.44 | 0.931× / 3.37× / 4.25× |
| 29.3K exact repeat TTFT, ms | 2.66 | 3.10 | **2.10** | 4.31 | 1.17× / 0.79× / 1.62× |
| 127.5K exact repeat TTFT, ms | 5.74 | **1.56** | 2.87 | 3.67 | 0.27× / 0.50× / 0.64× |
| 7.5K changed question TTFT, ms | 52.28 | **46.45** | 372.02 | 368.14 | 0.889× / 7.12× / 7.04× |
| 29.3K changed question TTFT, ms | 50.91 | **48.47** | 164.14 | 325.58 | 0.952× / 3.22× / 6.39× |
| 127.5K changed question TTFT, ms | 65.94 | **56.75** | 202.00 | 325.30 | 0.861× / 3.06× / 4.93× |
| 29.3K follow-up TTFT, ms | 56.39 | **55.49** | 70.41 | 167.71 | 0.984× / 1.25× / 2.97× |
| Outputs matching Zero-CUDA | — | 32/80 | 2/80 | 2/80 | — |

<!-- /round11-m5 -->

## Physical Roofline Analysis (Hardware Ceiling vs Achieved & Bottlenecks)

Single-stream decode (`C=1`) is strictly bound by **GB10B 256-bit LPDDR5X unified memory bandwidth** (**`250 GB/s`** sustained measured, **`273 GB/s`** pin theoretical peak). Accounting for exact cold per-step traffic on Qwen4-35B-A3B NVFP4 + DFlash2 (`2,389–2,456 MB/step` non-routed baseline covering `1,049 MB` dense/attention projections, 3-pass HC8, shared experts, Layer-1 PLE, `60 MiB` GDN state and draft/commit ≈ `9.56–9.82 ms`, plus `70.78 MB` = `0.283 ms` across 40 layers for each additional unique routed expert activated per layer), Round 11 Zero-CUDA Direct compares to the hardware floor as follows (full derivations and 13 ablated candidates in [docs/round11.md](docs/round11.md)):

| Regime / Traffic | Physical Floor (`250 GB/s` sustained / `273 GB/s` peak) | Measured (Round 11 Direct) | Bandwidth Utilization (sustained / peak) |
| :--- | ---: | ---: | ---: |
| Non-routed baseline (`2.39–2.46 GB/step`) | `9.56–9.82 ms` / `8.75–9.00 ms` | Pre-swizzled routers + fused packing + 100% PDL | — |
| `M=8` (`U ≈ 24–28` unique experts/layer, `4.1–4.4 GB/step`) | **`16.4–17.6 ms/step`** / `15.0–16.1 ms/step` | `Story` / `sf/story` **`18.3–18.6 ms/step`** | **`~89%–96%`** / `~81%–88%` |
| `M=12` (`U ≈ 34` unique experts/layer, `4.8–4.9 GB/step`) | **`19.2–19.6 ms/step`** / `17.6–17.9 ms/step` | `Python` / `Long code` **`20.7–21.5 ms`**; `Reasoning` **`23.3 ms`** | **`~84%–93%`** / `~77%–85%` |
| Wide batch `C=32..64` (`60 MiB/slot` GDN state + experts) | Bounded by `3.84 GiB` GDN state R/W + routed experts | `C=32` **`432.64`** (`70.8 ms/step`); `C=64` **`537.76 tok/s`** (`113.2 ms/step`) | 8-CTA/SM coalesced GDN (`-6.2%` GDN time at `M=64`) |
| Single-stream E2E (`accepted_toks ÷ step_ms`) | Open-ended lossless cannot reach `500 tok/s` (needs `M≈20` @ `≥95%` accept) | Cold C1 geomean **`210.54`**; open-ended **`100.6–211.2`**; code edits **`568–844 tok/s`** | Entropy-limited on prose; edits exceed `500` |

**Why the remaining `~4%–11%` (`~1.0–2.2 ms/step`) is uncaptured, and why open-ended `C=1` cannot hit `500 tok/s`:**

1. **LPDDR5X Bandwidth Wall (hard step-time floor)**: Every verify step must stream `4.1–4.9 GB` of weights and recurrent state over a 256-bit bus, imposing a hard `16.4–19.6 ms/step` floor at `250 GB/s` (and `15.0–17.9 ms/step` even at an idealized zero-overhead `273 GB/s` pin ceiling).
2. **Remaining `~1.0–2.2 ms/step` Microarchitectural & Control Tail**:
   - **40-layer serial tail bubbles**: Direct `M=8` MoE PDL latching is already `858/858 (100%)` and BF16 routers now run at `3 CTAs/SM`, yet tiny per-layer drain and dependency edges still accumulate across 40 serial layers.
   - **Sparse MoE DRAM row misses & L2 contention**: Irregular expert routing causes scattered row activations and L2 pressure — Round 10 and Round 11 ablations confirmed that over-prefetching `shexp_down` at `M≥8`, folding Q6/Draft components, or enabling `MoE Down EarlyTransfer` at `M=12` evicts working sets or increases register pressure and regresses throughput.
   - **Fixed non-weight overhead**: `60 MiB` GDN state read/write, DFlash2 draft forward + tree scoring, commit/KV updates, and GPFIFO/MMIO doorbell round-trips.
3. **Lossless Speculative Acceptance Ceiling (open-ended `tok/s` limit)**: Under exact 0-drift verification (`137/137` token-identical), `tok/s = E[τ] ÷ step_time`. Open-ended tasks are bounded by target entropy at `1.92` (`Story`) to `5.05 tok/step` (`Reasoning`); widening the tree `M` activates more unique experts and inflates `step_time`. Only high-predictability code edits (`55.9–59.6 tok/step`) break past `568–844 tok/s`.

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
out="build/round11-$(date +%Y%m%d-%H%M%S)"
python3 -B bench/round11_run.py --reference "$M5_REF" --out "$out"
python3 -B bench/round11_report.py --out "$out"
```

For the interleaved comparison, add `--r10 "$R10_BIN"` to the runner command. Supply the archived R10 `superfast` alongside its `superfast-bench` sibling. The runner checks both SHA-256 digests. See [per-workload results and roofline](docs/round11.md).

The [tool checks](bench/results/round11/tools-direct.json) cover 11 HTTP cases and two fixed-file read round trips via Messages and Responses. The latter cover the protocol without invoking agent CLIs. The [historical CLI run](bench/results/live_agent_tools.json) is separate.

To validate the published tables offline, run `python3 -B bench/round11_report.py`. The [Round 10 report](docs/round10.md), [Round 9 report](docs/round9.md), [Round 8 report](docs/round8.md), [older 151-request comparison](bench/results/paired_1m/), [M5 archive](bench/results/m5_horizontal/) and [greedy parity test](bench/results/paired_1m/parity.json) remain available.
