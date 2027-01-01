# superfast-blackwell

**English** | [简体中文](README.zh-CN.md)

[Basalt](https://github.com/jesdga95/basalt) is the fastest open-source framework for local LLM inference we’ve tested on NVIDIA Blackwell. **superfast-blackwell** defaults to **Zero-CUDA Direct-Blackwell**, driving `sm_121a` through OpenRM/UVM, GPFIFO, QMD v5.0 and a user-mode MMIO doorbell without `libcudart` or `libcuda.so.1`. It supports Qwen4-35B-A3B NVFP4, DFlash2 and a native **1M-token (1,048,576) context**, and covers [all 28 OpenAPI paths and 79 server flag names](bench/results/round10/compatibility.json) from Basalt 0.10.0.

RTX Spark N1X, 1M context, 64 slots, INT8 KV, Hybrid `--spec 12 --spec-chain 63`. Direct uses the Round 10 build (100% Direct MoE PDL linearization + GateUp EarlyTransfer / Max8 specialization, `M=9..16` router-fused Q6 staging, HC8 triple fix + `cp.async`, PLE BF16 pre-swizzle single-pack, GDN narrow conv + pre-wait state load, double-buffered DFlash2/QSA KV + dense-fast QSA graphs, and `dense_i8` early `PREEXIT`). CUDA Graph and Basalt use archived runs of the same requests on this machine. The geomean covers eight first requests. Concurrent throughput uses total tokens divided by batch wall time. [137 requests](bench/results/round10/ab-direct.json) · [Tool calls](bench/results/round10/tools-direct.json) · [Methods and roofline](docs/round10.md)

<!-- round10-paired -->

| Workload | Zero-CUDA Direct | CUDA Graph | Basalt 0.10.0 | Speedup vs CUDA / Basalt |
| --- | ---: | ---: | ---: | ---: |
| Startup to ready, s | 2.13 | **2.12** | 23.96 | 0.995× / 11.26× |
| Peak memory, GiB | 57.17 | **56.99** | 67.33 | 0.997× / 1.18× |
| Cold C1 geomean E2E, tok/s | **206.81** | 177.36 | 121.80 | 1.17× / 1.70× |
| Story · first E2E, tok/s | **99.32** | 82.45 | 64.16 | 1.20× / 1.55× |
| Story · first TTFT, ms | 68.35 | **63.58** | 211.10 | 0.930× / 3.09× |
| Story · cached repeat E2E, tok/s | **99.70** | 84.33 | 69.25 | 1.18× / 1.44× |
| Story · cached repeat TTFT, ms | 2.53 | **1.49** | 76.06 | 0.59× / 30.04× |
| Short chat E2E, tok/s | **121.37** | 103.60 | 83.03 | 1.17× / 1.46× |
| Short chat TTFT, ms | 75.69 | **75.17** | 269.64 | 0.993× / 3.56× |
| Code Rename · first E2E, tok/s | **626.25** | 500.32 | 214.83 | 1.25× / 2.92× |
| Code Rename · first TTFT, ms | **244.94** | 253.55 | 477.67 | 1.035× / 1.95× |
| Code Rename · cached repeat E2E, tok/s | **831.36** | 578.86 | 251.33 | 1.44× / 3.31× |
| Code Rename · cached repeat TTFT, ms | 2.35 | **2.11** | 62.78 | 0.897× / 26.67× |
| Refactor E2E, tok/s | **565.00** | 483.52 | 209.79 | 1.17× / 2.69× |
| Python E2E, tok/s | **155.25** | 125.00 | 94.84 | 1.24× / 1.64× |
| Long code E2E, tok/s | **160.54** | 139.58 | 111.06 | 1.15× / 1.45× |
| JSON / SQL E2E, tok/s | **148.33** | 135.91 | 104.17 | 1.091× / 1.42× |
| Reasoning E2E, tok/s | **212.18** | 199.87 | 183.81 | 1.062× / 1.15× |
| C=1 E2E, tok/s | **111.15** | 102.86 | 70.59 | 1.081× / 1.57× |
| C=2 E2E, tok/s | **145.34** | 132.35 | 93.59 | 1.098× / 1.55× |
| C=4 E2E, tok/s | **200.29** | 174.40 | 124.79 | 1.148× / 1.61× |
| C=8 E2E, tok/s | **236.73** | 212.87 | 148.81 | 1.112× / 1.59× |
| C=16 E2E, tok/s | **324.16** | 283.18 | 173.22 | 1.145× / 1.87× |
| C=32 E2E, tok/s | **423.43** | 381.25 | 195.91 | 1.111× / 2.16× |
| C=64 E2E, tok/s | **510.36** | 458.49 | 217.19 | 1.113× / 2.35× |
| Accuracy | 5/5 | 5/5 | 5/5 | — |
| Agent tool calls | 13/13 | — | — | — |
| Outputs matching Direct | — | 137/137, 137/137 | 3/137 | — |

<!-- /round10-paired -->

## Cross-Device Comparison vs Apple M5 Max (128 GiB)

We reran [portable](bench/results/round10/m5/direct-portable.json), [C=16](bench/results/round10/m5/direct-c16.json) and [long128](bench/results/round10/m5/direct-long128.json) on **Zero-CUDA Direct** using the exact `paired_m5.py` client and `m5-1227-1448` prompt suite from `superfast` (`feat/m5-max-128g-bf16-ll12`, 28 batches / 80 matched requests), alongside the archived CUDA build (`8d73939`) and Apple M5 Max (40-core GPU · 128 GiB) `MLX-8bit` and `Full BF16 LL12` baselines. [Detailed four-table report](bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md)

<!-- round10-m5 -->

| Workload | N1X Zero-CUDA | N1X CUDA 8d73939 | M5 MLX-8bit | M5 BF16 LL12 | Zero-CUDA Speedup (CUDA / 8-bit / BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Startup to ready (portable), s | 1.96 | **1.63** | 1.65 | 4.45 | 0.83× / 0.84× / 2.27× |
| Peak process RSS (portable), GiB | 57.37 | **57.04** | 59.71 | 65.83 | 0.994× / 1.041× / 1.147× |
| llm/C1 E2E, tok/s | 151.06 | **160.23** | 133.70 | 54.00 | 0.943× / 1.130× / 2.80× |
| llm/C1 TTFT, ms | 63.29 | **56.84** | 68.58 | 186.93 | 0.898× / 1.084× / 2.95× |
| sf/C1 E2E, tok/s | 114.91 | 113.82 | **131.42** | 53.72 | 1.010× / 0.874× / 2.14× |
| sf/C1 TTFT, ms | 72.21 | **66.25** | 101.00 | 262.43 | 0.917× / 1.40× / 3.63× |
| Story · first TTFT, ms | 67.63 | **57.62** | 69.85 | 95.63 | 0.852× / 1.033× / 1.41× |
| Story ×3 E2E, tok/s | 97.69 | 101.06 | **125.79** | 47.82 | 0.967× / 0.78× / 2.04× |
| Story ×3 TTFT, ms | 2.96 | 2.70 | **2.07** | 4.65 | 0.913× / 0.70× / 1.57× |
| Code Rename · first E2E, tok/s | **618.45** | 582.41 | 248.63 | 153.34 | 1.062× / 2.49× / 4.03× |
| Code Rename · first TTFT, ms | 245.75 | **233.74** | 556.26 | 1,263.46 | 0.951× / 2.26× / 5.14× |
| Code Rename · cached repeat E2E, tok/s | **831.55** | 756.04 | 314.14 | 210.25 | 1.100× / 2.65× / 3.96× |
| Code Rename · cached repeat TTFT, ms | 3.66 | 2.50 | **2.28** | 4.26 | 0.68× / 0.62× / 1.16× |
| llm/C2 E2E, tok/s | 189.01 | **208.70** | 175.35 | 65.16 | 0.906× / 1.078× / 2.90× |
| llm/C2 TTFT, ms | **33.81** | 73.08 | 42.26 | 106.21 | 2.16× / 1.25× / 3.14× |
| llm/C4 E2E, tok/s | 274.77 | **292.62** | 220.68 | 86.59 | 0.939× / 1.25× / 3.17× |
| llm/C4 TTFT, ms | 88.33 | 71.13 | **42.68** | 110.41 | 0.81× / 0.48× / 1.25× |
| llm/C8 E2E, tok/s | 260.30 | **287.93** | 260.67 | 107.42 | 0.904× / 0.999× / 2.42× |
| llm/C8 TTFT, ms | 86.27 | 79.55 | **75.62** | 126.29 | 0.922× / 0.877× / 1.46× |
| llm/C16 E2E, tok/s | 356.60 | **431.66** | 342.85 | 130.38 | 0.83× / 1.040× / 2.74× |
| llm/C16 TTFT, ms | 361.94 | **315.88** | 568.83 | 758.82 | 0.873× / 1.57× / 2.10× |
| sf/C2 E2E, tok/s | 144.77 | **157.60** | 144.93 | 57.19 | 0.919× / 0.999× / 2.53× |
| sf/C2 TTFT, ms | 35.83 | **31.41** | 45.82 | 111.45 | 0.877× / 1.28× / 3.11× |
| sf/C4 E2E, tok/s | 208.23 | **218.12** | 210.19 | 88.09 | 0.955× / 0.991× / 2.36× |
| sf/C4 TTFT, ms | **49.78** | 80.51 | 50.91 | 129.47 | 1.62× / 1.023× / 2.60× |
| sf/C8 E2E, tok/s | 238.43 | **287.87** | 233.05 | 102.12 | 0.83× / 1.023× / 2.33× |
| sf/C8 TTFT, ms | 92.46 | **88.72** | 114.11 | 275.25 | 0.960× / 1.23× / 2.98× |
| sf/C16 E2E, tok/s | 319.44 | **394.39** | 303.04 | 115.77 | 0.81× / 1.054× / 2.76× |
| sf/C16 TTFT, ms | **322.79** | 386.52 | 668.92 | 1,621.33 | 1.20× / 2.07× / 5.02× |
| 7.5K cold TTFT, ms | 2,115.21 | **1,880.05** | 5,412.49 | 7,984.18 | 0.889× / 2.56× / 3.77× |
| 7.5K cold prefill, tok/s | 3,581.21 | **4,029.14** | 1,399.54 | 948.75 | 0.889× / 2.56× / 3.77× |
| 29.3K cold TTFT, ms | 7,713.13 | **7,188.70** | 20,980.17 | 32,190.36 | 0.932× / 2.72× / 4.17× |
| 29.3K cold prefill, tok/s | 3,808.18 | **4,086.00** | 1,400.04 | 912.48 | 0.932× / 2.72× / 4.17× |
| 127.5K cold TTFT, ms | 36,935.69 | **35,002.43** | 126,614.49 | 159,703.61 | 0.948× / 3.43× / 4.32× |
| 127.5K cold prefill, tok/s | 3,452.32 | **3,643.00** | 1,007.10 | 798.44 | 0.948× / 3.43× / 4.32× |
| 29.3K exact repeat TTFT, ms | 3.17 | 3.10 | **2.10** | 4.31 | 0.978× / 0.66× / 1.36× |
| 127.5K exact repeat TTFT, ms | 6.06 | **1.56** | 2.87 | 3.67 | 0.26× / 0.47× / 0.61× |
| 7.5K changed question TTFT, ms | 53.47 | **46.45** | 372.02 | 368.14 | 0.869× / 6.96× / 6.88× |
| 29.3K changed question TTFT, ms | 54.56 | **48.47** | 164.14 | 325.58 | 0.888× / 3.01× / 5.97× |
| 127.5K changed question TTFT, ms | 65.62 | **56.75** | 202.00 | 325.30 | 0.865× / 3.08× / 4.96× |
| 29.3K follow-up TTFT, ms | 61.74 | **55.49** | 70.41 | 167.71 | 0.899× / 1.140× / 2.72× |
| Outputs matching Zero-CUDA | — | 32/80 | 2/80 | 2/80 | — |

<!-- /round10-m5 -->

## Physical Roofline Analysis (Hardware Ceiling vs Achieved & Bottlenecks)

Single-stream decode (`C=1`) is strictly bound by **GB10B 256-bit LPDDR5X unified memory bandwidth** (**`250 GB/s`** sustained measured, **`273 GB/s`** pin theoretical peak). Accounting for exact cold per-step traffic on Qwen4-35B-A3B NVFP4 + DFlash2 (`2,389–2,456 MB/step` non-routed baseline covering `1,049 MB` dense/attention projections, 3-pass HC8, shared experts, Layer-1 PLE, `60 MiB` GDN state and draft/commit ≈ `9.56–9.82 ms`, plus `70.78 MB` = `0.283 ms` across 40 layers for each additional unique routed expert activated per layer), Round 10 Zero-CUDA Direct compares to the hardware floor as follows (full derivations and ablations in [docs/round10.md](docs/round10.md)):

| Regime / Traffic | Physical Floor (`250 GB/s` sustained / `273 GB/s` peak) | Measured (Round 10 Direct) | Bandwidth Utilization (sustained / peak) |
| :--- | ---: | ---: | ---: |
| Non-routed baseline (`2.39–2.46 GB/step`) | `9.56–9.82 ms` / `8.75–9.00 ms` | Fused packing + full PDL | — |
| `M=8` (`U ≈ 24–28` unique experts/layer, `4.1–4.4 GB/step`) | **`16.4–17.6 ms/step`** / `15.0–16.1 ms/step` | `Story` / `sf/C1` **`18.8–19.1 ms/step`** | **`~88%–92%`** / `~81%–85%` |
| `M=12` (`U ≈ 34` unique experts/layer, `4.8–4.9 GB/step`) | **`19.2–19.6 ms/step`** / `17.6–17.9 ms/step` | `Python` / `Long code` `21.8–22.1 ms`; `Reasoning` `23.7 ms` | **`~82%–89%`** / `~75%–81%` |
| Single-stream E2E (`accepted_toks ÷ step_ms`) | Open-ended lossless cannot reach `500 tok/s` (needs `M≈20` @ `≥95%` accept) | Cold C1 geomean **`206.81`**; open-ended `99.3–212.2`; code edits **`565–831 tok/s`** | Entropy-limited on prose; edits exceed `500` |

**Why the remaining `~8%–12%` (`~1.5–2.5 ms/step`) is uncaptured, and why open-ended `C=1` cannot hit `500 tok/s`:**

1. **LPDDR5X Bandwidth Wall (hard step-time floor)**: Every verify step must stream `4.1–4.9 GB` of weights and recurrent state over a 256-bit bus, imposing a hard `16.4–19.6 ms/step` floor at `250 GB/s` (and `15.0–17.9 ms/step` even at an idealized zero-overhead `273 GB/s` pin ceiling).
2. **Remaining `~1.5–2.5 ms/step` Microarchitectural & Control Tail**:
   - **40-layer serial tail bubbles**: Direct `M=8` MoE PDL latching is already `858/858 (100%)`, yet tiny per-layer drain and dependency edges still accumulate across 40 serial layers.
   - **Sparse MoE DRAM row misses & L2 contention**: Irregular expert routing causes scattered row activations and L2 pressure — Round 10 ablations confirmed that pushing prefetching harder or enabling `MoE Down EarlyTransfer` at `M=12` evicts working sets and slows steps by `+0.71` to `+0.76 ms`.
   - **Fixed non-weight overhead**: `60 MiB` GDN state read/write, DFlash2 draft forward + tree scoring, commit/KV updates, and GPFIFO/MMIO doorbell round-trips.
3. **Lossless Speculative Acceptance Ceiling (open-ended `tok/s` limit)**: Under exact 0-drift verification (`137/137` token-identical), `tok/s = E[τ] ÷ step_time`. Open-ended tasks are bounded by target entropy at `1.95` (`Story`) to `5.15 tok/step` (`Reasoning`); widening the tree `M` activates more unique experts and inflates `step_time`. Only high-predictability code edits (`55.9–59.6 tok/step`) break past `565–831 tok/s`.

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
out="build/round10-$(date +%Y%m%d-%H%M%S)"
python3 -B bench/round10_run.py --reference "$M5_REF" --out "$out"
python3 -B bench/round10_report.py --out "$out"
```

For the interleaved comparison, add `--r9 "$R9_BIN"` to the runner command. Supply the archived R9 `superfast` alongside its `superfast-bench` sibling. The runner checks both SHA-256 digests. See [per-workload results and roofline](docs/round10.md).

The [tool checks](bench/results/round10/tools-direct.json) cover 11 HTTP cases and two fixed-file read round trips via Messages and Responses. The latter cover the protocol without invoking agent CLIs. The [historical CLI run](bench/results/live_agent_tools.json) is separate.

To validate the published tables offline, run `python3 -B bench/round10_report.py`. The [Round 9 report](docs/round9.md), [Round 8 report](docs/round8.md), [older 151-request comparison](bench/results/paired_1m/), [M5 archive](bench/results/m5_horizontal/) and [greedy parity test](bench/results/paired_1m/parity.json) remain available.
