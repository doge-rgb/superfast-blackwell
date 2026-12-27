# superfast-blackwell

**English** | [简体中文](README.zh-CN.md)

[Basalt](https://github.com/jesdga95/basalt) is currently our fastest local LLM inference baseline on NVIDIA Blackwell. **superfast-blackwell** is a bare-metal, zero-framework C++20/CUDA engine for `sm_121a`. It runs `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt` + **DFlash2** across a native **1M (`1,048,576`-token)** context window without Basalt, vLLM, TensorRT-LLM, llama.cpp, PyTorch or cuBLAS.

## NVFP4 + DFlash2 @ 1M Context vs Basalt 0.10.0 (RTX Spark N1X · 6144 CUDA · 120 GiB)

Both engines served 151 identical streaming HTTP requests at temperature zero with 64 slots and prompts up to `32k`, measuring E2E over the full request including TTFT and reporting concurrent throughput as batch wall rate / sum of per-stream E2E rates ([Report](bench/results/paired_1m/comparison.md) · [Greedy parity](bench/results/paired_1m/parity.json) · [Tuning](bench/results/paired_1m/tuning.md) · [Single-slot Basalt](bench/results/paired_1m/comparison.md#concurrent-requests-including-the-single-slot-baseline) · [JSON](bench/results/paired_1m/comparison.json)).

| Workload | superfast-blackwell (1M) | Basalt 0.10.0 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **1.63** | 23.96 | **14.69×** |
| Peak memory, GiB | **57.04** | 67.33 | **1.18×** |
| Story (`C=1`) TTFT, ms | **58.98** | 211.10 | **3.58×** |
| Story (`C=1`) E2E / decode, tok/s | **98.53** / **100.53** | 64.16 / 67.49 | **1.54×** / **1.49×** |
| Story cached repeat TTFT, ms | **1.73** | 76.06 | **43.86×** |
| Story [20 repeats](bench/results/paired_1m/repeats.json) TTFT p50 / p95, ms | **2.34** / **3.17** | 37.81 / 48.02 | **16.14×** / **15.13×** |
| Short chat (`C=1`) TTFT, ms / E2E, tok/s | **67.84** / **124.27** | 269.64 / 83.03 | **3.97×** / **1.50×** |
| Code rename (`C=1`) cold / cached E2E, tok/s | **588.58** / **755.23** | 214.83 / 251.33 | **2.74×** / **3.00×** |
| Code rename (`C=1`) cold / cached decode, tok/s | **758.42** / **757.61** | 259.02 / 257.90 | **2.93×** / **2.94×** |
| C++20 refactor (`C=1` cold) E2E / decode, tok/s | **540.94** / **755.67** | 209.79 / 267.71 | **2.58×** / **2.82×** |
| New Python (`C=1` cold) E2E / decode, tok/s | **153.86** / **159.54** | 94.84 / 104.09 | **1.62×** / **1.53×** |
| New C++20 (`C=1` cold) E2E / decode, tok/s | **165.95** / **168.93** | 111.06 / 114.79 | **1.49×** / **1.47×** |
| Structured JSON/SQL (`C=1` cold) E2E / decode, tok/s | **160.36** / **163.79** | 104.17 / 108.07 | **1.54×** / **1.52×** |
| Reasoning (`C=1` cold) E2E / decode, tok/s | **241.82** / **248.02** | 183.81 / 193.43 | **1.32×** / **1.28×** |
| Cold E2E geometric mean (`C=1`), tok/s | **210.53** | 121.80 | **1.73×** |
| `C=1` wall / sum, tok/s | **125.61** / **125.70** | 70.59 / 70.61 | **1.78×** / **1.78×** |
| `C=2` wall / sum, tok/s | **155.86** / **164.66** | 93.59 / 103.82 | **1.67×** / **1.59×** |
| `C=4` wall / sum, tok/s | **210.94** / **231.52** | 124.79 / 142.00 | **1.69×** / **1.63×** |
| `C=8` wall / sum, tok/s | **263.18** / **341.92** | 148.81 / 169.72 | **1.77×** / **2.01×** |
| `C=16` wall / sum, tok/s | **388.77** / **389.76** | 173.22 / 193.76 | **2.24×** / **2.01×** |
| `C=32` wall / sum, tok/s | **519.08** / **520.14** | 195.91 / 220.32 | **2.65×** / **2.36×** |
| `C=64` wall / sum, tok/s | **632.49** / **633.68** | 217.19 / 244.16 | **2.91×** / **2.60×** |
| `511` cold / repeat TTFT, ms | **210.80** / **2.08** | 433.90 / 57.68 | **2.06×** / **27.77×** |
| Cold prefill `7.5k` / `29.3k`, tok/s | **3,991.92** / **4,109.22** | 3,424.16 / 3,458.40 | **1.17×** / **1.19×** |
| Cold prefill `32k`, tok/s | **4,058.36** | 3,396.00 | **1.20×** |
| `7.5k` cold TTFT, ms / E2E, tok/s | **1,877.80** / **14.73** | 2,189.15 / 12.44 | **1.17×** / **1.18×** |
| `7.5k` exact repeat TTFT, ms / E2E, tok/s | **2.39** / **107.83** | 51.39 / 72.77 | **21.54×** / **1.48×** |
| `7.5k` changed question TTFT, ms / E2E, tok/s | **43.11** / **93.99** | 2,157.97 / 12.69 | **50.05×** / **7.41×** |
| `7.5k` follow-up TTFT, ms / E2E, tok/s | **52.81** / **107.82** | 165.21 / 75.78 | **3.13×** / **1.42×** |
| `29.3k` cold TTFT, ms / E2E, tok/s | **7,131.04** / **4.31** | 8,472.99 / 3.58 | **1.19×** / **1.20×** |
| `29.3k` exact repeat TTFT, ms / E2E, tok/s | **2.32** / **110.17** | 53.42 / 57.16 | **23.03×** / **1.93×** |
| `29.3k` [20 repeats](bench/results/paired_1m/repeats.json) TTFT p50 / p95, ms | **2.23** / **2.93** | 25.94 / 31.13 | **11.61×** / **10.64×** |
| `29.3k` changed question TTFT, ms / E2E, tok/s | **44.49** / **112.22** | 8,435.85 / 3.58 | **189.63×** / **31.34×** |
| `29.3k` follow-up TTFT, ms / E2E, tok/s | **53.42** / **112.33** | 178.38 / 72.09 | **3.34×** / **1.56×** |
| `32k` cold TTFT, ms / E2E, tok/s | **8,074.44** / **3.81** | 9,649.29 / 3.19 | **1.20×** / **1.19×** |
| `32k` exact repeat TTFT, ms / E2E, tok/s | **3.09** / **95.99** | 53.50 / 75.62 | **17.33×** / **1.27×** |
| `32k` changed question TTFT, ms / E2E, tok/s | **45.92** / **105.17** | 9,988.23 / 3.10 | **217.52×** / **33.90×** |
| `32k` follow-up TTFT, ms / E2E, tok/s | **56.81** / **102.65** | 175.93 / 66.07 | **3.10×** / **1.55×** |
| Deterministic accuracy | 5/5 | 5/5 | — |
| [Live agent tool calls](bench/results/live_agent_tools.json) | 13/13 | — | — |

## Cross-Device Benchmark vs Apple M5 Max (40-Core GPU · 128 GiB)

[Report](bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md) · [Summary JSON](bench/results/m5_horizontal/summary_vs_m5_max_128g.json) · [Raw JSON](bench/results/m5_horizontal/)

**RTX Spark N1X** (Blackwell, 120 GiB) ran `superfast-blackwell` with Qwen4-35B-A3B 1.8-NVFP4 + DFlash2, 64 slots and a 1M physical INT8 KV pool (1,077,248 tokens). **M5 Max** ran `AtomicChat MLX-8bit` (`Q8_G64`, [superfast at `e0869b1`](https://github.com/doge-rgb/superfast/tree/e0869b1)) and Qwen4-35B-A3B Full `BF16 LL12` ([superfast at `a7a6226`](https://github.com/doge-rgb/superfast/tree/a7a6226)) with DFlash2, 512K physical BF16 KV, 1M logical context and eight slots (16 for C16).

The same 80 streaming requests ran across all three DFlash2 configurations (the summary JSON also retains the 45-request M5 BF16 MTP validation). Weight precision, engines and cache policies differ. Both Code Rename outputs matched verbatim across devices.

| Single stream · output tokens | RTX Spark NVFP4 (DFlash2) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C1` Chinese 400 · TTFT, ms | **56.84** | 68.58 | 186.93 | 1.21× / 3.29× |
| `llm/C1` Chinese 400 · E2E (decode), tok/s | **160.23** (163.69) | 133.70 (136.50) | 54.00 (55.26) | 1.20× / 2.97× |
| `sf/C1` English 256 · TTFT, ms | **66.25** | 101.00 | 262.43 | 1.52× / 3.96× |
| `sf/C1` English 256 · E2E (decode), tok/s | 113.82 (116.91) | **131.42** (138.07) | 53.72 (56.63) | 0.87× / 2.12× |
| Story · 256 · first TTFT, ms | **57.62** | 69.85 | 95.63 | 1.21× / 1.66× |
| Story · 256 · E2E, tok/s | 101.06 | **125.79** | 47.82 | 0.80× / 2.11× |
| Story · 256 · decode, tok/s | 101.54 | **125.43** | 48.50 | 0.81× / 2.09× |
| Code Rename · 597 (EOS) · first TTFT, ms | **233.74** | 556.26 | 1,263.46 | 2.38× / 5.41× |
| Code Rename · 597 (EOS) · E2E, tok/s | **669.22** | 281.38 | 181.80 | 2.38× / 3.68× |
| Code Rename · 597 (EOS) · decode, tok/s | **757.08** | 318.54 | 218.44 | 2.38× / 3.47× |

**TTFT** ends at the first nonempty delta. **E2E** counts output tokens per second from batch release through the final stream. Story and Code Rename show first TTFT and median rates over three and two runs respectively. All Code Rename runs stopped naturally at 597 tokens. Speedups use the unrounded leading values, Spark ÷ M5 for rates and M5 ÷ Spark for time. A dash marks unavailable data.

| Concurrent · batch E2E (Σ decode) and median TTFT | RTX Spark NVFP4 (DFlash2) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C2` Chinese · E2E (Σ), tok/s | **208.70** (216.35) | 175.35 (192.79) | 65.16 (74.48) | 1.19× / 3.20× |
| `llm/C2` · TTFT, ms | 73.08 | **42.26** | 106.21 | 0.58× / 1.45× |
| `llm/C4` Chinese · E2E (Σ), tok/s | **292.62** (313.36) | 220.68 (231.06) | 86.59 (89.36) | 1.33× / 3.38× |
| `llm/C4` · TTFT, ms | 71.13 | **42.68** | 110.41 | 0.60× / 1.55× |
| `llm/C8` Chinese · E2E (Σ), tok/s | **287.93** (336.78) | 260.67 (271.25) | 107.42 (112.54) | 1.10× / 2.68× |
| `llm/C8` · TTFT, ms | 79.55 | **75.62** | 126.29 | 0.95× / 1.59× |
| `llm/C16` Chinese · E2E (Σ), tok/s | **431.66** (440.20) | 342.85 (368.13) | 130.38 (137.16) | 1.26× / 3.31× |
| `llm/C16` · TTFT, ms | **315.88** | 568.83 | 758.82 | 1.80× / 2.40× |
| `sf/C2` Mixed · E2E (Σ), tok/s | **157.60** (168.99) | 144.93 (173.51) | 57.19 (66.26) | 1.09× / 2.76× |
| `sf/C2` · TTFT, ms | **31.41** | 45.82 | 111.45 | 1.46× / 3.55× |
| `sf/C4` Mixed · E2E (Σ), tok/s | **218.12** (250.32) | 210.19 (213.67) | 88.09 (89.77) | 1.04× / 2.48× |
| `sf/C4` · TTFT, ms | 80.51 | **50.91** | 129.47 | 0.63× / 1.61× |
| `sf/C8` Mixed · E2E (Σ), tok/s | **287.87** (403.95) | 233.05 (238.44) | 102.12 (105.10) | 1.24× / 2.82× |
| `sf/C8` · TTFT, ms | **88.72** | 114.11 | 275.25 | 1.29× / 3.10× |
| `sf/C16` Mixed · E2E (Σ), tok/s | **394.39** (407.75) | 303.04 (320.63) | 115.77 (123.56) | 1.30× / 3.41× |
| `sf/C16` · TTFT, ms | **386.52** | 668.92 | 1,621.33 | 1.73× / 4.19× |

Each `llm` stream generates 400 tokens and each `sf` stream 256. C1 through C8 reuse earlier prompts. C16 starts on a fresh server. Σ sums per-stream decode estimates between the first and last visible deltas.

| Long context · TTFT, ms (cold prefill, tok/s) · cached/prompt | RTX Spark NVFP4 (DFlash2) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: |
| 7.5K · cold | **1,880.05** (4,029.14) · 0/7,575 | 5,412.49 (1,399.54) · 0/7,575 | 7,984.18 (948.75) · 0/7,575 | 2.88× / 4.25× |
| 29.3K · cold | **7,188.70** (4,086.00) · 0/29,373 | 20,980.17 (1,400.04) · 0/29,373 | 32,190.36 (912.48) · 0/29,373 | 2.92× / 4.48× |
| 127.5K · cold | **35,002.43** (3,643.00) · 0/127,514 | 126,614.49 (1,007.10) · 0/127,514 | 159,703.61 (798.44) · 0/127,514 | 3.62× / 4.56× |
| 29.3K · exact repeat | 3.10 · 29,396/29,396 | **2.10** · 29,396/29,396 | 4.31 · 29,396/29,396 | 0.68× / 1.39× |
| 127.5K · exact repeat | **1.56** · 127,514/127,514 | 2.87 · 127,514/127,514 | 3.67 · 127,514/127,514 | 1.84× / 2.36× |
| 7.5K · changed question | **46.45** · 7,555/7,579 | 372.02 · 7,488/7,579 | 368.14 · 7,488/7,579 | 8.01× / 7.93× |
| 29.3K · changed question · `reask` | **48.47** · 29,353/29,377 | 164.14 · 29,312/29,377 | 325.58 · 29,312/29,377 | 3.39× / 6.72× |
| 29.3K · changed question · `change_1` | **45.27** · 29,372/29,393 | 171.19 · 29,312/29,393 | 355.71 · 29,312/29,393 | 3.78× / 7.86× |
| 29.3K · changed question · `change_2` | **45.20** · 29,372/29,395 | 173.72 · 29,312/29,395 | 343.05 · 29,312/29,395 | 3.84× / 7.59× |
| 127.5K · changed question | **56.75** · 127,488/127,514 | 202.00 · 127,424/127,514 | 325.30 · 127,424/127,514 | 3.56× / 5.73× |
| 29.3K · follow-up | **55.49** · 29,396/29,427 | 70.41 · 29,396/29,427 | 167.71 · 29,396/29,427 | 1.27× / 3.02× |

Cold prefill divides uncached input tokens by TTFT in seconds. Each fraction shows server-reported `cached_tokens / prompt_tokens`.

- The 7.5K cold and changed questions use `7500@0`. The M5 7.5K repeat used Python source from `core` (`llm/8000/warm`), outside the portable comparison.
- The 29.3K cold and `reask` rows use `29300@30000`. The repeat, `change_1`, `change_2` and follow-up use `29300@400000`.

| Startup and memory | RTX Spark NVFP4 (DFlash2) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: |
| `portable` · launch to `/health` 200, s | **1.63** | 1.65 | 4.45 | 1.01× / 2.72× |
| `c16` · launch to `/health` 200, s | 1.63 | **1.61** | 4.40 | 0.99× / 2.70× |
| `long128` · launch to `/health` 200, s | **1.59** | 1.73 | 3.16 | 1.09× / 1.99× |
| Peak RSS, GiB | 57.04 / 56.93 / 56.96 | 59.71 / 60.24 / 59.65 | 65.83 / 57.37 / 66.34 | — |
| Peak GPU, GiB | 56.42 / 56.42 / 56.42 | — | — | — |
| Peak UMA increase, GiB | 56.81 / 56.63 / 56.74 | — | — | — |
| Metal buffers · 512K KV, GiB | — | 72.77 / 73.39 / 72.77 | 77.35 / 77.97 / 77.35 | — |
| Metal buffers · 1M KV, GiB | — | — | 90.07 | — |

Memory triples follow **portable / c16 / long128** order. The first M5 figures cover the full `core` run. Startup ends at the first loaded HTTP 200. Each suite used a fresh process with OS file caches retained. GPU usage, system-wide UMA increases, RSS and Metal buffer allocations overlap and use different accounting.

## Core Optimizations over Basalt

1. **Shared 1M KV pool**
   The 64 slots share `1,077,248` tokens of physical INT8 KV storage in 64-token pages. Idle slots retain just two pages each, so one request can use the full context window.
2. **Prefix caching for document Q&A**
   The engine checkpoints GDN state and copy-on-write QSA pages before a question or at a turn boundary. Exact repeats reuse the final hidden vector or the full target’s saved greedy result.
3. **Tensor Core prefill**
   The GPU packs HC8 into FP16 tiles and caches INT8 attention projections for prefill above 256 rows. Verification and shorter slices retain Q6_K. From 512 rows, BF16 residuals and expert outputs reduce memory traffic. Quantization changes rounding. Use `--scalar-order` for the original one-row reductions.
4. **Target-verified DFlash2 and Copy/SAM**
   One DFlash2 block runs across up to 4 active speculative slots, with the full 13.56 GiB GGUF section (including the 10.73 GiB PLE table) promoted into 2-MiB GPU large pages. When the last 32 tokens fit the compact vocabulary, the draft screens 164,160 rows with 1-term NVFP4 and rescores candidates in Q8_0. Otherwise it screens the full vocabulary. Copy/SAM proposes up to 31 tokens for edits. The target verifies every proposal against all 248,320 rows.

## Quickstart

Use ARM64 Linux, CUDA 13 and a C++20 compiler. Put the model pack in `../models/Qwen4-35B-A3B-Uncensored-Basalt/` or set `SF_MODEL`. Tokenizer tests use the Basalt checkout at `../basalt` and Python’s `regex` package.

```bash
source scripts/env_cuda.sh && ./scripts/gpu_guard.sh check && make -j8 all && make audit

./scripts/gpu_guard.sh check && SF_TEST_1M=1 make -j8 check

./scripts/gpu_guard.sh check && ./bin/superfast serve --model "$SF_MODEL" \
    --alias qwen4-35b-a3b --host 127.0.0.1 --port 8000 --kv int8 \
    --max-context 1048576 --kv-pool-tokens 1048576 --max-running 64 \
    --drafter hybrid --spec 32 --spec-chain 31 --no-two-block-df \
    --vram-reserve-mib 24576 --fit-max-tokens
```

- **Endpoints** include `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/tokenize`, `/detokenize`, `/health` and `/metrics`.
- **Tools and agents** can use `qwen4-35b-a3b` through Anthropic Messages (Claude Code) or OpenAI Chat and Responses (Orca and Codex). Clients execute tools and send the results back.

## Reproduce Benchmarks

Stop both servers first. The harness runs Basalt 0.10.0 with 64 slots and one slot, then starts Superfast on the same idle GPU.

```bash
source scripts/env_cuda.sh
python3 -B bench/test_1m.py
./scripts/gpu_guard.sh check && ./bin/superfast-bench --model "$SF_MODEL" \
    --max-context 1048576 --kv-pool-tokens 1048576 --max-running 64 \
    --spec 32 --spec-chain 31 --no-two-block-df --suites decode --check-parity \
    --json-out bench/results/paired_1m/parity.json
./scripts/gpu_guard.sh check && python3 -B bench/bench_1m_vs_basalt.py
python3 -B bench/bench_1m_vs_basalt.py --run repeats
```

For the live tool checks, restart Superfast with the Quickstart command and run this in another terminal with Claude Code and Codex installed.

```bash
python3 -B bench/verify_live_agent_tools.py --claude --codex \
    --report bench/results/live_agent_tools.json
```

### Cross-device comparison

Run `python3 -B bench/report_m5_horizontal.py` here to validate the archived pairings, summary and tables offline. Add `--write` to regenerate the summary and tables.

For new measurements, use Python 3.10+ from the root of [superfast at `a7a6226`](https://github.com/doge-rgb/superfast/tree/a7a6226) with unused output filenames. Start the Quickstart server for the smoke test. **Run each `run_m5_suite` command separately.** Before each one, stop the previous server, repeat the GPU guard and Quickstart launch, then wait for the model to load.

```bash
mkdir -p build
client=(python3 -B bench/paired_m5.py)
server=(--base-url http://127.0.0.1:8000 --model qwen4-35b-a3b)
"${client[@]}" run --smoke --tag smoke01 "${server[@]}" --out build/blackwell-smoke.json

run_m5_suite() {
    "${client[@]}" run --suite "$1" --tag m5-1227-1448 --strategy dflash2-tree \
        "${server[@]}" --out "build/blackwell-$1.json"
}
```

After the first restart, run the portable suite.

```bash
run_m5_suite portable
```

Restart again for C16.

```bash
run_m5_suite c16
```

Restart once more for the long document, then compare both standalone suites.

```bash
run_m5_suite long128

ref=bench/results/m5_max_128g
"${client[@]}" compare "$ref/c16.json" build/blackwell-c16.json --cross-mode > build/compare-c16.json
"${client[@]}" compare "$ref/tree128.json" build/blackwell-long128.json --cross-mode > build/compare-long128.json
```
