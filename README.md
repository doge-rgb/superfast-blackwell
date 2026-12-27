# superfast-blackwell

**English** | [简体中文](README.zh-CN.md)

[Basalt](https://github.com/jesdga95/basalt) is currently our fastest local LLM inference baseline on NVIDIA Blackwell. **superfast-blackwell** is a bare-metal, zero-framework C++20/CUDA engine for `sm_121a`. It runs `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt` + **DFlash2** across a native **1M (`1,048,576`-token)** context window without Basalt, vLLM, TensorRT-LLM, llama.cpp, PyTorch or cuBLAS.

## NVFP4 + DFlash2 @ 1M Context vs Basalt 0.10.0 (RTX Spark N1X · 6144 CUDA · 120 GiB)

Both engines served 151 identical streaming HTTP requests at temperature zero with 64 slots and prompts up to `32k`, measuring E2E over the full request including TTFT and reporting concurrent throughput as batch wall rate / sum of per-stream E2E rates ([Report](bench/results/paired_1m/comparison.md) · [Greedy parity](bench/results/paired_1m/parity.json) · [Tuning](bench/results/paired_1m/tuning.md) · [Single-slot Basalt](bench/results/paired_1m/comparison.md#concurrent-requests-including-the-single-slot-baseline) · [JSON](bench/results/paired_1m/comparison.json)).

| Workload | superfast-blackwell (1M) | Basalt 0.10.0 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **1.43** | 23.96 | **16.70×** |
| Peak memory, GiB | **55.55** | 67.33 | **1.21×** |
| Story (`C=1`) TTFT, ms | **63.74** | 211.10 | **3.31×** |
| Story (`C=1`) E2E / decode, tok/s | **76.49** / **77.71** | 64.16 / 67.49 | **1.19×** / **1.15×** |
| Story cached repeat TTFT, ms | **1.49** | 76.06 | **51.08×** |
| Story [20 repeats](bench/results/paired_1m/repeats.json) TTFT p50 / p95, ms | **1.76** / **2.53** | 44.08 / 63.38 | **24.99×** / **25.05×** |
| Short chat (`C=1`) TTFT, ms / E2E, tok/s | **72.51** / **105.82** | 269.64 / 83.03 | **3.72×** / **1.27×** |
| Code rename (`C=1`) cold / cached E2E, tok/s | **447.01** / **534.45** | 214.83 / 251.33 | **2.08×** / **2.13×** |
| Code rename (`C=1`) cold / cached decode, tok/s | **589.95** / **535.58** | 259.02 / 257.90 | **2.28×** / **2.08×** |
| C++20 refactor (`C=1` cold) E2E / decode, tok/s | **381.34** / **540.28** | 209.79 / 267.71 | **1.82×** / **2.02×** |
| New Python (`C=1` cold) E2E / decode, tok/s | **116.43** / **120.11** | 94.84 / 104.09 | **1.23×** / **1.15×** |
| New C++20 (`C=1` cold) E2E / decode, tok/s | **128.13** / **130.17** | 111.06 / 114.79 | **1.15×** / **1.13×** |
| Structured JSON/SQL (`C=1` cold) E2E / decode, tok/s | **125.71** / **128.07** | 104.17 / 108.07 | **1.21×** / **1.19×** |
| Reasoning (`C=1` cold) E2E / decode, tok/s | **192.45** / **197.10** | 183.81 / 193.43 | **1.05×** / **1.02×** |
| Cold E2E geometric mean (`C=1`), tok/s | **162.99** | 121.80 | **1.34×** |
| `C=1` wall / sum, tok/s | **78.02** / **78.05** | 70.59 / 70.61 | **1.11×** / **1.11×** |
| `C=2` wall / sum, tok/s | **101.66** / **105.45** | 93.59 / 103.82 | **1.09×** / **1.02×** |
| `C=4` wall / sum, tok/s | **131.71** / 141.40 | 124.79 / **142.00** | **1.06×** / 0.996× |
| `C=8` wall / sum, tok/s | **189.56** / **214.33** | 148.81 / 169.72 | **1.27×** / **1.26×** |
| `C=16` wall / sum, tok/s | **247.33** / **284.91** | 173.22 / 193.76 | **1.43×** / **1.47×** |
| `C=32` wall / sum, tok/s | **340.91** / **341.50** | 195.91 / 220.32 | **1.74×** / **1.55×** |
| `C=64` wall / sum, tok/s | **424.52** / **425.02** | 217.19 / 244.16 | **1.95×** / **1.74×** |
| `511` cold / repeat TTFT, ms | **272.05** / **3.01** | 433.90 / 57.68 | **1.59×** / **19.19×** |
| Cold prefill `7.5k` / `29.3k`, tok/s | 2,924.75 / 3,020.46 | **3,424.16** / **3,458.40** | 0.85× / 0.87× |
| Cold prefill `32k`, tok/s | 2,704.02 | **3,396.00** | 0.80× |
| `7.5k` cold TTFT, ms / E2E, tok/s | 2,562.95 / 10.91 | **2,189.15** / **12.44** | 0.85× / 0.88× |
| `7.5k` exact repeat TTFT, ms / E2E, tok/s | **1.11** / **90.77** | 51.39 / 72.77 | **46.45×** / **1.25×** |
| `7.5k` changed question TTFT, ms / E2E, tok/s | **55.44** / **71.94** | 2,157.97 / 12.69 | **38.92×** / **5.67×** |
| `7.5k` follow-up TTFT, ms / E2E, tok/s | **57.11** / **101.98** | 165.21 / 75.78 | **2.89×** / **1.35×** |
| `29.3k` cold TTFT, ms / E2E, tok/s | 9,701.50 / 3.18 | **8,472.99** / **3.58** | 0.87× / 0.89× |
| `29.3k` exact repeat TTFT, ms / E2E, tok/s | **2.02** / **81.99** | 53.42 / 57.16 | **26.49×** / **1.43×** |
| `29.3k` [20 repeats](bench/results/paired_1m/repeats.json) TTFT p50 / p95, ms | **2.21** / **3.87** | 28.44 / 34.13 | **12.86×** / **8.82×** |
| `29.3k` changed question TTFT, ms / E2E, tok/s | **55.60** / **66.38** | 8,435.85 / 3.58 | **151.73×** / **18.54×** |
| `29.3k` follow-up TTFT, ms / E2E, tok/s | **60.79** / **90.56** | 178.38 / 72.09 | **2.93×** / **1.26×** |
| `32k` cold TTFT, ms / E2E, tok/s | 12,118.62 / 2.54 | **9,649.29** / **3.19** | 0.80× / 0.80× |
| `32k` exact repeat TTFT, ms / E2E, tok/s | **4.07** / 69.56 | 53.50 / **75.62** | **13.14×** / 0.92× |
| `32k` changed question TTFT, ms / E2E, tok/s | **61.90** / **77.74** | 9,988.23 / 3.10 | **161.35×** / **25.06×** |
| `32k` follow-up TTFT, ms / E2E, tok/s | **63.37** / **80.25** | 175.93 / 66.07 | **2.78×** / **1.21×** |
| Deterministic accuracy | 5/5 | 5/5 | — |
| [Live agent tool calls](bench/results/live_agent_tools.json) | 13/13 | — | — |

## Cross-Device Benchmark vs Apple M5 Max (40-Core GPU · 128 GiB)

[Report](bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md) · [Summary JSON](bench/results/m5_horizontal/summary_vs_m5_max_128g.json) · [Raw JSON](bench/results/m5_horizontal/)

**RTX Spark N1X** (Blackwell, 120 GiB) ran `superfast-blackwell` at `ecfa73e` with Qwen4-35B-A3B 1.8-NVFP4 + DFlash2, 64 slots and a 1M physical INT8 KV pool (1,077,248 tokens). **M5 Max** ran Qwen4-35B-A3B Full BF16 LL12 with MTP or DFlash2. The [superfast archive at `a7a6226`](https://github.com/doge-rgb/superfast/tree/a7a6226) covers 512K–1M BF16 KV. Timed runs used 512K physical KV, 1M logical context and eight slots (16 for C16). The 1M physical run measured capacity only.

The same 80 streaming requests ran on both DFlash2 systems. The M5 MTP archive covers the 45 portable requests. Weight precision, engines and cache policies differ. Only the two Code Rename outputs matched exactly across devices.

| Single stream · output tokens | RTX Spark NVFP4 (DFlash2) | M5 Max BF16 LL12 (MTP) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs MTP / vs DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C1` Chinese 400 · TTFT, ms | **61.39** | 187.94 | 186.93 | 3.06× / 3.04× |
| `llm/C1` Chinese 400 · E2E (decode), tok/s | **80.64** (81.49) | 53.82 (55.08) | 54.00 (55.26) | 1.50× / 1.49× |
| `sf/C1` English 256 · TTFT, ms | **76.33** | 242.23 | 262.43 | 3.17× / 3.44× |
| `sf/C1` English 256 · E2E (decode), tok/s | **94.59** (97.00) | 54.05 (56.74) | 53.72 (56.63) | 1.75× / 1.76× |
| Story · 256 · first TTFT, ms | **62.27** | 95.47 | 95.63 | 1.53× / 1.54× |
| Story · 256 · E2E, tok/s | **81.52** | 52.99 | 47.82 | 1.54× / 1.70× |
| Story · 256 · decode, tok/s | **81.26** | 53.39 | 48.50 | 1.52× / 1.68× |
| Code Rename · 597 (EOS) · first TTFT, ms | **348.29** | 1,299.03 | 1,263.46 | 3.73× / 3.63× |
| Code Rename · 597 (EOS) · E2E, tok/s | **485.34** | 172.84 | 181.80 | 2.81× / 2.67× |
| Code Rename · 597 (EOS) · decode, tok/s | **548.44** | 209.68 | 218.44 | 2.62× / 2.51× |

**TTFT** ends at the first nonempty delta. **E2E** counts output tokens per second from batch release through the final stream. Story and Code Rename show first TTFT and median rates over three and two runs respectively. All Code Rename runs stopped naturally at 597 tokens. Speedups use the unrounded leading values, Spark ÷ M5 for rates and M5 ÷ Spark for time. A dash marks unavailable data.

| Concurrent · batch E2E (Σ decode) and median TTFT | RTX Spark NVFP4 (DFlash2) | M5 Max BF16 LL12 (MTP) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs MTP / vs DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C2` Chinese · E2E (Σ), tok/s | **128.73** (130.38) | 71.65 (74.48) | 65.16 (74.48) | 1.80× / 1.98× |
| `llm/C2` · TTFT, ms | **70.16** | 111.11 | 106.21 | 1.58× / 1.51× |
| `llm/C4` Chinese · E2E (Σ), tok/s | **167.71** (172.04) | 87.87 (90.70) | 86.59 (89.36) | 1.91× / 1.94× |
| `llm/C4` · TTFT, ms | **55.02** | 111.73 | 110.41 | 2.03× / 2.01× |
| `llm/C8` Chinese · E2E (Σ), tok/s | **217.99** (238.73) | 107.27 (112.75) | 107.42 (112.54) | 2.03× / 2.03× |
| `llm/C8` · TTFT, ms | 249.33 | 207.72 | **126.29** | 0.83× / 0.51× |
| `llm/C16` Chinese · E2E (Σ), tok/s | **304.85** (341.43) | — | 130.38 (137.16) | — / 2.34× |
| `llm/C16` · TTFT, ms | **447.21** | — | 758.82 | — / 1.70× |
| `sf/C2` Mixed · E2E (Σ), tok/s | **105.22** (118.46) | 67.89 (69.92) | 57.19 (66.26) | 1.55× / 1.84× |
| `sf/C2` · TTFT, ms | **37.05** | 103.83 | 111.45 | 2.80× / 3.01× |
| `sf/C4` Mixed · E2E (Σ), tok/s | **140.87** (162.93) | 88.68 (90.33) | 88.09 (89.77) | 1.59× / 1.60× |
| `sf/C4` · TTFT, ms | 134.78 | **122.75** | 129.47 | 0.91× / 0.96× |
| `sf/C8` Mixed · E2E (Σ), tok/s | **191.02** (223.67) | 101.64 (104.53) | 102.12 (105.10) | 1.88× / 1.87× |
| `sf/C8` · TTFT, ms | **156.37** | 264.58 | 275.25 | 1.69× / 1.76× |
| `sf/C16` Mixed · E2E (Σ), tok/s | **252.51** (298.11) | — | 115.77 (123.56) | — / 2.18× |
| `sf/C16` · TTFT, ms | **526.78** | — | 1,621.33 | — / 3.08× |

Each `llm` stream generates 400 tokens and each `sf` stream 256. C1 through C8 reuse earlier prompts. C16 starts on a fresh server. Σ sums per-stream decode estimates between the first and last visible deltas.

| Long context · TTFT, ms (cold prefill, tok/s) · cached/prompt | RTX Spark NVFP4 (DFlash2) | M5 Max BF16 LL12 (MTP) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs MTP / vs DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| 7.5K · cold | **3,177.30** (2,384.10) · 0/7,575 | 7,769.74 (974.94) · 0/7,575 | 7,984.18 (948.75) · 0/7,575 | 2.45× / 2.51× |
| 29.3K · cold | **10,072.48** (2,916.16) · 0/29,373 | 31,456.43 (933.77) · 0/29,373 | 32,190.36 (912.48) · 0/29,373 | 3.12× / 3.20× |
| 127.5K · cold | **49,171.71** (2,593.24) · 0/127,514 | — | 159,703.61 (798.44) · 0/127,514 | — / 3.25× |
| 29.3K · exact repeat | **1.74** · 29,396/29,396 | 4.33 · 29,396/29,396 | 4.31 · 29,396/29,396 | 2.50× / 2.48× |
| 127.5K · exact repeat | 4.06 · 127,514/127,514 | — | **3.67** · 127,514/127,514 | — / 0.90× |
| 7.5K · changed question | **62.54** · 7,555/7,579 | 403.86 · 7,488/7,579 | 368.14 · 7,488/7,579 | 6.46× / 5.89× |
| 29.3K · changed question · `reask` | **56.60** · 29,353/29,377 | 294.31 · 29,312/29,377 | 325.58 · 29,312/29,377 | 5.20× / 5.75× |
| 29.3K · changed question · `change_1` | **55.97** · 29,372/29,393 | 343.40 · 29,312/29,393 | 355.71 · 29,312/29,393 | 6.14× / 6.36× |
| 29.3K · changed question · `change_2` | **55.28** · 29,372/29,395 | 340.97 · 29,312/29,395 | 343.05 · 29,312/29,395 | 6.17× / 6.21× |
| 127.5K · changed question | **64.76** · 127,488/127,514 | — | 325.30 · 127,424/127,514 | — / 5.02× |
| 29.3K · follow-up | **59.71** · 29,396/29,427 | 166.63 · 29,396/29,427 | 167.71 · 29,396/29,427 | 2.79× / 2.81× |

Cold prefill divides uncached input tokens by TTFT in seconds. Each fraction shows server-reported `cached_tokens / prompt_tokens`.

- The 7.5K cold and changed questions use `7500@0`. The M5 7.5K repeat used Python source from `core` (`llm/8000/warm`), outside the portable comparison.
- The 29.3K cold and `reask` rows use `29300@30000`. The repeat, `change_1`, `change_2` and follow-up use `29300@400000`.

| Startup and memory | RTX Spark NVFP4 (DFlash2) | M5 Max BF16 LL12 (MTP) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs MTP / vs DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `portable` · launch to `/health` 200, s | 9.06 | **4.42** | 4.45 | 0.49× / 0.49× |
| `c16` · launch to `/health` 200, s | **1.43** | — | 4.40 | — / 3.08× |
| `long128` · launch to `/health` 200, s | **1.43** | — | 3.16 | — / 2.20× |
| Peak RSS, GiB | 56.46 / 53.41 / 56.76 | 64.76 / — / — | 65.83 / 57.37 / 66.34 | — |
| Peak GPU, GiB | 45.69 / 45.71 / 45.68 | — | — | — |
| Peak UMA increase, GiB | 45.77 / 45.26 / 45.02 | — | — | — |
| Metal buffers · 512K KV, GiB | — | 76.61 / — / — | 77.35 / 77.97 / 77.35 | — |
| Metal buffers · 1M KV, GiB | — | 89.33 | 90.07 | — |

Memory triples follow **portable / c16 / long128** order. The first M5 figures cover the full `core` run. Startup ends at the first loaded HTTP 200. Each suite used a fresh process with OS file caches retained. GPU usage, system-wide UMA increases, RSS and Metal buffer allocations overlap and use different accounting.

## Core Optimizations over Basalt

1. **Shared 1M KV pool**
   The 64 slots share `1,077,248` tokens of physical INT8 KV storage in 64-token pages. Idle slots retain just two pages each, so one request can use the full context window.
2. **Prefix caching for document Q&A**
   The engine checkpoints GDN state and copy-on-write QSA pages before a question or at a turn boundary. Exact repeats reuse the final hidden vector or the full target’s saved greedy result.
3. **Tensor Core prefill**
   The GPU packs HC8 into FP16 tiles and caches INT8 attention projections for prefill above 256 rows. Verification and shorter slices retain Q6_K. From 512 rows, BF16 residuals and expert outputs reduce memory traffic. Quantization changes rounding. Use `--scalar-order` for the original one-row reductions.
4. **Target-verified DFlash2 and Copy/SAM**
   One DFlash2 block runs across up to 16 slots. When the last 32 tokens fit the compact vocabulary, the draft screens 98,624 rows and rescores candidates in Q8_0. Otherwise it screens the full vocabulary. Copy/SAM proposes up to 31 tokens for edits. The target verifies every proposal against all 248,320 rows.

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
