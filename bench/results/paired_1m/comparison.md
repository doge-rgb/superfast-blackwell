# NVFP4 + DFlash2 at 1M context

One GPU ran each engine separately with `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt`, INT8 KV and a 1,048,576-token context limit. The Superfast pool reported 16,832 physical pages of 64 tokens (1,077,248 tokens) shared across 64 slots. Basalt 0.10.0 granted 64 slots with its default elastic KV pool. The longest prompt below is about 32k tokens. The pool capacity comes from the server counters.

The geometric mean of cold single-stream E2E rates was **1.28×** across 8 generation workloads. Total output divided by total HTTP time was 148.45 vs 124.26 tok/s (1.19×). These summaries exclude repeats, concurrency and document probes.

All 151 measured requests had matching SHA-256 request hashes. 151 had matching prompt token counts, 148 had matching completion token counts and 5 had identical content and reasoning text. The [JSON](comparison.json) includes raw request timings, server flags, checks and hashes.

## Reading the measurements

- Startup runs from process launch to a loaded HTTP health response. Filesystem caches are left intact. Peak memory takes the largest observed increase in system memory use, process-tree RSS or GPU allocation. Samples are taken approximately every 250 ms.
- After one unrelated warm-up, the client sends each workload once with temperature zero and streaming enabled. Only the reasoning workload enables thinking. Cold requests have zero reported cached tokens. Document probes use synthetic technical text and a fixed follow-up transcript. The original and changed questions contain 17 and 16 tokens before chat formatting.
- TTFT ends at the first nonempty content or reasoning event. E2E divides completion tokens by the full HTTP time. Decode divides completion tokens minus one by the first-to-last content or reasoning interval. Cold prefill is prompt tokens divided by TTFT.
- Each concurrent client requests up to 256 tokens with a unique prefix. Wall rate divides all completion tokens by elapsed time across the entire batch. Sum (`sum_e2e_tps`) adds the individual HTTP E2E rates, including queue time. The JSON also records the sum of individual decode rates in `sum_tps`.
- Speedup divides Superfast rates by Basalt rates and inverts the ratio for latency and memory. Both numerator and denominator use unrounded values.

| Workload | superfast-blackwell (1M) | Basalt 0.10.0 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **1.43** | 23.96 | **16.78×** |
| Peak memory, GiB | **53.28** | 67.33 | **1.26×** |
| Story (`C=1`) TTFT, ms | **65.65** | 211.10 | **3.22×** |
| Story (`C=1`) E2E / decode, tok/s | **76.77** / **78.04** | 64.16 / 67.49 | **1.20×** / **1.16×** |
| Story cached repeat TTFT, ms | **2.01** | 76.06 | **37.83×** |
| Short chat (`C=1`) TTFT, ms / E2E, tok/s | **76.85** / **99.53** | 269.64 / 83.03 | **3.51×** / **1.20×** |
| Code rename (`C=1`) cold / cached E2E, tok/s | **395.08** / **528.73** | 214.83 / 251.33 | **1.84×** / **2.10×** |
| Code rename (`C=1`) cold / cached decode, tok/s | **532.06** / **530.08** | 259.02 / 257.90 | **2.05×** / **2.06×** |
| C++20 refactor (`C=1` cold) E2E / decode, tok/s | **368.19** / **523.99** | 209.79 / 267.71 | **1.76×** / **1.96×** |
| New Python (`C=1` cold) E2E / decode, tok/s | **116.44** / **120.17** | 94.84 / 104.09 | **1.23×** / **1.15×** |
| New C++20 (`C=1` cold) E2E / decode, tok/s | **122.74** / **124.67** | 111.06 / 114.79 | **1.11×** / **1.09×** |
| Structured JSON/SQL (`C=1` cold) E2E / decode, tok/s | **121.88** / **124.25** | 104.17 / 108.07 | **1.17×** / **1.15×** |
| Reasoning (`C=1` cold) E2E / decode, tok/s | 178.38 / 182.20 | **183.81** / **193.43** | 0.97× / 0.94× |
| Cold E2E geometric mean (`C=1`), tok/s | **155.70** | 121.80 | **1.28×** |
| `C=1` wall / sum, tok/s | **92.53** / **92.55** | 70.59 / 70.61 | **1.31×** / **1.31×** |
| `C=2` wall / sum, tok/s | **97.64** / 97.82 | 93.59 / **103.82** | **1.04×** / 0.94× |
| `C=4` wall / sum, tok/s | **143.17** / **143.42** | 124.79 / 142.00 | **1.15×** / **1.01×** |
| `C=8` wall / sum, tok/s | **194.02** / **196.84** | 148.81 / 169.72 | **1.30×** / **1.16×** |
| `C=16` wall / sum, tok/s | **233.36** / **235.43** | 173.22 / 193.76 | **1.35×** / **1.22×** |
| `C=32` wall / sum, tok/s | **330.74** / **331.09** | 195.91 / 220.32 | **1.69×** / **1.50×** |
| `C=64` wall / sum, tok/s | **429.75** / **430.41** | 217.19 / 244.16 | **1.98×** / **1.76×** |
| `511` cold / repeat TTFT, ms | **328.59** / **1.17** | 433.90 / 57.68 | **1.32×** / **49.21×** |
| Cold prefill `7.5k` / `29.3k`, tok/s | 2,329.57 / 2,345.32 | **3,424.16** / **3,458.40** | 0.68× / 0.68× |
| Cold prefill `32k`, tok/s | 2,429.99 | **3,396.00** | 0.72× |
| `7.5k` cold TTFT, ms / E2E, tok/s | 3,217.76 / 9.03 | **2,189.15** / **12.44** | 0.68× / 0.73× |
| `7.5k` exact repeat TTFT, ms / E2E, tok/s | **1.42** / **98.13** | 51.39 / 72.77 | **36.32×** / **1.35×** |
| `7.5k` changed question TTFT, ms / E2E, tok/s | **53.36** / **82.82** | 2,157.97 / 12.69 | **40.44×** / **6.53×** |
| `7.5k` follow-up TTFT, ms / E2E, tok/s | **58.92** / **83.32** | 165.21 / 75.78 | **2.80×** / **1.10×** |
| `29.3k` cold TTFT, ms / E2E, tok/s | 12,494.24 / 2.50 | **8,472.99** / **3.58** | 0.68× / 0.70× |
| `29.3k` exact repeat TTFT, ms / E2E, tok/s | **4.06** / **102.64** | 53.42 / 57.16 | **13.16×** / **1.80×** |
| `29.3k` changed question TTFT, ms / E2E, tok/s | **56.89** / **66.89** | 8,435.85 / 3.58 | **148.29×** / **18.68×** |
| `29.3k` follow-up TTFT, ms / E2E, tok/s | **57.99** / **90.69** | 178.38 / 72.09 | **3.08×** / **1.26×** |
| `32k` cold TTFT, ms / E2E, tok/s | 13,485.22 / 2.32 | **9,649.29** / **3.19** | 0.72× / 0.73× |
| `32k` exact repeat TTFT, ms / E2E, tok/s | **1.69** / **91.14** | 53.50 / 75.62 | **31.60×** / **1.21×** |
| `32k` changed question TTFT, ms / E2E, tok/s | **53.60** / **80.64** | 9,988.23 / 3.10 | **186.34×** / **25.99×** |
| `32k` follow-up TTFT, ms / E2E, tok/s | **62.90** / **95.92** | 175.93 / 66.07 | **2.80×** / **1.45×** |
| Deterministic accuracy | 5/5 | 5/5 | — |

## Single-stream token counts

Each pair gives Superfast followed by Basalt.

| Request | Prompt | Cached | Completion | TTFT, ms | E2E, tok/s | Decode, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `story` | 42 / 42 | 0 / 0 | 256 / 256 | 65.65 / 211.10 | 76.77 / 64.16 | 78.04 / 67.49 |
| `story_repeat` | 42 / 42 | 42 / 37 | 256 / 256 | 2.01 / 76.06 | 78.98 / 69.25 | 78.75 / 70.44 |
| `short_chat` | 60 / 60 | 0 / 0 | 256 / 256 | 76.85 / 269.64 | 99.53 / 83.03 | 102.36 / 90.68 |
| `rename` | 659 / 659 | 0 / 0 | 597 / 598 | 389.08 / 477.67 | 395.08 / 214.83 | 532.06 / 259.02 |
| `rename_repeat` | 659 / 659 | 659 / 654 | 597 / 598 | 1.79 / 62.78 | 528.73 / 251.33 | 530.08 / 257.90 |
| `refactor` | 465 / 465 | 0 / 0 | 392 / 393 | 316.93 / 407.17 | 368.19 / 209.79 | 523.99 / 267.71 |
| `python` | 58 / 58 | 0 / 0 | 256 / 256 | 75.53 / 248.18 | 116.44 / 94.84 | 120.17 / 104.09 |
| `long_code` | 91 / 91 | 0 / 0 | 768 / 768 | 102.67 / 232.92 | 122.74 / 111.06 | 124.67 / 114.79 |
| `structured_json_sql` | 112 / 112 | 0 / 0 | 640 / 640 | 106.81 / 230.08 | 121.88 / 104.17 | 124.25 / 108.07 |
| `reasoning` | 88 / 88 | 0 / 0 | 768 / 768 | 92.65 / 211.96 | 178.38 / 183.81 | 182.20 / 193.43 |
| `512_cold` | 511 / 511 | 0 / 0 | 32 / 32 | 328.59 / 433.90 | 43.09 / 35.04 | 75.23 / 64.86 |
| `512_repeat` | 511 / 511 | 511 / 506 | 32 / 32 | 1.17 / 57.68 | 80.00 / 61.43 | 78.03 / 67.11 |
| `7.5k_cold` | 7496 / 7496 | 0 / 0 | 32 / 32 | 3217.76 / 2189.15 | 9.03 / 12.44 | 95.69 / 81.06 |
| `7.5k_repeat` | 7496 / 7496 | 7496 / 7491 | 32 / 32 | 1.42 / 51.39 | 98.13 / 72.77 | 95.97 / 80.19 |
| `7.5k_changed` | 7495 / 7495 | 7472 / 0 | 32 / 32 | 53.36 / 2157.97 | 82.82 / 12.69 | 94.11 / 85.53 |
| `7.5k_follow` | 7527 / 7527 | 7496 / 7495 | 32 / 32 | 58.92 / 165.21 | 83.32 / 75.78 | 95.88 / 121.43 |
| `29.3k_cold` | 29303 / 29303 | 0 / 0 | 32 / 32 | 12494.24 / 8472.99 | 2.50 / 3.58 | 101.46 / 68.64 |
| `29.3k_repeat` | 29303 / 29303 | 29303 / 29298 | 32 / 32 | 4.06 / 53.42 | 102.64 / 57.16 | 101.25 / 61.41 |
| `29.3k_changed` | 29302 / 29302 | 29279 / 0 | 32 / 32 | 56.89 / 8435.85 | 66.89 / 3.58 | 74.02 / 62.18 |
| `29.3k_follow` | 29334 / 29334 | 29303 / 29302 | 32 / 32 | 57.99 / 178.38 | 90.69 / 72.09 | 106.22 / 117.17 |
| `32k_cold` | 32769 / 32769 | 0 / 0 | 32 / 32 | 13485.22 / 9649.29 | 2.32 / 3.19 | 94.14 / 83.85 |
| `32k_repeat` | 32769 / 32769 | 32769 / 32764 | 32 / 32 | 1.69 / 53.50 | 91.14 / 75.62 | 89.16 / 84.14 |
| `32k_changed` | 32768 / 32768 | 32745 / 0 | 32 / 32 | 53.60 / 9988.23 | 80.64 / 3.10 | 91.17 / 95.27 |
| `32k_follow` | 32800 / 32800 | 32769 / 32768 | 32 / 32 | 62.90 / 175.93 | 95.92 / 66.07 | 116.06 / 100.78 |

## Concurrent requests including the single-slot baseline

Basalt with one slot ran the same 127 concurrent requests. Each cell shows batch wall rate, sum of HTTP E2E rates and sum of pure decode rates in tok/s. Decode rates exclude time queued behind other clients.

| Clients | Superfast, 64 slots | Basalt, 64 slots | Basalt, one slot |
| --- | ---: | ---: | ---: |
| 1 | 92.53 / 92.55 / 95.38 | 70.59 / 70.61 / 76.36 | 67.17 / 67.19 / 72.09 |
| 2 | 97.64 / 97.82 / 99.98 | 93.59 / 103.82 / 111.74 | 67.60 / 94.77 / 147.76 |
| 4 | 143.17 / 143.42 / 146.57 | 124.79 / 142.00 / 157.53 | 74.88 / 169.46 / 334.34 |
| 8 | 194.02 / 196.84 / 202.12 | 148.81 / 169.72 / 186.59 | 76.97 / 185.84 / 689.52 |
| 16 | 233.36 / 235.43 / 243.25 | 173.22 / 193.76 / 212.77 | 80.80 / 304.09 / 1453.86 |
| 32 | 330.74 / 331.09 / 345.66 | 195.91 / 220.32 / 241.79 | 80.17 / 331.90 / 2925.23 |
| 64 | 429.75 / 430.41 / 451.71 | 217.19 / 244.16 / 267.93 | 77.72 / 375.40 / 5888.21 |

## Repeat latency and target parity

The separate [repeat probe](repeats.json) starts each 64-slot server again and uses the same Story and 29.3k prompts with an eight-token output limit. After one priming request per prompt, it records 20 HTTP repeats, the median, nearest-rank p95 and maximum TTFT. These measurements do not replace the first repeat in the table.

The [greedy parity checks](parity.json) compare Superfast against its own one-row target with the prompt cache cleared. Different engines can produce different greedy text. See the [reproduction steps](../../../README.md#reproduce-benchmarks) for these checks.

## Reproduction

Set `SF_MODEL` and `BASALT_BIN` if the defaults do not match your installation. Run from the repository root on an idle GPU. The harness starts and stops its own servers.

```sh
source scripts/env_cuda.sh
python3 -B bench/bench_1m_vs_basalt.py
python3 -B bench/bench_1m_vs_basalt.py --run repeats
```
