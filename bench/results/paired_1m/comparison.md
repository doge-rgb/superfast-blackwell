# NVFP4 + DFlash2 at 1M context

One GPU ran each engine separately with `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt`, INT8 KV and a 1,048,576-token context limit. The Superfast pool reported 16,832 physical pages of 64 tokens (1,077,248 tokens) shared across 64 slots. Basalt 0.10.0 granted 64 slots with its default elastic KV pool. The longest prompt below is about 32k tokens. The pool capacity comes from the server counters.

The geometric mean of cold single-stream E2E rates was **1.73×** across 8 generation workloads. Total output divided by total HTTP time was 198.08 vs 124.26 tok/s (1.59×). These summaries exclude repeats, concurrency and document probes.

All 151 measured requests had matching SHA-256 request hashes. 151 had matching prompt token counts, 148 had matching completion token counts and 4 had identical content and reasoning text. The [JSON](comparison.json) includes raw request timings, server flags, checks and hashes.

## Reading the measurements

- Startup runs from process launch to a loaded HTTP health response. Filesystem caches are left intact. Peak memory takes the largest observed increase in system memory use, process-tree RSS or GPU allocation. Samples are taken approximately every 250 ms.
- After one unrelated warm-up, the client sends each workload once with temperature zero and streaming enabled. Only the reasoning workload enables thinking. Cold requests have zero reported cached tokens. Document probes use synthetic technical text and a fixed follow-up transcript. The original and changed questions contain 17 and 16 tokens before chat formatting.
- TTFT ends at the first nonempty content or reasoning event. E2E divides completion tokens by the full HTTP time. Decode divides completion tokens minus one by the first-to-last content or reasoning interval. Cold prefill is prompt tokens divided by TTFT.
- Each concurrent client requests up to 256 tokens with a unique prefix. Wall rate divides all completion tokens by elapsed time across the entire batch. Sum (`sum_e2e_tps`) adds the individual HTTP E2E rates, including queue time. The JSON also records the sum of individual decode rates in `sum_tps`.
- Speedup divides Superfast rates by Basalt rates and inverts the ratio for latency and memory. Both numerator and denominator use unrounded values.

| Workload | superfast-blackwell (1M) | Basalt 0.10.0 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **1.63** | 23.96 | **14.69×** |
| Peak memory, GiB | **57.04** | 67.33 | **1.18×** |
| Story (`C=1`) TTFT, ms | **58.98** | 211.10 | **3.58×** |
| Story (`C=1`) E2E / decode, tok/s | **98.53** / **100.53** | 64.16 / 67.49 | **1.54×** / **1.49×** |
| Story cached repeat TTFT, ms | **1.73** | 76.06 | **43.86×** |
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
| `29.3k` changed question TTFT, ms / E2E, tok/s | **44.49** / **112.22** | 8,435.85 / 3.58 | **189.63×** / **31.34×** |
| `29.3k` follow-up TTFT, ms / E2E, tok/s | **53.42** / **112.33** | 178.38 / 72.09 | **3.34×** / **1.56×** |
| `32k` cold TTFT, ms / E2E, tok/s | **8,074.44** / **3.81** | 9,649.29 / 3.19 | **1.20×** / **1.19×** |
| `32k` exact repeat TTFT, ms / E2E, tok/s | **3.09** / **95.99** | 53.50 / 75.62 | **17.33×** / **1.27×** |
| `32k` changed question TTFT, ms / E2E, tok/s | **45.92** / **105.17** | 9,988.23 / 3.10 | **217.52×** / **33.90×** |
| `32k` follow-up TTFT, ms / E2E, tok/s | **56.81** / **102.65** | 175.93 / 66.07 | **3.10×** / **1.55×** |
| Deterministic accuracy | 5/5 | 5/5 | — |

## Single-stream token counts

Each pair gives Superfast followed by Basalt.

| Request | Prompt | Cached | Completion | TTFT, ms | E2E, tok/s | Decode, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `story` | 42 / 42 | 0 / 0 | 256 / 256 | 58.98 / 211.10 | 98.53 / 64.16 | 100.53 / 67.49 |
| `story_repeat` | 42 / 42 | 42 / 37 | 256 / 256 | 1.73 / 76.06 | 99.62 / 69.25 | 99.33 / 70.44 |
| `short_chat` | 60 / 60 | 0 / 0 | 256 / 256 | 67.84 / 269.64 | 124.27 / 83.03 | 128.13 / 90.68 |
| `rename` | 659 / 659 | 0 / 0 | 597 / 598 | 226.77 / 477.67 | 588.58 / 214.83 | 758.42 / 259.02 |
| `rename_repeat` | 659 / 659 | 659 / 654 | 597 / 598 | 2.16 / 62.78 | 755.23 / 251.33 | 757.61 / 257.90 |
| `refactor` | 465 / 465 | 0 / 0 | 392 / 393 | 205.46 / 407.17 | 540.94 / 209.79 | 755.67 / 267.71 |
| `python` | 58 / 58 | 0 / 0 | 256 / 256 | 64.51 / 248.18 | 153.86 / 94.84 | 159.54 / 104.09 |
| `long_code` | 91 / 91 | 0 / 0 | 768 / 768 | 85.97 / 232.92 | 165.95 / 111.06 | 168.93 / 114.79 |
| `structured_json_sql` | 112 / 112 | 0 / 0 | 640 / 640 | 88.29 / 230.08 | 160.36 / 104.17 | 163.79 / 108.07 |
| `reasoning` | 88 / 88 | 0 / 0 | 768 / 768 | 81.69 / 211.96 | 241.82 / 183.81 | 248.02 / 193.43 |
| `512_cold` | 511 / 511 | 0 / 0 | 32 / 32 | 210.80 / 433.90 | 61.63 / 35.04 | 101.04 / 64.86 |
| `512_repeat` | 511 / 511 | 511 / 506 | 32 / 32 | 2.08 / 57.68 | 102.44 / 61.43 | 100.52 / 67.11 |
| `7.5k_cold` | 7496 / 7496 | 0 / 0 | 32 / 32 | 1877.80 / 2189.15 | 14.73 / 12.44 | 105.66 / 81.06 |
| `7.5k_repeat` | 7496 / 7496 | 7496 / 7491 | 32 / 32 | 2.39 / 51.39 | 107.83 / 72.77 | 105.79 / 80.19 |
| `7.5k_changed` | 7495 / 7495 | 7472 / 0 | 32 / 32 | 43.11 / 2157.97 | 93.99 / 12.69 | 105.25 / 85.53 |
| `7.5k_follow` | 7527 / 7527 | 7496 / 7495 | 32 / 32 | 52.81 / 165.21 | 107.82 / 75.78 | 128.51 / 121.43 |
| `29.3k_cold` | 29303 / 29303 | 0 / 0 | 32 / 32 | 7131.04 / 8472.99 | 4.31 / 3.58 | 109.51 / 68.64 |
| `29.3k_repeat` | 29303 / 29303 | 29303 / 29298 | 32 / 32 | 2.32 / 53.42 | 110.17 / 57.16 | 108.16 / 61.41 |
| `29.3k_changed` | 29302 / 29302 | 29279 / 0 | 32 / 32 | 44.49 / 8435.85 | 112.22 / 3.58 | 130.02 / 62.18 |
| `29.3k_follow` | 29334 / 29334 | 29303 / 29302 | 32 / 32 | 53.42 / 178.38 | 112.33 / 72.09 | 135.34 / 117.17 |
| `32k_cold` | 32769 / 32769 | 0 / 0 | 32 / 32 | 8074.44 / 9649.29 | 3.81 / 3.19 | 93.90 / 83.85 |
| `32k_repeat` | 32769 / 32769 | 32769 / 32764 | 32 / 32 | 3.09 / 53.50 | 95.99 / 75.62 | 94.30 / 84.14 |
| `32k_changed` | 32768 / 32768 | 32745 / 0 | 32 / 32 | 45.92 / 9988.23 | 105.17 / 3.10 | 121.44 / 95.27 |
| `32k_follow` | 32800 / 32800 | 32769 / 32768 | 32 / 32 | 56.81 / 175.93 | 102.65 / 66.07 | 123.01 / 100.78 |

## Concurrent requests including the single-slot baseline

Basalt with one slot ran the same 127 concurrent requests. Each cell shows batch wall rate, sum of HTTP E2E rates and sum of pure decode rates in tok/s. Decode rates exclude time queued behind other clients.

| Clients | Superfast, 64 slots | Basalt, 64 slots | Basalt, one slot |
| --- | ---: | ---: | ---: |
| 1 | 125.61 / 125.70 / 129.97 | 70.59 / 70.61 / 76.36 | 67.17 / 67.19 / 72.09 |
| 2 | 155.86 / 164.66 / 170.31 | 93.59 / 103.82 / 111.74 | 67.60 / 94.77 / 147.76 |
| 4 | 210.94 / 231.52 / 239.15 | 124.79 / 142.00 / 157.53 | 74.88 / 169.46 / 334.34 |
| 8 | 263.18 / 341.92 / 359.98 | 148.81 / 169.72 / 186.59 | 76.97 / 185.84 / 689.52 |
| 16 | 388.77 / 389.76 / 405.08 | 173.22 / 193.76 / 212.77 | 80.80 / 304.09 / 1453.86 |
| 32 | 519.08 / 520.14 / 544.07 | 195.91 / 220.32 / 241.79 | 80.17 / 331.90 / 2925.23 |
| 64 | 632.49 / 633.68 / 667.77 | 217.19 / 244.16 / 267.93 | 77.72 / 375.40 / 5888.21 |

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
