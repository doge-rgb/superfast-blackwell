# NVFP4 + DFlash2 at 1M context

One GPU ran each engine separately with `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt`, INT8 KV and a 1,048,576-token context limit. The Superfast pool reported 16,832 physical pages of 64 tokens (1,077,248 tokens) shared across 64 slots. Basalt 0.10.0 granted 64 slots with its default elastic KV pool. The longest prompt below is about 32k tokens. The pool capacity comes from the server counters.

The geometric mean of cold single-stream E2E rates was **1.34×** across 8 generation workloads. Total output divided by total HTTP time was 154.82 vs 124.26 tok/s (1.25×). These summaries exclude repeats, concurrency and document probes.

All 151 measured requests had matching SHA-256 request hashes. 151 had matching prompt token counts, 148 had matching completion token counts and 6 had identical content and reasoning text. The [JSON](comparison.json) includes raw request timings, server flags, checks and hashes.

## Reading the measurements

- Startup runs from process launch to a loaded HTTP health response. Filesystem caches are left intact. Peak memory takes the largest observed increase in system memory use, process-tree RSS or GPU allocation. Samples are taken approximately every 250 ms.
- After one unrelated warm-up, the client sends each workload once with temperature zero and streaming enabled. Only the reasoning workload enables thinking. Cold requests have zero reported cached tokens. Document probes use synthetic technical text and a fixed follow-up transcript. The original and changed questions contain 17 and 16 tokens before chat formatting.
- TTFT ends at the first nonempty content or reasoning event. E2E divides completion tokens by the full HTTP time. Decode divides completion tokens minus one by the first-to-last content or reasoning interval. Cold prefill is prompt tokens divided by TTFT.
- Each concurrent client requests up to 256 tokens with a unique prefix. Wall rate divides all completion tokens by elapsed time across the entire batch. Sum (`sum_e2e_tps`) adds the individual HTTP E2E rates, including queue time. The JSON also records the sum of individual decode rates in `sum_tps`.
- Speedup divides Superfast rates by Basalt rates and inverts the ratio for latency and memory. Both numerator and denominator use unrounded values.

| Workload | superfast-blackwell (1M) | Basalt 0.10.0 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **1.43** | 23.96 | **16.70×** |
| Peak memory, GiB | **55.55** | 67.33 | **1.21×** |
| Story (`C=1`) TTFT, ms | **63.74** | 211.10 | **3.31×** |
| Story (`C=1`) E2E / decode, tok/s | **76.49** / **77.71** | 64.16 / 67.49 | **1.19×** / **1.15×** |
| Story cached repeat TTFT, ms | **1.49** | 76.06 | **51.08×** |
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
| `29.3k` changed question TTFT, ms / E2E, tok/s | **55.60** / **66.38** | 8,435.85 / 3.58 | **151.73×** / **18.54×** |
| `29.3k` follow-up TTFT, ms / E2E, tok/s | **60.79** / **90.56** | 178.38 / 72.09 | **2.93×** / **1.26×** |
| `32k` cold TTFT, ms / E2E, tok/s | 12,118.62 / 2.54 | **9,649.29** / **3.19** | 0.80× / 0.80× |
| `32k` exact repeat TTFT, ms / E2E, tok/s | **4.07** / 69.56 | 53.50 / **75.62** | **13.14×** / 0.92× |
| `32k` changed question TTFT, ms / E2E, tok/s | **61.90** / **77.74** | 9,988.23 / 3.10 | **161.35×** / **25.06×** |
| `32k` follow-up TTFT, ms / E2E, tok/s | **63.37** / **80.25** | 175.93 / 66.07 | **2.78×** / **1.21×** |
| Deterministic accuracy | 5/5 | 5/5 | — |

## Single-stream token counts

Each pair gives Superfast followed by Basalt.

| Request | Prompt | Cached | Completion | TTFT, ms | E2E, tok/s | Decode, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `story` | 42 / 42 | 0 / 0 | 256 / 256 | 63.74 / 211.10 | 76.49 / 64.16 | 77.71 / 67.49 |
| `story_repeat` | 42 / 42 | 42 / 37 | 256 / 256 | 1.49 / 76.06 | 82.33 / 69.25 | 82.06 / 70.44 |
| `short_chat` | 60 / 60 | 0 / 0 | 256 / 256 | 72.51 / 269.64 | 105.82 / 83.03 | 108.78 / 90.68 |
| `rename` | 659 / 659 | 0 / 0 | 597 / 598 | 322.98 / 477.67 | 447.01 / 214.83 | 589.95 / 259.02 |
| `rename_repeat` | 659 / 659 | 659 / 654 | 597 / 598 | 2.63 / 62.78 | 534.45 / 251.33 | 535.58 / 257.90 |
| `refactor` | 465 / 465 | 0 / 0 | 392 / 393 | 303.40 / 407.17 | 381.34 / 209.79 | 540.28 / 267.71 |
| `python` | 58 / 58 | 0 / 0 | 256 / 256 | 74.12 / 248.18 | 116.43 / 94.84 | 120.11 / 104.09 |
| `long_code` | 91 / 91 | 0 / 0 | 768 / 768 | 100.28 / 232.92 | 128.13 / 111.06 | 130.17 / 114.79 |
| `structured_json_sql` | 112 / 112 | 0 / 0 | 640 / 640 | 98.73 / 230.08 | 125.71 / 104.17 | 128.07 / 108.07 |
| `reasoning` | 88 / 88 | 0 / 0 | 768 / 768 | 97.57 / 211.96 | 192.45 / 183.81 | 197.10 / 193.43 |
| `512_cold` | 511 / 511 | 0 / 0 | 32 / 32 | 272.05 / 433.90 | 49.79 / 35.04 | 83.99 / 64.86 |
| `512_repeat` | 511 / 511 | 511 / 506 | 32 / 32 | 3.01 / 57.68 | 87.73 / 61.43 | 85.94 / 67.11 |
| `7.5k_cold` | 7496 / 7496 | 0 / 0 | 32 / 32 | 2562.95 / 2189.15 | 10.91 / 12.44 | 84.81 / 81.06 |
| `7.5k_repeat` | 7496 / 7496 | 7496 / 7491 | 32 / 32 | 1.11 / 51.39 | 90.77 / 72.77 | 88.63 / 80.19 |
| `7.5k_changed` | 7495 / 7495 | 7472 / 0 | 32 / 32 | 55.44 / 2157.97 | 71.94 / 12.69 | 79.97 / 85.53 |
| `7.5k_follow` | 7527 / 7527 | 7496 / 7495 | 32 / 32 | 57.11 / 165.21 | 101.98 / 75.78 | 122.32 / 121.43 |
| `29.3k_cold` | 29303 / 29303 | 0 / 0 | 32 / 32 | 9701.50 / 8472.99 | 3.18 / 3.58 | 84.05 / 68.64 |
| `29.3k_repeat` | 29303 / 29303 | 29303 / 29298 | 32 / 32 | 2.02 / 53.42 | 81.99 / 57.16 | 80.14 / 61.41 |
| `29.3k_changed` | 29302 / 29302 | 29279 / 0 | 32 / 32 | 55.60 / 8435.85 | 66.38 / 3.58 | 73.19 / 62.18 |
| `29.3k_follow` | 29334 / 29334 | 29303 / 29302 | 32 / 32 | 60.79 / 178.38 | 90.56 / 72.09 | 106.88 / 117.17 |
| `32k_cold` | 32769 / 32769 | 0 / 0 | 32 / 32 | 12118.62 / 9649.29 | 2.54 / 3.19 | 67.49 / 83.85 |
| `32k_repeat` | 32769 / 32769 | 32769 / 32764 | 32 / 32 | 4.07 / 53.50 | 69.56 / 75.62 | 68.50 / 84.14 |
| `32k_changed` | 32768 / 32768 | 32745 / 0 | 32 / 32 | 61.90 / 9988.23 | 77.74 / 3.10 | 89.45 / 95.27 |
| `32k_follow` | 32800 / 32800 | 32769 / 32768 | 32 / 32 | 63.37 / 175.93 | 80.25 / 66.07 | 93.47 / 100.78 |

## Concurrent requests including the single-slot baseline

Basalt with one slot ran the same 127 concurrent requests. Each cell shows batch wall rate, sum of HTTP E2E rates and sum of pure decode rates in tok/s. Decode rates exclude time queued behind other clients.

| Clients | Superfast, 64 slots | Basalt, 64 slots | Basalt, one slot |
| --- | ---: | ---: | ---: |
| 1 | 78.02 / 78.05 / 80.09 | 70.59 / 70.61 / 76.36 | 67.17 / 67.19 / 72.09 |
| 2 | 101.66 / 105.45 / 108.03 | 93.59 / 103.82 / 111.74 | 67.60 / 94.77 / 147.76 |
| 4 | 131.71 / 141.40 / 144.72 | 124.79 / 142.00 / 157.53 | 74.88 / 169.46 / 334.34 |
| 8 | 189.56 / 214.33 / 223.14 | 148.81 / 169.72 / 186.59 | 76.97 / 185.84 / 689.52 |
| 16 | 247.33 / 284.91 / 295.49 | 173.22 / 193.76 / 212.77 | 80.80 / 304.09 / 1453.86 |
| 32 | 340.91 / 341.50 / 354.56 | 195.91 / 220.32 / 241.79 | 80.17 / 331.90 / 2925.23 |
| 64 | 424.52 / 425.02 / 445.32 | 217.19 / 244.16 / 267.93 | 77.72 / 375.40 / 5888.21 |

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
