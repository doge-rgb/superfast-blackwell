# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T05:53:11Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T05:48:35Z`)
- `superfast-blackwell` used `--max-running 32` and reported 32 active slots.
- `basalt-v0.10.0` used `--max-running 1` and reported 1 active slots.
- Concurrency counts simultaneous clients. Server admission limits may differ.
- Ready time ends at HTTP 200 with `/health` reporting `loaded=true`.
- Peak memory is the largest of sampled RSS, GPU usage and system memory delta.
- Cached throughput divides the entire prompt length by TTFT, including reused tokens.

## Single-stream end-to-end and decode speed / 单流端到端出字速度与解码对比

E2E divides generated tokens by HTTP wall time from request start through stream completion, including TTFT. Aggregate E2E divides total tokens by total wall time. Rates in tok/s, TTFT in ms.

| Workload | superfast-blackwell E2E | basalt-v0.10.0 E2E | E2E ratio | superfast-blackwell decode | basalt-v0.10.0 decode | Decode ratio | superfast-blackwell TTFT | basalt-v0.10.0 TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `short_chat` | **86.02** | 74.91 | 1.15× | 88.23 | 88.19 | 1.00× | 82.33 | 525.52 |
| `long_code` | **112.37** | 107.94 | 1.04× | 113.99 | 112.60 | 1.01× | 103.00 | 303.08 |
| `structured_json_sql` | **110.08** | 102.78 | 1.07× | 111.99 | 108.62 | 1.03× | 105.62 | 343.68 |
| `reasoning` | **173.95** | 174.88 | 0.99× | 177.50 | 188.39 | 0.94× | 92.49 | 319.26 |
| `long_ctx_12k_decode` | **41.88** | 50.67 | 0.83× | 74.88 | 79.56 | 0.94× | 5397.77 | 3681.87 |
| Geometric mean | **95.04** | 94.06 | 1.01× | 108.40 | 110.08 | 0.98× | N/A | N/A |
| Aggregate | **91.25** | 94.19 | 0.97× | N/A | N/A | N/A | N/A | N/A |

### Time available at 2× baseline E2E / 两倍端到端速度的耗时预算

The projection holds candidate output length, step count and time outside decode (TTFT and HTTP overhead) fixed. Tokens per step exclude the first token. A dash means the fixed time alone consumes the whole budget.

| Workload | Tokens/step | Measured ms/step | Fixed ms | Target total ms | Target ms/step |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 2.68 | 30.42 | 85.91 | 1708.69 | 17.08 |
| `long_code` | 3.55 | 31.15 | 105.73 | 3557.67 | 15.98 |
| `structured_json_sql` | 3.92 | 35.00 | 108.26 | 3113.37 | 18.44 |
| `reasoning` | 6.04 | 34.03 | 93.87 | 2195.82 | 16.55 |
| `long_ctx_12k_decode` | 2.39 | 31.89 | 5399.90 | 5052.47 | — |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.56 s** | 23.65 s | **2.76x** |
| Peak Memory (GiB) | **38.37 GiB** (RSS 38.37 / GPU 31.14) | 56.89 GiB (RSS 55.73 / GPU 23.26) | **-18.52 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 339.33 | 429.63 | **1629.7** | 1287.1 | **1.27x** |
| 512 | `prefix_cached` | 51.51 | 528.21 | **10483.6** | 1022.3 | **10.25x** |
| 4096 | `cold` | 1581.07 | 1377.10 | **2591.9** | 2975.8 | **0.87x** |
| 4096 | `prefix_cached` | 53.19 | 1368.18 | **76777.4** | 2985.0 | **25.72x** |
| 16384 | `cold` | 7445.95 | 4904.75 | **2181.6** | 3311.9 | **0.66x** |
| 16384 | `prefix_cached` | 58.12 | 4954.12 | **279325.8** | 3276.9 | **85.24x** |
| 32768 | `cold` | 15659.59 | 10030.17 | **2070.6** | 3232.6 | **0.64x** |
| 32768 | `prefix_cached` | 57.40 | 10100.64 | **564712.7** | 3209.1 | **175.97x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **128.51** | 133.59 | 108.67 | 127.01 | **1.18x** |
| **4** | **140.73** | 141.90 | 106.19 | 109.47 | **1.33x** |
| **8** | **194.46** | 196.41 | 103.69 | 105.04 | **1.88x** |
| **16** | **260.18** | 260.81 | 103.53 | 103.94 | **2.51x** |
| **32** | **372.02** | 372.48 | 100.42 | 100.48 | **3.70x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '14**\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10063 + 132 − 519 = 10195 − 519 = **9676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got 'seat 4) — satisfies (3). ✅\n\nFinal arrangement: **Dave(1), Bob(2), Carol(3), Alice(4)**.\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
