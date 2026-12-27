# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T05:16:03Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T05:11:30Z`)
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
| `short_chat` | **80.87** | 75.43 | 1.07× | 82.86 | 89.06 | 0.93× | 85.05 | 530.03 |
| `long_code` | **104.57** | 109.49 | 0.96× | 106.00 | 114.15 | 0.93× | 106.41 | 293.57 |
| `structured_json_sql` | **105.94** | 104.17 | 1.02× | 107.80 | 109.47 | 0.98× | 111.59 | 306.12 |
| `reasoning` | **166.08** | 176.54 | 0.94× | 169.39 | 188.51 | 0.90× | 94.67 | 280.79 |
| `long_ctx_12k_decode` | **41.08** | 50.89 | 0.81× | 72.51 | 80.13 | 0.90× | 5413.12 | 3682.35 |
| Geometric mean | **90.62** | 94.98 | 0.95× | 103.06 | 110.95 | 0.93× | N/A | N/A |
| Aggregate | **87.52** | 95.08 | 0.92× | N/A | N/A | N/A | N/A | N/A |

### Time available at 2× baseline E2E / 两倍端到端速度的耗时预算

The projection holds candidate output length, step count and time outside decode (TTFT and HTTP overhead) fixed. Tokens per step exclude the first token. A dash means the fixed time alone consumes the whole budget.

| Workload | Tokens/step | Measured ms/step | Fixed ms | Target total ms | Target ms/step |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 2.68 | 32.40 | 87.85 | 1697.01 | 16.94 |
| `long_code` | 3.55 | 33.50 | 109.00 | 3507.15 | 15.73 |
| `structured_json_sql` | 3.90 | 36.14 | 113.50 | 3071.88 | 18.04 |
| `reasoning` | 6.04 | 35.65 | 96.31 | 2175.09 | 16.37 |
| `long_ctx_12k_decode` | 2.30 | 31.75 | 5415.73 | 5030.15 | — |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.54 s** | 23.72 s | **2.78x** |
| Peak Memory (GiB) | **38.19 GiB** (RSS 38.19 / GPU 30.98) | 56.55 GiB (RSS 55.73 / GPU 23.26) | **-18.36 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 321.62 | 414.56 | **1719.4** | 1333.9 | **1.29x** |
| 512 | `prefix_cached` | 53.38 | 547.79 | **10116.8** | 985.8 | **10.26x** |
| 4096 | `cold` | 1520.88 | 1314.96 | **2694.5** | 3116.4 | **0.86x** |
| 4096 | `prefix_cached` | 55.92 | 1340.86 | **73037.4** | 3045.8 | **23.98x** |
| 16384 | `cold` | 6887.23 | 4850.56 | **2358.6** | 3348.9 | **0.70x** |
| 16384 | `prefix_cached` | 56.30 | 4945.57 | **288366.4** | 3282.5 | **87.85x** |
| 32768 | `cold` | 15076.02 | 10086.63 | **2150.7** | 3214.6 | **0.67x** |
| 32768 | `prefix_cached` | 55.08 | 10059.53 | **588448.4** | 3222.2 | **182.62x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **125.65** | 130.66 | 107.09 | 128.07 | **1.17x** |
| **4** | **136.13** | 137.77 | 106.04 | 109.53 | **1.28x** |
| **8** | **193.56** | 196.09 | 104.23 | 105.63 | **1.86x** |
| **16** | **256.93** | 257.71 | 105.30 | 105.98 | **2.44x** |
| **32** | **364.45** | 364.81 | 102.49 | 102.69 | **3.56x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '14**\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10063 + 132 − 519 = 10195 − 519 = **9676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got 'seat 4) — satisfies (3). ✅\n\nFinal arrangement: **Dave(1), Bob(2), Carol(3), Alice(4)**.\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
