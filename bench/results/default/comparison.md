# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T06:37:02Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T06:32:25Z`)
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
| `short_chat` | **88.94** | 75.19 | 1.18× | 91.09 | 88.52 | 1.03× | 76.81 | 523.32 |
| `long_code` | **114.24** | 108.32 | 1.05× | 115.79 | 113.02 | 1.02× | 96.64 | 302.40 |
| `structured_json_sql` | **112.99** | 104.19 | 1.08× | 115.07 | 109.65 | 1.05× | 109.36 | 314.78 |
| `reasoning` | **181.14** | 175.13 | 1.03× | 185.09 | 187.42 | 0.99× | 94.30 | 291.71 |
| `long_ctx_12k_decode` | **42.83** | 51.22 | 0.84× | 78.28 | 80.50 | 0.97× | 5424.77 | 3648.59 |
| Geometric mean | **97.71** | 94.69 | 1.03× | 111.95 | 110.60 | 1.01× | N/A | N/A |
| Aggregate | **93.58** | 94.91 | 0.99× | N/A | N/A | N/A | N/A | N/A |

### Time available at 2× baseline E2E / 两倍端到端速度的耗时预算

The projection holds candidate output length, step count and time outside decode (TTFT and HTTP overhead) fixed. Tokens per step exclude the first token. A dash means the fixed time alone consumes the whole budget.

| Workload | Tokens/step | Measured ms/step | Fixed ms | Target total ms | Target ms/step |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 2.71 | 29.78 | 78.97 | 1702.43 | 17.27 |
| `long_code` | 3.57 | 30.81 | 98.76 | 3545.10 | 16.03 |
| `structured_json_sql` | 3.92 | 34.07 | 111.35 | 3071.44 | 18.16 |
| `reasoning` | 5.99 | 32.37 | 95.94 | 2192.62 | 16.38 |
| `long_ctx_12k_decode` | 2.33 | 29.81 | 5426.74 | 4998.21 | — |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.55 s** | 23.73 s | **2.77x** |
| Peak Memory (GiB) | **38.62 GiB** (RSS 38.62 / GPU 31.38) | 57.34 GiB (RSS 55.73 / GPU 23.26) | **-18.72 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 329.84 | 415.85 | **1676.6** | 1329.8 | **1.26x** |
| 512 | `prefix_cached` | 47.05 | 549.81 | **11476.9** | 982.2 | **11.68x** |
| 4096 | `cold` | 1440.00 | 1369.00 | **2845.8** | 2993.4 | **0.95x** |
| 4096 | `prefix_cached` | 47.35 | 1324.76 | **86248.6** | 3082.8 | **27.98x** |
| 16384 | `cold` | 6425.87 | 4931.52 | **2527.9** | 3293.9 | **0.77x** |
| 16384 | `prefix_cached` | 48.38 | 4896.97 | **335571.0** | 3315.1 | **101.23x** |
| 32768 | `cold` | 14325.96 | 9970.87 | **2263.3** | 3251.9 | **0.70x** |
| 32768 | `prefix_cached` | 51.43 | 10096.90 | **630209.8** | 3210.3 | **196.31x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **139.94** | 145.87 | 108.16 | 129.20 | **1.29x** |
| **4** | **143.12** | 144.77 | 106.37 | 109.64 | **1.35x** |
| **8** | **197.90** | 198.81 | 98.23 | 99.36 | **2.01x** |
| **16** | **260.35** | 261.14 | 97.80 | 98.19 | **2.66x** |
| **32** | **371.02** | 371.44 | 102.04 | 102.25 | **3.64x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '14**\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10063 + 132 − 519 = 10195 − 519 = **9676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got 'seat 4) — satisfies (3). ✅\n\nFinal arrangement: **Dave(1), Bob(2), Carol(3), Alice(4)**.\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
