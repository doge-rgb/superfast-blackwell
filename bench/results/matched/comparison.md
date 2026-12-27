# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T07:20:17Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T07:17:05Z`)
- `superfast-blackwell` used `--max-running 32` and reported 32 active slots.
- `basalt-v0.10.0` used `--max-running 32` and reported 32 active slots.
- Concurrency counts simultaneous clients. Server admission limits may differ.
- Ready time ends at HTTP 200 with `/health` reporting `loaded=true`.
- Peak memory is the largest of sampled RSS, GPU usage and system memory delta.
- Cached throughput divides the entire prompt length by TTFT, including reused tokens.

## Single-stream end-to-end and decode speed / 单流端到端出字速度与解码对比

E2E divides generated tokens by HTTP wall time from request start through stream completion, including TTFT. Aggregate E2E divides total tokens by total wall time. Rates in tok/s, TTFT in ms.

| Workload | superfast-blackwell E2E | basalt-v0.10.0 E2E | E2E ratio | superfast-blackwell decode | basalt-v0.10.0 decode | Decode ratio | superfast-blackwell TTFT | basalt-v0.10.0 TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `short_chat` | **94.86** | 81.51 | 1.16× | 97.41 | 88.64 | 1.10× | 78.36 | 263.66 |
| `long_code` | **121.49** | 110.05 | 1.10× | 123.30 | 113.63 | 1.09× | 98.97 | 227.43 |
| `structured_json_sql` | **120.26** | 105.57 | 1.14× | 122.41 | 109.59 | 1.12× | 99.64 | 231.14 |
| `reasoning` | **187.09** | 178.33 | 1.05× | 191.19 | 187.66 | 1.02× | 92.28 | 217.85 |
| `long_ctx_12k_decode` | **43.41** | 51.15 | 0.85× | 76.48 | 79.46 | 0.96× | 5110.08 | 3578.10 |
| Geometric mean | **102.39** | 97.11 | 1.05× | 116.54 | 110.48 | 1.05× | N/A | N/A |
| Aggregate | **97.35** | 96.53 | 1.01× | N/A | N/A | N/A | N/A | N/A |

### Time available at 2× baseline E2E / 两倍端到端速度的耗时预算

The projection holds candidate output length, step count and time outside decode (TTFT and HTTP overhead) fixed. Tokens per step exclude the first token. A dash means the fixed time alone consumes the whole budget.

| Workload | Tokens/step | Measured ms/step | Fixed ms | Target total ms | Target ms/step |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 2.71 | 27.85 | 80.88 | 1570.44 | 15.85 |
| `long_code` | 3.55 | 28.80 | 101.11 | 3489.35 | 15.69 |
| `structured_json_sql` | 3.83 | 31.26 | 101.50 | 3031.27 | 17.54 |
| `reasoning` | 5.95 | 31.10 | 93.31 | 2153.36 | 15.97 |
| `long_ctx_12k_decode` | 2.27 | 29.70 | 5113.00 | 5004.87 | — |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.53 s** | 23.22 s | **2.72x** |
| Peak Memory (GiB) | **38.31 GiB** (RSS 38.31 / GPU 31.13) | 62.50 GiB (RSS 61.63 / GPU 27.25) | **-24.19 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 309.94 | 437.87 | **1784.2** | 1262.9 | **1.41x** |
| 512 | `prefix_cached` | 48.79 | 435.95 | **11067.7** | 1238.7 | **8.93x** |
| 4096 | `cold` | 1415.72 | 1242.05 | **2894.6** | 3299.4 | **0.88x** |
| 4096 | `prefix_cached` | 48.58 | 1243.30 | **84068.1** | 3284.8 | **25.59x** |
| 16384 | `cold` | 6132.97 | 4733.60 | **2648.6** | 3431.6 | **0.77x** |
| 16384 | `prefix_cached` | 50.46 | 4667.88 | **321730.0** | 3477.8 | **92.51x** |
| 32768 | `cold` | 13608.83 | 9486.17 | **2382.6** | 3418.0 | **0.70x** |
| 32768 | `prefix_cached` | 56.80 | 9586.43 | **570643.2** | 3381.2 | **168.77x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **152.83** | 159.85 | 115.25 | 128.36 | **1.33x** |
| **4** | **142.47** | 144.11 | 166.84 | 180.55 | **0.85x** |
| **8** | **200.76** | 202.87 | 185.55 | 188.84 | **1.08x** |
| **16** | **262.84** | 263.47 | 215.21 | 217.61 | **1.22x** |
| **32** | **371.22** | 371.67 | 242.32 | 243.35 | **1.53x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '14**\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10063 + 132 − 519 = 10195 − 519 = **9676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got 'seat 4) — satisfies (3). ✅\n\nFinal arrangement: **Dave(1), Bob(2), Carol(3), Alice(4)**.\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
