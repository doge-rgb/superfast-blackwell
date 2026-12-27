# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T07:27:22Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T07:22:48Z`)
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
| `short_chat` | **93.62** | 75.34 | 1.24× | 96.10 | 89.13 | 1.08× | 78.26 | 535.98 |
| `long_code` | **119.46** | 108.31 | 1.10× | 121.14 | 112.78 | 1.07× | 95.18 | 289.24 |
| `structured_json_sql` | **116.85** | 103.49 | 1.13× | 119.04 | 108.84 | 1.09× | 106.52 | 312.52 |
| `reasoning` | **186.48** | 176.63 | 1.06× | 190.77 | 188.91 | 1.01× | 96.21 | 287.22 |
| `long_ctx_12k_decode` | **43.04** | 50.78 | 0.85× | 75.83 | 80.46 | 0.94× | 5154.99 | 3730.56 |
| Geometric mean | **100.96** | 94.60 | 1.07× | 114.92 | 110.71 | 1.04× | N/A | N/A |
| Aggregate | **96.04** | 94.65 | 1.01× | N/A | N/A | N/A | N/A | N/A |

### Time available at 2× baseline E2E / 两倍端到端速度的耗时预算

The projection holds candidate output length, step count and time outside decode (TTFT and HTTP overhead) fixed. Tokens per step exclude the first token. A dash means the fixed time alone consumes the whole budget.

| Workload | Tokens/step | Measured ms/step | Fixed ms | Target total ms | Target ms/step |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 2.71 | 28.23 | 80.89 | 1699.00 | 17.21 |
| `long_code` | 3.57 | 29.45 | 97.08 | 3545.29 | 16.04 |
| `structured_json_sql` | 3.83 | 32.14 | 109.12 | 3092.11 | 17.86 |
| `reasoning` | 5.95 | 31.17 | 97.95 | 2173.99 | 16.09 |
| `long_ctx_12k_decode` | 2.27 | 29.95 | 5157.69 | 5041.37 | — |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.57 s** | 24.16 s | **2.82x** |
| Peak Memory (GiB) | **38.54 GiB** (RSS 38.54 / GPU 31.38) | 56.88 GiB (RSS 55.73 / GPU 23.26) | **-18.34 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 310.38 | 404.73 | **1781.7** | 1366.3 | **1.30x** |
| 512 | `prefix_cached` | 48.24 | 527.03 | **11194.3** | 1024.6 | **10.93x** |
| 4096 | `cold` | 1426.06 | 1319.04 | **2873.6** | 3106.8 | **0.92x** |
| 4096 | `prefix_cached` | 52.35 | 1369.88 | **78012.0** | 2981.3 | **26.17x** |
| 16384 | `cold` | 6266.15 | 4870.56 | **2592.3** | 3335.1 | **0.78x** |
| 16384 | `prefix_cached` | 54.98 | 4892.96 | **295263.0** | 3317.8 | **88.99x** |
| 32768 | `cold` | 13896.79 | 9959.76 | **2333.2** | 3255.5 | **0.72x** |
| 32768 | `prefix_cached` | 55.24 | 10089.55 | **586787.2** | 3212.6 | **182.65x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **149.97** | 156.27 | 106.47 | 126.67 | **1.41x** |
| **4** | **139.85** | 141.63 | 106.70 | 109.89 | **1.31x** |
| **8** | **197.08** | 197.90 | 103.80 | 104.97 | **1.90x** |
| **16** | **244.43** | 244.89 | 104.56 | 105.06 | **2.34x** |
| **32** | **339.36** | 340.19 | 102.33 | 102.35 | **3.32x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '14**\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10063 + 132 − 519 = 10195 − 519 = **9676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got 'seat 4) — satisfies (3). ✅\n\nFinal arrangement: **Dave(1), Bob(2), Carol(3), Alice(4)**.\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
