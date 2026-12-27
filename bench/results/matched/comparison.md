# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T05:08:46Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T05:05:34Z`)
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
| `short_chat` | **81.14** | 81.99 | 0.99× | 83.19 | 88.83 | 0.94× | 87.63 | 251.21 |
| `long_code` | **103.32** | 108.88 | 0.95× | 104.76 | 112.45 | 0.93× | 109.63 | 230.30 |
| `structured_json_sql` | **105.68** | 103.79 | 1.02× | 107.56 | 107.77 | 1.00× | 113.04 | 236.65 |
| `reasoning` | **162.31** | 178.51 | 0.91× | 165.52 | 188.23 | 0.88× | 96.45 | 226.72 |
| `long_ctx_12k_decode` | **40.53** | 50.24 | 0.81× | 72.13 | 78.44 | 0.92× | 5546.70 | 3674.45 |
| Geometric mean | **89.76** | 96.36 | 0.93× | 102.28 | 109.71 | 0.93× | N/A | N/A |
| Aggregate | **86.56** | 95.47 | 0.91× | N/A | N/A | N/A | N/A | N/A |

### Time available at 2× baseline E2E / 两倍端到端速度的耗时预算

The projection holds candidate output length, step count and time outside decode (TTFT and HTTP overhead) fixed. Tokens per step exclude the first token. A dash means the fixed time alone consumes the whole budget.

| Workload | Tokens/step | Measured ms/step | Fixed ms | Target total ms | Target ms/step |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 2.77 | 33.32 | 90.07 | 1561.16 | 15.99 |
| `long_code` | 3.60 | 34.37 | 111.93 | 3526.84 | 16.03 |
| `structured_json_sql` | 3.94 | 36.67 | 115.00 | 3083.24 | 18.32 |
| `reasoning` | 5.99 | 36.20 | 97.63 | 2151.09 | 16.04 |
| `long_ctx_12k_decode` | 2.37 | 32.80 | 5548.98 | 5095.58 | — |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.57 s** | 22.89 s | **2.67x** |
| Peak Memory (GiB) | **37.99 GiB** (RSS 37.99 / GPU 30.74) | 63.07 GiB (RSS 61.64 / GPU 27.25) | **-25.08 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 317.88 | 446.16 | **1739.7** | 1239.5 | **1.40x** |
| 512 | `prefix_cached` | 51.34 | 428.21 | **10518.9** | 1261.1 | **8.34x** |
| 4096 | `cold` | 1517.34 | 1210.98 | **2700.8** | 3384.0 | **0.80x** |
| 4096 | `prefix_cached` | 55.54 | 1280.29 | **73533.2** | 3189.9 | **23.05x** |
| 16384 | `cold` | 6749.85 | 4779.73 | **2406.6** | 3398.5 | **0.71x** |
| 16384 | `prefix_cached` | 56.39 | 4736.45 | **287893.0** | 3427.5 | **84.00x** |
| 32768 | `cold` | 15027.99 | 9761.26 | **2157.6** | 3321.7 | **0.65x** |
| 32768 | `prefix_cached` | 61.02 | 9865.49 | **531237.0** | 3285.6 | **161.69x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **123.22** | 127.73 | 113.41 | 125.78 | **1.09x** |
| **4** | **133.56** | 134.62 | 165.18 | 178.12 | **0.81x** |
| **8** | **188.08** | 188.82 | 181.53 | 184.89 | **1.04x** |
| **16** | **251.67** | 252.29 | 214.29 | 216.45 | **1.17x** |
| **32** | **357.73** | 360.17 | 240.17 | 241.23 | **1.49x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '14**\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10063 + 132 − 519 = 10195 − 519 = **9676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got 'seat 4) — satisfies (3). ✅\n\nFinal arrangement: **Dave(1), Bob(2), Carol(3), Alice(4)**.\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
