# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T06:29:48Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T06:26:35Z`)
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
| `short_chat` | **89.12** | 81.58 | 1.09× | 91.33 | 88.68 | 1.03× | 78.30 | 261.26 |
| `long_code` | **113.61** | 108.95 | 1.04× | 115.23 | 112.48 | 1.02× | 100.64 | 229.61 |
| `structured_json_sql` | **111.64** | 104.51 | 1.07× | 113.74 | 108.66 | 1.05× | 111.54 | 242.56 |
| `reasoning` | **180.61** | 177.37 | 1.02× | 184.90 | 186.74 | 0.99× | 102.28 | 221.46 |
| `long_ctx_12k_decode` | **43.07** | 50.46 | 0.85× | 77.37 | 78.71 | 0.98× | 5280.45 | 3652.90 |
| Geometric mean | **97.46** | 96.38 | 1.01× | 111.36 | 109.76 | 1.01× | N/A | N/A |
| Aggregate | **93.45** | 95.63 | 0.98× | N/A | N/A | N/A | N/A | N/A |

### Time available at 2× baseline E2E / 两倍端到端速度的耗时预算

The projection holds candidate output length, step count and time outside decode (TTFT and HTTP overhead) fixed. Tokens per step exclude the first token. A dash means the fixed time alone consumes the whole budget.

| Workload | Tokens/step | Measured ms/step | Fixed ms | Target total ms | Target ms/step |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 2.68 | 29.39 | 80.57 | 1568.94 | 15.67 |
| `long_code` | 3.53 | 30.67 | 103.72 | 3524.43 | 15.76 |
| `structured_json_sql` | 3.90 | 34.26 | 114.26 | 3061.81 | 17.97 |
| `reasoning` | 6.04 | 32.66 | 104.04 | 2165.01 | 16.23 |
| `long_ctx_12k_decode` | 2.29 | 29.62 | 5282.70 | 5072.88 | — |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.54 s** | 23.28 s | **2.73x** |
| Peak Memory (GiB) | **38.34 GiB** (RSS 38.34 / GPU 31.13) | 63.05 GiB (RSS 61.40 / GPU 27.18) | **-24.71 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 322.44 | 422.74 | **1715.1** | 1308.1 | **1.31x** |
| 512 | `prefix_cached` | 45.46 | 468.81 | **11878.9** | 1151.8 | **10.31x** |
| 4096 | `cold` | 1446.65 | 1292.07 | **2832.8** | 3171.6 | **0.89x** |
| 4096 | `prefix_cached` | 48.82 | 1291.05 | **83649.2** | 3163.3 | **26.44x** |
| 16384 | `cold` | 6433.55 | 4806.19 | **2524.9** | 3379.8 | **0.75x** |
| 16384 | `prefix_cached` | 50.79 | 4796.96 | **319602.9** | 3384.2 | **94.44x** |
| 32768 | `cold` | 14343.79 | 9805.06 | **2260.5** | 3306.9 | **0.68x** |
| 32768 | `prefix_cached` | 58.87 | 9927.55 | **550582.7** | 3265.1 | **168.63x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **140.71** | 146.37 | 114.69 | 127.46 | **1.23x** |
| **4** | **143.15** | 144.19 | 164.84 | 178.33 | **0.87x** |
| **8** | **197.94** | 201.52 | 182.80 | 186.81 | **1.08x** |
| **16** | **260.59** | 261.70 | 212.43 | 214.44 | **1.23x** |
| **32** | **363.45** | 366.92 | 237.70 | 239.03 | **1.53x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '14**\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10063 + 132 − 519 = 10195 − 519 = **9676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got 'seat 4) — satisfies (3). ✅\n\nFinal arrangement: **Dave(1), Bob(2), Carol(3), Alice(4)**.\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
