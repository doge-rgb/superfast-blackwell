# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T05:45:55Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T05:42:46Z`)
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
| `short_chat` | **85.47** | 82.74 | 1.03× | 87.47 | 89.82 | 0.97× | 78.02 | 254.11 |
| `long_code` | **111.85** | 110.69 | 1.01× | 113.39 | 114.36 | 0.99× | 99.22 | 229.56 |
| `structured_json_sql` | **107.74** | 106.26 | 1.01× | 109.63 | 110.44 | 0.99× | 109.17 | 236.47 |
| `reasoning` | **171.60** | 179.26 | 0.96× | 175.60 | 188.59 | 0.93× | 106.25 | 215.96 |
| `long_ctx_12k_decode` | **41.06** | 51.03 | 0.80× | 72.74 | 79.75 | 0.91× | 5442.77 | 3624.43 |
| Geometric mean | **93.79** | 97.70 | 0.96× | 106.79 | 111.28 | 0.96× | N/A | N/A |
| Aggregate | **89.90** | 96.93 | 0.93× | N/A | N/A | N/A | N/A | N/A |

### Time available at 2× baseline E2E / 两倍端到端速度的耗时预算

The projection holds candidate output length, step count and time outside decode (TTFT and HTTP overhead) fixed. Tokens per step exclude the first token. A dash means the fixed time alone consumes the whole budget.

| Workload | Tokens/step | Measured ms/step | Fixed ms | Target total ms | Target ms/step |
|---|---:|---:|---:|---:|---:|
| `short_chat` | 2.68 | 30.69 | 79.86 | 1547.08 | 15.44 |
| `long_code` | 3.58 | 31.61 | 101.96 | 3469.02 | 15.73 |
| `structured_json_sql` | 3.92 | 35.76 | 111.52 | 3011.45 | 17.79 |
| `reasoning` | 5.99 | 34.12 | 107.69 | 2142.18 | 15.89 |
| `long_ctx_12k_decode` | 2.32 | 31.93 | 5444.87 | 5016.59 | — |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.55 s** | 23.15 s | **2.71x** |
| Peak Memory (GiB) | **38.10 GiB** (RSS 38.10 / GPU 30.89) | 63.44 GiB (RSS 61.65 / GPU 27.27) | **-25.34 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 319.53 | 449.98 | **1730.6** | 1229.0 | **1.41x** |
| 512 | `prefix_cached` | 47.94 | 477.81 | **11264.1** | 1130.2 | **9.97x** |
| 4096 | `cold` | 1467.05 | 1255.12 | **2793.4** | 3265.0 | **0.86x** |
| 4096 | `prefix_cached` | 51.87 | 1249.56 | **78730.3** | 3268.4 | **24.09x** |
| 16384 | `cold` | 6556.85 | 4645.06 | **2477.4** | 3497.0 | **0.71x** |
| 16384 | `prefix_cached` | 51.96 | 4713.57 | **312459.5** | 3444.1 | **90.72x** |
| 32768 | `cold` | 14602.99 | 9638.66 | **2220.4** | 3364.0 | **0.66x** |
| 32768 | `prefix_cached` | 56.52 | 9719.70 | **573456.5** | 3334.9 | **171.96x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **132.96** | 138.05 | 115.04 | 127.66 | **1.16x** |
| **4** | **136.11** | 137.35 | 162.99 | 168.70 | **0.84x** |
| **8** | **191.82** | 193.09 | 191.60 | 195.36 | **1.00x** |
| **16** | **256.53** | 257.85 | 229.26 | 247.92 | **1.12x** |
| **32** | **369.34** | 369.57 | 250.06 | 251.25 | **1.48x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '14**\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10063 + 132 − 519 = 10195 − 519 = **9676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got 'seat 4) — satisfies (3). ✅\n\nFinal arrangement: **Dave(1), Bob(2), Carol(3), Alice(4)**.\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
