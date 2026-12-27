# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T04:28:13Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T04:23:47Z`)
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
| `short_chat` | **79.97** | 76.62 | 1.04× | 81.71 | 90.37 | 0.90× | 78.37 | 519.09 |
| `long_code` | **111.10** | 111.22 | 1.00× | 112.76 | 115.79 | 0.97× | 107.88 | 280.31 |
| `structured_json_sql` | **98.48** | 104.46 | 0.94× | 100.19 | 110.64 | 0.91× | 119.04 | 349.86 |
| `reasoning` | **170.23** | 178.57 | 0.95× | 173.87 | 192.83 | 0.90× | 99.26 | 322.08 |
| `long_ctx_12k_decode` | **38.66** | 51.60 | 0.75× | 65.27 | 80.87 | 0.81× | 5413.01 | 3603.79 |
| Geometric mean | **89.55** | 96.11 | 0.93× | 100.93 | 112.54 | 0.90× | N/A | N/A |
| Aggregate | **85.66** | 96.22 | 0.89× | N/A | N/A | N/A | N/A | N/A |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.50 s** | 23.22 s | **2.73x** |
| Peak Memory (GiB) | **38.36 GiB** (RSS 38.36 / GPU 30.98) | 56.70 GiB (RSS 55.73 / GPU 23.26) | **-18.34 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 305.98 | 424.74 | **1807.3** | 1302.0 | **1.39x** |
| 512 | `prefix_cached` | 52.08 | 460.65 | **10367.8** | 1172.3 | **8.84x** |
| 4096 | `cold` | 1475.87 | 1231.78 | **2776.7** | 3326.9 | **0.83x** |
| 4096 | `prefix_cached` | 53.54 | 1275.16 | **76285.4** | 3202.7 | **23.82x** |
| 16384 | `cold` | 6401.01 | 4679.42 | **2537.7** | 3471.4 | **0.73x** |
| 16384 | `prefix_cached` | 55.13 | 4761.44 | **294488.3** | 3409.5 | **86.37x** |
| 32768 | `cold` | 14653.16 | 9546.36 | **2212.8** | 3396.5 | **0.65x** |
| 32768 | `prefix_cached` | 54.93 | 9579.74 | **590142.7** | 3383.6 | **174.41x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **112.50** | 116.00 | 110.47 | 131.37 | **1.02x** |
| **4** | **134.50** | 136.47 | 109.77 | 113.01 | **1.23x** |
| **8** | **188.08** | 188.85 | 106.91 | 108.23 | **1.76x** |
| **16** | **247.87** | 248.57 | 107.44 | 108.03 | **2.31x** |
| **32** | **331.17** | 331.46 | 104.35 | 104.57 | **3.17x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '*\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10,063 + 132 − 519 = 10,195 − 519 = **9,676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got '4? No — seats 2 and 4 are **not** adjacent. ✅\n\nSo: **Dave=1, Bob=2, Carol=3, Alice=4.**\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
