# Live HTTP comparison of `superfast-blackwell` and `basalt-v0.10.0`

- **Candidate** `superfast-blackwell` (`2026-12-27T04:21:07Z`)
- **Baseline** `basalt-v0.10.0` (`2026-12-27T04:18:04Z`)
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
| `short_chat` | **81.47** | 84.34 | 0.97× | 83.27 | 91.44 | 0.91× | 78.03 | 246.45 |
| `long_code` | **106.45** | 111.95 | 0.95× | 107.84 | 115.71 | 0.93× | 99.99 | 231.00 |
| `structured_json_sql` | **98.18** | 107.49 | 0.91× | 99.72 | 111.57 | 0.89× | 108.37 | 226.05 |
| `reasoning` | **172.81** | 185.77 | 0.93× | 176.34 | 195.16 | 0.90× | 93.17 | 203.50 |
| `long_ctx_12k_decode` | **39.51** | 52.50 | 0.75× | 65.44 | 81.11 | 0.81× | 5147.35 | 3451.15 |
| Geometric mean | **89.72** | 99.80 | 0.90× | 100.66 | 113.32 | 0.89× | N/A | N/A |
| Aggregate | **85.89** | 99.00 | 0.87× | N/A | N/A | N/A | N/A | N/A |

## (a) Managed startup and peak memory estimate
| Metric | `superfast-blackwell` | `basalt-v0.10.0` | Ratio / Delta |
|---|---:|---:|---:|
| Ready Load Time (s) | **8.49 s** | 22.86 s | **2.69x** |
| Peak Memory (GiB) | **38.10 GiB** (RSS 38.10 / GPU 30.74) | 63.35 GiB (RSS 61.69 / GPU 27.27) | **-25.25 GiB** |

## (b) Prefill Throughput & TTFT (512 .. 32K, Cold & Prefix-Cached)
| Target | Mode | `superfast-blackwell` TTFT (ms) | `basalt-v0.10.0` TTFT (ms) | `superfast-blackwell` tok/s | `basalt-v0.10.0` tok/s | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `cold` | 311.62 | 425.08 | **1774.6** | 1300.9 | **1.36x** |
| 512 | `prefix_cached` | 51.53 | 396.57 | **10480.2** | 1361.7 | **7.70x** |
| 4096 | `cold` | 1458.93 | 1044.28 | **2808.9** | 3924.2 | **0.72x** |
| 4096 | `prefix_cached` | 52.93 | 1184.72 | **77160.5** | 3447.2 | **22.38x** |
| 16384 | `cold` | 6493.69 | 4536.35 | **2501.5** | 3580.9 | **0.70x** |
| 16384 | `prefix_cached` | 52.63 | 4510.73 | **308472.6** | 3599.0 | **85.71x** |
| 32768 | `cold` | 13917.77 | 9228.16 | **2329.7** | 3513.6 | **0.66x** |
| 32768 | `prefix_cached` | 60.17 | 9238.86 | **538718.9** | 3508.4 | **153.55x** |

## (d) Concurrent Multi-Stream Aggregate Throughput (`C = 1..32`)
| `C` | `superfast-blackwell` E2E (tok/s) | `superfast-blackwell` Pure Decode (tok/s) | `basalt-v0.10.0` E2E (tok/s) | `basalt-v0.10.0` Pure Decode (tok/s) | E2E Speedup |
|---:|---:|---:|---:|---:|---:|
| **1** | **112.84** | 116.66 | 118.08 | 130.89 | **0.96x** |
| **4** | **134.74** | 136.71 | 172.90 | 187.34 | **0.78x** |
| **8** | **197.58** | 199.33 | 201.91 | 217.68 | **0.98x** |
| **16** | **264.53** | 265.31 | 232.02 | 250.42 | **1.14x** |
| **32** | **368.78** | 369.00 | 260.34 | 261.64 | **1.42x** |

## (e) Deterministic Accuracy (`temperature=0`): `superfast-blackwell` **5/5** vs `basalt-v0.10.0` **5/5**
| Check | `superfast-blackwell` | `basalt-v0.10.0` | `superfast-blackwell` Detail |
|---|---|---|---|
| `arithmetic_sanity_17_plus_25` | **PASS** | PASS | found 42 in '42' |
| `arithmetic_multistep` | **PASS** | PASS | expected 9676, got '*\n\n1848 ÷ 14 = **132**\n\n**Step 3: Combine**\n\n10,063 + 132 − 519 = 10,195 − 519 = **9,676**\n\n**9676**' |
| `coding_python_algorithm` | **PASS** | PASS | All 6 test vectors exact |
| `logic_seating_deduction` | **PASS** | PASS | expected ANSWER: Bob, got ' to Alice(3). ✗\n\nRe-examining CA in 3-4: Dave=1, Bob=2, Carol=3, Alice=4. Seat 2 = Bob.\n\nANSWER: Bob' |
| `needle_in_haystack_16k` | **PASS** | PASS | expected BLACKWELL-SPARK-73941-OMEGA, got 'BLACKWELL-SPARK-73941-OMEGA' |
