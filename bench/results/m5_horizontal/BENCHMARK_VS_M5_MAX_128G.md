# RTX Spark N1X and Apple M5 Max on Qwen4-35B-A3B

[Summary JSON](summary_vs_m5_max_128g.json) · [Blackwell resources](blackwell-resources.json) · [M5 data](m5_max_128g/) · [Client and prompts](https://github.com/doge-rgb/superfast/blob/a7a6226/bench/PROMPTS_M5_HORIZONTAL.md) · [Reproduction](../../../README.md#cross-device-comparison)

**With DFlash2, Spark delivered 2.34× the Chinese throughput and 2.18× the mixed throughput at 16 streams.** At 127,514 input tokens, the first visible text took 49.17 s on Spark and 159.70 s on M5 Max. The M5 returned an exact replay sooner (3.67 vs 4.06 ms). Changing the question took 64.76 ms on Spark and 325.30 ms on M5.

## What was compared

- **RTX Spark N1X**, Blackwell `sm_121a`, 120 GiB unified memory. [superfast-blackwell at ecfa73e](https://github.com/doge-rgb/superfast-blackwell/tree/ecfa73e) served `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt` with hybrid DFlash2, a 32-token speculative window, a 31-token chain and two-block drafting disabled. The logical limit was 1,048,576 tokens. The shared INT8 KV pool supplied 16,832 pages of 64 tokens (1,077,248 physical tokens) across 64 slots.
- **Apple M5 Max**, 40 GPU cores, 128 GiB unified memory. The [superfast archive](https://github.com/doge-rgb/superfast/tree/a7a6226) is from `feat/m5-max-128g-bf16-ll12` at `a7a6226`. The [original measurements](https://github.com/doge-rgb/superfast/blob/a7a6226/bench/BENCHMARK_M5_MAX_128G.md) used the full BF16 target with lossless LL12 routed weights and native MTP or DFlash2. Both modes used 524,288 physical BF16 KV tokens and a 1,048,576-token logical limit. The 8-slot server expanded to 16 slots for the separate C16 run. The 1M physical KV [capacity check](m5_max_128g/capacity.json) was separate from timing.

These are whole-system comparisons. Hardware, weights, speculation, scheduling and cache policy all vary. M5 timings come from the published archive. Each suite ran once on Spark. Only Story and Code Rename have repeated trials for rate medians.

## Protocol and verification

The unmodified [paired client](https://github.com/doge-rgb/superfast/blob/a7a6226/bench/paired_m5.py) used tag `m5-1227-1448`, greedy streaming HTTP, temperature 0, top-p 1, top-k 0, seed 42 and thinking off. The strategy label `dflash2-tree` records the client setting. The Blackwell server used `--drafter hybrid`. Both managed services were stopped for the tests. The GPU guard ran between processes. Each suite started with an empty server cache.

- [Portable](blackwell-portable.json) matched all **23 batches and 45 requests** in order against the first 23 batches of both [MTP](m5_max_128g/mtp.json) and [DFlash2](m5_max_128g/tree.json). The remaining four `core` batches depend on Python source files on the original machine. The portable plan hash is `f97eebd8a466fd06e7b3e5969dda5a238c4b963e83a9f83dc21017c1c73631ef`.
- [C16](blackwell-c16.json) matched the [16-stream reference](m5_max_128g/c16.json) across 2 batches and 32 requests. The [comparison](compare-c16.json) returned empty error and warning lists.
- [Long128](blackwell-long128.json) matched the [128K reference](m5_max_128g/tree128.json) across 3 batches and 3 requests. Its [comparison](compare-long128.json) also returned empty error and warning lists.
- Request and message hashes and prompt token counts matched in every pair. **Exact output hashes matched on 2/80 DFlash2 pairs and 2/45 MTP pairs**, both Code Rename trials. Fixed-length generation controls the token budget. These timings do not establish accuracy or equivalent output quality.

The [validator](../../validate_m5_horizontal.py) checks output digests, counts, ordering, wall rates, decode sums and TTFT medians. The [report script](../../report_m5_horizontal.py) computes ratios before rounding and checks the sampled peaks. Run `python3 -B bench/report_m5_horizontal.py` at the repository root to verify the archive and all three copies of the tables. The client JSON omits only the machine-specific `base_url` field. Generated text and hashes are intact.

### Smoke probes

With `--smoke --tag smoke01` and no suite override, [Blackwell](blackwell-smoke.json) and [Basalt 0.10.0](basalt-smoke.json) each returned 16 completion tokens, `finish_reason=length`, 0/36 cached tokens and empty reasoning under `enable_thinking=false`. Basalt ran alone with the same NVFP4 pack.

The [early-stop control](basalt-eos-control.json) asked Basalt to reply with exactly OK. Both `ignore_eos=false` and `ignore_eos=true` produced “OK.” and stopped at **3 of 16** reported tokens with zero reasoning tokens. Basalt reported 0/28 and 23/28 cached tokens respectively. It did not enforce the forced length on that request. Basalt was shut down after these probes and contributed no cross-device timings.

## Single stream

| Single stream · output tokens | RTX Spark NVFP4 (DFlash2) | M5 Max BF16 LL12 (MTP) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs MTP / vs DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C1` Chinese 400 · TTFT, ms | **61.39** | 187.94 | 186.93 | 3.06× / 3.04× |
| `llm/C1` Chinese 400 · E2E (decode), tok/s | **80.64** (81.49) | 53.82 (55.08) | 54.00 (55.26) | 1.50× / 1.49× |
| `sf/C1` English 256 · TTFT, ms | **76.33** | 242.23 | 262.43 | 3.17× / 3.44× |
| `sf/C1` English 256 · E2E (decode), tok/s | **94.59** (97.00) | 54.05 (56.74) | 53.72 (56.63) | 1.75× / 1.76× |
| Story · 256 · first TTFT, ms | **62.27** | 95.47 | 95.63 | 1.53× / 1.54× |
| Story · 256 · E2E, tok/s | **81.52** | 52.99 | 47.82 | 1.54× / 1.70× |
| Story · 256 · decode, tok/s | **81.26** | 53.39 | 48.50 | 1.52× / 1.68× |
| Code Rename · 597 (EOS) · first TTFT, ms | **348.29** | 1,299.03 | 1,263.46 | 3.73× / 3.63× |
| Code Rename · 597 (EOS) · E2E, tok/s | **485.34** | 172.84 | 181.80 | 2.81× / 2.67× |
| Code Rename · 597 (EOS) · decode, tok/s | **548.44** | 209.68 | 218.44 | 2.62× / 2.51× |

TTFT is time to the first nonempty content or reasoning delta. Batch E2E divides all output tokens by elapsed time from barrier release until all streams finish. Decode estimates use (completion tokens − 1) divided by time from first to last visible delta. SSE grouping can affect the estimate. For Story and Code Rename, TTFT uses the first trial. E2E and decode each use their own median over three and two trials respectively. Code Rename stopped naturally below its 900-token cap on all trials.

Ratios use the leading metric in each cell, Spark divided by M5 for rates and M5 divided by Spark for latency. A ratio above 1 favors Spark. Parenthetical decode and prefill rates have their own unrounded ratios in the summary. A dash means unavailable or inapplicable.

## Concurrent streams

| Concurrent · batch E2E (Σ decode) and median TTFT | RTX Spark NVFP4 (DFlash2) | M5 Max BF16 LL12 (MTP) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs MTP / vs DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C2` Chinese · E2E (Σ), tok/s | **128.73** (130.38) | 71.65 (74.48) | 65.16 (74.48) | 1.80× / 1.98× |
| `llm/C2` · TTFT, ms | **70.16** | 111.11 | 106.21 | 1.58× / 1.51× |
| `llm/C4` Chinese · E2E (Σ), tok/s | **167.71** (172.04) | 87.87 (90.70) | 86.59 (89.36) | 1.91× / 1.94× |
| `llm/C4` · TTFT, ms | **55.02** | 111.73 | 110.41 | 2.03× / 2.01× |
| `llm/C8` Chinese · E2E (Σ), tok/s | **217.99** (238.73) | 107.27 (112.75) | 107.42 (112.54) | 2.03× / 2.03× |
| `llm/C8` · TTFT, ms | 249.33 | 207.72 | **126.29** | 0.83× / 0.51× |
| `llm/C16` Chinese · E2E (Σ), tok/s | **304.85** (341.43) | — | 130.38 (137.16) | — / 2.34× |
| `llm/C16` · TTFT, ms | **447.21** | — | 758.82 | — / 1.70× |
| `sf/C2` Mixed · E2E (Σ), tok/s | **105.22** (118.46) | 67.89 (69.92) | 57.19 (66.26) | 1.55× / 1.84× |
| `sf/C2` · TTFT, ms | **37.05** | 103.83 | 111.45 | 2.80× / 3.01× |
| `sf/C4` Mixed · E2E (Σ), tok/s | **140.87** (162.93) | 88.68 (90.33) | 88.09 (89.77) | 1.59× / 1.60× |
| `sf/C4` · TTFT, ms | 134.78 | **122.75** | 129.47 | 0.91× / 0.96× |
| `sf/C8` Mixed · E2E (Σ), tok/s | **191.02** (223.67) | 101.64 (104.53) | 102.12 (105.10) | 1.88× / 1.87× |
| `sf/C8` · TTFT, ms | **156.37** | 264.58 | 275.25 | 1.69× / 1.76× |
| `sf/C16` Mixed · E2E (Σ), tok/s | **252.51** (298.11) | — | 115.77 (123.56) | — / 2.18× |
| `sf/C16` · TTFT, ms | **526.78** | — | 1,621.33 | — / 3.08× |

Each Chinese stream generated 400 tokens, each mixed stream 256. C1, C2, C4 and C8 incrementally reused earlier prompts. Both C16 batches started with zero hits on every stream. Σ sums individual decode estimates. Spark had higher batch throughput at every measured concurrency, while the M5 had lower median TTFT on Chinese C8 and mixed C4. The M5 C16 DFlash2 mode recorded zero accepted DFlash2 tokens.

## Long documents and prefix reuse

| Long context · TTFT, ms (cold prefill, tok/s) · cached/prompt | RTX Spark NVFP4 (DFlash2) | M5 Max BF16 LL12 (MTP) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs MTP / vs DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| 7.5K · cold | **3,177.30** (2,384.10) · 0/7,575 | 7,769.74 (974.94) · 0/7,575 | 7,984.18 (948.75) · 0/7,575 | 2.45× / 2.51× |
| 29.3K · cold | **10,072.48** (2,916.16) · 0/29,373 | 31,456.43 (933.77) · 0/29,373 | 32,190.36 (912.48) · 0/29,373 | 3.12× / 3.20× |
| 127.5K · cold | **49,171.71** (2,593.24) · 0/127,514 | — | 159,703.61 (798.44) · 0/127,514 | — / 3.25× |
| 29.3K · exact repeat | **1.74** · 29,396/29,396 | 4.33 · 29,396/29,396 | 4.31 · 29,396/29,396 | 2.50× / 2.48× |
| 127.5K · exact repeat | 4.06 · 127,514/127,514 | — | **3.67** · 127,514/127,514 | — / 0.90× |
| 7.5K · changed question | **62.54** · 7,555/7,579 | 403.86 · 7,488/7,579 | 368.14 · 7,488/7,579 | 6.46× / 5.89× |
| 29.3K · changed question · `reask` | **56.60** · 29,353/29,377 | 294.31 · 29,312/29,377 | 325.58 · 29,312/29,377 | 5.20× / 5.75× |
| 29.3K · changed question · `change_1` | **55.97** · 29,372/29,393 | 343.40 · 29,312/29,393 | 355.71 · 29,312/29,393 | 6.14× / 6.36× |
| 29.3K · changed question · `change_2` | **55.28** · 29,372/29,395 | 340.97 · 29,312/29,395 | 343.05 · 29,312/29,395 | 6.17× / 6.21× |
| 127.5K · changed question | **64.76** · 127,488/127,514 | — | 325.30 · 127,424/127,514 | — / 5.02× |
| 29.3K · follow-up | **59.71** · 29,396/29,427 | 166.63 · 29,396/29,427 | 167.71 · 29,396/29,427 | 2.79× / 2.81× |

Each fraction is the server's `cached_tokens / prompt_tokens`. Cold effective prefill divides uncached input tokens by TTFT in seconds. It includes HTTP and first-token work. The fixed 7.5K and 29.3K cold requests generated 256 tokens. Repeats, changed questions, the follow-up and all 127.5K requests generated 32.

- `7500@0` supplies the 7.5K cold read and changed question. The M5 table's 7.5K repeat uses `llm/8000/warm` from the host-dependent `core` suite. There is no portable counterpart.
- `29300@30000` supplies the 29.3K cold read and `reask` in the M5 headline table. A separate document, `29300@400000`, supplies `sf/cache/cold` (in the summary), the exact repeat, two more changed questions and a fixed multi-turn follow-up.
- The 127.5K input concatenates four fixed document slices. The exact replay hit every input token on both devices. With a changed question, Spark processed 26 uncached tokens and M5 processed 90.

## Startup and memory accounting

| Startup and memory | RTX Spark NVFP4 (DFlash2) | M5 Max BF16 LL12 (MTP) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs MTP / vs DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `portable` · launch to `/health` 200, s | 9.06 | **4.42** | 4.45 | 0.49× / 0.49× |
| `c16` · launch to `/health` 200, s | **1.43** | — | 4.40 | — / 3.08× |
| `long128` · launch to `/health` 200, s | **1.43** | — | 3.16 | — / 2.20× |
| Peak RSS, GiB | 56.46 / 53.41 / 56.76 | 64.76 / — / — | 65.83 / 57.37 / 66.34 | — |
| Peak GPU, GiB | 45.69 / 45.71 / 45.68 | — | — | — |
| Peak UMA increase, GiB | 45.77 / 45.26 / 45.02 | — | — | — |
| Metal buffers · 512K KV, GiB | — | 76.61 / — / — | 77.35 / 77.97 / 77.35 | — |
| Metal buffers · 1M KV, GiB | — | 89.33 | 90.07 | — |

Triples are ordered **portable / c16 / long128**. The first M5 measurement covers all of `core`, including the four additional requests. Launch time runs from process creation until the first HTTP 200 from `/health` with `loaded=true`. OS file caches were retained. Spark's first formal launch followed the Basalt probes and took 9.06 s. The next two launches took 1.43 s each. The data do not isolate the cause of this variation.

Spark's background sampler measured process-tree RSS, NVIDIA compute memory and the increase in system memory used relative to just before launch (total minus available). It waited 250 ms between samples and took a final reading before shutdown. [Portable](portable.samples.json), [C16](c16.samples.json) and [long128](long128.samples.json) samples include elapsed seconds and all three counters. M5 peak RSS comes from the archived process samples. Metal figures use `metal_allocated_bytes` at the end of each run. Memory figures overlap, and system-wide changes can include other activity. The table keeps each counter separate and assigns no memory speedups.
