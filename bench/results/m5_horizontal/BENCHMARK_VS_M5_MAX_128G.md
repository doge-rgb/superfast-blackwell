# RTX Spark N1X and Apple M5 Max on Qwen4-35B-A3B

[Summary JSON](summary_vs_m5_max_128g.json) · [Blackwell resources](blackwell-resources.json) · [M5 8-bit data](m5_max_128g_q8/) · [M5 BF16 data](m5_max_128g/) · [Client and prompts](https://github.com/doge-rgb/superfast/blob/e0869b1/bench/PROMPTS_M5_HORIZONTAL.md) · [Reproduction](../../../README.md#cross-device-comparison)

**With DFlash2, Spark delivered 1.26× / 3.31× the Chinese throughput (431.66 tok/s) and 1.30× / 3.41× the mixed throughput (394.39 tok/s) at 16 streams vs M5 Max MLX-8bit and BF16 LL12.** At 127,514 input tokens, cold TTFT took 35.00 s on Spark vs 126.61 s on M5 8-bit and 159.70 s on M5 BF16, exact replay returned in **1.56 ms** on Spark (vs 2.87 ms on M5 8-bit and 3.67 ms on M5 BF16), and changing the question took **56.75 ms** on Spark (vs 202.00 ms and 325.30 ms on M5).

## What was compared

- **RTX Spark N1X**, Blackwell `sm_121a`, 120 GiB unified memory. `superfast-blackwell` served `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt` with hybrid DFlash2, a 32-token speculative window, a 31-token chain, two-block drafting disabled, and full 33.12 GiB 2-MiB GPU large-page pack residency (including the 10.73 GiB PLE table). The logical limit was 1,048,576 tokens. The shared INT8 KV pool supplied 16,832 pages of 64 tokens (1,077,248 physical tokens) across 64 slots.
- **Apple M5 Max**, 40 GPU cores, 128 GiB unified memory. The [M5 Max MLX-8bit archive (`e0869b1`)](https://github.com/doge-rgb/superfast/tree/e0869b1) ran `AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit` (`Q8_G64`) with DFlash2, while the [M5 Max BF16 LL12 archive (`a7a6226`)](https://github.com/doge-rgb/superfast/tree/a7a6226) ran the full BF16 target with lossless LL12 routed weights and native MTP or DFlash2. All M5 timed runs used 524,288 physical BF16 KV tokens and a 1,048,576-token logical limit (8 slots for portable/long128, 16 slots for C16). The 1M physical KV [capacity check](m5_max_128g/capacity.json) was separate from timing.

These are whole-system comparisons. Hardware, weights, speculation, scheduling and cache policy all vary. M5 timings come from the published archive. Each suite ran once on Spark. Only Story and Code Rename have repeated trials for rate medians.

## Protocol and verification

The unmodified [paired client](https://github.com/doge-rgb/superfast/blob/a7a6226/bench/paired_m5.py) used tag `m5-1227-1448`, greedy streaming HTTP, temperature 0, top-p 1, top-k 0, seed 42 and thinking off. The strategy label `dflash2-tree` records the client setting. The Blackwell server used `--drafter hybrid`. Both managed services were stopped for the tests. The GPU guard ran between processes. Each suite started with an empty server cache.

- [Portable](blackwell-portable.json) matched all **23 batches and 45 requests** in order against [M5 MLX-8bit](m5_max_128g_q8/q8_portable.json) ([comparison](compare-q8-portable.json)) and the first 23 batches of both BF16 [MTP](m5_max_128g/mtp.json) and [DFlash2](m5_max_128g/tree.json). The remaining four `core` batches depend on Python source files on the original machine. The portable plan hash is `f97eebd8a466fd06e7b3e5969dda5a238c4b963e83a9f83dc21017c1c73631ef`.
- [C16](blackwell-c16.json) matched both [M5 MLX-8bit C16](m5_max_128g_q8/q8_c16.json) ([comparison](compare-q8-c16.json)) and [BF16 C16](m5_max_128g/c16.json) ([comparison](compare-c16.json)) across 2 batches and 32 requests with empty error and warning lists.
- [Long128](blackwell-long128.json) matched both [M5 MLX-8bit 128K](m5_max_128g_q8/q8_long128.json) ([comparison](compare-q8-long128.json)) and [BF16 128K](m5_max_128g/tree128.json) ([comparison](compare-long128.json)) across 3 batches and 3 requests with empty error and warning lists.
- Request and message hashes and prompt token counts matched in every pair. **Exact output hashes matched on 2/80 DFlash2 pairs and 2/45 MTP pairs**, both Code Rename trials. Fixed-length generation controls the token budget. These timings do not establish accuracy or equivalent output quality.

The [validator](../../validate_m5_horizontal.py) checks output digests, counts, ordering, wall rates, decode sums and TTFT medians. The [report script](../../report_m5_horizontal.py) computes ratios before rounding and checks the sampled peaks. Run `python3 -B bench/report_m5_horizontal.py` at the repository root to verify the archive and all three copies of the tables. The client JSON omits only the machine-specific `base_url` field. Generated text and hashes are intact.

### Smoke probes

With `--smoke --tag smoke01` and no suite override, [Blackwell](blackwell-smoke.json) and [Basalt 0.10.0](basalt-smoke.json) each returned 16 completion tokens, `finish_reason=length`, 0/36 cached tokens and empty reasoning under `enable_thinking=false`. Basalt ran alone with the same NVFP4 pack.

The [early-stop control](basalt-eos-control.json) asked Basalt to reply with exactly OK. Both `ignore_eos=false` and `ignore_eos=true` produced “OK.” and stopped at **3 of 16** reported tokens with zero reasoning tokens. Basalt reported 0/28 and 23/28 cached tokens respectively. It did not enforce the forced length on that request. Basalt was shut down after these probes and contributed no cross-device timings.

## Single stream

| Single stream · output tokens | RTX Spark NVFP4 (DFlash2) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C1` Chinese 400 · TTFT, ms | **56.84** | 68.58 | 186.93 | 1.21× / 3.29× |
| `llm/C1` Chinese 400 · E2E (decode), tok/s | **160.23** (163.69) | 133.70 (136.50) | 54.00 (55.26) | 1.20× / 2.97× |
| `sf/C1` English 256 · TTFT, ms | **66.25** | 101.00 | 262.43 | 1.52× / 3.96× |
| `sf/C1` English 256 · E2E (decode), tok/s | 113.82 (116.91) | **131.42** (138.07) | 53.72 (56.63) | 0.87× / 2.12× |
| Story · 256 · first TTFT, ms | **57.62** | 69.85 | 95.63 | 1.21× / 1.66× |
| Story · 256 · E2E, tok/s | 101.06 | **125.79** | 47.82 | 0.80× / 2.11× |
| Story · 256 · decode, tok/s | 101.54 | **125.43** | 48.50 | 0.81× / 2.09× |
| Code Rename · 597 (EOS) · first TTFT, ms | **233.74** | 556.26 | 1,263.46 | 2.38× / 5.41× |
| Code Rename · 597 (EOS) · E2E, tok/s | **669.22** | 281.38 | 181.80 | 2.38× / 3.68× |
| Code Rename · 597 (EOS) · decode, tok/s | **757.08** | 318.54 | 218.44 | 2.38× / 3.47× |

TTFT is time to the first nonempty content or reasoning delta. Batch E2E divides all output tokens by elapsed time from barrier release until all streams finish. Decode estimates use (completion tokens − 1) divided by time from first to last visible delta. SSE grouping can affect the estimate. For Story and Code Rename, TTFT uses the first trial. E2E and decode each use their own median over three and two trials respectively. Code Rename stopped naturally below its 900-token cap on all trials.

Ratios use the leading metric in each cell, Spark divided by M5 for rates and M5 divided by Spark for latency. A ratio above 1 favors Spark. Parenthetical decode and prefill rates have their own unrounded ratios in the summary. A dash means unavailable or inapplicable.

## Concurrent streams

| Concurrent · batch E2E (Σ decode) and median TTFT | RTX Spark NVFP4 (DFlash2) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C2` Chinese · E2E (Σ), tok/s | **208.70** (216.35) | 175.35 (192.79) | 65.16 (74.48) | 1.19× / 3.20× |
| `llm/C2` · TTFT, ms | 73.08 | **42.26** | 106.21 | 0.58× / 1.45× |
| `llm/C4` Chinese · E2E (Σ), tok/s | **292.62** (313.36) | 220.68 (231.06) | 86.59 (89.36) | 1.33× / 3.38× |
| `llm/C4` · TTFT, ms | 71.13 | **42.68** | 110.41 | 0.60× / 1.55× |
| `llm/C8` Chinese · E2E (Σ), tok/s | **287.93** (336.78) | 260.67 (271.25) | 107.42 (112.54) | 1.10× / 2.68× |
| `llm/C8` · TTFT, ms | 79.55 | **75.62** | 126.29 | 0.95× / 1.59× |
| `llm/C16` Chinese · E2E (Σ), tok/s | **431.66** (440.20) | 342.85 (368.13) | 130.38 (137.16) | 1.26× / 3.31× |
| `llm/C16` · TTFT, ms | **315.88** | 568.83 | 758.82 | 1.80× / 2.40× |
| `sf/C2` Mixed · E2E (Σ), tok/s | **157.60** (168.99) | 144.93 (173.51) | 57.19 (66.26) | 1.09× / 2.76× |
| `sf/C2` · TTFT, ms | **31.41** | 45.82 | 111.45 | 1.46× / 3.55× |
| `sf/C4` Mixed · E2E (Σ), tok/s | **218.12** (250.32) | 210.19 (213.67) | 88.09 (89.77) | 1.04× / 2.48× |
| `sf/C4` · TTFT, ms | 80.51 | **50.91** | 129.47 | 0.63× / 1.61× |
| `sf/C8` Mixed · E2E (Σ), tok/s | **287.87** (403.95) | 233.05 (238.44) | 102.12 (105.10) | 1.24× / 2.82× |
| `sf/C8` · TTFT, ms | **88.72** | 114.11 | 275.25 | 1.29× / 3.10× |
| `sf/C16` Mixed · E2E (Σ), tok/s | **394.39** (407.75) | 303.04 (320.63) | 115.77 (123.56) | 1.30× / 3.41× |
| `sf/C16` · TTFT, ms | **386.52** | 668.92 | 1,621.33 | 1.73× / 4.19× |

Each Chinese stream generated 400 tokens, each mixed stream 256. C1, C2, C4 and C8 incrementally reused earlier prompts. Both C16 batches started with zero hits on every stream. Σ sums individual decode estimates. Spark had higher batch throughput at every measured concurrency, while the M5 had lower median TTFT on Chinese C8 and mixed C4. The M5 C16 DFlash2 mode recorded zero accepted DFlash2 tokens.

## Long documents and prefix reuse

| Long context · TTFT, ms (cold prefill, tok/s) · cached/prompt | RTX Spark NVFP4 (DFlash2) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: |
| 7.5K · cold | **1,880.05** (4,029.14) · 0/7,575 | 5,412.49 (1,399.54) · 0/7,575 | 7,984.18 (948.75) · 0/7,575 | 2.88× / 4.25× |
| 29.3K · cold | **7,188.70** (4,086.00) · 0/29,373 | 20,980.17 (1,400.04) · 0/29,373 | 32,190.36 (912.48) · 0/29,373 | 2.92× / 4.48× |
| 127.5K · cold | **35,002.43** (3,643.00) · 0/127,514 | 126,614.49 (1,007.10) · 0/127,514 | 159,703.61 (798.44) · 0/127,514 | 3.62× / 4.56× |
| 29.3K · exact repeat | 3.10 · 29,396/29,396 | **2.10** · 29,396/29,396 | 4.31 · 29,396/29,396 | 0.68× / 1.39× |
| 127.5K · exact repeat | **1.56** · 127,514/127,514 | 2.87 · 127,514/127,514 | 3.67 · 127,514/127,514 | 1.84× / 2.36× |
| 7.5K · changed question | **46.45** · 7,555/7,579 | 372.02 · 7,488/7,579 | 368.14 · 7,488/7,579 | 8.01× / 7.93× |
| 29.3K · changed question · `reask` | **48.47** · 29,353/29,377 | 164.14 · 29,312/29,377 | 325.58 · 29,312/29,377 | 3.39× / 6.72× |
| 29.3K · changed question · `change_1` | **45.27** · 29,372/29,393 | 171.19 · 29,312/29,393 | 355.71 · 29,312/29,393 | 3.78× / 7.86× |
| 29.3K · changed question · `change_2` | **45.20** · 29,372/29,395 | 173.72 · 29,312/29,395 | 343.05 · 29,312/29,395 | 3.84× / 7.59× |
| 127.5K · changed question | **56.75** · 127,488/127,514 | 202.00 · 127,424/127,514 | 325.30 · 127,424/127,514 | 3.56× / 5.73× |
| 29.3K · follow-up | **55.49** · 29,396/29,427 | 70.41 · 29,396/29,427 | 167.71 · 29,396/29,427 | 1.27× / 3.02× |

Each fraction is the server's `cached_tokens / prompt_tokens`. Cold effective prefill divides uncached input tokens by TTFT in seconds. It includes HTTP and first-token work. The fixed 7.5K and 29.3K cold requests generated 256 tokens. Repeats, changed questions, the follow-up and all 127.5K requests generated 32.

- `7500@0` supplies the 7.5K cold read and changed question. The M5 table's 7.5K repeat uses `llm/8000/warm` from the host-dependent `core` suite. There is no portable counterpart.
- `29300@30000` supplies the 29.3K cold read and `reask` in the M5 headline table. A separate document, `29300@400000`, supplies `sf/cache/cold` (in the summary), the exact repeat, two more changed questions and a fixed multi-turn follow-up.
- The 127.5K input concatenates four fixed document slices. The exact replay hit every input token on both devices. With a changed question, Spark processed 26 uncached tokens and M5 processed 90.

## Startup and memory accounting

| Startup and memory | RTX Spark NVFP4 (DFlash2) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Speedup (vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: |
| `portable` · launch to `/health` 200, s | **1.63** | 1.65 | 4.45 | 1.01× / 2.72× |
| `c16` · launch to `/health` 200, s | 1.63 | **1.61** | 4.40 | 0.99× / 2.70× |
| `long128` · launch to `/health` 200, s | **1.59** | 1.73 | 3.16 | 1.09× / 1.99× |
| Peak RSS, GiB | 57.04 / 56.93 / 56.96 | 59.71 / 60.24 / 59.65 | 65.83 / 57.37 / 66.34 | — |
| Peak GPU, GiB | 56.42 / 56.42 / 56.42 | — | — | — |
| Peak UMA increase, GiB | 56.81 / 56.63 / 56.74 | — | — | — |
| Metal buffers · 512K KV, GiB | — | 72.77 / 73.39 / 72.77 | 77.35 / 77.97 / 77.35 | — |
| Metal buffers · 1M KV, GiB | — | — | 90.07 | — |

Triples are ordered **portable / c16 / long128**. The first M5 BF16 measurement covers all of `core`, including the four additional requests. Launch time runs from process creation until the first HTTP 200 from `/health` with `loaded=true`. OS file caches were retained. All three Spark launches completed in 1.59–1.63 s.

Spark's background sampler measured process-tree RSS, NVIDIA compute memory and the increase in system memory used relative to just before launch (total minus available). It waited 250 ms between samples and took a final reading before shutdown. [Portable](portable.samples.json), [C16](c16.samples.json) and [long128](long128.samples.json) samples include elapsed seconds and all three counters. M5 peak RSS comes from the archived process samples. Metal figures use `metal_allocated_bytes` at the end of each run. Memory figures overlap, and system-wide changes can include other activity. The table keeps each counter separate and assigns no memory speedups.
