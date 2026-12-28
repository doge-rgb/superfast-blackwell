# RTX Spark N1X and Apple M5 Max on Qwen4-35B-A3B

[Summary JSON](summary_vs_m5_max_128g.json) · [Zero-CUDA data](../round8/m5/) · [CUDA 8d73939 resources](blackwell-resources.json) · [M5 8-bit data](m5_max_128g_q8/) · [M5 BF16 data](m5_max_128g/) · [Client and prompts](https://github.com/doge-rgb/superfast/blob/e0869b1/bench/PROMPTS_M5_HORIZONTAL.md) · [Reproduction](../../../README.md#cross-device-comparison-vs-apple-m5-max-128-gib)

**Zero-CUDA Direct (`--spec 12 --spec-chain 63`, 0 CUDA/NVIDIA user-space libraries) overtook M5 Max MLX-8bit on single-stream Chinese `llm/C1` (145.10 vs 133.70 tok/s, 1.09×; 2.69× vs BF16 LL12) and reached 2.58× / 4.00× on Code Rename (726.64 vs 281.38 / 181.80 tok/s median E2E), while matching or exceeding M5 Max MLX-8bit at 16 streams (344.28 / 310.27 vs 342.85 / 303.04 tok/s).** At 127,514 input tokens, cold TTFT took **37.56 s** on Zero-CUDA Spark (35.00 s on historical CUDA `8d73939`) vs 126.61 s on M5 8-bit and 159.70 s on M5 BF16 (**3.37× / 4.25×**), exact replay returned in **5.89 ms**, and changing the question took **65.28 ms** vs 202.00 ms and 325.30 ms on M5 (**3.09× / 4.98×**).

## What was compared

- **RTX Spark N1X · Zero-CUDA Direct (`2dd15f5`)**, Blackwell `sm_121a`, 120 GiB unified memory, driving OpenRM/UVM, GPFIFO, QMD v5.0 and user-mode MMIO doorbells directly without `libcudart` or `libcuda.so.1`. Served `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt` with `--drafter hybrid --spec 12 --spec-chain 63 --no-two-block-df`, Native MTP + DFlash2 3:1 root steering, deferred multi-row GDN state commit, exact multi-slot GDN history updates, and a shared 1,077,248-token (16,832-page) INT8 KV pool across 64 slots.
- **RTX Spark N1X · Historical CUDA (`8d73939`)**, earlier CUDA Runtime/Driver build with `--drafter hybrid --spec 32 --spec-chain 31 --no-two-block-df` prior to the multi-slot independent-root GDN history update fix (see [Round 3 notes](../../../docs/round3.md)).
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

| Single stream · output tokens | RTX Spark Zero-CUDA | RTX Spark CUDA (8d73939) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Zero-CUDA Speedup (vs CUDA / vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llm/C1` Chinese 400 · TTFT, ms | 65.51 | **56.84** | 68.58 | 186.93 | 0.87× / 1.05× / 2.85× |
| `llm/C1` Chinese 400 · E2E (decode), tok/s | 145.10 (148.57) | **160.23** (163.69) | 133.70 (136.50) | 54.00 (55.26) | 0.91× / 1.09× / 2.69× |
| `sf/C1` English 256 · TTFT, ms | 73.17 | **66.25** | 101.00 | 262.43 | 0.91× / 1.38× / 3.59× |
| `sf/C1` English 256 · E2E (decode), tok/s | 109.22 (112.68) | 113.82 (116.91) | **131.42** (138.07) | 53.72 (56.63) | 0.96× / 0.83× / 2.03× |
| Story · 256 · first TTFT, ms | 65.31 | **57.62** | 69.85 | 95.63 | 0.88× / 1.07× / 1.46× |
| Story · 256 · E2E, tok/s | 92.94 | 101.06 | **125.79** | 47.82 | 0.92× / 0.74× / 1.94× |
| Story · 256 · decode, tok/s | 93.12 | 101.54 | **125.43** | 48.50 | 0.92× / 0.74× / 1.92× |
| Code Rename · 597 (EOS) · first TTFT, ms | 241.85 | **233.74** | 556.26 | 1,263.46 | 0.97× / 2.30× / 5.22× |
| Code Rename · 597 (EOS) · E2E, tok/s | **726.64** | 669.22 | 281.38 | 181.80 | 1.09× / 2.58× / 4.00× |
| Code Rename · 597 (EOS) · decode, tok/s | **838.92** | 757.08 | 318.54 | 218.44 | 1.11× / 2.63× / 3.84× |

TTFT is time to the first nonempty content or reasoning delta. Batch E2E divides all output tokens by elapsed time from barrier release until all streams finish. Decode estimates use (completion tokens − 1) divided by time from first to last visible delta. SSE grouping can affect the estimate. For Story and Code Rename, TTFT uses the first trial. E2E and decode each use their own median over three and two trials respectively. Code Rename stopped naturally below its 900-token cap on all trials.

Ratios use the leading metric in each cell, Spark divided by M5 for rates and M5 divided by Spark for latency. A ratio above 1 favors Spark. Parenthetical decode and prefill rates have their own unrounded ratios in the summary. A dash means unavailable or inapplicable.

## Concurrent streams

| Concurrent · batch E2E (Σ decode) and median TTFT | RTX Spark Zero-CUDA | RTX Spark CUDA (8d73939) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Zero-CUDA Speedup (vs CUDA / vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llm/C2` Chinese · E2E (Σ), tok/s | 181.02 (184.92) | **208.70** (216.35) | 175.35 (192.79) | 65.16 (74.48) | 0.87× / 1.03× / 2.78× |
| `llm/C2` · TTFT, ms | **35.01** | 73.08 | 42.26 | 106.21 | 2.09× / 1.21× / 3.03× |
| `llm/C4` Chinese · E2E (Σ), tok/s | 261.67 (279.91) | **292.62** (313.36) | 220.68 (231.06) | 86.59 (89.36) | 0.89× / 1.19× / 3.02× |
| `llm/C4` · TTFT, ms | 43.96 | 71.13 | **42.68** | 110.41 | 1.62× / 0.97× / 2.51× |
| `llm/C8` Chinese · E2E (Σ), tok/s | 253.31 (265.50) | **287.93** (336.78) | 260.67 (271.25) | 107.42 (112.54) | 0.88× / 0.97× / 2.36× |
| `llm/C8` · TTFT, ms | 97.61 | 79.55 | **75.62** | 126.29 | 0.81× / 0.77× / 1.29× |
| `llm/C16` Chinese · E2E (Σ), tok/s | 344.28 (349.37) | **431.66** (440.20) | 342.85 (368.13) | 130.38 (137.16) | 0.80× / 1.00× / 2.64× |
| `llm/C16` · TTFT, ms | **197.49** | 315.88 | 568.83 | 758.82 | 1.60× / 2.88× / 3.84× |
| `sf/C2` Mixed · E2E (Σ), tok/s | 136.40 (145.64) | **157.60** (168.99) | 144.93 (173.51) | 57.19 (66.26) | 0.87× / 0.94× / 2.38× |
| `sf/C2` · TTFT, ms | 35.76 | **31.41** | 45.82 | 111.45 | 0.88× / 1.28× / 3.12× |
| `sf/C4` Mixed · E2E (Σ), tok/s | 194.95 (223.50) | **218.12** (250.32) | 210.19 (213.67) | 88.09 (89.77) | 0.89× / 0.93× / 2.21× |
| `sf/C4` · TTFT, ms | 54.76 | 80.51 | **50.91** | 129.47 | 1.47× / 0.93× / 2.36× |
| `sf/C8` Mixed · E2E (Σ), tok/s | 232.96 (238.03) | **287.87** (403.95) | 233.05 (238.44) | 102.12 (105.10) | 0.81× / 1.00× / 2.28× |
| `sf/C8` · TTFT, ms | 107.25 | **88.72** | 114.11 | 275.25 | 0.83× / 1.06× / 2.57× |
| `sf/C16` Mixed · E2E (Σ), tok/s | 310.27 (319.61) | **394.39** (407.75) | 303.04 (320.63) | 115.77 (123.56) | 0.79× / 1.02× / 2.68× |
| `sf/C16` · TTFT, ms | 414.41 | **386.52** | 668.92 | 1,621.33 | 0.93× / 1.61× / 3.91× |

Each Chinese stream generated 400 tokens, each mixed stream 256. C1, C2, C4 and C8 incrementally reused earlier prompts. Both C16 batches started with zero hits on every stream. Σ sums individual decode estimates. Spark had higher batch throughput at every measured concurrency, while the M5 had lower median TTFT on Chinese C8 and mixed C4. The M5 C16 DFlash2 mode recorded zero accepted DFlash2 tokens.

## Long documents and prefix reuse

| Long context · TTFT, ms (cold prefill, tok/s) · cached/prompt | RTX Spark Zero-CUDA | RTX Spark CUDA (8d73939) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Zero-CUDA Speedup (vs CUDA / vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7.5K · cold | 2,122.33 (3,569.19) · 0/7,575 | **1,880.05** (4,029.14) · 0/7,575 | 5,412.49 (1,399.54) · 0/7,575 | 7,984.18 (948.75) · 0/7,575 | 0.89× / 2.55× / 3.76× |
| 29.3K · cold | 7,895.24 (3,720.34) · 0/29,373 | **7,188.70** (4,086.00) · 0/29,373 | 20,980.17 (1,400.04) · 0/29,373 | 32,190.36 (912.48) · 0/29,373 | 0.91× / 2.66× / 4.08× |
| 127.5K · cold | 37,558.98 (3,395.03) · 0/127,514 | **35,002.43** (3,643.00) · 0/127,514 | 126,614.49 (1,007.10) · 0/127,514 | 159,703.61 (798.44) · 0/127,514 | 0.93× / 3.37× / 4.25× |
| 29.3K · exact repeat | 3.13 · 29,396/29,396 | 3.10 · 29,396/29,396 | **2.10** · 29,396/29,396 | 4.31 · 29,396/29,396 | 0.99× / 0.67× / 1.37× |
| 127.5K · exact repeat | 5.89 · 127,514/127,514 | **1.56** · 127,514/127,514 | 2.87 · 127,514/127,514 | 3.67 · 127,514/127,514 | 0.26× / 0.49× / 0.62× |
| 7.5K · changed question | 52.51 · 7,555/7,579 | **46.45** · 7,555/7,579 | 372.02 · 7,488/7,579 | 368.14 · 7,488/7,579 | 0.88× / 7.08× / 7.01× |
| 29.3K · changed question · `reask` | 50.39 · 29,353/29,377 | **48.47** · 29,353/29,377 | 164.14 · 29,312/29,377 | 325.58 · 29,312/29,377 | 0.96× / 3.26× / 6.46× |
| 29.3K · changed question · `change_1` | 49.71 · 29,372/29,393 | **45.27** · 29,372/29,393 | 171.19 · 29,312/29,393 | 355.71 · 29,312/29,393 | 0.91× / 3.44× / 7.16× |
| 29.3K · changed question · `change_2` | 53.25 · 29,372/29,395 | **45.20** · 29,372/29,395 | 173.72 · 29,312/29,395 | 343.05 · 29,312/29,395 | 0.85× / 3.26× / 6.44× |
| 127.5K · changed question | 65.28 · 127,488/127,514 | **56.75** · 127,488/127,514 | 202.00 · 127,424/127,514 | 325.30 · 127,424/127,514 | 0.87× / 3.09× / 4.98× |
| 29.3K · follow-up | 62.24 · 29,396/29,427 | **55.49** · 29,396/29,427 | 70.41 · 29,396/29,427 | 167.71 · 29,396/29,427 | 0.89× / 1.13× / 2.69× |

Each fraction is the server's `cached_tokens / prompt_tokens`. Cold effective prefill divides uncached input tokens by TTFT in seconds. It includes HTTP and first-token work. The fixed 7.5K and 29.3K cold requests generated 256 tokens. Repeats, changed questions, the follow-up and all 127.5K requests generated 32.

- `7500@0` supplies the 7.5K cold read and changed question. The M5 table's 7.5K repeat uses `llm/8000/warm` from the host-dependent `core` suite. There is no portable counterpart.
- `29300@30000` supplies the 29.3K cold read and `reask` in the M5 headline table. A separate document, `29300@400000`, supplies `sf/cache/cold` (in the summary), the exact repeat, two more changed questions and a fixed multi-turn follow-up.
- The 127.5K input concatenates four fixed document slices. The exact replay hit every input token on both devices. With a changed question, Spark processed 26 uncached tokens and M5 processed 90.

## Startup and memory accounting

| Startup and memory | RTX Spark Zero-CUDA | RTX Spark CUDA (8d73939) | M5 Max MLX-8bit (DFlash2) | M5 Max BF16 LL12 (DFlash2) | Zero-CUDA Speedup (vs CUDA / vs M5 8-bit / vs BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `portable` · launch to `/health` 200, s | 1.97 | **1.63** | 1.65 | 4.45 | 0.83× / 0.83× / 2.26× |
| `c16` · launch to `/health` 200, s | 1.95 | 1.63 | **1.61** | 4.40 | 0.83× / 0.83× / 2.25× |
| `long128` · launch to `/health` 200, s | 2.04 | **1.59** | 1.73 | 3.16 | 0.78× / 0.85× / 1.55× |
| Peak RSS, GiB | 57.53 / 56.91 / 56.99 | 57.04 / 56.93 / 56.96 | 59.71 / 60.24 / 59.65 | 65.83 / 57.37 / 66.34 | — |
| Peak GPU, GiB | 56.85 / 56.47 / 56.50 | 56.42 / 56.42 / 56.42 | — | — | — |
| Peak UMA increase, GiB | 56.46 / 56.39 / 56.29 | 56.81 / 56.63 / 56.74 | — | — | — |
| Metal buffers · 512K KV, GiB | — | — | 72.77 / 73.39 / 72.77 | 77.35 / 77.97 / 77.35 | — |
| Metal buffers · 1M KV, GiB | — | — | — | 90.07 | — |

Triples are ordered **portable / c16 / long128**. The first M5 BF16 measurement covers all of `core`, including the four additional requests. Launch time runs from process creation until the first HTTP 200 from `/health` with `loaded=true`. OS file caches were retained. All three Spark launches completed in 1.95–2.04 s on Zero-CUDA (including native MTP initialization) and 1.59–1.63 s on historical CUDA `8d73939`.

Spark's background sampler measured process-tree RSS, NVIDIA compute memory and the increase in system memory used relative to just before launch (total minus available). It waited 250 ms between samples and took a final reading before shutdown. [Portable](portable.samples.json), [C16](c16.samples.json) and [long128](long128.samples.json) samples include elapsed seconds and all three counters. M5 peak RSS comes from the archived process samples. Metal figures use `metal_allocated_bytes` at the end of each run. Memory figures overlap, and system-wide changes can include other activity. The table keeps each counter separate and assigns no memory speedups.
