# Selecting the serving defaults

These are individual development runs on the same RTX Spark. They show why particular implementations were selected. The [paired report](comparison.md) measures the final HTTP configuration. Each row in that report comes from the same Superfast run.

## Single-stream generation

The first pair compares the original engine at `8e746f2` with and without a second draft block. The second pair compares projection formats on the updated engine with a single block. Values are decode tokens per second from the in-process benchmark. The all-INT8 run also did a separate one-row verification pass after each fixture. Rates exclude those passes. Sampling is greedy, and changing projection precision can change the generated sequence and draft acceptance.

| Fixture | One block | Two blocks | INT8 attention projections | Native Q6_K attention projections |
| --- | ---: | ---: | ---: | ---: |
| Short chat | 109.30 | 107.50 | 97.32 | 106.69 |
| New C++20 | 137.40 | 133.46 | 124.69 | 135.60 |
| Structured JSON/SQL | 136.13 | 129.92 | 105.66 | 130.09 |
| Reasoning | 224.41 | 208.57 | 195.15 | 219.87 |

One block and native Q6_K won all four comparisons. The default keeps Q6_K for verification at every width and for prompts of up to 256 rows per prefill slice. This keeps the same reduction path when verifying one token or a whole tree. Larger prefill slices use cached INT8 tiles with 128-element scales. Set `SF_DENSE_INT8_DECODE=1` to include short prefill and verification in the INT8 path, or `SF_DISABLE_DENSE_CACHE=1` to keep Q6_K throughout.

The initial 128-row cutoff passed all five accuracy probes but only 12 of 13 live tool checks. A 208-token automatic tool request returned the right call without its requested thinking block. Extending native Q6_K to 256 rows restored that block with the original request and assertions. All 13 live checks then passed. The published HTTP report uses the 256-row cutoff throughout. Both Superfast runs produced the same output hashes for all 151 timed requests. Their timings differ, especially on the 32k cold probe, which took 11.12 s to first token in the initial run and 12.12 s in the final run.

For seven draft rows, the GEMM test measured 1.49 ms for full-vocabulary screening, 0.55 ms for compact screening with Q8_0 rescoring and 1.07 ms for direct compact Q8_0 scoring. The compact range covers token IDs below 98,304 and IDs from 248,000 through 248,319. A token outside these ranges in the recent 32-token history selects the full draft vocabulary for that slot. Set `SF_EXACT_DRAFT_HEAD=1` for direct Q8_0 or `SF_DFLASH_FULL_HEAD=1` for full draft coverage. Both switches leave target scoring unchanged.

## Concurrent generation

An intermediate build with INT8 projections ran the paired harness's concurrent inputs, with up to 256 tokens per request. The row budget includes the anchor. Rates are batch wall throughput / sum of per-stream E2E rates in tokens per second.

| Clients | Four rows per slot | Six rows per slot | Eight rows per slot | Neural drafting limited to one active slot |
| --- | ---: | ---: | ---: | ---: |
| 2 | 111.02 / 116.53 | 100.49 / 105.47 | 80.66 / 84.19 | — |
| 4 | 139.10 / 158.19 | 136.70 / 162.03 | 116.52 / 138.02 | — |
| 8 | 187.14 / 211.26 | — | — | — |
| 16 | 242.98 / 278.42 | — | — | 241.13 / 243.75 |

Four rows gave the highest wall rate at both two and four clients. At 16 clients the wall rates were close, while the sum of per-stream rates increased with batched drafting. The engine caps the total at 64 rows to fit its ancestor masks. Above 16 active slots each slot gets one root. Set `SF_DFLASH_BATCH_LIMIT=1` to limit neural drafting to single-stream generation.

A follow-up with native Q6_K verification tried even narrower trees on the same HTTP inputs. Here the two- and three-row tests also limited the final single-stream tail to that budget. The four-row column comes from the initial paired run with the normal single-stream limit. These are end-to-end measurements of the policies, including the tail.

| Clients | Two rows per slot | Three rows per slot | Four rows per slot |
| --- | ---: | ---: | ---: |
| 2 | 95.11 / 98.35 | 107.90 / 109.95 | 113.98 / 117.71 |
| 4 | 136.02 / 141.80 | 140.48 / 151.57 | 147.23 / 158.20 |
| 8 | — | 169.24 / 186.50 | 201.46 / 229.44 |
| 16 | — | 226.69 / 252.88 | 249.15 / 285.68 |

## Long prefill

The existing routed expert kernel already groups 64 tokens per tile for large prompts. The tile sweep did not find a consistent improvement. The retained changes reduce intermediate traffic in the router, routed expert outputs, GDN recurrence and HC residuals. Packed HC8 weights use FP16. Long prefill uses BF16 for residual and expert intermediates at 512 rows and above. Use `SF_DISABLE_HC_CACHE=1`, `SF_DISABLE_HC_BF16=1` and `SF_DISABLE_MOE_BF16=1` to isolate these changes. The [one-row checks](parity.json) compare speculation with the same prefill and precision settings.

A development trace from `superfast-profile` on long prompts measured 1,193 ms of kernel time per 4,096-row pass. The largest stages were routed experts (306 ms), HC (237 ms), dense attention projections (211 ms), QSA (204 ms) and GDN (136 ms). The original HC path already used Tensor Cores for large inputs. Expanding the weights leaves substantial normalization, residual and mixing work. The paired HTTP results still trail Basalt on all three cold document lengths.
