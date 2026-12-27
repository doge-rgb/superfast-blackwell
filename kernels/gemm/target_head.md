# Exact greedy Q8 head

The returned value is the same vocabulary ID as the exhaustive cached Q8 argmax. This path applies to greedy chunks of up to 16 rows. Full logits, log probabilities, and the draft head retain their own dispatch.

## Arithmetic

For one row, let W and X be the exact real vectors obtained from the stored integer codes and block scales. Let C use the same weight scales as W and the signed center code `(q & ~15) + 7`. Define R = ‖W−C‖₂. Each block contains 32 codes and there are 64 blocks.

All integer block dots have magnitude at most 32 × 128². The int8 MMA and the subwarp DP4A rescoring compute the same integers, exactly representable in binary32. The reference, center, and refinement use the same ascending block order, binary32 scale product, and FMA accumulation. The omitted candidates are the only scores for which refinement is skipped.

Let u = 2⁻²⁴ and γ₆₅ = 65u/(1−65u) < 4 × 10⁻⁶. A term encounters one rounded scale product and at most 64 rounded FMAs. By the product-of-rounding-factors bound and Cauchy–Schwarz, the reference score differs from W·X by at most γ₆₅‖W‖₂‖X‖₂. The same argument applies to the center score using C. Thus the absolute difference between the two computed FP32 scores is at most

    [(1 + γ₆₅) R + 2γ₆₅ ‖W‖₂] ‖X‖₂.

Here ‖C‖₂ ≤ ‖W‖₂ + R. The device uses the larger expression

    1.001 × (R + 2⁻¹⁴ ‖W‖₂) × ‖X‖₂.

Squared-code sums are exact integers. Each norm reduces nonnegative terms, with a rounded squared scale, one multiplication, up to two partial accumulations, five warp additions, at most one cross-warp addition, and a square root. Allowing 32 roundings across both norms and the extra scale/add steps, even 64u < 4 × 10⁻⁶. The factor 1.001 more than covers this slack. The upper endpoint uses `__fmaf_ru`, and an equal endpoint is retained. The cutoff is the exact Q8 score of one actual vocabulary row. Consequently every candidate that ties or beats that row is evaluated exactly, including any center misranking. The exhaustive reducer returns the lowest ID on equal scores in either path.

## Exceptional inputs

Weight scales must be finite. A nonzero finite FP16 magnitude lies in [2⁻²⁴, 2¹⁶). An accepted nonzero activation scale lies in [2⁻³², 2³²]. The smallest nonzero scale product is at least 2⁻⁵⁶. Rounded products and integer multiples lie on a grid of 2⁻⁷⁹ or coarser, so even cancellation cannot create a nonzero FP32 subnormal accumulator. All accumulated scores are smaller than 2⁷⁴ in magnitude. Nonzero squared norms are at least 2⁻⁶⁴ and below 2⁹⁰. The norm and radius calculations stay finite and normal or zero. Any nonfinite weight scale, or activation scale outside the checked ranges, selects the exhaustive kernel on the entire launch. Quantization precedes both paths, so original exceptional activations are handled using the same quantized bytes and scales as the reference. Zero norm implies every exact score is zero and the answer is vocabulary ID 0.

## Work limits and replay

A missing cache selects the exhaustive scan. Each row can enqueue at most V/16 candidates. If any row exceeds capacity, the whole launch uses the reference kernel. Only dense, successfully scored rows can populate the one-entry memo. It belongs to the original workspace, which is zeroed at initialization and paired with one immutable head. The packed weight identity, every quantized activation code and all 64 scales must match before an ID can be reused. The unused Q8_1 auxiliary sums never affect a score. The stream orders all writes and reads, including repeated CUDA Graph replays. All per-launch counters and flags are reset before use.
