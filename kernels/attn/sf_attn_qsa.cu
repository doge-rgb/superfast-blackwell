// ============================================================================
// kernels/attn/sf_attn_qsa.cu
// 10-Layer Qwen Sparse Attention (QSA) + Block-4 ReLU Indexer Kernels (sm_121a):
//   1. `launch_qsa_attention`:
//      - Single-token (M=1), Multi-Branch Speculative Tree Verify (M=2..64)
//        with staged per-node quantized KV & branch-local Block-4 Indexer pooling
//        (ZERO mutation of committed state, instant O(1) rollback!), and
//        Multi-Slot Continuous Batching (C=1..64), 100% CUDA-Graph capturable!
//      - Split-KV (32-way) GQA Flash-Decoding in INT8 / FP8 / BF16 paged KV cache
//        sharing each dequantized KV cell across all 8 GQA query heads + fused
//        sigmoid output gating.
//   2. `launch_qsa_prefill`:
//      - High-throughput Blackwell Tensor Core (`mma.sync.aligned.m16n8k16`)
//        2xBF16 Indexer Projections, Parallel Block-4 Indexer Pooling, Tensor Core
//        Block-4 ReLU Scoring + Exact Radix Top-2051 Selection, and 2xBF16 Tensor
//        Core GQA Flash-Attention + Fused Sigmoid Output Gate!
// ============================================================================

#include "sf_attn_internal.cuh"
#include "sf_pdl.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sf::kernels {

namespace {

// Sortable uint32 mapping for IEEE-754 float scores (canonicalizes -0.0f -> +0.0f and NaN -> 0u)
__device__ __forceinline__ uint32_t qsa_score_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Return the `k`-th set bit (0-indexed from LSB) of a 64-bit ancestor mask
__device__ __forceinline__ int nth_set_bit64(uint64_t mask, int k) {
    for (int i = 0; i < k; ++i) {
        mask &= (mask - 1ULL);
    }
    return (mask != 0ULL) ? (__ffsll(static_cast<long long>(mask)) - 1) : 0;
}

// Split an FP32 scalar into 2xBF16 (hi + lo) for FP32-accurate Tensor Core mma.sync
__device__ __forceinline__ void split_f32_to_2xbf16(float x, uint16_t& hi_bits, uint16_t& lo_bits) {
    const __nv_bfloat16 hi = __float2bfloat16_rn(x);
    const float rem = x - __bfloat162float(hi);
    const __nv_bfloat16 lo = __float2bfloat16_rn(rem);
    hi_bits = __bfloat16_as_ushort(hi);
    lo_bits = __bfloat16_as_ushort(lo);
}

__device__ __forceinline__ uint32_t pack_u16x2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// ============================================================================
// PART 1: Decode / Speculative Tree Verify / Multi-Slot Batch QSA Kernels
// ============================================================================

// 1a. Fused BF16 `idx_k_proj [128, 2048]` + `idx_q_proj [512, 2048]` GEMV/GEMM
//     Grid = 640 (0..127: idx_k_proj, 128..639: idx_q_proj), Block = 256 (8 warps)
__global__ void __launch_bounds__(256) qsa_idx_proj_verify_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    const uint16_t* __restrict__ w_idx_k, // [128, 2048] BF16
    const uint16_t* __restrict__ w_idx_q, // [512, 2048] BF16
    const float* __restrict__ idx_k_norm, // [128] F32 (recorded into d_qsa_idx_k_norm_ptrs)
    const float* __restrict__ d_mixed,    // [M, 2048] F32
    VerifyTreeMeta meta
) {
    __shared__ uint4 sm_w[kHiddenSize / 8]; // 4 KiB

    const int row_idx = blockIdx.x; // 0..639
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;   // 0..7
    const int lane    = tid & 31;

    // Key rows always run. Defer the larger Q projection until the sparse
    // predicate is known so dense decode still skips those weight reads.
    const bool is_q = row_idx >= kQsaIdxKeyDim;
    const int out_d = is_q ? (row_idx - kQsaIdxKeyDim) : row_idx;
    const uint16_t* w_base = is_q ? w_idx_q : w_idx_k;
    const size_t offset = static_cast<size_t>(out_d) * (kHiddenSize / 8) + tid;
    uint4 wv = make_uint4(0, 0, 0, 0);
    if (!is_q && w_base) wv = __ldg(reinterpret_cast<const uint4*>(w_base) + offset);
    pdl_wait();
    pdl_launch_dependents();

    if (row_idx == 0 && tid == 0 && pv.d_qsa_idx_k_norm_ptrs != nullptr) {
        pv.d_qsa_idx_k_norm_ptrs[qsa_layer_idx] = idx_k_norm;
    }

    // Dense rows never consume an index query. A graph bucket may cross
    // the sparse threshold, so check the actual positions on every replay.
    // All eight warps use the same predicate before the shared weight load.
    if (is_q && meta.d_pos) {
        const bool sparse = (lane < meta.M && meta.d_pos[lane] >= kQsaSelectionMaxCells) ||
            (lane + 32 < meta.M && meta.d_pos[lane + 32] >= kQsaSelectionMaxCells);
        if (!__any_sync(0xffffffffu, sparse)) return;
    }
    if (is_q && w_base) wv = __ldg(reinterpret_cast<const uint4*>(w_base) + offset);
    sm_w[tid] = wv;
    __syncthreads();

    for (int m = warp; m < meta.M; m += 8) {
        int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
        uint64_t tmask = 0ULL;
        const bool active = resolve_tree_row(meta, pv, m, slot_m, pos_m, tmask, parent_m, past_len_m);
        if (!active) {
            if (lane == 0) {
                if (is_q) {
                    pv.d_scratch_q_idx[static_cast<size_t>(m) * (kQsaIdxHeads * kQsaIdxKeyDim) + out_d] = 0.0f;
                } else {
                    pv.d_scratch_k_idx[static_cast<size_t>(m) * kQsaIdxKeyDim + out_d] = 0.0f;
                    if (meta.speculative && m < pv.max_tree_nodes) {
                        pv.d_spec_qsa_idx_raw[(static_cast<size_t>(qsa_layer_idx) * pv.max_tree_nodes + m) * kQsaIdxKeyDim + out_d] = 0.0f;
                    }
                }
            }
            continue;
        }

        if (is_q && pos_m < kQsaSelectionMaxCells) continue;
        const float4* x4 = reinterpret_cast<const float4*>(d_mixed + static_cast<size_t>(m) * kHiddenSize);
        float acc = 0.0f;
        #pragma unroll
        for (int j = lane; j < kHiddenSize / 8; j += 32) {
            const uint4 wv  = sm_w[j];
            const float4 xa = x4[2 * j];
            const float4 xb = x4[2 * j + 1];
            acc = fmaf(__uint_as_float(wv.x << 16),         xa.x, acc);
            acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
            acc = fmaf(__uint_as_float(wv.y << 16),         xa.z, acc);
            acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
            acc = fmaf(__uint_as_float(wv.z << 16),         xb.x, acc);
            acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
            acc = fmaf(__uint_as_float(wv.w << 16),         xb.z, acc);
            acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            if (is_q) {
                pv.d_scratch_q_idx[static_cast<size_t>(m) * (kQsaIdxHeads * kQsaIdxKeyDim) + out_d] = acc;
            } else {
                // Ground-truth QSA contract: raw idx_k_proj output rounds through FP16 before Block-4 pooling!
                const float rounded = fp16_bits_to_f32(f32_to_fp16_bits(acc));
                pv.d_scratch_k_idx[static_cast<size_t>(m) * kQsaIdxKeyDim + out_d] = rounded;
                if (meta.speculative && m < pv.max_tree_nodes) {
                    pv.d_spec_qsa_idx_raw[(static_cast<size_t>(qsa_layer_idx) * pv.max_tree_nodes + m) * kQsaIdxKeyDim + out_d] = rounded;
                }
            }
        }
    }
}

// 1b. Q / K / Idx-Q RMSNorm + Partial NeoX-64 RoPE + Quantized KV Write + Branch/Committed Block-4 Indexer Pool
//     Grid = (meta.M, 20), Block = 256 threads:
//       hj in [0..15]  : Q head `qh = hj` RMSNorm(256) + NeoX-64 RoPE -> d_scratch_q[m, qh, 256]
//       hj in [16..17] : KV head `kvh = hj - 16` RMSNorm(256) + NeoX-64 RoPE + quantize_kv_head256
//                        -> staged `d_spec_qsa_*` (if meta.speculative) or paged `d_kv_*` (if !meta.speculative)
//       hj == 18       : 4 Indexer Q heads RMSNorm(128) + NeoX-64 RoPE -> d_scratch_q_idx[m, 4, 128]
//       hj == 19       : Block-4 Indexer Key Pool:
//                        - if meta.speculative: each active row `m` with `pos_m + 1 > 2051` computes its branch-local
//                          completed 4-cell blocks `b in [past_len_m/4 .. (pos_m+1)/4)` into `d_scratch_branch_p`
//                        - if !meta.speculative (CTA m == 0): sequentially advances `d_idx_tail`, `d_idx_dead`,
//                          `d_page_idx_pooled`, and updates `d_slot_seq_len`!
__global__ void __launch_bounds__(256) qsa_prepare_qk_kv_idx_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    const float* __restrict__ attn_q_norm, // [256] F32
    const float* __restrict__ attn_k_norm, // [256] F32
    const float* __restrict__ idx_q_norm,  // [128] F32
    const float* __restrict__ idx_k_norm,  // [128] F32
    const float* __restrict__ d_q_full,    // [M, 8192] F32 (16 x [q(256), gate(256)])
    const float* __restrict__ d_k,         // [M, 512]  F32
    const float* __restrict__ d_v,         // [M, 512]  F32
    VerifyTreeMeta meta
) {
    const int m  = blockIdx.x;
    const int hj = blockIdx.y;
    const int d  = threadIdx.x; // 0..255
    if (m >= meta.M) return;

    const float* gain = hj < kQsaHeads ? attn_q_norm :
                         hj < kQsaHeads + kQsaKvHeads ? attn_k_norm : nullptr;
    const float gw = gain ? gain[d] : 1.0f;
    pdl_wait();
    pdl_launch_dependents();

    __shared__ float sm_vec[256];
    __shared__ float sm_red[8];

    int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
    uint64_t tmask = 0ULL;
    const bool active = resolve_tree_row(meta, pv, m, slot_m, pos_m, tmask, parent_m, past_len_m);

    // ------------------------------------------------------------------------
    // Case 1: Attention Query Head (hj in 0..15)
    // ------------------------------------------------------------------------
    if (hj < kQsaHeads) {
        const int qh = hj;
        float* q_dst = pv.d_scratch_q + (static_cast<size_t>(m) * kQsaHeads + qh) * kQsaHeadDim;
        if (!active) {
            q_dst[d] = 0.0f;
            return;
        }
        // Interleaved layout: [q(256), gate(256)] per head (stride 512 per head!)
        const float qx = d_q_full[(static_cast<size_t>(m) * kQsaHeads + qh) * (2 * kQsaHeadDim) + d];
        float sq = warp_sum_f32(qx * qx);
        if ((d & 31) == 0) sm_red[d >> 5] = sq;
        __syncthreads();
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ss += sm_red[w];
        const float rscale = rsqrtf(ss / static_cast<float>(kQsaHeadDim) + kRmsEps);
        sm_vec[d] = qx * rscale * gw;
        __syncthreads();

        float q_rot = sm_vec[d];
        if (d < kQsaRopeDim) {
            constexpr int kHalf = kQsaRopeDim / 2; // 32
            const int pair = (d < kHalf) ? d : (d - kHalf);
            float cs = 1.0f, sn = 0.0f;
            if (pos_m != 0) {
                rope_sincos_exact(image_pos(pv,slot_m,pos_m,pair), pv.d_inv_freq64[pair], cs, sn);
            }
            const float a = sm_vec[pair];
            const float b = sm_vec[pair + kHalf];
            q_rot = (d < kHalf) ? (a * cs - b * sn) : (a * sn + b * cs);
        }
        q_dst[d] = q_rot;
        return;
    }

    // ------------------------------------------------------------------------
    // Case 2: Attention KV Head (hj in 16..17)
    // ------------------------------------------------------------------------
    if (hj < kQsaHeads + kQsaKvHeads) {
        if (!active) return; // NEVER touch KV storage on padded inactive rows!
        const int kvh = hj - kQsaHeads;
        const size_t kv_in_off = (static_cast<size_t>(m) * kQsaKvHeads + kvh) * kQsaHeadDim + d;
        const float kx = d_k[kv_in_off];
        const float vx = d_v[kv_in_off];

        float sq = warp_sum_f32(kx * kx);
        if ((d & 31) == 0) sm_red[d >> 5] = sq;
        __syncthreads();
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ss += sm_red[w];
        const float rscale = rsqrtf(ss / static_cast<float>(kQsaHeadDim) + kRmsEps);
        sm_vec[d] = kx * rscale * gw;
        __syncthreads();

        float k_rot = sm_vec[d];
        if (d < kQsaRopeDim) {
            constexpr int kHalf = kQsaRopeDim / 2; // 32
            const int pair = (d < kHalf) ? d : (d - kHalf);
            float cs = 1.0f, sn = 0.0f;
            if (pos_m != 0) {
                rope_sincos_exact(image_pos(pv,slot_m,pos_m,pair), pv.d_inv_freq64[pair], cs, sn);
            }
            const float a = sm_vec[pair];
            const float b = sm_vec[pair + kHalf];
            k_rot = (d < kHalf) ? (a * cs - b * sn) : (a * sn + b * cs);
        }
        __syncthreads();

        if (meta.speculative) {
            if (m >= pv.max_tree_nodes) return;
            const size_t srow = spec_kv_row_idx(pv.max_tree_nodes, qsa_layer_idx, m, kvh);
            quantize_kv_head256(
                pv.kv_precision,
                k_rot,
                d,
                sm_red,
                pv.d_spec_qsa_k_codes ? (pv.d_spec_qsa_k_codes + srow * kv_codes(pv.kv_precision)) : nullptr,
                pv.d_spec_qsa_k_scales ? (pv.d_spec_qsa_k_scales + srow * kv_scales(pv.kv_precision)) : nullptr,
                pv.d_spec_qsa_k_bf16 ? (pv.d_spec_qsa_k_bf16 + srow * kQsaHeadDim) : nullptr);
            quantize_kv_head256(
                pv.kv_precision,
                vx,
                d,
                sm_red,
                pv.d_spec_qsa_v_codes ? (pv.d_spec_qsa_v_codes + srow * kv_codes(pv.kv_precision)) : nullptr,
                pv.d_spec_qsa_v_scales ? (pv.d_spec_qsa_v_scales + srow * kv_scales(pv.kv_precision)) : nullptr,
                pv.d_spec_qsa_v_bf16 ? (pv.d_spec_qsa_v_bf16 + srow * kQsaHeadDim) : nullptr);
        } else {
            const int lpage = pos_m / kKvPageSize;
            const int cpage = pos_m % kKvPageSize;
            if (lpage >= pv.max_pages_per_slot) return;
            const int phys = pv.d_page_table[static_cast<size_t>(slot_m) * pv.max_pages_per_slot + lpage];
            if (phys < 0) return;
            const size_t prow = paged_kv_row_idx(phys, qsa_layer_idx, kvh, cpage);
            quantize_kv_head256(
                pv.kv_precision,
                k_rot,
                d,
                sm_red,
                pv.d_kv_k_codes ? (pv.d_kv_k_codes + prow * kv_codes(pv.kv_precision)) : nullptr,
                pv.d_kv_k_scales ? (pv.d_kv_k_scales + prow * kv_scales(pv.kv_precision)) : nullptr,
                pv.d_kv_k_bf16 ? (pv.d_kv_k_bf16 + prow * kQsaHeadDim) : nullptr);
            quantize_kv_head256(
                pv.kv_precision,
                vx,
                d,
                sm_red,
                pv.d_kv_v_codes ? (pv.d_kv_v_codes + prow * kv_codes(pv.kv_precision)) : nullptr,
                pv.d_kv_v_scales ? (pv.d_kv_v_scales + prow * kv_scales(pv.kv_precision)) : nullptr,
                pv.d_kv_v_bf16 ? (pv.d_kv_v_bf16 + prow * kQsaHeadDim) : nullptr);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Case 3: 4 Indexer Query Heads RMSNorm(128) + Partial NeoX-64 RoPE (hj == 18)
    // ------------------------------------------------------------------------
    if (hj == 18) {
        if (active && pos_m < kQsaSelectionMaxCells) return;
        const int half_blk = d >> 7;  // 0 or 1 (128 threads = 4 warps per head)
        const int dl       = d & 127; // 0..127
        float* qi_base = pv.d_scratch_q_idx + static_cast<size_t>(m) * (kQsaIdxHeads * kQsaIdxKeyDim);
        if (!active) {
            qi_base[(half_blk + 0) * kQsaIdxKeyDim + dl] = 0.0f;
            qi_base[(half_blk + 2) * kQsaIdxKeyDim + dl] = 0.0f;
            return;
        }
        const float gw = idx_q_norm ? idx_q_norm[dl] : 1.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ih = pass * 2 + half_blk; // 0..3
            const float x = qi_base[ih * kQsaIdxKeyDim + dl];
            float sq = warp_sum_f32(x * x);
            if ((dl & 31) == 0) sm_red[(half_blk * 4) + (dl >> 5)] = sq;
            __syncthreads();
            const float ss = sm_red[half_blk * 4 + 0] + sm_red[half_blk * 4 + 1] +
                             sm_red[half_blk * 4 + 2] + sm_red[half_blk * 4 + 3];
            const float rscale = rsqrtf(ss / static_cast<float>(kQsaIdxKeyDim) + kRmsEps);
            sm_vec[half_blk * 128 + dl] = x * rscale * gw;
            __syncthreads();

            float y = sm_vec[half_blk * 128 + dl];
            if (dl < kQsaRopeDim) {
                constexpr int kHalf = kQsaRopeDim / 2; // 32
                const int pair = (dl < kHalf) ? dl : (dl - kHalf);
                float cs = 1.0f, sn = 0.0f;
                if (pos_m != 0) {
                    rope_sincos_exact(image_pos(pv,slot_m,pos_m,pair), pv.d_inv_freq64[pair], cs, sn);
                }
                const float a = sm_vec[half_blk * 128 + pair];
                const float b = sm_vec[half_blk * 128 + pair + kHalf];
                y = (dl < kHalf) ? (a * cs - b * sn) : (a * sn + b * cs);
            }
            qi_base[ih * kQsaIdxKeyDim + dl] = y;
            __syncthreads();
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Case 4: Block-4 Indexer Key Pooling (hj == 19)
    // ------------------------------------------------------------------------
    if (hj == 19) {
        const float kw = (d < kQsaIdxKeyDim && idx_k_norm != nullptr) ? idx_k_norm[d] : 1.0f;

        if (meta.speculative) {
            // Parallel per-node branch-local completed block pooling (needed when n_kv > 2051)
            if (!active || m >= pv.max_tree_nodes) return;
            const int n_kv_m  = pos_m + 1;
            if (n_kv_m <= kQsaSelectionMaxCells) return;

            const int b_start = past_len_m / kQsaIdxBlock;
            const int n_bid_m = n_kv_m / kQsaIdxBlock;
            const float* tail = pv.d_idx_tail +
                ((static_cast<size_t>(slot_m) * kNumQsaLayers + qsa_layer_idx) * 3) * kQsaIdxKeyDim;

            for (int b = b_start; b < n_bid_m; ++b) {
                const int local_b = b - b_start;
                if (local_b >= kMaxSpecIdxBlocks) break;

                float mean = 0.0f;
                if (d < kQsaIdxKeyDim) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < kQsaIdxBlock; ++j) {
                        const int c_pos = b * kQsaIdxBlock + j;
                        float v_j = 0.0f;
                        if (c_pos < past_len_m) {
                            v_j = tail[j * kQsaIdxKeyDim + d];
                        } else {
                            const int anc = nth_set_bit64(tmask, c_pos - past_len_m);
                            v_j = pv.d_scratch_k_idx[static_cast<size_t>(anc) * kQsaIdxKeyDim + d];
                        }
                        sum = (j == 0) ? v_j : __fadd_rn(sum, v_j);
                    }
                    mean = 0.25f * sum;
                }

                float sq = (d < kQsaIdxKeyDim) ? (mean * mean) : 0.0f;
                sq = warp_sum_f32(sq);
                if ((d & 31) == 0) sm_red[d >> 5] = sq;
                __syncthreads();
                const float ss = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
                const float rscale = rsqrtf(ss / static_cast<float>(kQsaIdxKeyDim) + kRmsEps);
                if (d < kQsaIdxKeyDim) {
                    sm_vec[d] = mean * rscale * kw;
                }
                __syncthreads();

                if (d < kQsaIdxKeyDim) {
                    const int rope_pos = b * kQsaIdxBlock;
                    float y = sm_vec[d];
                    if (d < kQsaRopeDim) {
                        constexpr int kHalf = kQsaRopeDim / 2;
                        const int pair = (d < kHalf) ? d : (d - kHalf);
                        float cs = 1.0f, sn = 0.0f;
                        if (rope_pos != 0) {
                            rope_sincos_exact(image_pos(pv,slot_m,rope_pos,pair), pv.d_inv_freq64[pair], cs, sn);
                        }
                        const float a = sm_vec[pair];
                        const float z = sm_vec[pair + kHalf];
                        y = (d < kHalf) ? (a * cs - z * sn) : (a * sn + z * cs);
                    }
                    pv.d_scratch_branch_p[
                        ((static_cast<size_t>(m) * kMaxSpecIdxBlocks + local_b) * kQsaIdxKeyDim) + d] = y;
                }
                __syncthreads();
            }
        } else if (m == 0) {
            // Non-speculative commit path: CTA m==0 iterates r = 0..M-1 in order so multi-token chains
            // on the same slot never race on d_idx_tail!
            for (int r = 0; r < meta.M; ++r) {
                int slot_r = 0, pos_r = -1, par_r = -1, past_r = 0;
                uint64_t mask_r = 0ULL;
                const bool act_r = resolve_tree_row(meta, pv, r, slot_r, pos_r, mask_r, par_r, past_r);
                if (!act_r) continue;

                float* tail = pv.d_idx_tail +
                    ((static_cast<size_t>(slot_r) * kNumQsaLayers + qsa_layer_idx) * 3) * kQsaIdxKeyDim;
                float* dead = pv.d_idx_dead +
                    (static_cast<size_t>(slot_r) * kNumQsaLayers + qsa_layer_idx) * kQsaIdxKeyDim;
                const float incoming = (d < kQsaIdxKeyDim)
                    ? pv.d_scratch_k_idx[static_cast<size_t>(r) * kQsaIdxKeyDim + d]
                    : 0.0f;

                const int slot4 = pos_r % kQsaIdxBlock;
                if (d < kQsaIdxKeyDim && slot4 < kQsaIdxBlock - 1) {
                    tail[slot4 * kQsaIdxKeyDim + d] = incoming;
                }

                if (pos_r == 0 || slot4 == kQsaIdxBlock - 1) {
                    float mean = 0.0f;
                    if (d < kQsaIdxKeyDim) {
                        float sum = (pos_r == 0) ? incoming : tail[0 * kQsaIdxKeyDim + d];
                        #pragma unroll
                        for (int j = 1; j < kQsaIdxBlock; ++j) {
                            sum = __fadd_rn(sum, (pos_r == 0 || j == kQsaIdxBlock - 1) ? incoming : tail[j * kQsaIdxKeyDim + d]);
                        }
                        mean = 0.25f * sum;
                    }
                    float sq = (d < kQsaIdxKeyDim) ? (mean * mean) : 0.0f;
                    sq = warp_sum_f32(sq);
                    if ((d & 31) == 0) sm_red[d >> 5] = sq;
                    __syncthreads();
                    const float ss = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
                    const float rscale = rsqrtf(ss / static_cast<float>(kQsaIdxKeyDim) + kRmsEps);
                    if (d < kQsaIdxKeyDim) {
                        sm_vec[d] = mean * rscale * kw;
                    }
                    __syncthreads();

                    if (d < kQsaIdxKeyDim) {
                        const int b = pos_r / kQsaIdxBlock;
                        const int rope_pos = (pos_r == 0) ? 0 : (b * kQsaIdxBlock);
                        float y = sm_vec[d];
                        if (d < kQsaRopeDim) {
                            constexpr int kHalf = kQsaRopeDim / 2;
                            const int pair = (d < kHalf) ? d : (d - kHalf);
                            float cs = 1.0f, sn = 0.0f;
                            if (rope_pos != 0) {
                                rope_sincos_exact(image_pos(pv,slot_r,rope_pos,pair), pv.d_inv_freq64[pair], cs, sn);
                            }
                            const float a = sm_vec[pair];
                            const float z = sm_vec[pair + kHalf];
                            y = (d < kHalf) ? (a * cs - z * sn) : (a * sn + z * cs);
                        }
                        if (pos_r == 0) {
                            dead[d] = y;
                        }
                        if (slot4 == kQsaIdxBlock - 1) {
                            const int lpage = pos_r / kKvPageSize;
                            if (lpage < pv.max_pages_per_slot) {
                                const int phys = pv.d_page_table[static_cast<size_t>(slot_r) * pv.max_pages_per_slot + lpage];
                                if (phys >= 0) {
                                    const int sub_b = b % kQsaIdxBlocksPerPage;
                                    pv.d_page_idx_pooled[paged_idx_pooled_offset(phys, qsa_layer_idx, sub_b) + d] = y;
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                // Update d_slot_seq_len when explicit d_pos is supplied or on final model layer (qsa_layer_idx == 9)
                if (d == 0 && (meta.d_pos != nullptr || qsa_layer_idx == kNumQsaLayers - 1)) {
                    const int next_len = pos_r + 1;
                    if (next_len > pv.d_slot_seq_len[slot_r]) {
                        pv.d_slot_seq_len[slot_r] = next_len;
                    }
                }
                __syncthreads();
            }
        }
    }
}

// 1c. Strided Block-4 ReLU Indexer Scorer (CUDA-Graph safe fixed grid `dim3(64, M)`, Block = 256 = 8 warps)
//     Exits in < 1 us when `n_kv <= 2051`; otherwise pins `q_idx[m, 4, 128]` in registers and scores all
//     blocks `b in [0 .. n_bid]` across paged `d_page_idx_pooled`, branch `d_scratch_branch_p`, and `d_idx_dead`.
__global__ void __launch_bounds__(256) qsa_score_blocks_verify_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    VerifyTreeMeta meta
) {
    pdl_wait();
    pdl_launch_dependents();
    const int m    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31 (each lane owns float4 at lane*4)
    if (m >= meta.M || m >= pv.score_batch_rows) return;

    int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
    uint64_t tmask = 0ULL;
    const bool active = resolve_tree_row(meta, pv, m, slot_m, pos_m, tmask, parent_m, past_len_m);
    const int n_kv_m = pos_m + 1;
    if (!active || n_kv_m <= kQsaSelectionMaxCells) return;

    const int n_bid_m = n_kv_m / kQsaIdxBlock;
    const int b_commit_end = meta.speculative ? (past_len_m / kQsaIdxBlock) : n_bid_m;

    // Load all 4 indexer query heads [4, 128] into warp registers once!
    const float* q_base = pv.d_scratch_q_idx + static_cast<size_t>(m) * (kQsaIdxHeads * kQsaIdxKeyDim) + lane * 4;
    float4 q_reg[kQsaIdxHeads];
    #pragma unroll
    for (int h = 0; h < kQsaIdxHeads; ++h) {
        q_reg[h] = *reinterpret_cast<const float4*>(q_base + h * kQsaIdxKeyDim);
    }

    const int32_t* slot_pt = pv.d_page_table + static_cast<size_t>(slot_m) * pv.max_pages_per_slot;
    const float* dead_ptr  = pv.d_idx_dead + (static_cast<size_t>(slot_m) * kNumQsaLayers + qsa_layer_idx) * kQsaIdxKeyDim;
    float* scores_out      = pv.d_scratch_scores + static_cast<size_t>(m) * pv.max_blocks_per_slot;

    const int stride = gridDim.x * 8;
    for (int b = blockIdx.x * 8 + warp; b <= n_bid_m && b < pv.max_blocks_per_slot; b += stride) {
        const float* key_ptr = nullptr;
        if (b == n_bid_m) {
            key_ptr = dead_ptr;
        } else if (b < b_commit_end) {
            const int lpage = b / kQsaIdxBlocksPerPage;
            const int sub_b = b % kQsaIdxBlocksPerPage;
            const int phys  = (lpage < pv.max_pages_per_slot) ? slot_pt[lpage] : -1;
            if (phys >= 0) {
                key_ptr = pv.d_page_idx_pooled + paged_idx_pooled_offset(phys, qsa_layer_idx, sub_b);
            }
        } else if (meta.speculative && m < pv.max_tree_nodes) {
            const int local_b = b - b_commit_end;
            if (local_b >= 0 && local_b < kMaxSpecIdxBlocks) {
                key_ptr = pv.d_scratch_branch_p +
                    ((static_cast<size_t>(m) * kMaxSpecIdxBlocks + local_b) * kQsaIdxKeyDim);
            }
        }

        const float4 k4 = key_ptr ? *reinterpret_cast<const float4*>(key_ptr + lane * 4)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float score = 0.0f;
        #pragma unroll
        for (int h = 0; h < kQsaIdxHeads; ++h) {
            float dot = k4.x * q_reg[h].x + k4.y * q_reg[h].y + k4.z * q_reg[h].z + k4.w * q_reg[h].w;
            dot = warp_sum_f32(dot);
            score += (dot > 0.0f) ? dot : 0.0f;
        }
        if (lane == 0) {
            if (b == n_bid_m && (n_kv_m % kQsaIdxBlock) != 0) {
                score += 1.0e9f;
            }
            scores_out[b] = score;
        }
    }
}

// Warp-parallel digit finder for 1024-thread Radix Top-K
__device__ __forceinline__ void choose_radix_topk_digit(
    const int* bins256,
    int width,
    int above,
    int& out_digit,
    int& out_above
) {
    const int lane = threadIdx.x & 31;
    int h[8];
    int loc = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = bins256[lane * 8 + i];
        loc += h[i];
    }
    int sfx = loc;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, sfx, o);
        if (lane + o < 32) sfx += y;
    }
    int cum = above + sfx - loc;
    int d_hit = -1;
    int ca_hit = 0;
    #pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (d_hit < 0 && cum + h[i] >= width) {
            d_hit = lane * 8 + i;
            ca_hit = cum;
        }
        cum += h[i];
    }
    const unsigned mask = __ballot_sync(0xffffffffu, d_hit >= 0);
    if (mask != 0u) {
        const int src = 31 - __clz(mask);
        d_hit  = __shfl_sync(0xffffffffu, d_hit, src);
        ca_hit = __shfl_sync(0xffffffffu, ca_hit, src);
    } else {
        d_hit  = 0;
        ca_hit = above + sfx - h[0];
    }
    if (lane == 0) {
        out_digit = d_hit;
        out_above = ca_hit;
    }
}

// Device helper: 1024-thread Exact 4-Pass 8-Bit Radix Top-2051 Cell Selector
// Emits `width = kQsaSelectionMaxCells (2051)` strictly ascending logical cell indices into `out_ids`
// with ties broken by lowest block/cell index!
__device__ void radix_select_top2051_cells(
    const float* __restrict__ sc,
    int n_kv,
    int32_t* __restrict__ out_ids,
    int (&hist)[32][256],
    int (&s_gt)[32],
    int (&s_eq)[32],
    int& s_digit,
    int& s_above
) {
    constexpr int kThreads = 1024;
    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;

    const int n_bid = n_kv / kQsaIdxBlock;
    const int nb    = n_bid + 1;
    const int width = kQsaSelectionMaxCells;
    const int tail_w = n_kv - n_bid * kQsaIdxBlock;

    uint32_t prefix = 0u;
    int above = 0;

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) {
            hist[warp][i] = 0;
        }
        __syncwarp();

        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = t; b < nb; b += kThreads) {
            const int w = (b < n_bid) ? kQsaIdxBlock : tail_w;
            if (w == 0) continue;
            const uint32_t k = qsa_score_order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) {
                atomicAdd(&hist[warp][(k >> shift) & 255u], w);
            }
        }
        __syncthreads();

        if (t < 256) {
            int sum = 0;
            #pragma unroll
            for (int w2 = 0; w2 < 32; ++w2) {
                sum += hist[w2][t];
            }
            hist[0][t] = sum;
        }
        __syncthreads();

        if (warp == 0) {
            choose_radix_topk_digit(hist[0], width, above, s_digit, s_above);
        }
        __syncthreads();

        prefix |= (static_cast<uint32_t>(s_digit) << shift);
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int rows_per_warp = (nb + kThreads - 1) / kThreads;
    const int w0 = warp * 32 * rows_per_warp;
    const int w_end = min(nb, w0 + 32 * rows_per_warp);

    int gt = 0, eq = 0;
    for (int b = w0 + lane; b < w_end; b += 32) {
        const int w = (b < n_bid) ? kQsaIdxBlock : tail_w;
        if (w == 0) continue;
        const uint32_t k = qsa_score_order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) {
        s_gt[warp] = gt;
        s_eq[warp] = eq;
    }
    __syncthreads();

    // Exclusive warp prefixes preserve both logical cell order and
    // earliest-index tie breaking, including partially selected blocks.
    if (warp == 0) {
        const int g = s_gt[lane], e = s_eq[lane];
        int pg = g, pe = e;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yg = __shfl_up_sync(0xffffffffu, pg, o);
            const int ye = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) {
                pg += yg;
                pe += ye;
            }
        }
        s_gt[lane] = pg - g + min(eq_budget, pe - e);
        s_eq[lane] = pe - e;
    }
    __syncthreads();

    int run_sel = s_gt[warp];
    int run_eq  = s_eq[warp];
    for (int r0 = w0; r0 < w_end; r0 += 32) {
        const int b = r0 + lane;
        const int w = (b < nb) ? ((b < n_bid) ? kQsaIdxBlock : tail_w) : 0;
        const uint32_t k = (w > 0) ? qsa_score_order_key(sc[b]) : 0u;
        const int my_gt = (w > 0 && k > thr) ? w : 0;
        const int my_eq = (w > 0 && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;

        int pe = my_eq;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = (left < 0) ? 0 : ((left > my_eq) ? my_eq : left);
        const int my_sel = my_gt + take;

        int ps = my_sel;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }

        int32_t* dst = out_ids + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) {
            dst[c] = b * kQsaIdxBlock + c;
        }
        run_eq  += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

// 1d. Verify Radix Top-2051 Kernel (Grid = M, Block = 1024)
__global__ void __launch_bounds__(1024, 1) qsa_radix_topk_verify_kernel(
    AttnPoolDeviceView pv,
    VerifyTreeMeta meta
) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ int hist[32][256];
    __shared__ int s_gt[32];
    __shared__ int s_eq[32];
    __shared__ int s_digit, s_above;

    const int m = blockIdx.x;
    if (m >= meta.M) return;

    int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
    uint64_t tmask = 0ULL;
    const bool active = resolve_tree_row(meta, pv, m, slot_m, pos_m, tmask, parent_m, past_len_m);
    if (!active) {
        if (threadIdx.x == 0) pv.d_scratch_sel_cnt[m] = 0;
        return;
    }

    const int n_kv_m = pos_m + 1;
    if (n_kv_m <= kQsaSelectionMaxCells) {
        // Exact dense bypass: zero top-k overhead!
        if (threadIdx.x == 0) pv.d_scratch_sel_cnt[m] = -1;
        return;
    }

    const float* sc = pv.d_scratch_scores + static_cast<size_t>(m) * pv.max_blocks_per_slot;
    int32_t* out_ids = pv.d_scratch_sel_ids + static_cast<size_t>(m) * kQsaSelectionMaxCells;
    radix_select_top2051_cells(sc, n_kv_m, out_ids, hist, s_gt, s_eq, s_digit, s_above);

    if (threadIdx.x == 0) {
        pv.d_scratch_sel_cnt[m] = kQsaSelectionMaxCells;
    }
}

// 1e. 32-Way Split-KV GQA Flash-Decoding Kernel
//     Grid = (kQsaDecodeSplits = 32, kQsaKvHeads = 2, M), Block = 256 threads (8 warps):
//     - Collaborative 8-cell KV tile load & INT8/FP8/BF16 dequantize ONCE per KV head into 16 KiB smem!
//     - Warp `g in 0..7` owns query head `qh = kvh * 8 + g` (`8` dims per lane in registers)!
//     - Double-buffers 2 x 8 KV tiles (32 KiB SMEM, 3 CTAs/SM) to overlap next-tile load/dequant
//       with current-tile softmax and cut barriers in half while preserving exact 0-ULP order.
template<KvPrecision Precision, bool AlwaysDense = false>
__global__ void __launch_bounds__(256, 3) qsa_split_kv_gqa_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    VerifyTreeMeta meta
) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int kTileKv = 8;
    __shared__ __align__(16) float sm_k[2][kTileKv][kQsaHeadDim]; // 16 KiB
    __shared__ __align__(16) float sm_v[2][kTileKv][kQsaHeadDim]; // 16 KiB

    const int split = blockIdx.x; // 0..31
    const int kvh   = blockIdx.y; // 0..1
    const int m     = blockIdx.z; // 0..M-1
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7 (both KV loader row and GQA query head!)
    const int lane  = tid & 31;   // 0..31 (owns dims lane*8 .. lane*8+7)

    const int qh = kvh * kQsaGqaGroup + warp; // 0..15
    const size_t split_meta_idx =
        (static_cast<size_t>(m) * kQsaDecodeSplits + split) * kQsaHeads + qh;
    float* out_o = pv.d_scratch_split_o + split_meta_idx * kQsaHeadDim;

    int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
    uint64_t tmask = 0ULL;
    const bool active = resolve_tree_row(meta, pv, m, slot_m, pos_m, tmask, parent_m, past_len_m);
    if (!active) {
        if (lane == 0) {
            pv.d_scratch_split_m[split_meta_idx] = -FLT_MAX;
            pv.d_scratch_split_l[split_meta_idx] = 0.0f;
        }
        return;
    }

    const int sel_cnt = AlwaysDense ? -1 : pv.d_scratch_sel_cnt[m];
    const int tree_cells = __popcll(tmask);
    const int total_vis = (AlwaysDense || sel_cnt < 0) ? (past_len_m + tree_cells) : sel_cnt;
    const int per_split = (total_vis + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
    const int s_begin   = min(total_vis, split * per_split);
    const int s_end     = min(total_vis, s_begin + per_split);

    if (s_begin >= s_end) {
        if (lane == 0) {
            pv.d_scratch_split_m[split_meta_idx] = -FLT_MAX;
            pv.d_scratch_split_l[split_meta_idx] = 0.0f;
        }
        return;
    }

    // Pin Q[qh, lane*8 .. lane*8+7] * (1 / sqrt(256)) in registers!
    constexpr float kScale = 0.0625f; // 1.0f / sqrt(256.0f)
    const int d0 = lane * 8;
    const float* q_ptr = pv.d_scratch_q + (static_cast<size_t>(m) * kQsaHeads + qh) * kQsaHeadDim + d0;
    float4 q0 = *reinterpret_cast<const float4*>(q_ptr);
    float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 4);
    q0.x *= kScale; q0.y *= kScale; q0.z *= kScale; q0.w *= kScale;
    q1.x *= kScale; q1.y *= kScale; q1.z *= kScale; q1.w *= kScale;

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_i   = -FLT_MAX;
    float l_i   = 0.0f;

    const int32_t* slot_pt = pv.d_page_table + static_cast<size_t>(slot_m) * pv.max_pages_per_slot;
    const int32_t* sel_ids = AlwaysDense ? nullptr
                           : (pv.d_scratch_sel_ids + static_cast<size_t>(m) * kQsaSelectionMaxCells);

    // Store the two float4 halves separately. Consecutive lanes then
    // touch consecutive shared banks in both halves of each KV row.
    const int lo = lane * 4;
    const int hi = lo + kQsaHeadDim / 2;

    auto fetch_tile = [&](int base, float4& lk0, float4& lk1, float4& lv0, float4& lv1) {
        lk0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        lk1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        lv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        lv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (base + warp >= s_end) return;
        const int c_pos = (AlwaysDense || sel_cnt < 0) ? (base + warp) : sel_ids[base + warp];
        if (meta.speculative && c_pos >= past_len_m) {
            const int off = c_pos - past_len_m;
            const int anc = (off >= 0 && off < tree_cells) ? nth_set_bit64(tmask, off) : m;
            if (anc >= 0 && anc < pv.max_tree_nodes) {
                const size_t srow = spec_kv_row_idx(pv.max_tree_nodes, qsa_layer_idx, anc, kvh);
                lk0 = load_kv_float4(Precision, srow, d0,     pv.d_spec_qsa_k_codes, pv.d_spec_qsa_k_scales, pv.d_spec_qsa_k_bf16);
                lk1 = load_kv_float4(Precision, srow, d0 + 4, pv.d_spec_qsa_k_codes, pv.d_spec_qsa_k_scales, pv.d_spec_qsa_k_bf16);
                lv0 = load_kv_float4(Precision, srow, d0,     pv.d_spec_qsa_v_codes, pv.d_spec_qsa_v_scales, pv.d_spec_qsa_v_bf16);
                lv1 = load_kv_float4(Precision, srow, d0 + 4, pv.d_spec_qsa_v_codes, pv.d_spec_qsa_v_scales, pv.d_spec_qsa_v_bf16);
            }
        } else if (c_pos >= 0 && c_pos < pv.max_context) {
            const int lpage = c_pos / kKvPageSize;
            const int cpage = c_pos % kKvPageSize;
            const int phys  = (lpage < pv.max_pages_per_slot) ? slot_pt[lpage] : -1;
            if (phys >= 0) {
                const size_t prow = paged_kv_row_idx(phys, qsa_layer_idx, kvh, cpage);
                lk0 = load_kv_float4(Precision, prow, d0,     pv.d_kv_k_codes, pv.d_kv_k_scales, pv.d_kv_k_bf16);
                lk1 = load_kv_float4(Precision, prow, d0 + 4, pv.d_kv_k_codes, pv.d_kv_k_scales, pv.d_kv_k_bf16);
                lv0 = load_kv_float4(Precision, prow, d0,     pv.d_kv_v_codes, pv.d_kv_v_scales, pv.d_kv_v_bf16);
                lv1 = load_kv_float4(Precision, prow, d0 + 4, pv.d_kv_v_codes, pv.d_kv_v_scales, pv.d_kv_v_bf16);
            }
        }
    };

    float4 lk0, lk1, lv0, lv1;
    fetch_tile(s_begin, lk0, lk1, lv0, lv1);

    int stage = 0;
    for (int base = s_begin; base < s_end; base += kTileKv, stage ^= 1) {
        const int tile_n = min(kTileKv, s_end - base);
        if (warp < tile_n) {
            *reinterpret_cast<float4*>(&sm_k[stage][warp][lo]) = lk0;
            *reinterpret_cast<float4*>(&sm_k[stage][warp][hi]) = lk1;
            *reinterpret_cast<float4*>(&sm_v[stage][warp][lo]) = lv0;
            *reinterpret_cast<float4*>(&sm_v[stage][warp][hi]) = lv1;
        }
        __syncthreads();

        // Prefetch & dequantize next tile into registers BEFORE running softmax on `stage`!
        const int next_base = base + kTileKv;
        if (next_base < s_end) fetch_tile(next_base, lk0, lk1, lv0, lv1);

        // Interleave two independent query-key products per warp.
        #pragma unroll 2
        for (int t = 0; t < tile_n; ++t) {
            const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[stage][t][lo]);
            const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[stage][t][hi]);
            float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w +
                        q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w;
            const float s = warp_sum_f32(dot);

            const float m_new = fmaxf(m_i, s);
            const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
            const float p     = expf(s - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            const float4 v0 = *reinterpret_cast<const float4*>(&sm_v[stage][t][lo]);
            const float4 v1 = *reinterpret_cast<const float4*>(&sm_v[stage][t][hi]);
            acc0.x = fmaf(p, v0.x, acc0.x * alpha);
            acc0.y = fmaf(p, v0.y, acc0.y * alpha);
            acc0.z = fmaf(p, v0.z, acc0.z * alpha);
            acc0.w = fmaf(p, v0.w, acc0.w * alpha);
            acc1.x = fmaf(p, v1.x, acc1.x * alpha);
            acc1.y = fmaf(p, v1.y, acc1.y * alpha);
            acc1.z = fmaf(p, v1.z, acc1.z * alpha);
            acc1.w = fmaf(p, v1.w, acc1.w * alpha);
        }
    }

    *reinterpret_cast<float4*>(out_o + d0)     = acc0;
    *reinterpret_cast<float4*>(out_o + d0 + 4) = acc1;
    if (lane == 0) {
        pv.d_scratch_split_m[split_meta_idx] = m_i;
        pv.d_scratch_split_l[split_meta_idx] = l_i;
    }
}

// 1f. Split-KV Log-Sum-Exp Merge + Fused Sigmoid Output Gate Kernel
//     Grid = (kQsaHeads = 16, M), Block = 256 threads (1 thread per head_dim)
__global__ void __launch_bounds__(256) qsa_split_kv_merge_gate_kernel(
    AttnPoolDeviceView pv,
    const float* __restrict__ d_q_full,    // [M, 8192] F32 ([q(256), gate(256)] per head)
    float* __restrict__ d_gated_out,       // [M, 4096] F32
    VerifyTreeMeta meta
) {
    pdl_wait();
    pdl_launch_dependents();
    const int qh = blockIdx.x; // 0..15
    const int m  = blockIdx.y; // 0..M-1
    const int d  = threadIdx.x;
    if (qh >= kQsaHeads || m >= meta.M) return;

    const size_t out_idx = (static_cast<size_t>(m) * kQsaHeads + qh) * kQsaHeadDim + d;

    int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
    uint64_t tmask = 0ULL;
    const bool active = resolve_tree_row(meta, pv, m, slot_m, pos_m, tmask, parent_m, past_len_m);
    if (!active) {
        d_gated_out[out_idx] = 0.0f;
        return;
    }

    // One warp computes the split weights for all 256 output dimensions.
    // Keep the ordered fused accumulations used by the split-KV decoder.
    static_assert(kQsaDecodeSplits == 32);
    __shared__ float weights[kQsaDecodeSplits];
    __shared__ float sums[kQsaDecodeSplits];
    if (d < kQsaDecodeSplits) {
        const size_t idx = (static_cast<size_t>(m) * kQsaDecodeSplits + d) * kQsaHeads + qh;
        const float l = pv.d_scratch_split_l[idx];
        const float mx = l > 0.0f ? pv.d_scratch_split_m[idx] : -FLT_MAX;
        const float top = warp_max_f32(mx);
        weights[d] = expf(mx - top);
        sums[d] = l;
    }
    __syncthreads();

    float o_acc = 0.0f;
    float l_acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < kQsaDecodeSplits; ++s) {
        const float ls = sums[s];
        if (ls > 0.0f) {
            const float w = weights[s];
            const size_t idx = (static_cast<size_t>(m) * kQsaDecodeSplits + s) * kQsaHeads + qh;
            o_acc = fmaf(w, pv.d_scratch_split_o[idx * kQsaHeadDim + d], o_acc);
            l_acc = fmaf(w, ls, l_acc);
        }
    }

    const float attn_val = (l_acc > 0.0f) ? (o_acc / l_acc) : 0.0f;
    const float gate_val = d_q_full[(static_cast<size_t>(m) * kQsaHeads + qh) * (2 * kQsaHeadDim) + kQsaHeadDim + d];
    const float sig_gate = 1.0f / (1.0f + expf(-gate_val));
    d_gated_out[out_idx] = attn_val * sig_gate;
}

// ============================================================================
// PART 2: High-Throughput Blackwell Tensor Core (`mma.sync`) QSA Prefill Kernels
// ============================================================================

// Each 64x128 tile projects either all K coordinates or one full Q head.
// Skip dense Q rows, but always retain K for future sparse tokens. A warp
// accumulates 32x64 with the same low-then-high BF16 dot order as the 32x32 prefill tile.
__global__ void __launch_bounds__(128, 2) qsa_prefill_idx_proj_tc_kernel(
    AttnPoolDeviceView pv, int qsa_layer_idx, int T, int dense_limit,
    const uint16_t* __restrict__ w_idx_k,
    const uint16_t* __restrict__ w_idx_q,
    const float* __restrict__ idx_k_norm,
    const float* __restrict__ d_mixed
) {
    constexpr int kM = 64, kN = 128, kK = 32, kStride = kK + 8;
    static_assert(kQsaIdxKeyDim == kN);
    __shared__ __align__(16) uint16_t sm_hi[kM][kStride], sm_lo[kM][kStride], sm_w[kN][kStride];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * kM;
    const int n0 = blockIdx.y * kN;
    if (n0 && m0 + kM <= dense_limit) return;
    if (!n0 && !m0 && !tid && pv.d_qsa_idx_k_norm_ptrs) {
        pv.d_qsa_idx_k_norm_ptrs[qsa_layer_idx] = idx_k_norm;
    }
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 64;
    const uint16_t* w = n0 ? w_idx_q : w_idx_k;
    const auto* src = d_mixed + kHiddenSize * m0;
    const int offset = n0 ? n0 - kN : 0;
    float acc[2][8][4] = {};

    float4 x[4];
    auto load_x = [&](int k0) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = p * 16 + (tid >> 3);
            const int c = (tid & 7) * 4;
            x[p] = m0 + r < T
                ? *reinterpret_cast<const float4*>(src + r * kHiddenSize + k0 + c) : make_float4(0, 0, 0, 0);
        }
    };
    load_x(0);
    #pragma unroll 1
    for (int k0 = 0; k0 < kHiddenSize; k0 += kK) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = p * 32 + (tid >> 2);
            const int c = (tid & 3) * 8;
            const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_w[r][c]));
            const auto* row = w ? w + (offset + r) * kHiddenSize + k0 + c : nullptr;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(row), "r"(w ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = p * 16 + (tid >> 3);
            const int c = (tid & 7) * 4;
            uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
            split_f32_to_2xbf16(x[p].x, h0, l0);
            split_f32_to_2xbf16(x[p].y, h1, l1);
            split_f32_to_2xbf16(x[p].z, h2, l2);
            split_f32_to_2xbf16(x[p].w, h3, l3);
            *reinterpret_cast<uint2*>(&sm_hi[r][c]) = make_uint2(pack_u16x2(h0, h1), pack_u16x2(h2, h3));
            *reinterpret_cast<uint2*>(&sm_lo[r][c]) = make_uint2(pack_u16x2(l0, l1), pack_u16x2(l2, l3));
        }
        if (k0 + kK < kHiddenSize) load_x(k0 + kK);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < kK; k += 16) {
            const int c = k + (lane >> 4) * 8;
            auto load = [](const uint16_t* ptr) {
                uint4 a;
                const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
                return a;
            };
            uint4 b[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                b[n] = load(&sm_w[wn + n * 16 + (lane & 15)][c]);
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r = wm + m * 16 + (lane & 15);
                const uint4 lo = load(&sm_lo[r][c]);
                const uint4 hi = load(&sm_hi[r][c]);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_m16n8k16_bf16_f32(acc[m][2 * n], lo.x, lo.y, lo.z, lo.w, b[n].x, b[n].z);
                    mma_m16n8k16_bf16_f32(acc[m][2 * n], hi.x, hi.y, hi.z, hi.w, b[n].x, b[n].z);
                    mma_m16n8k16_bf16_f32(acc[m][2 * n + 1], lo.x, lo.y, lo.z, lo.w, b[n].y, b[n].w);
                    mma_m16n8k16_bf16_f32(acc[m][2 * n + 1], hi.x, hi.y, hi.z, hi.w, b[n].y, b[n].w);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = m0 + wm + m * 16 + (lane >> 2) + half * 8;
            if (r >= T) continue;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = wn + n * 8 + (lane & 3) * 2;
                float2 pair = make_float2(acc[m][n][half * 2], acc[m][n][half * 2 + 1]);
                if (n0 == 0) {
                    pair.x = fp16_bits_to_f32(f32_to_fp16_bits(pair.x));
                    pair.y = fp16_bits_to_f32(f32_to_fp16_bits(pair.y));
                    *reinterpret_cast<float2*>(pv.d_scratch_k_idx + r * kN + c) = pair;
                } else {
                    *reinterpret_cast<float2*>(pv.d_scratch_q_idx + r * kQsaIdxHeads * kN + offset + c) = pair;
                }
            }
        }
    }
}

// 2b. Parallel Prefill Q / K / Idx-Q RMSNorm + NeoX-64 RoPE + Paged Quantized KV Store
//     Grid = (T, 19), Block = 256 threads
__global__ void __launch_bounds__(256) qsa_prefill_prepare_qk_kv_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    int slot,
    int pos0,
    int T,
    const float* __restrict__ attn_q_norm,
    const float* __restrict__ attn_k_norm,
    const float* __restrict__ idx_q_norm,
    const float* __restrict__ d_q_full, // [T, 8192]
    const float* __restrict__ d_k,      // [T, 512]
    const float* __restrict__ d_v       // [T, 512]
) {
    const int t  = blockIdx.x;
    const int hj = blockIdx.y + (d_q_full ? 0 : kQsaHeads);
    const int d  = threadIdx.x;
    if (t >= T) return;

    const int pos = pos0 + t;
    // Dense queries consume no indexer scores. The sparse path writes a
    // fixed number of cells. Initializing here saves a launch per slice.
    if (hj == 0 && d == 0) {
        pv.d_scratch_sel_cnt[t] = pos < kQsaSelectionMaxCells ? -1 : kQsaSelectionMaxCells;
    }
    __shared__ float sm_vec[256];
    __shared__ float sm_red[8];

    if (hj < kQsaHeads) {
        const int qh = hj;
        const float qx = d_q_full[(static_cast<size_t>(t) * kQsaHeads + qh) * (2 * kQsaHeadDim) + d];
        float sq = warp_sum_f32(qx * qx);
        if ((d & 31) == 0) sm_red[d >> 5] = sq;
        __syncthreads();
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ss += sm_red[w];
        const float rscale = rsqrtf(ss / static_cast<float>(kQsaHeadDim) + kRmsEps);
        sm_vec[d] = qx * rscale * (attn_q_norm ? attn_q_norm[d] : 1.0f);
        __syncthreads();

        float q_rot = sm_vec[d];
        if (d < kQsaRopeDim) {
            constexpr int kHalf = kQsaRopeDim / 2;
            const int pair = (d < kHalf) ? d : (d - kHalf);
            float cs = 1.0f, sn = 0.0f;
            if (pos != 0) rope_sincos_exact(image_pos(pv,slot,pos,pair), pv.d_inv_freq64[pair], cs, sn);
            const float a = sm_vec[pair];
            const float b = sm_vec[pair + kHalf];
            q_rot = (d < kHalf) ? (a * cs - b * sn) : (a * sn + b * cs);
        }
        pv.d_scratch_q[(static_cast<size_t>(t) * kQsaHeads + qh) * kQsaHeadDim + d] = q_rot;
        return;
    }

    if (hj < kQsaHeads + kQsaKvHeads) {
        if (pos < 0 || pos >= pv.max_context) return;
        const int kvh = hj - kQsaHeads;
        const size_t kv_off = (static_cast<size_t>(t) * kQsaKvHeads + kvh) * kQsaHeadDim + d;
        const float kx = d_k[kv_off];
        const float vx = d_v[kv_off];

        float sq = warp_sum_f32(kx * kx);
        if ((d & 31) == 0) sm_red[d >> 5] = sq;
        __syncthreads();
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) ss += sm_red[w];
        const float rscale = rsqrtf(ss / static_cast<float>(kQsaHeadDim) + kRmsEps);
        sm_vec[d] = kx * rscale * (attn_k_norm ? attn_k_norm[d] : 1.0f);
        __syncthreads();

        float k_rot = sm_vec[d];
        if (d < kQsaRopeDim) {
            constexpr int kHalf = kQsaRopeDim / 2;
            const int pair = (d < kHalf) ? d : (d - kHalf);
            float cs = 1.0f, sn = 0.0f;
            if (pos != 0) rope_sincos_exact(image_pos(pv,slot,pos,pair), pv.d_inv_freq64[pair], cs, sn);
            const float a = sm_vec[pair];
            const float b = sm_vec[pair + kHalf];
            k_rot = (d < kHalf) ? (a * cs - b * sn) : (a * sn + b * cs);
        }
        __syncthreads();

        const int lpage = pos / kKvPageSize;
        const int cpage = pos % kKvPageSize;
        if (lpage >= pv.max_pages_per_slot) return;
        const int phys = pv.d_page_table[static_cast<size_t>(slot) * pv.max_pages_per_slot + lpage];
        if (phys < 0) return;
        const size_t prow = paged_kv_row_idx(phys, qsa_layer_idx, kvh, cpage);
        quantize_kv_head256(
            pv.kv_precision,
            k_rot,
            d,
            sm_red,
            pv.d_kv_k_codes ? (pv.d_kv_k_codes + prow * kv_codes(pv.kv_precision)) : nullptr,
            pv.d_kv_k_scales ? (pv.d_kv_k_scales + prow * kv_scales(pv.kv_precision)) : nullptr,
            pv.d_kv_k_bf16 ? (pv.d_kv_k_bf16 + prow * kQsaHeadDim) : nullptr);
        quantize_kv_head256(
            pv.kv_precision,
            vx,
            d,
            sm_red,
            pv.d_kv_v_codes ? (pv.d_kv_v_codes + prow * kv_codes(pv.kv_precision)) : nullptr,
            pv.d_kv_v_scales ? (pv.d_kv_v_scales + prow * kv_scales(pv.kv_precision)) : nullptr,
            pv.d_kv_v_bf16 ? (pv.d_kv_v_bf16 + prow * kQsaHeadDim) : nullptr);
        return;
    }

    if (pos < kQsaSelectionMaxCells) return;
    // hj == 18: 4 Indexer Q heads
    {
        const int half_blk = d >> 7;
        const int dl       = d & 127;
        float* qi_base = pv.d_scratch_q_idx + static_cast<size_t>(t) * (kQsaIdxHeads * kQsaIdxKeyDim);
        const float gw = idx_q_norm ? idx_q_norm[dl] : 1.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ih = pass * 2 + half_blk;
            const float x = qi_base[ih * kQsaIdxKeyDim + dl];
            float sq = warp_sum_f32(x * x);
            if ((dl & 31) == 0) sm_red[(half_blk * 4) + (dl >> 5)] = sq;
            __syncthreads();
            const float ss = sm_red[half_blk * 4 + 0] + sm_red[half_blk * 4 + 1] +
                             sm_red[half_blk * 4 + 2] + sm_red[half_blk * 4 + 3];
            const float rscale = rsqrtf(ss / static_cast<float>(kQsaIdxKeyDim) + kRmsEps);
            sm_vec[half_blk * 128 + dl] = x * rscale * gw;
            __syncthreads();

            float y = sm_vec[half_blk * 128 + dl];
            if (dl < kQsaRopeDim) {
                constexpr int kHalf = kQsaRopeDim / 2;
                const int pair = (dl < kHalf) ? dl : (dl - kHalf);
                float cs = 1.0f, sn = 0.0f;
                if (pos != 0) rope_sincos_exact(image_pos(pv,slot,pos,pair), pv.d_inv_freq64[pair], cs, sn);
                const float a = sm_vec[half_blk * 128 + pair];
                const float b = sm_vec[half_blk * 128 + pair + kHalf];
                y = (dl < kHalf) ? (a * cs - b * sn) : (a * sn + b * cs);
            }
            qi_base[ih * kQsaIdxKeyDim + dl] = y;
            __syncthreads();
        }
    }
}

// 2c. Parallel Block-4 Indexer Completed-Block Pooling + pos==0 Spare (`dead`) Key
//     Grid = (num_completed_blocks + 1), Block = 128 threads
__global__ void __launch_bounds__(128) qsa_prefill_indexer_blocks_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    int slot,
    int pos0,
    int T,
    int b_first,
    int b_last_excl,
    const float* __restrict__ idx_k_norm
) {
    __shared__ float sm_vec[kQsaIdxKeyDim];
    __shared__ float sm_red[4];

    const int d  = threadIdx.x; // 0..127
    const float kw = idx_k_norm ? idx_k_norm[d] : 1.0f;

    // blockIdx.x == 0 handles pos == 0 spare (`dead`) key if pos0 == 0
    if (blockIdx.x == 0) {
        if (pos0 != 0 || T <= 0) return;
        const float incoming = pv.d_scratch_k_idx[d];
        const float sum4 = __fadd_rn(__fadd_rn(__fadd_rn(incoming, incoming), incoming), incoming);
        const float mean = 0.25f * sum4;
        float sq = warp_sum_f32(mean * mean);
        if ((d & 31) == 0) sm_red[d >> 5] = sq;
        __syncthreads();
        const float ss = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
        const float rscale = rsqrtf(ss / static_cast<float>(kQsaIdxKeyDim) + kRmsEps);
        // rope_pos == 0 -> identity RoPE!
        pv.d_idx_dead[(static_cast<size_t>(slot) * kNumQsaLayers + qsa_layer_idx) * kQsaIdxKeyDim + d] =
            mean * rscale * kw;
        return;
    }

    const int b = b_first + static_cast<int>(blockIdx.x) - 1;
    if (b >= b_last_excl) return;

    const float* tail = pv.d_idx_tail +
        ((static_cast<size_t>(slot) * kNumQsaLayers + qsa_layer_idx) * 3) * kQsaIdxKeyDim;

    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < kQsaIdxBlock; ++j) {
        const int c_pos = b * kQsaIdxBlock + j;
        const float vj = (c_pos < pos0)
                             ? tail[j * kQsaIdxKeyDim + d]
                             : pv.d_scratch_k_idx[static_cast<size_t>(c_pos - pos0) * kQsaIdxKeyDim + d];
        sum = (j == 0) ? vj : __fadd_rn(sum, vj);
    }
    const float mean = 0.25f * sum;

    float sq = warp_sum_f32(mean * mean);
    if ((d & 31) == 0) sm_red[d >> 5] = sq;
    __syncthreads();
    const float ss = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
    const float rscale = rsqrtf(ss / static_cast<float>(kQsaIdxKeyDim) + kRmsEps);
    sm_vec[d] = mean * rscale * kw;
    __syncthreads();

    const int rope_pos = b * kQsaIdxBlock;
    float y = sm_vec[d];
    if (d < kQsaRopeDim) {
        constexpr int kHalf = kQsaRopeDim / 2;
        const int pair = (d < kHalf) ? d : (d - kHalf);
        float cs = 1.0f, sn = 0.0f;
        if (rope_pos != 0) rope_sincos_exact(image_pos(pv,slot,rope_pos,pair), pv.d_inv_freq64[pair], cs, sn);
        const float a = sm_vec[pair];
        const float z = sm_vec[pair + kHalf];
        y = (d < kHalf) ? (a * cs - z * sn) : (a * sn + z * cs);
    }

    const int lpage = b / kQsaIdxBlocksPerPage;
    const int sub_b = b % kQsaIdxBlocksPerPage;
    if (lpage < pv.max_pages_per_slot) {
        const int phys = pv.d_page_table[static_cast<size_t>(slot) * pv.max_pages_per_slot + lpage];
        if (phys >= 0) {
            pv.d_page_idx_pooled[paged_idx_pooled_offset(phys, qsa_layer_idx, sub_b) + d] = y;
        }
    }
}

// 2d. Epilogue Update of `d_idx_tail` & `d_slot_seq_len` After Completed Blocks Have Read Old Tail
__global__ void __launch_bounds__(128) qsa_prefill_indexer_tail_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    int slot,
    int pos0,
    int T
) {
    const int d = threadIdx.x;
    const int new_len = pos0 + T;
    const int rem     = new_len % kQsaIdxBlock; // 0..3
    float* tail = pv.d_idx_tail +
        ((static_cast<size_t>(slot) * kNumQsaLayers + qsa_layer_idx) * 3) * kQsaIdxKeyDim;

    for (int j = 0; j < rem; ++j) {
        const int c_pos = new_len - rem + j;
        if (c_pos >= pos0) {
            tail[j * kQsaIdxKeyDim + d] =
                pv.d_scratch_k_idx[static_cast<size_t>(c_pos - pos0) * kQsaIdxKeyDim + d];
        }
    }
    if (d == 0 && new_len > pv.d_slot_seq_len[slot]) {
        pv.d_slot_seq_len[slot] = new_len;
    }
}

// 2f. Tensor Core `2xBF16` (`mma.sync.aligned.m16n8k16`) Paged Block-4 ReLU Scorer for Prefill
//     Scores a batch of `q_cnt` queries (`q_base .. q_base + q_cnt - 1`) against all completed blocks `b < n_bid`!
//     Grid = (min(64, ceil(hi_nbid / 32)), ceil(q_cnt / 16)), Block = 128 threads (4 warps: 16 queries x 4 heads x 32 blocks/stage)
__global__ void __launch_bounds__(128, 2) qsa_prefill_score_tc_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    int slot,
    int pos0,
    int q_base,
    int q_cnt
) {
    constexpr int kQt   = 16; // 16 queries per CTA (4 warps x 4 queries; 4 heads/query => 16 A-rows per warp!)
    constexpr int kNb   = 32; // 32 blocks per stage (4 n8 subtiles per warp)
    constexpr int kKStr = kQsaIdxKeyDim + 8; // 136 uint16_t (272B, 16B aligned)

    __shared__ __align__(16) uint16_t sm_k_hi[kNb][kKStr];
    __shared__ __align__(16) uint16_t sm_k_lo[kNb][kKStr];

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int lid  = lane & 3;    // 0..3

    const int q0_tile = blockIdx.y * kQt; // offset inside [0 .. q_cnt)
    if (q0_tile >= q_cnt) return;

    const int max_q_in_tile = min(q_cnt - 1, q0_tile + kQt - 1);
    const int hi_nbid = (pos0 + q_base + max_q_in_tile + 1) / kQsaIdxBlock;
    const int first_b = blockIdx.x * kNb;
    const int stride_b = gridDim.x * kNb;
    if (first_b >= hi_nbid) return;

    // Load 16 A-rows of `q_idx` per warp into `2xBF16` registers (`r = warp*16 + gid (+ 8)` => query `r/4`, head `r%4`)
    uint32_t qa_hi[kQsaIdxKeyDim / 16][4];
    uint32_t qa_lo[kQsaIdxKeyDim / 16][4];
    int q_loc[2];
    int q_nbid[2];

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r  = warp * 16 + gid + half * 8;
        const int ql = q0_tile + (r >> 2);
        const int ih = r & 3;
        q_loc[half]  = ql;
        q_nbid[half] = (ql < q_cnt) ? ((pos0 + q_base + ql + 1) / kQsaIdxBlock) : 0;
        const float* qp = (ql < q_cnt)
            ? (pv.d_scratch_q_idx + (static_cast<size_t>(q_base + ql) * kQsaIdxHeads + ih) * kQsaIdxKeyDim)
            : nullptr;

        #pragma unroll
        for (int ks = 0; ks < kQsaIdxKeyDim / 16; ++ks) {
            #pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.0f, 0.0f);
                if (qp != nullptr) {
                    v = *reinterpret_cast<const float2*>(qp + ks * 16 + lid * 2 + col * 8);
                }
                uint16_t h0, l0, h1, l1;
                split_f32_to_2xbf16(v.x, h0, l0);
                split_f32_to_2xbf16(v.y, h1, l1);
                qa_hi[ks][half + 2 * col] = pack_u16x2(h0, h1);
                qa_lo[ks][half + 2 * col] = pack_u16x2(l0, l1);
            }
        }
    }

    const int32_t* slot_pt = pv.d_page_table + static_cast<size_t>(slot) * pv.max_pages_per_slot;

    for (int b0 = first_b; b0 < hi_nbid; b0 += stride_b) {
        // 128 threads load 32 blocks x 128 floats (`32 * 32 = 1024` float4s -> 8 float4s per thread)
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int e   = p * 128 + tid; // 0..1023
            const int br  = e >> 5;        // 0..31
            const int c   = (e & 31) * 4;  // 0..124
            const int b   = b0 + br;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (b < hi_nbid) {
                const int lpage = b / kQsaIdxBlocksPerPage;
                const int sub_b = b % kQsaIdxBlocksPerPage;
                const int phys  = (lpage < pv.max_pages_per_slot) ? slot_pt[lpage] : -1;
                if (phys >= 0) {
                    kv = *reinterpret_cast<const float4*>(
                        pv.d_page_idx_pooled + paged_idx_pooled_offset(phys, qsa_layer_idx, sub_b) + c);
                }
            }
            uint16_t h0, l0, h1, l1, h2, l2, h3, l3;
            split_f32_to_2xbf16(kv.x, h0, l0);
            split_f32_to_2xbf16(kv.y, h1, l1);
            split_f32_to_2xbf16(kv.z, h2, l2);
            split_f32_to_2xbf16(kv.w, h3, l3);
            *reinterpret_cast<uint2*>(&sm_k_hi[br][c]) = make_uint2(pack_u16x2(h0, h1), pack_u16x2(h2, h3));
            *reinterpret_cast<uint2*>(&sm_k_lo[br][c]) = make_uint2(pack_u16x2(l0, l1), pack_u16x2(l2, l3));
        }
        __syncthreads();

        float acc[kNb / 8][4];
        #pragma unroll
        for (int n = 0; n < kNb / 8; ++n) {
            acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        }

        #pragma unroll
        for (int ks = 0; ks < kQsaIdxKeyDim / 16; ++ks) {
            const int kc = ks * 16 + 2 * lid;
            #pragma unroll
            for (int n = 0; n < kNb / 8; ++n) {
                const int br = n * 8 + gid;
                const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&sm_k_hi[br][kc]);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&sm_k_hi[br][kc + 8]);
                const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&sm_k_lo[br][kc]);
                const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&sm_k_lo[br][kc + 8]);

                mma_m16n8k16_bf16_f32(acc[n], qa_lo[ks][0], qa_lo[ks][1], qa_lo[ks][2], qa_lo[ks][3], bh0, bh1);
                mma_m16n8k16_bf16_f32(acc[n], qa_hi[ks][0], qa_hi[ks][1], qa_hi[ks][2], qa_hi[ks][3], bl0, bl1);
                mma_m16n8k16_bf16_f32(acc[n], qa_hi[ks][0], qa_hi[ks][1], qa_hi[ks][2], qa_hi[ks][3], bh0, bh1);
            }
        }

        // ReLU per head, then sum the 4 heads across gid % 4 (lanes differing by 4 and 8)!
        #pragma unroll
        for (int n = 0; n < kNb / 8; ++n) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = fmaxf(acc[n][j], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int half = j >> 1;
                const int b    = b0 + n * 8 + lid * 2 + (j & 1);
                if ((gid & 3) == 0 && q_loc[half] < q_cnt && b < q_nbid[half] && b < pv.max_blocks_per_slot) {
                    pv.d_scratch_scores[static_cast<size_t>(q_loc[half]) * pv.max_blocks_per_slot + b] = v;
                }
            }
        }
        __syncthreads();
    }
}

// 2g. Tail Block (`b == n_bid`) Scorer + Exact 1024-Thread Radix Top-2051 Selector for Prefill Batch
__global__ void __launch_bounds__(1024, 1) qsa_prefill_tail_and_topk_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    int slot,
    int pos0,
    int q_base,
    int q_cnt
) {
    __shared__ int hist[32][256];
    __shared__ int s_gt[32];
    __shared__ int s_eq[32];
    __shared__ int s_digit, s_above;

    const int q_off = blockIdx.x;
    if (q_off >= q_cnt) return;

    const int t     = q_base + q_off;
    const int n_kv  = pos0 + t + 1;
    const int n_bid = n_kv / kQsaIdxBlock;
    if (n_kv <= kQsaSelectionMaxCells || n_bid >= pv.max_blocks_per_slot) return;

    float* sc = pv.d_scratch_scores + static_cast<size_t>(q_off) * pv.max_blocks_per_slot;

    // Warp 0 scores the tail block `b == n_bid` against `d_idx_dead`
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const float* dead = pv.d_idx_dead + (static_cast<size_t>(slot) * kNumQsaLayers + qsa_layer_idx) * kQsaIdxKeyDim;
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        const float* qp = pv.d_scratch_q_idx + static_cast<size_t>(t) * (kQsaIdxHeads * kQsaIdxKeyDim) + lane * 4;
        float score = 0.0f;
        #pragma unroll
        for (int h = 0; h < kQsaIdxHeads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qp + h * kQsaIdxKeyDim);
            float dot = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            dot = warp_sum_f32(dot);
            score += (dot > 0.0f) ? dot : 0.0f;
        }
        if (lane == 0) {
            if ((n_kv % kQsaIdxBlock) != 0) score += 1.0e9f;
            sc[n_bid] = score;
        }
    }
    __syncthreads();

    int32_t* out_ids = pv.d_scratch_sel_ids + static_cast<size_t>(t) * kQsaSelectionMaxCells;
    radix_select_top2051_cells(sc, n_kv, out_ids, hist, s_gt, s_eq, s_digit, s_above);
}

// 2h-fast. 8-Query-Per-CTA Blackwell Tensor Core GQA Flash-Attention + Sigmoid Gate for Dense Causal Prefix (`n_kv <= 2051`)!
//     Grid = (dense_q_blocks, kQsaKvHeads = 2), Block = 256 threads (8 warps: warp `q` owns query `t0 + q` & all 8 GQA heads!)
//     - All 8 consecutive queries (`64` query-heads!) share ONE collaborative KV tile load & dequantization (8x less KV BW!)
//     - Pure-register warp-shuffle (`__shfl_xor_sync` 4, 8, 16) online softmax in 14.25 KiB static shared memory!
__global__ void __launch_bounds__(256, 1) qsa_prefill_flash_dense8_tc_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    int slot,
    int pos0,
    const float* __restrict__ d_q_full, // [T, 8192]
    float* __restrict__ d_gated_out     // [T, 4096]
) {
    constexpr int kStageKv = 16;
    constexpr int kKStride = kQsaHeadDim + 8; // 264 uint16_t (528B, 16B aligned)
    constexpr int kVStride = kStageKv + 8;    // 24  uint16_t (48B, 16B aligned)

    union SharedKv16 {
        uint16_t k_bf16[kStageKv][kKStride];      // 8,448 B
        uint16_t vt_bf16[kQsaHeadDim][kVStride];  // 12,288 B
    };
    __shared__ __align__(16) SharedKv16 sm_kv;
    __shared__ __align__(16) uint16_t   sm_p[8][kQsaGqaGroup][kStageKv]; // 2,048 B

    const int t0   = blockIdx.x * 8;
    const int kvh  = blockIdx.y;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7 -> query index within 8-query tile!
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int lid  = lane & 3;    // 0..3

    const int t          = t0 + warp;
    const int q_pos      = pos0 + t;
    const int max_kv_pos = pos0 + t0 + 7;

    constexpr float kScale = 0.0625f;
    uint32_t qb_hi[kQsaHeadDim / 16][2];
    uint32_t qb_lo[kQsaHeadDim / 16][2];
    {
        const int qh_col = kvh * kQsaGqaGroup + gid;
        const float* qp = pv.d_scratch_q + (static_cast<size_t>(t) * kQsaHeads + qh_col) * kQsaHeadDim;
        #pragma unroll
        for (int ks = 0; ks < kQsaHeadDim / 16; ++ks) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float2 q2 = *reinterpret_cast<const float2*>(qp + ks * 16 + 2 * lid + half * 8);
                uint16_t h0, l0, h1, l1;
                split_f32_to_2xbf16(q2.x * kScale, h0, l0);
                split_f32_to_2xbf16(q2.y * kScale, h1, l1);
                qb_hi[ks][half] = pack_u16x2(h0, h1);
                qb_lo[ks][half] = pack_u16x2(l0, l1);
            }
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int mt = 0; mt < 16; ++mt) {
        o_acc[mt][0] = o_acc[mt][1] = o_acc[mt][2] = o_acc[mt][3] = 0.0f;
    }
    float m_i0 = -FLT_MAX, m_i1 = -FLT_MAX;
    float l_i0 = 0.0f,     l_i1 = 0.0f;

    const int32_t* slot_pt = pv.d_page_table + static_cast<size_t>(slot) * pv.max_pages_per_slot;

    for (int base = 0; base <= max_kv_pos; base += kStageKv) {
        const int tile_n = min(kStageKv, max_kv_pos + 1 - base);

        // 1. 256 threads collaboratively load & dequantize 16 KV cells of K ONCE for all 8 queries!
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int e  = p * 256 + tid; // 0..1023
            const int r  = e >> 6;        // 0..15
            const int d0 = (e & 63) * 4;  // 0..252
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < tile_n) {
                const int c_pos = base + r;
                const int lpage = c_pos / kKvPageSize;
                const int cpage = c_pos % kKvPageSize;
                const int phys  = (lpage < pv.max_pages_per_slot) ? slot_pt[lpage] : -1;
                if (phys >= 0) {
                    const size_t prow = paged_kv_row_idx(phys, qsa_layer_idx, kvh, cpage);
                    kv = load_kv_float4(pv.kv_precision, prow, d0, pv.d_kv_k_codes, pv.d_kv_k_scales, pv.d_kv_k_bf16);
                }
            }
            *reinterpret_cast<uint2*>(&sm_kv.k_bf16[r][d0]) = make_uint2(
                pack_u16x2(f32_to_bf16_bits(kv.x), f32_to_bf16_bits(kv.y)),
                pack_u16x2(f32_to_bf16_bits(kv.z), f32_to_bf16_bits(kv.w)));
        }
        __syncthreads();

        // 2. Warp `warp` computes `S = K * Q^T` + pure-register warp-shuffle causal online softmax!
        if (base <= q_pos) {
            float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < kQsaHeadDim / 16; ++ks) {
                const int kc = ks * 16 + 2 * lid;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_kv.k_bf16[gid][kc]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_kv.k_bf16[gid + 8][kc]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_kv.k_bf16[gid][kc + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_kv.k_bf16[gid + 8][kc + 8]);

                mma_m16n8k16_bf16_f32(s_acc, a0, a1, a2, a3, qb_lo[ks][0], qb_lo[ks][1]);
                mma_m16n8k16_bf16_f32(s_acc, a0, a1, a2, a3, qb_hi[ks][0], qb_hi[ks][1]);
            }

            const int r0 = base + gid;
            const int r1 = base + gid + 8;
            if (r0 > q_pos) { s_acc[0] = -FLT_MAX; s_acc[1] = -FLT_MAX; }
            if (r1 > q_pos) { s_acc[2] = -FLT_MAX; s_acc[3] = -FLT_MAX; }

            float tmax0 = fmaxf(s_acc[0], s_acc[2]);
            float tmax1 = fmaxf(s_acc[1], s_acc[3]);
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, off));
                tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, off));
            }

            const float m_new0 = fmaxf(m_i0, tmax0);
            const float m_new1 = fmaxf(m_i1, tmax1);
            const float alpha0 = (m_i0 == -FLT_MAX) ? 0.0f : expf(m_i0 - m_new0);
            const float alpha1 = (m_i1 == -FLT_MAX) ? 0.0f : expf(m_i1 - m_new1);

            const float p00 = (r0 <= q_pos) ? expf(s_acc[0] - m_new0) : 0.0f;
            const float p01 = (r0 <= q_pos) ? expf(s_acc[1] - m_new1) : 0.0f;
            const float p10 = (r1 <= q_pos) ? expf(s_acc[2] - m_new0) : 0.0f;
            const float p11 = (r1 <= q_pos) ? expf(s_acc[3] - m_new1) : 0.0f;

            float psum0 = p00 + p10;
            float psum1 = p01 + p11;
            #pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                psum0 += __shfl_xor_sync(0xffffffffu, psum0, off);
                psum1 += __shfl_xor_sync(0xffffffffu, psum1, off);
            }

            m_i0 = m_new0; l_i0 = l_i0 * alpha0 + psum0;
            m_i1 = m_new1; l_i1 = l_i1 * alpha1 + psum1;

            #pragma unroll
            for (int mt = 0; mt < 16; ++mt) {
                o_acc[mt][0] *= alpha0; o_acc[mt][2] *= alpha0;
                o_acc[mt][1] *= alpha1; o_acc[mt][3] *= alpha1;
            }

            sm_p[warp][2 * lid][gid]         = f32_to_bf16_bits(p00);
            sm_p[warp][2 * lid + 1][gid]     = f32_to_bf16_bits(p01);
            sm_p[warp][2 * lid][gid + 8]     = f32_to_bf16_bits(p10);
            sm_p[warp][2 * lid + 1][gid + 8] = f32_to_bf16_bits(p11);
        }
        __syncthreads();

        // 3. 256 threads collaboratively transpose-load & dequantize 16 KV cells of V ONCE for all 8 queries!
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int e  = p * 256 + tid;
            const int r  = e >> 6;
            const int d0 = (e & 63) * 4;
            float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < tile_n) {
                const int c_pos = base + r;
                const int lpage = c_pos / kKvPageSize;
                const int cpage = c_pos % kKvPageSize;
                const int phys  = (lpage < pv.max_pages_per_slot) ? slot_pt[lpage] : -1;
                if (phys >= 0) {
                    const size_t prow = paged_kv_row_idx(phys, qsa_layer_idx, kvh, cpage);
                    vv = load_kv_float4(pv.kv_precision, prow, d0, pv.d_kv_v_codes, pv.d_kv_v_scales, pv.d_kv_v_bf16);
                }
            }
            sm_kv.vt_bf16[d0 + 0][r] = f32_to_bf16_bits(vv.x);
            sm_kv.vt_bf16[d0 + 1][r] = f32_to_bf16_bits(vv.y);
            sm_kv.vt_bf16[d0 + 2][r] = f32_to_bf16_bits(vv.z);
            sm_kv.vt_bf16[d0 + 3][r] = f32_to_bf16_bits(vv.w);
        }
        __syncthreads();

        // 4. Tensor Core `O += V^T * P` (`[256, 16] x [16, 8] -> [256, 8]`)
        if (base <= q_pos) {
            const int rc = 2 * lid;
            const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm_p[warp][gid][rc]);
            const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sm_p[warp][gid][rc + 8]);

            #pragma unroll
            for (int mt = 0; mt < 16; ++mt) {
                const int d_tile = mt * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt_bf16[d_tile + gid][rc]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt_bf16[d_tile + gid + 8][rc]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt_bf16[d_tile + gid][rc + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_kv.vt_bf16[d_tile + gid + 8][rc + 8]);
                mma_m16n8k16_bf16_f32(o_acc[mt], a0, a1, a2, a3, pb0, pb1);
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: normalize by `1 / l_i` and fuse `* sigmoid(gate)` directly into `d_gated_out [T, 4096]`!
    const int g0  = 2 * lid;
    const int g1  = g0 + 1;
    const int qh0 = kvh * kQsaGqaGroup + g0;
    const int qh1 = kvh * kQsaGqaGroup + g1;
    const float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    const float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;

    const float* gate_h0 = d_q_full + (static_cast<size_t>(t) * kQsaHeads + qh0) * (2 * kQsaHeadDim) + kQsaHeadDim;
    const float* gate_h1 = d_q_full + (static_cast<size_t>(t) * kQsaHeads + qh1) * (2 * kQsaHeadDim) + kQsaHeadDim;
    float* out_h0 = d_gated_out + (static_cast<size_t>(t) * kQsaHeads + qh0) * kQsaHeadDim;
    float* out_h1 = d_gated_out + (static_cast<size_t>(t) * kQsaHeads + qh1) * kQsaHeadDim;

    #pragma unroll
    for (int mt = 0; mt < 16; ++mt) {
        const int d0 = mt * 16 + gid;
        const int d1 = d0 + 8;
        out_h0[d0] = (o_acc[mt][0] * inv_l0) * (1.0f / (1.0f + expf(-gate_h0[d0])));
        out_h1[d0] = (o_acc[mt][1] * inv_l1) * (1.0f / (1.0f + expf(-gate_h1[d0])));
        out_h0[d1] = (o_acc[mt][2] * inv_l0) * (1.0f / (1.0f + expf(-gate_h0[d1])));
        out_h1[d1] = (o_acc[mt][3] * inv_l1) * (1.0f / (1.0f + expf(-gate_h1[d1])));
    }
}

// One warp streams a contiguous KV row. Preserve the FP32 dequantization
// and round once to BF16. Each lane writes a single 16-byte shared vector,
// so the transposed V operand requires no scalar scatter.
template <KvPrecision Prec>
__device__ __forceinline__ void qsa_stage_kv(
    uint16_t* dst, int stride, const size_t* rows, const uint8_t* codes,
    const uint16_t* scales, const uint16_t* bf16) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int d = lane * 8;
    auto packed = [](float lo, float hi) {
        uint32_t pair;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(lo), "f"(hi));
        return pair;
    };
    #pragma unroll 4
    for (int r = warp; r < 64; r += 4) {
        const size_t row = rows[r];
        uint4 words = make_uint4(0, 0, 0, 0);
        if (row != ~size_t(0)) {
            const float4 a = load_kv_float4(Prec, row, d, codes, scales, bf16);
            const float4 b = load_kv_float4(Prec, row, d + 4, codes, scales, bf16);
            words = make_uint4(
                packed(a.x, a.y),
                packed(a.z, a.w),
                packed(b.x, b.y),
                packed(b.z, b.w));
        }
        *reinterpret_cast<uint4*>(dst + r * stride + d) = words;
    }
}

// A token's 8 query heads within a KV group share one sorted list of
// selected cells. Different tokens can have different lists. For long
// prefill batches amortize the page walk, FP32 dequantization, and BF16
// rounding across queries. The GDN chunk workspace is idle on this stream.
__global__ void __launch_bounds__(256) qsa_prefill_unpack_kernel(
    AttnPoolDeviceView pv, int layer, int slot, int n, int kvh) {
    const int pos = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (pos >= n) return;
    const int d = (threadIdx.x & 31) * 8;
    const int phys = pv.d_page_table[static_cast<size_t>(slot) * pv.max_pages_per_slot + pos / kKvPageSize];
    auto* dst = static_cast<uint16_t*>(pv.d_scratch_gdn_chunk);
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        const auto* codes = v ? pv.d_kv_v_codes : pv.d_kv_k_codes;
        const auto* scales = v ? pv.d_kv_v_scales : pv.d_kv_k_scales;
        const auto* bf16 = v ? pv.d_kv_v_bf16 : pv.d_kv_k_bf16;
        uint4 words = make_uint4(0, 0, 0, 0);
        if (phys >= 0) {
            const size_t row = paged_kv_row_idx(phys, layer, kvh, pos % kKvPageSize);
            const float4 a = load_kv_float4(pv.kv_precision, row, d, codes, scales, bf16);
            const float4 b = load_kv_float4(pv.kv_precision, row, d + 4, codes, scales, bf16);
            auto pack = [](float lo, float hi) {
                uint32_t pair;
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(lo), "f"(hi));
                return pair;
            };
            words = make_uint4(pack(a.x, a.y), pack(a.z, a.w), pack(b.x, b.y), pack(b.z, b.w));
        }
        auto* ptr = reinterpret_cast<uint4*>(dst + ((pos * 2 + v) * kQsaHeadDim + d));
        if (v) {
            *ptr = words;
        } else {
            // Four lanes transpose four pairs each. Consecutive uint4
            // loads then deliver the A fragments for two K16 steps.
            uint4 tmp = {};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 src = make_uint4(__shfl_sync(0xffffffffu, words.x, i, 4),
                                       __shfl_sync(0xffffffffu, words.y, i, 4),
                                       __shfl_sync(0xffffffffu, words.z, i, 4),
                                       __shfl_sync(0xffffffffu, words.w, i, 4));
                const unsigned word = d % 32 == 0 ? src.x : d % 32 == 8 ? src.y :
                                      d % 32 == 16 ? src.z : src.w;
                if (i == 0) tmp.x = word;
                if (i == 1) tmp.y = word;
                if (i == 2) tmp.z = word;
                if (i == 3) tmp.w = word;
            }
            *ptr = tmp;
        }
    }
}

// 2h. Blackwell Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) GQA Flash-Attention + Sigmoid Gate!
//     Handles sparse top-2051 queries (`n_kv > 2051`) and unaligned dense tail queries (`t >= t_offset`).
template <KvPrecision Prec, bool Packed = false>
__global__ void __launch_bounds__(128, 3) qsa_prefill_flash_tc_kernel(
    AttnPoolDeviceView pv,
    int qsa_layer_idx,
    int slot,
    int packed_head,
    int pos0,
    int t_offset,
    int T,
    const float* __restrict__ d_q_full, // [T, 8192]
    float* __restrict__ d_gated_out     // [T, 4096]
) {
    constexpr int kStageKv = 64;
    constexpr int kKStride = kQsaHeadDim + 8; // 264 uint16_t (528B, 16B aligned)
    __shared__ __align__(16) uint16_t sm_kv[kStageKv][kKStride];
    __shared__ size_t sm_rows[kStageKv];
    constexpr int kStages = 2;
    __shared__ __align__(16) uint16_t sm_pipe[4][kStages][16][64 + 8];
    __shared__ float sm_s[kStageKv][kQsaGqaGroup + 1]; // odd stride for warp column reads
    __shared__ __align__(16) uint16_t sm_p_hi[kQsaGqaGroup][kStageKv + 8];
    __shared__ __align__(16) uint16_t sm_p_lo[kQsaGqaGroup][kStageKv + 8];
    __shared__ float sm_m[kQsaGqaGroup];
    __shared__ float sm_l[kQsaGqaGroup];
    __shared__ float sm_alpha[kQsaGqaGroup];

    const int t    = t_offset + static_cast<int>(blockIdx.x);
    const int kvh  = Packed ? packed_head : static_cast<int>(blockIdx.y);
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int lid  = lane & 3;    // 0..3
    if (t >= T || kvh >= kQsaKvHeads) return;

    if (tid < kQsaGqaGroup) {
        sm_m[tid]     = -FLT_MAX;
        sm_l[tid]     = 0.0f;
        sm_alpha[tid] = 0.0f;
    }

    // Load Q[kvh*8 + 0..7, 0..255] * (1 / 16) into `2xBF16` B-operand registers once!
    constexpr float kScale = 0.0625f;
    uint32_t qb_hi[kQsaHeadDim / 16][2];
    uint32_t qb_lo[kQsaHeadDim / 16][2];
    {
        const int qh_col = kvh * kQsaGqaGroup + gid;
        const float* qp = pv.d_scratch_q + (static_cast<size_t>(t) * kQsaHeads + qh_col) * kQsaHeadDim;
        #pragma unroll
        for (int ks = 0; ks < kQsaHeadDim / 16; ++ks) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float2 q2 = *reinterpret_cast<const float2*>(qp + ks * 16 + 2 * lid + half * 8);
                uint16_t h0, l0, h1, l1;
                split_f32_to_2xbf16(q2.x * kScale, h0, l0);
                split_f32_to_2xbf16(q2.y * kScale, h1, l1);
                qb_hi[ks][half] = pack_u16x2(h0, h1);
                qb_lo[ks][half] = pack_u16x2(l0, l1);
            }
        }
    }

    // Output accumulators: warp `w` owns 64 output dimensions (`4` m16 tiles x `8` GQA heads)
    float o_acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        o_acc[mt][0] = o_acc[mt][1] = o_acc[mt][2] = o_acc[mt][3] = 0.0f;
    }

    const int sel_cnt = pv.d_scratch_sel_cnt[t];
    const int total_vis = (sel_cnt < 0) ? (pos0 + t + 1) : sel_cnt;
    const int32_t* slot_pt = pv.d_page_table + static_cast<size_t>(slot) * pv.max_pages_per_slot;
    const int32_t* sel_ids = pv.d_scratch_sel_ids + static_cast<size_t>(t) * kQsaSelectionMaxCells;

    const auto* kv = static_cast<const uint16_t*>(pv.d_scratch_gdn_chunk);
    // Prefetch the next 64 logical cells. Radix can truncate a tied
    // block anywhere in this list, so gather cells individually.
    auto get_cell = [&](int base) {
        const int i = base + lane;
        if (!Packed || i >= total_vis) return 0;
        return sel_cnt < 0 ? i : sel_ids[i];
    };
    int next0 = get_cell(0), next1 = get_cell(32);
    for (int base = 0; base < total_vis; base += kStageKv) {
        const int tile_n = min(kStageKv, total_vis - base);
        const int c0_31 = next0, c32_63 = next1;
        next0 = get_cell(base + 64);
        next1 = get_cell(base + 96);
        const int r_base = warp * 16;
        // Each warp streams its own 64 output dimensions into a two-stage
        // ring, starting the first two transfers before the K * Q dot.
        auto copy_v = [&](int step) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int row = p * 4 + (lane >> 3);
                const int idx = __shfl_sync(0xffffffffu, step < 2 ? c0_31 : c32_63, (step & 1) * 16 + row);
                const auto* src = kv + idx * (2 * kQsaHeadDim) + kQsaHeadDim + warp * 64 + (lane & 7) * 8;
                const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_pipe[warp][step % kStages][row][(lane & 7) * 8]));
                // Nearby sparse queries often select the same four-token
                // blocks. Allow their V fragments to hit the SM's L1 too.
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" : : "r"(addr), "l"(src) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        float s_acc[4] = {};
        if constexpr (Packed) {
            const int cell = warp < 2 ? c0_31 : c32_63;
            const auto* k0 = reinterpret_cast<const uint4*>(kv + __shfl_sync(0xffffffffu, cell, (warp & 1) * 16 + gid) * (2 * kQsaHeadDim));
            const auto* k1 = reinterpret_cast<const uint4*>(kv + __shfl_sync(0xffffffffu, cell, (warp & 1) * 16 + gid + 8) * (2 * kQsaHeadDim));

            __syncwarp();
            #pragma unroll
            for (int stage = 0; stage < kStages; ++stage) copy_v(stage);
            #pragma unroll
            for (int ks = 0; ks < kQsaHeadDim / 16; ks += 2) {
                const uint4 a = k0[2 * ks + lid], b = k1[2 * ks + lid];
                mma_m16n8k16_bf16_f32(s_acc, a.x, b.x, a.y, b.y, qb_lo[ks][0], qb_lo[ks][1]);
                mma_m16n8k16_bf16_f32(s_acc, a.x, b.x, a.y, b.y, qb_hi[ks][0], qb_hi[ks][1]);
                mma_m16n8k16_bf16_f32(s_acc, a.z, b.z, a.w, b.w, qb_lo[ks + 1][0], qb_lo[ks + 1][1]);
                mma_m16n8k16_bf16_f32(s_acc, a.z, b.z, a.w, b.w, qb_hi[ks + 1][0], qb_hi[ks + 1][1]);
            }
        } else {
            // Resolve each selected cell once for both K and V. The barrier
            // also protects the previous iteration's final V fragment reads.
            if (tid < kStageKv) {
                size_t row = ~size_t(0);
                if (tid < tile_n) {
                    const int pos = (sel_cnt < 0) ? (base + tid) : sel_ids[base + tid];
                    if (pos >= 0 && pos < pv.max_context) {
                        const int page = pos / kKvPageSize;
                        const int phys = page < pv.max_pages_per_slot ? slot_pt[page] : -1;
                        if (phys >= 0) row = paged_kv_row_idx(phys, qsa_layer_idx, kvh, pos % kKvPageSize);
                    }
                }
                sm_rows[tid] = row;
            }
            __syncthreads();
            qsa_stage_kv<Prec>(&sm_kv[0][0], kKStride, sm_rows,
                               pv.d_kv_k_codes, pv.d_kv_k_scales, pv.d_kv_k_bf16);
            __syncthreads();

            // 2. Tensor Core `S = K * Q^T` (`[64, 256] x [256, 8] -> [64, 8]`): warp `w` computes rows `w*16 .. w*16+15`
            #pragma unroll
            for (int ks = 0; ks < kQsaHeadDim / 16; ++ks) {
                const auto* ptr = &sm_kv[r_base + (lane & 15)][ks * 16 + (lane >> 4) * 8];
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");

                mma_m16n8k16_bf16_f32(s_acc, a0, a1, a2, a3, qb_lo[ks][0], qb_lo[ks][1]);
                mma_m16n8k16_bf16_f32(s_acc, a0, a1, a2, a3, qb_hi[ks][0], qb_hi[ks][1]);
            }
        }

        const int c0 = 2 * lid;
        const int c1 = c0 + 1;
        sm_s[r_base + gid][c0]     = (r_base + gid < tile_n)     ? s_acc[0] : -FLT_MAX;
        sm_s[r_base + gid][c1]     = (r_base + gid < tile_n)     ? s_acc[1] : -FLT_MAX;
        sm_s[r_base + gid + 8][c0] = (r_base + gid + 8 < tile_n) ? s_acc[2] : -FLT_MAX;
        sm_s[r_base + gid + 8][c1] = (r_base + gid + 8 < tile_n) ? s_acc[3] : -FLT_MAX;
        __syncthreads();

        // 3. Online Softmax across `64` rows for all `8` GQA heads (warp `w` handles heads `2*w` and `2*w + 1`)
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int g = warp * 2 + sub; // 0..7
            const float s0 = sm_s[lane][g];
            const float s1 = sm_s[lane + 32][g];
            const float t_max = warp_max_f32(fmaxf(s0, s1));

            const float m_old = sm_m[g];
            const float m_new = fmaxf(m_old, t_max);
            const float alpha = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
            const float p0    = (lane < tile_n)      ? expf(s0 - m_new) : 0.0f;
            const float p1    = (lane + 32 < tile_n) ? expf(s1 - m_new) : 0.0f;
            const float p_sum = warp_sum_f32(p0 + p1);

            uint16_t h0, l0, h1, l1;
            split_f32_to_2xbf16(p0, h0, l0);
            split_f32_to_2xbf16(p1, h1, l1);
            sm_p_hi[g][lane]      = h0;
            sm_p_lo[g][lane]      = l0;
            sm_p_hi[g][lane + 32] = h1;
            sm_p_lo[g][lane + 32] = l1;

            if (lane == 0) {
                sm_m[g]     = m_new;
                sm_l[g]     = sm_l[g] * alpha + p_sum;
                sm_alpha[g] = alpha;
            }
        }
        __syncthreads();

        // Rescale the accumulated values before adding this tile.
        {
            const float a0 = sm_alpha[2 * lid];
            const float a1 = sm_alpha[2 * lid + 1];
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                o_acc[mt][0] *= a0;
                o_acc[mt][2] *= a0;
                o_acc[mt][1] *= a1;
                o_acc[mt][3] *= a1;
            }
        }

        if constexpr (!Packed) {
            qsa_stage_kv<Prec>(&sm_kv[0][0], kKStride, sm_rows,
                               pv.d_kv_v_codes, pv.d_kv_v_scales, pv.d_kv_v_bf16);
            __syncthreads();
        }

        // 5. Tensor Core `O += V^T * (P_hi + P_lo)` (`[256, 64] x [64, 8] -> [256, 8]`): warp `w` owns `d = w*64 .. w*64+63`
        #pragma unroll
        for (int kt = 0; kt < kStageKv / 16; ++kt) {
            if constexpr (Packed) {
                if (kt + kStages <= 4) {
                    asm volatile("cp.async.wait_group %0;" :: "n"(kStages-1) : "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                __syncwarp();
            }
            const int rc = kt * 16 + 2 * lid;
            const uint32_t ph0 = *reinterpret_cast<const uint32_t*>(&sm_p_hi[gid][rc]);
            const uint32_t ph1 = *reinterpret_cast<const uint32_t*>(&sm_p_hi[gid][rc + 8]);
            const uint32_t pl0 = *reinterpret_cast<const uint32_t*>(&sm_p_lo[gid][rc]);
            const uint32_t pl1 = *reinterpret_cast<const uint32_t*>(&sm_p_lo[gid][rc + 8]);

            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int d_tile = mt * 16;
                // Transpose each 8x8 patch and exchange patch coordinates
                // so registers map to (d0,r0), (d8,r0), (d0,r8), (d8,r8).
                const int r = (lane & 7) + (lane >> 4) * 8;
                const int c = d_tile + (lane & 8);
                const auto* ptr = Packed ? &sm_pipe[warp][kt % kStages][r][c]
                                         : &sm_kv[kt * 16 + r][warp * 64 + c];
                const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");

                mma_m16n8k16_bf16_f32(o_acc[mt], a0, a1, a2, a3, pl0, pl1);
                mma_m16n8k16_bf16_f32(o_acc[mt], a0, a1, a2, a3, ph0, ph1);
            }
            if (Packed && kt + kStages < 4) {
                __syncwarp();
                copy_v(kt + kStages);
            }
        }
    }

    // 6. Epilogue: normalize by `1 / l_i` and fuse `* sigmoid(gate)` directly into `d_gated_out [T, 4096]`!
    const int g0  = 2 * lid;
    const int g1  = g0 + 1;
    const int qh0 = kvh * kQsaGqaGroup + g0;
    const int qh1 = kvh * kQsaGqaGroup + g1;
    const float inv_l0 = (sm_l[g0] > 0.0f) ? (1.0f / sm_l[g0]) : 0.0f;
    const float inv_l1 = (sm_l[g1] > 0.0f) ? (1.0f / sm_l[g1]) : 0.0f;

    const float* gate_h0 = d_q_full + (static_cast<size_t>(t) * kQsaHeads + qh0) * (2 * kQsaHeadDim) + kQsaHeadDim;
    const float* gate_h1 = d_q_full + (static_cast<size_t>(t) * kQsaHeads + qh1) * (2 * kQsaHeadDim) + kQsaHeadDim;
    float* out_h0 = d_gated_out + (static_cast<size_t>(t) * kQsaHeads + qh0) * kQsaHeadDim;
    float* out_h1 = d_gated_out + (static_cast<size_t>(t) * kQsaHeads + qh1) * kQsaHeadDim;

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int d0 = warp * 64 + mt * 16 + gid;
        const int d1 = d0 + 8;

        out_h0[d0] = (o_acc[mt][0] * inv_l0) * (1.0f / (1.0f + expf(-gate_h0[d0])));
        out_h1[d0] = (o_acc[mt][1] * inv_l1) * (1.0f / (1.0f + expf(-gate_h1[d0])));
        out_h0[d1] = (o_acc[mt][2] * inv_l0) * (1.0f / (1.0f + expf(-gate_h0[d1])));
        out_h1[d1] = (o_acc[mt][3] * inv_l1) * (1.0f / (1.0f + expf(-gate_h1[d1])));
    }
}

} // namespace

// ============================================================================
// Public Entry Points (`include/sf_kernels.cuh` PART B)
// ============================================================================

void launch_qsa_attention(
    const QsaLayerWeights& w,
    int qsa_layer_idx,
    AttnStatePool* pool,
    const float* d_mixed,
    const float* d_q_full,
    const float* d_k,
    const float* d_v,
    float* d_gated_out,
    const VerifyTreeMeta& meta,
    cudaStream_t stream,
    bool all_dense
) {
    if (!pool || meta.M <= 0 || qsa_layer_idx < 0 || qsa_layer_idx >= kNumQsaLayers) return;

    const int max_verify_m = std::max(pool->cfg.max_tree_nodes, kMaxBatchRunning);
    VerifyTreeMeta m_run = meta;
    if (m_run.M > max_verify_m) m_run.M = max_verify_m;

    // Ensure writable physical KV pages when non-speculative and outside CUDA Graph stream capture
    if (!m_run.speculative && m_run.d_slots == nullptr &&
        m_run.slot >= 0 && m_run.slot < pool->cfg.max_slots) {
        // Pre-map generous headroom if not capturing (attn_ensure_writable_pages no-ops during capture)
        (void)attn_ensure_writable_pages(
            pool,
            m_run.slot,
            0,
            std::min(pool->cfg.max_context, (pool->initial_floor_pages + 2) * kKvPageSize),
            stream);
    }

    const AttnPoolDeviceView& pv = pool->view;
    const auto* w_idx_k = static_cast<const uint16_t*>(w.idx_k_proj.data);
    const auto* w_idx_q = static_cast<const uint16_t*>(w.idx_q_proj.data);
    const bool dense_fast = all_dense && m_run.speculative;

    // 1. Fused BF16 `idx_k_proj [128, 2048]` (+ `idx_q_proj [512, 2048]` only when sparse rows may exist)
    const int idx_grid = dense_fast ? kQsaIdxKeyDim : (kQsaIdxKeyDim + kQsaIdxHeads * kQsaIdxKeyDim);
    launch_pdl(idx_grid, 256, stream, qsa_idx_proj_verify_kernel,
        pv, qsa_layer_idx, w_idx_k, w_idx_q, w.idx_k_norm, d_mixed, m_run);

    // 2. Q / K (/ Idx-Q / Block-4 Pool when sparse) RMSNorm + Partial NeoX-64 RoPE + KV Write
    launch_pdl(dim3(static_cast<unsigned>(m_run.M), dense_fast ? 18u : 20u), 256, stream, qsa_prepare_qk_kv_idx_kernel,
        pv, qsa_layer_idx, w.attn_q_norm, w.attn_k_norm, w.idx_q_norm, w.idx_k_norm,
        d_q_full, d_k, d_v, m_run);

    if (!dense_fast) {
        // 3. Strided Block-4 ReLU Scoring (instant exit when n_kv <= 2051)
        launch_pdl(dim3(64u, static_cast<unsigned>(m_run.M)), 256, stream, qsa_score_blocks_verify_kernel,
            pv, qsa_layer_idx, m_run);

        // 4. Exact 1024-thread Radix Top-2051 Cell Selection (sets sel_cnt = -1 bypass when n_kv <= 2051)
        launch_pdl(static_cast<unsigned>(m_run.M), 1024, stream, qsa_radix_topk_verify_kernel,
            pv, m_run);
    }

    // 5. 32-Way Split-KV GQA Flash-Decoding + Fused Sigmoid Output Gate Merge
    const dim3 grid(kQsaDecodeSplits, kQsaKvHeads, m_run.M);
    auto launch_gqa = [&](auto prec_tag) {
        constexpr KvPrecision P = decltype(prec_tag)::value;
        const auto k = dense_fast ? qsa_split_kv_gqa_kernel<P, true> : qsa_split_kv_gqa_kernel<P, false>;
        launch_pdl(grid, 256, stream, k, pv, qsa_layer_idx, m_run);
    };
    switch (pv.kv_precision) {
        case KvPrecision::NVFP4:
            launch_gqa(std::integral_constant<KvPrecision, KvPrecision::NVFP4>{});
            break;
        case KvPrecision::INT8:
            launch_gqa(std::integral_constant<KvPrecision, KvPrecision::INT8>{});
            break;
        case KvPrecision::FP8:
            launch_gqa(std::integral_constant<KvPrecision, KvPrecision::FP8>{});
            break;
        case KvPrecision::BF16:
            launch_gqa(std::integral_constant<KvPrecision, KvPrecision::BF16>{});
            break;
    }

    launch_pdl(dim3(kQsaHeads, static_cast<unsigned>(m_run.M)), 256, stream, qsa_split_kv_merge_gate_kernel,
        pv, d_q_full, d_gated_out, m_run);
}

void launch_qsa_prefill(
    const QsaLayerWeights& w,
    int qsa_layer_idx,
    AttnStatePool* pool,
    int slot,
    int pos0,
    int M,
    const float* d_mixed,
    const float* d_q_full,
    const float* d_k,
    const float* d_v,
    float* d_gated_out,
    cudaStream_t stream
) {
    if (!pool || M <= 0 || slot < 0 || slot >= pool->cfg.max_slots ||
        qsa_layer_idx < 0 || qsa_layer_idx >= kNumQsaLayers || pos0 < 0) {
        return;
    }

    (void)attn_ensure_writable_pages(
        pool,
        slot,
        pos0,
        std::min(pool->cfg.max_context, pos0 + M + pool->cfg.max_tree_nodes + kKvPageSize),
        stream);

    const AttnPoolDeviceView& pv = pool->view;
    const auto* w_idx_k = static_cast<const uint16_t*>(w.idx_k_proj.data);
    const auto* w_idx_q = static_cast<const uint16_t*>(w.idx_q_proj.data);
    const int chunk_cap = std::min(kAttnMaxPrefillChunk, pv.max_work_rows);

    for (int off = 0; off < M; off += chunk_cap) {
        const int T      = std::min(chunk_cap, M - off);
        const int c_pos0 = pos0 + off;
        if (c_pos0 >= pv.max_context) break;
        const int T_valid = std::min(T, pv.max_context - c_pos0);

        const float* x_chunk     = d_mixed + static_cast<size_t>(off) * kHiddenSize;
        const float* qfull_chunk = d_gated_out ? d_q_full + static_cast<size_t>(off) * kQsaQFullDim : nullptr;
        const float* k_chunk     = d_k + static_cast<size_t>(off) * kQsaKvDim;
        const float* v_chunk     = d_v + static_cast<size_t>(off) * kQsaKvDim;

        // Only queries past the selection threshold use indexer Q. Every
        // key is still projected and pooled for future sparse positions.
        const int dense_limit = std::min(T_valid, std::max(0, kQsaSelectionMaxCells - c_pos0));
        const bool sparse = d_gated_out && dense_limit < T_valid;
        const unsigned m_tiles = static_cast<unsigned>((T_valid + 63) / 64);
        const unsigned n_tiles = 1 + (sparse ? kQsaIdxHeads : 0);
        qsa_prefill_idx_proj_tc_kernel<<<dim3(m_tiles, n_tiles), 128, 0, stream>>>(
            pv, qsa_layer_idx, T_valid, dense_limit, w_idx_k, w_idx_q, w.idx_k_norm, x_chunk);

        // 2. Parallel Q / K / Idx-Q RMSNorm + NeoX-64 RoPE + Paged Quantized KV Store
        const unsigned heads = kQsaKvHeads + (d_gated_out ? kQsaHeads : 0) + (sparse ? 1 : 0);
        qsa_prefill_prepare_qk_kv_kernel<<<dim3(static_cast<unsigned>(T_valid), heads), 256, 0, stream>>>(
            pv, qsa_layer_idx, slot, c_pos0, T_valid,
            w.attn_q_norm, w.attn_k_norm, w.idx_q_norm,
            qfull_chunk, k_chunk, v_chunk);

        // 3. Parallel Block-4 Indexer Completed-Block Pooling + Tail Update
        const int b_first     = c_pos0 / kQsaIdxBlock;
        const int b_last_excl = (c_pos0 + T_valid) / kQsaIdxBlock;
        const int n_comp      = std::max(0, b_last_excl - b_first);
        qsa_prefill_indexer_blocks_kernel<<<static_cast<unsigned>(n_comp + 1), 128, 0, stream>>>(
            pv, qsa_layer_idx, slot, c_pos0, T_valid, b_first, b_last_excl, w.idx_k_norm);

        qsa_prefill_indexer_tail_kernel<<<1, 128, 0, stream>>>(
            pv, qsa_layer_idx, slot, c_pos0, T_valid);

        if (!d_gated_out) continue;
        float* out_chunk = d_gated_out + static_cast<size_t>(off) * kQsaOutInDim;
        if (sparse) {
            const int t_sparse_start = dense_limit;
            const int batch_rows = std::max(1, pv.score_batch_rows);
            for (int qb = t_sparse_start; qb < T_valid; qb += batch_rows) {
                const int q_cnt = std::min(batch_rows, T_valid - qb);
                const int hi_nbid = (c_pos0 + qb + q_cnt) / kQsaIdxBlock;
                const unsigned bx = static_cast<unsigned>(std::max(1, std::min(64, (hi_nbid + 31) / 32)));
                const unsigned by = static_cast<unsigned>((q_cnt + 15) / 16);

                qsa_prefill_score_tc_kernel<<<dim3(bx, by), 128, 0, stream>>>(
                    pv, qsa_layer_idx, slot, c_pos0, qb, q_cnt);

                qsa_prefill_tail_and_topk_kernel<<<static_cast<unsigned>(q_cnt), 1024, 0, stream>>>(
                    pv, qsa_layer_idx, slot, c_pos0, qb, q_cnt);
            }
        }

        // 5. Blackwell Tensor Core GQA Flash-Attention + Fused Sigmoid Output Gate!
        //    Use 8-query-per-CTA shared-KV fast path for dense causal prefix (`n_kv <= 2051`),
        //    and general sparse/tail kernel for `t >= dense_q_blocks * 8`!
        const int dense_q_blocks = dense_limit / 8;
        if (dense_q_blocks > 0) {
            qsa_prefill_flash_dense8_tc_kernel<<<dim3(static_cast<unsigned>(dense_q_blocks), kQsaKvHeads), 256, 0, stream>>>(
                pv, qsa_layer_idx, slot, c_pos0, qfull_chunk, out_chunk);
        }
        const int t_rem_start = dense_q_blocks * 8;
        if (t_rem_start < T_valid) {
            // Serialize KV heads to keep a single head hot in L2. Preparation
            // and attention reuse the same scratch allocation in stream order.
            const int n = c_pos0 + T_valid;
            const int rows = T_valid - t_rem_start;
            constexpr size_t pair_bytes = 2 * kQsaHeadDim * sizeof(uint16_t);
            if (rows >= 128 && pv.d_scratch_gdn_chunk && static_cast<size_t>(n) <= pv.gdn_chunk_bytes / pair_bytes) {
                for (int kvh = 0; kvh < kQsaKvHeads; ++kvh) {
                    qsa_prefill_unpack_kernel<<<(n + 7) / 8, 256, 0, stream>>>(pv, qsa_layer_idx, slot, n, kvh);
                    qsa_prefill_flash_tc_kernel<KvPrecision::BF16, true><<<rows, 128, 0, stream>>>(
                        pv, qsa_layer_idx, slot, kvh, c_pos0, t_rem_start, T_valid, qfull_chunk, out_chunk);
                }
                continue;
            }
            const dim3 grid(static_cast<unsigned>(rows), kQsaKvHeads);
            auto run = [&](auto precision) {
                qsa_prefill_flash_tc_kernel<decltype(precision)::value><<<grid, 128, 0, stream>>>(
                    pv, qsa_layer_idx, slot, 0, c_pos0, t_rem_start, T_valid, qfull_chunk, out_chunk);
            };
            switch (pv.kv_precision) {
                case KvPrecision::NVFP4: run(std::integral_constant<KvPrecision, KvPrecision::NVFP4>{}); break;
                case KvPrecision::INT8: run(std::integral_constant<KvPrecision, KvPrecision::INT8>{}); break;
                case KvPrecision::FP8:  run(std::integral_constant<KvPrecision, KvPrecision::FP8>{}); break;
                case KvPrecision::BF16: run(std::integral_constant<KvPrecision, KvPrecision::BF16>{}); break;
            }
        }
    }
}

} // namespace sf::kernels
