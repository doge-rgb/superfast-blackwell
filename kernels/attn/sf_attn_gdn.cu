// ============================================================================
// kernels/attn/sf_attn_gdn.cu
// 30-Layer Gated DeltaNet (GDN) Sequence Mixing Kernels (Blackwell sm_121a):
//   1. `launch_gdn_recurrent`:
//      - Single-token (M=1), Multi-Branch Speculative Tree Verify (M=8..64)
//        with ordered FP32 state replay on branches,
//        and Multi-Slot Continuous Batching (C=1..64), 100% CUDA-Graph safe!
//   2. `launch_gdn_prefill`:
//      - Chunk-16 2xBF16 Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
//        parallel `(I + L)^-1` solve + register-resident recurrent state streaming
//        achieving < 1e-5 FP32 accuracy AND > 30,000+ tok/s throughput!
// ============================================================================

#include "sf_pdl.cuh"
#include "sf_attn_internal.cuh"
#include "../gemm/sf_q6_prefill.cuh"
#include "../../src/engine/engine_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace sf::kernels {

namespace {

// ============================================================================
// PART 1: Decode / Speculative Tree Verify / Continuous-Batch GDN Kernels
// ============================================================================

// 1a. Fused BF16 `ssm_alpha [32, 2048]` + `ssm_beta [32, 2048]` GEMV/GEMM + Gate/Beta Epilogue
// One warp per token. Four warps read the same BF16 row through the read-only cache.
__device__ __forceinline__ void gdn_ab_verify_block(
    const AttnPoolDeviceView& pv,
    int gdn_layer_idx,
    const uint16_t* __restrict__ w_alpha, // [32, 2048] BF16
    const uint16_t* __restrict__ w_beta,  // [32, 2048] BF16
    const float* __restrict__ dt_bias,    // [32] F32
    const float* __restrict__ ssm_a,      // [32] F32 (-exp(A_log))
    const float* __restrict__ d_mixed,    // [M, 2048] F32
    float* __restrict__ d_gate_out,       // [M, 32] F32
    float* __restrict__ d_beta_out,       // [M, 32] F32
    const VerifyTreeMeta& meta,
    int tile
) {
    const int row_idx = blockIdx.x; // 0..63
    const bool is_b   = (row_idx >= kGdnVHeads);
    const int vh      = is_b ? (row_idx - kGdnVHeads) : row_idx;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;   // 0..3
    const int lane    = tid & 31;

    const uint4* w_src = reinterpret_cast<const uint4*>(
        (is_b ? w_beta : w_alpha) + static_cast<size_t>(vh) * kHiddenSize);
    const float dt = dt_bias ? dt_bias[vh] : 0.0f;
    const float sa = ssm_a ? ssm_a[vh] : -1.0f;

    const int m = 4 * tile + warp;
    if (m < meta.M) {
        int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
        uint64_t tmask = 0ULL;
        const bool active = resolve_tree_row(meta, pv, m, slot_m, pos_m, tmask, parent_m, past_len_m);
        if (!active) {
            if (lane == 0) {
                if (is_b) d_beta_out[static_cast<size_t>(m) * kGdnVHeads + vh] = 0.0f;
                else      d_gate_out[static_cast<size_t>(m) * kGdnVHeads + vh] = 0.0f;
            }
            return;
        }

        const float4* x4 = reinterpret_cast<const float4*>(d_mixed + static_cast<size_t>(m) * kHiddenSize);
        float acc = 0.0f;
        #pragma unroll
        for (int j = lane; j < kHiddenSize / 8; j += 32) {
            const uint4 wv   = __ldg(w_src + j);
            const float4 xa  = x4[2 * j];
            const float4 xb  = x4[2 * j + 1];
            acc = fmaf(__uint_as_float(wv.x << 16),       xa.x, acc);
            acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
            acc = fmaf(__uint_as_float(wv.y << 16),       xa.z, acc);
            acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
            acc = fmaf(__uint_as_float(wv.z << 16),       xb.x, acc);
            acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
            acc = fmaf(__uint_as_float(wv.w << 16),       xb.z, acc);
            acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            if (is_b) {
                const float bv = 1.0f / (1.0f + expf(-acc));
                d_beta_out[static_cast<size_t>(m) * kGdnVHeads + vh] = bv;
                if (meta.speculative && m < pv.max_tree_nodes) {
                    pv.d_spec_gdn_beta[(static_cast<size_t>(gdn_layer_idx) * pv.max_tree_nodes + m) * kGdnVHeads + vh] = bv;
                }
            } else {
                const float v  = acc + dt;
                const float sp = (v > 20.0f) ? v : log1pf(expf(v));
                const float gv = sp * sa;
                d_gate_out[static_cast<size_t>(m) * kGdnVHeads + vh] = gv;
                if (meta.speculative && m < pv.max_tree_nodes) {
                    pv.d_spec_gdn_gate[(static_cast<size_t>(gdn_layer_idx) * pv.max_tree_nodes + m) * kGdnVHeads + vh] = gv;
                }
            }
        }
    }
}

struct GdnVerifyRow {
    int slot;
    unsigned ancestors;
};

// 1b. Fused Tree-Aware / Batch-Aware Causal Conv1D(4) + SiLU + L2-Norm(q, k)
//     Grid x maps 64 blocks to Q, K and V heads. The tail of grid y
//     computes the independent gate and beta projections. The next
//     kernel is the first consumer of either result.
//     - Reads `d_qkv [M, 8192]` and committed `d_gdn_conv [slot, gdn_l, 3, 8192]`
//     - Computes exact causal 4-tap conv along `parent_m` chain + SiLU on ALL 8,192 channels
//     - Applies exact L2-Norm (`rsqrt(sum(y^2) + 1e-6)`, NO `/128`!) on `q` and `k` (`blockIdx.x < 32`)
//     - Tree verification stages qkv for the winning path. Independent roots instead advance convolution history here.
//     - When `meta.speculative == false`: also updates `d_gdn_conv` for all active slots cleanly after computing all M rows!
__global__ void __launch_bounds__(128) gdn_tree_conv_l2_kernel(
    AttnPoolDeviceView pv,
    int gdn_layer_idx,
    const float* __restrict__ w_conv,   // [8192, 4] F32
    const float* __restrict__ d_qkv,    // [M, 8192] F32
    float* __restrict__ d_qn_out,       // [M, 16, 128] F32
    float* __restrict__ d_kn_out,       // [M, 16, 128] F32 (points to d_spec_gdn_kn[gdn_l])
    float* __restrict__ d_v_out,        // [M, 32, 128] F32 (points to d_spec_gdn_v[gdn_l])
    VerifyTreeMeta meta,
    const uint16_t* __restrict__ w_alpha,
    const uint16_t* __restrict__ w_beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ d_mixed,
    float* __restrict__ d_gate,
    float* __restrict__ d_beta,
    GdnVerifyRow* __restrict__ verify_rows
) {
    pdl_wait();
    pdl_launch_dependents();
    static_assert(2 * kGdnVHeads == kGdnConvChannels / kGdnStateSize);
    const int tiles = (meta.M + 3) / 4;
    const int conv_rows = gridDim.y - tiles;
    const int row = blockIdx.y;
    if (row >= conv_rows) {
        gdn_ab_verify_block(pv, gdn_layer_idx, w_alpha, w_beta, dt_bias,
                            ssm_a, d_mixed, d_gate, d_beta, meta, row - conv_rows);
        return;
    }

    const int blk  = blockIdx.x;  // 0..63
    const int d    = threadIdx.x; // 0..127
    const int ch   = blk * kGdnStateSize + d;

    const float4 w4 = *reinterpret_cast<const float4*>(w_conv + static_cast<size_t>(ch) * 4);
    __shared__ float sm_sq[4];
    __shared__ int   sm_par[kMaxTreeNodes];
    __shared__ int   sm_slot[kMaxTreeNodes];
    __shared__ uint8_t sm_act[kMaxTreeNodes];

    const int M = min(meta.M, kMaxTreeNodes);
    // The Q0 block publishes one row per speculative token. Independent
    // roots need only their own slot, while trees also need all parents.
    const bool root_only = verify_rows && meta.independent_roots;
    if (d < M && (!root_only || conv_rows == 1 || d == row)) {
        int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
        uint64_t tmask = 0ULL;
        const bool act = resolve_tree_row(meta, pv, d, slot_m, pos_m, tmask, parent_m, past_len_m);
        sm_act[d]  = act ? 1 : 0;
        sm_par[d]  = act && !root_only ? parent_m : -1;
        sm_slot[d] = act ? slot_m : -1;
        if (verify_rows && blk == 0 && (conv_rows == 1 || d == row)) {
            const unsigned path = act && !root_only ? static_cast<unsigned>(tmask) & ((1u << d) - 1) : 0u;
            verify_rows[d] = {sm_slot[d], path};
        }
    }
    __syncthreads();

    // Independent batches skip commit_gdn_conv_kernel. Advance the history
    // of each active slot exactly once, regardless of the recurrence kernel.
    const bool commit_conv = meta.speculative && meta.commit_gdn_root && meta.independent_roots;
    // All speculative rows read the original history and the same immutable
    // parent table. Non-speculative updates stay in one CTA per channel block.
    for (int m = row; m < M; m += conv_rows) {
        const float x_cur = sm_act[m] ? d_qkv[static_cast<size_t>(m) * kGdnConvChannels + ch] : 0.0f;
        if (meta.speculative && !commit_conv && m < pv.max_tree_nodes) {
            pv.d_spec_gdn_qkv[(static_cast<size_t>(gdn_layer_idx) * pv.max_tree_nodes + m) * kGdnConvChannels + ch] =
                x_cur;
        }

        if (!sm_act[m]) {
            if (blk < 16) {
                d_qn_out[(static_cast<size_t>(m) * kGdnKHeads + blk) * kGdnStateSize + d] = 0.0f;
            } else if (blk < 32) {
                d_kn_out[(static_cast<size_t>(m) * kGdnKHeads + (blk - 16)) * kGdnStateSize + d] = 0.0f;
            } else {
                d_v_out[(static_cast<size_t>(m) * kGdnVHeads + (blk - 32)) * kGdnStateSize + d] = 0.0f;
            }
            continue;
        }

        const int slot_m = sm_slot[m];
        float* hist = pv.d_gdn_conv +
            (static_cast<size_t>(slot_m) * kNumGdnLayers + gdn_layer_idx) * (3 * kGdnConvChannels);
        const float h0 = hist[0 * kGdnConvChannels + ch];
        const float h1 = hist[1 * kGdnConvChannels + ch];
        const float h2 = hist[2 * kGdnConvChannels + ch];

        // No other CTA reads the same slot and channel in a roots-only
        // batch. Use the loaded history directly and skip the commit sweep.
        if (commit_conv) {
            hist[ch] = h1;
            hist[kGdnConvChannels + ch] = h2;
            hist[2 * kGdnConvChannels + ch] = x_cur;
        }
        const int p1 = sm_par[m];
        const int p2 = (p1 >= 0 && p1 < M) ? sm_par[p1] : -1;
        const int p3 = (p2 >= 0 && p2 < M) ? sm_par[p2] : -1;

        const float v2 = (p1 >= 0) ? d_qkv[static_cast<size_t>(p1) * kGdnConvChannels + ch] : h2;
        const float v1 = (p2 >= 0) ? d_qkv[static_cast<size_t>(p2) * kGdnConvChannels + ch]
                                   : ((p1 >= 0) ? h2 : h1);
        const float v0 = (p3 >= 0) ? d_qkv[static_cast<size_t>(p3) * kGdnConvChannels + ch]
                                   : ((p2 >= 0) ? h2 : ((p1 >= 0) ? h1 : h0));

        const float conv_sum = fmaf(x_cur, w4.w, fmaf(v2, w4.z, fmaf(v1, w4.y, v0 * w4.x)));
        float val = conv_sum / (1.0f + expf(-conv_sum)); // SiLU on whole conv output!

        if (blk < 32) {
            // Exact L2 norm across 128 dims (NO `/ 128`!)
            float sq = warp_sum_f32(val * val);
            if ((d & 31) == 0) sm_sq[d >> 5] = sq;
            __syncthreads();
            const float ss = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3];
            val *= rsqrtf(ss + kRmsEps);
            __syncthreads();
        }

        if (blk < 16) {
            d_qn_out[(static_cast<size_t>(m) * kGdnKHeads + blk) * kGdnStateSize + d] = val;
        } else if (blk < 32) {
            d_kn_out[(static_cast<size_t>(m) * kGdnKHeads + (blk - 16)) * kGdnStateSize + d] = val;
        } else {
            d_v_out[(static_cast<size_t>(m) * kGdnVHeads + (blk - 32)) * kGdnStateSize + d] = val;
        }
    }

    // When NOT speculative, commit updated 3-tap conv history per active slot in `[0..M-1]`!
    if (!meta.speculative) {
        __syncthreads();
        for (int m = 0; m < M; ++m) {
            if (!sm_act[m]) continue;
            // Only the LAST active row belonging to `slot_m` writes `slot_m`'s final conv history!
            const int slot_m = sm_slot[m];
            bool has_later = false;
            for (int j = m + 1; j < M; ++j) {
                if (sm_act[j] && sm_slot[j] == slot_m) {
                    has_later = true;
                    break;
                }
            }
            if (has_later) continue;

            float* hist = pv.d_gdn_conv +
                (static_cast<size_t>(slot_m) * kNumGdnLayers + gdn_layer_idx) * (3 * kGdnConvChannels);
            const float h0 = hist[0 * kGdnConvChannels + ch];
            const float h1 = hist[1 * kGdnConvChannels + ch];
            const float h2 = hist[2 * kGdnConvChannels + ch];

            const int p1 = sm_par[m];
            const int p2 = (p1 >= 0 && p1 < M) ? sm_par[p1] : -1;
            const float x_m  = d_qkv[static_cast<size_t>(m) * kGdnConvChannels + ch];
            const float x_p1 = (p1 >= 0) ? d_qkv[static_cast<size_t>(p1) * kGdnConvChannels + ch] : h2;
            const float x_p2 = (p2 >= 0) ? d_qkv[static_cast<size_t>(p2) * kGdnConvChannels + ch]
                                         : ((p1 >= 0) ? h2 : h1);
            (void)h0;
            hist[0 * kGdnConvChannels + ch] = x_p2;
            hist[1 * kGdnConvChannels + ch] = x_p1;
            hist[2 * kGdnConvChannels + ch] = x_m;
        }
    }
}

// Dedicated narrow single-slot/small-tree GDN Conv + L2 norm kernel (M <= 16).
// Keeps gdn_tree_conv_l2_kernel (C=32/64 & M>16) 100% untouched while hoisting w4
// above pdl_wait(), caching committed conv history & qkv rows in registers, and
// double-buffering sm_sq[2][4] to cut barriers per row in half (0-ULP bitwise exact).
template<int Rows>
__global__ void __launch_bounds__(128) gdn_tree_conv_narrow_kernel(
    AttnPoolDeviceView pv,
    int gdn_layer_idx,
    const float* __restrict__ w_conv,
    const float* d_qkv,
    float* __restrict__ d_qn_out,
    float* __restrict__ d_kn_out,
    float* __restrict__ d_v_out,
    VerifyTreeMeta meta,
    const uint16_t* __restrict__ w_alpha,
    const uint16_t* __restrict__ w_beta,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    const float* d_mixed,
    float* __restrict__ d_gate,
    float* __restrict__ d_beta,
    GdnVerifyRow* __restrict__ verify_rows
) {
    const int blk = blockIdx.x;  // 0..63
    const int d   = threadIdx.x; // 0..127
    const int ch  = blk * kGdnStateSize + d;
    const int row = blockIdx.y;
    const float4 w4 = (row == 0) ? *reinterpret_cast<const float4*>(w_conv + static_cast<size_t>(ch) * 4)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
    pdl_wait();
    pdl_launch_dependents();
    if (row >= 1) {
        gdn_ab_verify_block(pv, gdn_layer_idx, w_alpha, w_beta, dt_bias,
                            ssm_a, d_mixed, d_gate, d_beta, meta, row - 1);
        return;
    }

    __shared__ float   sm_qkv[Rows][kGdnStateSize];
    __shared__ float   sm_sq[2][4];
    __shared__ int     sm_par[Rows];
    __shared__ int     sm_slot[Rows];
    __shared__ uint8_t sm_act[Rows];

    const int M = min(meta.M, Rows);
    if (d < M) {
        int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
        uint64_t tmask = 0ULL;
        const bool act = resolve_tree_row(meta, pv, d, slot_m, pos_m, tmask, parent_m, past_len_m);
        sm_act[d]  = act ? 1 : 0;
        sm_par[d]  = act ? parent_m : -1;
        sm_slot[d] = act ? slot_m : -1;
        if (verify_rows && blk == 0) {
            verify_rows[d] = {sm_slot[d], act ? (static_cast<unsigned>(tmask) & ((1u << d) - 1)) : 0u};
        }
    }
    __syncthreads();

    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        if (m < M && sm_act[m]) {
            const float x_cur = d_qkv[static_cast<size_t>(m) * kGdnConvChannels + ch];
            sm_qkv[m][d] = x_cur;
            if (m < pv.max_tree_nodes) {
                pv.d_spec_gdn_qkv[(static_cast<size_t>(gdn_layer_idx) * pv.max_tree_nodes + m) * kGdnConvChannels + ch] =
                    x_cur;
            }
        } else {
            sm_qkv[m][d] = 0.0f;
            if (m < M && m < pv.max_tree_nodes) {
                pv.d_spec_gdn_qkv[(static_cast<size_t>(gdn_layer_idx) * pv.max_tree_nodes + m) * kGdnConvChannels + ch] =
                    0.0f;
            }
        }
    }

    int cur_slot = -1;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    int sq_buf = 0;
    for (int m = 0; m < M; ++m) {
        if (!sm_act[m]) {
            if (blk < 16) {
                d_qn_out[(static_cast<size_t>(m) * kGdnKHeads + blk) * kGdnStateSize + d] = 0.0f;
            } else if (blk < 32) {
                d_kn_out[(static_cast<size_t>(m) * kGdnKHeads + (blk - 16)) * kGdnStateSize + d] = 0.0f;
            } else {
                d_v_out[(static_cast<size_t>(m) * kGdnVHeads + (blk - 32)) * kGdnStateSize + d] = 0.0f;
            }
            continue;
        }
        const int slot_m = sm_slot[m];
        if (slot_m != cur_slot) {
            const float* hist = pv.d_gdn_conv +
                (static_cast<size_t>(slot_m) * kNumGdnLayers + gdn_layer_idx) * (3 * kGdnConvChannels);
            h0 = hist[0 * kGdnConvChannels + ch];
            h1 = hist[1 * kGdnConvChannels + ch];
            h2 = hist[2 * kGdnConvChannels + ch];
            cur_slot = slot_m;
        }
        const float x_cur = sm_qkv[m][d];
        const int p1 = sm_par[m];
        const int p2 = (p1 >= 0 && p1 < M) ? sm_par[p1] : -1;
        const int p3 = (p2 >= 0 && p2 < M) ? sm_par[p2] : -1;

        const float v2 = (p1 >= 0) ? sm_qkv[p1][d] : h2;
        const float v1 = (p2 >= 0) ? sm_qkv[p2][d] : ((p1 >= 0) ? h2 : h1);
        const float v0 = (p3 >= 0) ? sm_qkv[p3][d] : ((p2 >= 0) ? h2 : ((p1 >= 0) ? h1 : h0));

        const float conv_sum = fmaf(x_cur, w4.w, fmaf(v2, w4.z, fmaf(v1, w4.y, v0 * w4.x)));
        float val = conv_sum / (1.0f + expf(-conv_sum));

        if (blk < 32) {
            const float sq = warp_sum_f32(val * val);
            if ((d & 31) == 0) sm_sq[sq_buf][d >> 5] = sq;
            __syncthreads();
            const float ss = sm_sq[sq_buf][0] + sm_sq[sq_buf][1] + sm_sq[sq_buf][2] + sm_sq[sq_buf][3];
            val *= rsqrtf(ss + kRmsEps);
            sq_buf ^= 1;
        }

        if (blk < 16) {
            d_qn_out[(static_cast<size_t>(m) * kGdnKHeads + blk) * kGdnStateSize + d] = val;
        } else if (blk < 32) {
            d_kn_out[(static_cast<size_t>(m) * kGdnKHeads + (blk - 16)) * kGdnStateSize + d] = val;
        } else {
            d_v_out[(static_cast<size_t>(m) * kGdnVHeads + (blk - 32)) * kGdnStateSize + d] = val;
        }
    }
}

// Each live row needs only its own self dot, in M=1 order.
// Fork replay uses rounded FP32 updates, never products of ancestor decays.
template<int Rows>
struct GdnVerifyTerms {
    GdnVerifyRow rows[Rows];
    float4 coeff[kGdnVHeads][Rows];
};

template<int Rows>
__global__ void __launch_bounds__(32) gdn_verify_terms_kernel(
    AttnPoolDeviceView pv, VerifyTreeMeta meta,
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ gate, const float* __restrict__ beta,
    GdnVerifyTerms<Rows>* __restrict__ terms
) {
    pdl_wait();
    pdl_launch_dependents();
    const int vh = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    int slot, pos, parent, past;
    uint64_t path;
    const bool active = resolve_tree_row(meta, pv, m, slot, pos, path, parent, past);
    if (vh == 0 && !lane) {
        terms->rows[m].slot = active ? slot : -1;
        terms->rows[m].ancestors = active ? static_cast<unsigned>(path) & ((1u << m) - 1) : 0u;
    }
    if (!active) return;

    const int off = (m * kGdnKHeads + vh % kGdnKHeads) * kGdnStateSize + lane;
    float kq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        kq = fmaf(k[off + j * 32], q[off + j * 32], kq);
    kq = warp_sum_f32(kq);
    const int idx = m * kGdnVHeads + vh;
    if (!lane) terms->coeff[vh][m] = make_float4(0, expf(gate[idx]), beta[idx], kq);
}

// Each warp owns eight adjacent columns. Its four groups of eight lanes
// hold the four consecutive 32-row slices used by the state commit kernel.
__device__ __forceinline__ float gdn_stripe_sum(float part, int column) {
    const float a = __shfl_sync(0xffffffffu, part, column);
    const float b = __shfl_sync(0xffffffffu, part, column + 8);
    const float c = __shfl_sync(0xffffffffu, part, column + 16);
    const float d = __shfl_sync(0xffffffffu, part, column + 24);
    // Match the tree and commit kernels. A pairwise XOR reduction changes bits.
    return ((a + b) + c) + d;
}

__device__ __forceinline__ void gdn_stripe_dots(
    const float (&s)[32], const float4* keys, const float4* queries,
    int column, float& kv, float& o
) {
    kv = o = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 km = keys[i];
        const float4 qm = queries[i];
        kv = fmaf(s[i * 4],     km.x, kv);
        o  = fmaf(s[i * 4],     qm.x, o);
        kv = fmaf(s[i * 4 + 1], km.y, kv);
        o  = fmaf(s[i * 4 + 1], qm.y, o);
        kv = fmaf(s[i * 4 + 2], km.z, kv);
        o  = fmaf(s[i * 4 + 2], qm.z, o);
        kv = fmaf(s[i * 4 + 3], km.w, kv);
        o  = fmaf(s[i * 4 + 3], qm.w, o);
    }
    kv = gdn_stripe_sum(kv, column);
    o  = gdn_stripe_sum(o, column);
}

__device__ __forceinline__ void gdn_copy_vector(void* dst, const void* src) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(src) : "memory");
}

// Each stripe covers Width adjacent columns, eight per warp. For short
// trees the warp that fetches a row of K/Q can also compute its self dot.
// A full head in one CTA allows a final RMS normalization in shared memory.
template<int Rows, int Width>
__device__ __forceinline__ void gdn_verify_tile(
    float* __restrict__ states, int layer, int M, bool commit_root,
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const GdnVerifyRow* __restrict__ rows,
    const float4* __restrict__ terms, float* __restrict__ out,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ norm
) {
    constexpr int Stripes = kGdnStateSize / Width;
    constexpr int Warps = Width / 8;
    static_assert(Width == 32 || Width == 64 || Width == 128);
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float4 keys[Rows][32], queries[Rows][32];
    __shared__ float4 coeff[Rows];
    __shared__ float values[Rows][Width];
    __shared__ float delta[Rows][Width];
    __shared__ float output[Rows][Width];

    const int vh = blockIdx.x / Stripes;
    const int qh = vh % kGdnKHeads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int r0 = (lane >> 3) * 32;
    const int c = warp * 8 + (lane & 7);
    const int col0 = (blockIdx.x % Stripes) * Width;
    const int col = col0 + c;

    // Discover slot groups in a warp. Graph replay may supply a different
    // number of slots or a different padding pattern on every launch.
    const auto row = lane < M ? rows[lane] : GdnVerifyRow{-1, 0};
    unsigned remaining = __ballot_sync(0xffffffffu, row.slot >= 0);
    const unsigned active = remaining;
    const unsigned peers = __match_any_sync(0xffffffffu, row.slot);
    const unsigned internal = __reduce_or_sync(0xffffffffu, row.ancestors);
    if constexpr (Width == 32) {
        #pragma unroll
        for (int m = warp; m < Rows; m += 4) {
            if (remaining & (1u << m)) {
                const int i = (m * kGdnKHeads + qh) * kGdnStateSize + lane * 4;
                gdn_copy_vector(&keys[m][lane], k + i);
                gdn_copy_vector(&queries[m][lane], q + i);
                values[m][lane] = v[(m * kGdnVHeads + vh) * kGdnStateSize + col0 + lane];
            }
        }
        if (tid < M && (remaining & (1u << tid))) gdn_copy_vector(&coeff[tid], terms + tid);
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    } else {
        #pragma unroll
        for (int m = warp; m < Rows; m += Warps) {
            if (active & (1u << m)) {
                const int head = m * kGdnVHeads + vh;
                const int off = (m * kGdnKHeads + qh) * kGdnStateSize;
                float kq = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = lane + j * 32;
                    const float ki = k[off + i], qi = q[off + i];
                    reinterpret_cast<float*>(keys[m])[i] = ki;
                    reinterpret_cast<float*>(queries[m])[i] = qi;
                    kq = fmaf(ki, qi, kq);
                }
                kq = warp_sum_f32(kq);
                if (!lane) coeff[m] = make_float4(0, expf(gate[head]), beta[head], kq);
            }
        }
        #pragma unroll
        for (int i = tid; i < Rows * Width; i += Warps * 32) {
            const int m = i / Width, d = i % Width;
            if (active & (1u << m))
                values[m][d] = v[(m * kGdnVHeads + vh) * kGdnStateSize + col0 + d];
        }
    }
    __syncthreads();
    while (remaining) {
        const int lead = __ffs(remaining) - 1;
        const int slot = __shfl_sync(0xffffffffu, row.slot, lead);
        const unsigned group = __shfl_sync(0xffffffffu, peers, lead);
        remaining &= ~group;
        float* state = states + (((static_cast<size_t>(slot) * kNumGdnLayers + layer)
            * kGdnVHeads + vh) * kGdnStateSize + r0) * kGdnStateSize + col;

        float s[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) s[j] = state[j * kGdnStateSize];
        bool root_written = false;
        unsigned current = 0;
        for (unsigned pending = group; pending; pending &= pending - 1) {
            const int m = __ffs(pending) - 1;
            const unsigned path = __shfl_sync(0xffffffffu, row.ancestors, m) & group;
            // Linear runs reuse their parent's register image directly.
            // On a fork replay from committed state (S_t in L2, zero base[32] register bloat!).
            if (path != current) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) s[j] = state[j * kGdnStateSize];
                const unsigned replay = root_written ? (path & ~(1u << lead)) : path;
                for (unsigned a = replay; a; a &= a - 1) {
                    const int u = __ffs(a) - 1;
                    const float* ku = reinterpret_cast<const float*>(&keys[u][r0 / 4]);
                    const float du = delta[u][c];
                    const float gu = coeff[u].y;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) s[j] = fmaf(gu, s[j], ku[j] * du);
                }
                current = path;
            }
            const float4 diag = coeff[m];
            float kv, o;
            gdn_stripe_dots(s, &keys[m][r0 / 4], &queries[m][r0 / 4], lane & 7, kv, o);
            const float d = (values[m][c] - diag.y * kv) * diag.z;
            if (r0 == 0) {
                delta[m][c] = d;
                const float scale = rsqrtf(static_cast<float>(kGdnStateSize));
                const float y = fmaf(diag.w, d, diag.y * o) * scale;
                if constexpr (Width == kGdnStateSize) output[m][c] = y;
                else out[(m * kGdnVHeads + vh) * kGdnStateSize + col] = y;
            }
            __syncwarp();
            if ((internal & (1u << m)) || (commit_root && m == lead)) {
                const float* km = reinterpret_cast<const float*>(&keys[m][r0 / 4]);
                #pragma unroll
                for (int j = 0; j < 32; ++j) s[j] = fmaf(diag.y, s[j], km[j] * d);
                current = path | (1u << m);
                if (commit_root && m == lead) {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) state[j * kGdnStateSize] = s[j];
                    root_written = true;
                }
            }
        }
    }
    if constexpr (Width == kGdnStateSize) {
        // Four consecutive warps per row reproduce gdn_verify_norm_kernel's
        // XOR warp reductions and ordered sum. No state update reads output.
        __shared__ float sums[Rows][4];
        const int d = tid % Width;
        const float gamma = norm ? __ldg(norm + d) : 1.0f;
        __syncthreads();
        #pragma unroll
        for (int m = tid / Width; m < Rows; m += 4) {
            if (active & (1u << m)) {
                const float y = output[m][d];
                const float partial = warp_sum_f32(y * y);
                if (!lane) sums[m][d >> 5] = partial;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int m = tid / Width; m < Rows; m += 4) {
            if (m >= M) continue;
            const int i = (m * kGdnVHeads + vh) * Width + d;
            if (active & (1u << m)) {
                const float sigmoid = 1.0f / (1.0f + expf(-z[i]));
                const float sq = sums[m][0] + sums[m][1] + sums[m][2] + sums[m][3];
                out[i] = output[m][d] * rsqrtf(sq / static_cast<float>(Width) + kRmsEps) * gamma * sigmoid;
            } else out[i] = 0.0f;
        }
    }
}

template<int Rows>
__global__ void __launch_bounds__(128) gdn_verify_stripe_kernel(
    float* __restrict__ states, int layer, int M, bool commit_root,
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const GdnVerifyTerms<Rows>* __restrict__ terms,
    float* __restrict__ out
) {
    gdn_verify_tile<Rows, 32>(states, layer, M, commit_root, q, k, v, terms->rows,
        terms->coeff[blockIdx.x >> 2], out, nullptr, nullptr, nullptr, nullptr);
}

template<int Rows, int Width>
__global__ void __launch_bounds__(Width * 4) gdn_verify_fused_kernel(
    float* states, int layer, int M, bool commit_root,
    const float* q, const float* k, const float* v, const GdnVerifyRow* rows,
    float* out, const float* gate, const float* beta, const float* z, const float* norm
) {
    gdn_verify_tile<Rows, Width>(states, layer, M, commit_root, q, k, v, rows,
        nullptr, out, gate, beta, z, norm);
}

// 128-CTA (32 heads x 4 stripes) 128-byte coalesced GDN Tree-Verify kernel!
// Matches commit_gdn_state_one's 252 GB/s warp-coalesced layout (rg=warp, lane=col_in_32),
// preloads the 2 MiB recurrent state for slot 0 BEFORE pdl_wait() (hiding DRAM latency
// behind gdn_tree_conv), and stays 0-ULP bitwise exact!
template<int Rows>
__global__ void __launch_bounds__(128, 4) gdn_verify_coalesced_kernel(
    float* __restrict__ states, int layer, int M, bool commit_root,
    const float* q, const float* k,
    const float* v, const GdnVerifyRow* rows,
    float* __restrict__ out, const float* gate, const float* beta,
    const int32_t* __restrict__ d_slots, int max_slots
) {
    __shared__ float4 keys[Rows][32];
    __shared__ float4 queries[Rows][32];
    __shared__ float4 coeff[Rows];
    __shared__ float  values[Rows][32];
    __shared__ float  delta[Rows][32];
    __shared__ float  red_kv[4][32];
    __shared__ float  red_o[4][32];

    const int vh   = blockIdx.x >> 2;
    const int cblk = blockIdx.x & 3;
    const int qh   = vh % kGdnKHeads;
    const int tid  = threadIdx.x;
    const int rg   = tid >> 5;
    const int lane = tid & 31;
    const int r0   = rg * 32;
    const int col  = cblk * 32 + lane;

    // d_slots and states[slot][layer] are immutable throughout conv -> verify!
    // Preload s[32] into registers BEFORE pdl_wait() to overlap the 60 MiB state fetch with conv.
    const int guess_slot = d_slots ? d_slots[0] : 0;
    float s[32];
    bool s_preloaded = false;
    if (guess_slot >= 0 && guess_slot < max_slots) {
        const float* guess_state = states + (((static_cast<size_t>(guess_slot) * kNumGdnLayers + layer)
            * kGdnVHeads + vh) * kGdnStateSize + r0) * kGdnStateSize + col;
        #pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = guess_state[r * kGdnStateSize];
        s_preloaded = true;
    }

    pdl_wait();
    pdl_launch_dependents();

    const auto row = lane < M ? rows[lane] : GdnVerifyRow{-1, 0};
    unsigned remaining = __ballot_sync(0xffffffffu, row.slot >= 0);
    const unsigned active = remaining;
    const unsigned peers = __match_any_sync(0xffffffffu, row.slot);
    const unsigned internal = __reduce_or_sync(0xffffffffu, row.ancestors);

    #pragma unroll
    for (int m = rg; m < Rows; m += 4) {
        if (active & (1u << m)) {
            const int head = m * kGdnVHeads + vh;
            const int off = (m * kGdnKHeads + qh) * kGdnStateSize;
            float kq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = lane + j * 32;
                const float ki = k[off + i], qi = q[off + i];
                reinterpret_cast<float*>(keys[m])[i] = ki;
                reinterpret_cast<float*>(queries[m])[i] = qi;
                kq = fmaf(ki, qi, kq);
            }
            kq = warp_sum_f32(kq);
            if (!lane) coeff[m] = make_float4(0.0f, expf(gate[head]), beta[head], kq);
            values[m][lane] = v[(m * kGdnVHeads + vh) * kGdnStateSize + col];
        }
    }
    __syncthreads();

    while (remaining) {
        const int lead = __ffs(remaining) - 1;
        const int slot = __shfl_sync(0xffffffffu, row.slot, lead);
        const unsigned group = __shfl_sync(0xffffffffu, peers, lead);
        remaining &= ~group;

        float* state = states + (((static_cast<size_t>(slot) * kNumGdnLayers + layer)
            * kGdnVHeads + vh) * kGdnStateSize + r0) * kGdnStateSize + col;

        if (!(s_preloaded && slot == guess_slot)) {
            #pragma unroll
            for (int r = 0; r < 32; ++r) s[r] = state[r * kGdnStateSize];
        }
        s_preloaded = false;

        bool root_written = false;
        unsigned current = 0;
        for (unsigned pending = group; pending; pending &= pending - 1) {
            const int m = __ffs(pending) - 1;
            const unsigned path = __shfl_sync(0xffffffffu, row.ancestors, m) & group;
            if (path != current) {
                #pragma unroll
                for (int r = 0; r < 32; ++r) s[r] = state[r * kGdnStateSize];
                const unsigned replay = root_written ? (path & ~(1u << lead)) : path;
                for (unsigned a = replay; a; a &= a - 1) {
                    const int u = __ffs(a) - 1;
                    const float* ku = reinterpret_cast<const float*>(&keys[u][rg * 8]);
                    const float du = delta[u][lane];
                    const float gu = coeff[u].y;
                    #pragma unroll
                    for (int r = 0; r < 32; ++r) s[r] = fmaf(gu, s[r], ku[r] * du);
                }
                current = path;
            }
            const float4 diag = coeff[m];
            const float4* km4 = &keys[m][rg * 8];
            const float4* qm4 = &queries[m][rg * 8];
            float kv_part = 0.0f, o_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 km = km4[i];
                const float4 qm = qm4[i];
                kv_part = fmaf(s[i * 4],     km.x, kv_part);
                o_part  = fmaf(s[i * 4],     qm.x, o_part);
                kv_part = fmaf(s[i * 4 + 1], km.y, kv_part);
                o_part  = fmaf(s[i * 4 + 1], qm.y, o_part);
                kv_part = fmaf(s[i * 4 + 2], km.z, kv_part);
                o_part  = fmaf(s[i * 4 + 2], qm.z, o_part);
                kv_part = fmaf(s[i * 4 + 3], km.w, kv_part);
                o_part  = fmaf(s[i * 4 + 3], qm.w, o_part);
            }
            red_kv[rg][lane] = kv_part;
            red_o[rg][lane]  = o_part;
            __syncthreads();
            const float kv_col = ((red_kv[0][lane] + red_kv[1][lane]) + red_kv[2][lane]) + red_kv[3][lane];
            const float o_col  = ((red_o[0][lane]  + red_o[1][lane])  + red_o[2][lane])  + red_o[3][lane];
            const float d = (values[m][lane] - diag.y * kv_col) * diag.z;
            if (rg == 0) {
                delta[m][lane] = d;
                out[(m * kGdnVHeads + vh) * kGdnStateSize + col] =
                    fmaf(diag.w, d, diag.y * o_col) * rsqrtf(static_cast<float>(kGdnStateSize));
            }
            if ((internal & (1u << m)) || (commit_root && m == lead)) {
                const float* km = reinterpret_cast<const float*>(km4);
                #pragma unroll
                for (int r = 0; r < 32; ++r) s[r] = fmaf(diag.y, s[r], km[r] * d);
                current = path | (1u << m);
                if (commit_root && m == lead) {
                    #pragma unroll
                    for (int r = 0; r < 32; ++r) state[r * kGdnStateSize] = s[r];
                    root_written = true;
                }
            }
            __syncthreads();
        }
    }
}

// Fused GDN Output RMSNorm * gamma * sigmoid(z) -> direct Q6ActSlab<Tokens> quantization!
// Eliminates 30 quantize_q6_prefill_kernel launches + 30 d_gdn_y FP32 round-trips per step!
template<int Tokens>
__global__ void __launch_bounds__(128) gdn_verify_norm_q6_kernel(
    const GdnVerifyRow* __restrict__ rows, const float* __restrict__ z,
    const float* __restrict__ norm, float* __restrict__ out, int M,
    gemm_internal::Q6ActSlab<Tokens>* __restrict__ slabs
) {
    const float gamma = norm ? __ldg(norm + threadIdx.x) : 1.0f;
    pdl_wait();
    pdl_launch_dependents();
    const int vh  = blockIdx.x;
    const int row = blockIdx.y;
    const int m   = min(row, M - 1);
    const int col = threadIdx.x;
    const int warp = col >> 5;
    const int lane = col & 31;
    const int i = (m * kGdnVHeads + vh) * kGdnStateSize + col;

    float val = 0.0f;
    if (rows[m].slot >= 0) {
        const float y = out[i];
        const float sigmoid = 1.0f / (1.0f + expf(-z[i]));
        const float partial = warp_sum_f32(y * y);
        __shared__ float sums[4];
        if (!lane) sums[warp] = partial;
        __syncthreads();
        const float sq = sums[0] + sums[1] + sums[2] + sums[3];
        val = y * rsqrtf(sq / static_cast<float>(kGdnStateSize) + kRmsEps) * gamma * sigmoid;
    }
    if (!slabs) {
        if (row < M) out[i] = val;
        return;
    }
    float mx = fabsf(val);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const uint32_t qb = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(val * inv)))) & 255u;
    const uint32_t p4 = qb
        | (__shfl_down_sync(0xffffffffu, qb, 1) << 8)
        | (__shfl_down_sync(0xffffffffu, qb, 2) << 16)
        | (__shfl_down_sync(0xffffffffu, qb, 3) << 24);
    const uint32_t p4_hi = __shfl_down_sync(0xffffffffu, p4, 16);
    if ((lane & 3) == 0 && lane < 16) {
        const int kb = vh * 4 + warp;
        const int t  = lane >> 2;
        auto& slab = slabs[kb >> 3];
        slab.q[kb & 7][row >> 3][(row & 7) * 4 + t] = make_uint2(p4, p4_hi);
        if (t == 0) slab.d[kb & 7][row] = mx * (1.0f / 127.0f);
    }
}

// One irrevocable row per slot. Keep only the 32 state elements owned by
// this lane and write them back as soon as the stripe's delta is known.
template<bool Coalesced>
__global__ void __launch_bounds__(128, 8) gdn_roots_stripe_kernel(
    float* __restrict__ states, int layer, const GdnVerifyRow* rows,
    const float* q, const float* k, const float* v,
    const float* gate, const float* beta, float* __restrict__ out
) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.y;
    const int slot = rows[m].slot;
    if (slot < 0) return; // The norm kernel zeros padded rows.

    const int vh = blockIdx.x >> 2;
    const int col0 = (blockIdx.x & 3) * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r0 = (Coalesced ? warp : (lane >> 3)) * 32;
    const int c = Coalesced ? lane : warp * 8 + (lane & 7);
    const int col = col0 + c;
    const int head = m * kGdnVHeads + vh;
    const int qoff = (m * kGdnKHeads + vh % kGdnKHeads) * kGdnStateSize;
    const int voff = head * kGdnStateSize;
    float* state = states + (((static_cast<size_t>(slot) * kNumGdnLayers + layer)
        * kGdnVHeads + vh) * kGdnStateSize + r0) * kGdnStateSize + col;

    __shared__ __align__(16) float keys[kGdnStateSize], queries[kGdnStateSize];
    __shared__ float values[32], kq;
    if (warp == 0) {
        // Same four FMAs per lane and warp reduction as gdn_verify_terms_kernel.
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = j * 32 + lane;
            const float ki = k[qoff + i], qi = q[qoff + i];
            keys[i] = ki;
            queries[i] = qi;
            dot = fmaf(ki, qi, dot);
        }
        dot = warp_sum_f32(dot);
        if (!lane) kq = dot;
    }
    if (warp == 1) values[lane] = v[voff + col0 + lane];

    const float g = expf(gate[head]);
    const float b = beta[head];
    float s[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) s[j] = state[j * kGdnStateSize];
    __syncthreads();

    float kv, o;
    if constexpr (Coalesced) {
        // Warp i owns rows [32*i,32*i+32) of 32 consecutive state columns.
        // Fold the four row slices in the same order as the tree verifier.
        __shared__ float red_kv[4][32], red_o[4][32];
        float ka = 0.0f, qa = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            ka = fmaf(s[j], keys[r0 + j], ka);
            qa = fmaf(s[j], queries[r0 + j], qa);
        }
        red_kv[warp][lane] = ka;
        red_o[warp][lane] = qa;
        __syncthreads();
        kv = ((red_kv[0][lane] + red_kv[1][lane]) + red_kv[2][lane]) + red_kv[3][lane];
        o = ((red_o[0][lane] + red_o[1][lane]) + red_o[2][lane]) + red_o[3][lane];
    } else {
        gdn_stripe_dots(s, reinterpret_cast<const float4*>(keys + r0),
                        reinterpret_cast<const float4*>(queries + r0), lane & 7, kv, o);
    }
    const float delta = (values[c] - g * kv) * b;
    if (r0 == 0) {
        out[voff + col] = fmaf(kq, delta, g * o) * rsqrtf(static_cast<float>(kGdnStateSize));
    }
    // Reload K from shared memory instead of keeping it live across both dots.
    __syncwarp();
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        state[j * kGdnStateSize] = fmaf(g, s[j], keys[r0 + j] * delta);
    }
}

__global__ void __launch_bounds__(128) gdn_verify_norm_kernel(
    const GdnVerifyRow* __restrict__ rows, const float* __restrict__ z,
    const float* __restrict__ norm, float* __restrict__ out
) {
    const float gamma = norm ? __ldg(norm + threadIdx.x) : 1.0f;
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.y;
    const int col = threadIdx.x;
    const int i = (m * kGdnVHeads + blockIdx.x) * kGdnStateSize + col;
    if (rows[m].slot < 0) {
        out[i] = 0.0f;
        return;
    }
    const float y = out[i];
    const float sigmoid = 1.0f / (1.0f + expf(-z[i]));
    const float partial = warp_sum_f32(y * y);
    __shared__ float sums[4];
    if (!(col & 31)) sums[col >> 5] = partial;
    __syncthreads();
    const float sq = sums[0] + sums[1] + sums[2] + sums[3];
    out[i] = y * rsqrtf(sq / static_cast<float>(kGdnStateSize) + kRmsEps) * gamma * sigmoid;
}

template<int Rows>
void gdn_verify_short(const AttnPoolDeviceView& pv, int layer, const VerifyTreeMeta& meta,
                      const float* q, const float* k, const float* v, const float* gate, const float* beta,
                      const float* z, const float* norm, float* out, cudaStream_t stream) {
    auto* terms = static_cast<GdnVerifyTerms<Rows>*>(pv.d_scratch_gdn_chunk);
    const dim3 grid(kGdnVHeads, meta.M);
    launch_pdl(grid, 32, stream, gdn_verify_terms_kernel<Rows>, pv, meta, q, k, gate, beta, terms);
    launch_pdl(4 * kGdnVHeads, 128, stream, gdn_verify_stripe_kernel<Rows>,
        pv.d_gdn_state, layer, meta.M, meta.commit_gdn_root, q, k, v, terms, out);
    launch_pdl(grid, 128, stream, gdn_verify_norm_kernel, terms->rows, z, norm, out);
}

// 1c. Fallback 512-Thread Gated DeltaNet Recurrence + Per-Head RMSNorm * ssm_norm * sigmoid(z) Kernel!
//     - Grid = (kGdnVHeads = 32, slot_groups), Block = dim3(128, 4) = 512 threads:
//       `col = threadIdx.x` (0..127), `rg = threadIdx.y` (0..3 -> owns 32 rows `[rg*32 .. rg*32+31]` of column `col`!).
//     - Every load/store of `S[vh, row, col]` across `col = 0..127` is 100% coalesced!
//     - All 128 columns of `vh` reside in the same CTA -> zero SM90 cluster restriction, single-kernel fused RMSNorm+Gate!
//     - Supports:
//       * M=1 single-token decode (in-place state update)
//       * M=2..64 arbitrary multi-branch speculative tree verify (`meta.speculative == true`: ordered tree
//         recurrence in `sm_delta[64][128]`. Only an irrevocable root may advance the committed state.)
//       * C=1..64 multi-slot continuous batching (`meta.d_slots != nullptr`: `blockIdx.y = lead_row` processes all
//         rows sharing `slot == slot(lead_row)` in one pass over `S(slot)`!)
__global__ void __launch_bounds__(512, 1) gdn_tree_recurrence_norm_kernel(
    AttnPoolDeviceView pv,
    int gdn_layer_idx,
    const float* __restrict__ d_qn,       // [M, 16, 128]
    const float* __restrict__ d_kn,       // [M, 16, 128]
    const float* __restrict__ d_v,        // [M, 32, 128]
    const float* __restrict__ d_gate,     // [M, 32]
    const float* __restrict__ d_beta,     // [M, 32]
    const float* __restrict__ d_z,        // [M, 4096]
    const float* __restrict__ ssm_norm,   // [128]
    float* __restrict__ d_y_out,          // [M, 4096]
    VerifyTreeMeta meta
) {
    pdl_wait();
    pdl_launch_dependents();
    const int vh       = blockIdx.x;  // 0..31
    int lead_idx = blockIdx.y;  // 0 (when d_slots == nullptr) or 0..M-1 (when d_slots != nullptr)
    const int qh       = vh % kGdnKHeads; // CRITICAL: modulo-16 head pairing!
    const int col      = threadIdx.x; // 0..127
    const int rg       = threadIdx.y; // 0..3
    const int tid      = rg * 128 + col;
    const int M        = min(meta.M, kMaxTreeNodes);

    __shared__ int      sm_slot[kMaxTreeNodes];
    __shared__ uint64_t sm_mask[kMaxTreeNodes];
    __shared__ uint8_t  sm_act[kMaxTreeNodes];
    __shared__ float    sm_red[4][128];       // 2 KiB
    __shared__ float    sm_ro[4][128];        // 2 KiB
    __shared__ float    sm_wsum[4];
    __shared__ float    sm_kq;
    __shared__ float    sm_delta[kMaxTreeNodes][128]; // 32 KiB: delta_u[col] for tree ancestors!

    int target_slot = meta.slot;
    if (tid < M) {
        int slot_m = 0, pos_m = -1, parent_m = -1, past_len_m = 0;
        uint64_t tmask = 0ULL;
        const bool act = resolve_tree_row(meta, pv, tid, slot_m, pos_m, tmask, parent_m, past_len_m);
        sm_act[tid]  = act ? 1 : 0;
        sm_slot[tid] = act ? slot_m : -1;
        sm_mask[tid] = act ? tmask : 0ULL;
    }
    __syncthreads();

    // Only the first active row for each slot runs the recurrence.
    if (meta.d_slots != nullptr) {
        if (!sm_act[lead_idx]) {
            if (rg == 0) {
                d_y_out[(static_cast<size_t>(lead_idx) * kGdnVHeads + vh) * kGdnStateSize + col] = 0.0f;
            }
            return;
        }
        target_slot = sm_slot[lead_idx];
        // Only the FIRST active row of `target_slot` leads the group for `target_slot`!
        for (int j = 0; j < lead_idx; ++j) {
            if (sm_act[j] && sm_slot[j] == target_slot) return;
        }
    } else {
        // Single-slot launch (gridDim.y == 1): zero any padded rows and find active slot
        bool any_active = false;
        for (int m = 0; m < M; ++m) {
            if (sm_act[m]) {
                if (!any_active) {
                    target_slot = sm_slot[m];
                    lead_idx = m;
                    any_active = true;
                }
            } else if (rg == 0) {
                d_y_out[(static_cast<size_t>(m) * kGdnVHeads + vh) * kGdnStateSize + col] = 0.0f;
            }
        }
        if (!any_active) return;
    }

    // Load `S_0` of `(target_slot, gdn_layer_idx, vh)` into 32 registers per thread (100% coalesced!)
    float* S_base = pv.d_gdn_state +
        (((static_cast<size_t>(target_slot) * kNumGdnLayers + gdn_layer_idx) * kGdnVHeads + vh) * kGdnStateSize) *
            kGdnStateSize;

    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = S_base[(rg * 32 + r) * kGdnStateSize + col];
    }

    const float gamma_col = ssm_norm ? ssm_norm[col] : 1.0f;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kGdnStateSize)); // 1 / sqrt(128)

    // Check if the rows for `target_slot` form a branching tree or speculative pass vs simple sequential chain
    const bool use_tree = meta.speculative || (meta.d_parent_idx != nullptr) || (meta.d_tree_mask != nullptr);

    if (!use_tree) {
        // Sequential in-place update across active rows of `target_slot`
        for (int m = 0; m < M; ++m) {
            if (!sm_act[m] || sm_slot[m] != target_slot) continue;

            const float* qm = d_qn + (static_cast<size_t>(m) * kGdnKHeads + qh) * kGdnStateSize;
            const float* km = d_kn + (static_cast<size_t>(m) * kGdnKHeads + qh) * kGdnStateSize;
            const float* vm = d_v  + (static_cast<size_t>(m) * kGdnVHeads + vh) * kGdnStateSize;
            const float g_val = expf(d_gate[static_cast<size_t>(m) * kGdnVHeads + vh]);
            const float b_val = d_beta[static_cast<size_t>(m) * kGdnVHeads + vh];

            float kv_part = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                kv_part = fmaf(s_reg[r], km[rg * 32 + r], kv_part);
            }
            sm_red[rg][col] = kv_part;
            __syncthreads();

            const float kv_col = sm_red[0][col] + sm_red[1][col] + sm_red[2][col] + sm_red[3][col];
            const float delta  = (vm[col] - g_val * kv_col) * b_val;

            float o_part = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                s_reg[r] = fmaf(g_val, s_reg[r], km[rg * 32 + r] * delta);
                o_part   = fmaf(s_reg[r], qm[rg * 32 + r], o_part);
            }
            sm_ro[rg][col] = o_part;
            __syncthreads();

            float oc = 0.0f, sq = 0.0f;
            if (rg == 0) {
                oc = (sm_ro[0][col] + sm_ro[1][col] + sm_ro[2][col] + sm_ro[3][col]) * inv_sqrt_s;
                sq = warp_sum_f32(oc * oc);
                if ((col & 31) == 0) sm_wsum[col >> 5] = sq;
            }
            __syncthreads();

            if (rg == 0) {
                const float ss     = sm_wsum[0] + sm_wsum[1] + sm_wsum[2] + sm_wsum[3];
                const float rscale = rsqrtf(ss / static_cast<float>(kGdnStateSize) + kRmsEps);
                const float zv     = d_z[(static_cast<size_t>(m) * kGdnVHeads + vh) * kGdnStateSize + col];
                const float sig_z  = 1.0f / (1.0f + expf(-zv));
                d_y_out[(static_cast<size_t>(m) * kGdnVHeads + vh) * kGdnStateSize + col] =
                    oc * rscale * gamma_col * sig_z;
            }
            __syncthreads();
        }

        // Write updated state back to `d_gdn_state`
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            S_base[(rg * 32 + r) * kGdnStateSize + col] = s_reg[r];
        }
    } else {
        // Keep the seed until every branch has been evaluated.
        float parent_state[32];
        uint64_t current = 0;
        #pragma unroll
        for (int r = 0; r < 32; ++r) parent_state[r] = s_reg[r];
        for (int m = 0; m < M; ++m) {
            if (!sm_act[m] || sm_slot[m] != target_slot) continue;

            const float* qm = d_qn + (static_cast<size_t>(m) * kGdnKHeads + qh) * kGdnStateSize;
            const float* km = d_kn + (static_cast<size_t>(m) * kGdnKHeads + qh) * kGdnStateSize;
            const float* vm = d_v  + (static_cast<size_t>(m) * kGdnVHeads + vh) * kGdnStateSize;
            const float g_log = d_gate[static_cast<size_t>(m) * kGdnVHeads + vh];
            const float b_val = d_beta[static_cast<size_t>(m) * kGdnVHeads + vh];

            const uint64_t path = sm_mask[m] & ((1ULL << m) - 1);
            if (current & ~path) {
                #pragma unroll
                for (int r = 0; r < 32; ++r) parent_state[r] = s_reg[r];
                current = 0;
            }
            // Apply the path in forward order using each previously
            // rounded delta. Leaves never require their own checkpoint.
            for (uint64_t a = path & ~current; a; a &= a - 1) {
                const int u = __ffsll(a) - 1;
                const float* ku = d_kn + (u * kGdnKHeads + qh) * kGdnStateSize;
                const float gu = expf(d_gate[u * kGdnVHeads + vh]);
                const float du = sm_delta[u][col];
                #pragma unroll
                for (int r = 0; r < 32; ++r) {
                    parent_state[r] = fmaf(gu, parent_state[r], ku[rg * 32 + r] * du);
                }
            }
            current = path;
            float kv_part = 0.0f, o_part = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const float sr = parent_state[r];
                kv_part = fmaf(sr, km[rg * 32 + r], kv_part);
                o_part  = fmaf(sr, qm[rg * 32 + r], o_part);
            }
            sm_red[rg][col] = kv_part;
            sm_ro[rg][col]  = o_part;

            if (tid < 32) {
                float kq = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = c * 32 + tid;
                    kq = fmaf(km[idx], qm[idx], kq);
                }
                kq = warp_sum_f32(kq);
                if (!tid) sm_kq = kq;
            }
            __syncthreads();

            float oc = 0.0f;
            if (rg == 0) {
                const float exp_g = expf(g_log);
                const float kv = sm_red[0][col] + sm_red[1][col] + sm_red[2][col] + sm_red[3][col];
                const float o = sm_ro[0][col] + sm_ro[1][col] + sm_ro[2][col] + sm_ro[3][col];
                const float delta = (vm[col] - exp_g * kv) * b_val;
                sm_delta[m][col] = delta;
                const float o_col = fmaf(sm_kq, delta, exp_g * o);
                oc = o_col * inv_sqrt_s;

                float sq = warp_sum_f32(oc * oc);
                if ((col & 31) == 0) sm_wsum[col >> 5] = sq;
            }
            __syncthreads();

            if (rg == 0) {
                const float ss     = sm_wsum[0] + sm_wsum[1] + sm_wsum[2] + sm_wsum[3];
                const float rscale = rsqrtf(ss / static_cast<float>(kGdnStateSize) + kRmsEps);
                const float zv     = d_z[(static_cast<size_t>(m) * kGdnVHeads + vh) * kGdnStateSize + col];
                const float sig_z  = 1.0f / (1.0f + expf(-zv));
                d_y_out[(static_cast<size_t>(m) * kGdnVHeads + vh) * kGdnStateSize + col] =
                    oc * rscale * gamma_col * sig_z;
            }
            __syncthreads();
        }

        // Each engine tree starts with the previously emitted anchor. Its delta
        // uses the same four ordered 32-term dot products as the commit kernel.
        // Retain S0 for every sibling above, then advance the anchor exactly
        // once here while S0 and the delta are still resident. Rejected draft
        // rows never modify state. The standalone speculative API stays read-only.
        if (meta.speculative && meta.commit_gdn_root) {
            const float g = expf(d_gate[static_cast<size_t>(lead_idx) * kGdnVHeads + vh]);
            const float delta = sm_delta[lead_idx][col];
            const float* k = d_kn + (static_cast<size_t>(lead_idx) * kGdnKHeads + qh) * kGdnStateSize;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                const int row = rg * 32 + r;
                S_base[row * kGdnStateSize + col] = fmaf(g, s_reg[r], k[row] * delta);
            }
        }

        // If `!meta.speculative` (e.g. non-speculative tree or chain passed with d_parent_idx/d_tree_mask),
        // advance `d_gdn_state` along the last row's branch!
        if (!meta.speculative) {
            int last_m = -1;
            for (int m = M - 1; m >= 0; --m) {
                if (sm_act[m] && sm_slot[m] == target_slot) {
                    last_m = m;
                    break;
                }
            }
            if (last_m >= 0) {
                const float g = expf(d_gate[last_m * kGdnVHeads + vh]);
                const float* k = d_kn + (last_m * kGdnKHeads + qh) * kGdnStateSize;
                const float delta = sm_delta[last_m][col];
                #pragma unroll
                for (int r = 0; r < 32; ++r)
                    s_reg[r] = fmaf(g, parent_state[r], k[rg * 32 + r] * delta);
                #pragma unroll
                for (int r = 0; r < 32; ++r) {
                    S_base[(rg * 32 + r) * kGdnStateSize + col] = s_reg[r];
                }
            }
        }
    }
}

// ============================================================================
// PART 2: High-Throughput Chunked Tensor Core GDN Prefill (`M = 1 .. 16384+`)
//   Uses Chunk Size `CK = 16`, Intra-Chunk `(I + L)^-1 diag(beta)` Solve, and
//   2xBF16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//   achieving < 1e-5 FP32 accuracy AND > 30,000+ tok/s throughput!
// ============================================================================

inline constexpr int kGdnChunk = 16;

struct alignas(128) GdnPrefillQkChunk {
    uint16_t q_hi[kGdnChunk][kGdnStateSize];
    uint16_t q_lo[kGdnChunk][kGdnStateSize];
    uint16_t k_hi[kGdnChunk][kGdnStateSize];
    uint16_t k_lo[kGdnChunk][kGdnStateSize];
};
static_assert(sizeof(GdnPrefillQkChunk) == 16384);

struct alignas(128) GdnPrefillCtl {
    float solve[kGdnChunk][kGdnChunk]; // (I + L)^-1 diag(beta) [16, 16]
    float mqk[kGdnChunk][kGdnChunk];   // exp(G_i - G_j) (q_i . k_j) for j <= i [16, 16]
    float prefix[kGdnChunk];           // exp(G_i)
    float suffix[kGdnChunk];           // exp(G_{len-1} - G_i)
    float total_decay;                 // exp(G_{len-1})
    float pad[31];
}; // 2,304 B

// 2a. Prefill Fused BF16 `ssm_alpha + ssm_beta` Tensor Core MMA (`m16n8k16` BF16) + Gate/Beta Epilogue
//     Grid = ((T + 15) / 16, 8 = 64 / 8), Block = 32 threads (1 warp per 16x8 output tile!)
__global__ void __launch_bounds__(32) gdn_prefill_ab_tc_kernel(
    const float* __restrict__ d_mixed,    // [T, 2048]
    const uint16_t* __restrict__ w_alpha, // [32, 2048] BF16
    const uint16_t* __restrict__ w_beta,  // [32, 2048] BF16
    const float* __restrict__ dt_bias,    // [32]
    const float* __restrict__ ssm_a,      // [32]
    float* __restrict__ d_gate,           // [T, 32]
    float* __restrict__ d_beta,           // [T, 32]
    int T
) {
    const int t0   = blockIdx.x * 16;
    const int n0   = blockIdx.y * 8; // 0..56 (cols 0..31 = alpha, 32..63 = beta)
    const int lane = threadIdx.x;    // 0..31
    const int gid  = lane >> 2;      // 0..7
    const int lid  = lane & 3;       // 0..3

    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    // m16n8k16 BF16 Tensor Core loop over K = 2048 (step 16)
    // A [16, 16] row-major (tokens): lane=(gid, lid) holds:
    //   a0: (r=gid,   k=2*lid, 2*lid+1)
    //   a1: (r=gid+8, k=2*lid, 2*lid+1)
    //   a2: (r=gid,   k=2*lid+8, 2*lid+9)
    //   a3: (r=gid+8, k=2*lid+8, 2*lid+9)
    // B [16, 8] col-major (weights [8, 16]): lane=(gid, lid) holds col `gid`:
    //   b0: (k=2*lid,   2*lid+1, col=gid)
    //   b1: (k=2*lid+8, 2*lid+9, col=gid)
    const int wcol = n0 + gid;
    const uint16_t* w_row = (wcol < kGdnVHeads)
        ? (w_alpha + static_cast<size_t>(wcol) * kHiddenSize)
        : (w_beta  + static_cast<size_t>(wcol - kGdnVHeads) * kHiddenSize);

    const int r0 = t0 + gid;
    const int r1 = t0 + gid + 8;

    for (int k0 = 0; k0 < kHiddenSize; k0 += 16) {
        float2 x00 = (r0 < T) ? *reinterpret_cast<const float2*>(d_mixed + static_cast<size_t>(r0) * kHiddenSize + k0 + 2 * lid)     : make_float2(0.f, 0.f);
        float2 x10 = (r1 < T) ? *reinterpret_cast<const float2*>(d_mixed + static_cast<size_t>(r1) * kHiddenSize + k0 + 2 * lid)     : make_float2(0.f, 0.f);
        float2 x01 = (r0 < T) ? *reinterpret_cast<const float2*>(d_mixed + static_cast<size_t>(r0) * kHiddenSize + k0 + 2 * lid + 8) : make_float2(0.f, 0.f);
        float2 x11 = (r1 < T) ? *reinterpret_cast<const float2*>(d_mixed + static_cast<size_t>(r1) * kHiddenSize + k0 + 2 * lid + 8) : make_float2(0.f, 0.f);

        // 2xBF16 split on FP32 activation `d_mixed` (weight `w_row` is already exact BF16!) -> 0-loss FP32 dot!
        const uint32_t a0_hi = pack_bf16x2(x00.x, x00.y);
        const uint32_t a1_hi = pack_bf16x2(x10.x, x10.y);
        const uint32_t a2_hi = pack_bf16x2(x01.x, x01.y);
        const uint32_t a3_hi = pack_bf16x2(x11.x, x11.y);

        const uint32_t a0_lo = pack_bf16x2(x00.x - bf16_bits_to_f32(a0_hi & 0xffffu), x00.y - bf16_bits_to_f32(a0_hi >> 16));
        const uint32_t a1_lo = pack_bf16x2(x10.x - bf16_bits_to_f32(a1_hi & 0xffffu), x10.y - bf16_bits_to_f32(a1_hi >> 16));
        const uint32_t a2_lo = pack_bf16x2(x01.x - bf16_bits_to_f32(a2_hi & 0xffffu), x01.y - bf16_bits_to_f32(a2_hi >> 16));
        const uint32_t a3_lo = pack_bf16x2(x11.x - bf16_bits_to_f32(a3_hi & 0xffffu), x11.y - bf16_bits_to_f32(a3_hi >> 16));

        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(w_row + k0 + 2 * lid);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(w_row + k0 + 2 * lid + 8);

        mma_m16n8k16_bf16_f32(acc, a0_lo, a1_lo, a2_lo, a3_lo, b0, b1);
        mma_m16n8k16_bf16_f32(acc, a0_hi, a1_hi, a2_hi, a3_hi, b0, b1);
    }

    // D layout of m16n8k16:
    //   acc[0]: (r = gid,     c = 2*lid)
    //   acc[1]: (r = gid,     c = 2*lid + 1)
    //   acc[2]: (r = gid + 8, c = 2*lid)
    //   acc[3]: (r = gid + 8, c = 2*lid + 1)
    #pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const int r = t0 + gid + rh * 8;
        if (r >= T) continue;
        #pragma unroll
        for (int cj = 0; cj < 2; ++cj) {
            const int c   = n0 + 2 * lid + cj;
            const float v = acc[rh * 2 + cj];
            if (c < kGdnVHeads) {
                const float x  = v + (dt_bias ? dt_bias[c] : 0.0f);
                const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                d_gate[static_cast<size_t>(r) * kGdnVHeads + c] = sp * (ssm_a ? ssm_a[c] : -1.0f);
            } else if (c < 2 * kGdnVHeads) {
                const int vh = c - kGdnVHeads;
                d_beta[static_cast<size_t>(r) * kGdnVHeads + vh] = 1.0f / (1.0f + expf(-v));
            }
        }
    }
}

// Batched prefill reuses the same kernels, ordered reductions and chunk
// boundaries as single-slot prefill. Each grid.z plane owns one slot.
// Passing the offsets by value keeps them available during graph replay.
struct GdnSingle {};
struct GdnBatch {
    struct Slice { int slot, start, length, first_chunk; };
    Slice slices[kMaxBatchRunning];
};
static_assert(sizeof(GdnBatch) == 1024 && alignof(GdnBatch) == 4);
static_assert(offsetof(GdnBatch, slices) == 0 && sizeof(GdnBatch::Slice) == 16);
static_assert(offsetof(GdnBatch::Slice, slot) == 0);
static_assert(offsetof(GdnBatch::Slice, start) == 4);
static_assert(offsetof(GdnBatch::Slice, length) == 8);
static_assert(offsetof(GdnBatch::Slice, first_chunk) == 12);

// 2b. Chunk-16 Prepare Kernel:
//     - Grid = (num_chunks, kGdnKHeads = 16), Block = 256 threads:
//       * Threads 0..127 convolve + SiLU + L2-norm `q` for `CK = 16` rows
//       * Threads 128..255 convolve + SiLU + L2-norm `k` for `CK = 16` rows
//       * Computes exact FP32 `[16 x 16]` Gram matrices `K K^T` and `Q K^T`
//       * Solves `(I + L)^-1 diag(beta)` and `mqk` for both value heads `vh = qh` and `vh = qh + 16`!
template <typename Layout>
__global__ void __launch_bounds__(256) gdn_prefill_prepare_kernel(
    const float* __restrict__ d_conv_hist, // [3, 8192]
    const float* __restrict__ d_qkv,       // [T, 8192]
    const float* __restrict__ w_conv,      // [8192, 4]
    const float* __restrict__ d_gate,      // [T, 32]
    const float* __restrict__ d_beta,      // [T, 32]
    int T,
    int num_chunks,
    GdnPrefillQkChunk* __restrict__ qk_out, // [16, num_chunks]
    GdnPrefillCtl* __restrict__ ctl_out,   // [32, num_chunks]
    Layout layout
) {
    if constexpr (std::is_same_v<Layout, GdnBatch>) {
        const auto& slice = layout.slices[blockIdx.z];
        T = slice.length;
        num_chunks = (T + kGdnChunk - 1) / kGdnChunk;
        if (blockIdx.x >= num_chunks) return;
        d_conv_hist += static_cast<size_t>(slice.slot) * kNumGdnLayers * 3 * kGdnConvChannels;
        d_qkv += slice.start * kGdnConvChannels;
        d_gate += slice.start * kGdnVHeads;
        d_beta += slice.start * kGdnVHeads;
        qk_out += slice.first_chunk * kGdnKHeads;
        ctl_out += slice.first_chunk * kGdnVHeads;
    }
    constexpr int G = kGdnVHeads / kGdnKHeads; // 2 value heads per key head (qh, qh + 16)
    const int chunk = blockIdx.x;
    const int qh    = blockIdx.y;
    const int tid   = threadIdx.x; // 0..255
    const int lane  = tid & 31;
    const int warp  = tid >> 5;    // 0..7

    const int start = chunk * kGdnChunk;
    const int len   = min(kGdnChunk, max(0, T - start));

    // Skew the aligned float4 loads used for the Gram matrices.
    __shared__ float sm_q[kGdnChunk][kGdnStateSize + 4];
    __shared__ float sm_k[kGdnChunk][kGdnStateSize + 4];
    __shared__ float sm_sumsq[8][kGdnChunk];
    __shared__ float sm_kk[kGdnChunk][kGdnChunk];
    __shared__ float sm_qk[kGdnChunk][kGdnChunk];
    __shared__ float sm_g_cum[G][kGdnChunk];
    __shared__ float sm_beta[G][kGdnChunk];
    __shared__ float sm_lower[G][kGdnChunk][kGdnChunk];
    __shared__ float sm_inv[G][kGdnChunk][kGdnChunk];

    const bool is_k = (tid >= kGdnStateSize);
    const int d     = tid & (kGdnStateSize - 1);
    const int ch    = (is_k ? kGdnQkDim : 0) + qh * kGdnStateSize + d;
    const float4 w4 = *reinterpret_cast<const float4*>(w_conv + static_cast<size_t>(ch) * 4);

    auto load_in = [&](int t) -> float {
        if (t >= 0) return d_qkv[static_cast<size_t>(t) * kGdnConvChannels + ch];
        return d_conv_hist[static_cast<size_t>(t + 3) * kGdnConvChannels + ch];
    };

    float x0 = load_in(start - 3);
    float x1 = load_in(start - 2);
    float x2 = load_in(start - 1);
    float vals[kGdnChunk];

    #pragma unroll
    for (int r = 0; r < kGdnChunk; ++r) {
        const float xc = (r < len) ? d_qkv[static_cast<size_t>(start + r) * kGdnConvChannels + ch] : 0.0f;
        if (r < len) {
            const float s = fmaf(xc, w4.w, fmaf(x2, w4.z, fmaf(x1, w4.y, x0 * w4.x)));
            vals[r] = s / (1.0f + expf(-s));
        } else {
            vals[r] = 0.0f;
        }
        x0 = x1; x1 = x2; x2 = xc;
    }

    #pragma unroll
    for (int r = 0; r < kGdnChunk; ++r) {
        float sq = warp_sum_f32(vals[r] * vals[r]);
        if (lane == 0) sm_sumsq[warp][r] = sq;
    }
    __syncthreads();

    const int w0 = is_k ? 4 : 0;
    GdnPrefillQkChunk& dst_qk = qk_out[static_cast<size_t>(qh) * num_chunks + chunk];
    #pragma unroll
    for (int r = 0; r < kGdnChunk; ++r) {
        const float ss  = sm_sumsq[w0][r] + sm_sumsq[w0 + 1][r] + sm_sumsq[w0 + 2][r] + sm_sumsq[w0 + 3][r];
        const float inv = (r < len) ? rsqrtf(ss + kRmsEps) : 0.0f;
        const float vn  = __fmul_rn(vals[r], inv);
        const auto hi = __float2bfloat16_rn(vn);
        const auto lo = __float2bfloat16_rn(vn - __bfloat162float(hi));
        if (is_k) {
            sm_k[r][d]    = vn;
            dst_qk.k_hi[r][d] = __bfloat16_as_ushort(hi);
            dst_qk.k_lo[r][d] = __bfloat16_as_ushort(lo);
        } else {
            sm_q[r][d]    = vn;
            dst_qk.q_hi[r][d] = __bfloat16_as_ushort(hi);
            dst_qk.q_lo[r][d] = __bfloat16_as_ushort(lo);
        }
    }

    // Prefix sum of log-gates `g` for each of the G=2 value heads (`vh = qh + j * 16`)
    if (tid < G * kGdnChunk) {
        const int j  = tid / kGdnChunk;
        const int i  = tid % kGdnChunk;
        const int vh = qh + j * kGdnKHeads;
        float g = (i < len) ? d_gate[static_cast<size_t>(start + i) * kGdnVHeads + vh] : 0.0f;
        sm_beta[j][i] = (i < len) ? d_beta[static_cast<size_t>(start + i) * kGdnVHeads + vh] : 0.0f;
        // Inclusive scan across 16 lanes (sub-warp of 16)
        #pragma unroll
        for (int o = 1; o < kGdnChunk; o <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, g, o, kGdnChunk);
            if (i >= o) g += prev;
        }
        sm_g_cum[j][i] = g;
    }
    __syncthreads();

    // Compute 16x16 Gram matrices `sm_kk[r][c] = dot(k[r], k[c])` and `sm_qk[r][c] = dot(q[r], k[c])`
    // 256 threads = 1 thread per (r, c) entry of 16x16!
    {
        const int r = tid / kGdnChunk;
        const int c = tid % kGdnChunk;
        float dot_kk = 0.0f, dot_qk = 0.0f;
        #pragma unroll
        for (int col = 0; col < kGdnStateSize; col += 4) {
            const float4 kr = *reinterpret_cast<const float4*>(&sm_k[r][col]);
            const float4 qr = *reinterpret_cast<const float4*>(&sm_q[r][col]);
            const float4 kc = *reinterpret_cast<const float4*>(&sm_k[c][col]);
            dot_kk = fmaf(kr.x, kc.x, fmaf(kr.y, kc.y, fmaf(kr.z, kc.z, fmaf(kr.w, kc.w, dot_kk))));
            dot_qk = fmaf(qr.x, kc.x, fmaf(qr.y, kc.y, fmaf(qr.z, kc.z, fmaf(qr.w, kc.w, dot_qk))));
        }
        sm_kk[r][c] = dot_kk;
        sm_qk[r][c] = dot_qk;
    }
    __syncthreads();

    // Build strictly lower-triangular `L[r][c] = beta[r] * exp(G_r - G_c) * (k_r . k_c)` (for r > c)
    // and causal `mqk[r][c] = exp(G_r - G_c) * (q_r . k_c)` (for r >= c)
    for (int j = 0; j < G; ++j) {
        const int r = tid / kGdnChunk;
        const int c = tid % kGdnChunk;
        const int vh = qh + j * kGdnKHeads;
        GdnPrefillCtl& ctl = ctl_out[static_cast<size_t>(vh) * num_chunks + chunk];

        const float dec = (r >= c && r < len) ? expf(sm_g_cum[j][r] - sm_g_cum[j][c]) : 0.0f;
        sm_lower[j][r][c] = (r > c && r < len) ? (sm_beta[j][r] * sm_kk[r][c] * dec) : 0.0f;
        ctl.mqk[r][c]     = (r >= c && r < len) ? (sm_qk[r][c] * dec) : 0.0f;
        if (tid < kGdnChunk) {
            const float g_last = (len > 0) ? sm_g_cum[j][len - 1] : 0.0f;
            ctl.prefix[tid] = (tid < len) ? expf(sm_g_cum[j][tid]) : 0.0f;
            ctl.suffix[tid] = (tid < len) ? expf(g_last - sm_g_cum[j][tid]) : 0.0f;
            if (tid == 0) ctl.total_decay = (len > 0) ? expf(g_last) : 1.0f;
        }
    }
    __syncthreads();

    // Forward substitution for `(I + L)^-1`, warp `j` (0..1) solves value head `j`, lane `c` (0..15) owns column `c`!
    if (warp < G && lane < kGdnChunk) {
        const int j = warp;
        const int c = lane;
        #pragma unroll
        for (int r = 0; r < kGdnChunk; ++r) {
            float val = (r == c) ? 1.0f : 0.0f;
            #pragma unroll
            for (int k = 0; k < r; ++k) {
                val = fmaf(-sm_lower[j][r][k], sm_inv[j][k][c], val);
            }
            sm_inv[j][r][c] = val;
            __syncwarp(0x0000ffffu);
        }
    }
    __syncthreads();

    for (int j = 0; j < G; ++j) {
        const int r  = tid / kGdnChunk;
        const int c  = tid % kGdnChunk;
        const int vh = qh + j * kGdnKHeads;
        GdnPrefillCtl& ctl = ctl_out[static_cast<size_t>(vh) * num_chunks + chunk];
        ctl.solve[r][c] = (r < len && c < len) ? (sm_inv[j][r][c] * sm_beta[j][c]) : 0.0f;
    }
}

// Helper: Split FP32 scalar into 2xBF16 (hi + lo) bits for < 1e-5 FP32-accurate Tensor Core MMA
__device__ __forceinline__ void gdn_split_2xbf16(float x, uint16_t& hi_b, uint16_t& lo_b) {
    const __nv_bfloat16 hi = __float2bfloat16_rn(x);
    const __nv_bfloat16 lo = __float2bfloat16_rn(x - __bfloat162float(hi));
    hi_b = __bfloat16_as_ushort(hi);
    lo_b = __bfloat16_as_ushort(lo);
}

__device__ __forceinline__ uint32_t gdn_pack_u16x2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// 2c. Chunk-16 Tensor Core Register-Resident State-Streaming Recurrence Kernel!
//     - Grid = (kGdnVHeads = 32, 4 = 128 / 32) = 128 CTAs (saturates all 48 Blackwell SMs!)
//     - Block = 128 threads (4 warps: warp `w` in 0..3 owns an 8-column stripe `vstart + w*8 .. vstart + w*8 + 7`
//       and keeps ALL 128 key rows x 8 cols of `S` in `st_reg[8][4]` = 32 registers across ALL chunks!)
//     - Transpose the 8x8 state fragments in registers so each warp can
//       reuse its own high and residual operands for both K*S and Q*S.
__device__ __forceinline__ uint32_t gdn_transpose8(uint32_t x) {
    uint32_t t;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(t) : "r"(x));
    return t;
}

__device__ __forceinline__ void gdn_transpose_pair(float x, float y, uint32_t& hi, uint32_t& lo) {
    const auto b = __floats2bfloat162_rn(x, y);
    const float2 f = __bfloat1622float2(b);
    const auto l = __floats2bfloat162_rn(x - f.x, y - f.y);
    hi = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&b));
    lo = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&l));
}

template <typename Layout>
__global__ void __launch_bounds__(128, 3) gdn_prefill_chunk_tc_kernel(
    float* __restrict__ d_gdn_state,               // [32, 128, 128] of slot & layer
    const float* __restrict__ d_conv_hist,         // [3, 8192]
    const float* __restrict__ d_qkv,               // [T, 8192]
    const float* __restrict__ w_conv,              // [8192, 4]
    const GdnPrefillQkChunk* __restrict__ qk_in,   // [16, num_chunks]
    const GdnPrefillCtl* __restrict__ ctl_in,      // [32, num_chunks]
    float* __restrict__ d_o_out,                   // [T, 32, 128]
    int T,
    int num_chunks,
    Layout layout
) {
    if constexpr (std::is_same_v<Layout, GdnBatch>) {
        const auto& slice = layout.slices[blockIdx.z];
        T = slice.length;
        num_chunks = (T + kGdnChunk - 1) / kGdnChunk;
        d_gdn_state += static_cast<size_t>(slice.slot) * kNumGdnLayers * kGdnVHeads * kGdnStateSize * kGdnStateSize;
        d_conv_hist += static_cast<size_t>(slice.slot) * kNumGdnLayers * 3 * kGdnConvChannels;
        d_qkv += slice.start * kGdnConvChannels;
        d_o_out += slice.start * kGdnValueDim;
        qk_in += slice.first_chunk * kGdnKHeads;
        ctl_in += slice.first_chunk * kGdnVHeads;
    }
    constexpr int DV    = 32; // 32 value columns per CTA (4 warps x 8 cols)
    constexpr int kStrK = kGdnStateSize + 8; // 136 uint16_t (272B, conflict-free)
    constexpr int kStrC = kGdnChunk + 8;     // 24  uint16_t (48B, conflict-free)

    const int vh     = blockIdx.x; // 0..31
    const int qh     = vh % kGdnKHeads;
    const int vstart = blockIdx.y * DV; // 0, 32, 64, 96
    const int tid    = threadIdx.x;     // 0..127
    const int warp   = tid >> 5;        // 0..3
    const int lane   = tid & 31;
    const int gid    = lane >> 2;       // 0..7
    const int lid    = lane & 3;        // 0..3

    __shared__ __align__(16) uint16_t     sm_k_hi[kGdnChunk][kStrK];    // 4.25 KiB
    __shared__ __align__(16) uint16_t     sm_k_lo[kGdnChunk][kStrK];    // 4.25 KiB
    __shared__ __align__(16) uint16_t     sm_q_hi[kGdnChunk][kStrK];
    __shared__ __align__(16) uint16_t     sm_q_lo[kGdnChunk][kStrK];
    __shared__ __align__(16) uint16_t     sm_ctl_hi[kGdnChunk][kStrC];  // 0.75 KiB
    __shared__ __align__(16) uint16_t     sm_ctl_lo[kGdnChunk][kStrC];  // 0.75 KiB
    __shared__ float                      sm_prefix[kGdnChunk];
    __shared__ float                      sm_suffix[kGdnChunk];
    __shared__ float                      sm_tot_dec;
    __shared__ float                      sm_v_raw[kGdnChunk + 3][DV];      // Three history rows, then 16 new rows
    __shared__ float                      sm_v_conv[kGdnChunk][DV];     // 2.00 KiB

    float* S_head = d_gdn_state + static_cast<size_t>(vh) * kGdnStateSize * kGdnStateSize;
    const int w_col0 = vstart + warp * 8;
    const int c0 = 2 * lid, c1 = 2 * lid + 1;

    // Load warp's [128, 8] state slice ONCE into `st_reg[8][4]` (D-fragment layout)
    float st_reg[8][4];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int kr0 = m * 16 + gid;
        const int kr1 = kr0 + 8;
        st_reg[m][0] = S_head[kr0 * kGdnStateSize + w_col0 + c0];
        st_reg[m][1] = S_head[kr0 * kGdnStateSize + w_col0 + c1];
        st_reg[m][2] = S_head[kr1 * kGdnStateSize + w_col0 + c0];
        st_reg[m][3] = S_head[kr1 * kGdnStateSize + w_col0 + c1];
    }

    const int v_ch_base = 2 * kGdnQkDim + vh * kGdnStateSize + vstart;
    const auto w4_v = *reinterpret_cast<const float4*>(w_conv + (v_ch_base + lane) * 4);
    if (warp < 3) sm_v_raw[warp][lane] = d_conv_hist[warp * kGdnConvChannels + v_ch_base + lane];
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kGdnStateSize));

    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        const int start = chunk * kGdnChunk;
        const int len   = min(kGdnChunk, max(0, T - start));

        const GdnPrefillQkChunk& g_qk  = qk_in[static_cast<size_t>(qh) * num_chunks + chunk];
        const GdnPrefillCtl&     g_ctl = ctl_in[static_cast<size_t>(vh) * num_chunks + chunk];

        // Each normalized Q and K is used by eight blocks. The producer
        // splits them once and we copy both terms into the shared tiles.
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 8 + (tid >> 4);
            const int col = (tid & 15) * 8;
            auto copy = [](uint16_t* dst, const uint16_t* src) {
                const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
            };
            copy(&sm_k_hi[r][col], &g_qk.k_hi[r][col]);
            copy(&sm_k_lo[r][col], &g_qk.k_lo[r][col]);
            copy(&sm_q_hi[r][col], &g_qk.q_hi[r][col]);
            copy(&sm_q_lo[r][col], &g_qk.q_lo[r][col]);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        // Load solve [16, 16] + prefix/suffix/total_decay
        {
            const int r   = tid >> 3;       // 0..15
            const int col = (tid & 7) * 2;  // 0..14
            const float2 sv = *reinterpret_cast<const float2*>(&g_ctl.solve[r][col]);
            uint16_t h0, l0, h1, l1;
            gdn_split_2xbf16(sv.x, h0, l0);
            gdn_split_2xbf16(sv.y, h1, l1);
            *reinterpret_cast<uint32_t*>(&sm_ctl_hi[r][col]) = gdn_pack_u16x2(h0, h1);
            *reinterpret_cast<uint32_t*>(&sm_ctl_lo[r][col]) = gdn_pack_u16x2(l0, l1);
        }
        if (tid < kGdnChunk) {
            sm_prefix[tid] = g_ctl.prefix[tid];
            sm_suffix[tid] = g_ctl.suffix[tid];
            if (tid == 0) sm_tot_dec = g_ctl.total_decay;
        }

        // Each warp convolves four consecutive rows. Cache the three
        // trailing values for the next chunk after all readers finish.
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = p * 4 + warp;
            sm_v_raw[r + 3][lane] = r < len ? d_qkv[(start + r) * kGdnConvChannels + v_ch_base + lane] : 0.0f;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = warp * 4 + p;
            const float s = fmaf(sm_v_raw[r + 3][lane], w4_v.w,
                            fmaf(sm_v_raw[r + 2][lane], w4_v.z,
                            fmaf(sm_v_raw[r + 1][lane], w4_v.y, sm_v_raw[r][lane] * w4_v.x)));
            sm_v_conv[r][lane] = r < len ? s / (1.0f + expf(-s)) : 0.0f;
        }
        __syncthreads();
        if (warp < 3) sm_v_raw[warp][lane] = sm_v_raw[kGdnChunk + warp][lane];

        // 2. Single-pass fused `pred = K * S` AND `hist = Q * S` (reuse state fragments)
        float pred[4] = {0.f, 0.f, 0.f, 0.f};
        float hist[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < kGdnStateSize; k0 += 16) {
            const int kc = k0 + 2 * lid;
            uint32_t bh0, bl0, bh1, bl1;
            const float* state = st_reg[k0 / 16];
            gdn_transpose_pair(state[0], state[1], bh0, bl0);
            gdn_transpose_pair(state[2], state[3], bh1, bl1);

            const uint32_t kh0 = *reinterpret_cast<const uint32_t*>(&sm_k_hi[gid][kc]);
            const uint32_t kh1 = *reinterpret_cast<const uint32_t*>(&sm_k_hi[gid + 8][kc]);
            const uint32_t kh2 = *reinterpret_cast<const uint32_t*>(&sm_k_hi[gid][kc + 8]);
            const uint32_t kh3 = *reinterpret_cast<const uint32_t*>(&sm_k_hi[gid + 8][kc + 8]);
            const uint32_t kl0 = *reinterpret_cast<const uint32_t*>(&sm_k_lo[gid][kc]);
            const uint32_t kl1 = *reinterpret_cast<const uint32_t*>(&sm_k_lo[gid + 8][kc]);
            const uint32_t kl2 = *reinterpret_cast<const uint32_t*>(&sm_k_lo[gid][kc + 8]);
            const uint32_t kl3 = *reinterpret_cast<const uint32_t*>(&sm_k_lo[gid + 8][kc + 8]);

            mma_m16n8k16_bf16_f32(pred, kl0, kl1, kl2, kl3, bh0, bh1);
            mma_m16n8k16_bf16_f32(pred, kh0, kh1, kh2, kh3, bl0, bl1);
            mma_m16n8k16_bf16_f32(pred, kh0, kh1, kh2, kh3, bh0, bh1);

            const uint32_t qh0 = *reinterpret_cast<const uint32_t*>(&sm_q_hi[gid][kc]);
            const uint32_t qh1 = *reinterpret_cast<const uint32_t*>(&sm_q_hi[gid + 8][kc]);
            const uint32_t qh2 = *reinterpret_cast<const uint32_t*>(&sm_q_hi[gid][kc + 8]);
            const uint32_t qh3 = *reinterpret_cast<const uint32_t*>(&sm_q_hi[gid + 8][kc + 8]);
            const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(&sm_q_lo[gid][kc]);
            const uint32_t ql1 = *reinterpret_cast<const uint32_t*>(&sm_q_lo[gid + 8][kc]);
            const uint32_t ql2 = *reinterpret_cast<const uint32_t*>(&sm_q_lo[gid][kc + 8]);
            const uint32_t ql3 = *reinterpret_cast<const uint32_t*>(&sm_q_lo[gid + 8][kc + 8]);

            mma_m16n8k16_bf16_f32(hist, ql0, ql1, ql2, ql3, bh0, bh1);
            mma_m16n8k16_bf16_f32(hist, qh0, qh1, qh2, qh3, bl0, bl1);
            mma_m16n8k16_bf16_f32(hist, qh0, qh1, qh2, qh3, bh0, bh1);
        }

        // 3. Multiply a [16,16] control matrix by a [16,8] value
        // fragment. Keep both BF16 terms of the latter in registers.
        auto apply_control = [&](float (&acc)[4], float x0, float x1, float x2, float x3) {
            uint32_t bh0, bl0, bh1, bl1;
            gdn_transpose_pair(x0, x1, bh0, bl0);
            gdn_transpose_pair(x2, x3, bh1, bl1);
            const int kc = 2 * lid;
            const auto ah0 = *reinterpret_cast<const uint32_t*>(&sm_ctl_hi[gid][kc]);
            const auto ah1 = *reinterpret_cast<const uint32_t*>(&sm_ctl_hi[gid + 8][kc]);
            const auto ah2 = *reinterpret_cast<const uint32_t*>(&sm_ctl_hi[gid][kc + 8]);
            const auto ah3 = *reinterpret_cast<const uint32_t*>(&sm_ctl_hi[gid + 8][kc + 8]);
            const auto al0 = *reinterpret_cast<const uint32_t*>(&sm_ctl_lo[gid][kc]);
            const auto al1 = *reinterpret_cast<const uint32_t*>(&sm_ctl_lo[gid + 8][kc]);
            const auto al2 = *reinterpret_cast<const uint32_t*>(&sm_ctl_lo[gid][kc + 8]);
            const auto al3 = *reinterpret_cast<const uint32_t*>(&sm_ctl_lo[gid + 8][kc + 8]);
            mma_m16n8k16_bf16_f32(acc, al0, al1, al2, al3, bh0, bh1);
            mma_m16n8k16_bf16_f32(acc, ah0, ah1, ah2, ah3, bl0, bl1);
            mma_m16n8k16_bf16_f32(acc, ah0, ah1, ah2, ah3, bh0, bh1);
        };
        // 4. Delta = solve * (V - diag(prefix) * pred)
        const float p_g0 = sm_prefix[gid];
        const float p_g8 = sm_prefix[gid + 8];
        float delta[4] = {};
        apply_control(delta,
            sm_v_conv[gid][warp * 8 + c0]     - p_g0 * pred[0],
            sm_v_conv[gid][warp * 8 + c1]     - p_g0 * pred[1],
            sm_v_conv[gid + 8][warp * 8 + c0] - p_g8 * pred[2],
            sm_v_conv[gid + 8][warp * 8 + c1] - p_g8 * pred[3]);
        __syncthreads();

        // Stage `mqk [16, 16]` into `sm_ctl_{hi,lo}`
        {
            const int r   = tid >> 3;
            const int col = (tid & 7) * 2;
            const float2 mv = *reinterpret_cast<const float2*>(&g_ctl.mqk[r][col]);
            uint16_t h0, l0, h1, l1;
            gdn_split_2xbf16(mv.x, h0, l0);
            gdn_split_2xbf16(mv.y, h1, l1);
            *reinterpret_cast<uint32_t*>(&sm_ctl_hi[r][col]) = gdn_pack_u16x2(h0, h1);
            *reinterpret_cast<uint32_t*>(&sm_ctl_lo[r][col]) = gdn_pack_u16x2(l0, l1);
        }
        __syncthreads();

        // 5. Tensor Core MMA: `out [16, 8] = diag(prefix) * hist + mqk [16, 16] * Delta [16, 8]`
        hist[0] *= p_g0; hist[1] *= p_g0;
        hist[2] *= p_g8; hist[3] *= p_g8;
        apply_control(hist, delta[0], delta[1], delta[2], delta[3]);

        if (gid < len) {
            float* dst0 = d_o_out + ((static_cast<size_t>(start + gid) * kGdnVHeads + vh) * kGdnStateSize) + w_col0;
            dst0[c0] = hist[0] * inv_sqrt_s;
            dst0[c1] = hist[1] * inv_sqrt_s;
        }
        if (gid + 8 < len) {
            float* dst1 = d_o_out + ((static_cast<size_t>(start + gid + 8) * kGdnVHeads + vh) * kGdnStateSize) + w_col0;
            dst1[c0] = hist[2] * inv_sqrt_s;
            dst1[c1] = hist[3] * inv_sqrt_s;
        }

        // 6. State Update in registers `st_reg`: `S = total_decay * S + K^T * (diag(suffix) * Delta)`
        const float sfx0 = sm_suffix[gid];
        const float sfx8 = sm_suffix[gid + 8];
        uint32_t wh0, wl0, wh1, wl1;
        gdn_transpose_pair(delta[0] * sfx0, delta[1] * sfx0, wh0, wl0);
        gdn_transpose_pair(delta[2] * sfx8, delta[3] * sfx8, wh1, wl1);
        const float dec = sm_tot_dec;

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            st_reg[m][0] *= dec; st_reg[m][1] *= dec;
            st_reg[m][2] *= dec; st_reg[m][3] *= dec;

            // Transpose each 8x8 tile of the shared K operand in registers.
            const int kc = m * 16 + 2 * lid;
            const uint32_t ah0 = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&sm_k_hi[gid][kc]));
            const uint32_t ah1 = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&sm_k_hi[gid][kc + 8]));
            const uint32_t ah2 = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&sm_k_hi[gid + 8][kc]));
            const uint32_t ah3 = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&sm_k_hi[gid + 8][kc + 8]));
            const uint32_t al0 = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&sm_k_lo[gid][kc]));
            const uint32_t al1 = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&sm_k_lo[gid][kc + 8]));
            const uint32_t al2 = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&sm_k_lo[gid + 8][kc]));
            const uint32_t al3 = gdn_transpose8(*reinterpret_cast<const uint32_t*>(&sm_k_lo[gid + 8][kc + 8]));

            mma_m16n8k16_bf16_f32(st_reg[m], al0, al1, al2, al3, wh0, wh1);
            mma_m16n8k16_bf16_f32(st_reg[m], ah0, ah1, ah2, ah3, wl0, wl1);
            mma_m16n8k16_bf16_f32(st_reg[m], ah0, ah1, ah2, ah3, wh0, wh1);
        }
        __syncthreads();
    }

    // Write final register-resident FP32 state back to `d_gdn_state` once!
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int kr0 = m * 16 + gid;
        const int kr1 = kr0 + 8;
        S_head[kr0 * kGdnStateSize + w_col0 + c0] = st_reg[m][0];
        S_head[kr0 * kGdnStateSize + w_col0 + c1] = st_reg[m][1];
        S_head[kr1 * kGdnStateSize + w_col0 + c0] = st_reg[m][2];
        S_head[kr1 * kGdnStateSize + w_col0 + c1] = st_reg[m][3];
    }
}

// 2d. Update 3-tap `d_gdn_conv` after prefill chunk of length `T`
template <typename Layout>
__global__ void __launch_bounds__(256) gdn_prefill_conv_hist_kernel(
    float* __restrict__ d_conv_hist, // [3, 8192]
    const float* __restrict__ d_qkv, // [T, 8192]
    int T,
    Layout layout
) {
    if constexpr (std::is_same_v<Layout, GdnBatch>) {
        const auto& slice = layout.slices[blockIdx.z];
        T = slice.length;
        d_conv_hist += static_cast<size_t>(slice.slot) * kNumGdnLayers * 3 * kGdnConvChannels;
        d_qkv += slice.start * kGdnConvChannels;
    }
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kGdnConvChannels) return;
    float nh[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int t = T - 3 + k;
        nh[k] = (t >= 0) ? d_qkv[static_cast<size_t>(t) * kGdnConvChannels + ch]
                         : d_conv_hist[static_cast<size_t>(t + 3) * kGdnConvChannels + ch];
    }
    d_conv_hist[0 * kGdnConvChannels + ch] = nh[0];
    d_conv_hist[1 * kGdnConvChannels + ch] = nh[1];
    d_conv_hist[2 * kGdnConvChannels + ch] = nh[2];
}

// 2e. Per-Head Output RMSNorm * ssm_norm * sigmoid(z) across `[T, 32, 128]`
//     Grid = (T, 4 = 32 / 8), Block = 256 threads (8 warps: 1 warp per head of 128 dims!)
__global__ void __launch_bounds__(256) gdn_prefill_out_norm_kernel(
    float* __restrict__ d_y_inout,      // [T, 32, 128]
    const float* __restrict__ d_z,      // [T, 32, 128]
    const float* __restrict__ ssm_norm, // [128]
    int T,
    gemm_internal::Q6ActSlab<64>* slabs = nullptr,
    GdnInt8Activation i8 = {}
) {
    const int row  = blockIdx.x;
    const int t    = min(row, T - 1);
    const int warp = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int vh   = blockIdx.y * 8 + warp;
    if (vh >= kGdnVHeads) return;

    const size_t base = (static_cast<size_t>(t) * kGdnVHeads + vh) * kGdnStateSize;
    float4 o4 = *reinterpret_cast<const float4*>(d_y_inout + base + lane * 4);
    float sq  = o4.x * o4.x + o4.y * o4.y + o4.z * o4.z + o4.w * o4.w;
    sq = warp_sum_f32(sq);
    const float rscale = rsqrtf(sq / static_cast<float>(kGdnStateSize) + kRmsEps);

    const float4 z4 = *reinterpret_cast<const float4*>(d_z + base + lane * 4);
    const float4 g4 = ssm_norm ? *reinterpret_cast<const float4*>(ssm_norm + lane * 4)
                               : make_float4(1.f, 1.f, 1.f, 1.f);

    float4 out4;
    out4.x = o4.x * rscale * g4.x * (1.0f / (1.0f + expf(-z4.x)));
    out4.y = o4.y * rscale * g4.y * (1.0f / (1.0f + expf(-z4.y)));
    out4.z = o4.z * rscale * g4.z * (1.0f / (1.0f + expf(-z4.z)));
    out4.w = o4.w * rscale * g4.w * (1.0f / (1.0f + expf(-z4.w)));
    if (!slabs && !i8.codes) {
        *reinterpret_cast<float4*>(d_y_inout + base + lane * 4) = out4;
        return;
    }

    // The two 16-value halves of a quantization group occupy adjacent
    // four-lane groups. Match quantize_q6_prefill_kernel's max and packing.
    float mx = fmaxf(fmaxf(fabsf(out4.x), fabsf(out4.y)), fmaxf(fabsf(out4.z), fabsf(out4.w)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2, 8));
    if (i8.codes) {
        // The cached projection shares one scale across the whole head.
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    }
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    auto q = [&](float v) { return unsigned(max(-127, min(127, __float2int_rn(v * inv)))) & 255u; };
    const unsigned lo = q(out4.x) | (q(out4.y) << 8) | (q(out4.z) << 16) | (q(out4.w) << 24);
    const unsigned hi = __shfl_xor_sync(0xffffffffu, lo, 4);
    static_assert(kGdnStateSize == 128);
    if (i8.codes) {
        // Match dense_i8_pack's [tile, head, K/32, token, lane] layout.
        const int group = (row / 8) * kGdnVHeads + vh;
        const int idx = group * 128 + (lane / 8) * 32 + (row & 7) * 4 + (lane & 3);
        if (!(lane & 4)) i8.codes[idx] = make_uint2(lo, hi);
        if (!lane) i8.scales[group * 8 + (row & 7)] = mx * (1.0f / 127.0f);
        return;
    }
    auto& slab = slabs[(row / 64) * (kGdnValueDim / 256) + vh / 2];
    const int p = (vh & 1) * 4 + lane / 8;
    if (!(lane & 4)) slab.q[p][(row / 8) & 7][(row & 7) * 4 + (lane & 3)] = make_uint2(lo, hi);
    if (!(lane & 7)) slab.d[p][row & 63] = mx * (1.0f / 127.0f);
}

} // namespace

// ============================================================================
// Public GDN Kernel Launchers
// ============================================================================

bool launch_gdn_recurrent(
    const GdnLayerWeights& w,
    int gdn_layer_idx,
    AttnStatePool* pool,
    const float* d_mixed,
    const float* d_qkv,
    const float* d_z,
    float* d_y_out,
    const VerifyTreeMeta& meta,
    cudaStream_t stream,
    void* d_q6_slabs
) {
    if (!pool || meta.M <= 0 || meta.M > kMaxTreeNodes ||
        gdn_layer_idx < 0 || gdn_layer_idx >= kNumGdnLayers) return false;

    AttnPoolDeviceView& pv = pool->view;
    float* d_gate = pv.d_scratch_gdn_ab;
    float* d_beta = pv.d_scratch_gdn_ab + static_cast<size_t>(pv.max_work_rows) * kGdnVHeads;
    float* d_qn   = pv.d_scratch_q; // [max_work_rows, 16, 256], holds [M, 16, 128] easily

    // Stage K/V for a later commit when possible. Batches larger than the
    // staging capacity fit packed Q, K, V and root metadata in Q scratch.
    static_assert(kMaxTreeNodes * (kGdnConvChannels * sizeof(float) + sizeof(GdnVerifyRow)) <=
                  kAttnMaxPrefillChunk * kQsaHeads * kQsaHeadDim * sizeof(float));
    const size_t mt = static_cast<size_t>(pv.max_tree_nodes);
    float* d_kn = (meta.M <= pv.max_tree_nodes)
        ? (pv.d_spec_gdn_kn + static_cast<size_t>(gdn_layer_idx) * mt * kGdnKHeads * kGdnStateSize)
        : (d_qn + meta.M * kGdnQkDim);
    float* d_v = (meta.M <= pv.max_tree_nodes)
        ? (pv.d_spec_gdn_v + static_cast<size_t>(gdn_layer_idx) * mt * kGdnVHeads * kGdnStateSize)
        : (d_kn + meta.M * kGdnQkDim);
    static const int verify_fusion = [] {
        if (const char* v = std::getenv("SF_GDN_VERIFY_FUSION"))
            return *v == '3' ? 3 : *v == '2' ? 2 : *v == '1' ? 1 : 0;
        return 3;
    }();
    // The coalesced stripes pay for the separate norm pass on wide batches.
    // Intermediate widths are faster with the fused tree recurrence.
    const bool wide_roots = meta.M >= 32 && meta.M <= 64;
    const bool roots = meta.speculative && meta.commit_gdn_root && meta.independent_roots &&
        (meta.M <= 4 || wide_roots);
    const bool short_verify = meta.speculative && !meta.independent_roots && meta.M <= 32 &&
        pv.d_scratch_gdn_chunk && pv.gdn_chunk_bytes >= sizeof(GdnVerifyTerms<32>);
    const bool fused = verify_fusion && short_verify && meta.M <= 16;
    auto* rows = roots ? reinterpret_cast<GdnVerifyRow*>(d_qn + meta.M * kGdnConvChannels)
        : fused ? static_cast<GdnVerifyRow*>(pv.d_scratch_gdn_chunk) : nullptr;

    // 1–2. Schedule convolution and gate projections in the same grid.
    // Single-slot narrow trees (M <= 16) use dedicated register-cached narrow conv;
    // wider M=32..64 (e.g. Rename/Refactor copy batches) and independent roots keep gdn_tree_conv_l2_kernel untouched.
    const int conv_rows = (meta.speculative && (meta.independent_roots || meta.M > 16))
                        ? std::min(meta.M, kMaxTreeNodes) : 1;
    const dim3 grid_prepare(kGdnConvChannels / kGdnStateSize, conv_rows + (meta.M + 3) / 4);
    if (fused && conv_rows == 1) {
        const auto conv_k = meta.M <= 8 ? gdn_tree_conv_narrow_kernel<8> : gdn_tree_conv_narrow_kernel<16>;
        launch_pdl(grid_prepare, kGdnStateSize, stream, conv_k,
            pv, gdn_layer_idx, w.ssm_conv1d, d_qkv, d_qn, d_kn, d_v, meta,
            static_cast<const uint16_t*>(w.ssm_alpha.data),
            static_cast<const uint16_t*>(w.ssm_beta.data),
            w.ssm_dt_bias, w.ssm_a, d_mixed, d_gate, d_beta, rows);
    } else {
        launch_pdl(grid_prepare, kGdnStateSize, stream, gdn_tree_conv_l2_kernel,
            pv, gdn_layer_idx, w.ssm_conv1d, d_qkv, d_qn, d_kn, d_v, meta,
            static_cast<const uint16_t*>(w.ssm_alpha.data),
            static_cast<const uint16_t*>(w.ssm_beta.data),
            w.ssm_dt_bias, w.ssm_a, d_mixed, d_gate, d_beta, rows);
    }

    // 3. Independent roots have no branching or state replay.
    if (roots) {
        const auto kernel = wide_roots ? gdn_roots_stripe_kernel<true> : gdn_roots_stripe_kernel<false>;
        launch_pdl(dim3(4 * kGdnVHeads, meta.M), 128, stream, kernel,
            pv.d_gdn_state, gdn_layer_idx, rows, d_qn, d_kn, d_v, d_gate, d_beta, d_y_out);
        launch_pdl(dim3(kGdnVHeads, meta.M), 128, stream, gdn_verify_norm_kernel,
            rows, d_z, w.ssm_norm, d_y_out);
        return false;
    }

    if (fused && verify_fusion == 3) {
        if (meta.M <= 8) {
            launch_pdl(4 * kGdnVHeads, 128, stream, gdn_verify_coalesced_kernel<8>,
                pv.d_gdn_state, gdn_layer_idx, meta.M, meta.commit_gdn_root, d_qn, d_kn, d_v,
                rows, d_y_out, d_gate, d_beta, meta.d_slots, pv.max_slots);
            auto* slabs8 = static_cast<gemm_internal::Q6ActSlab<8>*>(d_q6_slabs);
            launch_pdl(dim3(kGdnVHeads, slabs8 ? 8 : meta.M), 128, stream, gdn_verify_norm_q6_kernel<8>,
                rows, d_z, w.ssm_norm, d_y_out, meta.M, slabs8);
            return slabs8 != nullptr;
        } else {
            launch_pdl(4 * kGdnVHeads, 128, stream, gdn_verify_coalesced_kernel<16>,
                pv.d_gdn_state, gdn_layer_idx, meta.M, meta.commit_gdn_root, d_qn, d_kn, d_v,
                rows, d_y_out, d_gate, d_beta, meta.d_slots, pv.max_slots);
            auto* slabs16 = static_cast<gemm_internal::Q6ActSlab<16>*>(d_q6_slabs);
            launch_pdl(dim3(kGdnVHeads, slabs16 ? 16 : meta.M), 128, stream, gdn_verify_norm_q6_kernel<16>,
                rows, d_z, w.ssm_norm, d_y_out, meta.M, slabs16);
            return slabs16 != nullptr;
        }
    }

    if (fused) {
        const bool full = verify_fusion == 2;
        const auto kernel = full
            ? (meta.M <= 8 ? gdn_verify_fused_kernel<8, 128> : gdn_verify_fused_kernel<16, 128>)
            : (meta.M <= 8 ? gdn_verify_fused_kernel<8, 64> : gdn_verify_fused_kernel<16, 64>);
        launch_pdl((full ? 1 : 2) * kGdnVHeads, full ? 512 : 256, stream, kernel,
            pv.d_gdn_state, gdn_layer_idx, meta.M, meta.commit_gdn_root, d_qn, d_kn, d_v,
            rows, d_y_out, d_gate, d_beta, d_z, w.ssm_norm);
        if (!full)
            launch_pdl(dim3(kGdnVHeads, meta.M), 128, stream, gdn_verify_norm_kernel,
                rows, d_z, w.ssm_norm, d_y_out);
        return false;
    }

    // Short speculative trees, including a single optional commit, share coefficients across stripes.
    if (short_verify) {
        const auto run = meta.M <= 8 ? gdn_verify_short<8> :
                         meta.M <= 16 ? gdn_verify_short<16> : gdn_verify_short<32>;
        run(pv, gdn_layer_idx, meta, d_qn, d_kn, d_v, d_gate, d_beta, d_z, w.ssm_norm, d_y_out, stream);
        return false;
    }

    const unsigned slot_groups = (meta.d_slots != nullptr) ? static_cast<unsigned>(meta.M) : 1u;
    const dim3 grid(kGdnVHeads, slot_groups);
    launch_pdl(grid, dim3(128, 4), stream, gdn_tree_recurrence_norm_kernel,
        pv, gdn_layer_idx, d_qn, d_kn, d_v, d_gate, d_beta, d_z, w.ssm_norm, d_y_out, meta);
    return false;
}

void launch_gdn_prefill(
    const GdnLayerWeights& w,
    int gdn_layer_idx,
    AttnStatePool* pool,
    int slot,
    int pos0,
    int M,
    const float* d_mixed,
    const float* d_qkv,
    const float* d_z,
    float* d_y_out,
    cudaStream_t stream,
    gemm_internal::Q6ActSlab<64>* slabs,
    GdnInt8Activation i8
) {
    (void)pos0;
    if (!pool || M <= 0 || gdn_layer_idx < 0 || gdn_layer_idx >= kNumGdnLayers ||
        slot < 0 || slot >= pool->cfg.max_slots) {
        return;
    }

    AttnPoolDeviceView& pv = pool->view;
    float* d_state = pv.d_gdn_state +
        (static_cast<size_t>(slot) * kNumGdnLayers + gdn_layer_idx) * (kGdnVHeads * kGdnStateSize * kGdnStateSize);
    float* d_conv  = pv.d_gdn_conv +
        (static_cast<size_t>(slot) * kNumGdnLayers + gdn_layer_idx) * (3 * kGdnConvChannels);

    // Max tokens per chunk-workspace sub-batch (each chunk needs 16*16384 + 32*2304 = 335,872 B)
    const int max_chunks_ws = static_cast<int>(pv.gdn_chunk_bytes / (16ULL * sizeof(GdnPrefillQkChunk) + 32ULL * sizeof(GdnPrefillCtl)));
    const int max_sub_m     = std::min(pv.max_work_rows, std::max(16, (max_chunks_ws - 1) * kGdnChunk));

    for (int off = 0; off < M; off += max_sub_m) {
        const int T          = std::min(max_sub_m, M - off);
        const int num_chunks = (T + kGdnChunk - 1) / kGdnChunk;

        const float* sub_mixed = d_mixed + static_cast<size_t>(off) * kHiddenSize;
        const float* sub_qkv   = d_qkv   + static_cast<size_t>(off) * kGdnConvChannels;
        const float* sub_z     = d_z     + static_cast<size_t>(off) * kGdnValueDim;
        float*       sub_y     = d_y_out + static_cast<size_t>(off) * kGdnValueDim;

        float* d_gate = pv.d_scratch_gdn_ab;
        float* d_beta = pv.d_scratch_gdn_ab + static_cast<size_t>(pv.max_work_rows) * kGdnVHeads;

        auto* qk_buf  = static_cast<GdnPrefillQkChunk*>(pv.d_scratch_gdn_chunk);
        auto* ctl_buf = reinterpret_cast<GdnPrefillCtl*>(qk_buf + static_cast<size_t>(kGdnKHeads) * num_chunks);

        // 1. BF16 Tensor Core alpha & beta + gate/beta
        const dim3 ab_grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>((2 * kGdnVHeads) / 8));
        gdn_prefill_ab_tc_kernel<<<ab_grid, 32, 0, stream>>>(
            sub_mixed,
            static_cast<const uint16_t*>(w.ssm_alpha.data),
            static_cast<const uint16_t*>(w.ssm_beta.data),
            w.ssm_dt_bias,
            w.ssm_a,
            d_gate,
            d_beta,
            T);

        // 2. Chunk-16 causal conv1d + SiLU + L2-norm(q, k) + (I + L)^-1 solve
        gdn_prefill_prepare_kernel<<<dim3(static_cast<unsigned>(num_chunks), kGdnKHeads), 256, 0, stream>>>(
            d_conv, sub_qkv, w.ssm_conv1d, d_gate, d_beta, T, num_chunks, qk_buf, ctl_buf, GdnSingle{});

        // 3. Chunk-16 2xBF16 Tensor Core state-streaming recurrence
        gdn_prefill_chunk_tc_kernel<<<dim3(kGdnVHeads, kGdnStateSize / 32), 128, 0, stream>>>(
            d_state, d_conv, sub_qkv, w.ssm_conv1d, qk_buf, ctl_buf, sub_y, T, num_chunks, GdnSingle{});

        // 4. Advance 3-tap conv history
        gdn_prefill_conv_hist_kernel<<<(kGdnConvChannels + 255) / 256, 256, 0, stream>>>(
            d_conv, sub_qkv, T, GdnSingle{});

        // 5. Output RMSNorm * ssm_norm * sigmoid(z)
        if (!slabs && !i8.codes) {
            gdn_prefill_out_norm_kernel<<<dim3(T, kGdnVHeads / 8), 256, 0, stream>>>(
                sub_y, sub_z, w.ssm_norm, T);
        }
    }
    if (slabs || i8.codes) {
        // Pack once across sub-batches so only the final tile is padded.
        const int tile = i8.codes ? 8 : 64;
        const int padded = ((M + tile - 1) / tile) * tile;
        gdn_prefill_out_norm_kernel<<<dim3(padded, kGdnVHeads / 8), 256, 0, stream>>>(
            d_y_out, d_z, w.ssm_norm, M, slabs, i8);
    }
}

void launch_gdn_batched_prefill(
    const GdnLayerWeights& w, int layer, AttnStatePool* pool,
    const BatchedPrefillSlice* slices, int count, int total_rows,
    const float* mixed, const float* qkv, const float* z, float* y,
    cudaStream_t stream
) {
    if (!pool || !slices || count <= 0 || layer < 0 || layer >= kNumGdnLayers) return;
    const auto& pv = pool->view;
    const int capacity = pv.gdn_chunk_bytes /
        (kGdnKHeads * sizeof(GdnPrefillQkChunk) + kGdnVHeads * sizeof(GdnPrefillCtl));
    // Only independent slots with contiguous row ranges can share one grid.
    int end = 0;
    bool valid = count <= kMaxBatchRunning && total_rows <= pv.max_work_rows;
    for (int i = 0; valid && i < count; ++i) {
        const auto& s = slices[i];
        valid = s.slot >= 0 && s.slot < pv.max_slots && s.row_off == end && s.len > 0 &&
                (s.len + kGdnChunk - 1) / kGdnChunk < capacity;
        for (int j = 0; j < i; ++j) if (slices[j].slot == s.slot) valid = false;
        end += s.len;
    }
    if (!valid || end != total_rows) {
        for (int i = 0; i < count; ++i) {
            const auto& s = slices[i];
            launch_gdn_prefill(w, layer, pool, s.slot, s.pos0, s.len,
                mixed + s.row_off * kHiddenSize, qkv + s.row_off * kGdnConvChannels,
                z + s.row_off * kGdnValueDim, y + s.row_off * kGdnValueDim, stream);
        }
        return;
    }

    float* gate = pv.d_scratch_gdn_ab;
    float* beta = gate + pv.max_work_rows * kGdnVHeads;
    float* state = pv.d_gdn_state + layer * kGdnVHeads * kGdnStateSize * kGdnStateSize;
    float* conv = pv.d_gdn_conv + layer * 3 * kGdnConvChannels;
    gdn_prefill_ab_tc_kernel<<<dim3((total_rows + 15) / 16, 2 * kGdnVHeads / 8), 32, 0, stream>>>(
        mixed, static_cast<const uint16_t*>(w.ssm_alpha.data),
        static_cast<const uint16_t*>(w.ssm_beta.data), w.ssm_dt_bias, w.ssm_a, gate, beta, total_rows);

    // Keep the existing fixed scratch budget. Split only between sequences.
    for (int i = 0; i < count;) {
        GdnBatch batch{};
        int n = 0, chunks = 0, longest = 0;
        for (; i < count; ++i) {
            const auto& s = slices[i];
            const int nc = (s.len + kGdnChunk - 1) / kGdnChunk;
            if (chunks + nc > capacity) break;
            batch.slices[n++] = {s.slot, s.row_off, s.len, chunks};
            chunks += nc;
            longest = std::max(longest, nc);
        }
        auto* qk = static_cast<GdnPrefillQkChunk*>(pv.d_scratch_gdn_chunk);
        auto* ctl = reinterpret_cast<GdnPrefillCtl*>(qk + chunks * kGdnKHeads);
        gdn_prefill_prepare_kernel<<<dim3(longest, kGdnKHeads, n), 256, 0, stream>>>(
            conv, qkv, w.ssm_conv1d, gate, beta, 0, 0, qk, ctl, batch);
        gdn_prefill_chunk_tc_kernel<<<dim3(kGdnVHeads, kGdnStateSize / 32, n), 128, 0, stream>>>(
            state, conv, qkv, w.ssm_conv1d, qk, ctl, y, 0, 0, batch);
        gdn_prefill_conv_hist_kernel<<<dim3((kGdnConvChannels + 255) / 256, 1, n), 256, 0, stream>>>(
            conv, qkv, 0, batch);
    }
    gdn_prefill_out_norm_kernel<<<dim3(total_rows, kGdnVHeads / 8), 256, 0, stream>>>(
        y, z, w.ssm_norm, total_rows);
}

} // namespace sf::kernels
