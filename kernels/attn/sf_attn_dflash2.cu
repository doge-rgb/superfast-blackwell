// ============================================================================
// kernels/attn/sf_attn_dflash2.cu
// DFlash2 5-Layer Block Drafter KV Commit & Causal Sliding-Window (2048) GQA
// Attention Kernels (100% CUDA-Graph Capturable, Blackwell sm_121a)
// ============================================================================

#include "sf_pdl.cuh"
#include "sf_df_commit.cuh"
#include "sf_attn_internal.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace sf::kernels {

namespace {

// ----------------------------------------------------------------------------
// 1. DFlash2 Context KV Commit Kernel:
//    - Applies `k_norm_bf16` [128] RMSNorm (eps = 1e-6) + full 128-dim NeoX RoPE
//      (theta = 1e7, pairs (i, i + 64)) at `pos = base_pos + m` to `d_k_ctx [M, 2, 128]`
//    - Stores `(k_rot, v_ctx)` as FP16 into `d_df_k_ring` / `d_df_v_ring` at
//      ring cell `(pos % kDfRingCap)`.
//    Grid = (M, kDfKvHeads = 2), Block = 128 threads (1 thread per head_dim).
// ----------------------------------------------------------------------------
__device__ __forceinline__ void df_commit_head(
    AttnPoolDeviceView pv,
    int df_layer_idx,
    int slot,
    int pos0_host,
    const int32_t* __restrict__ d_pos0,
    int M,
    const uint16_t* __restrict__ k_norm_bf16,
    const float* __restrict__ d_k_ctx, // [M, 2, 128]
    const float* __restrict__ d_v_ctx,
    const int32_t* d_accepted, const int32_t* d_slots, const int32_t* d_positions
) {
    pdl_wait();
    pdl_launch_dependents();
    const int m   = blockIdx.x;
    const int kvh = blockIdx.y;
    const int d   = threadIdx.x; // 0..127
    if (m >= M || kvh >= kDfKvHeads) return;

    const int base_pos = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
    int pos = base_pos + m;
    if (d_accepted) {
        const int node = d_accepted[m];
        slot = d_slots[node];
        pos = d_positions[node];
    }
    if (pos < 0) return;

    __shared__ float sm_k[kDfHeadDim];
    __shared__ float sm_sq[4];

    const size_t in_off = (static_cast<size_t>(m) * kDfKvHeads + kvh) * kDfHeadDim + d;
    const float kx = d_k_ctx[in_off];
    const float vx = d_v_ctx[in_off];

    // RMSNorm over 128 dims with BF16 weight (plain * w)
    float sq = warp_sum_f32(kx * kx);
    if ((d & 31) == 0) sm_sq[d >> 5] = sq;
    __syncthreads();
    const float ss = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3];
    const float rscale = rsqrtf(ss / static_cast<float>(kDfHeadDim) + kRmsEps);
    const float kw = k_norm_bf16 ? bf16_bits_to_f32(k_norm_bf16[d]) : 1.0f;
    sm_k[d] = kx * rscale * kw;
    __syncthreads();

    // Full 128-dim NeoX RoPE: pair (i, i + 64) for i in 0..63
    constexpr int kHalf = kDfHeadDim / 2; // 64
    const int pair = (d < kHalf) ? d : (d - kHalf);
    float cs = 1.0f, sn = 0.0f;
    rope_sincos_exact(pos, pv.d_inv_freq128[pair], cs, sn);
    const float a = sm_k[pair];
    const float b = sm_k[pair + kHalf];
    const float k_rot = (d < kHalf) ? (a * cs - b * sn) : (a * sn + b * cs);

    const int ring_cell = pos % kDfRingCap;
    const size_t ring_off =
        ((((static_cast<size_t>(slot) * kDfLayers + df_layer_idx) * kDfRingCap + ring_cell) * kDfKvHeads + kvh) *
             kDfHeadDim +
         d);
    pv.d_df_k_ring[ring_off] = f32_to_fp16_bits(k_rot);
    pv.d_df_v_ring[ring_off] = f32_to_fp16_bits(vx);
}

__global__ void __launch_bounds__(128) df_kv_commit_kernel(
    AttnPoolDeviceView pv,
    int df_layer_idx,
    int slot,
    int pos0_host,
    const int32_t* __restrict__ d_pos0,
    int M,
    const uint16_t* __restrict__ k_norm_bf16,
    const float* __restrict__ d_k_ctx, // [M, 2, 128]
    const float* __restrict__ d_v_ctx,
    const int32_t* d_accepted, const int32_t* d_slots, const int32_t* d_positions
) {
    df_commit_head(pv, df_layer_idx, slot, pos0_host, d_pos0, M, k_norm_bf16,
                   d_k_ctx, d_v_ctx, d_accepted, d_slots, d_positions);
}

struct DfKvNorms {
    const uint16_t* layers[kDfLayers];
};
static_assert(sizeof(DfKvNorms) == 40 && alignof(DfKvNorms) == 8);

__global__ void __launch_bounds__(128) df_kv_commit5_kernel(
    AttnPoolDeviceView pv, DfKvNorms norms, int slot, int pos0, int M,
    const float* __restrict__ k, const float* __restrict__ v,
    const int32_t* accepted, const int32_t* slots, const int32_t* positions
) {
    const int layer = blockIdx.z;
    const int offset = layer * M * kDfKvHeads * kDfHeadDim;
    // Use constant offsets into cbuf0. Indexing a pointer array directly
    // causes ptxas to materialize it in 40 bytes of per-thread stack.
    const uint16_t* norm = nullptr;
    #pragma unroll
    for (int l = 0; l < kDfLayers; ++l)
        if (layer == l) norm = norms.layers[l];
    df_commit_head(pv, layer, slot, pos0, nullptr, M, norm,
                   k + offset, v + offset, accepted, slots, positions);
}

// ----------------------------------------------------------------------------
// 2a. DFlash2 Draft Q & KV Prepare Kernel:
//     - Grid = (B, kDfHeads + kDfKvHeads = 18), Block = 128 threads:
//       * head_idx < 16  : applies `q_norm_bf16` + full 128-dim NeoX RoPE at `base_pos + t`
//                          -> writes `d_q_out [B, 16, 128]`
//       * head_idx >= 16 : applies `k_norm_bf16` + full 128-dim NeoX RoPE at `base_pos + t`
//                          -> writes `(k_rot, v)` into `d_df_k_ring` / `d_df_v_ring` at `(base_pos + t) % kDfRingCap`
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) df_qk_prepare_kernel(
    AttnPoolDeviceView pv,
    int df_layer_idx,
    int slot,
    int pos0_host,
    const int32_t* __restrict__ d_pos0,
    int B, const int32_t* __restrict__ slots, int block_rows,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const float* __restrict__ d_q, // [B, 16, 128]
    const float* __restrict__ d_k, // [B, 2, 128]
    const float* __restrict__ d_v, // [B, 2, 128]
    float* __restrict__ d_q_out    // [B, 16, 128]
) {
    pdl_wait();
    pdl_launch_dependents();
    const int t  = blockIdx.x;
    const int hj = blockIdx.y;
    const int d  = threadIdx.x; // 0..127
    if (t >= B || hj >= (kDfHeads + kDfKvHeads)) return;

    // The activations are flat. Only RoPE and the ring use slot-local rows.
    const int segment = slots ? t / block_rows : 0;
    const int local = t - segment * block_rows;
    if (slots) slot = slots[segment];
    const int base_pos = d_pos0 ? d_pos0[segment] : pos0_host;
    const int pos = base_pos + local;

    __shared__ float sm_x[kDfHeadDim];
    __shared__ float sm_sq[4];

    const bool is_q = (hj < kDfHeads);
    const int h     = is_q ? hj : (hj - kDfHeads);

    if (pos < 0) {
        if (is_q) d_q_out[(static_cast<size_t>(t) * kDfHeads + h) * kDfHeadDim + d] = 0.0f;
        return;
    }

    const float x = is_q ? d_q[(static_cast<size_t>(t) * kDfHeads + h) * kDfHeadDim + d]
                         : d_k[(static_cast<size_t>(t) * kDfKvHeads + h) * kDfHeadDim + d];
    float sq = warp_sum_f32(x * x);
    if ((d & 31) == 0) sm_sq[d >> 5] = sq;
    __syncthreads();
    const float ss = sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3];
    const float rscale = rsqrtf(ss / static_cast<float>(kDfHeadDim) + kRmsEps);
    const uint16_t* nw = is_q ? q_norm_bf16 : k_norm_bf16;
    const float w = nw ? bf16_bits_to_f32(nw[d]) : 1.0f;
    sm_x[d] = x * rscale * w;
    __syncthreads();

    constexpr int kHalf = kDfHeadDim / 2; // 64
    const int pair = (d < kHalf) ? d : (d - kHalf);
    float cs = 1.0f, sn = 0.0f;
    rope_sincos_exact(pos, pv.d_inv_freq128[pair], cs, sn);
    const float a = sm_x[pair];
    const float b = sm_x[pair + kHalf];
    const float rot = (d < kHalf) ? (a * cs - b * sn) : (a * sn + b * cs);

    if (is_q) {
        d_q_out[(static_cast<size_t>(t) * kDfHeads + h) * kDfHeadDim + d] = rot;
    } else {
        const float vx = d_v[(static_cast<size_t>(t) * kDfKvHeads + h) * kDfHeadDim + d];
        const int ring_cell = pos % kDfRingCap;
        const size_t ring_off =
            ((((static_cast<size_t>(slot) * kDfLayers + df_layer_idx) * kDfRingCap + ring_cell) * kDfKvHeads + h) *
                 kDfHeadDim +
             d);
        pv.d_df_k_ring[ring_off] = f32_to_fp16_bits(rot);
        pv.d_df_v_ring[ring_off] = f32_to_fp16_bits(vx);
    }
}

// ----------------------------------------------------------------------------
// 2b. DFlash2 Split-KV Causal Sliding-Window (2048) GQA Flash-Decoding Kernel!
//     - Broadcasts each decoded FP16 KV cell across all 8 query heads of its KV group!
//     - Grid = (kDfDecodeSplits = 16, kDfKvHeads = 2, B), Block = (32 lanes, 8 warps = 256 threads)
//       Warp `g` (0..7) owns local query head `qh = kvh * 8 + g`; each lane owns 4 dims (`float4`) of `128`!
//       Shared memory stages 16 KV cells at a time (`16 x 128` floats) so K & V are read ONCE from DRAM/L2
//       and shared across all 8 GQA query heads!
// ----------------------------------------------------------------------------
template <int Splits = kDfDecodeSplits, bool HasTreeMask = true>
__global__ void __launch_bounds__(256) df_window_splitk_kernel(
    AttnPoolDeviceView pv,
    int df_layer_idx,
    int slot,
    int pos0_host,
    const int32_t* __restrict__ d_pos0,
    int B, const int32_t* __restrict__ slots, int block_rows,
    const float* __restrict__ d_q_rot,         // [B, 16, 128]
    const uint64_t* __restrict__ d_tree_mask,  // optional [B] intra-block ancestor mask
    float* __restrict__ part_o,                // [B, Splits, 16, 128]
    float* __restrict__ part_m,                // [B, Splits, 16]
    float* __restrict__ part_l                 // [B, Splits, 16]
) {
    pdl_wait();
    pdl_launch_dependents();
    const int sp   = blockIdx.x;  // 0..Splits-1
    const int kvh  = blockIdx.y;  // 0..1
    const int t    = blockIdx.z;  // 0..B-1
    const int lane = threadIdx.x; // 0..31 (4 floats per lane = 128 dims!)
    const int g    = threadIdx.y; // 0..7  (8 query heads per KV head)
    const int tid  = g * 32 + lane;
    const int qh   = kvh * kDfGqaGroup + g;

    // The activations are flat. Only RoPE and the ring use slot-local rows.
    const int segment = slots ? t / block_rows : 0;
    const int local = t - segment * block_rows;
    if (slots) slot = slots[segment];
    const int base_pos = d_pos0 ? d_pos0[segment] : pos0_host;
    const int pos_t    = base_pos + local;
    const size_t split_idx = (static_cast<size_t>(t) * Splits + sp) * kDfHeads + qh;

    if (pos_t < 0) {
        *reinterpret_cast<float4*>(part_o + split_idx * kDfHeadDim + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (lane == 0) {
            part_m[split_idx] = -FLT_MAX;
            part_l[split_idx] = 0.0f;
        }
        return;
    }

    // Sliding window range for row t: [lo .. hi_excl)
    // Context cells: [max(0, pos_t - 2047) .. base_pos)
    // Intra-block cells: [base_pos .. base_pos + block_rows), filtered by d_tree_mask (if non-null) or causal j <= t!
    const int lo = max(0, pos_t - kDfWindow + 1);
    const int hi_excl = HasTreeMask ? (base_pos + block_rows) : (pos_t + 1);
    const int total_span = max(0, hi_excl - lo);
    const int chunk = (total_span + Splits - 1) / Splits;
    const int p_start = lo + sp * chunk;
    const int p_end   = min(hi_excl, p_start + chunk);

    if (p_start >= p_end) {
        *reinterpret_cast<float4*>(part_o + split_idx * kDfHeadDim + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (lane == 0) {
            part_m[split_idx] = -FLT_MAX;
            part_l[split_idx] = 0.0f;
        }
        return;
    }

    const uint64_t tmask = HasTreeMask ? d_tree_mask[t] : 0ULL;
    const float scale = rsqrtf(static_cast<float>(kDfHeadDim)); // 1 / sqrt(128)
    const float4 q4 = *reinterpret_cast<const float4*>(
        d_q_rot + (static_cast<size_t>(t) * kDfHeads + qh) * kDfHeadDim + lane * 4);

    const uint16_t* k_ring_base = pv.d_df_k_ring +
        (static_cast<size_t>(slot) * kDfLayers + df_layer_idx) * kDfRingCap * kDfKvHeads * kDfHeadDim;
    const uint16_t* v_ring_base = pv.d_df_v_ring +
        (static_cast<size_t>(slot) * kDfLayers + df_layer_idx) * kDfRingCap * kDfKvHeads * kDfHeadDim;

    float4 o_acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float m_max  = -FLT_MAX;
    float l_sum  = 0.0f;

    if constexpr (!HasTreeMask) {
        // Maskless causal path: every cell in [p_start .. p_end) is guaranteed visible!
        // Double-buffer 2x8 cells (16 KiB SMEM) + prefetch next tile's FP16 words in registers:
        // cuts barriers from 3 -> 1 per 8 cells while preserving exact cell order (0-ULP)!
        __shared__ float sm_k[2][8][kDfHeadDim];
        __shared__ float sm_v[2][8][kDfHeadDim];

        auto load_cell_raw = [&](int p, uint2& ku, uint2& vu) {
            const int rcell = p % kDfRingCap;
            const size_t roff = (static_cast<size_t>(rcell) * kDfKvHeads + kvh) * kDfHeadDim + lane * 4;
            ku = *reinterpret_cast<const uint2*>(k_ring_base + roff);
            vu = *reinterpret_cast<const uint2*>(v_ring_base + roff);
        };
        auto unpack_store = [&](int st, uint2 ku, uint2 vu) {
            *reinterpret_cast<float4*>(&sm_k[st][g][lane * 4]) = make_float4(
                fp16_bits_to_f32(static_cast<uint16_t>(ku.x & 0xffffu)),
                fp16_bits_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                fp16_bits_to_f32(static_cast<uint16_t>(ku.y & 0xffffu)),
                fp16_bits_to_f32(static_cast<uint16_t>(ku.y >> 16)));
            *reinterpret_cast<float4*>(&sm_v[st][g][lane * 4]) = make_float4(
                fp16_bits_to_f32(static_cast<uint16_t>(vu.x & 0xffffu)),
                fp16_bits_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                fp16_bits_to_f32(static_cast<uint16_t>(vu.y & 0xffffu)),
                fp16_bits_to_f32(static_cast<uint16_t>(vu.y >> 16)));
        };

        uint2 ku_cur{}, vu_cur{};
        if (p_start + g < p_end) load_cell_raw(p_start + g, ku_cur, vu_cur);

        int stage = 0;
        for (int p0 = p_start; p0 < p_end; p0 += 8, stage ^= 1) {
            const int batch = min(8, p_end - p0);
            if (g < batch) unpack_store(stage, ku_cur, vu_cur);
            __syncthreads();

            // Issue next 8-cell FP16 loads into registers BEFORE running softmax on `stage`!
            const int p_next = p0 + 8;
            if (p_next + g < p_end) load_cell_raw(p_next + g, ku_cur, vu_cur);

            #pragma unroll 2
            for (int b = 0; b < batch; ++b) {
                const float4 kv = *reinterpret_cast<const float4*>(&sm_k[stage][b][lane * 4]);
                float dot = fmaf(q4.x, kv.x, fmaf(q4.y, kv.y, fmaf(q4.z, kv.z, q4.w * kv.w)));
                dot = warp_sum_f32(dot);
                const float score   = dot * scale;
                const float new_max = fmaxf(m_max, score);
                const float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
                const float prob    = expf(score - new_max);
                l_sum = fmaf(l_sum, alpha, prob);
                const float4 vv = *reinterpret_cast<const float4*>(&sm_v[stage][b][lane * 4]);
                o_acc.x = fmaf(o_acc.x, alpha, prob * vv.x);
                o_acc.y = fmaf(o_acc.y, alpha, prob * vv.y);
                o_acc.z = fmaf(o_acc.z, alpha, prob * vv.z);
                o_acc.w = fmaf(o_acc.w, alpha, prob * vv.w);
                m_max = new_max;
            }
        }
    } else {
        __shared__ float sm_k[8][kDfHeadDim];
        __shared__ float sm_v[8][kDfHeadDim];
        __shared__ uint8_t sm_valid[8];

        for (int p0 = p_start; p0 < p_end; p0 += 8) {
            const int batch = min(8, p_end - p0);
            if (tid < batch) {
                const int p = p0 + tid;
                bool vis = true;
                if (p >= base_pos) {
                    const int j = p - base_pos;
                    vis = (j >= 0 && j < 64) && (((tmask >> j) & 1ULL) != 0ULL);
                }
                sm_valid[tid] = vis ? 1 : 0;
            }
            __syncthreads();

            if (g < batch && sm_valid[g]) {
                const int p = p0 + g;
                const int rcell = p % kDfRingCap;
                const size_t roff = (static_cast<size_t>(rcell) * kDfKvHeads + kvh) * kDfHeadDim + lane * 4;
                const uint2 ku = *reinterpret_cast<const uint2*>(k_ring_base + roff);
                const uint2 vu = *reinterpret_cast<const uint2*>(v_ring_base + roff);
                *reinterpret_cast<float4*>(&sm_k[g][lane * 4]) = make_float4(
                    fp16_bits_to_f32(static_cast<uint16_t>(ku.x & 0xffffu)),
                    fp16_bits_to_f32(static_cast<uint16_t>(ku.x >> 16)),
                    fp16_bits_to_f32(static_cast<uint16_t>(ku.y & 0xffffu)),
                    fp16_bits_to_f32(static_cast<uint16_t>(ku.y >> 16)));
                *reinterpret_cast<float4*>(&sm_v[g][lane * 4]) = make_float4(
                    fp16_bits_to_f32(static_cast<uint16_t>(vu.x & 0xffffu)),
                    fp16_bits_to_f32(static_cast<uint16_t>(vu.x >> 16)),
                    fp16_bits_to_f32(static_cast<uint16_t>(vu.y & 0xffffu)),
                    fp16_bits_to_f32(static_cast<uint16_t>(vu.y >> 16)));
            }
            __syncthreads();

            for (int b = 0; b < batch; ++b) {
                if (!sm_valid[b]) continue;
                const float4 kv = *reinterpret_cast<const float4*>(&sm_k[b][lane * 4]);
                float dot = fmaf(q4.x, kv.x, fmaf(q4.y, kv.y, fmaf(q4.z, kv.z, q4.w * kv.w)));
                dot = warp_sum_f32(dot);
                const float score   = dot * scale;
                const float new_max = fmaxf(m_max, score);
                const float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
                const float prob    = expf(score - new_max);
                l_sum = fmaf(l_sum, alpha, prob);
                const float4 vv = *reinterpret_cast<const float4*>(&sm_v[b][lane * 4]);
                o_acc.x = fmaf(o_acc.x, alpha, prob * vv.x);
                o_acc.y = fmaf(o_acc.y, alpha, prob * vv.y);
                o_acc.z = fmaf(o_acc.z, alpha, prob * vv.z);
                o_acc.w = fmaf(o_acc.w, alpha, prob * vv.w);
                m_max = new_max;
            }
            __syncthreads();
        }
    }

    *reinterpret_cast<float4*>(part_o + split_idx * kDfHeadDim + lane * 4) = o_acc;
    if (lane == 0) {
        part_m[split_idx] = m_max;
        part_l[split_idx] = l_sum;
    }
}

// ----------------------------------------------------------------------------
// 2c. DFlash2 Exact Online Softmax Split-KV Merge Kernel
//     Grid = (kDfHeads = 16, B), Block = 128 threads
// ----------------------------------------------------------------------------
template <int Splits = kDfDecodeSplits>
__global__ void __launch_bounds__(128) df_window_merge_kernel(
    const float* __restrict__ part_o, // [B, Splits, 16, 128]
    const float* __restrict__ part_m, // [B, Splits, 16]
    const float* __restrict__ part_l, // [B, Splits, 16]
    float* __restrict__ d_attn_out,   // [B, 16, 128] = [B, 2048]
    int B
) {
    pdl_wait();
    pdl_launch_dependents();
    const int qh = blockIdx.x;
    const int t  = blockIdx.y;
    const int d  = threadIdx.x; // 0..127
    if (t >= B || qh >= kDfHeads) return;

    float g_max = -FLT_MAX;
    #pragma unroll
    for (int sp = 0; sp < Splits; ++sp) {
        const size_t sidx = (static_cast<size_t>(t) * Splits + sp) * kDfHeads + qh;
        const float l = part_l[sidx];
        if (l > 0.0f) g_max = fmaxf(g_max, part_m[sidx]);
    }

    if (g_max == -FLT_MAX) {
        d_attn_out[(static_cast<size_t>(t) * kDfHeads + qh) * kDfHeadDim + d] = 0.0f;
        return;
    }

    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < Splits; ++sp) {
        const size_t sidx = (static_cast<size_t>(t) * Splits + sp) * kDfHeads + qh;
        const float l = part_l[sidx];
        if (l <= 0.0f) continue;
        const float w = expf(part_m[sidx] - g_max);
        g_l = fmaf(l, w, g_l);
        g_o = fmaf(part_o[sidx * kDfHeadDim + d], w, g_o);
    }

    d_attn_out[(static_cast<size_t>(t) * kDfHeads + qh) * kDfHeadDim + d] = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
}

} // namespace

// ============================================================================
// Public DFlash2 Kernel Launchers
// ============================================================================

void launch_df_kv_commit(
    const DFlash2LayerWeights& w,
    int df_layer_idx,
    AttnStatePool* pool,
    int slot,
    int pos0,
    const int32_t* d_pos0,
    int M,
    const float* d_k_ctx,
    const float* d_v_ctx,
    cudaStream_t stream,
    const int32_t* d_accepted, const int32_t* d_slots, const int32_t* d_positions
) {
    if (!pool || M <= 0 || df_layer_idx < 0 || df_layer_idx >= kDfLayers ||
        slot < 0 || slot >= pool->cfg.max_slots) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(kDfKvHeads));
    launch_pdl(grid, kDfHeadDim, stream, df_kv_commit_kernel,
        pool->view, df_layer_idx, slot, pos0, d_pos0, M, w.k_norm_bf16, d_k_ctx, d_v_ctx, d_accepted, d_slots, d_positions);
}

void launch_df_kv_commit5(const DFlash2Weights& df, AttnStatePool* pool, int slot, int pos0, int rows,
                          const float* k, const float* v, cudaStream_t stream,
                          const int32_t* accepted, const int32_t* slots, const int32_t* positions) {
    if (!pool || rows <= 0 || rows > 16 || !k || !v) return;
    if (accepted ? (!slots || !positions) : (slot < 0 || slot >= pool->cfg.max_slots)) return;
    DfKvNorms norms{};
    for (int l = 0; l < kDfLayers; ++l) norms.layers[l] = df.layers[l].k_norm_bf16;
    launch_pdl(dim3(rows, kDfKvHeads, kDfLayers), kDfHeadDim, stream, df_kv_commit5_kernel,
               pool->view, norms, slot, pos0, rows, k, v, accepted, slots, positions);
}

void launch_df_draft_attn(
    const DFlash2LayerWeights& w,
    int df_layer_idx,
    AttnStatePool* pool,
    int slot,
    int pos0,
    const int32_t* d_pos0,
    int B,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const uint64_t* d_tree_mask,
    float* d_attn_out,
    cudaStream_t stream,
    const int32_t* d_slots, int block_rows
) {
    if (!d_slots) block_rows = B;
    if (block_rows <= 0 || B % block_rows || (d_slots && (!d_pos0 || B > kMaxTreeNodes))) return;
    if (!pool || B <= 0 || df_layer_idx < 0 || df_layer_idx >= kDfLayers ||
        slot < 0 || slot >= pool->cfg.max_slots) {
        return;
    }
    AttnPoolDeviceView& pv = pool->view;
    // Reuse pool scratch buffers (`d_scratch_q` holds up to 4096 x 16 x 256 floats, easily fits B x 16 x 128;
    // `d_scratch_split_{o,m,l}` holds max(max_tree_nodes, 64) x 32 x 16 x 256, easily fits B x 16 x 16 x 128!)
    float* d_q_rot = pv.d_scratch_q;
    float* part_o  = pv.d_scratch_split_o;
    float* part_m  = pv.d_scratch_split_m;
    float* part_l  = pv.d_scratch_split_l;

    // 1. Q & KV RMSNorm + NeoX-128 RoPE + Ring Write
    const dim3 prep_grid(static_cast<unsigned>(B), static_cast<unsigned>(kDfHeads + kDfKvHeads));
    launch_pdl(prep_grid, kDfHeadDim, stream, df_qk_prepare_kernel,
        pv, df_layer_idx, slot, pos0, d_pos0, B, d_slots, block_rows, w.q_norm_bf16, w.k_norm_bf16, d_q, d_k, d_v, d_q_rot);

    // 2. Split-KV Causal Window (2048) GQA Flash-Decoding (4 splits uniformly across all B so 1-slot & batched match bitwise!)
    constexpr int kFastSplits = 4;
    const dim3 split_block(32, kDfGqaGroup); // 256 threads
    const dim3 split_grid(kFastSplits, static_cast<unsigned>(kDfKvHeads), static_cast<unsigned>(B));
    const auto split_k = d_tree_mask ? df_window_splitk_kernel<kFastSplits, true>
                                     : df_window_splitk_kernel<kFastSplits, false>;
    launch_pdl(split_grid, split_block, stream, split_k,
        pv, df_layer_idx, slot, pos0, d_pos0, B, d_slots, block_rows, d_q_rot, d_tree_mask, part_o, part_m, part_l);
    const dim3 merge_grid(static_cast<unsigned>(kDfHeads), static_cast<unsigned>(B));
    launch_pdl(merge_grid, kDfHeadDim, stream, df_window_merge_kernel<kFastSplits>,
        part_o, part_m, part_l, d_attn_out, B);
}

} // namespace sf::kernels
