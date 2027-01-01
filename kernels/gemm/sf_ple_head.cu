// kernels/gemm/sf_ple_head.cu — Layer-1 PLE (IQ4_NL 3-Gram Hash + Tree Dilated-3 Conv), 248K Q8_0 LM Head & DFlash2 Selector

#include "sf_gemm_common.cuh"
#include "sf_pdl.cuh"
#include <type_traits>
#include <climits>

namespace sf::kernels {

#ifdef SF_DIRECT
using DraftHalf = _Float16;
#else
using DraftHalf = __half;
#endif

namespace {

using namespace gemm_internal;

// ===========================================================================
// PART 1: Layer-1 PLE (Per-Layer N-Gram Embedding + Gated Dilated-3 Causal Conv)
// ===========================================================================
__constant__ int8_t kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
__constant__ uint64_t kDevPleMult[3] = {
    23703573157769ULL, 20109073645365ULL, 8052911324071ULL
};
__constant__ uint64_t kDevPleVocab[16] = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};
__constant__ uint64_t kDevPleOff[16] = {
    0ULL,         10000019ULL,  20000098ULL,  30000201ULL,
    40000322ULL,  50000461ULL,  60000602ULL,  70000771ULL,
    80000960ULL,  90001183ULL,  100001412ULL, 110001659ULL,
    120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
};

__device__ __forceinline__ int ple_get_parent(int m_abs, const int32_t* d_parent_idx, const int32_t* d_seq_slots) {
    if (d_parent_idx != nullptr) {
        return d_parent_idx[m_abs];
    }
    if (d_seq_slots != nullptr) {
        return (m_abs > 0 && d_seq_slots[m_abs] == d_seq_slots[m_abs - 1]) ? (m_abs - 1) : -1;
    }
    return m_abs - 1;
}

__device__ __forceinline__ uint4 ple_pack_bf16_hilo(float4 v) {
    const __nv_bfloat162 hi0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi1 = __floats2bfloat162_rn(v.z, v.w);
    const float2 f0 = __bfloat1622float2(hi0);
    const float2 f1 = __bfloat1622float2(hi1);
    const __nv_bfloat162 lo0 = __floats2bfloat162_rn(v.x - f0.x, v.y - f0.y);
    const __nv_bfloat162 lo1 = __floats2bfloat162_rn(v.z - f1.x, v.w - f1.y);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&lo0),
                      *reinterpret_cast<const uint32_t*>(&lo1),
                      *reinterpret_cast<const uint32_t*>(&hi0),
                      *reinterpret_cast<const uint32_t*>(&hi1));
}

// Grid: cur_m, Block: 256 threads (16 heads * 16 threads/head; each thread decodes 4 blocks * 2 split-16 values = 8 floats!)
__global__ __launch_bounds__(256)
void ple_ngram_gather_iq4nl_kernel(const uint8_t* __restrict__ table_iq4nl,
                                   uint64_t table_rows,
                                   const int32_t* __restrict__ d_token_ids,
                                   const int32_t* __restrict__ d_prev2_ids,
                                   const int32_t* __restrict__ d_parent_idx,
                                   const int32_t* __restrict__ d_seq_slots,
                                   const uint8_t* __restrict__ d_active_row,
                                   float* __restrict__ out_emb,
                                   uint4* __restrict__ out_bf16_x,
                                   int m_offset, int cur_m) {
    pdl_wait();
    pdl_launch_dependents();
    const int ml   = static_cast<int>(blockIdx.x);
    if (ml >= cur_m) return;
    const int m_abs = m_offset + ml;
    const int tid   = static_cast<int>(threadIdx.x);
    const int head  = tid >> 4; // 0..15
    const int j     = tid & 15; // 0..15

    __shared__ float sm_emb[kHiddenSize];
    float* dst_row = out_emb + static_cast<size_t>(ml) * kHiddenSize;

    const bool inactive = (d_active_row != nullptr && d_active_row[m_abs] == 0);
    if (inactive) {
        if (!out_bf16_x) {
            for (int i = tid; i < kHiddenSize; i += 256) dst_row[i] = 0.0f;
            return;
        }
        *reinterpret_cast<float4*>(sm_emb + tid * 8)     = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(sm_emb + tid * 8 + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
        int32_t c0 = d_token_ids[m_abs];
        if (c0 < 0 || c0 >= kVocabSize) c0 = 0;

        int32_t prev1 = -1, prev2 = -1;
        if (d_prev2_ids != nullptr) {
            prev1 = d_prev2_ids[m_abs * 2 + 1]; // newest predecessor (t - 1)
            prev2 = d_prev2_ids[m_abs * 2 + 0]; // older predecessor  (t - 2)
        } else {
            const int p1 = ple_get_parent(m_abs, d_parent_idx, d_seq_slots);
            if (p1 >= 0) {
                prev1 = d_token_ids[p1];
                const int p2 = ple_get_parent(p1, d_parent_idx, d_seq_slots);
                if (p2 >= 0) prev2 = d_token_ids[p2];
            }
        }

        // Exact Basalt ngram.cpp:94 EOS boundary cut rule: cut sets ctx[s] = kPleEosTokenId (248044), NEVER -1!
        bool cut = false;
        int32_t c1 = prev1;
        if (cut || c1 < 0 || c1 >= kVocabSize || c1 == kPleEosTokenId) {
            cut = true;
            c1  = kPleEosTokenId;
        }
        int32_t c2 = prev2;
        if (cut || c2 < 0 || c2 >= kVocabSize || c2 == kPleEosTokenId) {
            cut = true;
            c2  = kPleEosTokenId;
        }

        uint64_t mixed = (static_cast<uint64_t>(static_cast<uint32_t>(c0)) * kDevPleMult[0])
                       ^ (static_cast<uint64_t>(static_cast<uint32_t>(c1)) * kDevPleMult[1]);
        if (head >= kPleHeadsPerNgram) {
            mixed ^= (static_cast<uint64_t>(static_cast<uint32_t>(c2)) * kDevPleMult[2]);
        }
        uint64_t row_idx = (mixed % kDevPleVocab[head]) + kDevPleOff[head];
        if (row_idx >= table_rows) row_idx %= table_rows;

        const uint8_t* row_bytes = table_iq4nl + row_idx * kPleRowBytes; // 72 B = 4 x 18B BlockIq4Nl
        float* head_dst = out_bf16_x ? (sm_emb + head * kPleHeadDim) : (dst_row + head * kPleHeadDim);

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t* bp = row_bytes + b * sizeof(BlockIq4Nl);
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(bp);
            const float d = fp16_bits_to_f32(d_bits);
            const uint8_t qb = bp[2 + j];
            head_dst[b * 32 + j]      = d * static_cast<float>(kIq4NlLut[qb & 0x0Fu]);
            head_dst[b * 32 + 16 + j] = d * static_cast<float>(kIq4NlLut[qb >> 4]);
        }
        if (!out_bf16_x) return;
    }

    __syncthreads();
    const float4 v0 = *reinterpret_cast<const float4*>(sm_emb + tid * 8);
    const float4 v1 = *reinterpret_cast<const float4*>(sm_emb + tid * 8 + 4);
    *reinterpret_cast<float4*>(dst_row + tid * 8)     = v0;
    *reinterpret_cast<float4*>(dst_row + tid * 8 + 4) = v1;

    const uint4 p0 = ple_pack_bf16_hilo(v0);
    const uint4 p1 = ple_pack_bf16_hilo(v1);
    const int mt = ml >> 3;
    const int g0 = ml & 7;
    const int kb = tid >> 1;
    const int c0 = (tid & 1) * 2;
    const int g_end = (ml == cur_m - 1) ? 8 : (g0 + 1);
    for (int g = g0; g < g_end; ++g) {
        out_bf16_x[(mt * (kHiddenSize / 16) + kb) * 32 + g * 4 + c0]     = p0;
        out_bf16_x[(mt * (kHiddenSize / 16) + kb) * 32 + g * 4 + c0 + 1] = p1;
    }
}

// Fused swizzled BF16 PLE Key [8192, 2048] + Value [2048, 2048] projection (0-ULP identical to bf16_mma_hilo_kernel<1,1>).
// 160 CTAs x 4 warps = 640 warps; shares pre-packed hi/lo BF16 activation fragments in SMEM across 4 warps.
template<int MT>
__global__ __launch_bounds__(128)
void ple_bf16_kv_swiz_kernel(const uint4* __restrict__ w_key,
                             const uint4* __restrict__ w_val,
                             const uint4* packed_x,
                             float* __restrict__ y_key,
                             float* __restrict__ y_val,
                             int M) {
    static_assert(MT == 1 || MT == 2);
    constexpr int kKeyTiles = kHcDim / 16;      // 512
    constexpr int kValTiles = kHiddenSize / 16; // 128
    constexpr int kKSteps   = kHiddenSize / 16; // 128
    constexpr int kChunk    = MT == 1 ? 32 : 16;

    __shared__ __align__(16) uint4 sm_x[MT][kChunk][32];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;

    const int rt = static_cast<int>(blockIdx.x) * 4 + warp;
    const bool is_key = rt < kKeyTiles;
    const int local_rt = is_key ? rt : (rt - kKeyTiles);
    const uint4* w_ptr = is_key ? w_key : w_val;
    float* y_ptr       = is_key ? y_key : y_val;
    const int out_rows = is_key ? kHcDim : kHiddenSize;

    // Overlap immutable weight L2 prefetch with ple_ngram_gather_iq4nl_kernel.
    if (rt < kKeyTiles + kValTiles) {
        const size_t base_tile = static_cast<size_t>(local_rt) * kKSteps;
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            if ((lane & 7) == 0)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(w_ptr + (base_tile + kb) * 32 + lane));
        }
    }
    pdl_wait();
    pdl_launch_dependents();

    float acc[MT][4] = {};
    for (int base = 0; base < kKSteps; base += kChunk) {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int i = warp; i < kChunk; i += 4) {
                cp_async16_cg(&sm_x[mt][i][lane],
                              packed_x + (mt * kKSteps + base + i) * 32 + lane);
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        if (rt < kKeyTiles + kValTiles) {
            const size_t base_tile = static_cast<size_t>(local_rt) * kKSteps + base;
            #pragma unroll 4
            for (int i = 0; i < kChunk; ++i) {
                const uint4 a = ld_cs_v4(w_ptr + (base_tile + i) * 32 + lane);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint4 b = sm_x[mt][i][lane];
                    mma_bf16_m16n8k16(acc[mt], a.x, a.y, a.z, a.w, b.x, b.y);
                    mma_bf16_m16n8k16(acc[mt], a.x, a.y, a.z, a.w, b.z, b.w);
                }
            }
        }
        __syncthreads();
    }

    if (rt < kKeyTiles + kValTiles) {
        const int r0 = local_rt * 16 + g;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int m = mt * 8 + c * 2 + i;
                if (m < M) {
                    y_ptr[static_cast<size_t>(m) * out_rows + r0]     = acc[mt][i];
                    y_ptr[static_cast<size_t>(m) * out_rows + r0 + 8] = acc[mt][i + 2];
                }
            }
        }
    }
}

// Per-Stream Key/Query RMSNorm + Signed-Sqrt Gate + Broadcast + Conv-RMSNorm
// Grid: (kHcCount = 4, cur_m), Block: 256 threads (8 floats per thread = 2048!)
__global__ __launch_bounds__(256)
void ple_norm_gate_prep_kernel(float* __restrict__ key_8192_to_gated, // in: raw key [cur_m, 8192]; out: gated [cur_m, 8192]
                               const float* __restrict__ val_2048,
                               const float* __restrict__ R_8192,
                               const float* __restrict__ norm_key_w,
                               const float* __restrict__ norm_query_w,
                               const float* __restrict__ norm_conv_w,
                               float* __restrict__ out_norm_g,        // [M_or_chunk, 8192]
                               const uint8_t* __restrict__ d_active_row,
                               int m_offset, int cur_m) {
    __shared__ float smem_red[8][3]; // [warp][0=sq_k, 1=sq_q, 2=dot_or_sq_g]
    __shared__ float smem_inv_k, smem_inv_q, smem_gate, smem_inv_g;

    const int c     = static_cast<int>(blockIdx.x); // 0..3
    const int ml    = static_cast<int>(blockIdx.y); // 0..cur_m-1
    if (c >= kHcCount || ml >= cur_m) return;
    const int m_abs = m_offset + ml;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* k_stream  = key_8192_to_gated + (static_cast<size_t>(ml) * kHcCount + c) * kHiddenSize;
    float* ng_stream = out_norm_g        + (static_cast<size_t>(ml) * kHcCount + c) * kHiddenSize;

    // Only immutable normalization weights are independent of the projection.
    const float4* wk = reinterpret_cast<const float4*>(norm_key_w   + c * kHiddenSize);
    const float4* wq = reinterpret_cast<const float4*>(norm_query_w + c * kHiddenSize);
    const float4 wk0 = wk[2 * tid], wk1 = wk[2 * tid + 1];
    const float4 wq0 = wq[2 * tid], wq1 = wq[2 * tid + 1];
    pdl_wait();
    pdl_launch_dependents();

    if (d_active_row != nullptr && d_active_row[m_abs] == 0) {
        for (int d = tid; d < kHiddenSize; d += 256) {
            k_stream[d]  = 0.0f;
            ng_stream[d] = 0.0f;
        }
        return;
    }

    const float* r_stream = R_8192   + (static_cast<size_t>(ml) * kHcCount + c) * kHiddenSize;
    const float* v_row    = val_2048 + static_cast<size_t>(ml) * kHiddenSize;
    const float* wc       = norm_conv_w  + c * kHiddenSize;

    const float4 k0 = *reinterpret_cast<const float4*>(k_stream + tid * 8);
    const float4 k1 = *reinterpret_cast<const float4*>(k_stream + tid * 8 + 4);
    const float4 q0 = *reinterpret_cast<const float4*>(r_stream + tid * 8);
    const float4 q1 = *reinterpret_cast<const float4*>(r_stream + tid * 8 + 4);

    float sq_k = (k0.x*k0.x + k0.y*k0.y + k0.z*k0.z + k0.w*k0.w) + (k1.x*k1.x + k1.y*k1.y + k1.z*k1.z + k1.w*k1.w);
    float sq_q = (q0.x*q0.x + q0.y*q0.y + q0.z*q0.z + q0.w*q0.w) + (q1.x*q1.x + q1.y*q1.y + q1.z*q1.z + q1.w*q1.w);
    sq_k = warp_reduce_sum(sq_k);
    sq_q = warp_reduce_sum(sq_q);
    if (lane == 0) {
        smem_red[warp][0] = sq_k;
        smem_red[warp][1] = sq_q;
    }
    __syncthreads();

    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tk += smem_red[w][0]; tq += smem_red[w][1]; }
        smem_inv_k = rsqrtf(tk * (1.0f / static_cast<float>(kHiddenSize)) + kRmsEps);
        smem_inv_q = rsqrtf(tq * (1.0f / static_cast<float>(kHiddenSize)) + kRmsEps);
    }
    __syncthreads();

    const float inv_k = smem_inv_k;
    const float inv_q = smem_inv_q;

    float dot = ((k0.x * inv_k * wk0.x) * (q0.x * inv_q * wq0.x))
              + ((k0.y * inv_k * wk0.y) * (q0.y * inv_q * wq0.y))
              + ((k0.z * inv_k * wk0.z) * (q0.z * inv_q * wq0.z))
              + ((k0.w * inv_k * wk0.w) * (q0.w * inv_q * wq0.w))
              + ((k1.x * inv_k * wk1.x) * (q1.x * inv_q * wq1.x))
              + ((k1.y * inv_k * wk1.y) * (q1.y * inv_q * wq1.y))
              + ((k1.z * inv_k * wk1.z) * (q1.z * inv_q * wq1.z))
              + ((k1.w * inv_k * wk1.w) * (q1.w * inv_q * wq1.w));
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem_red[warp][2] = dot;
    __syncthreads();

    if (tid == 0) {
        float sum_dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum_dot += smem_red[w][2];
        // Exact Basalt gate_kernel math: s = sum * rsqrt(2048); sign = (s > 0) - (s < 0); mag = sqrt(max(|s|, 1e-6)); sigmoid(sign * mag)
        const float s    = sum_dot * rsqrtf(static_cast<float>(kHiddenSize));
        const float mag  = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = static_cast<float>((s > 0.0f) - (s < 0.0f));
        smem_gate = 1.0f / (1.0f + expf(-(sign * mag)));
    }
    __syncthreads();

    const float gate = smem_gate;
    const float4 v0 = *reinterpret_cast<const float4*>(v_row + tid * 8);
    const float4 v1 = *reinterpret_cast<const float4*>(v_row + tid * 8 + 4);

    float4 g0, g1;
    g0.x = v0.x * gate; g0.y = v0.y * gate; g0.z = v0.z * gate; g0.w = v0.w * gate;
    g1.x = v1.x * gate; g1.y = v1.y * gate; g1.z = v1.z * gate; g1.w = v1.w * gate;
    *reinterpret_cast<float4*>(k_stream + tid * 8)     = g0;
    *reinterpret_cast<float4*>(k_stream + tid * 8 + 4) = g1;

    float sq_g = (g0.x*g0.x + g0.y*g0.y + g0.z*g0.z + g0.w*g0.w) + (g1.x*g1.x + g1.y*g1.y + g1.z*g1.z + g1.w*g1.w);
    sq_g = warp_reduce_sum(sq_g);
    if (lane == 0) smem_red[warp][2] = sq_g;
    __syncthreads();

    if (tid == 0) {
        float tg = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tg += smem_red[w][2];
        smem_inv_g = rsqrtf(tg * (1.0f / static_cast<float>(kHiddenSize)) + kRmsEps);
    }
    __syncthreads();

    const float inv_g = smem_inv_g;
    const float4 wc0 = *reinterpret_cast<const float4*>(wc + tid * 8);
    const float4 wc1 = *reinterpret_cast<const float4*>(wc + tid * 8 + 4);

    float4 n0, n1;
    n0.x = (g0.x * inv_g) * wc0.x; n0.y = (g0.y * inv_g) * wc0.y;
    n0.z = (g0.z * inv_g) * wc0.z; n0.w = (g0.w * inv_g) * wc0.w;
    n1.x = (g1.x * inv_g) * wc1.x; n1.y = (g1.y * inv_g) * wc1.y;
    n1.z = (g1.z * inv_g) * wc1.z; n1.w = (g1.w * inv_g) * wc1.w;

    *reinterpret_cast<float4*>(ng_stream + tid * 8)     = n0;
    *reinterpret_cast<float4*>(ng_stream + tid * 8 + 4) = n1;
}

// Tree-Aware 4-Tap Dilated-3 (t-9, t-6, t-3, t) Causal Conv1d + SiLU + Residual Update to R
__global__ __launch_bounds__(256)
void ple_tree_conv_residual_kernel(const float* __restrict__ all_norm_g, // [M_base_count, 8192]
                                   int norm_base_offset,                  // 0 when d_ple_norm_out != nullptr, else m_offset
                                   const float* __restrict__ chunk_gated, // [cur_m, 8192]
                                   const float* __restrict__ d_ple_hist,  // [slots, 8192, 9]
                                   const uint16_t* __restrict__ conv1d_f16, // [8192, 4]
                                   const int32_t* __restrict__ d_parent_idx,
                                   const int32_t* __restrict__ d_seq_slots,
                                   const uint8_t* __restrict__ d_active_row,
                                   float* __restrict__ d_R_inout,         // full [M, 8192]
                                   int m_offset, int cur_m) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int total = cur_m * kHcDim;
    if (idx >= total) return;

    const int ml    = idx / kHcDim;
    const int c     = idx - ml * kHcDim;
    const int m_abs = m_offset + ml;

    const uint16_t* w = conv1d_f16 + c * 4;
    const uint16_t w4[4] = {w[0], w[1], w[2], w[3]};
    pdl_wait();
    pdl_launch_dependents();

    if (d_active_row != nullptr && d_active_row[m_abs] == 0) return;

    const int slot = (d_seq_slots != nullptr) ? d_seq_slots[m_abs] : 0;
    const float* slot_hist = d_ple_hist ? (d_ple_hist + static_cast<size_t>(slot) * kHcDim * kPleHistoryRows + c * kPleHistoryRows) : nullptr;

    // Resolve the 3 past taps at lags 9 (k=0), 6 (k=1), 3 (k=2), plus current tap lag 0 (k=3)
    auto read_lag = [&](int lag) -> float {
        if (lag == 0) {
            return all_norm_g[static_cast<size_t>(m_abs - norm_base_offset) * kHcDim + c];
        }
        int cur = m_abs;
        for (int s = 1; s <= lag; ++s) {
            const int p = ple_get_parent(cur, d_parent_idx, d_seq_slots);
            if (p >= norm_base_offset) {
                cur = p;
            } else {
                // Crossed into committed history! Remaining steps into history = lag - s + 1 (1 -> t-1 = hist[8], 9 -> t-9 = hist[0])
                const int rem = lag - s + 1;
                const int h_idx = kPleHistoryRows - rem;
                return (slot_hist != nullptr && h_idx >= 0 && h_idx < kPleHistoryRows) ? slot_hist[h_idx] : 0.0f;
            }
        }
        return all_norm_g[static_cast<size_t>(cur - norm_base_offset) * kHcDim + c];
    };

    const float x0 = read_lag(9);
    const float x1 = read_lag(6);
    const float x2 = read_lag(3);
    const float x3 = read_lag(0);

    float sum = __fmul_rn(x0, fp16_bits_to_f32(w4[0]));
    sum = __fadd_rn(sum, __fmul_rn(x1, fp16_bits_to_f32(w4[1])));
    sum = __fadd_rn(sum, __fmul_rn(x2, fp16_bits_to_f32(w4[2])));
    sum = __fadd_rn(sum, __fmul_rn(x3, fp16_bits_to_f32(w4[3])));

    const float act   = fast_silu(sum);
    const float gated = chunk_gated[static_cast<size_t>(ml) * kHcDim + c];
    float* r_elem     = d_R_inout + static_cast<size_t>(m_abs) * kHcDim + c;
    *r_elem = __fadd_rn(*r_elem, __fadd_rn(gated, act));
}

// Auto-advance d_ple_hist in non-speculative mode (when d_ple_norm_out == nullptr)
__global__ __launch_bounds__(256)
void ple_advance_hist_direct_kernel(float* __restrict__ d_ple_hist,
                                    const float* __restrict__ chunk_norm_g,
                                    const int32_t* __restrict__ d_seq_slots,
                                    const uint8_t* __restrict__ d_active_row,
                                    int m_offset, int cur_m) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= kHcDim) return;

    // Common single-slot prefill/decode fast path when d_seq_slots == nullptr:
    if (d_seq_slots == nullptr) {
        int active_list[9];
        int n_found = 0;
        for (int ml = cur_m - 1; ml >= 0 && n_found < kPleHistoryRows; --ml) {
            if (!d_active_row || d_active_row[m_offset + ml] != 0) {
                active_list[n_found++] = ml;
            }
        }
        if (n_found == 0) return;

        float* h_row = d_ple_hist + c * kPleHistoryRows;
        float old_h[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) old_h[i] = h_row[i];

        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            const int from_end = 8 - i; // 0 = newest (active_list[0]), 1 = active_list[1], ...
            if (from_end < n_found) {
                h_row[i] = chunk_norm_g[static_cast<size_t>(active_list[from_end]) * kHcDim + c];
            } else {
                h_row[i] = old_h[i + n_found];
            }
        }
        return;
    }

    // Multi-slot continuous batching path: advance sequentially across ml = 0..cur_m-1
    for (int ml = 0; ml < cur_m; ++ml) {
        if (d_active_row && d_active_row[m_offset + ml] == 0) continue;
        const int slot = d_seq_slots[m_offset + ml];
        float* h_row = d_ple_hist + (static_cast<size_t>(slot) * kHcDim + c) * kPleHistoryRows;
        #pragma unroll
        for (int i = 0; i < 8; ++i) h_row[i] = h_row[i + 1];
        h_row[8] = chunk_norm_g[static_cast<size_t>(ml) * kHcDim + c];
    }
}

// O(1) Speculative Tree Commit Kernel (`launch_ple_commit`, 100% CUDA-Graph safe!)
__global__ __launch_bounds__(256)
void ple_commit_kernel(float* __restrict__ slot_hist,
                       const float* __restrict__ d_ple_norm_out,
                       const int32_t* __restrict__ d_accepted_indices,
                       const int32_t* __restrict__ d_n_accepted,
                       int n_accepted_host) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= kHcDim) return;

    const int n_acc = (n_accepted_host >= 0) ? n_accepted_host : (d_n_accepted ? (*d_n_accepted) : 0);
    if (n_acc <= 0) return;

    float* h_row = slot_hist + c * kPleHistoryRows;
    float old_h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) old_h[i] = h_row[i];

    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int from_end = 8 - i; // 0 = newest accepted token (n_acc - 1)
        if (from_end < n_acc) {
            const int tree_idx = d_accepted_indices[n_acc - 1 - from_end];
            h_row[i] = d_ple_norm_out[static_cast<size_t>(tree_idx) * kHcDim + c];
        } else {
            h_row[i] = old_h[i + n_acc];
        }
    }
}

// ===========================================================================
// PART 2: Fused 248,320-Row Q8_0 LM-Head Argmax & Top-K Log-Softmax Kernels
// ===========================================================================
// Each warp computes one 16-row Q8_0 tile with the same ordered, scaled
// m16n8k32 reductions used in launch_lm_head_logits. Stage each activation
// fragment once in a warp-friendly layout shared by all vocabulary tiles.
// The small activation buffer stays hot in L1 while weight loads stream.
struct HeadInputTile {
    uint2 qs[32];       // one B fragment for each lane
    float2 d[4];        // activation scales, one pair per lane in a group
};
static_assert(kHeadBatchRows <= kWorkspaceChunkM && kHeadBatchRows % 32 == 0);
static_assert((kHeadBatchRows / 8) * kMaxQ8BlocksPerRow * sizeof(HeadInputTile) <=
              kWorkspaceChunkM * kMaxQ8Cols * sizeof(uint16_t));

__global__ void pack_head_inputs(const SfQ8_1* __restrict__ q8,
                                 HeadInputTile* __restrict__ tiles,
                                 int num_kb, int m_count, int n, TargetBoundsPass* pass) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Keep graph edges between kernels. All other fields are overwritten
    // by the seed reduction and the exact row scorer on every pass.
    if (pass && i < m_count) {
        if (!i) pass->full = 0;
        pass->count[i] = 0;
    }
    if (i >= n) return;
    const int m = i / num_kb;
    const int kb = i - m * num_kb;
    HeadInputTile& b = tiles[(m >> 3) * num_kb + kb];
    const int group = m & 7;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        b.qs[group * 4 + t] = m < m_count
            ? make_uint2(q8[i].qs[t], q8[i].qs[t + 4]) : make_uint2(0, 0);
    }
    const float d = m < m_count ? q8[i].d : 0.0f;
    if (group & 1) b.d[group >> 1].y = d;
    else           b.d[group >> 1].x = d;
}

template <int MTile, bool Center = false>
__global__ __launch_bounds__(128)
void swizzled_q8_0_block_argmax_kernel(const uint4* __restrict__ frags,
                                       const uint32_t* __restrict__ scales,
                                       const HeadInputTile* __restrict__ x,
                                       float* __restrict__ part_vals,
                                       int32_t* __restrict__ part_ids,
                                       int num_kb, int M, int num_rt,
                                       float4* __restrict__ centers,
                                       const int* __restrict__ fallback,
                                       const uint8_t* __restrict__ active) {
    pdl_wait();
    pdl_launch_dependents();
    if (fallback && !*fallback) return;
    // Interleave M slices at each vocabulary tile to reuse weights in L2.
    const int rt = blockIdx.y * 4 + (threadIdx.x >> 5);
    if (rt >= num_rt) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mt0 = blockIdx.x * MTile;
    if (active) {
        const int m = 8 * mt0 + lane;
        if (!__any_sync(0xffffffffu, lane < 8 * MTile && m < M && active[m])) return;
    }
    float acc[MTile][4] = {};
    // Center fragments share a 128-bit load across two consecutive K blocks.
    // Keep the original scale layout and accumulate in ascending K order.
    constexpr int step = Center ? 2 : 1;
    const int blocks = Center ? kHiddenSize / 32 : num_kb;
    const int base = rt * blocks;
    #pragma unroll (4 / step)
    for (int kb = 0; kb < blocks; kb += step) {
        const uint4 packed = ld_cs_v4(frags + ((base + kb) / step) * 32 + lane);
        #pragma unroll
        for (int j = 0; j < step; ++j) {
            uint4 a = packed;
            if constexpr (Center) {
                const unsigned lo = j ? packed.z : packed.x;
                const unsigned hi = j ? packed.w : packed.y;
                constexpr unsigned mask = 0xf0f0f0f0u, mid = 0x07070707u;
                a = make_uint4((lo & mask) | mid, ((lo << 4) & mask) | mid,
                               (hi & mask) | mid, ((hi << 4) & mask) | mid);
            }
            const uint32_t sc = scales[(base + kb + j) * 8 + g];
            const float dw0 = fp16_bits_to_f32(sc & 0xffff);
            const float dw1 = fp16_bits_to_f32(sc >> 16);
            #pragma unroll
            for (int mt = 0; mt < MTile; ++mt) {
                const HeadInputTile& xt = x[(mt0 + mt) * blocks + kb + j];
                const uint2 b = xt.qs[lane];
                const float2 dx = xt.d[t];
                int32_t dot[4];
                mma_s8_m16n8k32_zero(dot, a.x, a.y, a.z, a.w, b.x, b.y);
                acc[mt][0] += static_cast<float>(dot[0]) * (dw0 * dx.x);
                acc[mt][1] += static_cast<float>(dot[1]) * (dw0 * dx.y);
                acc[mt][2] += static_cast<float>(dot[2]) * (dw1 * dx.x);
                acc[mt][3] += static_cast<float>(dot[3]) * (dw1 * dx.y);
            }
        }
    }
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        if constexpr (Center) {
            if (mt * 8 >= M) continue;
            centers[(mt * num_rt + rt) * 32 + lane] =
                make_float4(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int m = 8 * (mt0 + mt) + 2 * t + p;
            const bool hi = acc[mt][p + 2] > acc[mt][p];
            float v = hi ? acc[mt][p + 2] : acc[mt][p];
            int id = rt * 16 + g + (hi ? 8 : 0);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, off);
                const int oi = __shfl_xor_sync(0xffffffffu, id, off);
                if (ov > v || (ov == v && oi < id)) {
                    v = ov;
                    id = oi;
                }
            }
            if (g == 0 && m < M) {
                part_vals[m * num_rt + rt] = v;
                part_ids[m * num_rt + rt] = id;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void final_argmax_reduce_kernel(const float* __restrict__ part_vals,
                                const int32_t* __restrict__ part_ids,
                                int32_t* __restrict__ out_tokens,
                                int num_blocks, int M, const TargetBoundsPass* pass,
                                const TargetHeadMemo* memo, const uint8_t* __restrict__ active) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float   s_v[256];
    __shared__ int32_t s_i[256];

    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) return;
    if (active && !active[m]) {
        if (!tid) out_tokens[m] = 0;
        return;
    }

    // After refinement only the compact prefix is valid. A dense fallback
    // overwrites every slot and must ignore counts (which may exceed the stride).
    int count = num_blocks;
    if (pass && !pass->full) {
        count = pass->count[m];
        if (!count) {
            // A zero input ties on every token. A memo hit has an exact winner.
            if (!tid) out_tokens[m] = pass->norm[m] < 0 ? memo->token : 0;
            return;
        }
    }
    float best_v   = -1e38f;
    int32_t best_i = 0x7fffffff;
    const float*   row_v = part_vals + static_cast<size_t>(m) * num_blocks;
    const int32_t* row_i = part_ids  + static_cast<size_t>(m) * num_blocks;

    for (int b = tid; b < count; b += 256) {
        const float v   = row_v[b];
        const int32_t i = row_i[b];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov   = s_v[tid + stride];
            const int32_t oi = s_i[tid + stride];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_tokens[m] = (s_i[0] < 0x7fffffff) ? s_i[0] : 0;
}

// Argmax over precomputed full logits [cur_m, rows] (used for uncached / small-vocab fallback)
__global__ __launch_bounds__(256)
void logits_block_argmax_kernel(const float* __restrict__ logits,
                                float* __restrict__ part_vals,
                                int32_t* __restrict__ part_ids,
                                int rows, int num_blocks, int M) {
    __shared__ float   s_v[256];
    __shared__ int32_t s_i[256];

    const int b   = static_cast<int>(blockIdx.x);
    const int m   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    const int chunk = (rows + num_blocks - 1) / num_blocks;
    const int r_beg = b * chunk;
    const int r_end = min(rows, r_beg + chunk);

    float best_v   = -1e38f;
    int32_t best_i = rows;
    const float* row_l = logits + static_cast<size_t>(m) * rows;
    for (int r = r_beg + tid; r < r_end; r += 256) {
        const float v = row_l[r];
        if (v > best_v || (v == best_v && r < best_i)) {
            best_v = v;
            best_i = r;
        }
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov   = s_v[tid + stride];
            const int32_t oi = s_i[tid + stride];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_vals[static_cast<size_t>(m) * num_blocks + b] = s_v[0];
        part_ids[static_cast<size_t>(m) * num_blocks + b]  = s_i[0];
    }
}

// Exact DFlash2 fallback. Let the normal Q8_0 MMA cover the vocabulary
// with a full grid of 64-row tiles, then consume 640 logits per warp.
// This preserves the original 128-thread, five-logit partial sums and
// their reduction order without a CTA barrier per tournament round.
constexpr int kExactBucketRows = 640;
__global__ __launch_bounds__(128)
void draft_exact_topk_lse_kernel(const float* __restrict__ logits,
                                 float* __restrict__ part_vals,
                                 int32_t* __restrict__ part_ids,
                                 float* __restrict__ part_max,
                                 float* __restrict__ part_sumexp,
                                 int rows, int top_k, int num_blocks, bool compact) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.y;
    const int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (b >= num_blocks) return;
    const int lane = threadIdx.x & 31;
    const int start = b * kExactBucketRows;
    const int slot = m * num_blocks + b;
    const int count = min(kExactBucketRows, rows - start);
    const float* in = logits + m * rows + start;
    constexpr int kWidth = kExactBucketRows / 32;
    float v[kWidth];
    float vmax = -INFINITY;
    #pragma unroll
    for (int i = 0; i < kWidth; ++i) {
        const int id = 32 * i + lane;
        v[i] = id < count ? in[id] : -INFINITY;
        vmax = fmaxf(vmax, v[i]);
    }
    const float peak = warp_reduce_max(vmax);
    float sum[4] = {};
    #pragma unroll
    for (int i = 0; i < kWidth; ++i) sum[i & 3] += expf(v[i] - peak);
    const float total = warp_reduce_sum((sum[0] + sum[2]) + (sum[1] + sum[3]));
    if (lane == 0) {
        part_max[slot] = peak;
        part_sumexp[slot] = total;
    }

    // Signed integer order on finite FP32, merging both signed zeros.
    int keys[kWidth];
    #pragma unroll
    for (int i = 0; i < kWidth; ++i) {
        const int bits = __float_as_int(v[i] == 0.0f ? 0.0f : v[i]);
        keys[i] = bits < 0 ? bits ^ 0x7fffffff : bits;
    }
    #pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
        int best = INT_MIN;
        #pragma unroll
        for (int i = 0; i < kWidth; ++i) best = max(best, keys[i]);
        best = __reduce_max_sync(0xffffffffu, best);
        int id = INT_MAX;
        #pragma unroll
        for (int i = kWidth - 1; i >= 0; --i)
            if (keys[i] == best) id = 32 * i + lane;
        const int win = __reduce_min_sync(0xffffffffu, id);
        #pragma unroll
        for (int i = 0; i < kWidth; ++i)
            if (win == 32 * i + lane) keys[i] = INT_MIN;
        if (lane == 0) {
            const int out = slot * top_k + k;
            int token = start + win;
            if (compact && token >= kDraftCommonRows) token += kDraftTailStart - kDraftCommonRows;
            part_ids[out] = k < count ? token : INT_MAX;
            part_vals[out] = k < count ? __int_as_float(best < 0 ? best ^ 0x7fffffff : best) : -1e38f;
        }
    }
}

// Uncached / arbitrary-vocab fallback block Top-K + LSE over precomputed logits [M_sub, rows]
__global__ __launch_bounds__(256)
void logits_block_topk_lse_kernel(const float* __restrict__ logits,
                                  float* __restrict__ part_vals,
                                  int32_t* __restrict__ part_ids,
                                  float* __restrict__ part_max,
                                  float* __restrict__ part_sumexp,
                                  int rows, int M_sub, int top_k, int num_blocks) {
    __shared__ float   smem_buf[1024];
    __shared__ float   s_v[256];
    __shared__ int32_t s_i[256];

    const int b   = static_cast<int>(blockIdx.x);
    const int mc  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (mc >= M_sub) return;

    const int chunk = (rows + num_blocks - 1) / num_blocks; // <= 1024
    const int r_beg = b * chunk;
    const int r_end = min(rows, r_beg + chunk);
    const int r_cnt = max(0, r_end - r_beg);

    const float* row_l = logits + static_cast<size_t>(mc) * rows;
    float l_max = -1e38f;
    for (int r = tid; r < r_cnt; r += 256) {
        const float v = row_l[r_beg + r];
        if (r < 1024) smem_buf[r] = v;
        l_max = fmaxf(l_max, v);
    }
    s_v[tid] = l_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_v[tid] = fmaxf(s_v[tid], s_v[tid + s]);
        __syncthreads();
    }
    const float b_max = s_v[0];
    __syncthreads(); // All warps must read the peak before reusing s_v.

    float l_sum = 0.0f;
    if (r_cnt > 0 && b_max > -1e37f) {
        for (int r = tid; r < r_cnt; r += 256) {
            l_sum += expf(row_l[r_beg + r] - b_max);
        }
    }
    s_v[tid] = l_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_v[tid] += s_v[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        part_max[static_cast<size_t>(mc) * num_blocks + b]    = b_max;
        part_sumexp[static_cast<size_t>(mc) * num_blocks + b] = s_v[0];
    }
    __syncthreads();

    const int eff_k = min(top_k, min(r_cnt, 1024));
    for (int k = 0; k < top_k; ++k) {
        float best_v   = -1e38f;
        int32_t best_l = 1024;
        if (k < eff_k) {
            for (int r = tid; r < min(r_cnt, 1024); r += 256) {
                const float v = smem_buf[r];
                if (v > best_v || (v == best_v && r < best_l)) {
                    best_v = v;
                    best_l = r;
                }
            }
        }
        s_v[tid] = best_v;
        s_i[tid] = best_l;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov   = s_v[tid + s];
                const int32_t oi = s_i[tid + s];
                if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                    s_v[tid] = ov;
                    s_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t win_l = s_i[0];
            const size_t out_pos = (static_cast<size_t>(mc) * num_blocks + b) * top_k + k;
            if (k < eff_k && win_l < 1024) {
                part_vals[out_pos] = s_v[0];
                part_ids[out_pos]  = r_beg + win_l;
                smem_buf[win_l]    = -1e38f;
            } else {
                part_vals[out_pos] = -1e38f;
                part_ids[out_pos]  = 0x7fffffff;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void draft_final_topk_lse_reduce_kernel(float* __restrict__ part_vals,
                                        int32_t* __restrict__ part_ids,
                                        const float* __restrict__ part_max,
                                        const float* __restrict__ part_sumexp,
                                        int32_t* __restrict__ out_top_ids,
                                        float* __restrict__ out_top_logprobs,
                                        int num_blocks, int top_k, int vocab_rows, int M_sub,
                                        float* __restrict__ row_lse) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float   s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ int32_t s_pos[256];
    __shared__ float   s_lse;

    const int mc  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (mc >= M_sub) return;

    // 1. Exact global LSE = global_max + log(sum_b part_sumexp[b] * exp(part_max[b] - global_max))
    const float* row_m = part_max    + static_cast<size_t>(mc) * num_blocks;
    const float* row_s = part_sumexp + static_cast<size_t>(mc) * num_blocks;

    float g_max = -1e38f;
    for (int b = tid; b < num_blocks; b += 256) g_max = fmaxf(g_max, row_m[b]);
    s_v[tid] = g_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_v[tid] = fmaxf(s_v[tid], s_v[tid + s]);
        __syncthreads();
    }
    g_max = s_v[0];
    __syncthreads(); // All warps must read the peak before reusing s_v.

    float total_se = 0.0f;
    for (int b = tid; b < num_blocks; b += 256) {
        if (row_s[b] > 0.0f) total_se += row_s[b] * expf(row_m[b] - g_max);
    }
    s_v[tid] = total_se;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_v[tid] += s_v[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        s_lse = g_max + logf(fmaxf(s_v[0], 1e-38f));
        if (row_lse) row_lse[mc] = s_lse;
    }
    __syncthreads();

    const float lse      = s_lse;
    const int total_cand = num_blocks * top_k;
    float*   cand_v = part_vals + static_cast<size_t>(mc) * total_cand;
    int32_t* cand_i = part_ids  + static_cast<size_t>(mc) * total_cand;

    const int eff_k = min(top_k, vocab_rows);
    for (int k = 0; k < top_k; ++k) {
        float best_v   = -1e38f;
        int32_t best_i = 0x7fffffff;
        int32_t best_p = -1;

        if (k < eff_k) {
            for (int p = tid; p < total_cand; p += 256) {
                const float v   = cand_v[p];
                const int32_t i = cand_i[p];
                if (i < vocab_rows && (v > best_v || (v == best_v && i < best_i))) {
                    best_v = v;
                    best_i = i;
                    best_p = p;
                }
            }
        }
        s_v[tid]   = best_v;
        s_i[tid]   = best_i;
        s_pos[tid] = best_p;
        __syncthreads();

        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov   = s_v[tid + s];
                const int32_t oi = s_i[tid + s];
                if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                    s_v[tid]   = ov;
                    s_i[tid]   = oi;
                    s_pos[tid] = s_pos[tid + s];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            if (k < eff_k && s_pos[0] >= 0) {
                out_top_ids[static_cast<size_t>(mc) * top_k + k]      = s_i[0];
                out_top_logprobs[static_cast<size_t>(mc) * top_k + k] = s_v[0] - lse;
                cand_v[s_pos[0]] = -1e38f;
                cand_i[s_pos[0]] = 0x7fffffff;
            } else {
                out_top_ids[static_cast<size_t>(mc) * top_k + k]      = -1;
                out_top_logprobs[static_cast<size_t>(mc) * top_k + k] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

// ===========================================================================
// PART 2B: NVFP4 shortlist for DFlash2 and Q8_0 rescoring
// ===========================================================================
// Exact 0-ULP SwizzledQ8_0 x SfQ8_1 row dot product (4 lanes per row from high-BW cudaMalloc swiz->frags/scales,
// sequential kb=0..63 accumulation bit-for-bit identical to swizzled_q8_0_block_argmax_kernel!)
__device__ __forceinline__ float exact_swizzled_q8_0_row_dot_subwarp4(const uint4* __restrict__ frags,
                                                                      const uint32_t* __restrict__ scales,
                                                                      int v,
                                                                      const SfQ8_1* __restrict__ smem_q8,
                                                                      int sub_lane4,
                                                                      uint32_t sub_mask4) {
    const int rt     = v >> 4;
    const int r_in16 = v & 15;
    const int g      = r_in16 & 7;
    const bool hi8   = (r_in16 >= 8);
    const int lane32 = (g << 2) + sub_lane4;

    float acc = 0.0f;
    for (int kb = 0; kb < 64; ++kb) {
        const size_t tile_blk = static_cast<size_t>(rt) * 64ULL + kb;
        const uint4 f = frags[tile_blk * 32ULL + lane32];
        const uint32_t w_lo = hi8 ? f.y : f.x;
        const uint32_t w_hi = hi8 ? f.w : f.z;
        int32_t dot = __dp4a(static_cast<int>(w_lo), static_cast<int>(smem_q8[kb].qs[sub_lane4]), 0);
        dot = __dp4a(static_cast<int>(w_hi), static_cast<int>(smem_q8[kb].qs[4 + sub_lane4]), dot);
        dot += __shfl_xor_sync(sub_mask4, dot, 2, 4);
        dot += __shfl_xor_sync(sub_mask4, dot, 1, 4);
        const uint32_t sc_pair = scales[tile_blk * 8ULL + g];
        const uint16_t d_bits  = hi8 ? static_cast<uint16_t>(sc_pair >> 16) : static_cast<uint16_t>(sc_pair & 0xFFFFu);
        acc += static_cast<float>(dot) * (fp16_bits_to_f32(d_bits) * smem_q8[kb].d);
    }
    return acc;
}

// Greedy target head only. A center score can exclude a row, but every
// possible winner is evaluated with the original Q8_0 fragments.
struct HeadTree {
    const uint8_t* active;
    const int32_t* parents;
    const int32_t* tokens;
    int offset, rows, vocab, children;
};

__global__ void target_bounds_cut(const uint4* __restrict__ frags, const uint32_t* __restrict__ scales,
                                  const SfQ8_1* __restrict__ q8, const int* __restrict__ invalid,
                                  TargetBoundsPass* pass, const TargetHeadMemo* __restrict__ memo,
                                  HeadTree tree) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.x, t = threadIdx.x;
    const int parent = tree.offset + m;
    // Inactive activations may be stale, nonfinite or have a very loose
    // bound. Ignore them before either safety check can force a full scan.
    if (tree.active && !tree.active[parent]) {
        if (!t) pass->norm[m] = pass->cut[m] = 0.0f;
        return;
    }
    __shared__ SfQ8_1 x[64];
    __shared__ float sum[2];
    x[t] = q8[m * 64 + t];
    const float d = x[t].d;
    // The smallest nonzero FP16 weight scale is 2^-24. This range
    // keeps every squared norm and scaled product normal or zero,
    // with complete dot products below 2^74. Otherwise use full Q8.
    const bool safe = d == 0.0f || (d >= 0x1p-32f && d <= 0x1p32f);
    bool same = memo->frags == frags && d == memo->x[t].d;
    int sq = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q = static_cast<int>(x[t].qs[j]);
        same = same && x[t].qs[j] == memo->x[t].qs[j];
        sq = __dp4a(q, q, sq);
    }
    const float partial = warp_reduce_sum(float(sq) * (d * d));
    if (!(t & 31)) sum[t >> 5] = partial;
    const bool hit = __syncthreads_and(same);
    if (!__syncthreads_and(safe) || *invalid) {
        if (!t) {
            atomicExch(&pass->full, 1);
            pass->norm[m] = 0.0f;
            pass->cut[m] = 0.0f;
        }
        return;
    }
    if (t < 32) {
        // One subwarp for the center winner and up to three for proposed
        // children. The metadata uses global row indices, even when a
        // large tree spans multiple 32-row projection chunks.
        const int group = t >> 2;
        int token = group ? -1 : pass->seed[m];
        int found = 0;
        for (int base = 0; base < tree.rows && found < tree.children; base += 32) {
            const int i = base + t;
            const bool child = i < tree.rows && i != parent && (!tree.active || tree.active[i]) &&
                               tree.parents[i] == parent;
            const int id = child ? tree.tokens[i] : -1;
            unsigned mask = __ballot_sync(0xffffffffu, unsigned(id) < unsigned(tree.vocab));
            while (mask && found < tree.children) {
                const int proposal = __shfl_sync(0xffffffffu, id, __ffs(mask) - 1);
                if (group == ++found) token = proposal;
                mask &= mask - 1;
            }
        }
        float score = -INFINITY;
        if (token >= 0)
            score = exact_swizzled_q8_0_row_dot_subwarp4(
                frags, scales, token, x, t & 3, 15u << (t & 28));
        // This is only a lower bound. The keep kernel still includes every
        // possible tie, and the final exact reduction breaks ties by token.
        const float cut = warp_reduce_max(score);
        if (!t) {
            pass->norm[m] = hit ? -1.0f : sqrtf(sum[0] + sum[1]);
            pass->cut[m] = cut;
        }
    }
}

__global__ void target_bounds_keep(const float4* __restrict__ center, const float* __restrict__ radius,
                                   TargetBoundsPass* pass, int* __restrict__ candidates, int M, int tiles) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * 128 + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int m0 = blockIdx.y * 8 + 2 * (lane & 3);
    if (m0 >= M) return;
    if (pass->norm[m0] <= 0 && (m0 + 1 >= M || pass->norm[m0 + 1] <= 0)) return;
    const int row = (i / 32) * 16 + lane / 4;
    const float4 c = center[blockIdx.y * tiles * 32 + i];
    const float r[2] = {radius[row], radius[row + 8]};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int m = m0 + j;
        if (m >= M) continue;
        const float norm = pass->norm[m];
        if (norm <= 0) continue;
        const float cut = pass->cut[m];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int id = row + 8 * h;
            const float score = h ? (j ? c.w : c.z) : (j ? c.y : c.x);
            // Preserve every tie. The upper endpoint is rounded upwards.
            if (__fmaf_ru(r[h], norm, score) >= cut) {
                const int n = atomicAdd(&pass->count[m], 1);
                if (n < tiles) candidates[m * tiles + n] = id;
                else if (n == tiles) atomicExch(&pass->full, 1);
            }
        }
    }
}

__global__ void target_bounds_refine(const uint4* __restrict__ frags, const uint32_t* __restrict__ scales,
                                     const SfQ8_1* __restrict__ q8, const TargetBoundsPass* pass,
                                     const int* __restrict__ candidates, float* __restrict__ vals,
                                     int* __restrict__ ids, int tiles) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.y;
    const int t = threadIdx.x;
    const int base = blockIdx.x * 32;
    if (pass->full || base >= pass->count[m]) return;
    __shared__ SfQ8_1 x[64];
    if (t < 64) x[t] = q8[m * 64 + t];
    __syncthreads();
    if (base + t / 4 >= pass->count[m]) return;
    const int i = m * tiles + base + t / 4;
    const int row = candidates[i];
    const float score = exact_swizzled_q8_0_row_dot_subwarp4(
        frags, scales, row, x, t & 3, 15u << (t & 28));
    if (!(t & 3)) {
        vals[i] = score;
        ids[i] = row;
    }
}

// Padding often repeats one input with a very loose bound. Save one
// dense fallback result, private to this workspace and immutable head.
__global__ void target_bounds_remember(const TargetBoundsPass* pass, const uint4* frags, const SfQ8_1* q8,
                                       const int* tokens, TargetHeadMemo* memo, int M, int tiles) {
    pdl_wait();
    if (!pass->full) return;
    for (int m = 0; m < M; ++m) {
        if (pass->count[m] <= tiles) continue;
        memo->x[threadIdx.x] = q8[m * 64 + threadIdx.x];
        if (!threadIdx.x) {
            memo->token = tokens[m];
            memo->frags = frags;
        }
        return;
    }
}

template<int MT>
void launch_bounded_head(const GemmWeightCache::TargetBounds& screen, const SwizzledQ8_0& w,
                         const HeadInputTile* x, int* tokens, int M, const GemmWorkspaceView& ws,
                         cudaStream_t stream, HeadTree tree) {
    static_assert(MT * 8 <= kBoundedHeadMaxM);
    const int tiles = screen.rows / 16;
    auto* pass = reinterpret_cast<TargetBoundsPass*>(ws.head_part_sumexp);
    auto* partial = reinterpret_cast<float4*>(ws.moe_routed_down);
    auto* candidates = ws.head_part_ids + M * tiles;
    const uint8_t* active = tree.active ? tree.active + tree.offset : nullptr;
    const dim3 grid(1, tiles / 4);
    launch_pdl(grid, 128, stream, swizzled_q8_0_block_argmax_kernel<MT, true>,
        reinterpret_cast<const uint4*>(screen.centers), w.scales, x, ws.head_part_vals,
        ws.head_part_ids, 64, M, tiles, partial, nullptr, active);
    launch_pdl(M, 256, stream, final_argmax_reduce_kernel,
        ws.head_part_vals, ws.head_part_ids, pass->seed, tiles, M, nullptr, nullptr, active);
    launch_pdl(M, 64, stream, target_bounds_cut,
        w.frags, w.scales, ws.q8_act, screen.invalid, pass, ws.target_memo, tree);
    launch_pdl(dim3(tiles / 4, (M + 7) / 8), 128, stream, target_bounds_keep,
        partial, screen.radius, pass, candidates, M, tiles);
    launch_pdl(dim3((tiles + 31) / 32, M), 128, stream, target_bounds_refine,
        w.frags, w.scales, ws.q8_act, pass, candidates, ws.head_part_vals, ws.head_part_ids, tiles);
    // Keep the decision on device even during CUDA Graph replay.
    launch_pdl(grid, 128, stream, swizzled_q8_0_block_argmax_kernel<MT>,
        w.frags, w.scales, x, ws.head_part_vals, ws.head_part_ids, 64, M, tiles, nullptr, &pass->full, active);
    launch_pdl(M, 256, stream, final_argmax_reduce_kernel,
        ws.head_part_vals, ws.head_part_ids, tokens, tiles, M, pass, ws.target_memo, active);
    launch_pdl(1, 64, stream, target_bounds_remember,
        pass, w.frags, ws.q8_act, tokens, ws.target_memo, M, tiles);
}

// The proposal head and the exact verifier share only the Q8_0 weights.
// Use 128 independent stripes to spread the shortlist across vocabulary.
// We refine four or eight candidates per stripe with the full Q8_0 dot product.
// The tail of the log-normalizer remains approximate, for drafting only.
constexpr int kDraftBuckets = 128;
constexpr int kMaxDraftKeep = 8;
constexpr int kDraftDepth = 8;
constexpr int kDraftMaxVocab = kDraftBuckets * 256 * kDraftDepth;
// Keep the score plane within the existing routed-down scratch, including
// full-vocabulary batches. A warp reuses one weight tile for up to 32 rows.
constexpr int kDraftBatchRows = 32;
static_assert(kDraftCommonRows <= kDraftTailStart && kDraftTailStart <= kVocabSize);
static_assert(kDraftCommonRows % 64 == 0 && kDraftTailStart % 64 == 0 && kDraftHeadRows % 64 == 0);
static_assert(kDraftHeadRows >= kDraftBuckets * 256 && kDraftHeadRows <= kVocabSize && kVocabSize <= kDraftMaxVocab);
static_assert(kDraftBatchRows * kDraftMaxVocab * sizeof(DraftHalf) <= kRoutedDownBytes);
static_assert(kDraftBatchRows * kDraftBuckets * kMaxDraftKeep <= kHeadPartEntries);
static_assert(kDraftBatchRows * kDraftBuckets <= kHeadStatsEntries);

struct DraftInputTile {
    uint2 qs[32]; // one NVFP4 B fragment per lane
    uint32_t d[8];
};
static_assert((kDraftBatchRows / 8) * 32 * sizeof(DraftInputTile) <=
              kWorkspaceChunkM * kMaxQ8Cols * sizeof(uint16_t));

__global__ void quantize_draft_head_inputs(const SfQ8_1* __restrict__ q8,
                                          DraftInputTile* __restrict__ x,
                                          float* __restrict__ gs, int M) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int kb = (m >> 3) * 32 + (tid >> 2);
    const int sub = tid & 3;
    const int row = m & 7;
    const int lane = row * 4 + sub;
    if (m >= M) {
        x[kb].qs[lane] = make_uint2(0, 0);
        if (sub == 0) x[kb].d[row] = 0;
        if (tid == 0) gs[m] = 0;
        return;
    }
    const SfQ8_1& b = q8[m * 64 + (tid >> 1)];
    float v[16];
    float amax = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int code = static_cast<int8_t>(b.qs[(tid & 1) * 4 + (j >> 2)] >> (8 * (j & 3)));
        v[j] = b.d * code;
        amax = fmaxf(amax, fabsf(v[j]));
    }
    __shared__ float smax[4];
    const float max_warp = warp_reduce_max(amax);
    if ((tid & 31) == 0) smax[tid >> 5] = max_warp;
    __syncthreads();
    const float scale = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3])) / (448.0f * 6.0f);
    if (tid == 0) gs[m] = scale / kDraftWeightScale;
    const uint8_t sb = __nv_cvt_float_to_fp8(scale > 0 ? amax / (6 * scale) : 0,
                                              __NV_SATFINITE, __NV_E4M3);
    const float d = ue4m3_to_f32(sb) * scale;
    uint32_t w[2];
    pack_e2m1_sub16(v, d > 0 ? 1.0f / d : 0.0f, w);
    uint32_t sc = static_cast<uint32_t>(sb) << (8 * sub);
    sc |= __shfl_xor_sync(0xffffffffu, sc, 1, 4);
    sc |= __shfl_xor_sync(0xffffffffu, sc, 2, 4);
    if (sub == 0) x[kb].d[row] = sc;
    uint32_t frag[2];
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int src = half * 2 + (sub >> 1);
        const uint32_t lo = __shfl_sync(0xffffffffu, w[0], src, 4);
        const uint32_t hi = __shfl_sync(0xffffffffu, w[1], src, 4);
        frag[half] = (sub & 1) ? hi : lo;
    }
    x[kb].qs[lane] = make_uint2(frag[0], frag[1]);
}

__device__ __forceinline__ float clamp_draft_score(float v) {
    // Reserve -infinity for absent and retired candidates, even for NaN inputs.
    return fminf(65504.0f, fmaxf(-65504.0f, v));
}

template<int MT>
__global__ __launch_bounds__(128)
void draft_head_mma(const uint4* __restrict__ frags,
                    const uint32_t* __restrict__ scales,
                    const DraftInputTile* __restrict__ x,
                    const float* __restrict__ gs,
                    DraftHalf* __restrict__ logits, int rows, int M, bool compact) {
    // Keep the wait unconditional and outside the unrolled K loop. A first-
    // iteration predicate permits activation loads to move before ACQBULK.
    pdl_wait();
    pdl_launch_dependents();
    const int rt = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int source = compact && rt >= kDraftCommonRows / 16
                     ? rt + (kDraftTailStart - kDraftCommonRows) / 16 : rt;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    float acc[MT][4] = {};
    #pragma unroll 4
    for (int kb = 0; kb < 32; ++kb) {
        const int tile = source * 32 + kb;
        const uint4 a = ld_cs_v4(frags + tile * 32 + lane);
        const uint32_t sa = scales[tile * 16 + 2 * g + (t & 1)];
        const uint32_t af[4] = {a.x, a.y, a.z, a.w};
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const auto& xt = x[mt * 32 + kb];
            const uint2 b = xt.qs[lane];
            mma_nvfp4_m16n8k64_ue4m3(acc[mt], af, b.x, b.y, sa, xt.d[g]);
        }
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int m = 8 * mt + t * 2 + p;
            if (m < M) {
                // Store rows (g, g+8) together so eight lanes write one full sector.
                const float scale = gs[m];
                const float lo = clamp_draft_score(acc[mt][p] * scale);
                const float hi = clamp_draft_score(acc[mt][p + 2] * scale);
                auto* dst = reinterpret_cast<__half2*>(logits + m * rows + rt * 16);
                dst[g] = __floats2half2_rn(lo, hi);
            }
        }
    }
}

// Return a deterministic block-wide argmax. Native integer reductions use
// a monotone float encoding with +/-0 mapped to the same comparison key.
struct DraftBest { int key; int id; };

__device__ __forceinline__ int draft_key(float v) {
    const int bits = __float_as_int(v == 0.0f ? 0.0f : v);
    return bits < 0 ? bits ^ 0x7fffffff : bits;
}

__device__ __forceinline__ DraftBest draft_best(float v, int id) {
    __shared__ DraftBest scratch[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int key = draft_key(v);
    const int wk = __reduce_max_sync(0xffffffffu, key);
    const int wi = __reduce_min_sync(0xffffffffu, key == wk ? id : 0x7fffffff);
    if (lane == 0) scratch[warp] = {wk, wi};
    __syncthreads();
    const DraftBest w = scratch[lane & 7];
    const int bk = __reduce_max_sync(0xffffffffu, w.key);
    const int bi = __reduce_min_sync(0xffffffffu, w.key == bk ? w.id : 0x7fffffff);
    __syncthreads();
    return {bk, bi};
}

__device__ __forceinline__ float draft_value(int key) {
    return __int_as_float(key < 0 ? key ^ 0x7fffffff : key);
}

__device__ __forceinline__ float draft_sum(float local) {
    __shared__ float scratch[8];
    const int lane = threadIdx.x & 31;
    local = warp_reduce_sum(local);
    if (lane == 0) scratch[threadIdx.x >> 5] = local;
    __syncthreads();
    const float sum = warp_reduce_sum(lane < 8 ? scratch[lane] : 0.0f);
    return __shfl_sync(0xffffffffu, sum, 0);
}

// A fixed grid keeps graph replay independent of the number of session
// tokens. Skip unused rows before touching the full Q8_0 projection.
__global__ __launch_bounds__(128)
void draft_context_scores(const uint4* __restrict__ frags,
                          const uint32_t* __restrict__ scales,
                          const SfQ8_1* __restrict__ q8, const int32_t* __restrict__ context,
                          DraftHalf* __restrict__ logits, int rows, int m0, int rows_per_slot) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ SfQ8_1 x[64];
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int i = blockIdx.x * 32 + (tid >> 2);
    const int id = context[(m0 + m) / rows_per_slot * kDraftContextRows + i];
    if (tid < 64) x[tid] = q8[m * 64 + tid];
    __syncthreads();
    float score = -INFINITY;
    if (static_cast<unsigned>(id) < kVocabSize) {
        score = clamp_draft_score(exact_swizzled_q8_0_row_dot_subwarp4(
            frags, scales, id, x, tid & 3, 0xfu << (tid & 28)));
    }
    if ((tid & 3) == 0) {
        const int dst = (i & ~15) + 2 * (i & 7) + ((i >> 3) & 1);
        logits[m * rows + rows - kDraftContextRows + dst] = __float2half_rn(score);
    }
}

template<int Keep, bool Compact, bool Listed, int Passes = 2>
__global__ __launch_bounds__(256)
void draft_shortlist(const DraftHalf* __restrict__ logits, int rows,
                     int32_t* __restrict__ ids, float* __restrict__ tail,
                     const int32_t* __restrict__ base, int base_rows,
                     const int32_t* __restrict__ context, int m0, int rows_per_slot) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.y;
    const int stripe = blockIdx.x;
    const int tid = threadIdx.x;
    const int first = stripe * 32 + (tid & 31) + (tid >> 5) * kDraftBuckets * 32;
    // Undo the (g, g+8) pairing for the load. Break ties by screen row.
    const int src = (first & ~15) + 2 * (tid & 7) + ((tid >> 3) & 1);
    constexpr int stride = kDraftBuckets * 256;
    constexpr int depth = Listed ? Passes : Compact ? (kDraftHeadRows + stride - 1) / stride : kDraftDepth;
    static_assert(stride == 32768 && kDraftContextRows % 64 == 0);
    float scores[depth];
    #pragma unroll
    for (int j = 0; j < depth; ++j) {
        const int id = first + j * stride;
        const bool padding = Listed && id >= base_rows && id < rows - kDraftContextRows;
        scores[j] = id < rows && !padding ? __half2float(logits[m * rows + src + j * stride]) : -INFINITY;
    }
    const int out = m * kDraftBuckets + stripe;
    #pragma unroll 1
    for (int k = 0; k < Keep; ++k) {
        float best = -INFINITY;
        int id = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < depth; ++j) {
            if (scores[j] > best) {
                best = scores[j];
                id = first + j * stride;
            }
        }
        const int win = draft_best(best, id).id;
        // Restore the physical Q8_0 row before rescoring.
        if (tid == 0) {
            int token = win;
            if constexpr (Listed) {
                const int slot = (m0 + m) / rows_per_slot;
                token = win < base_rows ? base[win]
                    : context[slot * kDraftContextRows + win - (rows - kDraftContextRows)];
            } else if constexpr (Compact) {
                if (win >= kDraftCommonRows) token += kDraftTailStart - kDraftCommonRows;
            }
            ids[out * Keep + k] = token;
        }
        #pragma unroll
        for (int j = 0; j < depth; ++j)
            if (first + j * stride == win) scores[j] = -INFINITY;
    }
    // Excluding finalists before reducing avoids subtractive cancellation
    // when a strong proxy prediction is down-ranked by the exact dot.
    float vmax = -INFINITY;
    #pragma unroll
    for (int j = 0; j < depth; ++j) vmax = fmaxf(vmax, scores[j]);
    const float peak = draft_value(draft_best(vmax, tid).key);
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < depth; ++j) sum += expf(scores[j] - peak);
    sum = draft_sum(sum);
    if (tid == 0) tail[out] = peak + logf(sum);
}

// A shortlist entry names one vocabulary row. Fetch its contiguous Q8_0
// blocks instead of gathering fragments from 64 different 16-row tiles.
// One warp stages a row. Each lane decodes two adjacent 34-byte blocks.
__global__ __launch_bounds__(32)
void draft_rescore_row(const uint4* __restrict__ raw,
                       const SfQ8_1* __restrict__ q8,
                       const int32_t* __restrict__ ids,
                       float* __restrict__ scores) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int chunks = 64 * sizeof(BlockQ8_0) / sizeof(uint4);
    static_assert(chunks == 136);
    const int lane = threadIdx.x;
    const int m = blockIdx.y;
    const int i = m * gridDim.x + blockIdx.x;
    const uint4* row = raw + ids[i] * chunks;
    __shared__ uint4 staged[chunks];
    #pragma unroll
    for (int j = 0; j < chunks; j += 32) {
        if (lane + j < chunks) cp_async16_cg(staged + lane + j, row + lane + j);
    }
    cp_async_commit();
    const SfQ8_1* x = q8 + m * 64 + 2 * lane;
    const SfQ8_1 x0 = x[0], x1 = x[1];
    cp_async_wait<0>();
    __syncwarp();

    // A pair occupies 17 words. The first scale is in word 0's low half,
    // the second in word 8's high half. Only the first dot is unaligned.
    const uint32_t* p = reinterpret_cast<const uint32_t*>(staged) + lane * 17;
    int a = 0, b = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t lo = __byte_perm(p[j], p[j + 1], 0x5432);
        a = __dp4a(static_cast<int>(lo), static_cast<int>(x0.qs[j]), a);
        b = __dp4a(static_cast<int>(p[9 + j]), static_cast<int>(x1.qs[j]), b);
    }
    const float d0 = fp16_bits_to_f32(p[0] & 0xffffu) * x0.d;
    const float d1 = fp16_bits_to_f32(p[8] >> 16) * x1.d;

    // The integer dot is exact. Preserve the dense head's FP32 scale
    // product and all 64 FMAs in ascending block order.
    float acc = 0.0f;
    #pragma unroll 4
    for (int j = 0; j < 32; ++j) {
        acc = __fmaf_rn(__shfl_sync(0xffffffffu, float(a), j), __shfl_sync(0xffffffffu, d0, j), acc);
        acc = __fmaf_rn(__shfl_sync(0xffffffffu, float(b), j), __shfl_sync(0xffffffffu, d1, j), acc);
    }
    if (lane == 0) scores[i] = acc;
}

__global__ __launch_bounds__(128)
void draft_rescore(const uint4* __restrict__ frags,
                   const uint32_t* __restrict__ scales,
                   const SfQ8_1* __restrict__ q8,
                   const int32_t* __restrict__ ids,
                   float* __restrict__ scores) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ SfQ8_1 x[64];
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid < 64) x[tid] = q8[m * 64 + tid];
    __syncthreads();
    const int i = (m * gridDim.x + blockIdx.x) * 32 + (tid >> 2);
    const float score = exact_swizzled_q8_0_row_dot_subwarp4(
        frags, scales, ids[i], x, tid & 3, 0xfu << (tid & 28));
    if ((tid & 3) == 0) scores[i] = score;
}

template<int Keep>
__global__ __launch_bounds__(256)
void draft_output(const float* __restrict__ scores, const int32_t* __restrict__ ids,
                  const float* __restrict__ tail, int top_k,
                  int32_t* __restrict__ top_ids, float* __restrict__ top_logprobs,
                  float* __restrict__ row_lse) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int candidates = kDraftBuckets * Keep;
    constexpr int n = candidates / 256;
    static_assert((Keep == 4 || Keep == 8) && candidates % 256 == 0);
    const int tid = threadIdx.x;
    const int m = blockIdx.x;
    const int i = m * candidates + tid;
    float v[n];
    int token[n];
    const float c = tid < kDraftBuckets ? tail[m * kDraftBuckets + tid] : -INFINITY;
    float peak = c;
    #pragma unroll
    for (int j = n - 1; j >= 0; --j) {
        v[j] = scores[i + 256 * j];
        token[j] = ids[i + 256 * j];
        peak = fmaxf(v[j], peak);
    }
    peak = draft_value(draft_best(peak, tid).key);
    float sum = expf(v[0] - peak);
    #pragma unroll
    for (int j = 1; j < n; ++j) sum += expf(v[j] - peak);
    const float denom = draft_sum(sum + expf(c - peak));
    const float lse = peak + logf(denom);
    if (!tid && row_lse) row_lse[m] = lse;
    for (int k = 0; k < top_k; ++k) {
        float best = v[0];
        int id = token[0];
        #pragma unroll
        for (int j = 1; j < n; ++j) {
            if (v[j] > best || (v[j] == best && token[j] < id)) {
                best = v[j];
                id = token[j];
            }
        }
        const DraftBest winner = draft_best(best, id);
        if (tid == 0) {
            top_ids[m * top_k + k] = winner.id;
            top_logprobs[m * top_k + k] = draft_value(winner.key) - lse;
        }
        #pragma unroll
        for (int j = 0; j < n; ++j)
            if (token[j] == winner.id) v[j] = -INFINITY;
    }
}

// For each candidate from either top-K list, its own exact logit already
// contributed to its stored log probability. Score it on the other head
// with the same Q8_0 reduction, using that head's own normalizer. The
// unscreened fallback has both full rows in scratch and needs no new dots.
__global__ __launch_bounds__(256)
void draft_blend_root(const uint4* __restrict__ frags, const uint32_t* __restrict__ scales,
                      const SfQ8_1* __restrict__ q8, const float* __restrict__ dense,
                      int stride, bool compact, const float* __restrict__ lse,
                      int32_t* __restrict__ ids, float* __restrict__ logprobs,
                      int top_k, int steps, int quarters) {
    pdl_wait();
    const int t = threadIdx.x;
    __shared__ SfQ8_1 x[128];
    __shared__ DraftBest choices[64];
    if (!dense && t < 128) x[t] = q8[(t < 64 ? 0 : steps * 64) + (t & 63)];
    __syncthreads();
    const int i = t >> 2;
    const bool mtp = i >= 32;
    const int k = i & 31;
    const int src = (mtp ? steps : 0) * top_k + k;
    const int id = k < top_k ? ids[src] : -1;
    float score = -INFINITY;
    if (id >= 0) {
        float other;
        if (dense) {
            const int row = compact && id >= kDraftTailStart ? id - kDraftTailStart + kDraftCommonRows : id;
            other = dense[(mtp ? 0 : steps * stride) + row];
        } else {
            other = exact_swizzled_q8_0_row_dot_subwarp4(
                frags, scales, id, x + (mtp ? 0 : 64), t & 3, 15u << (t & 28));
        }
        other -= lse[mtp ? 0 : steps];
        const float df_lp = mtp ? other : logprobs[src];
        const float mtp_lp = mtp ? logprobs[src] : other;
        score = (__fmul_rn(float(4 - quarters), df_lp) + __fmul_rn(float(quarters), mtp_lp)) * 0.25f;
    }
    if (!(t & 3)) choices[i] = {draft_key(score), id};
    // All reads of both lists must finish before overwriting row zero.
    __syncthreads();
    if (t >= 32) return;
    DraftBest a = choices[t], b = choices[t + 32];
    for (int rank = 0; rank < top_k; ++rank) {
        const int best = __reduce_max_sync(0xffffffffu, max(a.key, b.key));
        const int win = __reduce_min_sync(0xffffffffu, min(a.key == best ? a.id : INT_MAX,
                                                          b.key == best ? b.id : INT_MAX));
        if (!t) {
            ids[rank] = win;
            logprobs[rank] = draft_value(best);
        }
        // A shared candidate can appear in both heads. Retire both copies.
        if (a.id == win) a.key = INT_MIN;
        if (b.id == win) b.key = INT_MIN;
    }
}

// ===========================================================================
// PART 3: DFlash2 Candidate Selector Bilinear Rescoring + Greedy Path Walk
// ===========================================================================
// The Y grid distributes each position across groups of eight candidate pairs.
__global__ __launch_bounds__(256)
void df_candidate_pair_scores_kernel(const int32_t* __restrict__ d_anchor_id,
                                     const int32_t* __restrict__ d_top_ids,
                                     const float* __restrict__ d_top_logprobs,
                                     const float* __restrict__ d_sel_h,
                                     const uint16_t* __restrict__ d_pred_cb,
                                     const uint16_t* __restrict__ d_succ_cb,
                                     float* __restrict__ out_pair_scores, // [D1, top_k, top_k]
                                     int D1, int top_k, int rank, float root_weight) {
    pdl_wait();
    pdl_launch_dependents();
    const int p = static_cast<int>(blockIdx.x);
    if (p >= D1) return;
    const int row = blockIdx.z * D1 + p;

    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31

    const float* h_p = d_sel_h + static_cast<size_t>(row) * rank;
    const int total_pairs = (p == 0) ? top_k : (top_k * top_k);

    for (int pair = 8 * blockIdx.y + warp; pair < total_pairs; pair += 8 * gridDim.y) {
        const int j = (p == 0) ? 0 : (pair / top_k);
        const int k = (p == 0) ? pair : (pair % top_k);

        const int32_t prev_id = p == 0 ? d_anchor_id[blockIdx.z * (D1 + 1)] : d_top_ids[(row - 1) * top_k + j];
        const int32_t cand_id = d_top_ids[row * top_k + k];
        const float   lp      = d_top_logprobs[row * top_k + k];

        float score = -INFINITY;
        if (cand_id >= 0 && cand_id < kVocabSize && prev_id >= 0 && prev_id < kVocabSize) {
            const uint16_t* pr = d_pred_cb + static_cast<size_t>(prev_id) * rank;
            const uint16_t* sr = d_succ_cb + static_cast<size_t>(cand_id) * rank;

            float v = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                // Exact Basalt rounding order: ph = __fmul_rn(bf16(pr[r]), h[p, r]); v = __fmaf_rn(ph, bf16(sr[r]), v)
                const float ph = __fmul_rn(bf16_bits_to_f32(pr[r]), h_p[r]);
                v = __fmaf_rn(ph, bf16_bits_to_f32(sr[r]), v);
            }
            v = warp_reduce_sum(v);
            score = lp + (p ? v : __fmul_rn(root_weight, v));
        }

        if (lane == 0) {
            if (p == 0) {
                // Populate all rows j = 0..top_k-1 of p=0 identically with anchor transition scores!
                for (int jr = 0; jr < top_k; ++jr) {
                    out_pair_scores[(row * top_k + jr) * top_k + k] = score;
                }
            } else {
                out_pair_scores[(row * top_k + j) * top_k + k] = score;
            }
        }
    }
}

// Keep the scalar walk's first-index tie break and ascending softmax
// denominator order. One lane per candidate evaluates its exponential.
template<int K>
__global__ void df_candidate_walk_warp_kernel(const int32_t* __restrict__ ids,
                                          const float* __restrict__ pairs,
                                          int32_t* __restrict__ out_ids,
                                          float* __restrict__ out_conf, int D1) {
    pdl_wait();
    const int k = threadIdx.x;
    int prev = 0;
    const int base = blockIdx.x * D1;
    for (int p = base; p < base + D1; ++p) {
        const int id = k < K ? ids[p * K + k] : -1;
        const float score = k < K ? pairs[(p * K + prev) * K + k] : -INFINITY;
        const bool valid = id >= 0;
        const unsigned active = __ballot_sync(0xffffffffu, valid);
        const float best = warp_reduce_max(valid && !isnan(score) ? score : -INFINITY);
        const unsigned winners = __ballot_sync(0xffffffffu, valid && score == best);
        prev = active ? __ffs(winners ? winners : active) - 1 : 0;
        const int token = __shfl_sync(0xffffffffu, id, prev);
        float conf = active ? 1.0f : 0.0f;
        if (isfinite(best)) {
            const float term = valid && score > -INFINITY ? expf(score - best) : 0.0f;
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < K; ++j) sum += __shfl_sync(0xffffffffu, term, j);
            conf = sum > 0.0f ? 1.0f / sum : 0.0f;
        }
        if (!k && out_ids) out_ids[p] = active ? token : 0;
        if (!k && out_conf) out_conf[p] = conf;
    }
}

// Single-warp greedy path walk + softmax confidence extraction across p = 0..D1-1
__global__ __launch_bounds__(32)
void df_candidate_walk_kernel(const int32_t* __restrict__ d_top_ids,
                              const float* __restrict__ pair_scores,
                              int32_t* __restrict__ out_draft_ids,
                              float* __restrict__ out_conf,
                              int D1, int top_k) {
    if (threadIdx.x != 0) return;

    int prev_k = 0;
    const int base = blockIdx.x * D1;
    for (int p = base; p < base + D1; ++p) {
        const float* row_s = pair_scores + (static_cast<size_t>(p) * top_k + prev_k) * top_k;
        const int32_t* row_ids = d_top_ids + p * top_k;

        int best_k = -1;
        int first_valid = -1;
        float best_s = -INFINITY;

        for (int k = 0; k < top_k; ++k) {
            const int32_t cid = row_ids[k];
            if (cid < 0) continue;
            if (first_valid < 0) first_valid = k;
            const float s = row_s[k];
            if (!isnan(s) && (best_k < 0 || s > best_s)) {
                best_k = k;
                best_s = s;
            }
        }

        if (first_valid < 0) {
            if (out_draft_ids) out_draft_ids[p] = 0;
            if (out_conf) out_conf[p] = 0.0f;
            prev_k = 0;
            continue;
        }
        if (best_k < 0) best_k = first_valid;

        float conf = 1.0f;
        if (isfinite(best_s)) {
            float z = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                if (row_ids[k] >= 0 && row_s[k] > -INFINITY) {
                    z += expf(row_s[k] - best_s);
                }
            }
            conf = (z > 0.0f) ? (1.0f / z) : 0.0f;
        }

        if (out_draft_ids) out_draft_ids[p] = row_ids[best_k];
        if (out_conf) out_conf[p] = conf;
        prev_k = best_k;
    }
}

// Direct single-CTA greedy chain walk when d_out_pair_scores == nullptr (zero scratch alloc, 100% CUDA-Graph safe!)
__global__ __launch_bounds__(256)
void df_candidate_walk_direct_kernel(const int32_t* __restrict__ d_anchor_id,
                                     const int32_t* __restrict__ d_top_ids,
                                     const float* __restrict__ d_top_logprobs,
                                     const float* __restrict__ d_sel_h,
                                     const uint16_t* __restrict__ d_pred_cb,
                                     const uint16_t* __restrict__ d_succ_cb,
                                     int32_t* __restrict__ out_draft_ids,
                                     float* __restrict__ out_conf,
                                     int D1, int top_k, int rank, float root_weight) {
    __shared__ float   smem_scores[64];
    __shared__ int32_t smem_prev_id;

    const int warp = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31; // 0..31

    if (threadIdx.x == 0) smem_prev_id = d_anchor_id[blockIdx.x * (D1 + 1)];
    __syncthreads();

    const int base = blockIdx.x * D1;
    for (int p = base; p < base + D1; ++p) {
        const int32_t prev_id = smem_prev_id;
        const float* h_p = d_sel_h + static_cast<size_t>(p) * rank;

        for (int k = warp; k < top_k && k < 64; k += 8) {
            const int32_t cand_id = d_top_ids[p * top_k + k];
            const float   lp      = d_top_logprobs[p * top_k + k];
            float score = -INFINITY;
            if (cand_id >= 0 && cand_id < kVocabSize && prev_id >= 0 && prev_id < kVocabSize) {
                const uint16_t* pr = d_pred_cb + static_cast<size_t>(prev_id) * rank;
                const uint16_t* sr = d_succ_cb + static_cast<size_t>(cand_id) * rank;
                float v = 0.0f;
                for (int r = lane; r < rank; r += 32) {
                    const float ph = __fmul_rn(bf16_bits_to_f32(pr[r]), h_p[r]);
                    v = __fmaf_rn(ph, bf16_bits_to_f32(sr[r]), v);
                }
                v = warp_reduce_sum(v);
                score = lp + (p == base ? __fmul_rn(root_weight, v) : v);
            }
            if (lane == 0) smem_scores[k] = score;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            const int32_t* row_ids = d_top_ids + p * top_k;
            const int k_cap = min(top_k, 64);
            int best_k = -1, first_valid = -1;
            float best_s = -INFINITY;
            for (int k = 0; k < k_cap; ++k) {
                if (row_ids[k] < 0) continue;
                if (first_valid < 0) first_valid = k;
                if (!isnan(smem_scores[k]) && (best_k < 0 || smem_scores[k] > best_s)) {
                    best_k = k;
                    best_s = smem_scores[k];
                }
            }
            if (first_valid < 0) {
                if (out_draft_ids) out_draft_ids[p] = 0;
                if (out_conf) out_conf[p] = 0.0f;
                smem_prev_id = 0;
            } else {
                if (best_k < 0) best_k = first_valid;
                float conf = 1.0f;
                if (isfinite(best_s)) {
                    float z = 0.0f;
                    for (int k = 0; k < k_cap; ++k) {
                        if (row_ids[k] >= 0 && smem_scores[k] > -INFINITY) z += expf(smem_scores[k] - best_s);
                    }
                    conf = (z > 0.0f) ? (1.0f / z) : 0.0f;
                }
                if (out_draft_ids) out_draft_ids[p] = row_ids[best_k];
                if (out_conf) out_conf[p] = conf;
                smem_prev_id = row_ids[best_k];
            }
        }
        __syncthreads();
    }
}

} // namespace

// ===========================================================================
// Public Entry Points
// ===========================================================================
void launch_ple_layer1(const PleLayerWeights& ple, const int32_t* d_token_ids, const int32_t* d_prev2_ids,
                       const int32_t* d_parent_idx, const int32_t* d_seq_slots,
                       float* d_R_inout, const float* d_ple_hist, float* d_ple_norm_out,
                       int M, void* workspace, cudaStream_t stream,
                       const uint8_t* d_active_row, bool scalar_order,
                       const GemmWeightCache* cache) {
    using namespace gemm_internal;
    if (M <= 0 || !ple.table_iq4nl || !d_token_ids || !d_R_inout || !workspace) return;

    const GemmWorkspaceView ws = make_workspace_view(workspace);

    for (int m0 = 0; m0 < M; m0 += kWorkspaceChunkM) {
        const int cur_m = (M - m0 < kWorkspaceChunkM) ? (M - m0) : kWorkspaceChunkM;

        const uint4* swiz_key = (d_active_row && !scalar_order && cur_m <= 16 && cache &&
                                 ple.ple_key.rows == kHcDim && ple.ple_key.cols == kHiddenSize)
                              ? cache->find_bf16_swiz(ple.ple_key) : nullptr;
        const uint4* swiz_val = (swiz_key && ple.ple_value.rows == kHiddenSize && ple.ple_value.cols == kHiddenSize)
                              ? cache->find_bf16_swiz(ple.ple_value) : nullptr;
        uint4* packed_bf16_x = (swiz_key && swiz_val) ? reinterpret_cast<uint4*>(ws.f16_act) : nullptr;

        // 1. Device-side 16-head 3-gram hash + zero-copy IQ4_NL gather -> ws.ple_emb [cur_m, 2048]
        //    (plus single-pass hi/lo BF16 activation pack when swizzled PLE weights are cached!)
        launch_pdl(cur_m, 256, stream, ple_ngram_gather_iq4nl_kernel,
            ple.table_iq4nl, ple.table_rows, d_token_ids, d_prev2_ids,
            d_parent_idx, d_seq_slots, d_active_row, ws.ple_emb, packed_bf16_x, m0, cur_m);

        // 2. BF16 Key [cur_m, 8192] (in ws.hc_xn) and Value [cur_m, 2048] (in ws.ple_val) projections
        // Keep the key/value reduction order fixed across decode graph sizes.
        if (packed_bf16_x) {
            constexpr int kTotalTiles = (kHcDim + kHiddenSize) / 16; // 640 tiles = 160 4-warp CTAs!
            const auto kernel = cur_m <= 8 ? ple_bf16_kv_swiz_kernel<1> : ple_bf16_kv_swiz_kernel<2>;
            launch_pdl(kTotalTiles / 4, 128, stream, kernel,
                swiz_key, swiz_val, packed_bf16_x, ws.hc_xn, ws.ple_val, cur_m);
        } else if (d_active_row && ple.ple_key.data && ple.ple_value.data &&
            ple.ple_key.dtype == TensorDType::BF16 && ple.ple_value.dtype == TensorDType::BF16) {
            launch_bf16_linear(ple.ple_key, ws.ple_emb, ws.hc_xn, cur_m, stream, scalar_order ? 1 : 8);
            launch_bf16_linear(ple.ple_value, ws.ple_emb, ws.ple_val, cur_m, stream, scalar_order ? 1 : 8);
        } else {
            launch_linear(ple.ple_key, ws.ple_emb, ws.hc_xn, cur_m, nullptr, workspace, stream);
            launch_linear(ple.ple_value, ws.ple_emb, ws.ple_val, cur_m, nullptr, workspace, stream);
        }

        // 3. Per-stream Key/Query RMSNorm + Signed-Sqrt Gate + Broadcast + Conv RMSNorm
        float* chunk_norm_dst = d_ple_norm_out
                              ? (d_ple_norm_out + static_cast<size_t>(m0) * kHcDim)
                              : ws.ple_norm_tmp;
        dim3 prep_grid(kHcCount, cur_m);
        launch_pdl(prep_grid, 256, stream, ple_norm_gate_prep_kernel,
            ws.hc_xn, ws.ple_val, d_R_inout + static_cast<size_t>(m0) * kHcDim,
            ple.norm_key, ple.norm_query, ple.norm_conv,
            chunk_norm_dst, d_active_row, m0, cur_m);

        // 4. Tree-aware 4-tap dilated-3 (t-9, t-6, t-3, t) causal conv1d + SiLU + residual add into d_R_inout
        const float* all_norm_src = d_ple_norm_out ? d_ple_norm_out : ws.ple_norm_tmp;
        const int norm_base_off   = d_ple_norm_out ? 0 : m0;
        const int total_elems     = cur_m * kHcDim;
        launch_pdl((total_elems + 255) / 256, 256, stream, ple_tree_conv_residual_kernel,
            all_norm_src, norm_base_off, ws.hc_xn, d_ple_hist, ple.conv1d_f16,
            d_parent_idx, d_seq_slots, d_active_row, d_R_inout, m0, cur_m);

        // 5. In non-speculative mode (d_ple_norm_out == nullptr), advance d_ple_hist in place!
        if (d_ple_norm_out == nullptr && d_ple_hist != nullptr) {
            ple_advance_hist_direct_kernel<<<(kHcDim + 255) / 256, 256, 0, stream>>>(
                const_cast<float*>(d_ple_hist), ws.ple_norm_tmp, d_seq_slots, d_active_row, m0, cur_m);
        }
    }
}

void launch_ple_commit(float* d_ple_hist, int slot, const float* d_ple_norm_out,
                       const int32_t* d_accepted_indices, const int32_t* d_n_accepted, int n_accepted_host,
                       cudaStream_t stream) {
    if (!d_ple_hist || !d_ple_norm_out || !d_accepted_indices) return;
    if (n_accepted_host == 0) return;
    float* slot_hist = d_ple_hist + static_cast<size_t>(slot) * kHcDim * kPleHistoryRows;
    ple_commit_kernel<<<(kHcDim + 255) / 256, 256, 0, stream>>>(
        slot_hist, d_ple_norm_out, d_accepted_indices, d_n_accepted, n_accepted_host);
}

void launch_lm_head_logits(const LinearWeight& lm_head, const float* d_mixed, float* d_logits, int M,
                           const GemmWeightCache* cache, void* workspace, cudaStream_t stream) {
    launch_linear(lm_head, d_mixed, d_logits, M, cache, workspace, stream);
}

void launch_lm_head_argmax(const LinearWeight& lm_head, const float* d_mixed, int32_t* d_out_tokens, int M,
                           const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                           const uint8_t* active_row, const int32_t* parent_idx, const int32_t* token_ids,
                           int seed_children, bool prequant_q8) {
    using namespace gemm_internal;
    if (M <= 0 || !lm_head.data || !d_mixed || !d_out_tokens || !workspace) return;

    const GemmWorkspaceView ws = make_workspace_view(workspace);
    const SwizzledQ8_0* swiz = (cache && lm_head.dtype == TensorDType::Q8_0) ? cache->find_q80(lm_head.data) : nullptr;
    const int children = (parent_idx && token_ids) ? min(3, max(0, seed_children)) : 0;
    const bool bounded = swiz && cache->target_bounds.source == lm_head.data &&
        cache->target_bounds.rows == lm_head.rows && lm_head.cols == kHiddenSize &&
        cache->ws_host.target_memo == ws.target_memo;
    // Preserve wide dense batches for callers without tree metadata.
    const int batch = bounded && (active_row || children) ? kBoundedHeadMaxM : kHeadBatchRows;
    for (int m0 = 0; m0 < M; m0 += batch) {
        const int cur_m = min(batch, M - m0);
        const uint8_t* active = active_row ? active_row + m0 : nullptr;
        const float* x_chunk = d_mixed + static_cast<size_t>(m0) * lm_head.cols;
        int32_t* tok_chunk = d_out_tokens + m0;
        const int num_rt = lm_head.rows >> 4;
        if (swiz && (lm_head.rows % 16) == 0 && (lm_head.cols % 32) == 0 && num_rt <= kHeadMaxTiles) {
            const int num_kb = lm_head.cols >> 5;
            if (!(prequant_q8 && m0 == 0 && cur_m == M)) {
                launch_quantize_q8_1(x_chunk, ws.q8_act, cur_m, lm_head.cols, stream);
            }
            auto* tiles = reinterpret_cast<HeadInputTile*>(ws.f16_act);
            const bool can_bound = cur_m <= kBoundedHeadMaxM && bounded;
            auto run = [&](auto tile_count) {
                constexpr int mt = decltype(tile_count)::value;
                const int groups = (cur_m + 8 * mt - 1) / (8 * mt);
                const int n = groups * 8 * mt * num_kb;
                launch_pdl((n + 127) / 128, 128, stream, pack_head_inputs,
                    ws.q8_act, tiles, num_kb, cur_m, n,
                    can_bound ? reinterpret_cast<TargetBoundsPass*>(ws.head_part_sumexp) : nullptr);
                if (can_bound) {
                    const HeadTree tree{active_row, parent_idx, token_ids, m0, M, lm_head.rows, children};
                    launch_bounded_head<mt>(cache->target_bounds, *swiz, tiles, tok_chunk, cur_m, ws, stream, tree);
                    return;
                }
                const dim3 grid(groups, (num_rt + 3) / 4);
                launch_pdl(grid, 128, stream, swizzled_q8_0_block_argmax_kernel<mt>,
                    swiz->frags, swiz->scales, tiles, ws.head_part_vals, ws.head_part_ids,
                    num_kb, cur_m, num_rt, nullptr, nullptr, active);
                launch_pdl(cur_m, 256, stream, final_argmax_reduce_kernel,
                    ws.head_part_vals, ws.head_part_ids, tok_chunk, num_rt, cur_m, nullptr, nullptr, active);
            };
            if (cur_m <= 8) run(std::integral_constant<int, 1>{});
            else if (cur_m <= 16) run(std::integral_constant<int, 2>{});
            else run(std::integral_constant<int, 4>{});
        } else {
            // Uncached / arbitrary dtype fallback uses routed-down scratch for full FP32 logits.
            for (int ms = 0; ms < cur_m; ms += 16) {
                const int sub_m = (cur_m - ms < 16) ? (cur_m - ms) : 16;
                float* tmp_logits = ws.moe_routed_down;
                launch_linear(lm_head, x_chunk + static_cast<size_t>(ms) * lm_head.cols,
                              tmp_logits, sub_m, cache, workspace, stream);
                const int num_blocks = min(256, (lm_head.rows + 255) / 256);
                logits_block_argmax_kernel<<<dim3(num_blocks, sub_m), 256, 0, stream>>>(
                    tmp_logits, ws.head_part_vals, ws.head_part_ids, lm_head.rows, num_blocks, sub_m);
                launch_pdl(sub_m, 256, stream, final_argmax_reduce_kernel,
                    ws.head_part_vals, ws.head_part_ids, tok_chunk + ms, num_blocks, sub_m, nullptr, nullptr,
                    active ? active + ms : nullptr);
            }
        }
    }
}

void launch_lm_head_topk_logprobs(const LinearWeight& lm_head, const float* d_normed_x,
                                  int32_t* d_top_ids, float* d_top_logprobs, int M, int top_k,
                                  const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                                  bool compact, const int32_t* d_context, int rows_per_slot,
                                  int keep, const float* mtp_mixed, int mtp_quarters) {
    using namespace gemm_internal;
    if (M <= 0 || top_k <= 0 || top_k > 32 || lm_head.rows <= 0 || lm_head.cols <= 0 ||
        !lm_head.data || !d_normed_x || !d_top_ids || !d_top_logprobs || !workspace) return;

    const GemmWorkspaceView ws = make_workspace_view(workspace);
    const SwizzledQ8_0* swiz = (cache && lm_head.dtype == TensorDType::Q8_0) ? cache->find_q80(lm_head.data) : nullptr;
    const DraftNvfp4Head* proxy = swiz ? cache->find_draft_head(lm_head.data) : nullptr;
    // A single joint draft fits one batch. The engine writes the MTP
    // activation directly after the mask rows, sharing the same quantizer.
    const int steps = M;
    const bool separate = mtp_mixed && mtp_mixed != d_normed_x + size_t(M) * lm_head.cols;
    if (mtp_mixed) {
        if (M >= kDraftBatchRows) return;
        rows_per_slot = ++M; // the MTP row uses the same context as position zero
    }
    auto quantize = [&](int m0, int count) {
        launch_quantize_q8_1(d_normed_x + size_t(m0) * lm_head.cols, ws.q8_act,
                             count - int(separate), lm_head.cols, stream);
        if (separate)
            launch_quantize_q8_1(mtp_mixed, ws.q8_act + steps * (lm_head.cols / 32), 1, lm_head.cols, stream);
    };
    float* lse = mtp_mixed ? ws.f16_row_scale : nullptr;
    auto blend = [&](const float* dense, int stride, bool subset) {
        if (mtp_mixed)
            launch_pdl(1, 256, stream, draft_blend_root,
                swiz ? swiz->frags : nullptr, swiz ? swiz->scales : nullptr, ws.q8_act,
                dense, stride, subset, lse, d_top_ids, d_top_logprobs, top_k, steps,
                min(4, max(0, mtp_quarters)));
    };
    const bool listed = proxy && proxy->ids && d_context && rows_per_slot > 0;
    if (proxy && (!proxy->ids || listed) && lm_head.cols == kHiddenSize && (lm_head.rows % 128) == 0 &&
        lm_head.rows >= 32768 && lm_head.rows <= kDraftMaxVocab) {
        auto* tiles = reinterpret_cast<DraftInputTile*>(ws.f16_act);
        auto* proxy_logits = reinterpret_cast<DraftHalf*>(ws.moe_routed_down);
        const bool subset = compact && !listed && lm_head.rows == kVocabSize;
        const int base_rows = compact && proxy->frequent_rows ? proxy->frequent_rows : proxy->base_rows;
        const int mma_rows = listed ? (base_rows + 63) & ~63 : subset ? kDraftHeadRows : lm_head.rows;
        const int rows = mma_rows + (listed ? kDraftContextRows : 0);
        for (int m0 = 0; m0 < M; m0 += kDraftBatchRows) {
            const int count = min(kDraftBatchRows, M - m0);
            const int padded = count <= 8 ? 8 : count <= 16 ? 16 : 32;
            quantize(m0, count);
            launch_pdl(padded, 128, stream, quantize_draft_head_inputs,
                ws.q8_act, tiles, ws.f16_row_scale, count);
            auto mma = padded == 8 ? draft_head_mma<1> :
                       padded == 16 ? draft_head_mma<2> : draft_head_mma<4>;
            launch_pdl(mma_rows / 64, 128, stream, mma,
                proxy->frags, proxy->scales, tiles, ws.f16_row_scale,
                proxy_logits, rows, count, subset);
            if (listed) {
                launch_pdl(dim3(kDraftContextRows / 32, count), 128, stream, draft_context_scores,
                    swiz->frags, swiz->scales, ws.q8_act, d_context, proxy_logits, rows, m0, rows_per_slot);
            }
            auto finish = [&](auto width) {
                constexpr int K = decltype(width)::value;
                constexpr int candidates = K * kDraftBuckets;
                auto shortlist = listed ? (rows <= 65536 ? draft_shortlist<K, false, true, 2>
                                                           : draft_shortlist<K, false, true, 4>) :
                                 subset ? draft_shortlist<K, true, false> : draft_shortlist<K, false, false>;
                launch_pdl(dim3(kDraftBuckets, count), 256, stream, shortlist,
                    proxy_logits, rows, ws.head_part_ids, ws.head_part_max,
                    proxy->ids, base_rows, d_context, m0, rows_per_slot);
                if ((reinterpret_cast<uintptr_t>(lm_head.data) & 15u) == 0) {
                    launch_pdl(dim3(candidates, count), 32, stream, draft_rescore_row,
                        static_cast<const uint4*>(lm_head.data), ws.q8_act, ws.head_part_ids, ws.head_part_vals);
                } else {
                    launch_pdl(dim3(candidates / 32, count), 128, stream, draft_rescore,
                        swiz->frags, swiz->scales, ws.q8_act, ws.head_part_ids, ws.head_part_vals);
                }
                launch_pdl(count, 256, stream, draft_output<K>,
                    ws.head_part_vals, ws.head_part_ids, ws.head_part_max, top_k,
                    d_top_ids + static_cast<size_t>(m0) * top_k,
                    d_top_logprobs + static_cast<size_t>(m0) * top_k, lse);
            };
            if (keep == 8) finish(std::integral_constant<int, 8>{});
            else finish(std::integral_constant<int, 4>{});
        }
        blend(nullptr, 0, false);
        return;
    }

    if (swiz && (lm_head.rows % 16) == 0 && (lm_head.cols % 32) == 0 && lm_head.rows <= 327680) {
        const bool subset = compact && !d_context && lm_head.rows == kVocabSize;
        const int rows = subset ? kDraftHeadRows : lm_head.rows;
        const int num_blocks = (rows + kExactBucketRows - 1) / kExactBucketRows;
        float* tmp_logits = ws.moe_routed_down;
        const int batch = min(kDraftBatchRows, kWorkspaceChunkM * kNumExpertsUsed * kHiddenSize / rows);
        for (int m0 = 0; m0 < M; m0 += batch) {
            const int sub_m = min(batch, M - m0);
            const int kb = lm_head.cols / 32;
            quantize(m0, sub_m);
            // The two ranges are aligned to full 16-row MMA tiles. Read each
            // directly from the shared cache, packing logits contiguously so
            // the normalizer includes precisely the scored vocabulary.
            auto project = [&](int src, int dst, int count) {
                LinearWeight view = lm_head;
                view.rows = count;
                const size_t base = static_cast<size_t>(src / 16) * kb;
                const SwizzledQ8_0 tiles{
                    swiz->frags + base * 32, swiz->scales + base * 8, count, lm_head.cols};
                launch_q8_0_with_prequant(view, &tiles, ws.q8_act, kb,
                                          tmp_logits + dst, rows, sub_m, stream);
            };
            if (subset) {
                project(0, 0, kDraftCommonRows);
                project(kDraftTailStart, kDraftCommonRows, kVocabSize - kDraftTailStart);
            } else {
                project(0, 0, rows);
            }
            launch_pdl(dim3((num_blocks + 3) / 4, sub_m), 128, stream, draft_exact_topk_lse_kernel,
                tmp_logits, ws.head_part_vals, ws.head_part_ids, ws.head_part_max,
                ws.head_part_sumexp, rows, top_k, num_blocks, subset);
            launch_pdl(sub_m, 256, stream, draft_final_topk_lse_reduce_kernel,
                ws.head_part_vals, ws.head_part_ids, ws.head_part_max, ws.head_part_sumexp,
                d_top_ids + static_cast<size_t>(m0) * top_k,
                d_top_logprobs + static_cast<size_t>(m0) * top_k,
                num_blocks, top_k, lm_head.rows, sub_m, lse);
        }
        blend(tmp_logits, rows, subset);
    } else {
        // Uncached / small-vocab test fallback
        const int batch = mtp_mixed ? M : 8;
        for (int m0 = 0; m0 < M; m0 += batch) {
            const int sub_m = min(batch, M - m0);
            float* tmp_logits = ws.moe_routed_down;
            launch_linear(lm_head, d_normed_x + static_cast<size_t>(m0) * lm_head.cols,
                          tmp_logits, sub_m - int(separate), cache, workspace, stream);
            if (separate)
                launch_linear(lm_head, mtp_mixed, tmp_logits + steps * lm_head.rows, 1, cache, workspace, stream);

            const int num_blocks = max(1, (lm_head.rows + 1023) / 1024);
            logits_block_topk_lse_kernel<<<dim3(num_blocks, sub_m), 256, 0, stream>>>(
                tmp_logits, ws.head_part_vals, ws.head_part_ids, ws.head_part_max, ws.head_part_sumexp,
                lm_head.rows, sub_m, top_k, num_blocks);

            launch_pdl(sub_m, 256, stream, draft_final_topk_lse_reduce_kernel,
                ws.head_part_vals, ws.head_part_ids, ws.head_part_max, ws.head_part_sumexp,
                d_top_ids + static_cast<size_t>(m0) * top_k,
                d_top_logprobs + static_cast<size_t>(m0) * top_k,
                num_blocks, top_k, lm_head.rows, sub_m, lse);
        }
        blend(ws.moe_routed_down, lm_head.rows, false);
    }
}

void launch_df_candidate_select(const int32_t* d_anchor_id, const int32_t* d_top_ids, const float* d_top_logprobs,
                                const float* d_sel_h, const uint16_t* d_pred_codebook, const uint16_t* d_succ_codebook,
                                int D1, int top_k, int rank,
                                int32_t* d_out_draft_ids, float* d_out_conf, float* d_out_pair_scores,
                                cudaStream_t stream, int slots, int mtp_quarters) {
    if (slots <= 0 || D1 <= 0 || top_k <= 0 || rank <= 0 || !d_anchor_id || !d_top_ids || !d_top_logprobs ||
        !d_sel_h || !d_pred_codebook || !d_succ_codebook) return;

    // The grid's Z axis separates slots. The path walk then runs one CTA per
    // slot, using only shared memory when transition scores are not requested.
    const float root_weight = 1.0f - 0.25f * min(4, max(0, mtp_quarters));
    if (d_out_pair_scores != nullptr) {
        const dim3 grid(D1, top_k == 32 ? 128 : top_k == 16 ? 32 : 1, slots);
        launch_pdl(grid, 256, stream, df_candidate_pair_scores_kernel,
            d_anchor_id, d_top_ids, d_top_logprobs, d_sel_h,
            d_pred_codebook, d_succ_codebook, d_out_pair_scores, D1, top_k, rank, root_weight);

        if (d_out_draft_ids || d_out_conf) {
            if (top_k == 16 || top_k == 32) {
                auto walk = top_k == 16 ? df_candidate_walk_warp_kernel<16> : df_candidate_walk_warp_kernel<32>;
                launch_pdl(slots, 32, stream, walk,
                    d_top_ids, d_out_pair_scores, d_out_draft_ids, d_out_conf, D1);
            } else {
                df_candidate_walk_kernel<<<slots, 32, 0, stream>>>(
                    d_top_ids, d_out_pair_scores, d_out_draft_ids, d_out_conf, D1, top_k);
            }
        }
    } else if (d_out_draft_ids || d_out_conf) {
        df_candidate_walk_direct_kernel<<<slots, 256, 0, stream>>>(
            d_anchor_id, d_top_ids, d_top_logprobs, d_sel_h,
            d_pred_codebook, d_succ_codebook, d_out_draft_ids, d_out_conf, D1, top_k, rank, root_weight);
    }
}

} // namespace sf::kernels
