// kernels/gemm/sf_moe.cu — Fused 100% GPU-Resident Blackwell sm_121a NVFP4 MoE + Gated Q6_K Shared Expert
// Three dispatch regimes use a deterministic reduction within each shape.
//   1. M = 1      : Direct 8-expert warp-streaming without CSR grouping
//   2. Decode M=2..64 and prefill M=2..24 stream weights with cp.async.bulk
//      and use HMMA.16816 with eight-token tiles and register-held activations.
//   3. Larger unmasked batches use native mxf4nvf4.block_scale.m16n8k64,
//      two-term residual NVFP4 activations and asynchronous weight copies.

#include "sf_gemm_common.cuh"

namespace sf::kernels {

namespace {

using namespace gemm_internal;

// ===========================================================================
// 1. Exact Softmax-256 -> Top-8 (Ascending Tie-Break) -> Clamp(2^-14) Renorm
//    + Fused Shared-Expert Scalar Sigmoid Gate (ffn_gate_inp_shexp BF16 [1, 2048])
// ===========================================================================
__device__ __forceinline__
void moe_compute_shexp_gate(const uint16_t* __restrict__ shexp_gate_inp_bf16,
                            const float* __restrict__ mixed_x,
                            float* __restrict__ out_shexp_scale, int m, int lane) {
    if (shexp_gate_inp_bf16 != nullptr) {
        const float* xm = mixed_x + static_cast<size_t>(m) * kHiddenSize;
        float g_dot = 0.0f;
        for (int v_idx = lane; v_idx < (kHiddenSize >> 3); v_idx += 32) {
            const uint4 wv = *reinterpret_cast<const uint4*>(shexp_gate_inp_bf16 + v_idx * 8);
            const float4 x_lo = *reinterpret_cast<const float4*>(xm + v_idx * 8);
            const float4 x_hi = *reinterpret_cast<const float4*>(xm + v_idx * 8 + 4);
            g_dot += bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) * x_lo.x
                   + bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16))     * x_lo.y
                   + bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) * x_lo.z
                   + bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16))     * x_lo.w
                   + bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)) * x_hi.x
                   + bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16))     * x_hi.y
                   + bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)) * x_hi.z
                   + bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16))     * x_hi.w;
        }
        g_dot = warp_reduce_sum(g_dot);
        if (lane == 0) out_shexp_scale[m] = fast_sigmoid(g_dot);
    } else if (lane == 0) {
        out_shexp_scale[m] = 1.0f;
    }
}

// Cold K=2048 BF16 router. One CTA per 16x8 output tile stages all
// operands in registers. The consumer warp preserves the low-then-high
// HMMA order of bf16_mma_hilo_kernel<1>, including the K=16 boundaries.
// Extra CTAs compute the shared-expert gates while the projection runs.
template<int Threads>
__global__ __launch_bounds__(Threads)
void bf16_router_kernel(const uint16_t* __restrict__ w,
                         const float* __restrict__ x,
                         float* __restrict__ y,
                         const uint16_t* __restrict__ gate,
                         float* __restrict__ scales, int M) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * 8;
    if (blockIdx.x == kNumExperts / 16) {
        if (tid < 256 && m0 + tid / 32 < M)
            moe_compute_shexp_gate(gate, x, scales, m0 + tid / 32, lane);
        return;
    }
    constexpr int Steps = 32;
    constexpr int kSlices = kHiddenSize / (Steps * 16);
    constexpr int kLoads = Steps * 32 / Threads;
    static_assert(kLoads * Threads == Steps * 32 && Threads >= 256);
    __shared__ uint4 weights[Steps * 32];
    __shared__ uint4 activations[Steps * 32];
    const int row = blockIdx.x * 16;
    uint4 ww[kSlices][kLoads], xx[kSlices][kLoads];
    #pragma unroll
    for (int s = 0; s < kSlices; ++s) {
        #pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int slot = tid + i * Threads;
            const int g = (slot >> 2) & 7;
            const int k = 16 * (s * Steps + (slot >> 5)) + 4 * (slot & 3);
            const auto* a = w + (row + g) * kHiddenSize + k;
            const uint2 a0 = *reinterpret_cast<const uint2*>(a);
            const uint2 a1 = *reinterpret_cast<const uint2*>(a + 8 * kHiddenSize);
            const float4 b = *reinterpret_cast<const float4*>(x + min(m0 + g, M - 1) * kHiddenSize + k);
            ww[s][i] = make_uint4(a0.x, a1.x, a0.y, a1.y);
            auto pack = [](float u, float v) {
                const __nv_bfloat162 hi = __floats2bfloat162_rn(u, v);
                const float2 f = __bfloat1622float2(hi);
                const __nv_bfloat162 lo = __floats2bfloat162_rn(u - f.x, v - f.y);
                return make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                                  *reinterpret_cast<const uint32_t*>(&hi));
            };
            const auto b0 = pack(b.x, b.y);
            const auto b1 = pack(b.z, b.w);
            xx[s][i] = make_uint4(b0.x, b1.x, b0.y, b1.y);
        }
    }
    float acc[4] = {};
    #pragma unroll
    for (int s = 0; s < kSlices; ++s) {
        if (s > 0) __syncthreads();
        #pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            weights[tid + i * Threads] = ww[s][i];
            activations[tid + i * Threads] = xx[s][i];
        }
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int j = 0; j < Steps; ++j) {
                const uint4 a = weights[j * 32 + lane];
                const uint4 b = activations[j * 32 + lane];
                mma_bf16_m16n8k16(acc, a.x, a.y, a.z, a.w, b.x, b.y);
                mma_bf16_m16n8k16(acc, a.x, a.y, a.z, a.w, b.z, b.w);
            }
        }
    }
    if (tid < 32) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int m = m0 + (tid & 3) * 2 + t;
            if (m < M) {
                const int idx = m * kNumExperts + row + tid / 4;
                y[idx] = acc[t];
                y[idx + 8] = acc[t + 2];
            }
        }
    }
}

template<bool ComputeGate>
__global__ __launch_bounds__(128)
void moe_softmax_top8_and_shexp_gate_kernel(const float* __restrict__ logits_256,
                                            const uint16_t* __restrict__ shexp_gate_inp_bf16,
                                            const float* __restrict__ mixed_x,
                                            int32_t* __restrict__ out_topk_ids,
                                            float* __restrict__ out_topk_w,
                                            float* __restrict__ out_shexp_scale,
                                            int M) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int m    = static_cast<int>(blockIdx.x) * 4 + warp;
    if (m >= M) return;

    if constexpr (ComputeGate) moe_compute_shexp_gate(shexp_gate_inp_bf16, mixed_x, out_shexp_scale, m, lane);

    const float* row_l = logits_256 + static_cast<size_t>(m) * kNumExperts;
    float p[8];
    float local_max = -1e38f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] = row_l[j * 32 + lane];
        local_max = fmaxf(local_max, p[j]);
    }
    const float max_l = warp_reduce_max(local_max);

    float local_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] = expf(p[j] - max_l);
        local_sum += p[j];
    }
    const float inv_sum = 1.0f / warp_reduce_sum(local_sum);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] *= inv_sum;
    }

    float picked_w = 0.0f;
    int32_t picked_e = 0;

    #pragma unroll
    for (int round = 0; round < kNumExpertsUsed; ++round) {
        float best_p = -1.0f;
        int32_t best_e = kNumExperts;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int32_t e = j * 32 + lane;
            // Ascending scan preserves the smallest expert ID on ties.
            if (p[j] > best_p) {
                best_p = p[j];
                best_e = e;
            }
        }

        // The remaining softmax entries are nonnegative. REDUX on
        // their IEEE bits preserves order, including underflow ties.
        const int max_bits = __reduce_max_sync(0xffffffffu, __float_as_int(best_p));
        best_e = __reduce_min_sync(0xffffffffu, __float_as_int(best_p) == max_bits ? best_e : kNumExperts);
        best_p = __int_as_float(max_bits);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j * 32 + lane == best_e) p[j] = -2.0f;
        }
        if (lane == round) {
            picked_w = best_p;
            picked_e = best_e;
        }
    }

    const float sum_top8 = warp_reduce_sum((lane < kNumExpertsUsed) ? picked_w : 0.0f);
    const float denom    = fmaxf(sum_top8, 6.103515625e-5f);
    if (lane < kNumExpertsUsed) {
        out_topk_ids[m * kNumExpertsUsed + lane] = picked_e;
        out_topk_w[m * kNumExpertsUsed + lane]   = picked_w / denom;
    }
}

// ===========================================================================
// 2. Ultra-Low-Latency M=1 Direct 8-Expert Streaming Kernels (Zero CSR overhead!)
// ===========================================================================
__global__ __launch_bounds__(128)
void moe_m1_gate_up_swiglu_kernel(const uint8_t* __restrict__ experts_base,
                                  uint64_t expert_stride,
                                  const int32_t* __restrict__ topk_ids,
                                  const float* __restrict__ mixed_x,
                                  float* __restrict__ out_interm) {
    __shared__ float smem_x_split8[kHiddenSize];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int idx = tid; idx < (kHiddenSize >> 1); idx += 128) {
        const int grp16 = idx >> 3;
        const int j     = idx & 7;
        smem_x_split8[grp16 * 16 + 2 * j]     = mixed_x[grp16 * 16 + j];
        smem_x_split8[grp16 * 16 + 2 * j + 1] = mixed_x[grp16 * 16 + j + 8];
    }
    __syncthreads();

    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int slot = static_cast<int>(blockIdx.y);
    if (row >= kExpertFfSize) return;

    const int e = topk_ids[slot];
    const uint8_t* exp_ptr = experts_base + static_cast<uint64_t>(e) * expert_stride;
    const float4 tail      = *reinterpret_cast<const float4*>(exp_ptr + 3 * kExpertMatrixBytes);
    const float s_gate     = tail.x;
    const float s_up       = tail.y;

    constexpr int kBlocksPerRow = kHiddenSize / 64; // 32
    const BlockNvfp4* gate_row = reinterpret_cast<const BlockNvfp4*>(
        exp_ptr + static_cast<size_t>(row) * kBlocksPerRow * sizeof(BlockNvfp4));
    const BlockNvfp4* up_row = reinterpret_cast<const BlockNvfp4*>(
        exp_ptr + kExpertMatrixBytes + static_cast<size_t>(row) * kBlocksPerRow * sizeof(BlockNvfp4));

    const int blk_in_step = lane >> 2;
    const int sub_s       = lane & 3;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    #pragma unroll
    for (int b_base = 0; b_base < kBlocksPerRow; b_base += 8) {
        const int b = b_base + blk_in_step;
        const float* x16 = smem_x_split8 + (b * 4 + sub_s) * 16;

        const float4 x0 = *reinterpret_cast<const float4*>(x16 + 0);
        const float4 x1 = *reinterpret_cast<const float4*>(x16 + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(x16 + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(x16 + 12);

        auto dot_sub16 = [&](const BlockNvfp4& blk) -> float {
            const float d_sub = ue4m3_to_f32(blk.d[sub_s]);
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs + sub_s * 8);
            uint32_t f_lo[4], f_hi[4];
            cvt_e2m1x8_to_f16x2(q32[0], f_lo);
            cvt_e2m1x8_to_f16x2(q32[1], f_hi);

            const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&f_lo[0]));
            const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&f_lo[1]));
            const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&f_lo[2]));
            const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&f_lo[3]));
            const float2 p4 = __half22float2(*reinterpret_cast<const __half2*>(&f_hi[0]));
            const float2 p5 = __half22float2(*reinterpret_cast<const __half2*>(&f_hi[1]));
            const float2 p6 = __half22float2(*reinterpret_cast<const __half2*>(&f_hi[2]));
            const float2 p7 = __half22float2(*reinterpret_cast<const __half2*>(&f_hi[3]));

            const float s = (p0.x * x0.x + p0.y * x0.y + p1.x * x0.z + p1.y * x0.w)
                          + (p2.x * x1.x + p2.y * x1.y + p3.x * x1.z + p3.y * x1.w)
                          + (p4.x * x2.x + p4.y * x2.y + p5.x * x2.z + p5.y * x2.w)
                          + (p6.x * x3.x + p6.y * x3.y + p7.x * x3.z + p7.y * x3.w);
            return d_sub * s;
        };

        g_acc += dot_sub16(gate_row[b]);
        u_acc += dot_sub16(up_row[b]);
    }

    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);

    if (lane == 0) {
        out_interm[slot * kExpertFfSize + row] = fast_silu(g_acc * s_gate) * (u_acc * s_up);
    }
}

__global__ __launch_bounds__(128)
void moe_m1_down_and_combine_kernel(const uint8_t* __restrict__ experts_base,
                                    uint64_t expert_stride,
                                    const int32_t* __restrict__ topk_ids,
                                    const float* __restrict__ topk_w,
                                    const float* __restrict__ shexp_scale,
                                    const float* __restrict__ interm_8x512,
                                    float* __restrict__ inout_block_out) {
    __shared__ float smem_interm_split8[kNumExpertsUsed][kExpertFfSize];
    __shared__ int32_t smem_e[kNumExpertsUsed];
    __shared__ float   smem_w[kNumExpertsUsed];
    __shared__ float   smem_sdown[kNumExpertsUsed];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < kNumExpertsUsed) {
        const int e = topk_ids[tid];
        smem_e[tid] = e;
        smem_w[tid] = topk_w[tid];
        const float4 tail = *reinterpret_cast<const float4*>(
            experts_base + static_cast<uint64_t>(e) * expert_stride + 3 * kExpertMatrixBytes);
        smem_sdown[tid] = tail.z;
    }

    for (int idx = tid; idx < (kNumExpertsUsed * kExpertFfSize) / 2; idx += 128) {
        const int slot  = idx / (kExpertFfSize / 2);
        const int rem   = idx % (kExpertFfSize / 2);
        const int grp16 = rem >> 3;
        const int j     = rem & 7;
        const float* src = interm_8x512 + slot * kExpertFfSize + grp16 * 16;
        smem_interm_split8[slot][grp16 * 16 + 2 * j]     = src[j];
        smem_interm_split8[slot][grp16 * 16 + 2 * j + 1] = src[j + 8];
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= kHiddenSize) return;

    const int blk_idx = lane >> 2;
    const int sub_s   = lane & 3;

    float total_routed = 0.0f;

    #pragma unroll
    for (int slot = 0; slot < kNumExpertsUsed; ++slot) {
        const uint8_t* down_base = experts_base + static_cast<uint64_t>(smem_e[slot]) * expert_stride + 2 * kExpertMatrixBytes;
        const BlockNvfp4& blk = reinterpret_cast<const BlockNvfp4*>(
            down_base + static_cast<size_t>(row) * 8 * sizeof(BlockNvfp4))[blk_idx];

        const float d_sub = ue4m3_to_f32(blk.d[sub_s]);
        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk.qs + sub_s * 8);
        uint32_t f_lo[4], f_hi[4];
        cvt_e2m1x8_to_f16x2(q32[0], f_lo);
        cvt_e2m1x8_to_f16x2(q32[1], f_hi);

        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&f_lo[0]));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&f_lo[1]));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&f_lo[2]));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&f_lo[3]));
        const float2 p4 = __half22float2(*reinterpret_cast<const __half2*>(&f_hi[0]));
        const float2 p5 = __half22float2(*reinterpret_cast<const __half2*>(&f_hi[1]));
        const float2 p6 = __half22float2(*reinterpret_cast<const __half2*>(&f_hi[2]));
        const float2 p7 = __half22float2(*reinterpret_cast<const __half2*>(&f_hi[3]));

        const float* x16 = &smem_interm_split8[slot][(blk_idx * 4 + sub_s) * 16];
        const float4 x0 = *reinterpret_cast<const float4*>(x16 + 0);
        const float4 x1 = *reinterpret_cast<const float4*>(x16 + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(x16 + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(x16 + 12);

        float dot = d_sub * ((p0.x * x0.x + p0.y * x0.y + p1.x * x0.z + p1.y * x0.w) +
                             (p2.x * x1.x + p2.y * x1.y + p3.x * x1.z + p3.y * x1.w) +
                             (p4.x * x2.x + p4.y * x2.y + p5.x * x2.z + p5.y * x2.w) +
                             (p6.x * x3.x + p6.y * x3.y + p7.x * x3.z + p7.y * x3.w));
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            total_routed += (smem_w[slot] * smem_sdown[slot]) * dot;
        }
    }

    if (lane == 0) {
        inout_block_out[row] = inout_block_out[row] * shexp_scale[0] + total_routed;
    }
}

// ===========================================================================
// 3. Device CSR grouping for both tiled kernels
// ===========================================================================
// Each thread reads eight elements once, retaining the split-8 pair
// order used by the HMMA fragments. The maxima of nonnegative finite
// magnitudes have the same ordering as their unsigned bit patterns.
template<int Cols>
__device__ __forceinline__
void prep_split8_f16(const float* __restrict__ x, uint32_t* __restrict__ out,
                     float* __restrict__ scale, int r) {
    constexpr int kWarps = Cols / (8 * 32);
    __shared__ float warp_max[kWarps];
    const int tid = threadIdx.x;
    const int k = (tid / 2) * 16 + 4 * (tid & 1);
    const auto* p = reinterpret_cast<const float4*>(x + r * Cols + k);
    const float4 lo = p[0], hi = p[2];
    auto peak = [](float4 v) {
        return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    };
    const float m = fmaxf(0.0f, fmaxf(peak(lo), peak(hi)));
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(m)));
    if ((tid & 31) == 0) warp_max[tid >> 5] = amax;
    __syncthreads();
    float gmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < kWarps; ++i) gmax = fmaxf(gmax, warp_max[i]);
    if (tid == 0) scale[r] = gmax > 0.0f ? gmax * (1.0f / 2048.0f) : 1.0f;
    const float inv = gmax > 0.0f ? 2048.0f / gmax : 0.0f;
    auto pack = [&](float a, float b) {
        const __half2_raw h = __floats2half2_rn(a * inv, b * inv);
        return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
    };
    reinterpret_cast<uint4*>(out)[r * (Cols / 8) + tid] =
        make_uint4(pack(lo.x, hi.x), pack(lo.y, hi.y), pack(lo.z, hi.z), pack(lo.w, hi.w));
}

__global__ __launch_bounds__(kExpertFfSize / 8)
void moe_prep_split8_f16_kernel(const float* __restrict__ x, uint32_t* __restrict__ out,
                               float* __restrict__ scale, const uint8_t* active) {
    const int r = blockIdx.x;
    if (!active || active[r / kNumExpertsUsed])
        prep_split8_f16<kExpertFfSize>(x, out, scale, r);
}

// During decode, block 0 builds the route table in parallel with one
// input-packing block per token. Both sets of writes are consumed only
// by the next kernel, so no grid-wide synchronization is required.
__global__ __launch_bounds__(256)
void moe_build_csr_tiles_kernel(const int32_t* __restrict__ topk_ids,
                                int32_t* __restrict__ out_offsets,
                                int32_t* __restrict__ sorted_pairs,
                                int32_t* __restrict__ tile_expert,
                                int32_t* __restrict__ tile_off,
                                int32_t* __restrict__ tile_cnt,
                                int32_t* __restrict__ out_num_tiles,
                                int M, int tile_m, const uint8_t* active,
                                const float* x, uint32_t* out_f16, float* scale) {
    if (blockIdx.x != 0) {
        static_assert(kHiddenSize == 256 * 8);
        const int r = blockIdx.x - 1;
        if (!active || active[r]) prep_split8_f16<kHiddenSize>(x, out_f16, scale, r);
        return;
    }
    __shared__ int32_t smem_cnt[256];
    __shared__ uint32_t warp_sums[8];

    const int tid = static_cast<int>(threadIdx.x); // 0..255 = expert e
    smem_cnt[tid] = 0;
    __syncthreads();

    const int total_assign = M * kNumExpertsUsed;
    for (int i = tid; i < total_assign; i += 256) {
        if (active && !active[i / kNumExpertsUsed]) continue;
        const int e = topk_ids[i];
        if (e >= 0 && e < kNumExperts) {
            atomicAdd(&smem_cnt[e], 1);
        }
    }
    __syncthreads();

    // Scan the token and tile counts together. At most 32,768 pairs fit in
    // one chunk, so the low half cannot carry into the tile count.
    static_assert(kWorkspaceChunkM * kNumExpertsUsed <= 65535);
    const int lane = tid & 31, warp = tid >> 5;
    const int e_total = smem_cnt[tid];
    const int n_tiles = (e_total + tile_m - 1) >> (tile_m == 8 ? 3 : tile_m == 16 ? 4 : 6);
    const uint32_t counts = (n_tiles << 16) | e_total;
    uint32_t inclusive = counts;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t other = __shfl_up_sync(0xffffffffu, inclusive, i);
        if (lane >= i) inclusive += other;
    }
    if (lane == 31) warp_sums[warp] = inclusive;
    __syncthreads();

    uint32_t prefix = inclusive - counts;
    #pragma unroll
    for (int i = 0; i < 7; ++i) if (warp > i) prefix += warp_sums[i];

    const int e_off = prefix & 65535;
    const int t_base = prefix >> 16;
    if (tid == kNumExperts - 1) {
        *out_num_tiles = t_base + n_tiles;
        out_offsets[kNumExperts] = e_off + e_total;
    }
    out_offsets[tid] = e_off;
    smem_cnt[tid] = e_off;
    __syncthreads();

    for (int i = tid; i < total_assign; i += 256) {
        if (active && !active[i / kNumExpertsUsed]) continue;
        const int e = topk_ids[i];
        if (e >= 0 && e < kNumExperts) {
            const int pos = atomicAdd(&smem_cnt[e], 1);
            sorted_pairs[pos] = i; // pair_idx = (m << 3) | k
        }
    }

    for (int t = 0; t < n_tiles; ++t) {
        const int sub_off = t * tile_m;
        tile_expert[t_base + t] = tid;
        tile_off[t_base + t]    = e_off + sub_off;
        tile_cnt[t_base + t]    = min(tile_m, e_total - sub_off);
    }
}

// ===========================================================================
// 4. Decode M=2..64 with persistent cp.async.bulk 16-row streaming and
//    Register-Held Activations on HMMA.16816 (tile_m = 8)
// ===========================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mb_init_1(uint64_t* bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32_addr(bar)) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32_addr(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_load_smem(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32_addr(dst)), "l"(src), "r"(bytes), "r"(smem_u32_addr(bar)) : "memory");
}
__device__ __forceinline__ void mb_wait_parity(uint64_t* bar, uint32_t phase) {
    asm volatile("{\n.reg .pred p;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@p bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 :: "r"(smem_u32_addr(bar)), "r"(phase), "r"(0x989680u) : "memory");
}
#endif

__device__ __forceinline__ uint32_t decode_scale(const BlockNvfp4& b, int s) {
    const uint32_t scales = sanitize_ue4m3_x4(*reinterpret_cast<const uint32_t*>(b.d));
    const uint16_t packed = static_cast<uint16_t>(((scales >> (s * 8)) & 255u) * 257u);
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(packed));
    return h;
}

// Convert 2 split-8 NVFP4 bytes (at `qs_pair_u16`: low byte = pair 2*c, high byte = pair 2*c+1) * `dup_scale` -> (a_lo, a_hi)
__device__ __forceinline__ void decode_nvfp4_2pairs_f16x2(uint16_t qs_pair_u16, uint32_t dup_scale_f16x2,
                                                          uint32_t& out_a_lo, uint32_t& out_a_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t r0, r1;
    const uint16_t b_lo = static_cast<uint16_t>(qs_pair_u16 & 0x00FFu);
    const uint16_t b_hi = static_cast<uint16_t>((qs_pair_u16 >> 8) & 0x00FFu);
    asm("{\n"
        "  .reg .b8 t0, t1;\n"
        "  cvt.u8.u16 t0, %2;\n"
        "  cvt.u8.u16 t1, %3;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, t0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, t1;\n"
        "}\n"
        : "=r"(r0), "=r"(r1)
        : "h"(b_lo), "h"(b_hi));
    out_a_lo = scale_f16x2_u32(r0, dup_scale_f16x2);
    out_a_hi = scale_f16x2_u32(r1, dup_scale_f16x2);
#else
    (void)qs_pair_u16; (void)dup_scale_f16x2;
    out_a_lo = out_a_hi = 0u;
#endif
}

// Give each group of eight neighboring CTAs a contiguous range of
// weights. Stripe that range across the CTAs so simultaneous requests
// tend to cover adjacent rows of the same expert. All items have the
// same number of MMAs irrespective of the number of valid tokens.
constexpr int kWays = 8;
static_assert(kBlackwellSms % kWays == 0);
template<int SubTiles>
__device__ __forceinline__ int2 moe_decode_range(int tiles) {
    static_assert(SubTiles % kWays == 0);
    const int stripes = tiles * (SubTiles / kWays);
    const int parts = gridDim.x / kWays;
    const int part = blockIdx.x / kWays;
    const int lane = blockIdx.x % kWays;
    return make_int2(part * stripes / parts * kWays + lane,
                     (part + 1) * stripes / parts * kWays);
}

// Persistent Double-Buffered cp.async.bulk Gate+Up+SwiGLU kernel for eight-token tiles
// Each work item streams 8 Gate rows (9,216 B) + 8 Up rows (9,216 B) = 18,432 B into 1 stage so ONE HMMA.16816
// computes 8 Gate rows (top half g=0..7) and 8 Up rows (bottom half g+8=8..15) simultaneously across up to 8 tokens!
__global__ __launch_bounds__(256)
void moe_narrow_bulk_gate_up_swiglu_kernel(const uint8_t* __restrict__ experts_base,
                                           uint64_t expert_stride,
                                           const int32_t* __restrict__ sorted_pairs,
                                           const int32_t* __restrict__ tile_expert,
                                           const int32_t* __restrict__ tile_off,
                                           const int32_t* __restrict__ tile_cnt,
                                           const int32_t* __restrict__ d_num_tiles,
                                           const uint32_t* __restrict__ x_split8_f16x2,
                                           const float* __restrict__ x_row_scale,
                                           float* __restrict__ out_routed_interm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int kBlocksPerRow = kHiddenSize / 64;                      // 32
    constexpr int kRowBytes     = kBlocksPerRow * sizeof(BlockNvfp4);    // 1152 B (16B aligned!)
    constexpr int kHalfBytes    = 8 * kRowBytes;                         // 9216 B
    constexpr int kStageBytes   = 2 * kHalfBytes;                        // 18432 B
    constexpr int kSubTiles     = kExpertFfSize / 8;                     // 64 subtiles per expert tile
    constexpr int kStages       = 2;

    // Skew two-row chunks so the eight groups no longer all address
    // the same bank range at the 1152-byte row pitch.
    constexpr int kChunks = 4;
    constexpr int kChunkBytes = kHalfBytes / kChunks;
    constexpr int kPitch = kChunkBytes + 16;
    __shared__ __align__(128) uint8_t smem_tile[kStages][2 * kChunks * kPitch];
    __shared__ float partial[2][8][16][9];                            // 9.0 KiB
    __shared__ __align__(8) uint64_t bar[kStages];

    const int2 range = moe_decode_range<kSubTiles>(*d_num_tiles);
    const int i0 = range.x, i1 = range.y;
    if (i0 >= i1) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wp   = tid >> 5;                      // 0..7 (each warp owns 4 BlockNvfp4 blocks: kb = wp + 8*j!)
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int c    = lane & 3;                      // 0..3

    // Avoid another global metadata read while streaming the same tile.
    int held_ti = -1;
    const uint8_t* held_ptr = nullptr;
    auto request_item = [&](int item, int slot) {
        const int ti = item >> 6;
        const int r0 = (item & 63) << 3;
        const uint8_t* exp_ptr = ti == held_ti ? held_ptr :
            experts_base + static_cast<uint64_t>(tile_expert[ti]) * expert_stride;
        const uint8_t* src_g   = exp_ptr + static_cast<size_t>(r0) * kRowBytes;
        const uint8_t* src_u   = exp_ptr + kExpertMatrixBytes + static_cast<size_t>(r0) * kRowBytes;
        if (lane == 0) mb_expect_tx(&bar[slot], kStageBytes);
        __syncwarp();
        if (lane < 2 * kChunks) {
            const auto* src = (lane < kChunks ? src_g : src_u) + (lane % kChunks) * kChunkBytes;
            bulk_load_smem(smem_tile[slot] + lane * kPitch, src, kChunkBytes, &bar[slot]);
        }
    };

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) mb_init_1(&bar[s]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < 32) {
        __syncwarp();
        for (int s = 0; s < kStages && (i0 + s * kWays) < i1; ++s) request_item(i0 + s * kWays, s);
    }
    __syncthreads();

    uint2 xb[4][4];
    int epilogue_pair = 0;
    float epilogue_scale = 0.0f;
    int t_off = 0, t_cnt = 0;
    float s_gate = 1.0f, s_up = 1.0f;

    for (int item = i0, step = 0; item < i1; item += kWays, ++step) {
        const int ti = item >> 6;
        const int r0 = (item & 63) << 3;

        if (ti != held_ti) {
            held_ti = ti;
            t_off   = tile_off[ti];
            t_cnt   = tile_cnt[ti];
            held_ptr = experts_base + static_cast<uint64_t>(tile_expert[ti]) * expert_stride;
            const float4 tail = *reinterpret_cast<const float4*>(held_ptr + 3 * kExpertMatrixBytes);
            s_gate = tail.x;
            s_up   = tail.y;
            if (tid < t_cnt * 8) {
                epilogue_pair = sorted_pairs[t_off + (tid >> 3)];
                epilogue_scale = x_row_scale[epilogue_pair >> 3];
            }

            const int pair_g = (g < t_cnt) ? sorted_pairs[t_off + g] : -1;
            const uint32_t* xr = (pair_g >= 0)
                ? (x_split8_f16x2 + static_cast<size_t>(pair_g >> 3) * (kHiddenSize >> 1))
                : nullptr;

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = wp + 8 * j;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (xr != nullptr) {
                        const int kp = kb * 32 + s * 8 + 2 * c;
                        xb[j][s] = *reinterpret_cast<const uint2*>(xr + kp);
                    } else {
                        xb[j][s] = make_uint2(0, 0);
                    }
                }
            }
        }

        const int slot = step & 1;
        mb_wait_parity(&bar[slot], static_cast<uint32_t>((step >> 1) & 1));

        const auto* gate_row = smem_tile[slot] + g * kRowBytes + (g / 2) * 16;
        const auto* w_gate = reinterpret_cast<const BlockNvfp4*>(gate_row);
        const auto* w_up = reinterpret_cast<const BlockNvfp4*>(gate_row + kChunks * kPitch);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kb = wp + 8 * j;
            const BlockNvfp4& bg = w_gate[kb];
            const BlockNvfp4& bu = w_up[kb];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t hg = decode_scale(bg, s);
                const uint32_t hu = decode_scale(bu, s);
                const uint16_t qg = *reinterpret_cast<const uint16_t*>(bg.qs + s * 8 + 2 * c);
                const uint16_t qu = *reinterpret_cast<const uint16_t*>(bu.qs + s * 8 + 2 * c);
                uint32_t a0, a2, a1, a3;
                decode_nvfp4_2pairs_f16x2(qg, hg, a0, a2);
                decode_nvfp4_2pairs_f16x2(qu, hu, a1, a3);
                mma_f16_m16n8k16(acc, a0, a1, a2, a3, xb[j][s].x, xb[j][s].y);
            }
        }

        // The barrier that publishes the next tile's partials also
        // protects this buffer from reuse two iterations later.
        auto& s_part = partial[step & 1];
        const int c0 = 2 * c;
        const int c1 = c0 + 1;
        if (c0 < t_cnt) {
            s_part[c0][g][wp]     = acc[0];
            s_part[c0][g + 8][wp] = acc[2];
        }
        if (c1 < t_cnt) {
            s_part[c1][g][wp]     = acc[1];
            s_part[c1][g + 8][wp] = acc[3];
        }
        __syncthreads();

        if (wp == 7 && (item + kStages * kWays) < i1) {
            request_item(item + kStages * kWays, slot);
        }

        if (tid < t_cnt * 8) {
            const int col = tid >> 3;
            const int rl  = tid & 7;
            const float* pg = s_part[col][rl];
            const float* pu = s_part[col][rl + 8];
            const float g_sum = ((pg[0] + pg[4]) + (pg[2] + pg[6])) + ((pg[1] + pg[5]) + (pg[3] + pg[7]));
            const float u_sum = ((pu[0] + pu[4]) + (pu[2] + pu[6])) + ((pu[1] + pu[5]) + (pu[3] + pu[7]));
            const int pair_idx = epilogue_pair;
            const float sx     = epilogue_scale;
            out_routed_interm[static_cast<size_t>(pair_idx) * kExpertFfSize + r0 + rl] =
                fast_silu(g_sum * (sx * s_gate)) * (u_sum * (sx * s_up));
        }
    }
#endif
}

// Persistent Triple-Buffered cp.async.bulk Down kernel for eight-token tiles (4,608 B/stage)
__global__ __launch_bounds__(256)
void moe_narrow_bulk_down_kernel(const uint8_t* __restrict__ experts_base,
                                 uint64_t expert_stride,
                                 const int32_t* __restrict__ sorted_pairs,
                                 const int32_t* __restrict__ tile_expert,
                                 const int32_t* __restrict__ tile_off,
                                 const int32_t* __restrict__ tile_cnt,
                                 const int32_t* __restrict__ d_num_tiles,
                                 const uint32_t* __restrict__ interm_split8_f16x2,
                                 const float* __restrict__ interm_row_scale,
                                 float* __restrict__ out_routed_down) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int kBlocksPerRow = kExpertFfSize / 64;                    // 8
    constexpr int kRowBytes     = kBlocksPerRow * sizeof(BlockNvfp4);    // 288 B (16B aligned!)
    constexpr int kStageBytes   = 16 * kRowBytes;                        // 4608 B
    constexpr int kSubTiles     = kHiddenSize / 16;                      // 128 subtiles per expert tile
    constexpr int kStages       = 3;

    __shared__ __align__(128) uint8_t smem_tile[kStages][kStageBytes];   // 13.5 KiB
    __shared__ float partial[2][8][16][9];                            // 9.0 KiB
    __shared__ __align__(8) uint64_t bar[kStages];

    const int2 range = moe_decode_range<kSubTiles>(*d_num_tiles);
    const int i0 = range.x, i1 = range.y;
    if (i0 >= i1) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wp   = tid >> 5;                      // 0..7 (each warp owns 1 BlockNvfp4 block: kb = wp!)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int c    = lane & 3;

    // Avoid another global metadata read while streaming the same tile.
    int held_ti = -1;
    const uint8_t* held_ptr = nullptr;
    auto request_item = [&](int item, int slot) {
        const int ti = item >> 7;
        const int r0 = (item & 127) << 4;
        const uint8_t* exp_ptr = ti == held_ti ? held_ptr :
            experts_base + static_cast<uint64_t>(tile_expert[ti]) * expert_stride;
        const uint8_t* src_d   = exp_ptr + 2 * kExpertMatrixBytes + static_cast<size_t>(r0) * kRowBytes;
        mb_expect_tx(&bar[slot], kStageBytes);
        bulk_load_smem(smem_tile[slot], src_d, kStageBytes, &bar[slot]);
    };

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) mb_init_1(&bar[s]);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int s = 0; s < kStages && (i0 + s * kWays) < i1; ++s) request_item(i0 + s * kWays, s);
    }
    __syncthreads();

    uint2 xb[4];
    int epilogue_pair = 0;
    float epilogue_scale = 0.0f;
    int t_off = 0, t_cnt = 0;
    float s_down = 1.0f;

    for (int item = i0, step = 0; item < i1; item += kWays, ++step) {
        const int ti = item >> 7;
        const int r0 = (item & 127) << 4;

        if (ti != held_ti) {
            held_ti = ti;
            t_off   = tile_off[ti];
            t_cnt   = tile_cnt[ti];
            held_ptr = experts_base + static_cast<uint64_t>(tile_expert[ti]) * expert_stride;
            const float4 tail = *reinterpret_cast<const float4*>(held_ptr + 3 * kExpertMatrixBytes);
            s_down = tail.z;
            if (tid < t_cnt * 16) {
                epilogue_pair = sorted_pairs[t_off + (tid >> 4)];
                epilogue_scale = interm_row_scale[epilogue_pair];
            }

            const int pair_g = (g < t_cnt) ? sorted_pairs[t_off + g] : -1;
            const uint32_t* xr = (pair_g >= 0)
                ? (interm_split8_f16x2 + static_cast<size_t>(pair_g) * (kExpertFfSize >> 1) + wp * 32)
                : nullptr;

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (xr != nullptr) {
                    xb[s] = *reinterpret_cast<const uint2*>(xr + s * 8 + 2 * c);
                } else {
                    xb[s] = make_uint2(0, 0);
                }
            }
        }

        const int slot = step % kStages;
        mb_wait_parity(&bar[slot], static_cast<uint32_t>((step / kStages) & 1));

        const BlockNvfp4& bd0 = reinterpret_cast<const BlockNvfp4*>(smem_tile[slot] + g * kRowBytes)[wp];
        const BlockNvfp4& bd1 = reinterpret_cast<const BlockNvfp4*>(smem_tile[slot] + (g + 8) * kRowBytes)[wp];

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t h0 = decode_scale(bd0, s);
            const uint32_t h1 = decode_scale(bd1, s);
            const uint16_t q0 = *reinterpret_cast<const uint16_t*>(bd0.qs + s * 8 + 2 * c);
            const uint16_t q1 = *reinterpret_cast<const uint16_t*>(bd1.qs + s * 8 + 2 * c);
            uint32_t a0, a2, a1, a3;
            decode_nvfp4_2pairs_f16x2(q0, h0, a0, a2);
            decode_nvfp4_2pairs_f16x2(q1, h1, a1, a3);
            mma_f16_m16n8k16(acc, a0, a1, a2, a3, xb[s].x, xb[s].y);
        }

        // The barrier that publishes the next tile's partials also
        // protects this buffer from reuse two iterations later.
        auto& s_part = partial[step & 1];
        const int c0 = 2 * c;
        const int c1 = c0 + 1;
        if (c0 < t_cnt) {
            s_part[c0][g][wp]     = acc[0];
            s_part[c0][g + 8][wp] = acc[2];
        }
        if (c1 < t_cnt) {
            s_part[c1][g][wp]     = acc[1];
            s_part[c1][g + 8][wp] = acc[3];
        }
        __syncthreads();

        if (tid == 224 && (item + kStages * kWays) < i1) {
            request_item(item + kStages * kWays, slot);
        }

        if (tid < t_cnt * 16) {
            const int col = tid >> 4;
            const int rl  = tid & 15;
            const float* pd = s_part[col][rl];
            const float d_sum = ((pd[0] + pd[4]) + (pd[2] + pd[6])) + ((pd[1] + pd[5]) + (pd[3] + pd[7]));
            const int pair_idx = epilogue_pair;
            const float sx     = epilogue_scale;
            out_routed_down[static_cast<size_t>(pair_idx) * kHiddenSize + r0 + rl] = d_sum * (sx * s_down);
        }
    }
#endif
}

// ===========================================================================
// 5. Grouped prefill from M=25 uses native Blackwell sm_121a mxf4nvf4
//    with two-term residual NVFP4 activations. Stream full weight rows
//    through M=256 and switch to 64 x 128 x 128 tiles for larger chunks.
// ===========================================================================

// The E2M1 pairs use the split-eight layout. Decode both halves at
// once, retaining separate FP32 multiply and subtract roundings so that
// the residual quantizer sees exactly the original values.
__device__ __forceinline__ float residual_nvfp4(float (&x)[16], const uint32_t (&w)[2], float scale) {
    float peak = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t halves[4];
        cvt_e2m1x8_to_f16x2(w[i], halves);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 q = __half22float2(*reinterpret_cast<const __half2*>(&halves[j]));
            const int p = 4 * i + j;
            x[p] -= __fmul_rn(q.x, scale);
            x[p + 8] -= __fmul_rn(q.y, scale);
            peak = fmaxf(peak, fmaxf(fabsf(x[p]), fabsf(x[p + 8])));
        }
    }
    return peak;
}

// Two-Term Residual NVFP4 Token Quantizer (1 warp = 32 lanes per row; NBL=4 for K=2048, NBL=1 for K=512)
// Achieves ~8-bit effective activation fidelity on 452 TFLOPS mxf4nvf4 Tensor Cores while reading weights ONCE!
template <int NBL, int Cols>
__global__ __launch_bounds__(128)
void moe_fp4_quantize_2term_kernel(const float* __restrict__ x,
                                   uint8_t* __restrict__ out_a4_codes,
                                   uint8_t* __restrict__ out_a4_scales,
                                   float* __restrict__ out_gs,
                                   int n_rows) {
    constexpr int kNb = Cols / 16; // 128 (Cols=2048) or 32 (Cols=512)
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r    = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (r >= n_rows) return;

    const float* xr = x + static_cast<size_t>(r) * Cols;
    float bm[NBL];
    float amax = 0.0f;

    #pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        const float4* p4 = reinterpret_cast<const float4*>(xr + 16 * b);
        float m = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = p4[q];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        bm[i] = m;
        amax  = fmaxf(amax, m);
    }
    amax = warp_reduce_max(amax);

    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) out_gs[r] = g;
    const float raw_inv_g = (g > 0.0f) ? (1.0f / g) : 0.0f;
    const float inv_g     = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;

    uint8_t* row_codes  = out_a4_codes  + static_cast<size_t>(r) * Cols;        // 2 * (Cols / 2) = Cols bytes
    uint8_t* row_scales = out_a4_scales + static_cast<size_t>(r) * (2 * kNb);   // 2 * (Cols / 16) bytes

    #pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float xv[16];
        const float4* p4 = reinterpret_cast<const float4*>(xr + 16 * b);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = p4[q];
            xv[4 * q + 0] = v.x; xv[4 * q + 1] = v.y;
            xv[4 * q + 2] = v.z; xv[4 * q + 3] = v.w;
        }

        const __nv_fp8_storage_t sb1 = __nv_cvt_float_to_fp8(bm[i] * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd1   = fp16_bits_to_f32(__nv_cvt_fp8_to_halfraw(sb1, __NV_E4M3).x);
        const float sd1_g = sd1 * g;
        const float rinv1 = (sd1_g > 0.0f) ? (1.0f / sd1_g) : 0.0f;
        const float inv1  = isfinite(rinv1) ? rinv1 : 0.0f;
        uint32_t w1[2];
        pack_e2m1_sub16(xv, inv1, w1);

        const float m2    = residual_nvfp4(xv, w1, sd1_g);
        const __nv_fp8_storage_t sb2 = __nv_cvt_float_to_fp8(m2 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd2   = fp16_bits_to_f32(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3).x);
        const float sd2_g = sd2 * g;
        const float rinv2 = (sd2_g > 0.0f) ? (1.0f / sd2_g) : 0.0f;
        const float inv2  = isfinite(rinv2) ? rinv2 : 0.0f;
        uint32_t w2[2];
        pack_e2m1_sub16(xv, inv2, w2);

        const int b1 = (b >> 3) * 16 + (b & 7);
        const int b2 = b1 + 8;
        *reinterpret_cast<uint2*>(row_codes + 8 * b1) = make_uint2(w1[0], w1[1]);
        *reinterpret_cast<uint2*>(row_codes + 8 * b2) = make_uint2(w2[0], w2[1]);
        row_scales[b1] = static_cast<uint8_t>(sb1);
        row_scales[b2] = static_cast<uint8_t>(sb2);
    }
}

// Short prefill. Each warp streams 8 gate + 8 up or 16 down rows,
// skewing every pair of rows in shared memory. Sparse expert groups
// gather activations directly from the two-term residual layout.
template<bool GateUp>
__global__ __launch_bounds__(64)
void moe_fp4_stream_kernel(const uint8_t* __restrict__ experts_base,
                           uint64_t expert_stride,
                           const int32_t* __restrict__ tile_expert,
                           const int32_t* __restrict__ tile_off,
                           const int32_t* __restrict__ tile_cnt,
                           const int32_t* __restrict__ num_tiles,
                           const int32_t* __restrict__ sorted_pairs,
                           const uint8_t* __restrict__ codes,
                           const uint8_t* __restrict__ scales,
                           const float* __restrict__ gs,
                           float* __restrict__ out_dst) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr int K = GateUp ? kHiddenSize : kExpertFfSize;
    constexpr int kRowBytes = K / 64 * sizeof(BlockNvfp4);
    constexpr int kStripeBytes = 8 * kRowBytes;
    constexpr int kChunk = kStripeBytes / 4;
    constexpr int kPitch = kStripeBytes + 64;
    __shared__ __align__(128) uint8_t stage[2][2 * kPitch];
    __shared__ __align__(8) uint64_t bars[2];

    const int y = blockIdx.y;
    if (y >= *num_tiles) return;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int group = lane / 4, c = lane & 3;
    const int rb = blockIdx.x * 2 + warp;
    const int r0 = rb * (GateUp ? 8 : 16);
    const int expert = tile_expert[y];
    const int start = tile_off[y], count = tile_cnt[y];
    const uint8_t* base = experts_base + static_cast<uint64_t>(expert) * expert_stride;
    const uint8_t* src = base + (GateUp ? 0 : 2 * kExpertMatrixBytes) + r0 * kRowBytes;
    uint64_t* bar = bars + warp;
    if (lane == 0) {
        mb_init_1(bar);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mb_expect_tx(bar, 2 * kStripeBytes);
    }
    __syncwarp();
    if (lane < 8) {
        const int n = lane & 3;
        const uint8_t* p = lane < 4 ? src : src + (GateUp ? kExpertMatrixBytes : kStripeBytes);
        bulk_load_smem(stage[warp] + lane * (kChunk + 16), p + n * kChunk, kChunk, bar);
    }
    const float4 tail = *reinterpret_cast<const float4*>(base + 3 * kExpertMatrixBytes);
    int tok[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        // Invalid rows reuse the first live row and never reach the stores.
        const int t = group + 8 * h;
        const int pos = start + (t < count ? t : 0);
        tok[h] = GateUp ? sorted_pairs[pos] >> 3 : pos;
    }
    const uint32_t* a0 = reinterpret_cast<const uint32_t*>(codes + tok[0] * K) + c;
    const uint32_t* a1 = reinterpret_cast<const uint32_t*>(codes + tok[1] * K) + c;
    const uint32_t* asc = reinterpret_cast<const uint32_t*>(scales + ((lane & 1) ? tok[1] : tok[0]) * (K / 8));
    const uint8_t* b = stage[warp] + group * kRowBytes + 16 * (group >> 1);
    float acc[2][4] = {};
    __syncwarp();
    mb_wait_parity(bar, 0);
    #pragma unroll 8
    for (int k = 0; k < K / 64; ++k) {
        uint32_t b0[2], b1[2], sb[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint8_t* bp = b + r * kPitch + k * sizeof(BlockNvfp4);
            b0[r] = *reinterpret_cast<const uint32_t*>(bp + 4 + c * 4);
            b1[r] = *reinterpret_cast<const uint32_t*>(bp + 20 + c * 4);
            sb[r] = sanitize_ue4m3_x4(*reinterpret_cast<const uint32_t*>(bp));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            // Within a 128-column pair the layout is term 0 (both
            // K=64 blocks), then term 1. Consume both terms for each
            // block before advancing K, as in the wide kernel below.
            const int off = 2 * (k & ~1) + (k & 1) + 2 * u;
            const int j = off * 8;
            uint32_t a[4] = {a0[j], a1[j], a0[j + 4], a1[j + 4]};
            const uint32_t sa = asc[off];
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                mma_nvfp4_m16n8k64_ue4m3(acc[r], a, b0[r], b1[r], sa, sb[r]);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int t = group + 8 * h;
        if (t >= count) continue;
        const float g = gs[tok[h]];
        if constexpr (GateUp) {
            const float sg = g * tail.x, su = g * tail.y;
            float* out = out_dst + (start + t) * kExpertFfSize + r0 + c * 2;
            *reinterpret_cast<float2*>(out) = make_float2(
                fast_silu(acc[0][2 * h] * sg) * (acc[1][2 * h] * su),
                fast_silu(acc[0][2 * h + 1] * sg) * (acc[1][2 * h + 1] * su));
        } else {
            const float sd = g * tail.z;
            float* out = out_dst + sorted_pairs[start + t] * kHiddenSize + r0 + c * 2;
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                *reinterpret_cast<float2*>(out + 8 * r) = make_float2(
                    acc[r][2 * h] * sd, acc[r][2 * h + 1] * sd);
        }
    }
#endif
}

// Wide prefill. Four warps use BK=128 to retain two CTAs per SM.
template <bool IsGateUp>
__global__ __launch_bounds__(128)
void moe_fp4_grouped_mxf4_kernel(const uint8_t* __restrict__ experts_base,
                                 uint64_t expert_stride,
                                 const int32_t* __restrict__ tile_expert,
                                 const int32_t* __restrict__ tile_off,
                                 const int32_t* __restrict__ tile_cnt,
                                 const int32_t* __restrict__ num_tiles,
                                 const int32_t* __restrict__ sorted_pairs, // [M * 8] ((m << 3) | k)
                                 const uint8_t* __restrict__ a4_codes,
                                 const uint8_t* __restrict__ a4_scales,
                                 const float* __restrict__ a4_gs,
                                 float* __restrict__ out_dst) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr int kTileTokens = 64;
    constexpr int kFragments = kTileTokens / 16;
    constexpr int kRowsBlock = 128;
    constexpr int kKTile = 128;
    constexpr int kWCols = IsGateUp ? kHiddenSize : kExpertFfSize;
    constexpr int kNkt = kWCols / kKTile;
    constexpr size_t kRowBytes = static_cast<size_t>(kWCols / 64) * sizeof(BlockNvfp4);
    // One plane holds 128 activation columns for one residual term.
    constexpr int kACodeBytes = kTileTokens * 64;
    constexpr int kAPlane = kACodeBytes + kTileTokens * 8;
    constexpr int kPlanes = kKTile / 64;
    constexpr int kBRowBytes = kPlanes * sizeof(BlockNvfp4);
    constexpr int kBRowStride = (kBRowBytes + 15) & ~15;
    constexpr int kStages = 2;

    __shared__ __align__(128) uint8_t smem_a[kStages][kPlanes * kAPlane];
    __shared__ __align__(128) uint8_t smem_b[kStages][kRowsBlock * kBRowStride];
    __shared__ int32_t tok_s[kTileTokens];

    const int rb = static_cast<int>(blockIdx.x);
    const int y = static_cast<int>(blockIdx.y);
    if (y >= *num_tiles) return;
    const int e = tile_expert[y];
    const int brow0 = tile_off[y], cnt = tile_cnt[y];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp_n = tid >> 5;
    const int lane   = tid & 31;
    const int group  = lane >> 2;                     // 0..7
    const int tig    = lane & 3;                      // 0..3

    if (tid < kTileTokens) {
        const int valid_r = (tid < cnt) ? tid : 0;
        if constexpr (IsGateUp) {
            tok_s[tid] = sorted_pairs[brow0 + valid_r] >> 3; // gather token m!
        } else {
            tok_s[tid] = brow0 + valid_r;                    // direct CSR row!
        }
    }
    __syncthreads();

    // Four 16-byte code vectors per token. Each thread moves two.
    constexpr int kPtrs = 4 * kTileTokens / kRowsBlock;
    const uint8_t* a_code[kPtrs];
    int a_dst[kPtrs];
    #pragma unroll
    for (int i = 0; i < kPtrs; ++i) {
        const int c = tid + i * kRowsBlock;
        const int r = (c >> 2) & (kTileTokens - 1);
        const int q = c & 3;         // 0..3
        a_code[i] = a4_codes + static_cast<size_t>(tok_s[r]) * kWCols + 16 * q;
        a_dst[i]  = r * 64 + ((q ^ ((r >> 1) & 3)) << 4);
    }
    const uint8_t* a_scale = (tid < kTileTokens)
        ? (a4_scales + static_cast<size_t>(tok_s[tid]) * (kWCols / 8))
        : nullptr;
    const int s_dst = kACodeBytes + tid * 8;

    const uint8_t* exp_ptr = experts_base + static_cast<uint64_t>(e) * expert_stride;
    const uint8_t* w_src   = IsGateUp ? exp_ptr : (exp_ptr + 2 * kExpertMatrixBytes);

    auto b_row_idx = [&](int sr) -> size_t {
        if constexpr (IsGateUp) {
            return (sr < kRowsBlock / 2)
                ? static_cast<size_t>(rb * (kRowsBlock / 2) + sr)
                : static_cast<size_t>(kExpertFfSize + rb * (kRowsBlock / 2) + (sr - kRowsBlock / 2));
        } else {
            return static_cast<size_t>(rb * kRowsBlock + sr);
        }
    };
    auto b_tile_sr = [&](int r_tile) -> int {
        if constexpr (IsGateUp) {
            return (r_tile < 2) ? (warp_n * 16 + r_tile * 8)
                                : (kRowsBlock / 2 + warp_n * 16 + (r_tile - 2) * 8);
        } else {
            return warp_n * 32 + r_tile * 8;
        }
    };

    auto load_stage = [&](int stage, int kt) {
        #pragma unroll
        for (int u = 0; u < kPlanes; ++u) {
            uint8_t* as = smem_a[stage] + u * kAPlane;
            const size_t ka = static_cast<size_t>(kPlanes * kt + u);
            #pragma unroll
            for (int i = 0; i < kPtrs; ++i)
                cp_async16_cg(as + a_dst[i], a_code[i] + ka * 64);
            if (tid < kTileTokens) cp_async8_ca(as + s_dst, a_scale + ka * 8);
        }
        // BK=128 shares an eight-byte boundary between adjacent tiles.
        // Read from the preceding aligned vector on odd steps. The last
        // tile has odd index and ends precisely on the row boundary.
        static_assert(kNkt % 2 == 0 && kRowBytes % 16 == 0);
        constexpr int kVectors = kBRowStride / 16;
        #pragma unroll
        for (int pass = 0; pass < kVectors; ++pass) {
            const int vec = tid + pass * kRowsBlock;
            const int row = vec / kVectors;
            const int col = (vec % kVectors) * 16;
            const uint8_t* src = w_src + b_row_idx(row) * kRowBytes + ((kt * kBRowBytes) & ~15) + col;
            cp_async16_cg(smem_b[stage] + row * kBRowStride + col, src);
        }
    };

    const int a_row   = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col   = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);

    float acc[kFragments][4][4] = {};

    // Prime stage 0
    load_stage(0, 0);
    cp_async_commit();

    for (int kt = 0; kt < kNkt; ++kt) {
        cp_async_wait<0>();
        __syncthreads();

        if (kt + 1 < kNkt) {
            load_stage((kt + 1) & 1, kt + 1);
        }
        cp_async_commit();

        const int stage = kt & 1;
        const uint8_t* bs = smem_b[stage];
        const int offset = (kt * kBRowBytes) & 15;

        #pragma unroll
        for (int q = 0; q < kPlanes; ++q) {
            const int s = q & 1;
            uint32_t b0[4], b1[4], sb[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int sr = b_tile_sr(r) + group;
                const uint8_t* p = bs + sr * kBRowStride + offset + q * sizeof(BlockNvfp4);
                b0[r] = *reinterpret_cast<const uint32_t*>(p + 4 + 4 * tig);
                b1[r] = *reinterpret_cast<const uint32_t*>(p + 20 + 4 * tig);
                sb[r] = sanitize_ue4m3_x4(*reinterpret_cast<const uint32_t*>(p));
            }

            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint8_t* as = smem_a[stage] + ((q & ~1) + u) * kAPlane;
                uint32_t af[kFragments][4], asc[kFragments];
                #pragma unroll
                for (int mt = 0; mt < kFragments; ++mt) {
                    const int row = mt * 16 + a_row;
                    ldmatrix_x4_b16(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                    smem_u32_addr(as + row * 64 + fp4_swz(row, s * 32 + a_col)));
                    asc[mt] = *reinterpret_cast<const uint32_t*>(as + kACodeBytes + (mt * 16 + sfa_row) * 8 + 4 * s);
                }
                #pragma unroll
                for (int mt = 0; mt < kFragments; ++mt) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        mma_nvfp4_m16n8k64_ue4m3(acc[mt][r], af[mt], b0[r], b1[r], asc[mt], sb[r]);
                    }
                }
            }
        }
        // The barrier after the next cp_async_wait protects this stage
        // before it is reused. No second CTA barrier is needed here.
    }
    cp_async_wait<0>();

    const float4 tail = *reinterpret_cast<const float4*>(exp_ptr + 3 * kExpertMatrixBytes);

    #pragma unroll
    for (int mt = 0; mt < kFragments; ++mt) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = mt * 16 + group + 8 * h;
            if (t >= cnt) continue;

            const float g = a4_gs[tok_s[t]];
            if constexpr (IsGateUp) {
                // Write SwiGLU directly in contiguous CSR row order [brow0 + t, 512]
                const float sg = g * tail.x;
                const float su = g * tail.y;
                float* out = out_dst + static_cast<size_t>(brow0 + t) * kExpertFfSize + rb * (kRowsBlock / 2) + warp_n * 16 + 2 * tig;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float y0 = fast_silu(acc[mt][r][2 * h]     * sg) * (acc[mt][r + 2][2 * h]     * su);
                    const float y1 = fast_silu(acc[mt][r][2 * h + 1] * sg) * (acc[mt][r + 2][2 * h + 1] * su);
                    *reinterpret_cast<float2*>(out + 8 * r) = make_float2(y0, y1);
                }
            } else {
                // Scatter Down output to pair_idx = sorted_pairs[brow0 + t]
                const int pair_idx = sorted_pairs[brow0 + t];
                const float sd = g * tail.z;
                float* out = out_dst + static_cast<size_t>(pair_idx) * kHiddenSize + rb * kRowsBlock + warp_n * 32 + 2 * tig;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    *reinterpret_cast<float2*>(out + 8 * r) =
                        make_float2(acc[mt][r][2 * h] * sd, acc[mt][r][2 * h + 1] * sd);
                }
            }
        }
    }
#endif
}

// ===========================================================================
// 6. Deterministic k=0..7 Weighted Routed-Expert Sum + Gated Shared Expert
// ===========================================================================
__global__ __launch_bounds__(256)
void moe_deterministic_combine_kernel(const float* __restrict__ routed_down,
                                      const float* __restrict__ topk_w,
                                      const float* __restrict__ shexp_scale,
                                      float* __restrict__ inout_block_out,
                                      int M, const uint8_t* active) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int total_vec4 = M * (kHiddenSize >> 2);
    if (idx >= total_vec4) return;

    const int m  = idx / (kHiddenSize >> 2);
    const int d4 = (idx % (kHiddenSize >> 2)) * 4;

    if (active && !active[m]) {
        reinterpret_cast<float4*>(inout_block_out)[idx] = make_float4(0, 0, 0, 0);
        return;
    }
    const float sh_g = shexp_scale[m];
    float4 acc = *reinterpret_cast<const float4*>(inout_block_out + static_cast<size_t>(m) * kHiddenSize + d4);
    acc.x *= sh_g; acc.y *= sh_g; acc.z *= sh_g; acc.w *= sh_g;

    #pragma unroll
    for (int k = 0; k < kNumExpertsUsed; ++k) {
        const float w = topk_w[m * kNumExpertsUsed + k];
        const float4 rv = *reinterpret_cast<const float4*>(
            routed_down + static_cast<size_t>(m * kNumExpertsUsed + k) * kHiddenSize + d4);
        acc.x += w * rv.x;
        acc.y += w * rv.y;
        acc.z += w * rv.z;
        acc.w += w * rv.w;
    }

    *reinterpret_cast<float4*>(inout_block_out + static_cast<size_t>(m) * kHiddenSize + d4) = acc;
}

} // namespace

// ===========================================================================
// Public Entry Point: launch_moe_layer
// ===========================================================================
void launch_moe_layer(const MoeLayerWeights& moe, int layer_idx, const float* d_mixed, float* d_block_out,
                      int M, const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                      const uint8_t* active_rows) {
    using namespace gemm_internal;
    (void)layer_idx;
    if (M <= 0 || !d_mixed || !d_block_out || !workspace) return;

    const GemmWorkspaceView ws = make_workspace_view(workspace);

    for (int m0 = 0; m0 < M; m0 += kWorkspaceChunkM) {
        const int cur_m = (M - m0 < kWorkspaceChunkM) ? (M - m0) : kWorkspaceChunkM;
        const uint8_t* active = active_rows ? active_rows + m0 : nullptr;
        const float* x_chunk = d_mixed     + static_cast<size_t>(m0) * kHiddenSize;
        float* out_chunk     = d_block_out + static_cast<size_t>(m0) * kHiddenSize;

        // 1-2. Preserve the FP32 reduction path for M <= 4. For M=5..64
        // the specialised router also evaluates the scalar shared gate.
        const auto* gate_w = static_cast<const uint16_t*>(moe.shexp_gate_inp.data);
        if (cur_m >= 5 && cur_m <= 64 && moe.router.dtype == TensorDType::BF16 &&
            moe.router.rows == kNumExperts && moe.router.cols == kHiddenSize && moe.router.data) {
            const dim3 grid(kNumExperts / 16 + 1, (cur_m + 7) / 8);
            const auto* w = static_cast<const uint16_t*>(moe.router.data);
            if (cur_m <= 8) {
                bf16_router_kernel<512><<<grid, 512, 0, stream>>>(
                    w, x_chunk, ws.moe_logits, gate_w, ws.moe_shexp_scale, cur_m);
            } else {
                bf16_router_kernel<256><<<grid, 256, 0, stream>>>(
                    w, x_chunk, ws.moe_logits, gate_w, ws.moe_shexp_scale, cur_m);
            }
            moe_softmax_top8_and_shexp_gate_kernel<false><<<(cur_m + 3) / 4, 128, 0, stream>>>(
                ws.moe_logits, gate_w, x_chunk, ws.moe_topk_ids,
                ws.moe_topk_w, ws.moe_shexp_scale, cur_m);
        } else {
            launch_linear(moe.router, x_chunk, ws.moe_logits, cur_m, cache, workspace, stream);
            moe_softmax_top8_and_shexp_gate_kernel<true><<<(cur_m + 3) / 4, 128, 0, stream>>>(
                ws.moe_logits, gate_w, x_chunk, ws.moe_topk_ids,
                ws.moe_topk_w, ws.moe_shexp_scale, cur_m);
        }

        // 3. Shared Expert: Q6_K Gate + Up -> SwiGLU -> Down (written into out_chunk!)
        if (moe.shexp_gate.data && moe.shexp_up.data && moe.shexp_down.data) {
            float* d_sh_gate = ws.moe_shexp_gu;
            float* d_sh_up   = ws.moe_shexp_gu + static_cast<size_t>(cur_m) * kSharedExpertFfSize;
            launch_linear_pair(moe.shexp_gate, d_sh_gate, moe.shexp_up, d_sh_up,
                               x_chunk, cur_m, cache, workspace, stream);
            launch_swiglu_f32(d_sh_gate, d_sh_up, d_sh_gate, cur_m * kSharedExpertFfSize, stream);
            launch_linear(moe.shexp_down, d_sh_gate, out_chunk, cur_m, cache, workspace, stream);
        } else {
            cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(cur_m) * kHiddenSize * sizeof(float), stream);
        }

        // 4. Routed Experts (18.12 GiB 100% GPU-resident NVFP4_BLOCKS)
        if (!moe.experts_base) continue;

        if (cur_m == 1) {
            dim3 gu_grid(kExpertFfSize / 4, kNumExpertsUsed);
            moe_m1_gate_up_swiglu_kernel<<<gu_grid, 128, 0, stream>>>(
                moe.experts_base, moe.expert_stride, ws.moe_topk_ids, x_chunk, ws.moe_routed_interm);

            moe_m1_down_and_combine_kernel<<<kHiddenSize / 4, 128, 0, stream>>>(
                moe.experts_base, moe.expert_stride, ws.moe_topk_ids, ws.moe_topk_w,
                ws.moe_shexp_scale, ws.moe_routed_interm, out_chunk);
        } else if (cur_m <= 24 || (active && cur_m <= 64)) {
            // A decode mask identifies a tree or batch of independent slots.
            // Keep these on the same FP16 activation path through M=64. The
            // sparse expert groups make an eight-row tile cheaper here.
            // Persistent cp.async.bulk 16-row streaming + register-held activations on HMMA.16816 (tile_m = 8!)
            uint32_t* d_xf16 = reinterpret_cast<uint32_t*>(ws.f16_act);
            moe_build_csr_tiles_kernel<<<1 + cur_m, 256, 0, stream>>>(
                ws.moe_topk_ids, ws.moe_offsets, ws.moe_sorted_pairs, ws.moe_tile_expert,
                ws.moe_tile_off, ws.moe_tile_cnt, ws.moe_num_tiles, cur_m, 8, active,
                x_chunk, d_xf16, ws.f16_row_scale);

            // 96 persistent CTAs (2 CTAs/SM across all 48 Blackwell SMs) stream 18.4 KB Gate+Up tiles.
            moe_narrow_bulk_gate_up_swiglu_kernel<<<2 * kBlackwellSms, 256, 0, stream>>>(
                moe.experts_base, moe.expert_stride, ws.moe_sorted_pairs,
                ws.moe_tile_expert, ws.moe_tile_off, ws.moe_tile_cnt, ws.moe_num_tiles,
                d_xf16, ws.f16_row_scale, ws.moe_routed_interm);

            const int n_pairs = cur_m * kNumExpertsUsed;
            moe_prep_split8_f16_kernel<<<n_pairs, kExpertFfSize / 8, 0, stream>>>(
                ws.moe_routed_interm, d_xf16, ws.f16_row_scale, active);

            // 192 persistent CTAs (4 CTAs/SM across all 48 SMs) stream 4.6 KB Down tiles.
            moe_narrow_bulk_down_kernel<<<4 * kBlackwellSms, 256, 0, stream>>>(
                moe.experts_base, moe.expert_stride, ws.moe_sorted_pairs,
                ws.moe_tile_expert, ws.moe_tile_off, ws.moe_tile_cnt, ws.moe_num_tiles,
                d_xf16, ws.f16_row_scale, ws.moe_routed_down);

            const int total_vec4 = cur_m * (kHiddenSize >> 2);
            moe_deterministic_combine_kernel<<<(total_vec4 + 255) / 256, 256, 0, stream>>>(
                ws.moe_routed_down, ws.moe_topk_w, ws.moe_shexp_scale, out_chunk, cur_m, active);
        } else {
            const int tile_m = (cur_m <= 256) ? 16 : 64;
            // Both kernels consume identical two-term NVFP4 activations.
            moe_build_csr_tiles_kernel<<<1, 256, 0, stream>>>(
                ws.moe_topk_ids, ws.moe_offsets, ws.moe_sorted_pairs, ws.moe_tile_expert,
                ws.moe_tile_off, ws.moe_tile_cnt, ws.moe_num_tiles, cur_m, tile_m, active,
                nullptr, nullptr, nullptr);

            const int n_pairs    = cur_m * kNumExpertsUsed;
            const int max_active = (n_pairs < kNumExperts) ? n_pairs : kNumExperts;
            const int max_blks   = max_active + (n_pairs / tile_m);

            // Carve 2-term NVFP4 planes inside ws.f16_act (80 MiB >= 18 MiB needed for 32,768 x 512!)
            uint8_t* a4_codes_gu  = reinterpret_cast<uint8_t*>(ws.f16_act);
            uint8_t* a4_scales_gu = a4_codes_gu + static_cast<size_t>(cur_m) * kHiddenSize;

            moe_fp4_quantize_2term_kernel<4, kHiddenSize><<<(cur_m + 3) / 4, 128, 0, stream>>>(
                x_chunk, a4_codes_gu, a4_scales_gu, ws.f16_row_scale, cur_m);

            const int rows_block = tile_m == 16 ? 32 : 128;
            dim3 gu_grid(kExpertFfSize / (rows_block / 2), max_blks);
            if (tile_m == 16) {
                moe_fp4_stream_kernel<true><<<gu_grid, 64, 0, stream>>>(
                    moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                    ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                    a4_codes_gu, a4_scales_gu, ws.f16_row_scale, ws.moe_routed_interm);
            } else {
                moe_fp4_grouped_mxf4_kernel<true><<<gu_grid, 128, 0, stream>>>(
                    moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                    ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                    a4_codes_gu, a4_scales_gu, ws.f16_row_scale, ws.moe_routed_interm);
            }

            uint8_t* a4_codes_dn  = reinterpret_cast<uint8_t*>(ws.f16_act);
            uint8_t* a4_scales_dn = a4_codes_dn + static_cast<size_t>(n_pairs) * kExpertFfSize;

            moe_fp4_quantize_2term_kernel<1, kExpertFfSize><<<(n_pairs + 3) / 4, 128, 0, stream>>>(
                ws.moe_routed_interm, a4_codes_dn, a4_scales_dn, ws.f16_row_scale, n_pairs);

            dim3 dn_grid(kHiddenSize / rows_block, max_blks);
            if (tile_m == 16) {
                moe_fp4_stream_kernel<false><<<dn_grid, 64, 0, stream>>>(
                    moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                    ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                    a4_codes_dn, a4_scales_dn, ws.f16_row_scale, ws.moe_routed_down);
            } else {
                moe_fp4_grouped_mxf4_kernel<false><<<dn_grid, 128, 0, stream>>>(
                    moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                    ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                    a4_codes_dn, a4_scales_dn, ws.f16_row_scale, ws.moe_routed_down);
            }

            const int total_vec4 = cur_m * (kHiddenSize >> 2);
            moe_deterministic_combine_kernel<<<(total_vec4 + 255) / 256, 256, 0, stream>>>(
                ws.moe_routed_down, ws.moe_topk_w, ws.moe_shexp_scale, out_chunk, cur_m, active);
        }
    }
}

} // namespace sf::kernels
