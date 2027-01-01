// kernels/gemm/sf_hc_norm.cu — Embedding Gather, 4-Stream Hyper-Connections (gr_read/gr_write), RMSNorm, SwiGLU & DFlash2 Conv

#include "sf_gemm_common.cuh"
#include "sf_pdl.cuh"

#include <cstdlib>

namespace sf::kernels {

namespace {

using namespace gemm_internal;

// ===========================================================================
// 1. Token Embedding Gather + 4-Stream Hyper-Connection Broadcast
//    Supports Q8_0 (target model), BF16, F16, and F32; clamps out-of-range tokens on padded graph rows!
// ===========================================================================
__global__ void embedding_gather_kernel(const uint8_t* __restrict__ table_bytes,
                                        TensorDType dtype,
                                        int vocab_rows,
                                        int cols,
                                        const int32_t* __restrict__ token_ids,
                                        int M,
                                        float* __restrict__ out_emb,
                                        float* __restrict__ out_R) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    int32_t tok = token_ids[m];
    if (tok < 0 || tok >= vocab_rows) tok = 0;

    for (int d = static_cast<int>(threadIdx.x); d < cols; d += static_cast<int>(blockDim.x)) {
        float val = 0.0f;
        if (dtype == TensorDType::Q8_0) {
            const int num_kb = cols >> 5;
            const BlockQ8_0* row_blks = reinterpret_cast<const BlockQ8_0*>(
                table_bytes + static_cast<size_t>(tok) * num_kb * sizeof(BlockQ8_0));
            const BlockQ8_0& blk = row_blks[d >> 5];
            val = fp16_bits_to_f32(blk.d) * static_cast<float>(blk.qs[d & 31]);
        } else if (dtype == TensorDType::BF16) {
            const uint16_t* row_p = reinterpret_cast<const uint16_t*>(table_bytes) + static_cast<size_t>(tok) * cols;
            val = bf16_bits_to_f32(row_p[d]);
        } else if (dtype == TensorDType::F16) {
            const uint16_t* row_p = reinterpret_cast<const uint16_t*>(table_bytes) + static_cast<size_t>(tok) * cols;
            val = fp16_bits_to_f32(row_p[d]);
        } else {
            const float* row_p = reinterpret_cast<const float*>(table_bytes) + static_cast<size_t>(tok) * cols;
            val = row_p[d];
        }

        if (out_emb) {
            out_emb[static_cast<size_t>(m) * cols + d] = val;
        }
        if (out_R) {
            float* r_base = out_R + static_cast<size_t>(m) * (kHcCount * cols);
            #pragma unroll
            for (int c = 0; c < kHcCount; ++c) {
                r_base[c * cols + d] = val;
            }
        }
    }
}

// ===========================================================================
// 2. Hyper-Connection Fused Write + Per-Stream RMSNorm + Optional Q8_1 Quantize
//    Grid: (kHcCount=4, M), Block: 256 threads (each thread handles 8 floats = 2 x float4 of width 2048!)
// ===========================================================================
__global__ void hc_fused_write_norm_q8_kernel(float* __restrict__ R_inout,
                                              const float* __restrict__ prev_block_out,
                                              const float* __restrict__ prev_inject,
                                              const float* __restrict__ norm_w_f32,
                                              float* __restrict__ out_xn,
                                              SfQ8_1* __restrict__ out_q8_xn,
                                              bool emit_q8,
                                              int M) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float smem_sq[8]; // 8 warps
    __shared__ float smem_inv_rms;

    const int c    = static_cast<int>(blockIdx.x); // stream 0..3
    const int m    = static_cast<int>(blockIdx.y); // token 0..M-1
    if (c >= kHcCount || m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* r_stream = R_inout + (static_cast<size_t>(m) * kHcCount + c) * kHiddenSize;
    float* xn_stream = out_xn + (static_cast<size_t>(m) * kHcCount + c) * kHiddenSize;
    const float* w_stream = norm_w_f32 + c * kHiddenSize;

    const bool do_write = (prev_block_out != nullptr && prev_inject != nullptr);
    const float inj_gate = do_write ? (2.0f * fast_sigmoid(prev_inject[m * kHcCount + c] * 0.25f)) : 0.0f;
    const float* bo_row  = do_write ? (prev_block_out + static_cast<size_t>(m) * kHiddenSize) : nullptr;

    // Each thread loads 2 contiguous float4s (8 floats at 8*tid .. 8*tid+7) -> 256*8 = 2048!
    float4 r0 = *reinterpret_cast<const float4*>(r_stream + tid * 8);
    float4 r1 = *reinterpret_cast<const float4*>(r_stream + tid * 8 + 4);

    if (do_write) {
        const float4 b0 = *reinterpret_cast<const float4*>(bo_row + tid * 8);
        const float4 b1 = *reinterpret_cast<const float4*>(bo_row + tid * 8 + 4);
        r0.x += b0.x * inj_gate; r0.y += b0.y * inj_gate;
        r0.z += b0.z * inj_gate; r0.w += b0.w * inj_gate;
        r1.x += b1.x * inj_gate; r1.y += b1.y * inj_gate;
        r1.z += b1.z * inj_gate; r1.w += b1.w * inj_gate;
        *reinterpret_cast<float4*>(r_stream + tid * 8)     = r0;
        *reinterpret_cast<float4*>(r_stream + tid * 8 + 4) = r1;
    }

    float sq = (r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w)
             + (r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w);
    sq = warp_reduce_sum(sq);
    if (lane == 0) smem_sq[warp] = sq;
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_sq += smem_sq[w];
        smem_inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(kHiddenSize)) + kRmsEps);
    }
    __syncthreads();

    const float inv_rms = smem_inv_rms;
    const float4 w0 = *reinterpret_cast<const float4*>(w_stream + tid * 8);
    const float4 w1 = *reinterpret_cast<const float4*>(w_stream + tid * 8 + 4);

    float4 n0, n1;
    n0.x = (r0.x * inv_rms) * w0.x; n0.y = (r0.y * inv_rms) * w0.y;
    n0.z = (r0.z * inv_rms) * w0.z; n0.w = (r0.w * inv_rms) * w0.w;
    n1.x = (r1.x * inv_rms) * w1.x; n1.y = (r1.y * inv_rms) * w1.y;
    n1.z = (r1.z * inv_rms) * w1.z; n1.w = (r1.w * inv_rms) * w1.w;

    *reinterpret_cast<float4*>(xn_stream + tid * 8)     = n0;
    *reinterpret_cast<float4*>(xn_stream + tid * 8 + 4) = n1;

    // Fused Q8_1 quantization of xn_stream (4 threads * 8 floats = 32 floats = 1 SfQ8_1 block!)
    if (emit_q8 && out_q8_xn != nullptr) {
        const int blk_in_stream = tid >> 2; // 0..63
        const int quarter_lane  = tid & 3;  // 0..3
        SfQ8_1* dst_blk = out_q8_xn + static_cast<size_t>(m) * (kHcDim >> 5) + c * (kHiddenSize >> 5) + blk_in_stream;

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(n0.x), fabsf(n0.y)), fmaxf(fabsf(n0.z), fabsf(n0.w))),
            fmaxf(fmaxf(fabsf(n1.x), fabsf(n1.y)), fmaxf(fabsf(n1.z), fabsf(n1.w))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 4));

        const float d     = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        auto q_clamp = [&](float v) -> int { return max(-127, min(127, __float2int_rn(v * inv_d))); };
        const int q0 = q_clamp(n0.x), q1 = q_clamp(n0.y), q2 = q_clamp(n0.z), q3 = q_clamp(n0.w);
        const int q4 = q_clamp(n1.x), q5 = q_clamp(n1.y), q6 = q_clamp(n1.z), q7 = q_clamp(n1.w);

        auto pack4 = [](int a, int b, int c_, int d_) -> uint32_t {
            return (static_cast<uint32_t>(a & 0xFF))
                 | (static_cast<uint32_t>(b & 0xFF) << 8)
                 | (static_cast<uint32_t>(c_ & 0xFF) << 16)
                 | (static_cast<uint32_t>(d_ & 0xFF) << 24);
        };

        dst_blk->qs[2 * quarter_lane]     = pack4(q0, q1, q2, q3);
        dst_blk->qs[2 * quarter_lane + 1] = pack4(q4, q5, q6, q7);

        const int s8 = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);
        // Lanes 0, 1 hold lo16; lanes 2, 3 hold hi16
        const int s16 = s8 + __shfl_xor_sync(0xffffffffu, s8, 1, 2);
        const int s_other16 = __shfl_xor_sync(0xffffffffu, s16, 2, 4);
        if (quarter_lane == 0) {
            dst_blk->d        = d;
            dst_blk->sum_lo16 = s16;
            dst_blk->sum_hi16 = s_other16;
            dst_blk->sum_all  = d * static_cast<float>(s16 + s_other16);
        }
    }
}

// Standalone Hyper-Connection Write
__global__ void hc_write_kernel(float* __restrict__ R_inout,
                                const float* __restrict__ block_out,
                                const float* __restrict__ inject,
                                int M) {
    pdl_wait();
    pdl_launch_dependents();
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int total_vec4 = M * (kHiddenSize >> 2);
    if (idx >= total_vec4) return;

    const int m  = idx / (kHiddenSize >> 2);
    const int d4 = (idx % (kHiddenSize >> 2)) * 4;

    const float4 bo = *reinterpret_cast<const float4*>(block_out + static_cast<size_t>(m) * kHiddenSize + d4);
    float* r_m = R_inout + static_cast<size_t>(m) * kHcDim;

    #pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
        const float g = 2.0f * fast_sigmoid(inject[m * kHcCount + c] * 0.25f);
        float4 rv = *reinterpret_cast<const float4*>(r_m + c * kHiddenSize + d4);
        rv.x += bo.x * g; rv.y += bo.y * g;
        rv.z += bo.z * g; rv.w += bo.w * g;
        *reinterpret_cast<float4*>(r_m + c * kHiddenSize + d4) = rv;
    }
}

// Scale + SiLU on low-rank HC activation: lo[i] = silu(lo[i] / 4.0f) (kept in exact FP32!)
__global__ void hc_silu_div4_kernel(float* __restrict__ lo_inout, int M) {
    pdl_wait();
    pdl_launch_dependents();
    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..63
    if (m >= M || tid >= 64) return;

    float* row = lo_inout + static_cast<size_t>(m) * kHcLowRank;
    float4 v   = *reinterpret_cast<const float4*>(row + tid * 4);
    v.x = fast_silu(v.x * 0.25f);
    v.y = fast_silu(v.y * 0.25f);
    v.z = fast_silu(v.z * 0.25f);
    v.w = fast_silu(v.w * 0.25f);
    *reinterpret_cast<float4*>(row + tid * 4) = v;
}

// FP32 HC8 projections preserve each of the two 4-element dots before
// applying their common scale. The workspace contains full 32-byte sectors.
struct HcEight {
    float4 a, b;
    __device__ __forceinline__ static HcEight values(const float* p) {
        HcEight x;
        asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=f"(x.a.x), "=f"(x.a.y), "=f"(x.a.z), "=f"(x.a.w),
              "=f"(x.b.x), "=f"(x.b.y), "=f"(x.b.z), "=f"(x.b.w)
            : "l"(p));
        return x;
    }
    __device__ __forceinline__ static HcEight codes(const int8_t* p) {
        const uint2 q = *reinterpret_cast<const uint2*>(p);
        auto expand = [](uint32_t v) {
            return make_float4(float(int8_t(v)), float(int8_t(v >> 8)),
                               float(int8_t(v >> 16)), float(int8_t(v >> 24)));
        };
        return {expand(q.x), expand(q.y)};
    }
    __device__ __forceinline__ float dot(HcEight x) const {
        return (a.x*x.a.x + a.y*x.a.y + a.z*x.a.z + a.w*x.a.w)
             + (b.x*x.b.x + b.y*x.b.y + b.z*x.b.z + b.w*x.b.w);
    }
};

template<int Tokens, int Rows = 1>
__global__ void hc_down_f32_kernel(
        const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales, int srow,
        const float* __restrict__ xn, float* __restrict__ lo, int M,
        const uint16_t* __restrict__ inj, float* __restrict__ out_inj) {
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = (blockIdx.x * 4 + warp) * Rows;
    const int m0 = blockIdx.y * Tokens;
    float sum[Rows][Tokens] = {};
    // The first four blocks also compute one BF16 injection row each.
    // Each warp owns two of the original eight partials in the standalone
    // GEMV. Reuse the normalized FP32 values already loaded for down.
    const bool inject = blockIdx.x < kHcCount && inj && out_inj;
    float dots[2][Tokens] = {};
    #pragma unroll (4 / Rows)
    for (int k = lane * 8; k < kHcDim; k += 256) {
        HcEight x[Tokens];
        #pragma unroll
        for (int i = 0; i < Tokens; ++i) {
            const int m = min(m0 + i, M - 1);
            x[i] = HcEight::values(xn + m * kHcDim + k);
        }
        if (inject && ((k >> 8) & 3) == warp) {
            const uint4 q = *reinterpret_cast<const uint4*>(inj + blockIdx.x * kHcDim + k);
            auto unpack = [](uint32_t a, uint32_t b) {
                return make_float4(bf16_bits_to_f32(a & 65535), bf16_bits_to_f32(a >> 16),
                                   bf16_bits_to_f32(b & 65535), bf16_bits_to_f32(b >> 16));
            };
            const HcEight w{unpack(q.x, q.y), unpack(q.z, q.w)};
            #pragma unroll
            for (int i = 0; i < Tokens; ++i) {
                const float dot = w.dot(x[i]);
                if ((k >> 10) & 1) dots[1][i] += dot;
                else dots[0][i] += dot;
            }
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto w = HcEight::codes(codes + (row+r) * kHcDim + k);
            const float scale = fp16_bits_to_f32(scales[(row+r) * srow + k / 32]);
            #pragma unroll
            for (int i = 0; i < Tokens; ++i) sum[r][i] += scale * w.dot(x[i]);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int i = 0; i < Tokens; ++i) {
            const float v = warp_reduce_sum(sum[r][i]);
            if (lane == 0 && m0 + i < M) lo[(m0+i) * kHcLowRank + row + r] = fast_silu(v * 0.25f);
        }
    }
    if (inject) {
        __shared__ float partial[8][Tokens];
        #pragma unroll
        for (int i = 0; i < Tokens; ++i) {
            const float a = warp_reduce_sum(dots[0][i]);
            const float b = warp_reduce_sum(dots[1][i]);
            if (lane == 0) {
                partial[warp][i] = a;
                partial[warp + 4][i] = b;
            }
        }
        __syncthreads();
        if (threadIdx.x < Tokens && m0 + threadIdx.x < M) {
            float sum_inj = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sum_inj += partial[j][threadIdx.x];
            out_inj[(m0 + threadIdx.x) * kHcCount + blockIdx.x] = sum_inj;
        }
    }
}

template<int Tokens>
__global__ void hc_up_f32_kernel(
        const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales, int srow,
        const float* __restrict__ lo, const float* __restrict__ xn, float* __restrict__ mixed,
        float* __restrict__ tap, int tap_stride, int M) {
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int m0 = blockIdx.y * Tokens;
    HcEight x[Tokens];
    #pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        const int m = min(m0 + i, M - 1);
        x[i] = HcEight::values(lo + m * kHcLowRank + lane * 8);
    }
    float mix = 0.0f;
    #pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
        const int row = d + kHiddenSize * c;
        const auto w = HcEight::codes(codes + row * kHcLowRank + lane * 8);
        const float scale = fp16_bits_to_f32(scales[row * srow + lane / 4]);
        float gate = 0.0f;
        #pragma unroll
        for (int i = 0; i < Tokens; ++i) {
            const float v = warp_reduce_sum(scale * w.dot(x[i]));
            if (lane == i) gate = v;
        }
        if (lane < Tokens && m0 + lane < M) {
            mix += xn[(m0 + lane) * kHcDim + row] * fast_sigmoid(gate);
        }
    }
    if (lane < Tokens && m0 + lane < M) {
        const int m = m0 + lane;
        mixed[m * kHiddenSize + d] = mix * 0.25f;
        if (tap) tap[static_cast<size_t>(m) * tap_stride + d] = mix * 0.25f;
    }
}

// Exact FP32-Activation x HC8 (INT8 + FP16 block-32 scale) Up-Projection + Sigmoid + 4-Stream Mix!
// Zero activation quantization loss on sensitive Hyper-Connection sigmoid gates!
__global__ void hc_fused_up_mix_hc8_f32act_kernel(const int8_t* __restrict__ up_codes,
                                                  const uint16_t* __restrict__ up_scales,
                                                  int srow,
                                                  const float* __restrict__ lo_f32,
                                                  const float* __restrict__ xn,
                                                  float* __restrict__ out_mixed,
                                                  float* __restrict__ df2_tap_out,
                                                  int df2_tap_stride,
                                                  int M) {
    constexpr int kWarps = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d    = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int m0   = static_cast<int>(blockIdx.y) * 2;
    if (d >= kHiddenSize) return;

    // 256 cols = 32 lanes * 8 floats (lane*8 .. lane*8+7 -> 1 single block-32 scale per 4 lanes: kb = lane >> 2!)
    const int kb = lane >> 2; // 0..7
    float4 lo0_a = make_float4(0,0,0,0), lo0_b = make_float4(0,0,0,0);
    float4 lo1_a = make_float4(0,0,0,0), lo1_b = make_float4(0,0,0,0);
    if (m0 + 0 < M) {
        lo0_a = *reinterpret_cast<const float4*>(lo_f32 + static_cast<size_t>(m0 + 0) * kHcLowRank + lane * 8);
        lo0_b = *reinterpret_cast<const float4*>(lo_f32 + static_cast<size_t>(m0 + 0) * kHcLowRank + lane * 8 + 4);
    }
    if (m0 + 1 < M) {
        lo1_a = *reinterpret_cast<const float4*>(lo_f32 + static_cast<size_t>(m0 + 1) * kHcLowRank + lane * 8);
        lo1_b = *reinterpret_cast<const float4*>(lo_f32 + static_cast<size_t>(m0 + 1) * kHcLowRank + lane * 8 + 4);
    }

    float mix0 = 0.0f, mix1 = 0.0f;

    #pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
        const int r = c * kHiddenSize + d;
        const uint2 q8 = *reinterpret_cast<const uint2*>(up_codes + static_cast<size_t>(r) * kHcLowRank + lane * 8);
        const float sc = fp16_bits_to_f32(up_scales[static_cast<size_t>(r) * srow + kb]);

        const float w0 = static_cast<float>(static_cast<int8_t>(q8.x & 0xFFu));
        const float w1 = static_cast<float>(static_cast<int8_t>((q8.x >> 8) & 0xFFu));
        const float w2 = static_cast<float>(static_cast<int8_t>((q8.x >> 16) & 0xFFu));
        const float w3 = static_cast<float>(static_cast<int8_t>((q8.x >> 24) & 0xFFu));
        const float w4 = static_cast<float>(static_cast<int8_t>(q8.y & 0xFFu));
        const float w5 = static_cast<float>(static_cast<int8_t>((q8.y >> 8) & 0xFFu));
        const float w6 = static_cast<float>(static_cast<int8_t>((q8.y >> 16) & 0xFFu));
        const float w7 = static_cast<float>(static_cast<int8_t>((q8.y >> 24) & 0xFFu));

        float u0 = sc * ((w0 * lo0_a.x + w1 * lo0_a.y + w2 * lo0_a.z + w3 * lo0_a.w) +
                         (w4 * lo0_b.x + w5 * lo0_b.y + w6 * lo0_b.z + w7 * lo0_b.w));
        u0 = warp_reduce_sum(u0);
        if (lane == 0 && m0 + 0 < M) {
            mix0 += xn[static_cast<size_t>(m0 + 0) * kHcDim + r] * fast_sigmoid(u0);
        }

        if (m0 + 1 < M) {
            float u1 = sc * ((w0 * lo1_a.x + w1 * lo1_a.y + w2 * lo1_a.z + w3 * lo1_a.w) +
                             (w4 * lo1_b.x + w5 * lo1_b.y + w6 * lo1_b.z + w7 * lo1_b.w));
            u1 = warp_reduce_sum(u1);
            if (lane == 0) {
                mix1 += xn[static_cast<size_t>(m0 + 1) * kHcDim + r] * fast_sigmoid(u1);
            }
        }
    }

    if (lane == 0) {
        const int tap_stride = (df2_tap_stride > 0) ? df2_tap_stride : kHiddenSize;
        if (m0 + 0 < M) {
            const float res = 0.25f * mix0;
            out_mixed[static_cast<size_t>(m0 + 0) * kHiddenSize + d] = res;
            if (df2_tap_out) df2_tap_out[static_cast<size_t>(m0 + 0) * tap_stride + d] = res;
        }
        if (m0 + 1 < M) {
            const float res = 0.25f * mix1;
            out_mixed[static_cast<size_t>(m0 + 1) * kHiddenSize + d] = res;
            if (df2_tap_out) df2_tap_out[static_cast<size_t>(m0 + 1) * tap_stride + d] = res;
        }
    }
}

// Exact FP32-Activation x HC8 Down ([256, 8192]) & Inject ([4, 8192]) Kernel (zero activation quant loss!)
__global__ void hc8_f32act_down_or_inj_kernel(const int8_t* __restrict__ codes,
                                              const uint16_t* __restrict__ scales,
                                              int srow,
                                              const float* __restrict__ xn,
                                              float* __restrict__ y,
                                              int rows, int M) {
    __shared__ float warp_sums[8];
    if (rows <= 8) {
        // inj_hc8 [4, 8192]: 8 warps (256 threads) per (row, m)
        const int row  = static_cast<int>(blockIdx.x);
        const int m    = static_cast<int>(blockIdx.y);
        if (row >= rows || m >= M) return;
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        const int8_t*   w_row = codes  + static_cast<size_t>(row) * kHcDim;
        const uint16_t* s_row = scales + static_cast<size_t>(row) * srow;
        const float*    x_row = xn     + static_cast<size_t>(m)   * kHcDim;

        float sum = 0.0f;
        // Each thread reads 8 elements per step (256 * 8 = 2048 -> 4 steps for 8192!)
        for (int k = tid * 8; k < kHcDim; k += 256 * 8) {
            const uint2 q8 = *reinterpret_cast<const uint2*>(w_row + k);
            const float sc = fp16_bits_to_f32(s_row[k >> 5]);
            const float4 xa = *reinterpret_cast<const float4*>(x_row + k);
            const float4 xb = *reinterpret_cast<const float4*>(x_row + k + 4);
            const float dot = static_cast<float>(static_cast<int8_t>(q8.x & 0xFFu)) * xa.x
                            + static_cast<float>(static_cast<int8_t>((q8.x >> 8) & 0xFFu)) * xa.y
                            + static_cast<float>(static_cast<int8_t>((q8.x >> 16) & 0xFFu)) * xa.z
                            + static_cast<float>(static_cast<int8_t>((q8.x >> 24) & 0xFFu)) * xa.w
                            + static_cast<float>(static_cast<int8_t>(q8.y & 0xFFu)) * xb.x
                            + static_cast<float>(static_cast<int8_t>((q8.y >> 8) & 0xFFu)) * xb.y
                            + static_cast<float>(static_cast<int8_t>((q8.y >> 16) & 0xFFu)) * xb.z
                            + static_cast<float>(static_cast<int8_t>((q8.y >> 24) & 0xFFu)) * xb.w;
            sum += sc * dot;
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) warp_sums[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total += warp_sums[w];
            y[static_cast<size_t>(m) * rows + row] = total;
        }
    } else {
        // down_hc8 [256, 8192]: 1 warp per row, 2 M-rows in registers!
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
        const int m0   = static_cast<int>(blockIdx.y) * 2;
        if (row >= rows) return;

        const int8_t*   w_row = codes  + static_cast<size_t>(row) * kHcDim;
        const uint16_t* s_row = scales + static_cast<size_t>(row) * srow;

        float s0 = 0.0f, s1 = 0.0f;
        for (int k = lane * 8; k < kHcDim; k += 32 * 8) {
            const uint2 q8 = *reinterpret_cast<const uint2*>(w_row + k);
            const float sc = fp16_bits_to_f32(s_row[k >> 5]);
            const float w0 = static_cast<float>(static_cast<int8_t>(q8.x & 0xFFu));
            const float w1 = static_cast<float>(static_cast<int8_t>((q8.x >> 8) & 0xFFu));
            const float w2 = static_cast<float>(static_cast<int8_t>((q8.x >> 16) & 0xFFu));
            const float w3 = static_cast<float>(static_cast<int8_t>((q8.x >> 24) & 0xFFu));
            const float w4 = static_cast<float>(static_cast<int8_t>(q8.y & 0xFFu));
            const float w5 = static_cast<float>(static_cast<int8_t>((q8.y >> 8) & 0xFFu));
            const float w6 = static_cast<float>(static_cast<int8_t>((q8.y >> 16) & 0xFFu));
            const float w7 = static_cast<float>(static_cast<int8_t>((q8.y >> 24) & 0xFFu));

            if (m0 + 0 < M) {
                const float4 xa = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(m0 + 0) * kHcDim + k);
                const float4 xb = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(m0 + 0) * kHcDim + k + 4);
                s0 += sc * ((w0*xa.x + w1*xa.y + w2*xa.z + w3*xa.w) + (w4*xb.x + w5*xb.y + w6*xb.z + w7*xb.w));
            }
            if (m0 + 1 < M) {
                const float4 xa = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(m0 + 1) * kHcDim + k);
                const float4 xb = *reinterpret_cast<const float4*>(xn + static_cast<size_t>(m0 + 1) * kHcDim + k + 4);
                s1 += sc * ((w0*xa.x + w1*xa.y + w2*xa.z + w3*xa.w) + (w4*xb.x + w5*xb.y + w6*xb.z + w7*xb.w));
            }
        }
        s0 = warp_reduce_sum(s0);
        if (m0 + 1 < M) s1 = warp_reduce_sum(s1);
        if (lane == 0) {
            if (m0 + 0 < M) y[static_cast<size_t>(m0 + 0) * rows + row] = s0;
            if (m0 + 1 < M) y[static_cast<size_t>(m0 + 1) * rows + row] = s1;
        }
    }
}

__global__ void hc_fused_up_mix_bf16_kernel(const uint16_t* __restrict__ up_bf16,
                                            const float* __restrict__ lo,
                                            const float* __restrict__ xn,
                                            float* __restrict__ out_mixed,
                                            float* __restrict__ df2_tap_out,
                                            int df2_tap_stride,
                                            int M) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int kWarps = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d    = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int m    = static_cast<int>(blockIdx.y);
    if (d >= kHiddenSize || m >= M) return;

    // 32 lanes * 8 floats = 256!
    const float4 lo_a = *reinterpret_cast<const float4*>(lo + static_cast<size_t>(m) * kHcLowRank + lane * 8);
    const float4 lo_b = *reinterpret_cast<const float4*>(lo + static_cast<size_t>(m) * kHcLowRank + lane * 8 + 4);

    float mix = 0.0f;
    #pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
        const int r = c * kHiddenSize + d;
        const uint4 wv = *reinterpret_cast<const uint4*>(up_bf16 + static_cast<size_t>(r) * kHcLowRank + lane * 8);
        float u = bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) * lo_a.x
                + bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16))     * lo_a.y
                + bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) * lo_a.z
                + bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16))     * lo_a.w
                + bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)) * lo_b.x
                + bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16))     * lo_b.y
                + bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)) * lo_b.z
                + bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16))     * lo_b.w;
        u = warp_reduce_sum(u);
        if (lane == 0) {
            mix += xn[static_cast<size_t>(m) * kHcDim + r] * fast_sigmoid(u);
        }
    }

    if (lane == 0) {
        const float res = 0.25f * mix;
        out_mixed[static_cast<size_t>(m) * kHiddenSize + d] = res;
        if (df2_tap_out) {
            const int tap_stride = (df2_tap_stride > 0) ? df2_tap_stride : kHiddenSize;
            df2_tap_out[static_cast<size_t>(m) * tap_stride + d] = res;
        }
    }
}

// ===========================================================================
// 3. Plain RMSNorm Kernels (F32 & BF16 weights; plain * w, 1+w already baked!)
// ===========================================================================
template <bool WeightIsBf16>
__global__ void rms_norm_kernel(const float* __restrict__ x,
                                const void* __restrict__ w_ptr,
                                float* __restrict__ y,
                                int M, int cols, float eps) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float smem_sq[8];
    __shared__ float smem_inv_rms;

    const int m    = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;

    const float* x_row = x + static_cast<size_t>(m) * cols;
    float*       y_row = y + static_cast<size_t>(m) * cols;

    float sq = 0.0f;
    if ((cols & 3) == 0) {
        for (int i = tid * 4; i < cols; i += static_cast<int>(blockDim.x) * 4) {
            const float4 v = *reinterpret_cast<const float4*>(x_row + i);
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < cols; i += static_cast<int>(blockDim.x)) {
            const float v = x_row[i];
            sq += v * v;
        }
    }

    sq = warp_reduce_sum(sq);
    if (lane == 0) smem_sq[warp] = sq;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < n_warps; ++w) total += smem_sq[w];
        smem_inv_rms = rsqrtf(total / static_cast<float>(cols) + eps);
    }
    __syncthreads();

    const float inv_rms = smem_inv_rms;
    for (int i = tid; i < cols; i += static_cast<int>(blockDim.x)) {
        float wv;
        if constexpr (WeightIsBf16) {
            wv = bf16_bits_to_f32(static_cast<const uint16_t*>(w_ptr)[i]);
        } else {
            wv = static_cast<const float*>(w_ptr)[i];
        }
        y_row[i] = (x_row[i] * inv_rms) * wv;
    }
}

// ===========================================================================
// 4. DFlash2 Dynamic 2-Tap Grouped Causal Conv & SwiGLU
// ===========================================================================
__global__ void df_dyn_conv2_kernel(const float* __restrict__ x,
                                    const float* __restrict__ dyn_512,
                                    const uint16_t* __restrict__ base_bf16,
                                    float* __restrict__ out_or_res,
                                    int M, int seg_len, bool is_post_add) {
    pdl_wait();
    pdl_launch_dependents();
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int total = M * kHiddenSize;
    if (idx >= total) return;

    const int m = idx / kHiddenSize;
    const int c = idx - m * kHiddenSize;
    const int g = c / kDfConvGroup; // 0..127 (kDfConvGroup = 16)

    const int base_off = is_post_add ? (2 * kHiddenSize) : 0; // 4096 vs 0
    const int dyn_off  = is_post_add ? (2 * kDfConvGroups) : 0; // 256 vs 0

    const float* dyn_row = dyn_512 + static_cast<size_t>(m) * (4 * kDfConvGroups) + dyn_off;

    // Tap 0 (current position t = m): base[base_off + c] + dyn_row[g]
    const float w_cur = bf16_bits_to_f32(base_bf16[base_off + c]) + dyn_row[g];
    float acc = w_cur * x[static_cast<size_t>(m) * kHiddenSize + c];

    // Tap 1 (previous position t - 1 = m - 1, reset at m % seg_len == 0)
    const int eff_seg = (seg_len > 0) ? seg_len : M;
    if ((m % eff_seg) != 0) {
        const float w_prev = bf16_bits_to_f32(base_bf16[base_off + kHiddenSize + c]) + dyn_row[kDfConvGroups + g];
        acc += w_prev * x[static_cast<size_t>(m - 1) * kHiddenSize + c];
    }

    if (is_post_add) {
        out_or_res[idx] += acc;
    } else {
        out_or_res[idx] = acc;
    }
}

__global__ void swiglu_f32_kernel(const float* __restrict__ gate,
                                  const float* __restrict__ up,
                                  float* __restrict__ out,
                                  int n_elems) {
    pdl_wait();
    pdl_launch_dependents();
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if ((n_elems & 3) == 0) {
        const int n4 = n_elems >> 2;
        if (idx >= n4) return;
        const float4 g = *reinterpret_cast<const float4*>(gate + idx * 4);
        const float4 u = *reinterpret_cast<const float4*>(up   + idx * 4);
        float4 r;
        r.x = fast_silu(g.x) * u.x;
        r.y = fast_silu(g.y) * u.y;
        r.z = fast_silu(g.z) * u.z;
        r.w = fast_silu(g.w) * u.w;
        *reinterpret_cast<float4*>(out + idx * 4) = r;
    } else {
        if (idx >= n_elems) return;
        out[idx] = fast_silu(gate[idx]) * up[idx];
    }
}

// ===========================================================================
// Tensor Core HC8 with per-token FP16 scaling (reference width >= 6).
// ===========================================================================

// One full sector per lane avoids partial writes from strided float4 stores.
__device__ __forceinline__ void hc_store8(float* ptr, float4 a, float4 b) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0) {
        asm volatile("st.global.v8.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :: "l"(ptr), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w),
               "f"(b.x), "f"(b.y), "f"(b.z), "f"(b.w) : "memory");
    } else {
        *reinterpret_cast<float4*>(ptr) = a;
        *reinterpret_cast<float4*>(ptr + 4) = b;
    }
}

// The RMS is per stream, but all four streams share a single FP16 scale.
// Keep only these statistics and the eight warp sums per injection channel
// in the unused tail of f16_act. A stream dependency publishes each pass.
struct alignas(16) HcNarrowRow {
    float inv_rms[kHcCount];
    float peak[kHcCount];
    float dot[8][kHcCount];
};
static_assert((kHcDim + kHcLowRank) * sizeof(uint16_t) + sizeof(HcNarrowRow)
              <= kMaxQ8Cols * sizeof(uint16_t));
static_assert(kNumExpertsUsed >= 2); // f16_row_scale holds both X and lo scales.

constexpr int kHcLines = kHcLowRank * kHcDim / 128;
constexpr int kHcReadAheadBlocks = 8;

// Both launch shapes keep the two dot4 squares per lane, XOR warp
// reduction and ordered sum of the eight warps within a stream.
template<bool FusePack>
__device__ __forceinline__ HcEight hc_normalize_stream(
        float* residual, const float* prev, const float* gates, const float* norm,
        int m, int c, float* squares, float& r) {
    const int t = threadIdx.x & 255, w = threadIdx.x >> 5, lane = t & 31;
    const int off = c * kHiddenSize + t * 8;
    const int idx = m * kHcDim + off;
    // Each lane owns a full sector. Keep the float4 fallback for views
    // whose base is only 16-byte aligned.
    auto load8 = [](const float* ptr) {
        if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0) return HcEight::values(ptr);
        const auto* p = reinterpret_cast<const float4*>(ptr);
        return HcEight{p[0], p[1]};
    };
    const auto weights = load8(norm + off);
    pdl_wait();
    if constexpr (!FusePack) pdl_launch_dependents();
    const auto x = load8(residual + idx);
    float4 a = x.a, b = x.b;
    if (prev && gates) {
        const float s = 2.0f * fast_sigmoid(gates[kHcCount * m + c] * 0.25f);
        const auto p = load8(prev + m * kHiddenSize + t * 8);
        a.x += s*p.a.x; a.y += s*p.a.y; a.z += s*p.a.z; a.w += s*p.a.w;
        b.x += s*p.b.x; b.y += s*p.b.y; b.z += s*p.b.z; b.w += s*p.b.w;
        hc_store8(residual + idx, a, b);
    }
    // Match the original 256-thread kernel. With implicit contraction,
    // ptxas rounded y*y first in the 1024-thread variant and x*x first in
    // the 256-thread variant. One RMS bit can cross an FP16 rounding boundary.
    auto sq = [](float4 x) {
        float sum = __fmul_rn(x.x, x.x);
        sum = __fmaf_rn(x.y, x.y, sum);
        sum = __fmaf_rn(x.z, x.z, sum);
        return __fmaf_rn(x.w, x.w, sum);
    };
    const float sum = warp_reduce_sum(sq(a) + sq(b));
    if (!lane) squares[w] = sum;
    __syncthreads();
    // Broadcast the same eight shared words to every warp, avoiding a
    // second barrier for the inverse RMS.
    float total = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) total += squares[8 * (w >> 3) + j];
    r = rsqrtf(total * (1.0f / kHiddenSize) + kRmsEps);
    const float4 u = weights.a, v = weights.b;
    a.x=(a.x*r)*u.x; a.y=(a.y*r)*u.y; a.z=(a.z*r)*u.z; a.w=(a.w*r)*u.w;
    b.x=(b.x*r)*v.x; b.y=(b.y*r)*v.y; b.z=(b.z*r)*v.z; b.w=(b.w*r)*v.w;
    return {a, b};
}

// One CTA per stream and token on the unfused path.
__global__ __launch_bounds__(256)
void hc_narrow_write_norm_kernel(
        float* __restrict__ residual, const float* __restrict__ prev,
        const float* __restrict__ gates, const float* __restrict__ norm,
        HcNarrowRow* __restrict__ stats, float* __restrict__ xn) {
    __shared__ float squares[8], peaks[8];
    const int c = blockIdx.x, m = blockIdx.y;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int idx = m * kHcDim + c * kHiddenSize + t * 8;
    float r;
    const auto row = hc_normalize_stream<false>(residual, prev, gates, norm, m, c, squares, r);
    const float4 a = row.a, b = row.b;
    if (xn) hc_store8(xn + idx, a, b);
    auto mag = [](float4 x) {return fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));};
    const float mx = warp_reduce_max(fmaxf(mag(a),mag(b)));
    if (!lane) peaks[w] = mx;
    __syncthreads();
    if (w == 0) {
        float peak = peaks[lane & 7];
        #pragma unroll
        for (int j = 4; j; j >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, j, 8));
        if (!lane) {
            stats[m].inv_rms[c] = r;
            stats[m].peak[c] = peak;
        }
    }
}

template<int Stride>
__device__ __forceinline__ void hc_inject_dot(const uint2 (&weights)[8], const float4* tile,
                                               HcNarrowRow* stats, int c, int t) {
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint2 p = weights[i];
        const float4 x = tile[i * Stride];
        // The standalone injection dot rounds its y product first.
        float v = __fmul_rn(bf16_bits_to_f32(p.x >> 16), x.y);
        v = __fmaf_rn(bf16_bits_to_f32(p.x & 65535), x.x, v);
        v = __fmaf_rn(bf16_bits_to_f32(p.y & 65535), x.z, v);
        dot += __fmaf_rn(bf16_bits_to_f32(p.y >> 16), x.w, v);
    }
    dot = warp_reduce_sum(dot);
    if (!(t & 31)) stats->dot[t >> 5][c] = dot;
}

// One CTA owns the full 8192-value row so the FP16 scale covers all
// four streams. The 32 KiB transpose preserves the original injection
// strip order. Other CTAs bring down-projection lines into L2 in parallel.
__global__ __launch_bounds__(1024)
void hc_narrow_fused_kernel(
        float* __restrict__ residual, const float* __restrict__ prev,
        const float* __restrict__ gates, const float* __restrict__ norm,
        HcNarrowRow* __restrict__ stats, uint4* __restrict__ packed,
        float* __restrict__ scales, const uint16_t* __restrict__ inj,
        const int8_t* __restrict__ down_codes, int rows) {
    static_assert(kHcDim == 1024 * 8 && kHcCount == 4 && kHiddenSize == 256 * 8);
    __shared__ float squares[32], peaks[32];
    __shared__ float4 tile[kHcDim / 4];
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= rows) {
        const int i = (m - rows) * 1024 + tid;
        if (i < kHcLines) asm volatile("prefetch.global.L2 [%0];" :: "l"(down_codes + i * 128));
        pdl_wait();
        pdl_launch_dependents();
        return;
    }
    const int t = tid & 255, c = tid >> 8, w = tid >> 5, lane = tid & 31;
    uint2 weights[8];
    if (inj) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            weights[i] = *reinterpret_cast<const uint2*>(inj + c*kHcDim + (t + i*256)*4);
    }
    float r;
    const auto row = hc_normalize_stream<true>(residual, prev, gates, norm, m, c, squares, r);
    const float4 a = row.a, b = row.b;
    tile[tid*2] = a;
    tile[tid*2+1] = b;
    auto mag = [](float4 x) {return fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));};
    float mx = warp_reduce_max(fmaxf(mag(a),mag(b)));
    if (!lane) peaks[w] = mx;
    __syncthreads();
    mx = warp_reduce_max(peaks[lane]);
    const float inv = mx > 0 ? 2048.0f / mx : 0.0f;
    if (!tid) scales[m] = mx > 0 ? mx * (1.0f / 2048.0f) : 1.0f;
    pdl_launch_dependents();
    auto pack = [inv](float x, float y) {
        const __half2_raw p = __floats2half2_rn(x*inv, y*inv);
        return unsigned(p.x) | (unsigned(p.y) << 16);
    };
    packed[m*1024 + tid] = make_uint4(pack(a.x,a.y), pack(a.z,a.w), pack(b.x,b.y), pack(b.z,b.w));
    if (inj) hc_inject_dot<256>(weights, tile + t, stats + m, c, t);
}

// Each of four CTAs takes 64 consecutive dot4 lanes from all eight
// 1024-element strips. Transpose just this quarter of the row (8 KiB)
// so every injection dot still visits strips 0..7 in the original order.
__global__ __launch_bounds__(256)
void hc_narrow_pack_inject_kernel(
        const float* __restrict__ residual, const float* __restrict__ norm,
        HcNarrowRow* __restrict__ stats, uint2* __restrict__ packed,
        float* __restrict__ scales, const uint16_t* __restrict__ inj,
        const int8_t* __restrict__ down_codes, int rows) {
    __shared__ float4 tile[8 * 64];
    const int block = blockIdx.x, tid = threadIdx.x;
    if (block >= rows * 4) {
        const int first = (block - rows * 4) * 256 + tid;
        for (int i = first; i < kHcLines; i += kHcReadAheadBlocks * 256)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(down_codes + i * 128));
        pdl_wait();
        pdl_launch_dependents();
        return;
    }
    const int m = block / 4, slice = block & 3;
    const int c = tid / 64, lane = tid & 63;
    const int t = slice * 64 + lane;
    const int off = c * kHiddenSize + 4 * t;
    const int idx = m * kHcDim + off;
    const float4 u = *reinterpret_cast<const float4*>(norm + off);
    const float4 v = *reinterpret_cast<const float4*>(norm + off + 1024);
    // Only immutable weights may overlap the residual update.
    uint2 weights[8];
    if (inj) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            weights[i] = *reinterpret_cast<const uint2*>(inj + c*kHcDim + (t + i*256)*4);
    }
    pdl_wait();
    const float4 peak = *reinterpret_cast<const float4*>(stats[m].peak);
    const float mx = fmaxf(fmaxf(peak.x, peak.y), fmaxf(peak.z, peak.w));
    const float inv = mx > 0 ? 2048.0f / mx : 0.0f;
    if (slice == 0 && tid == 0) scales[m] = mx > 0 ? mx * (1.0f / 2048.0f) : 1.0f;
    const float r = stats[m].inv_rms[c];
    auto normalize = [r](float4 a, float4 w) {
        return make_float4((a.x*r)*w.x, (a.y*r)*w.y, (a.z*r)*w.z, (a.w*r)*w.w);
    };
    const float4 a = normalize(*reinterpret_cast<const float4*>(residual + idx), u);
    const float4 b = normalize(*reinterpret_cast<const float4*>(residual + idx + 1024), v);
    pdl_launch_dependents();
    auto pack = [inv](float x, float y) {
        const __half2_raw p = __floats2half2_rn(x*inv, y*inv);
        return unsigned(p.x) | (unsigned(p.y) << 16);
    };
    packed[idx/4] = make_uint2(pack(a.x,a.y), pack(a.z,a.w));
    packed[idx/4 + 256] = make_uint2(pack(b.x,b.y), pack(b.z,b.w));
    if (!inj) return;
    tile[(2*c)*64 + lane] = a;
    tile[(2*c+1)*64 + lane] = b;
    __syncthreads();
    hc_inject_dot<64>(weights, tile + lane, stats + m, c, t);
}

// Long prefill uses the space vacated by the PLE output. A block owns one
// token, with eight warps per stream. Keep all reductions in FP32 and
// preserve the four inverse RMS values only until the row is normalized.
__global__ __launch_bounds__(1024)
void hc_bf16_read_kernel(float* __restrict__ residual, HcPrefillResidual compact,
                         const float* __restrict__ prev, const float* __restrict__ gates,
                         const float* __restrict__ norm, const uint16_t* __restrict__ inj,
                         float* __restrict__ out_inj, uint4* __restrict__ packed,
                         float* __restrict__ scales) {
    const int m = blockIdx.x, t = threadIdx.x;
    const int stream = t / 256, warp = t / 32, lane = t & 31;
    const int off = m * kHcDim + t * 8;
    float v[8];
    auto unpack = [&](uint4 p) {
        const uint32_t pair[] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2*i] = bf16_bits_to_f32(pair[i]);
            v[2*i+1] = bf16_bits_to_f32(pair[i] >> 16);
        }
    };
    if (compact.first) {
        const auto* p = reinterpret_cast<const float4*>(residual + off);
        v[0] = p[0].x; v[1] = p[0].y; v[2] = p[0].z; v[3] = p[0].w;
        v[4] = p[1].x; v[5] = p[1].y; v[6] = p[1].z; v[7] = p[1].w;
    } else {
        unpack(*reinterpret_cast<const uint4*>(compact.data + off));
    }
    if (prev && gates) {
        const float gate = 2.0f * fast_sigmoid(gates[m * 4 + stream] * 0.25f);
        const auto* b = reinterpret_cast<const float4*>(prev + m * kHiddenSize + (t & 255) * 8);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            v[4*i] += gate * b[i].x; v[4*i+1] += gate * b[i].y;
            v[4*i+2] += gate * b[i].z; v[4*i+3] += gate * b[i].w;
        }
    }
    if (compact.last) {
        auto* p = reinterpret_cast<float4*>(residual + off);
        p[0] = make_float4(v[0], v[1], v[2], v[3]);
        p[1] = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        auto pair = [&](int j) {
            const __nv_bfloat162_raw q = __floats2bfloat162_rn(v[j], v[j+1]);
            return unsigned(q.x) | (unsigned(q.y) << 16);
        };
        const uint4 q = make_uint4(pair(0), pair(2), pair(4), pair(6));
        *reinterpret_cast<uint4*>(compact.data + off) = q;
        unpack(q);
    }
    __shared__ float partial[5][32], rms[4], inv;
    float sq = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq += v[i] * v[i];
    sq = warp_reduce_sum(sq);
    if (!lane) partial[0][warp] = sq;
    __syncthreads();
    if (t < 4) {
        float total = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += partial[0][t * 8 + w];
        rms[t] = rsqrtf(total * (1.0f / kHiddenSize) + kRmsEps);
    }
    __syncthreads();

    float mx = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = (v[i] * rms[stream]) * norm[t * 8 + i];
        mx = fmaxf(mx, fabsf(v[i]));
    }
    mx = warp_reduce_max(mx);
    if (!lane) partial[4][warp] = mx;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 q = *reinterpret_cast<const uint4*>(inj + c * kHcDim + t * 8);
        const uint32_t pair[] = {q.x, q.y, q.z, q.w};
        float d = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            d += v[2*i] * bf16_bits_to_f32(pair[i]);
            d += v[2*i+1] * bf16_bits_to_f32(pair[i] >> 16);
        }
        d = warp_reduce_sum(d);
        if (!lane) partial[c][warp] = d;
    }
    __syncthreads();
    if (warp < 4) {
        const float d = warp_reduce_sum(partial[warp][lane]);
        if (!lane) out_inj[m * 4 + warp] = d;
    } else if (warp == 4) {
        const float peak = warp_reduce_max(partial[4][lane]);
        if (!lane) {
            scales[m] = peak > 0 ? peak * (1.0f / 2048.0f) : 1.0f;
            inv = peak > 0 ? 2048.0f / peak : 0.0f;
        }
    }
    __syncthreads();
    auto pack = [&](int j) {
        const __half2_raw h = __floats2half2_rn(v[j] * inv, v[j+1] * inv);
        return unsigned(h.x) | (unsigned(h.y) << 16);
    };
    packed[off / 8] = make_uint4(pack(0), pack(2), pack(4), pack(6));
}

// Fused 4-Stream gr_write + RMSNorm + BF16 Inject [4, 8192] + Row-Scaled FP16 Quantize in ONE Single Pass (M >= 48)!
// Eliminates 2 extra kernel launches and 2 full DRAM re-reads of ws.hc_xn [M, 8192] + 3x redundant prev_block_out reads!
template<bool WriteAndInject>
__device__ __forceinline__
void hc_write_norm_inj_row(float* __restrict__ R_inout,
                           const float* __restrict__ prev_block_out,
                           const float* __restrict__ prev_inject,
                           const float* __restrict__ norm_w_f32,
                           float* __restrict__ out_xn,
                           bool save_rms_only,
                           uint32_t* __restrict__ out_f16x2,
                           float* __restrict__ out_row_scale,
                           bool emit_f16,
                           const uint16_t* __restrict__ inj_bf16,
                           float* __restrict__ out_inj,
                           int m) {
    __shared__ float smem_red[5][8]; // [0..3] = stream sq or inj dot0..3; [4] = row amax
    __shared__ float smem_inv_rms[4];
    __shared__ float smem_f16_inv;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int off  = tid * 8; // 8 contiguous floats per stream (256 * 8 = 2048 = kHiddenSize)

    float* r_base  = R_inout + static_cast<size_t>(m) * kHcDim;
    float* xn_base = out_xn  + static_cast<size_t>(m) * kHcDim;

    const bool do_write = WriteAndInject || (prev_block_out != nullptr && prev_inject != nullptr);
    float4 s0_0 = *reinterpret_cast<const float4*>(r_base + 0 * kHiddenSize + off);
    float4 s0_1 = *reinterpret_cast<const float4*>(r_base + 0 * kHiddenSize + off + 4);
    float4 s1_0 = *reinterpret_cast<const float4*>(r_base + 1 * kHiddenSize + off);
    float4 s1_1 = *reinterpret_cast<const float4*>(r_base + 1 * kHiddenSize + off + 4);
    float4 s2_0 = *reinterpret_cast<const float4*>(r_base + 2 * kHiddenSize + off);
    float4 s2_1 = *reinterpret_cast<const float4*>(r_base + 2 * kHiddenSize + off + 4);
    float4 s3_0 = *reinterpret_cast<const float4*>(r_base + 3 * kHiddenSize + off);
    float4 s3_1 = *reinterpret_cast<const float4*>(r_base + 3 * kHiddenSize + off + 4);

    if (do_write) {
        const float* bo_row = prev_block_out + static_cast<size_t>(m) * kHiddenSize + off;
        const float4 b0 = *reinterpret_cast<const float4*>(bo_row);
        const float4 b1 = *reinterpret_cast<const float4*>(bo_row + 4);
        const float* pi = prev_inject + m * kHcCount;
        // Evaluate the four stream gates in parallel and broadcast them.
        const float gate = 2.0f * fast_sigmoid(pi[lane & 3] * 0.25f);
        const float g0 = __shfl_sync(0xffffffffu, gate, 0);
        const float g1 = __shfl_sync(0xffffffffu, gate, 1);
        const float g2 = __shfl_sync(0xffffffffu, gate, 2);
        const float g3 = __shfl_sync(0xffffffffu, gate, 3);

        s0_0.x += b0.x * g0; s0_0.y += b0.y * g0; s0_0.z += b0.z * g0; s0_0.w += b0.w * g0;
        s0_1.x += b1.x * g0; s0_1.y += b1.y * g0; s0_1.z += b1.z * g0; s0_1.w += b1.w * g0;
        hc_store8(r_base + 0 * kHiddenSize + off, s0_0, s0_1);

        s1_0.x += b0.x * g1; s1_0.y += b0.y * g1; s1_0.z += b0.z * g1; s1_0.w += b0.w * g1;
        s1_1.x += b1.x * g1; s1_1.y += b1.y * g1; s1_1.z += b1.z * g1; s1_1.w += b1.w * g1;
        hc_store8(r_base + 1 * kHiddenSize + off, s1_0, s1_1);

        s2_0.x += b0.x * g2; s2_0.y += b0.y * g2; s2_0.z += b0.z * g2; s2_0.w += b0.w * g2;
        s2_1.x += b1.x * g2; s2_1.y += b1.y * g2; s2_1.z += b1.z * g2; s2_1.w += b1.w * g2;
        hc_store8(r_base + 2 * kHiddenSize + off, s2_0, s2_1);

        s3_0.x += b0.x * g3; s3_0.y += b0.y * g3; s3_0.z += b0.z * g3; s3_0.w += b0.w * g3;
        s3_1.x += b1.x * g3; s3_1.y += b1.y * g3; s3_1.z += b1.z * g3; s3_1.w += b1.w * g3;
        hc_store8(r_base + 3 * kHiddenSize + off, s3_0, s3_1);
    }

    auto sq8 = [](float4 a, float4 b) -> float {
        // Fix the first rounding point even when the load order changes.
        auto sq = [](float4 x) {
            const float xy = __fmaf_rn(x.y, x.y, __fmul_rn(x.x, x.x));
            return __fmaf_rn(x.w, x.w, __fmaf_rn(x.z, x.z, xy));
        };
        return sq(a) + sq(b);
    };
    const float q0 = warp_reduce_sum(sq8(s0_0, s0_1));
    const float q1 = warp_reduce_sum(sq8(s1_0, s1_1));
    const float q2 = warp_reduce_sum(sq8(s2_0, s2_1));
    const float q3 = warp_reduce_sum(sq8(s3_0, s3_1));
    if (lane == 0) {
        smem_red[0][warp] = q0;
        smem_red[1][warp] = q1;
        smem_red[2][warp] = q2;
        smem_red[3][warp] = q3;
    }
    __syncthreads();

    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem_red[tid][w];
        smem_inv_rms[tid] = rsqrtf(tot * (1.0f / static_cast<float>(kHiddenSize)) + kRmsEps);
        if (save_rms_only) out_xn[m * kHcCount + tid] = smem_inv_rms[tid];
    }
    __syncthreads();

    auto norm_store = [&](float4& a, float4& b, float inv, int c_idx, float& amax) {
        const float4 w0 = *reinterpret_cast<const float4*>(norm_w_f32 + c_idx * kHiddenSize + off);
        const float4 w1 = *reinterpret_cast<const float4*>(norm_w_f32 + c_idx * kHiddenSize + off + 4);
        a.x = (a.x * inv) * w0.x; a.y = (a.y * inv) * w0.y; a.z = (a.z * inv) * w0.z; a.w = (a.w * inv) * w0.w;
        b.x = (b.x * inv) * w1.x; b.y = (b.y * inv) * w1.y; b.z = (b.z * inv) * w1.z; b.w = (b.w * inv) * w1.w;
        if (!save_rms_only) {
            hc_store8(xn_base + c_idx * kHiddenSize + off, a, b);
        }
        amax = fmaxf(amax, fmaxf(
            fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
            fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)))));
    };

    float amax = 0.0f;
    norm_store(s0_0, s0_1, smem_inv_rms[0], 0, amax);
    norm_store(s1_0, s1_1, smem_inv_rms[1], 1, amax);
    norm_store(s2_0, s2_1, smem_inv_rms[2], 2, amax);
    norm_store(s3_0, s3_1, smem_inv_rms[3], 3, amax);

    const bool do_bf16_inj = WriteAndInject || (out_inj != nullptr && inj_bf16 != nullptr);
    float d_inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (do_bf16_inj) {
        auto dot_bf16_8 = [](const uint16_t* wp, float4 a, float4 b) -> float {
            const uint4 wb = *reinterpret_cast<const uint4*>(wp); // 8 x uint16_t (16B aligned since off is multiple of 8 -> 16 bytes!)
            float sum = 0.0f;
            sum += bf16_bits_to_f32(static_cast<uint16_t>(wb.x & 0xFFFFu)) * a.x;
            sum += bf16_bits_to_f32(static_cast<uint16_t>(wb.x >> 16))     * a.y;
            sum += bf16_bits_to_f32(static_cast<uint16_t>(wb.y & 0xFFFFu)) * a.z;
            sum += bf16_bits_to_f32(static_cast<uint16_t>(wb.y >> 16))     * a.w;
            sum += bf16_bits_to_f32(static_cast<uint16_t>(wb.z & 0xFFFFu)) * b.x;
            sum += bf16_bits_to_f32(static_cast<uint16_t>(wb.z >> 16))     * b.y;
            sum += bf16_bits_to_f32(static_cast<uint16_t>(wb.w & 0xFFFFu)) * b.z;
            sum += bf16_bits_to_f32(static_cast<uint16_t>(wb.w >> 16))     * b.w;
            return sum;
        };
        #pragma unroll
        for (int ic = 0; ic < 4; ++ic) {
            const uint16_t* wr = inj_bf16 + ic * kHcDim;
            float acc = 0.0f;
            acc += dot_bf16_8(wr + 0 * kHiddenSize + off, s0_0, s0_1);
            acc += dot_bf16_8(wr + 1 * kHiddenSize + off, s1_0, s1_1);
            acc += dot_bf16_8(wr + 2 * kHiddenSize + off, s2_0, s2_1);
            acc += dot_bf16_8(wr + 3 * kHiddenSize + off, s3_0, s3_1);
            d_inj[ic] = warp_reduce_sum(acc);
        }
    }

    if (emit_f16) {
        amax = warp_reduce_max(amax);
    }

    if (do_bf16_inj || emit_f16) {
        if (lane == 0) {
            if (do_bf16_inj) {
                smem_red[0][warp] = d_inj[0];
                smem_red[1][warp] = d_inj[1];
                smem_red[2][warp] = d_inj[2];
                smem_red[3][warp] = d_inj[3];
            }
            if (emit_f16) {
                smem_red[4][warp] = amax;
            }
        }
        __syncthreads();

        if (do_bf16_inj && tid < 4) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += smem_red[tid][w];
            out_inj[m * kHcCount + tid] = sum;
        }
        if (emit_f16 && tid == 0) {
            float gmax = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, smem_red[4][w]);
            out_row_scale[m] = (gmax > 0.0f) ? (gmax * (1.0f / 2048.0f)) : 1.0f;
            smem_f16_inv     = (gmax > 0.0f) ? (2048.0f / gmax) : 0.0f;
        }
        if (emit_f16) {
            __syncthreads();
            const float inv = smem_f16_inv;
            uint32_t* ym = out_f16x2 + static_cast<size_t>(m) * (kHcDim >> 1);
            auto store_f16_8 = [&](int c_idx, float4 a, float4 b) {
                const __half2_raw h0 = __floats2half2_rn(a.x * inv, a.y * inv);
                const __half2_raw h1 = __floats2half2_rn(a.z * inv, a.w * inv);
                const __half2_raw h2 = __floats2half2_rn(b.x * inv, b.y * inv);
                const __half2_raw h3 = __floats2half2_rn(b.z * inv, b.w * inv);
                uint4 pk;
                pk.x = static_cast<uint32_t>(h0.x) | (static_cast<uint32_t>(h0.y) << 16);
                pk.y = static_cast<uint32_t>(h1.x) | (static_cast<uint32_t>(h1.y) << 16);
                pk.z = static_cast<uint32_t>(h2.x) | (static_cast<uint32_t>(h2.y) << 16);
                pk.w = static_cast<uint32_t>(h3.x) | (static_cast<uint32_t>(h3.y) << 16);
                *reinterpret_cast<uint4*>(ym + c_idx * (kHiddenSize >> 1) + tid * 4) = pk;
            };
            store_f16_8(0, s0_0, s0_1);
            store_f16_8(1, s1_0, s1_1);
            store_f16_8(2, s2_0, s2_1);
            store_f16_8(3, s3_0, s3_1);
        }
    }
}

__global__ __launch_bounds__(256)
void hc_fused_write_norm_inj_f16_kernel(
        float* __restrict__ residual, const float* __restrict__ prev, const float* __restrict__ gates, const float* __restrict__ norm,
        float* __restrict__ xn, bool save_rms_only, uint32_t* __restrict__ packed, float* __restrict__ scales, bool emit_f16,
        const uint16_t* __restrict__ inj, float* __restrict__ out_inj, int M) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.x;
    if (m < M) {
        hc_write_norm_inj_row<false>(residual, prev, gates, norm, xn, save_rms_only,
                                    packed, scales, emit_f16, inj, out_inj, m);
    }
}

// Interleave unsigned, biased codes with 0x64 to form exact FP16
// values 1152+q, then subtract the bias before the FP16 scale multiply.
// Both q and the block scale are exact in FP16, and their product needs
// at most 19 bits before rounding, so this matches FP32 -> FP16 bitwise.
__device__ __forceinline__ uint2 hc_unpack4(uint32_t packed, uint16_t scale) {
    const uint32_t q = packed ^ 0x80808080u;
    const uint32_t sc = static_cast<uint32_t>(scale) * 0x10001u;
    uint2 h;
    asm("sub.rn.f16x2 %0, %2, %5;\n"
        "sub.rn.f16x2 %1, %3, %5;\n"
        "mul.rn.f16x2 %0, %0, %4;\n"
        "mul.rn.f16x2 %1, %1, %4;\n"
        : "=&r"(h.x), "=&r"(h.y)
        : "r"(__byte_perm(q, 0x64646464u, 0x4140)),
          "r"(__byte_perm(q, 0x64646464u, 0x4342)), "r"(sc), "r"(0x64806480u));
    return h;
}

// A warp stages its full [16, 256] HC8 strip in 16-byte bursts. The
// row swizzle gives each of the eight HMMA groups four distinct banks.
template<bool StageCodes>
struct alignas(16) HcWeightStrip {
    uint32_t words[StageCodes ? 16 : 1][StageCodes ? 64 : 1];

    template<int Stride>
    __device__ __forceinline__ void stage(const int8_t* codes, int lane) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = 2 * i + (lane >> 4);
            const int word = (lane & 15) * 4;
            const auto* src = codes + row * Stride + word * 4;
            auto* dst = &words[row][word ^ ((row & 7) * 4)];
            if ((reinterpret_cast<uintptr_t>(codes) & 15u) == 0) {
                cp_async16_cg(dst, src);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) dst[j] = reinterpret_cast<const uint32_t*>(src)[j];
            }
        }
    }

    __device__ __forceinline__ uint32_t get(int row, int k) const {
        return words[row][(k / 4) ^ ((row & 7) * 4)];
    }
};

// Split each 1024-column K slice across four warps. The FP32
// reductions retain the same order for every compatible request shape.
template<int MTile, bool StageCodes, bool Cached = false, bool FullUpPrefetch = false>
__global__ __launch_bounds__(128, MTile == 1 || !StageCodes ? 3 : 2)
void hc8_down_tc_splitk8_kernel(const int8_t* __restrict__ down_codes,
                                const uint16_t* __restrict__ down_scales,
                                int srow,
                                const uint32_t* __restrict__ xn_f16x2,
                                const float* __restrict__ xn_row_scale,
                                float* __restrict__ out_lo_accum,
                                int M, const int8_t* __restrict__ up_codes) {
    constexpr int kMCols     = 8 * MTile; // 8 (MTile=1) or 16 (MTile=2)
    constexpr int kKSlice    = 1024;      // 8192 / 8
    constexpr int kHalfSlice = 512;       // kKSlice / 2 f16x2 words
    constexpr int kHalfCols  = kHcDim >> 1; // 4096

    __shared__ union {
        struct {
            alignas(16) uint32_t x_f16x2[kMCols][kHalfSlice + (StageCodes ? 0 : 8)];
            HcWeightStrip<StageCodes> codes[4];
        } tile;
        float    warp_sum[4][16][kMCols + 1];         // 2.0 KiB or 4.0 KiB
    } smem;

    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int warp_k = tid >> 5;                      // 0..3 (each warp owns 256 cols of the 1024-col slice!)
    const int lane   = tid & 31;
    const int g      = lane >> 2;                     // 0..7
    const int c      = lane & 3;                      // 0..3

    const int r_cta   = static_cast<int>(blockIdx.x) * 16;
    const int m_base  = static_cast<int>(blockIdx.y) * kMCols;
    const int k_cta   = static_cast<int>(blockIdx.z) * kKSlice;
    const int kp_cta  = static_cast<int>(blockIdx.z) * kHalfSlice;

    const int k_warp = k_cta + warp_k * 256;
    const int kp_warp = warp_k * 128;
    const int r0 = r_cta + g;
    const int r1 = r0 + 8;
    const auto* weights = down_codes + r_cta * kHcDim + k_warp;
    const uint16_t* s0 = down_scales + static_cast<size_t>(r0) * srow + (k_warp >> 5);
    const uint16_t* s1 = down_scales + static_cast<size_t>(r1) * srow + (k_warp >> 5);
    auto* strip = smem.tile.codes + (StageCodes ? warp_k : 0);
    if constexpr (!Cached) {
        if (c == 0) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(s0));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(s1));
        }
    }
    if constexpr (StageCodes) {
        strip->template stage<kHcDim>(weights, lane);
        pdl_wait();
        #pragma unroll
        for (int mc = 0; mc < kMCols; ++mc) {
            const int m = min(m_base + mc, M - 1);
            cp_async16_cg(&smem.tile.x_f16x2[mc][(tid * 4) ^ ((mc & 3) * 8)],
                          xn_f16x2 + m * kHalfCols + kp_cta + tid * 4);
        }
        cp_async_commit();
        cp_async_wait<0>();
    } else {
        if constexpr (!Cached) {
            // One 128-byte L2 prefetch per lane covers the entire [16, 256] strip.
            asm volatile("prefetch.global.L2 [%0];" :: "l"(weights + (lane >> 1) * kHcDim + (lane & 1) * 128));
        }
        pdl_wait();
        // Use cp_async16_cg after pdl_wait() so ptxas cannot hoist const __restrict__
        // activation loads above ACQBULK (and avoids register staging of 16 uint4s).
        #pragma unroll
        for (int mc = 0; mc < kMCols; ++mc) {
            const int m = min(m_base + mc, M - 1);
            cp_async16_cg(&smem.tile.x_f16x2[mc][tid * 4],
                          xn_f16x2 + m * kHalfCols + kp_cta + tid * 4);
        }
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    float acc[MTile][4];
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) { // 8 blocks of 32 = 256 cols
        const uint16_t sc0 = s0[kb];
        const uint16_t sc1 = s1[kb];

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_off = kb * 32 + sub * 16 + 4 * c;
            uint4 a;
            if constexpr (Cached) {
                const int tile = (r0 / 16) * (kHcDim / 16) + (k_warp + k_off) / 16;
                a = reinterpret_cast<const uint4*>(down_codes)[tile * 32 + lane];
            } else {
                const uint32_t q4_0 = StageCodes ? strip->get(g, k_off)
                    : *reinterpret_cast<const uint32_t*>(weights + g * kHcDim + k_off);
                const uint32_t q4_1 = StageCodes ? strip->get(g + 8, k_off)
                    : *reinterpret_cast<const uint32_t*>(weights + (g + 8) * kHcDim + k_off);
                const uint2 row0 = hc_unpack4(q4_0, sc0);
                const uint2 row1 = hc_unpack4(q4_1, sc1);
                a = make_uint4(row0.x, row1.x, row0.y, row1.y);
            }
            const int kp = (kp_warp + kb * 16 + sub * 8 + 2 * c) ^ (StageCodes ? (g & 3) * 8 : 0);
            #pragma unroll
            for (int mt = 0; mt < MTile; ++mt) {
                const int col_g = 8 * mt + g;
                const uint32_t b0 = smem.tile.x_f16x2[col_g][kp];
                const uint32_t b1 = smem.tile.x_f16x2[col_g][kp + 1];
                mma_f16_m16n8k16(acc[mt], a.x, a.y, a.z, a.w, b0, b1);
            }
        }
    }
    // With eight or fewer rows, defer the last quarter of the up weights
    // to hc_pack_lo_kernel only when that kernel runs. Fused-up skips it,
    // so FullUpPrefetch covers all 8 slices directly here.
    if ((StageCodes || FullUpPrefetch) && up_codes && blockIdx.y == 0 &&
        (FullUpPrefetch || MTile != 1 || blockIdx.z < 6)) {
        const int i = (blockIdx.z * 16 + blockIdx.x) * 128 + tid;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(up_codes + i * 128));
    }
    __syncthreads();

    pdl_launch_dependents();
    // Reuse the shared tile for the four warp partials after the last HMMA.
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        const int mc0 = 8 * mt + 2 * c;
        const int mc1 = mc0 + 1;
        smem.warp_sum[warp_k][g][mc0]     = acc[mt][0];
        smem.warp_sum[warp_k][g + 8][mc0] = acc[mt][2];
        smem.warp_sum[warp_k][g][mc1]     = acc[mt][1];
        smem.warp_sum[warp_k][g + 8][mc1] = acc[mt][3];
    }
    __syncthreads();

    const size_t kz_base = static_cast<size_t>(blockIdx.z) * static_cast<size_t>(M);
    for (int idx = tid; idx < 16 * kMCols; idx += 128) {
        const int mc    = idx / 16;
        const int rl    = idx & 15;
        const int m_abs = m_base + mc;
        if (m_abs < M) {
            const float part = (smem.warp_sum[0][rl][mc] + smem.warp_sum[1][rl][mc] +
                                smem.warp_sum[2][rl][mc] + smem.warp_sum[3][rl][mc]) * xn_row_scale[m_abs];
            out_lo_accum[(kz_base + static_cast<size_t>(m_abs)) * kHcLowRank + r_cta + rl] = part;
        }
    }
}

__device__ __forceinline__ HcEight hc_reduce_lo(const float* base, int M) {
    HcEight v;
    HcEight p[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) p[k] = HcEight::values(base + k * M * kHcLowRank);
    auto add = [](float4 a, float4 b) {
        return make_float4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w);
    };
    auto reduce = [add](float4 a, float4 b, float4 c, float4 d,
                        float4 e, float4 f, float4 g, float4 h) {
        const float4 x = add(add(add(a,b),add(c,d)),add(add(e,f),add(g,h)));
        return make_float4(fast_silu(x.x * 0.25f), fast_silu(x.y * 0.25f),
                           fast_silu(x.z * 0.25f), fast_silu(x.w * 0.25f));
    };
    v.a = reduce(p[0].a, p[1].a, p[2].a, p[3].a, p[4].a, p[5].a, p[6].a, p[7].a);
    v.b = reduce(p[0].b, p[1].b, p[2].b, p[3].b, p[4].b, p[5].b, p[6].b, p[7].b);
    return v;
}

__device__ __forceinline__ uint4 hc_encode_lo(HcEight v, float* scale) {
    auto mag = [](float4 a) {
        return fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    };
    const float amax = warp_reduce_max(fmaxf(mag(v.a), mag(v.b)));
    const float inv = amax > 0.0f ? (2048.0f / amax) : 0.0f;
    if (!(threadIdx.x & 31)) *scale = amax > 0.0f ? (amax * (1.0f / 2048.0f)) : 1.0f;
    auto pack = [inv](float a, float b) {
        const __half2_raw h = __floats2half2_rn(a * inv, b * inv);
        return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
    };
    return make_uint4(pack(v.a.x, v.a.y), pack(v.a.z, v.a.w),
                          pack(v.b.x, v.b.y), pack(v.b.z, v.b.w));
}

__device__ __forceinline__ float hc_inject_sum(const HcNarrowRow* stats, int i) {
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += stats[i / kHcCount].dot[w][i % kHcCount];
    return total;
}

// One warp owns a 256-element row. Load full sectors and keep both the
// split-K tree and the row maximum in registers. Extra warps finish the
// injection dots independently of the lo reduction, without another launch.
constexpr int kHcPackPrefetchBlocks = 32;
template<bool SplitK>
__global__ __launch_bounds__(32)
void hc_pack_lo_kernel(float* __restrict__ lo, int M,
                       uint4* __restrict__ out, float* __restrict__ scales,
                       const int8_t* up = nullptr, const HcNarrowRow* stats = nullptr,
                       float* __restrict__ out_inj = nullptr) {
    static_assert(kHcLowRank == 32 * 8);
    const int t = threadIdx.x, m = blockIdx.x;
    if (m >= M) {
        const int extra = m - M;
        if (up && extra < kHcPackPrefetchBlocks) {
            const int first = 3 * kHcLines / 4 + extra * 32 + t;
            for (int i = first; i < kHcLines; i += kHcPackPrefetchBlocks * 32)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(up + i * 128));
            pdl_wait();
            pdl_launch_dependents();
            return;
        }
        pdl_wait();
        pdl_launch_dependents();
        const int i = (extra - (up ? kHcPackPrefetchBlocks : 0)) * 32 + t;
        if (i < M * kHcCount) out_inj[i] = hc_inject_sum(stats, i);
        return;
    }
    pdl_wait();
    pdl_launch_dependents();
    const int idx = m * 32 + t;
    float* base = lo + idx * 8;
    HcEight v;
    if constexpr (SplitK) {
        v = hc_reduce_lo(base, M);
        if (!out) {
            hc_store8(base, v.a, v.b);
            return;
        }
    } else {
        v = HcEight::values(base);
    }
    out[idx] = hc_encode_lo(v, scales + m);
}

// Wide HC8 projection. Each warp owns sixteen independent weight rows
// and keeps their full reduction in register order. The warps share
// a double-buffered 64-column FP16 activation slab, using a bank swizzle for
// the uint2 loads. No FP16 weight expansion is written to shared memory.
template<int Tokens, int Warps, bool Cached = false>
__device__ __forceinline__
void hc8_down_tc_tile(const int8_t* __restrict__ down_codes,
                      const uint16_t* __restrict__ down_scales,
                      int srow,
                      const uint32_t* __restrict__ xn_f16x2,
                      const float* __restrict__ xn_row_scale,
                      float* __restrict__ out_lo,
                      int M, int x, int y) {
    constexpr int Kw = 64;
    constexpr int Half = Kw / 2;
    constexpr int KT = kHcDim / Kw;
    constexpr int Vectors = Kw / 8;
    constexpr int MT = Tokens / 8;
    __shared__ __align__(128) uint32_t a[2][Tokens][Half];
    const int tid = threadIdx.x, lane = tid & 31;
    const int g = lane >> 2, c = lane & 3;
    const int m0 = y * Tokens;
    const int r = x * (Warps * 16) + (tid >> 5) * 16 + g;
    const auto* w = down_codes + r * kHcDim;
    const auto* scale = down_scales + r * srow;

    auto stage = [&](int t) {
        #pragma unroll
        for (int i = tid; i < Tokens * Vectors; i += Warps * 32) {
            const int m = i / Vectors, off = (i % Vectors) * 4;
            const int src = m0 + m < M ? m0 + m : m0;
            cp_async16_cg(&a[t & 1][m][off ^ ((m & 3) << 3)], xn_f16x2 + src * (kHcDim / 2) + t * Half + off);
        }
        cp_async_commit();
    };
    float acc[MT][4] = {};
    stage(0);
    for (int t = 0; t < KT; ++t) {
        cp_async_wait<0>();
        __syncthreads();
        if (t + 1 < KT) stage(t + 1);
        #pragma unroll
        for (int sub = 0; sub < Kw/16; ++sub) {
            const int k = t * Kw + sub * 16;
            uint4 frag;
            if constexpr (Cached) {
                const int tile = (r / 16) * (kHcDim / 16) + k / 16;
                frag = reinterpret_cast<const uint4*>(down_codes)[tile * 32 + lane];
            } else {
                const uint2 x = hc_unpack4(*reinterpret_cast<const uint32_t*>(w + k + c * 4), scale[k / 32]);
                const uint2 y = hc_unpack4(*reinterpret_cast<const uint32_t*>(w + 8*kHcDim + k + c * 4), scale[8*srow + k / 32]);
                frag = make_uint4(x.x, y.x, x.y, y.y);
            }
            #pragma unroll
            for (int j = 0; j < MT; ++j) {
                const auto b = *reinterpret_cast<const uint2*>(&a[t & 1][j * 8 + g][((sub ^ (g & 3)) * 8) + 2 * c]);
                mma_f16_m16n8k16(acc[j], frag.x, frag.y, frag.z, frag.w, b.x, b.y);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < MT; ++j) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int m = m0 + j * 8 + 2 * c + i;
            if (m < M) {
                const float s = xn_row_scale[m] * 0.25f;
                out_lo[m * kHcLowRank + r] = fast_silu(acc[j][i] * s);
                out_lo[m * kHcLowRank + r + 8] = fast_silu(acc[j][i+2] * s);
            }
        }
    }
}

template<int Tokens, bool Cached = false, int Warps = 4>
__global__ __launch_bounds__(Warps * 32)
void hc8_down_tc_hmma_kernel(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales, int stride,
                             const uint32_t* __restrict__ packed, const float* __restrict__ row_scale, float* __restrict__ lo, int M) {
    pdl_wait();
    pdl_launch_dependents();
    hc8_down_tc_tile<Tokens, Warps, Cached>(codes, scales, stride, packed, row_scale, lo, M, blockIdx.x, blockIdx.y);
}

// Two 128-channel blocks per 32 rows. At 1,536 rows that leaves room for
// normalization work beside two projection blocks on each of the 48 SMs.
constexpr int kHcDownRows = 32;
constexpr int kHcWaveRows = 1536;
__global__ __launch_bounds__(256)
void hc8_prefill_kernel(
        float* residual, const float* prev, const float* gates, const float* norm,
        float* inv, uint32_t* packed, float* scales, const uint16_t* inj, float* out_inj,
        const int8_t* codes, const uint16_t* down_scale, int stride, float* lo,
        int start, int previous, int down_blocks) {
    const int block = blockIdx.x;
    if (block < down_blocks) {
        // The preceding launch finished these rows. Read the newest first.
        const int tile = down_blocks - 1 - block;
        hc8_down_tc_tile<kHcDownRows, 8>(
            codes, down_scale, stride, packed + previous * (kHcDim / 2),
            scales + previous, lo + previous * kHcLowRank, start - previous,
            tile % 2, tile / 2);
    } else {
        hc_write_norm_inj_row<true>(residual, prev, gates, norm, inv, true, packed,
                                    scales, true, inj, out_inj, start + block - down_blocks);
    }
}

// Fused HC8 up projection, sigmoid and four-stream mix. Each group of
// four warps owns 16 output channels and stages the same low-rank tile.
template<int MTile, bool StageCodes, bool Cached, bool ReusePacked, bool FuseLo>
__device__ __forceinline__
void hc_up_tile(const int8_t* __restrict__ up_codes, const uint16_t* __restrict__ up_scales,
                int srow, const uint4* __restrict__ lo_f16, const float* __restrict__ lo_scale,
                const float* __restrict__ xn, const float* __restrict__ residual,
                const float* __restrict__ norm, float* __restrict__ out_mixed,
                float* __restrict__ df2_tap_out, int df2_tap_stride, int M,
                const uint16_t* __restrict__ packed_xn, const float* __restrict__ split,
                const HcNarrowRow* __restrict__ stats, float* __restrict__ out_inj,
                SfQ8_1* __restrict__ out_q8 = nullptr) {
    constexpr int Groups = FuseLo ? 2 : 1;
    constexpr int kMCols = 8 * MTile; // 8, 16, or 32 tokens per CTA

    __shared__ union {
        struct {
            alignas(16) uint32_t lo_f16x2[kMCols][StageCodes ? 128 : 136];
            HcWeightStrip<StageCodes> codes[Groups * 4];
        } tile;
        float2 gate[Groups * 4][MTile][4][16];
    } smem;
    __shared__ float smem_lo_scale[kMCols];
    __shared__ float smem_mix[FuseLo ? 8 : 1][32];

    const int warp     = threadIdx.x >> 5;
    const int group    = FuseLo ? warp >> 2 : 0;
    const int tid      = threadIdx.x & 127;
    const int stream_c = tid >> 5;                      // 0..3 (1 warp per Hyper-Connection stream!)
    const int lane     = tid & 31;
    const int g        = lane >> 2;                     // 0..7
    const int c        = lane & 3;                      // 0..3

    const int d_base = (static_cast<int>(blockIdx.x) * Groups + group) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * kMCols;

    const int r0 = stream_c * kHiddenSize + d_base + g;
    const int r1 = r0 + 8;
    const auto* weights = up_codes + (r0 - g) * kHcLowRank;
    const uint16_t* s0 = up_scales + static_cast<size_t>(r0) * srow;
    const uint16_t* s1 = up_scales + static_cast<size_t>(r1) * srow;
    auto* strip = smem.tile.codes + (StageCodes ? warp : 0);
    if constexpr (!Cached) {
        if (c == 0) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(s0));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(s1));
        }
    }
    if constexpr (FuseLo) {
        static_assert(StageCodes && !Cached && ReusePacked && MTile <= 2);
        // Eight warps share the split-K reduction across two 16-channel
        // groups. Issue the weight loads before waiting for down.
        strip->template stage<kHcLowRank>(weights, lane);
        cp_async_commit();
        pdl_wait();
        #pragma unroll 1
        for (int mc = warp; mc < kMCols; mc += 8) {
            const int m = m_base + mc;
            uint4 value{};
            if (m < M) {
                const auto v = hc_reduce_lo(split + (m * 32 + lane) * 8, M);
                value = hc_encode_lo(v, smem_lo_scale + mc);
            } else if (!lane) {
                smem_lo_scale[mc] = 0.0f;
            }
            *reinterpret_cast<uint4*>(&smem.tile.lo_f16x2[mc][(lane * 4) ^ ((mc & 3) * 8)]) = value;
        }
        if (!blockIdx.x && out_inj && threadIdx.x < M * kHcCount)
            out_inj[threadIdx.x] = hc_inject_sum(stats, threadIdx.x);
        cp_async_wait<0>();
    } else if constexpr (StageCodes) {
        strip->template stage<kHcLowRank>(weights, lane);
        pdl_wait();
        #pragma unroll
        for (int mc = stream_c; mc < kMCols; mc += 4) {
            const int m = min(m_base + mc, M - 1);
            cp_async16_cg(&smem.tile.lo_f16x2[mc][(lane * 4) ^ ((mc & 3) * 8)], lo_f16 + m * 32 + lane);
        }
        cp_async_commit();
        if (tid < kMCols) smem_lo_scale[tid] = m_base + tid < M ? lo_scale[m_base + tid] : 0.0f;
        cp_async_wait<0>();
    } else {
        pdl_wait();
        #pragma unroll
        for (int mc = stream_c; mc < kMCols; mc += 4) {
            const int m = m_base + mc;
            const uint4 value = m < M ? lo_f16[m * 32 + lane] : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.tile.lo_f16x2[mc][lane * 4]) = value;
        }
        if (tid < kMCols) smem_lo_scale[tid] = m_base + tid < M ? lo_scale[m_base + tid] : 0.0f;
    }
    __syncthreads();

    float acc[MTile][4];
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) { // 8 blocks of 32 = 256 cols
        const uint16_t sc0 = s0[kb];
        const uint16_t sc1 = s1[kb];

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) { // 2 k16 steps per block-32
            const int k_off = kb * 32 + sub * 16 + 4 * c;
            uint4 a;
            if constexpr (Cached) {
                const int tile = (r0 / 16) * (kHcLowRank / 16) + (k_off) / 16;
                a = reinterpret_cast<const uint4*>(up_codes)[tile * 32 + lane];
            } else {
                const uint32_t q4_0 = StageCodes ? strip->get(g, k_off)
                    : *reinterpret_cast<const uint32_t*>(weights + g * kHcLowRank + k_off);
                const uint32_t q4_1 = StageCodes ? strip->get(g + 8, k_off)
                    : *reinterpret_cast<const uint32_t*>(weights + (g + 8) * kHcLowRank + k_off);
                const uint2 row0 = hc_unpack4(q4_0, sc0);
                const uint2 row1 = hc_unpack4(q4_1, sc1);
                a = make_uint4(row0.x, row1.x, row0.y, row1.y);
            }
            const int kp = (kb * 16 + sub * 8 + 2 * c) ^ (StageCodes ? (g & 3) * 8 : 0);
            #pragma unroll
            for (int mt = 0; mt < MTile; ++mt) {
                const int col_g = 8 * mt + g;
                const uint32_t b0 = smem.tile.lo_f16x2[col_g][kp];
                const uint32_t b1 = smem.tile.lo_f16x2[col_g][kp + 1];
                mma_f16_m16n8k16(acc[mt], a.x, a.y, a.z, a.w, b0, b1);
            }
        }
    }

    pdl_launch_dependents();
    // Load lo scales before overwriting union smem!
    float sc_m0[MTile], sc_m1[MTile];
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        sc_m0[mt] = smem_lo_scale[8 * mt + 2 * c];
        sc_m1[mt] = smem_lo_scale[8 * mt + 2 * c + 1];
    }
    __syncthreads();

    // The low bit of the token selects a float in the pair. XOR the
    // channel with the pair index so the MMA fragments store float2 pairs
    // and the final 16 contiguous channels read from distinct banks.
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        auto* out = smem.gate[warp][mt][c];
        out[g ^ (c << 2)] = make_float2(fast_sigmoid(acc[mt][0] * sc_m0[mt]),
                                        fast_sigmoid(acc[mt][1] * sc_m1[mt]));
        out[(g + 8) ^ (c << 2)] = make_float2(fast_sigmoid(acc[mt][2] * sc_m0[mt]),
                                              fast_sigmoid(acc[mt][3] * sc_m1[mt]));
    }
    __syncthreads();
    const int tap_stride = df2_tap_stride > 0 ? df2_tap_stride : kHiddenSize;
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        const int mc_in8 = tid >> 4;
        const int mc = mt * 8 + mc_in8;
        const int m = m_base + mc;
        const int d = d_base + (tid & 15);
        const int pair = (tid >> 5);
        float out_v = 0.0f;
        if (m < M) {
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = d + i * kHiddenSize;
                const int j = m * kHcDim + r;
                // Packed X has one scale per token. The other paths keep
                // either four inverse RMS values or the normalized FP32 row.
                const float x = ReusePacked ? fp16_bits_to_f32(packed_xn[j]) * xn[m] :
                    residual ? (residual[j] * xn[m * kHcCount + i]) * norm[r] : xn[j];
                const float2 f = smem.gate[4 * group + i][mt][pair][(tid & 15) ^ (pair << 2)];
                const float term = __fmul_rn(x, (mc & 1) ? f.y : f.x);
                sum = (i == 0) ? term : sum + term;
            }
            out_v = 0.25f * sum;
            out_mixed[m * kHiddenSize + d] = out_v;
            if (df2_tap_out) df2_tap_out[static_cast<size_t>(m) * tap_stride + d] = out_v;
        }
        if constexpr (FuseLo) {
            if (out_q8) {
                smem_mix[mc_in8][group * 16 + (tid & 15)] = out_v;
                __syncthreads();
                const int qm = m_base + mt * 8 + warp; // 8 warps = 8 tokens!
                if (qm < M) {
                    const float qv = smem_mix[warp][lane];
                    float amax = fabsf(qv);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    const float qd = amax * (1.0f / 127.0f);
                    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    const int qi = max(-127, min(127, __float2int_rn(qv * inv_d)));
                    const uint32_t qb = static_cast<uint32_t>(qi & 0xFF);
                    const uint32_t p4 = qb
                        | (__shfl_down_sync(0xffffffffu, qb, 1) << 8)
                        | (__shfl_down_sync(0xffffffffu, qb, 2) << 16)
                        | (__shfl_down_sync(0xffffffffu, qb, 3) << 24);
                    SfQ8_1* dst = out_q8 + static_cast<size_t>(qm) * (kHiddenSize >> 5) + blockIdx.x;
                    if ((lane & 3) == 0) dst->qs[lane >> 2] = p4;
                    int s16 = qi;
                    s16 += __shfl_xor_sync(0xffffffffu, s16, 1, 16);
                    s16 += __shfl_xor_sync(0xffffffffu, s16, 2, 16);
                    s16 += __shfl_xor_sync(0xffffffffu, s16, 4, 16);
                    s16 += __shfl_xor_sync(0xffffffffu, s16, 8, 16);
                    const int s_other = __shfl_xor_sync(0xffffffffu, s16, 16, 32);
                    if (lane == 0) {
                        dst->d        = qd;
                        dst->sum_lo16 = s16;
                        dst->sum_hi16 = s_other;
                        dst->sum_all  = qd * static_cast<float>(s16 + s_other);
                    }
                }
                if constexpr (MTile > 1) {
                    if (mt + 1 < MTile) __syncthreads();
                }
            }
        }
    }
}

template<int MTile, bool StageCodes = (MTile < 4), bool Cached = false, bool ReusePacked = false>
__global__ __launch_bounds__(128)
void hc_fused_up_mix_hc8_tc_kernel(const int8_t* __restrict__ up_codes,
                                   const uint16_t* __restrict__ up_scales,
                                   int srow,
                                   const uint4* __restrict__ lo_f16,
                                   const float* __restrict__ lo_scale,
                                   const float* __restrict__ xn,
                                   const float* __restrict__ residual,
                                   const float* __restrict__ norm,
                                   float* __restrict__ out_mixed,
                                   float* __restrict__ df2_tap_out,
                                   int df2_tap_stride,
                                   int M, const uint16_t* __restrict__ packed_xn) {
    hc_up_tile<MTile, StageCodes, Cached, ReusePacked, false>(
        up_codes, up_scales, srow, lo_f16, lo_scale, xn, residual, norm, out_mixed,
        df2_tap_out, df2_tap_stride, M, packed_xn, nullptr, nullptr, nullptr);
}

template<int MTile>
__global__ __launch_bounds__(256, 2)
void hc_up_from_split_kernel(const int8_t* up_codes, const uint16_t* up_scales, int srow,
                             const float* split, const float* scales, float* out_mixed,
                             float* tap, int tap_stride, int M, const uint16_t* packed_xn,
                             const HcNarrowRow* stats, float* out_inj, SfQ8_1* out_q8) {
    hc_up_tile<MTile, true, false, true, true>(
        up_codes, up_scales, srow, nullptr, nullptr, scales, nullptr, nullptr, out_mixed,
        tap, tap_stride, M, packed_xn, split, stats, out_inj, out_q8);
}

template<bool ReusePacked>
static auto hc_up_kernel(int tile, bool cached, int rows) {
    if (tile == 8) return hc_fused_up_mix_hc8_tc_kernel<1, true, false, ReusePacked>;
    if (tile == 16) return cached ? hc_fused_up_mix_hc8_tc_kernel<2, false, true, ReusePacked>
                                  : hc_fused_up_mix_hc8_tc_kernel<2, true, false, ReusePacked>;
    if constexpr (!ReusePacked) {
        if (tile == 48) return cached ? hc_fused_up_mix_hc8_tc_kernel<6, false, true>
                                      : hc_fused_up_mix_hc8_tc_kernel<6, false>;
    }
    if (cached) return hc_fused_up_mix_hc8_tc_kernel<4, false, true, ReusePacked>;
    return rows <= 32 ? hc_fused_up_mix_hc8_tc_kernel<4, true, false, ReusePacked>
                      : hc_fused_up_mix_hc8_tc_kernel<4, false, false, ReusePacked>;
}

// Full-exponent HC8. The MMA's K columns are permuted identically in
// both operands so each lane reads a contiguous pair from each row.
__device__ __forceinline__ uint32_t hc_tf32(float x) {
    uint32_t bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(x));
    return bits;
}

template<bool Up>
__global__ __launch_bounds__(128)
void hc8_tf32_kernel(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales, int srow,
                     const float* __restrict__ x, float* __restrict__ out, int M,
                     const float* __restrict__ xn, float* __restrict__ tap, int tap_stride) {
    constexpr int K = Up ? kHcLowRank : kHcDim;
    constexpr int Tokens = 32;
    __shared__ union {
        alignas(128) float input[2][Tokens][32];
        float gate[kHcCount][Tokens][16];
    } smem;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = blockIdx.y * Tokens;
    const int r = (Up ? warp * kHiddenSize + blockIdx.x * 16
                      : (blockIdx.x * 4 + warp) * 16) + g;
    auto stage = [&](int b) {
        #pragma unroll
        for (int i = tid; i < Tokens * 8; i += 128) {
            const int m = i / 8;
            const int k = (i & 7) * 4;
            cp_async16_cg(&smem.input[b & 1][m][k ^ ((m & 3) * 8)],
                          x + min(m0 + m, M - 1) * K + b * 32 + k);
        }
        cp_async_commit();
    };
    float acc[Tokens / 8][4] = {};
    stage(0);
    for (int b = 0; b < K / 32; ++b) {
        const float s0 = fp16_bits_to_f32(scales[r * srow + b]);
        const float s1 = fp16_bits_to_f32(scales[(r + 8) * srow + b]);
        cp_async_wait<0>();
        __syncthreads();
        if (b + 1 < K / 32) stage(b + 1);
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int k = sub * 8 + 2 * t;
            const auto* w = codes + r * K + b * 32 + k;
            const char2 lo = *reinterpret_cast<const char2*>(w);
            const char2 hi = *reinterpret_cast<const char2*>(w + 8 * K);
            const uint32_t a0 = hc_tf32(s0 * lo.x), a1 = hc_tf32(s1 * hi.x);
            const uint32_t a2 = hc_tf32(s0 * lo.y), a3 = hc_tf32(s1 * hi.y);
            #pragma unroll
            for (int j = 0; j < Tokens / 8; ++j) {
                const auto* p = &smem.input[b & 1][8 * j + g][k ^ ((g & 3) * 8)];
                const float2 v = *reinterpret_cast<const float2*>(p);
                auto& d = acc[j];
                asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(hc_tf32(v.x)), "r"(hc_tf32(v.y)));
            }
        }
    }
    if constexpr (Up) __syncthreads();
    #pragma unroll
    for (int j = 0; j < Tokens / 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int m = 8 * j + 2 * t + i;
            if constexpr (Up) {
                smem.gate[warp][m][g] = fast_sigmoid(acc[j][i]);
                smem.gate[warp][m][g + 8] = fast_sigmoid(acc[j][i + 2]);
            } else if (m0 + m < M) {
                const int off = (m0 + m) * kHcLowRank + r;
                out[off] = fast_silu(acc[j][i] * 0.25f);
                out[off + 8] = fast_silu(acc[j][i + 2] * 0.25f);
            }
        }
    }
    if constexpr (Up) {
        __syncthreads();
        const int d = blockIdx.x * 16 + (tid & 15);
        #pragma unroll
        for (int i = 0; i < Tokens; i += 8) {
            const int m = i + tid / 16;
            if (m0 + m < M) {
                float sum = 0;
                #pragma unroll
                for (int c = 0; c < kHcCount; ++c) {
                    sum += xn[(m0 + m) * kHcDim + c * kHiddenSize + d] * smem.gate[c][m][tid & 15];
                }
                out[(m0 + m) * kHiddenSize + d] = sum * 0.25f;
                if (tap) tap[static_cast<size_t>(m0 + m) * tap_stride + d] = sum * 0.25f;
            }
        }
    }
}

} // namespace

// ===========================================================================
// Public Entry Points
// ===========================================================================
void launch_embedding_gather(const LinearWeight& token_embd, const int32_t* d_token_ids, int M,
                             float* d_out_emb, float* d_out_R, cudaStream_t stream) {
    if (M <= 0 || !token_embd.data || !d_token_ids || (!d_out_emb && !d_out_R)) return;
    launch_pdl(M, 256, stream, embedding_gather_kernel,
        static_cast<const uint8_t*>(token_embd.data), token_embd.dtype,
        token_embd.rows, token_embd.cols, d_token_ids, M, d_out_emb, d_out_R);
}

bool use_bf16_hc_prefill(const ModelWeights& weights, const GemmWeightCache* cache) {
    static const bool disabled = std::getenv("SF_DISABLE_HC_BF16") || std::getenv("SF_HC_TF32");
    if (!cache || disabled) return false;
    for (int l = kPleLayer; l < kNumLayers; ++l) {
        const auto& layer = weights.layers[l];
        for (const auto* hc : {&layer.hc_attn, &layer.hc_ffn}) {
            if (!hc->has_inject || !hc->inj_bf16.data ||
                !cache->find_projection(hc->down_hc8) || !cache->find_projection(hc->up_hc8)) return false;
        }
    }
    return true;
}

bool launch_hc_read(const HcWeights& hc, float* d_R_inout,
                    const float* d_prev_block_out, const float* d_prev_inject,
                    float* d_out_mixed, float* d_out_inject,
                    int M, void* workspace, cudaStream_t stream,
                    float* d_df2_tap_out, int df2_tap_stride, int reference_rows,
                    const GemmWeightCache* cache, HcPrefillResidual compact, bool emit_q8) {
    using namespace gemm_internal;
    if (M <= 0 || !d_R_inout || !d_out_mixed || !workspace) return false;
    bool q8_emitted = false;

    const GemmWorkspaceView ws = make_workspace_view(workspace);
    const bool use_hc8_down = (hc.down_hc8.data != nullptr && hc.down_hc8.hc8_scale != nullptr);
    const bool use_hc8_up   = (hc.up_hc8.data   != nullptr && hc.up_hc8.hc8_scale   != nullptr);
    // Note: inj is tiny [4, 8192]; prefer lossless BF16 when available (matches Basalt's lossless BF16 inject!), else HC8
    const bool use_bf16_inj = (hc.inj_bf16.data != nullptr);
    // Opt in for models requiring the full FP32 exponent range. Use
    // the same rounding at every decode width, including the root.
    const auto hc_opt = [](const char* key) {
        if (const char* v = std::getenv(key)) return *v == '1';
#ifdef SF_DIRECT
        return true;
#else
        return false;
#endif
    };
    static const bool fuse_norm = hc_opt("SF_HC_FUSE_NORM");
    static const bool fuse_lo = hc_opt("SF_HC_FUSE_LO");
    static const bool tf32 = [] {
        const char* value = std::getenv("SF_HC_TF32");
        return value && value[0] == '1' && !value[1];
    }();

    const int eff_tap_stride = (df2_tap_stride > 0) ? df2_tap_stride : kHiddenSize;

    for (int m0 = 0; m0 < M; m0 += kWorkspaceChunkM) {
        const int cur_m = (M - m0 < kWorkspaceChunkM) ? (M - m0) : kWorkspaceChunkM;

        float* r_chunk       = d_R_inout + static_cast<size_t>(m0) * kHcDim;
        const float* bo_chk  = d_prev_block_out ? (d_prev_block_out + static_cast<size_t>(m0) * kHiddenSize) : nullptr;
        const float* inj_chk = d_prev_inject    ? (d_prev_inject    + static_cast<size_t>(m0) * kHcCount)    : nullptr;
        float* mix_chunk     = d_out_mixed + static_cast<size_t>(m0) * kHiddenSize;
        float* out_inj_chk   = (hc.has_inject && d_out_inject) ? (d_out_inject + static_cast<size_t>(m0) * kHcCount) : nullptr;
        float* tap_chunk     = d_df2_tap_out ? (d_df2_tap_out + static_cast<size_t>(m0) * eff_tap_stride) : nullptr;

        // Preserve the reduction order of a single request when multiple
        // compatible prompt slices share one projection. Split-K has eight
        // partial rows per input, bounded by the workspace capacity.
        const int shape = reference_rows > 0 ? reference_rows : cur_m;
        const bool scalar_hc8 = shape == 1 && use_hc8_down && use_hc8_up;
        const bool use_tf32 = tf32 && use_hc8_down && use_hc8_up && shape >= 6;
        const bool use_tc_down     = !use_tf32 && use_hc8_down && shape >= 6;
        const bool use_tc_up       = !use_tf32 && use_hc8_up && shape >= 6;
        const bool use_splitk_down = use_tc_down && shape <= 128 && cur_m <= kWorkspaceChunkM / 8;
        const bool reuse_packed = use_tc_down && use_tc_up && shape < 48;
        const bool narrow_inj = reuse_packed && use_bf16_inj && out_inj_chk;
        const bool narrow = reuse_packed && use_splitk_down && cur_m <= 16 &&
                            (!out_inj_chk || use_bf16_inj);
        auto* stats = reinterpret_cast<HcNarrowRow*>(ws.f16_act + cur_m * (kHcDim + kHcLowRank));
        uint32_t* d_xn_f16         = reinterpret_cast<uint32_t*>(ws.f16_act);
        const bool save_rms_only = shape >= 512 && use_tc_down && use_tc_up &&
            (use_bf16_inj || !out_inj_chk || !hc.inj_hc8.data);
        const bool narrow_fused_up = narrow && fuse_lo;
        const auto* down_cache = cache && cur_m >= 16 && !narrow_fused_up && use_tc_down ? cache->find_projection(hc.down_hc8) : nullptr;
        const auto* up_cache = cache && cur_m >= 16 && !narrow_fused_up && use_tc_up ? cache->find_projection(hc.up_hc8) : nullptr;
        const auto* down_w = down_cache ? reinterpret_cast<const int8_t*>(down_cache->fragments)
                                        : static_cast<const int8_t*>(hc.down_hc8.data);
        const auto* up_w = up_cache ? reinterpret_cast<const int8_t*>(up_cache->fragments)
                                    : static_cast<const int8_t*>(hc.up_hc8.data);
        if (!reuse_packed && compact.data && down_cache && up_cache && use_bf16_inj && out_inj_chk) {
            // Keep the normalized activation until the up mix. Packing lo in
            // the unused tail avoids rereading and renormalizing the residual.
            static_assert(kHcDim + kHcLowRank <= kMaxQ8Cols);
            auto sub = compact;
            sub.data += m0 * kHcDim;
            hc_bf16_read_kernel<<<cur_m, 1024, 0, stream>>>(
                r_chunk, sub, bo_chk, inj_chk, hc.norm_f32,
                static_cast<const uint16_t*>(hc.inj_bf16.data), out_inj_chk,
                reinterpret_cast<uint4*>(d_xn_f16), ws.f16_row_scale);
            // For long chunks use 128 channels per CTA to share the
            // input load across eight warps. Small chunks need more CTAs.
            if (cur_m >= 1536) {
                hc8_down_tc_hmma_kernel<48, true, 8>
                    <<<dim3(kHcLowRank / 128, (cur_m + 47) / 48), 256, 0, stream>>>(
                        down_w, hc.down_hc8.hc8_scale, hc.down_hc8.srow,
                        d_xn_f16, ws.f16_row_scale, ws.hc_lo, cur_m);
            } else {
                hc8_down_tc_hmma_kernel<32, true>
                    <<<dim3(kHcLowRank / 64, (cur_m + 31) / 32), 128, 0, stream>>>(
                        down_w, hc.down_hc8.hc8_scale, hc.down_hc8.srow,
                        d_xn_f16, ws.f16_row_scale, ws.hc_lo, cur_m);
            }
            auto* lo = reinterpret_cast<uint4*>(ws.f16_act + cur_m * kHcDim);
            auto* scales = ws.f16_row_scale + cur_m;
            hc_pack_lo_kernel<false><<<cur_m, 32, 0, stream>>>(ws.hc_lo, cur_m, lo, scales);
            hc_fused_up_mix_hc8_tc_kernel<5, false, true, true>
                <<<dim3(kHiddenSize / 16, (cur_m + 39) / 40), 128, 0, stream>>>(
                    up_w, hc.up_hc8.hc8_scale, hc.up_hc8.srow, lo, scales, ws.f16_row_scale,
                    nullptr, nullptr, mix_chunk, tap_chunk, eff_tap_stride, cur_m, ws.f16_act);
            continue;
        }
        const bool overlap = !down_cache && save_rms_only && cur_m == kWorkspaceChunkM &&
            use_bf16_inj && out_inj_chk && bo_chk && inj_chk;

        // The short and wide projections have different injection dot
        // orders. Select using the request shape even in a packed batch.
        if (overlap) {
            // Each launch writes one region and projects the previous region.
            // The stream orders their handoff without any device-side polling.
            const auto* inj = static_cast<const uint16_t*>(hc.inj_bf16.data);
            launch_pdl(kHcWaveRows, 256, stream, hc_fused_write_norm_inj_f16_kernel,
                r_chunk, bo_chk, inj_chk, hc.norm_f32, ws.hc_xn, true,
                d_xn_f16, ws.f16_row_scale, true, inj, out_inj_chk, kHcWaveRows);
            int previous = 0;
            for (int start = kHcWaveRows; ; ) {
                const int rows = min(cur_m - start, kHcWaveRows);
                const int tiles = (start - previous + kHcDownRows - 1) / kHcDownRows;
                const int down_blocks = 2 * tiles;
                hc8_prefill_kernel<<<rows + down_blocks, 256, 0, stream>>>(
                    r_chunk, bo_chk, inj_chk, hc.norm_f32, ws.hc_xn, d_xn_f16,
                    ws.f16_row_scale, inj, out_inj_chk,
                    static_cast<const int8_t*>(hc.down_hc8.data), hc.down_hc8.hc8_scale,
                    hc.down_hc8.srow, ws.hc_lo, start, previous, down_blocks);
                if (!rows) break;
                previous = start;
                start += rows;
            }
        } else if (narrow && fuse_norm) {
            launch_pdl(cur_m + (kHcLines + 1023) / 1024, 1024, stream, hc_narrow_fused_kernel,
                r_chunk, bo_chk, inj_chk, hc.norm_f32, stats, reinterpret_cast<uint4*>(d_xn_f16),
                ws.f16_row_scale, narrow_inj ? static_cast<const uint16_t*>(hc.inj_bf16.data) : nullptr,
                down_w, cur_m);
        } else if (shape < 48 && use_tc_down) {
            // A BF16 up projection or a separate HC8 injection still needs X in FP32.
            const bool need_xn = !reuse_packed || (out_inj_chk && !use_bf16_inj && hc.inj_hc8.data);
            launch_pdl(dim3(kHcCount, cur_m), 256, stream, hc_narrow_write_norm_kernel,
                r_chunk, bo_chk, inj_chk, hc.norm_f32, stats, need_xn ? ws.hc_xn : nullptr);
            const int blocks = 4 * cur_m + (cur_m <= 32 ? kHcReadAheadBlocks : 0);
            launch_pdl(blocks, 256, stream, hc_narrow_pack_inject_kernel,
                r_chunk, hc.norm_f32, stats, reinterpret_cast<uint2*>(d_xn_f16), ws.f16_row_scale,
                narrow_inj ? static_cast<const uint16_t*>(hc.inj_bf16.data) : nullptr, down_w, cur_m);
            if (!reuse_packed && out_inj_chk && use_bf16_inj)
                launch_bf16_linear(hc.inj_bf16, ws.hc_xn, out_inj_chk, cur_m, stream, shape);
        } else if (shape >= 48 || use_tf32) {
            const uint16_t* fused_inj_bf16 = (out_inj_chk && use_bf16_inj)
                ? static_cast<const uint16_t*>(hc.inj_bf16.data) : nullptr;
            launch_pdl(cur_m, 256, stream, hc_fused_write_norm_inj_f16_kernel,
                r_chunk, bo_chk, inj_chk, hc.norm_f32, ws.hc_xn, save_rms_only,
                d_xn_f16, ws.f16_row_scale, use_tc_down,
                fused_inj_bf16, fused_inj_bf16 ? out_inj_chk : nullptr, cur_m);

        } else {
            dim3 norm_grid(kHcCount, cur_m);
            launch_pdl(norm_grid, 256, stream, hc_fused_write_norm_q8_kernel,
                r_chunk, bo_chk, inj_chk, hc.norm_f32, ws.hc_xn, nullptr, false, cur_m);

            if (out_inj_chk && use_bf16_inj && !scalar_hc8) {
                launch_bf16_linear(hc.inj_bf16, ws.hc_xn, out_inj_chk, cur_m, stream, shape);
            }
        }
        if (out_inj_chk && !use_bf16_inj && hc.inj_hc8.data) {
            dim3 inj_grid(kHcCount, cur_m);
            hc8_f32act_down_or_inj_kernel<<<inj_grid, 256, 0, stream>>>(
                static_cast<const int8_t*>(hc.inj_hc8.data), hc.inj_hc8.hc8_scale, hc.inj_hc8.srow,
                ws.hc_xn, out_inj_chk, kHcCount, cur_m);
        }

        if (use_tf32) {
            const int tiles = (cur_m + 31) / 32;
            hc8_tf32_kernel<false><<<dim3(kHcLowRank / 64, tiles), 128, 0, stream>>>(
                static_cast<const int8_t*>(hc.down_hc8.data), hc.down_hc8.hc8_scale, hc.down_hc8.srow,
                ws.hc_xn, ws.hc_lo, cur_m, nullptr, nullptr, 0);
            hc8_tf32_kernel<true><<<dim3(kHiddenSize / 16, tiles), 128, 0, stream>>>(
                static_cast<const int8_t*>(hc.up_hc8.data), hc.up_hc8.hc8_scale, hc.up_hc8.srow,
                ws.hc_lo, mix_chunk, cur_m, ws.hc_xn, tap_chunk, eff_tap_stride);
            continue;
        }

        // Steps 3 & 4: Down projection [cur_m, 256] = xn [cur_m, 8192] @ W_down^T + deterministic silu(lo / 4.0f)
        if (use_splitk_down) {
            if (cur_m <= 8) {
                dim3 down_grid(kHcLowRank / 16, 1, 8); // 128 CTAs across 48 SMs!
                const auto down = narrow_fused_up ? hc8_down_tc_splitk8_kernel<1, true, false, true>
                                                  : hc8_down_tc_splitk8_kernel<1, true>;
                launch_pdl(down_grid, 128, stream, down,
                    static_cast<const int8_t*>(hc.down_hc8.data), hc.down_hc8.hc8_scale, hc.down_hc8.srow,
                    d_xn_f16, ws.f16_row_scale, ws.hc_lo, cur_m,
                    static_cast<const int8_t*>(hc.up_hc8.data));
            } else {
                dim3 down_grid(kHcLowRank / 16, (cur_m + 15) / 16, 8); // 128..1024 CTAs across 48 SMs!
                const auto down = down_cache ? hc8_down_tc_splitk8_kernel<2, false, true>
                                : narrow_fused_up ? hc8_down_tc_splitk8_kernel<2, false, false, true>
                                : cur_m <= 32 ? hc8_down_tc_splitk8_kernel<2, true>
                                              : hc8_down_tc_splitk8_kernel<2, false>;
                launch_pdl(down_grid, 128, stream, down,
                    down_w, hc.down_hc8.hc8_scale, hc.down_hc8.srow,
                    d_xn_f16, ws.f16_row_scale, ws.hc_lo, cur_m,
                    static_cast<const int8_t*>(hc.up_hc8.data));
            }
        } else if (use_tc_down) {
            if (!overlap) {
                dim3 down_grid(kHcLowRank / 64, (cur_m + 63) / 64);
                const auto down = down_cache ? hc8_down_tc_hmma_kernel<64, true>
                                             : hc8_down_tc_hmma_kernel<64>;
                launch_pdl(down_grid, 128, stream, down,
                    down_w, hc.down_hc8.hc8_scale, hc.down_hc8.srow,
                    d_xn_f16, ws.f16_row_scale, ws.hc_lo, cur_m);
            }
        } else if (scalar_hc8) {
            const bool paired = cur_m >= 16 && cur_m <= 32;
            dim3 down_grid(paired ? kHcLowRank / 8 : kHcLowRank / 4,
                           paired ? (cur_m + 3) / 4 : (cur_m + 1) / 2);
            const auto kernel = paired ? hc_down_f32_kernel<4, 2> : hc_down_f32_kernel<2>;
            launch_pdl(down_grid, 128, stream, kernel,
                static_cast<const int8_t*>(hc.down_hc8.data), hc.down_hc8.hc8_scale, hc.down_hc8.srow,
                ws.hc_xn, ws.hc_lo, cur_m, static_cast<const uint16_t*>(hc.inj_bf16.data), out_inj_chk);
        } else {
            if (use_hc8_down) {
                dim3 down_grid(kHcLowRank / 4, (cur_m + 1) / 2);
                hc8_f32act_down_or_inj_kernel<<<down_grid, 128, 0, stream>>>(
                    static_cast<const int8_t*>(hc.down_hc8.data), hc.down_hc8.hc8_scale, hc.down_hc8.srow,
                    ws.hc_xn, ws.hc_lo, kHcLowRank, cur_m);
            } else {
                launch_linear(hc.down_bf16, ws.hc_xn, ws.hc_lo, cur_m, nullptr, workspace, stream);
            }
            launch_pdl(cur_m, 64, stream, hc_silu_div4_kernel, ws.hc_lo, cur_m);
        }

        // Step 5: Fused Up projection + Sigmoid + 4-Stream Gated Average -> mixed[cur_m, 2048] (+ optional DFlash2 tap + SfQ8_1!)
        if (narrow && fuse_lo) {
            const auto up = cur_m <= 8 ? hc_up_from_split_kernel<1> : hc_up_from_split_kernel<2>;
            const bool do_q8 = emit_q8 && M <= kWorkspaceChunkM;
            launch_pdl(kHiddenSize / 32, 256, stream, up,
                up_w, hc.up_hc8.hc8_scale, hc.up_hc8.srow, ws.hc_lo, ws.f16_row_scale,
                mix_chunk, tap_chunk, eff_tap_stride, cur_m, ws.f16_act,
                stats, narrow_inj ? out_inj_chk : nullptr, do_q8 ? ws.q8_act : nullptr);
            if (do_q8) q8_emitted = true;
            continue;
        }
        auto* packed = reinterpret_cast<uint4*>(ws.f16_act + (reuse_packed ? cur_m * kHcDim : 0));
        auto* lo_scale = ws.f16_row_scale + (reuse_packed ? cur_m : 0);
        if (use_splitk_down || use_tc_up) {
            const auto* prefetch = use_splitk_down && cur_m <= 8 && use_tc_up
                ? static_cast<const int8_t*>(hc.up_hc8.data) : nullptr;
            const int blocks = cur_m + (prefetch ? kHcPackPrefetchBlocks : 0)
                             + (narrow_inj ? (cur_m * kHcCount + 31) / 32 : 0);
            const auto pack = use_splitk_down ? hc_pack_lo_kernel<true> : hc_pack_lo_kernel<false>;
            launch_pdl(blocks, 32, stream, pack, ws.hc_lo, cur_m, use_tc_up ? packed : nullptr,
                lo_scale, prefetch, stats, narrow_inj ? out_inj_chk : nullptr);
        }
        if (use_tc_up) {
            const bool wide = save_rms_only && cur_m == kWorkspaceChunkM;
            const int tile = cur_m <= 8 ? 8 : cur_m <= 16 ? 16 : wide ? 48 : 32;
            const dim3 grid(kHiddenSize / 16, (cur_m + tile - 1) / tile);
            const auto up = reuse_packed ? hc_up_kernel<true>(tile, up_cache, cur_m)
                                         : hc_up_kernel<false>(tile, up_cache, cur_m);
            launch_pdl(grid, 128, stream, up,
                up_w, hc.up_hc8.hc8_scale, hc.up_hc8.srow, packed, lo_scale,
                reuse_packed ? ws.f16_row_scale : ws.hc_xn, save_rms_only ? r_chunk : nullptr,
                hc.norm_f32, mix_chunk, tap_chunk, eff_tap_stride, cur_m, reuse_packed ? ws.f16_act : nullptr);
        } else if (scalar_hc8) {
            const bool wide = cur_m >= 16 && cur_m <= 32;
            dim3 up_grid(kHiddenSize / 4, wide ? (cur_m + 7) / 8 : (cur_m + 3) / 4);
            const auto kernel = wide ? hc_up_f32_kernel<8> : hc_up_f32_kernel<4>;
            launch_pdl(up_grid, 128, stream, kernel,
                static_cast<const int8_t*>(hc.up_hc8.data), hc.up_hc8.hc8_scale, hc.up_hc8.srow,
                ws.hc_lo, ws.hc_xn, mix_chunk, tap_chunk, eff_tap_stride, cur_m);
        } else if (use_hc8_up) {
            dim3 up_grid(kHiddenSize / 4, (cur_m + 1) / 2);
            hc_fused_up_mix_hc8_f32act_kernel<<<up_grid, 128, 0, stream>>>(
                static_cast<const int8_t*>(hc.up_hc8.data), hc.up_hc8.hc8_scale, hc.up_hc8.srow,
                ws.hc_lo, ws.hc_xn, mix_chunk, tap_chunk, eff_tap_stride, cur_m);
        } else {
            dim3 up_grid(kHiddenSize / 4, cur_m);
            launch_pdl(up_grid, 128, stream, hc_fused_up_mix_bf16_kernel,
                static_cast<const uint16_t*>(hc.up_bf16.data), ws.hc_lo, ws.hc_xn,
                mix_chunk, tap_chunk, eff_tap_stride, cur_m);
        }
    }
    return q8_emitted;
}

void launch_hc_write(float* d_R_inout, const float* d_block_out, const float* d_inject,
                     int M, cudaStream_t stream) {
    if (M <= 0 || !d_R_inout || !d_block_out || !d_inject) return;
    const int total_vec4 = M * (kHiddenSize >> 2);
    launch_pdl((total_vec4 + 255) / 256, 256, stream, hc_write_kernel,
        d_R_inout, d_block_out, d_inject, M);
}

void launch_rms_norm_f32w(const float* d_x, const float* d_w_f32, float* d_y, int M, int cols, float eps, cudaStream_t stream) {
    if (M <= 0 || cols <= 0 || !d_x || !d_w_f32 || !d_y) return;
    const int threads = (cols <= 256) ? 64 : 256;
    launch_pdl(M, threads, stream, rms_norm_kernel<false>,
        d_x, d_w_f32, d_y, M, cols, eps);
}

void launch_rms_norm_bf16w(const float* d_x, const uint16_t* d_w_bf16, float* d_y, int M, int cols, float eps, cudaStream_t stream) {
    if (M <= 0 || cols <= 0 || !d_x || !d_w_bf16 || !d_y) return;
    const int threads = (cols <= 256) ? 64 : 256;
    launch_pdl(M, threads, stream, rms_norm_kernel<true>,
        d_x, d_w_bf16, d_y, M, cols, eps);
}

void launch_df_dyn_conv2(const float* d_x, const float* d_dyn_512, const uint16_t* d_base_bf16,
                         float* d_out_or_residual, int M, int seg_len, bool is_post_add, cudaStream_t stream) {
    if (M <= 0 || !d_x || !d_dyn_512 || !d_base_bf16 || !d_out_or_residual) return;
    const int total = M * kHiddenSize;
    launch_pdl((total + 255) / 256, 256, stream, df_dyn_conv2_kernel,
        d_x, d_dyn_512, d_base_bf16, d_out_or_residual, M, seg_len, is_post_add);
}

void launch_swiglu_f32(const float* d_gate, const float* d_up, float* d_out, int n_elems, cudaStream_t stream) {
    if (n_elems <= 0 || !d_gate || !d_up || !d_out) return;
    const int work = ((n_elems & 3) == 0) ? (n_elems >> 2) : n_elems;
    launch_pdl((work + 255) / 256, 256, stream, swiglu_f32_kernel,
        d_gate, d_up, d_out, n_elems);
}

} // namespace sf::kernels
