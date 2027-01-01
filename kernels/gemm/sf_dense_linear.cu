// kernels/gemm/sf_dense_linear.cu — Blackwell sm_121a Dense Linear Kernels (Q6_K, Q8_0, NVFP4_PLANES, BF16, HC8, F16, F32)

#include "sf_gemm_common.cuh"
#include "sf_pdl.cuh"
#include "sf_df_commit.cuh"
#include "sf_q6_prefill.cuh"
#include <cstdlib>
#include <type_traits>

namespace sf::kernels {

namespace gemm_internal {

// ===========================================================================
// 1. Dynamic Q8_1 Activation Quantization (FP32 [M, cols] -> SfQ8_1 [M, cols/32])
// ===========================================================================
__global__ void quantize_q8_1_kernel(const float* __restrict__ x,
                                     SfQ8_1* __restrict__ out_q8,
                                     int M, int cols) {
    pdl_wait();
    pdl_launch_dependents();
    const int num_kb = cols >> 5;
    const int total_blks = M * num_kb;
    const int sub_warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 3;
    const int sub_lane = static_cast<int>(threadIdx.x) & 7;
    const int stride = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 3;

    for (int idx = sub_warp_global; idx < total_blks; idx += stride) {
        const int m  = idx / num_kb;
        const int kb = idx - m * num_kb;
        quantize_block32_subwarp8(x + static_cast<size_t>(m) * cols, kb, sub_lane,
                                  out_q8 + static_cast<size_t>(m) * num_kb + kb);
    }
}

void launch_quantize_q8_1(const float* d_x, SfQ8_1* d_q8, int M, int cols, cudaStream_t stream) {
    if (M <= 0 || cols <= 0) return;
    const int num_kb = cols >> 5;
    const int total_blks = M * num_kb;
    constexpr int kThreads = 256; // 32 sub-warps of 8 threads
    const int blocks = min((total_blks + 31) / 32, kBlackwellSms * 16);
    launch_pdl(blocks, kThreads, stream, quantize_q8_1_kernel, d_x, d_q8, M, cols);
}

// ===========================================================================
// 2. Swizzled Q8_0 Blackwell sm_121a INT8 Tensor Core Kernel (m16n8k32)
// ===========================================================================
template <int MTile, int WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * 32)
void swizzled_q8_0_mma_kernel(const uint4* __restrict__ frags,
                              const uint32_t* __restrict__ scales,
                              const SfQ8_1* __restrict__ q8_act,
                              int q8_row_stride,
                              float* __restrict__ y,
                              int y_row_stride,
                              int rows, int cols, int M) {
    constexpr int kMCols   = 8 * MTile;
    constexpr int kStageKb = (64 / MTile >= 8) ? (64 / MTile) : 8; // Always ~18 KiB smem -> 1-shot K=2048 at MTile=1!

    pdl_wait();
    pdl_launch_dependents();
    __shared__ uint32_t smem_qs[kMCols][kStageKb][8];
    __shared__ float    smem_d[kMCols][kStageKb + 1];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const int num_rt = rows >> 4;
    const int num_kb = cols >> 5;

    // L2 cache band swizzling when gridDim.y > 1 so weight tiles stay hot in 24 MiB L2 across M-tiles!
    int cta_x = static_cast<int>(blockIdx.x);
    int cta_y = static_cast<int>(blockIdx.y);
    if (gridDim.y > 1) {
        constexpr int kBandX = 64;
        const int linear = cta_y * static_cast<int>(gridDim.x) + cta_x;
        const int band_id = linear / (kBandX * static_cast<int>(gridDim.y));
        const int rem     = linear % (kBandX * static_cast<int>(gridDim.y));
        const int band_w  = min(kBandX, static_cast<int>(gridDim.x) - band_id * kBandX);
        if (band_w > 0) {
            cta_y = rem / band_w;
            cta_x = band_id * kBandX + (rem % band_w);
        }
    }

    const int rt     = cta_x * WarpsPerBlock + warp;
    const int m_base = cta_y * kMCols;

    float acc[MTile][4];
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    for (int kb0 = 0; kb0 < num_kb; kb0 += kStageKb) {
        const int stage_len = min(kStageKb, num_kb - kb0);
        const int total_items = kMCols * stage_len;

        // Cooperative shared-memory stage load of Q8_1 activations
        for (int idx = tid; idx < total_items; idx += WarpsPerBlock * 32) {
            const int mc = idx / stage_len;
            const int kl = idx - mc * stage_len;
            const int m_abs = m_base + mc;
            if (m_abs < M) {
                const SfQ8_1& b = q8_act[static_cast<size_t>(m_abs) * q8_row_stride + kb0 + kl];
                const uint4 qlo = *reinterpret_cast<const uint4*>(&b.qs[0]);
                const uint4 qhi = *reinterpret_cast<const uint4*>(&b.qs[4]);
                smem_qs[mc][kl][0] = qlo.x;
                smem_qs[mc][kl][1] = qlo.y;
                smem_qs[mc][kl][2] = qlo.z;
                smem_qs[mc][kl][3] = qlo.w;
                smem_qs[mc][kl][4] = qhi.x;
                smem_qs[mc][kl][5] = qhi.y;
                smem_qs[mc][kl][6] = qhi.z;
                smem_qs[mc][kl][7] = qhi.w;
                smem_d[mc][kl]     = b.d;
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) smem_qs[mc][kl][w] = 0u;
                smem_d[mc][kl] = 0.0f;
            }
        }
        __syncthreads();

        if (rt < num_rt) {
            #pragma unroll 4
            for (int kl = 0; kl < stage_len; ++kl) {
                const size_t tile_blk = static_cast<size_t>(rt) * num_kb + (kb0 + kl);
                const uint4 a = ld_cs_v4(frags + tile_blk * 32 + lane);
                const uint32_t sc_pair = scales[tile_blk * 8 + g];
                const float dw0 = fp16_bits_to_f32(static_cast<uint16_t>(sc_pair & 0xFFFFu));
                const float dw1 = fp16_bits_to_f32(static_cast<uint16_t>(sc_pair >> 16));

                #pragma unroll
                for (int mt = 0; mt < MTile; ++mt) {
                    const int col_base = 8 * mt;
                    const uint32_t b0 = smem_qs[col_base + g][kl][t];
                    const uint32_t b1 = smem_qs[col_base + g][kl][4 + t];
                    const float dx0   = smem_d[col_base + 2 * t][kl];
                    const float dx1   = smem_d[col_base + 2 * t + 1][kl];

                    int32_t d_i32[4];
                    mma_s8_m16n8k32_zero(d_i32, a.x, a.y, a.z, a.w, b0, b1);

                    acc[mt][0] += static_cast<float>(d_i32[0]) * (dw0 * dx0);
                    acc[mt][1] += static_cast<float>(d_i32[1]) * (dw0 * dx1);
                    acc[mt][2] += static_cast<float>(d_i32[2]) * (dw1 * dx0);
                    acc[mt][3] += static_cast<float>(d_i32[3]) * (dw1 * dx1);
                }
            }
        }
        __syncthreads();
    }

    if (rt < num_rt) {
        const int r0 = rt * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int mt = 0; mt < MTile; ++mt) {
            const int m0 = m_base + 8 * mt + 2 * t;
            const int m1 = m0 + 1;
            if (m0 < M) {
                y[static_cast<size_t>(m0) * y_row_stride + r0] = acc[mt][0];
                y[static_cast<size_t>(m0) * y_row_stride + r1] = acc[mt][2];
            }
            if (m1 < M) {
                y[static_cast<size_t>(m1) * y_row_stride + r0] = acc[mt][1];
                y[static_cast<size_t>(m1) * y_row_stride + r1] = acc[mt][3];
            }
        }
    }
}

// Direct Zero-Copy Raw Q8_0 Kernel (used when cache == nullptr or arbitrary rows)
__global__ void direct_q8_0_gemm_kernel(const uint8_t* __restrict__ w_raw,
                                        const SfQ8_1* __restrict__ q8_act,
                                        int q8_row_stride,
                                        float* __restrict__ y,
                                        int y_row_stride,
                                        int rows, int cols, int M) {
    constexpr int kWarps = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int m0   = static_cast<int>(blockIdx.y) * 4;
    if (row >= rows) return;

    const int num_kb = cols >> 5;
    const BlockQ8_0* w_row = reinterpret_cast<const BlockQ8_0*>(
        w_raw + static_cast<size_t>(row) * num_kb * sizeof(BlockQ8_0));

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const int sub_blk = lane >> 3; // 0..3 (4 blocks per warp step!)
    const int sub_word = lane & 7; // 0..7 (8 words of 4 bytes per block!)

    for (int kb_base = 0; kb_base < num_kb; kb_base += 4) {
        const int kb = kb_base + sub_blk;
        if (kb < num_kb) {
            const BlockQ8_0& wb = w_row[kb];
            const float dw = fp16_bits_to_f32(wb.d);
            const uint8_t* qptr = reinterpret_cast<const uint8_t*>(wb.qs + 4 * sub_word);
            const int32_t qw = static_cast<int32_t>(
                static_cast<uint32_t>(qptr[0]) |
                (static_cast<uint32_t>(qptr[1]) << 8) |
                (static_cast<uint32_t>(qptr[2]) << 16) |
                (static_cast<uint32_t>(qptr[3]) << 24));

            if (m0 + 0 < M) {
                const SfQ8_1& xb = q8_act[static_cast<size_t>(m0 + 0) * q8_row_stride + kb];
                sum0 += (dw * xb.d) * static_cast<float>(__dp4a(qw, static_cast<int32_t>(xb.qs[sub_word]), 0));
            }
            if (m0 + 1 < M) {
                const SfQ8_1& xb = q8_act[static_cast<size_t>(m0 + 1) * q8_row_stride + kb];
                sum1 += (dw * xb.d) * static_cast<float>(__dp4a(qw, static_cast<int32_t>(xb.qs[sub_word]), 0));
            }
            if (m0 + 2 < M) {
                const SfQ8_1& xb = q8_act[static_cast<size_t>(m0 + 2) * q8_row_stride + kb];
                sum2 += (dw * xb.d) * static_cast<float>(__dp4a(qw, static_cast<int32_t>(xb.qs[sub_word]), 0));
            }
            if (m0 + 3 < M) {
                const SfQ8_1& xb = q8_act[static_cast<size_t>(m0 + 3) * q8_row_stride + kb];
                sum3 += (dw * xb.d) * static_cast<float>(__dp4a(qw, static_cast<int32_t>(xb.qs[sub_word]), 0));
            }
        }
    }

    sum0 = warp_reduce_sum(sum0);
    if (m0 + 1 < M) sum1 = warp_reduce_sum(sum1);
    if (m0 + 2 < M) sum2 = warp_reduce_sum(sum2);
    if (m0 + 3 < M) sum3 = warp_reduce_sum(sum3);

    if (lane == 0) {
        if (m0 + 0 < M) y[static_cast<size_t>(m0 + 0) * y_row_stride + row] = sum0;
        if (m0 + 1 < M) y[static_cast<size_t>(m0 + 1) * y_row_stride + row] = sum1;
        if (m0 + 2 < M) y[static_cast<size_t>(m0 + 2) * y_row_stride + row] = sum2;
        if (m0 + 3 < M) y[static_cast<size_t>(m0 + 3) * y_row_stride + row] = sum3;
    }
}

void launch_q8_0_with_prequant(const LinearWeight& W, const SwizzledQ8_0* swiz,
                               const SfQ8_1* d_q8, int q8_row_stride,
                               float* d_y, int y_row_stride, int M, cudaStream_t stream) {
    if (M <= 0 || W.rows <= 0 || W.cols <= 0) return;
    if (swiz && (W.rows % 16) == 0 && (W.cols % 32) == 0) {
        const int num_rt = W.rows >> 4;
        if (M <= 8) {
            constexpr int kWarps = 4;
            dim3 grid((num_rt + kWarps - 1) / kWarps, 1);
            launch_pdl(grid, kWarps * 32, stream, swizzled_q8_0_mma_kernel<1, kWarps>,
                swiz->frags, swiz->scales, d_q8, q8_row_stride, d_y, y_row_stride, W.rows, W.cols, M);
        } else if (M <= 16) {
            constexpr int kWarps = 4;
            dim3 grid((num_rt + kWarps - 1) / kWarps, 1);
            launch_pdl(grid, kWarps * 32, stream, swizzled_q8_0_mma_kernel<2, kWarps>,
                swiz->frags, swiz->scales, d_q8, q8_row_stride, d_y, y_row_stride, W.rows, W.cols, M);
        } else {
            constexpr int kWarps = 4;
            dim3 grid((num_rt + kWarps - 1) / kWarps, (M + 31) / 32);
            launch_pdl(grid, kWarps * 32, stream, swizzled_q8_0_mma_kernel<4, kWarps>,
                swiz->frags, swiz->scales, d_q8, q8_row_stride, d_y, y_row_stride, W.rows, W.cols, M);
        }
    } else {
        dim3 grid((W.rows + 3) / 4, (M + 3) / 4);
        direct_q8_0_gemm_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W.data), d_q8, q8_row_stride, d_y, y_row_stride, W.rows, W.cols, M);
    }
}

// Optional NVFP4 path for the shared-input GDN and QSA projections. Keep two
// independent block scales for the activation and its quantization residual.
struct DenseFp4Input {
    uint4 qs[32];
    uint2 scales[8];
};
static_assert(sizeof(DenseFp4Input) == 576);
static_assert(kMaxTreeNodes / 8 * 32 * sizeof(DenseFp4Input) <=
              kWorkspaceChunkM * kMaxQ8Cols * sizeof(uint16_t));

__global__ __launch_bounds__(128)
void dense_fp4_pack_two(const float* __restrict__ x, DenseFp4Input* __restrict__ tiles,
                        float* __restrict__ gain, int M) {
    pdl_wait();
    pdl_launch_dependents();
    const int m = blockIdx.x, t = threadIdx.x;
    const int row = m & 7, sub = t & 3;
    const int lane = row * 4 + 2 * (sub & 1) + (sub >> 1);
    auto& tile = tiles[(m >> 3) * 32 + (t >> 2)];
    if (m >= M) {
        tile.qs[lane] = make_uint4(0, 0, 0, 0);
        if (sub == 0) tile.scales[row] = make_uint2(0, 0);
        return;
    }
    float v[16], peak = 0;
    const float4* src = reinterpret_cast<const float4*>(x + m * kHiddenSize + 16 * t);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 p = src[i];
        v[i*4] = p.x; v[i*4+1] = p.y; v[i*4+2] = p.z; v[i*4+3] = p.w;
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
    }
    __shared__ float maxima[4];
    const float warp_peak = warp_reduce_max(peak);
    if ((t & 31) == 0) maxima[t >> 5] = warp_peak;
    __syncthreads();
    const float g = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])) / (6.0f * 448.0f);
    if (!t) gain[m] = g / kDenseFp4WeightScale;
    const float inv = g > 0 ? 1.0f / (6.0f * g) : 0.0f;
    uint32_t a[2], b[2];
    const uint32_t sa = __nv_cvt_float_to_fp8(peak * inv, __NV_SATFINITE, __NV_E4M3);
    const float da = ue4m3_to_f32(sa) * g;
    pack_e2m1_sub16(v, da > 0 ? 1.0f / da : 0.0f, a);
    const float residual_peak = subtract_e2m1_sub16(v, a, da);
    const uint32_t sb = __nv_cvt_float_to_fp8(residual_peak * inv, __NV_SATFINITE, __NV_E4M3);
    const float db = ue4m3_to_f32(sb) * g;
    pack_e2m1_sub16(v, db > 0 ? 1.0f / db : 0.0f, b);

    const bool hi = sub >= 2;
    const uint32_t a_peer = __shfl_xor_sync(0xffffffffu, hi ? a[0] : a[1], 2);
    const uint32_t b_peer = __shfl_xor_sync(0xffffffffu, hi ? b[0] : b[1], 2);
    tile.qs[lane] = hi ? make_uint4(a_peer, a[1], b_peer, b[1]) : make_uint4(a[0], a_peer, b[0], b_peer);
    auto collect = [&](uint32_t s) {
        s <<= 8 * sub;
        s |= __shfl_xor_sync(0xffffffffu, s, 1, 4);
        return s | __shfl_xor_sync(0xffffffffu, s, 2, 4);
    };
    const uint2 scales = make_uint2(collect(sa), collect(sb));
    if (sub == 0) tile.scales[row] = scales;
}

template<int MT>
__global__ __launch_bounds__(128)
void dense_fp4_mma_two(const uint4* __restrict__ fragments, const uint32_t* __restrict__ scales,
                       const DenseFp4Input* __restrict__ x, const float* __restrict__ gain,
                       float* y0, float* y1, float* y2, int n0, int n1, int n2, int M) {
    pdl_wait();
    pdl_launch_dependents();
    const int rt = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int first = blockIdx.y * MT;
    float acc[MT][4] = {};
    #pragma unroll 4
    for (int kb = 0; kb < 32; ++kb) {
        const int tile = rt * 32 + kb;
        const uint4 w = ld_cs_v4(fragments + tile * 32 + lane);
        const uint32_t a[4] = {w.x, w.y, w.z, w.w};
        const uint32_t sa = scales[tile * 16 + 2 * g + (t & 1)];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const auto& in = x[(first + mt) * 32 + kb];
            const uint4 b = in.qs[lane];
            const uint2 sb = in.scales[g];
            mma_nvfp4_m16n8k64_ue4m3(acc[mt], a, b.x, b.y, sa, sb.x);
            mma_nvfp4_m16n8k64_ue4m3(acc[mt], a, b.z, b.w, sa, sb.y);
        }
    }
    const int row = rt * 16 + g;
    const int col = row < n0 ? row : row < n0 + n1 ? row - n0 : row - n0 - n1;
    const int stride = row < n0 ? n0 : row < n0 + n1 ? n1 : n2;
    float* dst = row < n0 ? y0 : row < n0 + n1 ? y1 : y2;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int m = (first + mt) * 8 + t * 2 + i;
            if (m < M) {
                dst[m * stride + col] = acc[mt][i] * gain[m];
                dst[m * stride + col + 8] = acc[mt][i + 2] * gain[m];
            }
        }
    }
}

static bool launch_dense_fp4(const float* x, int M, const GemmWeightCache* cache, void* workspace,
                             cudaStream_t stream, const LinearWeight& w0, float* y0,
                             const LinearWeight& w1, float* y1,
                             const LinearWeight* w2 = nullptr, float* y2 = nullptr) {
    if (!cache || cache->dense_fp4_groups.empty() || M > kMaxTreeNodes || !workspace) return false;
    const auto it = cache->dense_fp4_groups.find(w0.data);
    if (it == cache->dense_fp4_groups.end()) return false;
    const auto& group = it->second;
    auto matches = [&](const LinearWeight& w, int i) {
        return w.dtype == TensorDType::Q6_K && w.data == group.source[i] &&
               w.rows == group.rows[i] && w.cols == kHiddenSize;
    };
    if (!matches(w0, 0) || !matches(w1, 1) || (w2 ? !matches(*w2, 2) : group.rows[2] != 0))
        return false;
    const auto ws = make_workspace_view(workspace);
    auto* tiles = reinterpret_cast<DenseFp4Input*>(ws.f16_act);
    const int mt = M <= 8 ? 1 : M <= 16 ? 2 : 4;
    const int batches = (M + 8 * mt - 1) / (8 * mt);
    launch_pdl(batches * 8 * mt, 128, stream, dense_fp4_pack_two, x, tiles, ws.f16_row_scale, M);
    const int rows = group.rows[0] + group.rows[1] + group.rows[2];
    const auto kernel = mt == 1 ? dense_fp4_mma_two<1> :
                        mt == 2 ? dense_fp4_mma_two<2> : dense_fp4_mma_two<4>;
    launch_pdl(dim3(rows / 64, batches), 128, stream, kernel, group.fragments, group.scales,
               tiles, ws.f16_row_scale, y0, y1, y2, group.rows[0], group.rows[1], group.rows[2], M);
    return true;
}

// ===========================================================================
// 3. Swizzled Q6_K Blackwell sm_121a INT8 Tensor Core Kernel (Single & Fused Multi)
// ===========================================================================
// Q6 codes are unsigned 0..63. Biasing each byte into 96..159 cannot
// carry into its neighbour. Flipping bit 7 then yields the signed -32..31
// codes directly, without a saturating SIMD subtract.
__device__ __forceinline__ uint32_t center_q6x4(uint32_t bits) {
    return (bits + 0x60606060u) ^ 0x80808080u;
}

// The eight lane groups of an MMA read different activation rows at
// once. Skew consecutive rows by four banks to make those reads disjoint.
template<int KBlocks>
struct alignas(16) Q6ActivationRow {
    uint32_t qs[KBlocks][8];
    uint32_t pad[4];
};

struct Q6KMultiTarget {
    SwizzledQ6_K s0, s1, s2;
    float* y0 = nullptr;
    float* y1 = nullptr;
    float* y2 = nullptr;
    int rt0 = 0, rt1 = 0, rt2 = 0; // 16-row tile counts
};

template <int MTile, int WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * 32)
void swizzled_q6_k_multi_mma_kernel(Q6KMultiTarget tgt,
                                    const SfQ8_1* __restrict__ q8_act,
                                    int q8_row_stride,
                                    int cols, int M) {
    constexpr int kMCols   = 8 * MTile;
    constexpr int kStageSb = (8 / MTile >= 1) ? (8 / MTile) : 1; // 1-shot K=2048 at MTile=1 (~18 KiB smem always!)
    constexpr int kStageKb = kStageSb * 8;

    __shared__ Q6ActivationRow<kStageKb> smem_qs[kMCols];
    __shared__ float    smem_d[kMCols][kStageKb + 1];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    int cta_x = static_cast<int>(blockIdx.x);
    int cta_y = static_cast<int>(blockIdx.y);
    if (gridDim.y > 1) {
        constexpr int kBandX = 64;
        const int linear  = cta_y * static_cast<int>(gridDim.x) + cta_x;
        const int band_id = linear / (kBandX * static_cast<int>(gridDim.y));
        const int rem     = linear % (kBandX * static_cast<int>(gridDim.y));
        const int band_w  = min(kBandX, static_cast<int>(gridDim.x) - band_id * kBandX);
        if (band_w > 0) {
            cta_y = rem / band_w;
            cta_x = band_id * kBandX + (rem % band_w);
        }
    }

    const int total_rt  = tgt.rt0 + tgt.rt1 + tgt.rt2;
    const int global_rt = cta_x * WarpsPerBlock + warp;
    const int m_base    = cta_y * kMCols;
    const int num_sb    = cols >> 8;

    const uint2*    cur_ql = nullptr;
    const uint32_t* cur_qh = nullptr;
    const uint32_t* cur_sc = nullptr;
    const uint32_t* cur_d  = nullptr;
    float* cur_y = nullptr;
    int local_rt = 0;
    int cur_rows = 0;
    if (global_rt < tgt.rt0) {
        cur_ql = tgt.s0.ql_swiz; cur_qh = tgt.s0.qh_swiz; cur_sc = tgt.s0.sc_swiz; cur_d = tgt.s0.d_swiz;
        cur_y    = tgt.y0;
        local_rt = global_rt;
        cur_rows = tgt.s0.rows;
    } else if (global_rt < tgt.rt0 + tgt.rt1) {
        cur_ql = tgt.s1.ql_swiz; cur_qh = tgt.s1.qh_swiz; cur_sc = tgt.s1.sc_swiz; cur_d = tgt.s1.d_swiz;
        cur_y    = tgt.y1;
        local_rt = global_rt - tgt.rt0;
        cur_rows = tgt.s1.rows;
    } else if (global_rt < total_rt) {
        cur_ql = tgt.s2.ql_swiz; cur_qh = tgt.s2.qh_swiz; cur_sc = tgt.s2.sc_swiz; cur_d = tgt.s2.d_swiz;
        cur_y    = tgt.y2;
        local_rt = global_rt - tgt.rt0 - tgt.rt1;
        cur_rows = tgt.s2.rows;
    }

    // Overlap immutable first-superblock weight prefetch with preceding HC-up tail.
    if (cur_ql != nullptr && num_sb > 0) {
        const size_t tile_sb0 = static_cast<size_t>(local_rt) * num_sb;
        if (lane == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(cur_d + tile_sb0 * 8));
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const size_t pair_idx = tile_sb0 * 8 + p;
            if ((lane & 15) == 0)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(cur_ql + pair_idx * 32 + lane));
            if (lane == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(cur_qh + pair_idx * 32));
                if ((p & 3) == 0)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(cur_sc + pair_idx * 8));
            }
        }
    }
    pdl_wait();
    pdl_launch_dependents();

    float acc[MTile][4];
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    for (int sb0 = 0; sb0 < num_sb; sb0 += kStageSb) {
        const int sb_len = min(kStageSb, num_sb - sb0);
        const int kb_len = sb_len * 8;
        const int kb0    = sb0 * 8;
        const int total_items = kMCols * kb_len;

        for (int idx = tid; idx < total_items; idx += WarpsPerBlock * 32) {
            const int mc = idx / kb_len;
            const int kl = idx - mc * kb_len;
            const int m_abs = m_base + mc;
            if (m_abs < M) {
                const SfQ8_1& b = q8_act[static_cast<size_t>(m_abs) * q8_row_stride + kb0 + kl];
                const uint4 qlo = *reinterpret_cast<const uint4*>(&b.qs[0]);
                const uint4 qhi = *reinterpret_cast<const uint4*>(&b.qs[4]);
                smem_qs[mc].qs[kl][0] = qlo.x;
                smem_qs[mc].qs[kl][1] = qlo.y;
                smem_qs[mc].qs[kl][2] = qlo.z;
                smem_qs[mc].qs[kl][3] = qlo.w;
                smem_qs[mc].qs[kl][4] = qhi.x;
                smem_qs[mc].qs[kl][5] = qhi.y;
                smem_qs[mc].qs[kl][6] = qhi.z;
                smem_qs[mc].qs[kl][7] = qhi.w;
                smem_d[mc][kl]     = b.d;
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) smem_qs[mc].qs[kl][w] = 0u;
                smem_d[mc][kl] = 0.0f;
            }
        }
        __syncthreads();

        if (cur_ql != nullptr) {
            for (int sl = 0; sl < sb_len; ++sl) {
                const int sb = sb0 + sl;
                const size_t tile_sb = static_cast<size_t>(local_rt) * num_sb + sb;
                const uint32_t d_pair = cur_d[tile_sb * 8 + g];
                const float d_sup0 = fp16_bits_to_f32(static_cast<uint16_t>(d_pair & 0xFFFFu));
                const float d_sup1 = fp16_bits_to_f32(static_cast<uint16_t>(d_pair >> 16));

                float sb_acc[MTile][4];
                #pragma unroll
                for (int mt = 0; mt < MTile; ++mt) {
                    sb_acc[mt][0] = 0.0f;
                    sb_acc[mt][1] = 0.0f;
                    sb_acc[mt][2] = 0.0f;
                    sb_acc[mt][3] = 0.0f;
                }

                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int kl = sl * 8 + p;
                    const size_t pair_idx = tile_sb * 8 + p;
                    const uint2 ql    = ld_cs_v2(cur_ql + pair_idx * 32 + lane);
                    const uint32_t qh = ld_cs_u32(cur_qh + pair_idx * 32 + lane);
                    const uint32_t sc4 = cur_sc[pair_idx * 8 + g];

                    const int32_t sc0_g  = static_cast<int32_t>(static_cast<int8_t>(sc4 & 0xFFu));
                    const int32_t sc0_g8 = static_cast<int32_t>(static_cast<int8_t>((sc4 >> 8) & 0xFFu));
                    const int32_t sc1_g  = static_cast<int32_t>(static_cast<int8_t>((sc4 >> 16) & 0xFFu));
                    const int32_t sc1_g8 = static_cast<int32_t>(static_cast<int8_t>((sc4 >> 24) & 0xFFu));

                    const uint32_t a0_s0 = center_q6x4((ql.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u));
                    const uint32_t a1_s0 = center_q6x4(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u));
                    const uint32_t a0_s1 = center_q6x4((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u));
                    const uint32_t a1_s1 = center_q6x4(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u));

                    #pragma unroll
                    for (int mt = 0; mt < MTile; ++mt) {
                        const int col_base = 8 * mt;
                        const uint32_t b_s0 = smem_qs[col_base + g].qs[kl][t];
                        const uint32_t b_s1 = smem_qs[col_base + g].qs[kl][4 + t];
                        const float dx0     = smem_d[col_base + 2 * t][kl];
                        const float dx1     = smem_d[col_base + 2 * t + 1][kl];

                        int32_t d0[4], d1[4];
                        mma_s8_m16n8k16_zero(d0, a0_s0, a1_s0, b_s0);
                        mma_s8_m16n8k16_zero(d1, a0_s1, a1_s1, b_s1);

                        sb_acc[mt][0] += dx0 * static_cast<float>(d0[0] * sc0_g  + d1[0] * sc1_g);
                        sb_acc[mt][1] += dx1 * static_cast<float>(d0[1] * sc0_g  + d1[1] * sc1_g);
                        sb_acc[mt][2] += dx0 * static_cast<float>(d0[2] * sc0_g8 + d1[2] * sc1_g8);
                        sb_acc[mt][3] += dx1 * static_cast<float>(d0[3] * sc0_g8 + d1[3] * sc1_g8);
                    }
                }

                #pragma unroll
                for (int mt = 0; mt < MTile; ++mt) {
                    acc[mt][0] += d_sup0 * sb_acc[mt][0];
                    acc[mt][1] += d_sup0 * sb_acc[mt][1];
                    acc[mt][2] += d_sup1 * sb_acc[mt][2];
                    acc[mt][3] += d_sup1 * sb_acc[mt][3];
                }
            }
        }
        __syncthreads();
    }

    if (cur_ql != nullptr) {
        const int r0 = local_rt * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int mt = 0; mt < MTile; ++mt) {
            const int m0 = m_base + 8 * mt + 2 * t;
            const int m1 = m0 + 1;
            if (m0 < M) {
                cur_y[static_cast<size_t>(m0) * cur_rows + r0] = acc[mt][0];
                cur_y[static_cast<size_t>(m0) * cur_rows + r1] = acc[mt][2];
            }
            if (m1 < M) {
                cur_y[static_cast<size_t>(m1) * cur_rows + r0] = acc[mt][1];
                cur_y[static_cast<size_t>(m1) * cur_rows + r1] = acc[mt][3];
            }
        }
    }
}

// The two k16 dots have distinct signed scales. Combine them as integers
// before the single conversion and activation-scale FMA for this k32.
struct Q6DecodePair {
    uint2 ql;
    uint32_t qh, sc;

    __device__ __forceinline__ float4 dot(uint32_t b0, uint32_t b1) const {
        const uint32_t a0 = center_q6x4((ql.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u));
        const uint32_t a1 = center_q6x4(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u));
        const uint32_t a2 = center_q6x4((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u));
        const uint32_t a3 = center_q6x4(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u));
        int32_t d0[4], d1[4];
        mma_s8_m16n8k16_zero(d0, a0, a1, b0);
        mma_s8_m16n8k16_zero(d1, a2, a3, b1);
        const int s0 = int8_t(sc), s1 = int8_t(sc >> 8);
        const int s2 = int8_t(sc >> 16), s3 = int8_t(sc >> 24);
        return make_float4(float(d0[0] * s0 + d1[0] * s2), float(d0[1] * s0 + d1[1] * s2),
                           float(d0[2] * s1 + d1[2] * s3), float(d0[3] * s1 + d1[3] * s3));
    }
};

// The shared-expert down projection consumes the SwiGLU kernel's native
// SfQ8_1 blocks. One CTA per 16 output channels, one warp per k32 position
// in both superblocks. The shared float2s keep the two sums independent
// until the final pair of scale FMAs, regardless of the token count.
template<int MT>
__global__ __launch_bounds__(256)
void swizzled_q6_k_down512_kernel(SwizzledQ6_K w, const SfQ8_1* __restrict__ x,
                                  int stride, float* __restrict__ y, int M) {
    static_assert(MT == 1 || MT == 2 || MT == 4);
    __shared__ float2 dots[MT][8][4][32];
    __shared__ float2 dx[MT][8][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    Q6DecodePair q[2];
    #pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        const int p = tile * 16 + sb * 8 + warp;
        q[sb] = {w.ql_swiz[p * 32 + lane], w.qh_swiz[p * 32 + lane], w.sc_swiz[p * 8 + g]};
    }
    const uint32_t d0 = w.d_swiz[tile * 16 + g];
    const uint32_t d1 = w.d_swiz[tile * 16 + 8 + g];
    pdl_wait();
    pdl_launch_dependents();
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m = min(mt * 8 + g, M - 1);
        const auto* b = x + m * stride + warp;
        const float4 lo = q[0].dot(b[0].qs[t], b[0].qs[t + 4]);
        const float4 hi = q[1].dot(b[8].qs[t], b[8].qs[t + 4]);
        if (!t) dx[mt][warp][g] = make_float2(b[0].d, b[8].d);
        dots[mt][warp][0][lane] = make_float2(lo.x, hi.x);
        dots[mt][warp][1][lane] = make_float2(lo.y, hi.y);
        dots[mt][warp][2][lane] = make_float2(lo.z, hi.z);
        dots[mt][warp][3][lane] = make_float2(lo.w, hi.w);
    }
    __syncthreads();

    // Each consumer warp owns one of the four MMA result components.
    // The lane's input token (g) differs from its output token (2*t+i).
    if constexpr (MT == 1) {
        if (warp >= 4) return;
    }
    const int component = warp & 3;
    const int token = 2 * t + (component & 1);
    const int r = tile * 16 + g + (component >> 1) * 8;
    const int shift = (component >> 1) * 16;
    const float s0 = fp16_bits_to_f32(d0 >> shift);
    const float s1 = fp16_bits_to_f32(d1 >> shift);
    #pragma unroll
    for (int i = 0; i < MT; i += 2) {
        const int mt = i + (warp >> 2);
        float a = 0.0f, b = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 v = dots[mt][p][component][lane];
            const float2 scale = dx[mt][p][token];
            a = __fmaf_rn(scale.x, v.x, a);
            b = __fmaf_rn(scale.y, v.y, b);
        }
        const int m = mt * 8 + token;
        if (m < M) y[m * w.rows + r] = __fmaf_rn(s1, b, __fmaf_rn(s0, a, 0.0f));
    }
}

// The shared gate/up and attention output have few 16-row tiles.
// Assign a warp to each 256-column superblock. The first TileCount
// warps each combine eight tokens in the original superblock FMA order.
template<int Superblocks, int TileCount>
__global__ __launch_bounds__(Superblocks * 32)
void swizzled_q6_k_decode_kernel(Q6KMultiTarget tgt,
                                  const Q6ActSlab<8 * TileCount>* __restrict__ act, int M) {
    static_assert(TileCount <= Superblocks);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int total_rt = tgt.rt0 + tgt.rt1 + tgt.rt2;
    const int global_rt = blockIdx.x;
    const uint2*    cur_ql = nullptr;
    const uint32_t* cur_qh = nullptr;
    const uint32_t* cur_sc = nullptr;
    const uint32_t* cur_d  = nullptr;
    float* cur_y = nullptr;
    int local_rt = 0, cur_rows = 0;
    if (global_rt < tgt.rt0) {
        cur_ql = tgt.s0.ql_swiz; cur_qh = tgt.s0.qh_swiz; cur_sc = tgt.s0.sc_swiz; cur_d = tgt.s0.d_swiz;
        cur_y = tgt.y0; local_rt = global_rt; cur_rows = tgt.s0.rows;
    } else if (global_rt < tgt.rt0 + tgt.rt1) {
        cur_ql = tgt.s1.ql_swiz; cur_qh = tgt.s1.qh_swiz; cur_sc = tgt.s1.sc_swiz; cur_d = tgt.s1.d_swiz;
        cur_y = tgt.y1; local_rt = global_rt - tgt.rt0; cur_rows = tgt.s1.rows;
    } else if (global_rt < total_rt) {
        cur_ql = tgt.s2.ql_swiz; cur_qh = tgt.s2.qh_swiz; cur_sc = tgt.s2.sc_swiz; cur_d = tgt.s2.d_swiz;
        cur_y = tgt.y2; local_rt = global_rt - tgt.rt0 - tgt.rt1; cur_rows = tgt.s2.rows;
    }

    __shared__ float4 partial[Superblocks][TileCount][32];
    __shared__ float2 weights[Superblocks][8];
    const int sb = warp;
    const size_t tile_sb = static_cast<size_t>(local_rt) * Superblocks + sb;
    const uint32_t d_pair = cur_d[tile_sb * 8 + g];
    const float d_sup0 = fp16_bits_to_f32(static_cast<uint16_t>(d_pair & 0xFFFFu));
    const float d_sup1 = fp16_bits_to_f32(static_cast<uint16_t>(d_pair >> 16));

    auto load_pair = [&](int p) {
        const size_t i = tile_sb * 8 + p;
        return Q6DecodePair{cur_ql[i * 32 + lane], cur_qh[i * 32 + lane], cur_sc[i * 8 + g]};
    };
    // Overlap immutable gate/up weights with the activation pack on
    // short rows. Avoid extending register lifetimes on the wider grids.
    constexpr bool read_ahead = Superblocks == 8 && TileCount == 1;
    Q6DecodePair prefetched[8];
    if constexpr (read_ahead) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) prefetched[p] = load_pair(p);
    } else {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const size_t i = tile_sb * 8 + p;
            if ((lane & 15) == 0)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(cur_ql + i * 32 + lane));
            if (lane == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(cur_qh + i * 32));
                if ((p & 3) == 0)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(cur_sc + i * 8));
            }
        }
    }
    pdl_wait();
    pdl_launch_dependents();
    float sb_acc[TileCount][4] = {};
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const auto q = read_ahead ? prefetched[p] : load_pair(p);
        #pragma unroll
        for (int mt = 0; mt < TileCount; ++mt) {
            const uint2 b = act[sb].q[p][mt][lane];
            const float2 dx = *reinterpret_cast<const float2*>(&act[sb].d[p][mt * 8 + 2 * t]);
            const float4 v = q.dot(b.x, b.y);
            sb_acc[mt][0] += dx.x * v.x;
            sb_acc[mt][1] += dx.y * v.y;
            sb_acc[mt][2] += dx.x * v.z;
            sb_acc[mt][3] += dx.y * v.w;
        }
    }
    #pragma unroll
    for (int mt = 0; mt < TileCount; ++mt) {
        const auto& v = sb_acc[mt];
        partial[warp][mt][lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    if (t == 0) weights[warp][g] = make_float2(d_sup0, d_sup1);
    __syncthreads();
    if (warp >= TileCount) return;
    float acc[4] = {};
    #pragma unroll
    for (int k = 0; k < Superblocks; ++k) {
        const float4 p = partial[k][warp][lane];
        const float2 d = weights[k][g];
        acc[0] += d.x * p.x;
        acc[1] += d.x * p.y;
        acc[2] += d.y * p.z;
        acc[3] += d.y * p.w;
    }
    const int r = local_rt * 16 + g;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m = warp * 8 + 2 * t + i;
        if (m < M) {
            cur_y[m * cur_rows + r] = acc[i];
            cur_y[m * cur_rows + r + 8] = acc[i+2];
        }
    }
}

// One warp owns an entire 16-row tile. Keep both levels of the original
// reduction in registers and in order. Unroll the eight k32 pairs only,
// so the same IMMA sequence serves each superblock.
template<int Superblocks, int TileCount>
__global__ __launch_bounds__(128, TileCount == 1 ? 5 : 4)
void q6_stream_kernel(Q6KMultiTarget tgt, const Q6ActSlab<8 * TileCount>* __restrict__ act, int M) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int rt = blockIdx.x * 4;
    const int n01 = tgt.rt0 + tgt.rt1;
    const int tile = (rt < tgt.rt0 ? rt : rt < n01 ? rt - tgt.rt0 : rt - n01) + (threadIdx.x >> 5);
    const SwizzledQ6_K w = rt < tgt.rt0 ? tgt.s0 : rt < n01 ? tgt.s1 : tgt.s2;
    float* y = rt < tgt.rt0 ? tgt.y0 : rt < n01 ? tgt.y1 : tgt.y2;
    auto load = [&](int kp) {
        const int i = tile * (8 * Superblocks) + kp;
        return Q6DecodePair{w.ql_swiz[i * 32 + lane], w.qh_swiz[i * 32 + lane], w.sc_swiz[i * 8 + g]};
    };
    // Stage all eight immutable pairs before waiting for the activation
    // producer. Refill each pair with the next superblock as it retires.
    // Two token tiles need the extra registers for the second MMA.
    Q6DecodePair next[8];
    if constexpr (TileCount == 1) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) next[p] = load(p);
    }
    pdl_wait();
    pdl_launch_dependents();
    float acc[TileCount][4] = {};
    #pragma unroll 1
    for (int sb = 0; sb < Superblocks; ++sb) {
        const uint32_t d = w.d_swiz[(tile * Superblocks + sb) * 8 + g];
        const float d0 = fp16_bits_to_f32(uint16_t(d));
        const float d1 = fp16_bits_to_f32(uint16_t(d >> 16));
        float part[TileCount][4] = {};
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const Q6DecodePair q = TileCount == 1 ? next[p] : load(sb * 8 + p);
            const int next_k = sb * 8 + p + 8;
            if (TileCount == 1 && next_k < Superblocks * 8) next[p] = load(next_k);
            #pragma unroll
            for (int mt = 0; mt < TileCount; ++mt) {
                const uint2 b = act[sb].q[p][mt][lane];
                const float2 dx = *reinterpret_cast<const float2*>(&act[sb].d[p][mt * 8 + 2 * t]);
                const float4 v = q.dot(b.x, b.y);
                part[mt][0] += dx.x * v.x;
                part[mt][1] += dx.y * v.y;
                part[mt][2] += dx.x * v.z;
                part[mt][3] += dx.y * v.w;
            }
        }
        #pragma unroll
        for (int mt = 0; mt < TileCount; ++mt) {
            acc[mt][0] += d0 * part[mt][0];
            acc[mt][1] += d0 * part[mt][1];
            acc[mt][2] += d1 * part[mt][2];
            acc[mt][3] += d1 * part[mt][3];
        }
    }
    #pragma unroll
    for (int mt = 0; mt < TileCount; ++mt) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int m = 8 * mt + 2 * t + i;
            if (m < M) {
                const int r = m * w.rows + tile * 16 + g;
                y[r] = acc[mt][i];
                y[r + 8] = acc[mt][i + 2];
            }
        }
    }
}

template<int Superblocks, int TileCount, bool Stream = false>
static void launch_q6k_split(const Q6KMultiTarget& tgt, SfQ8_1* scratch,
                             int M, cudaStream_t stream, const float* src) {
    constexpr int tokens = 8 * TileCount;
    constexpr int cols = 256 * Superblocks;
    const int tiles = tgt.rt0 + tgt.rt1 + tgt.rt2;
    auto* slabs = reinterpret_cast<Q6ActSlab<tokens>*>(scratch);
    launch_pdl(cols / 32, tokens * 4, stream, quantize_q6_prefill_kernel<tokens>, src, slabs, cols, M);
    if constexpr (Stream)
        launch_pdl(tiles / 4, 128, stream, q6_stream_kernel<Superblocks, TileCount>, tgt, slabs, M);
    else
        launch_pdl(tiles, Superblocks * 32, stream, swizzled_q6_k_decode_kernel<Superblocks, TileCount>, tgt, slabs, M);
}

void launch_shared_pair_from_slabs(const SwizzledQ6_K& gate, const SwizzledQ6_K& up, float* y0,
                                   float* y1, const SfQ8_1* scratch, int rows, cudaStream_t stream) {
    Q6KMultiTarget tgt{};
    tgt.s0 = gate;
    tgt.s1 = up;
    tgt.y0 = y0;
    tgt.y1 = y1;
    tgt.rt0 = tgt.rt1 = kSharedExpertFfSize / 16;
    if (rows <= 8) {
        const auto* slabs = reinterpret_cast<const Q6ActSlab<8>*>(scratch);
        launch_pdl(tgt.rt0 + tgt.rt1, 256, stream, swizzled_q6_k_decode_kernel<8, 1>, tgt, slabs, rows);
    } else {
        const auto* slabs = reinterpret_cast<const Q6ActSlab<16>*>(scratch);
        launch_pdl(tgt.rt0 + tgt.rt1, 256, stream, swizzled_q6_k_decode_kernel<8, 2>, tgt, slabs, rows);
    }
}

// One warp covers 16 weight rows by 64 tokens. Keep both 16-element
// dots distinct because the two Q6_K scales are independent.
constexpr int kQ6Tokens = 64;
constexpr int kQ6NWarps = 8;
constexpr int kQ6Threads = kQ6NWarps * 32;
constexpr int kQ6MT = kQ6Tokens / 8;

// Two warps share one 16-channel weight strip. Load each code and
// sub-block scale once for 128 tokens, keeping both GDN and dense inputs
// in their original 64-row slab format. Three 64-column stages fit in
// static shared memory, including all four strips of packed weights.
struct alignas(128) Q6WideStage {
    uint2 q[2][2][kQ6MT][32];
    float d[2][2][kQ6Tokens];
    uint2 ql[kQ6NWarps / 2][2][32];
    uint32_t qh[kQ6NWarps / 2][2][32];
    uint32_t sc[kQ6NWarps / 2][2][8];
};
static_assert(3 * sizeof(Q6WideStage) <= 48 * 1024);

template<bool FullRows, bool Wide = false>
__global__ __launch_bounds__(kQ6Threads, Wide ? 1 : 2)
void swizzled_q6_k_prefill_kernel(Q6KMultiTarget tgt,
                                     const Q6ActSlab<kQ6Tokens>* __restrict__ q8_act,
                                     int cols, int M) {
    pdl_wait();
    pdl_launch_dependents();
    // Full projection tiles need no inactive warps. Shorter offsets leave
    // register space to issue loads for two consecutive scale pairs.
    using Index = std::conditional_t<FullRows, int, size_t>;
    constexpr int pair_unroll = FullRows ? 2 : 1;
    constexpr int kQ6MWarps = Wide ? 2 : 1;
    using Stage = std::conditional_t<Wide, Q6WideStage, Q6ActSlab<kQ6Tokens>>;
    __shared__ __align__(128) Stage stage_buf[Wide ? 3 : 2];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_n = (tid >> 5) / kQ6MWarps;
    const int warp_m = (tid >> 5) % kQ6MWarps;
    int cta_x = static_cast<int>(blockIdx.x);
    int cta_y = static_cast<int>(blockIdx.y);
    if (gridDim.y > 1) {
        constexpr int kBandX = 8;
        const int linear  = cta_y * static_cast<int>(gridDim.x) + cta_x;
        const int band_id = linear / (kBandX * static_cast<int>(gridDim.y));
        const int rem     = linear % (kBandX * static_cast<int>(gridDim.y));
        const int band_w  = min(kBandX, static_cast<int>(gridDim.x) - band_id * kBandX);
        if (band_w > 0) {
            cta_y = rem / band_w;
            cta_x = band_id * kBandX + (rem % band_w);
        }
    }

    const int total_rt  = tgt.rt0 + tgt.rt1 + tgt.rt2;
    const int global_rt = cta_x * (kQ6NWarps / kQ6MWarps) + warp_n;
    const int m_cta     = cta_y * kQ6Tokens * kQ6MWarps;
    const int m_warp    = m_cta + warp_m * kQ6MT * 8;
    const int num_sb    = cols >> 8;

    const uint2*    cur_ql = nullptr;
    const uint32_t* cur_qh = nullptr;
    const uint32_t* cur_sc = nullptr;
    const uint32_t* cur_d  = nullptr;
    float* cur_y = nullptr;
    int local_rt = 0, cur_rows = 0;
    if (global_rt < tgt.rt0) {
        cur_ql = tgt.s0.ql_swiz; cur_qh = tgt.s0.qh_swiz; cur_sc = tgt.s0.sc_swiz; cur_d = tgt.s0.d_swiz;
        cur_y = tgt.y0; local_rt = global_rt; cur_rows = tgt.s0.rows;
    } else if (global_rt < tgt.rt0 + tgt.rt1) {
        cur_ql = tgt.s1.ql_swiz; cur_qh = tgt.s1.qh_swiz; cur_sc = tgt.s1.sc_swiz; cur_d = tgt.s1.d_swiz;
        cur_y = tgt.y1; local_rt = global_rt - tgt.rt0; cur_rows = tgt.s1.rows;
    } else if (FullRows || global_rt < total_rt) {
        cur_ql = tgt.s2.ql_swiz; cur_qh = tgt.s2.qh_swiz; cur_sc = tgt.s2.sc_swiz; cur_d = tgt.s2.d_swiz;
        cur_y = tgt.y2; local_rt = global_rt - tgt.rt0 - tgt.rt1; cur_rows = tgt.s2.rows;
    }

    auto stage = [&](int step) {
        if constexpr (Wide) {
            static_assert(FullRows);
            if (step < 4 * num_sb) {
                const int sb = step / 4;
                const int p = 2 * (step & 3);
                const int tile = min(2 * cta_y + warp_m, (M - 1) / kQ6Tokens);
                const auto& src = q8_act[tile * num_sb + sb];
                auto& dst = stage_buf[step % 3];
                const int j = warp_n * 32 + lane;
                #pragma unroll
                for (int u = j; u < 256; u += kQ6Threads / kQ6MWarps) {
                    cp_async16_cg(reinterpret_cast<uint4*>(dst.q[warp_m]) + u,
                                  reinterpret_cast<const uint4*>(src.q[p]) + u);
                }
                if (warp_n == 0) {
                    cp_async16_cg(reinterpret_cast<uint4*>(dst.d[warp_m]) + lane,
                                  reinterpret_cast<const uint4*>(src.d[p]) + lane);
                }
                const int pair = (local_rt * num_sb + sb) * 8 + p;
                if (warp_m == 0) {
                    cp_async16_cg(reinterpret_cast<uint4*>(dst.ql[warp_n]) + lane,
                                  cur_ql + pair * 32 + lane * 2);
                } else {
                    if (lane < 16)
                        cp_async16_cg(reinterpret_cast<uint4*>(dst.qh[warp_n]) + lane,
                                      cur_qh + pair * 32 + lane * 4);
                    if (lane < 4)
                        cp_async16_cg(reinterpret_cast<uint4*>(dst.sc[warp_n]) + lane,
                                      cur_sc + pair * 8 + lane * 4);
                }
            }
        } else {
            const auto* src = reinterpret_cast<const uint4*>(&q8_act[cta_y * num_sb + step]);
            auto* dst = reinterpret_cast<uint4*>(&stage_buf[step & 1]);
            #pragma unroll
            for (int i = tid; i < sizeof(Stage) / 16; i += kQ6Threads) {
                cp_async16_cg(dst + i, src + i);
            }
        }
        cp_async_commit();
    };
    float acc[kQ6MT][4] = {};
    stage(0);
    if constexpr (Wide) stage(1);
    for (int sb = 0; sb < num_sb; ++sb) {
        if constexpr (!Wide) {
            cp_async_wait<0>();
            __syncthreads();
            if (sb + 1 < num_sb) stage(sb + 1);
        }
        if (FullRows || cur_ql != nullptr) {
            const Index tile_sb = static_cast<Index>(local_rt) * num_sb + sb;
            const uint32_t d_pair = cur_d[tile_sb * 8 + g];
            const float d_sup0 = fp16_bits_to_f32(static_cast<uint16_t>(d_pair & 0xFFFFu));
            const float d_sup1 = fp16_bits_to_f32(static_cast<uint16_t>(d_pair >> 16));

            float sb_acc[kQ6MT][4];
            #pragma unroll
            for (int mt = 0; mt < kQ6MT; ++mt) {
                sb_acc[mt][0] = sb_acc[mt][1] = sb_acc[mt][2] = sb_acc[mt][3] = 0.0f;
            }

            constexpr int steps = Wide ? 4 : 1;
            #pragma unroll 1
            for (int i = 0; i < steps; ++i) {
                const int step = sb * steps + i;
                if constexpr (Wide) {
                    // A single CTA barrier makes the current stage visible
                    // and retires all readers of the stage being refilled.
                    cp_async_wait<1>();
                    __syncthreads();
                    stage(step + 2);
                }
                const auto& slab = stage_buf[Wide ? step % 3 : sb & 1];
                #pragma unroll pair_unroll
                for (int p = 0; p < (Wide ? 2 : 8); ++p) {
                    uint2 ql;
                    uint32_t qh, sc4;
                    if constexpr (Wide) {
                        ql = slab.ql[warp_n][p][lane];
                        qh = slab.qh[warp_n][p][lane];
                        sc4 = slab.sc[warp_n][p][g];
                    } else {
                        const Index pair_idx = tile_sb * 8 + p;
                        ql  = cur_ql[pair_idx * 32 + lane];
                        qh  = cur_qh[pair_idx * 32 + lane];
                        sc4 = cur_sc[pair_idx * 8 + g];
                    }

                    const int32_t sc0_g  = static_cast<int32_t>(static_cast<int8_t>(sc4 & 0xFFu));
                    const int32_t sc0_g8 = static_cast<int32_t>(static_cast<int8_t>((sc4 >> 8) & 0xFFu));
                    const int32_t sc1_g  = static_cast<int32_t>(static_cast<int8_t>((sc4 >> 16) & 0xFFu));
                    const int32_t sc1_g8 = static_cast<int32_t>(static_cast<int8_t>((sc4 >> 24) & 0xFFu));

                    const uint32_t a0_s0 = center_q6x4((ql.x & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u));
                    const uint32_t a1_s0 = center_q6x4(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u));
                    const uint32_t a0_s1 = center_q6x4((ql.y & 0x0F0F0F0Fu) | (qh & 0x30303030u));
                    const uint32_t a1_s1 = center_q6x4(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u));

                    #pragma unroll
                    for (int mt = 0; mt < kQ6MT; ++mt) {
                        uint2 b;
                        float2 dx;
                        if constexpr (Wide) {
                            b = slab.q[warp_m][p][mt][lane];
                            dx = *reinterpret_cast<const float2*>(&slab.d[warp_m][p][8 * mt + 2 * t]);
                        } else {
                            b = slab.q[p][mt][lane];
                            dx = *reinterpret_cast<const float2*>(&slab.d[p][8 * mt + 2 * t]);
                        }
                        const uint32_t b_s0 = b.x, b_s1 = b.y;
                        const float dx0 = dx.x, dx1 = dx.y;
                        int32_t d0[4], d1[4];
                        mma_s8_m16n8k16_zero(d0, a0_s0, a1_s0, b_s0);
                        mma_s8_m16n8k16_zero(d1, a0_s1, a1_s1, b_s1);

                        sb_acc[mt][0] += dx0 * static_cast<float>(d0[0] * sc0_g  + d1[0] * sc1_g);
                        sb_acc[mt][1] += dx1 * static_cast<float>(d0[1] * sc0_g  + d1[1] * sc1_g);
                        sb_acc[mt][2] += dx0 * static_cast<float>(d0[2] * sc0_g8 + d1[2] * sc1_g8);
                        sb_acc[mt][3] += dx1 * static_cast<float>(d0[3] * sc0_g8 + d1[3] * sc1_g8);
                    }
                }
            }

            #pragma unroll
            for (int mt = 0; mt < kQ6MT; ++mt) {
                acc[mt][0] += d_sup0 * sb_acc[mt][0];
                acc[mt][1] += d_sup0 * sb_acc[mt][1];
                acc[mt][2] += d_sup1 * sb_acc[mt][2];
                acc[mt][3] += d_sup1 * sb_acc[mt][3];
            }
        }

    }

    if (FullRows || cur_ql != nullptr) {
        const int r0 = local_rt * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int mt = 0; mt < kQ6MT; ++mt) {
            const int m0 = m_warp + 8 * mt + 2 * t;
            const int m1 = m0 + 1;
            if (m0 < M) {
                cur_y[static_cast<Index>(m0) * cur_rows + r0] = acc[mt][0];
                cur_y[static_cast<Index>(m0) * cur_rows + r1] = acc[mt][2];
            }
            if (m1 < M) {
                cur_y[static_cast<Index>(m1) * cur_rows + r0] = acc[mt][1];
                cur_y[static_cast<Index>(m1) * cur_rows + r1] = acc[mt][3];
            }
        }
    }
}

static void launch_q6k_prefill(const Q6KMultiTarget& tgt, const Q6ActSlab<kQ6Tokens>* slabs,
                               int cols, int M, cudaStream_t stream) {
    const int total_rt = tgt.rt0 + tgt.rt1 + tgt.rt2;
    dim3 grid((total_rt + kQ6NWarps - 1) / kQ6NWarps, (M + kQ6Tokens - 1) / kQ6Tokens);
    // QKV, GDN and output projections fit signed 32-bit offsets.
    const bool full = (cols == 2048 || cols == 4096) &&
                      total_rt <= 1024 && total_rt % kQ6NWarps == 0;
    // One full 128-token tile benefits from sharing the weights. For
    // longer N1X runs, the two independent 64-row CTAs have higher throughput.
    static const bool force_wide = std::getenv("SF_Q6_TILE_128") != nullptr;
    if (full && (M == 128 || (M > 128 && force_wide))) {
        grid.x *= 2;
        grid.y = (grid.y + 1) / 2;
        launch_pdl(grid, kQ6Threads, stream, swizzled_q6_k_prefill_kernel<true, true>, tgt, slabs, cols, M);
    } else if (full) {
        launch_pdl(grid, kQ6Threads, stream, swizzled_q6_k_prefill_kernel<true>, tgt, slabs, cols, M);
    } else {
        launch_pdl(grid, kQ6Threads, stream, swizzled_q6_k_prefill_kernel<false>, tgt, slabs, cols, M);
    }
}

static void launch_q6k_multi_target(const Q6KMultiTarget& tgt, const SfQ8_1* d_q8, int q8_row_stride,
                                    int cols, int M, cudaStream_t stream) {
    const int total_rt = tgt.rt0 + tgt.rt1 + tgt.rt2;
    if (total_rt <= 0 || M <= 0) return;

    if (cols == 512 && M <= 32 && total_rt == tgt.rt0) {
        const auto kernel = M <= 8 ? swizzled_q6_k_down512_kernel<1>
                          : M <= 16 ? swizzled_q6_k_down512_kernel<2>
                                    : swizzled_q6_k_down512_kernel<4>;
        launch_pdl(total_rt, 256, stream, kernel, tgt.s0, d_q8, q8_row_stride, tgt.y0, M);
        return;
    }
    if (M <= 8) {
        if (total_rt <= 64) {
            dim3 grid(total_rt, 1);
            launch_pdl(grid, 32, stream, swizzled_q6_k_multi_mma_kernel<1, 1>, tgt, d_q8, q8_row_stride, cols, M);
        } else {
            constexpr int kWarps = 4;
            dim3 grid((total_rt + kWarps - 1) / kWarps, 1);
            launch_pdl(grid, kWarps * 32, stream, swizzled_q6_k_multi_mma_kernel<1, kWarps>, tgt, d_q8, q8_row_stride, cols, M);
        }
    } else if (M <= 16) {
        constexpr int kWarps = 4;
        dim3 grid((total_rt + kWarps - 1) / kWarps, 1);
        launch_pdl(grid, kWarps * 32, stream, swizzled_q6_k_multi_mma_kernel<2, kWarps>, tgt, d_q8, q8_row_stride, cols, M);
    } else {
        constexpr int kWarps = 4;
        dim3 grid((total_rt + kWarps - 1) / kWarps, (M + 31) / 32);
        launch_pdl(grid, kWarps * 32, stream, swizzled_q6_k_multi_mma_kernel<4, kWarps>, tgt, d_q8, q8_row_stride, cols, M);
    }
}

static void launch_q6k_from_float(const Q6KMultiTarget& tgt, SfQ8_1* d_q8, int q8_row_stride,
                                  int cols, int M, cudaStream_t stream, const float* src,
                                  bool prequant_q8 = false) {
    const int total_rt = tgt.rt0 + tgt.rt1 + tgt.rt2;
    if (total_rt <= 0 || M <= 0) return;
    // Keep the target uniform across each four-warp CTA.
    if (M <= 16 && total_rt > 64 && (tgt.rt0 | tgt.rt1 | tgt.rt2) % 4 == 0) {
        const char* mode = std::getenv("SF_Q6_STREAM");
        const int mask = mode ? std::atoi(mode) : 0;
        if ((mask & 1) && cols == 2048) {
            if (M <= 8) return launch_q6k_split<8, 1, true>(tgt, d_q8, M, stream, src);
            return launch_q6k_split<8, 2, true>(tgt, d_q8, M, stream, src);
        }
        if ((mask & 2) && cols == 4096 && total_rt == 128) {
            if (M <= 8) return launch_q6k_split<16, 1, true>(tgt, d_q8, M, stream, src);
            return launch_q6k_split<16, 2, true>(tgt, d_q8, M, stream, src);
        }
    }
    if (M <= 32 && total_rt <= 64 && cols == 2048) {
        if (M <= 8) return launch_q6k_split<8, 1>(tgt, d_q8, M, stream, src);
        if (M <= 16) return launch_q6k_split<8, 2>(tgt, d_q8, M, stream, src);
        return launch_q6k_split<8, 4>(tgt, d_q8, M, stream, src);
    }
    if (M <= 32 && total_rt <= 128 && cols == 4096) {
        if (M <= 8) return launch_q6k_split<16, 1>(tgt, d_q8, M, stream, src);
        if (M <= 16) return launch_q6k_split<16, 2>(tgt, d_q8, M, stream, src);
        return launch_q6k_split<16, 4>(tgt, d_q8, M, stream, src);
    }
    if (M > 32) {
        auto* slabs = reinterpret_cast<Q6ActSlab<kQ6Tokens>*>(d_q8);
        dim3 qgrid(cols / 32, (M + kQ6Tokens - 1) / kQ6Tokens);
        launch_pdl(qgrid, kQ6Tokens * 4, stream, quantize_q6_prefill_kernel<kQ6Tokens>, src, slabs, cols, M);
        launch_q6k_prefill(tgt, slabs, cols, M, stream);
        return;
    }
    if (!prequant_q8) launch_quantize_q8_1(src, d_q8, M, cols, stream);
    launch_q6k_multi_target(tgt, d_q8, q8_row_stride, cols, M, stream);
}

// Direct Zero-Copy Raw Q6_K Kernel (1 warp per output row, coalesced across 256-elem superblock, 4 M-rows in flight!)
__global__ void direct_q6_k_gemm_kernel(const uint8_t* __restrict__ w_raw,
                                        const SfQ8_1* __restrict__ q8_act,
                                        int q8_row_stride,
                                        float* __restrict__ y,
                                        int y_row_stride,
                                        int rows, int cols, int M) {
    constexpr int kWarps = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int m0   = static_cast<int>(blockIdx.y) * 4;
    if (row >= rows) return;

    const int num_sb = cols >> 8;
    const size_t row_bytes = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
    const uint8_t* row_ptr = w_raw + static_cast<size_t>(row) * row_bytes;

    auto load_u16_unaligned = [](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
    };
    auto load_u32_from_2x16 = [&](const uint8_t* p0, const uint8_t* p1) -> uint32_t {
        return load_u16_unaligned(p0) | (load_u16_unaligned(p1) << 16);
    };

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    for (int sb = 0; sb < num_sb; ++sb) {
        const BlockQ6_K* b = reinterpret_cast<const BlockQ6_K*>(row_ptr + static_cast<size_t>(sb) * sizeof(BlockQ6_K));
        const float d_sup = fp16_bits_to_f32(b->d);

        const int h128   = lane >> 4;          // 0 or 1 (128-element half)
        const int q_odd  = (lane >> 3) & 1;    // 0 -> quads {0, 2}; 1 -> quads {1, 3}
        const int seg4   = lane & 7;           // 0..7 -> elements 4*seg4 .. 4*seg4 + 3 within the 32-elem quadrant!
        const int l_off  = seg4 * 4;           // 0, 4, ..., 28
        const int is_hi16= seg4 >> 2;          // 0 for 0..15, 1 for 16..31

        const uint32_t ql4 = load_u32_from_2x16(b->ql + h128 * 64 + q_odd * 32 + l_off,
                                                b->ql + h128 * 64 + q_odd * 32 + l_off + 2);
        const uint32_t qh4 = load_u32_from_2x16(b->qh + h128 * 32 + l_off,
                                                b->qh + h128 * 32 + l_off + 2);

        const uint32_t vil_a = ql4 & 0x0F0F0F0Fu;
        const uint32_t vih_a = ((qh4 >> (2 * q_odd)) << 4) & 0x30303030u;
        const int32_t  vi_a  = static_cast<int32_t>(center_q6x4(vil_a | vih_a));
        const int32_t  sc_a  = static_cast<int32_t>(b->scales[h128 * 8 + 2 * q_odd + is_hi16]);
        const int      kb_a  = sb * 8 + h128 * 4 + q_odd;

        const uint32_t vil_b = (ql4 >> 4) & 0x0F0F0F0Fu;
        const uint32_t vih_b = ((qh4 >> (2 * (q_odd + 2))) << 4) & 0x30303030u;
        const int32_t  vi_b  = static_cast<int32_t>(center_q6x4(vil_b | vih_b));
        const int32_t  sc_b  = static_cast<int32_t>(b->scales[h128 * 8 + 2 * (q_odd + 2) + is_hi16]);
        const int      kb_b  = sb * 8 + h128 * 4 + (q_odd + 2);

        auto accum_m = [&](int m_idx, float& acc_m) {
            const SfQ8_1& xa = q8_act[static_cast<size_t>(m_idx) * q8_row_stride + kb_a];
            const SfQ8_1& xb = q8_act[static_cast<size_t>(m_idx) * q8_row_stride + kb_b];
            const int32_t dot_a = __dp4a(vi_a, static_cast<int32_t>(xa.qs[seg4]), 0) * sc_a;
            const int32_t dot_b = __dp4a(vi_b, static_cast<int32_t>(xb.qs[seg4]), 0) * sc_b;
            acc_m += d_sup * (xa.d * static_cast<float>(dot_a) + xb.d * static_cast<float>(dot_b));
        };

        if (m0 + 0 < M) accum_m(m0 + 0, sum0);
        if (m0 + 1 < M) accum_m(m0 + 1, sum1);
        if (m0 + 2 < M) accum_m(m0 + 2, sum2);
        if (m0 + 3 < M) accum_m(m0 + 3, sum3);
    }

    sum0 = warp_reduce_sum(sum0);
    if (m0 + 1 < M) sum1 = warp_reduce_sum(sum1);
    if (m0 + 2 < M) sum2 = warp_reduce_sum(sum2);
    if (m0 + 3 < M) sum3 = warp_reduce_sum(sum3);

    if (lane == 0) {
        if (m0 + 0 < M) y[static_cast<size_t>(m0 + 0) * y_row_stride + row] = sum0;
        if (m0 + 1 < M) y[static_cast<size_t>(m0 + 1) * y_row_stride + row] = sum1;
        if (m0 + 2 < M) y[static_cast<size_t>(m0 + 2) * y_row_stride + row] = sum2;
        if (m0 + 3 < M) y[static_cast<size_t>(m0 + 3) * y_row_stride + row] = sum3;
    }
}

void launch_q6_k_with_prequant(const LinearWeight& W, const SwizzledQ6_K* swiz,
                               const SfQ8_1* d_q8, int q8_row_stride,
                               float* d_y, int y_row_stride, int M, cudaStream_t stream) {
    if (M <= 0 || W.rows <= 0 || W.cols <= 0) return;
    if (swiz && y_row_stride == W.rows && (W.rows % 16) == 0 && (W.cols % 256) == 0) {
        Q6KMultiTarget tgt{};
        tgt.s0  = *swiz;
        tgt.y0  = d_y;
        tgt.rt0 = W.rows >> 4;
        launch_q6k_multi_target(tgt, d_q8, q8_row_stride, W.cols, M, stream);
    } else {
        dim3 grid((W.rows + 3) / 4, (M + 3) / 4);
        direct_q6_k_gemm_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W.data), d_q8, q8_row_stride, d_y, y_row_stride, W.rows, W.cols, M);
    }
}

// ===========================================================================
// 4. HC8 (INT8 [rows, cols] + FP16 [rows, srow] block-32 scales) x Q8_1
// ===========================================================================
// Tensor Core m16n8k32 kernel for HC8 when rows % 16 == 0 (down_hc8 [256, 8192], up_hc8 [8192, 256])
template <int MTile>
__global__ __launch_bounds__(128)
void hc8_mma_kernel(const int8_t* __restrict__ codes,
                    const uint16_t* __restrict__ scales,
                    int srow,
                    const SfQ8_1* __restrict__ q8_act,
                    int q8_row_stride,
                    float* __restrict__ y,
                    int rows, int cols, int M) {
    constexpr int kWarps   = 4;
    constexpr int kMCols   = 8 * MTile;
    constexpr int kStageKb = 16;

    pdl_wait();
    pdl_launch_dependents();
    __shared__ uint32_t smem_qs[kMCols][kStageKb][8];
    __shared__ float    smem_d[kMCols][kStageKb + 1];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int num_rt = rows >> 4;
    const int num_kb = cols >> 5;
    const int rt     = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int m_base = static_cast<int>(blockIdx.y) * kMCols;

    float acc[MTile][4];
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    for (int kb0 = 0; kb0 < num_kb; kb0 += kStageKb) {
        const int kb_len = min(kStageKb, num_kb - kb0);
        const int total_items = kMCols * kb_len;
        for (int idx = tid; idx < total_items; idx += kWarps * 32) {
            const int mc = idx / kb_len;
            const int kl = idx - mc * kb_len;
            const int m_abs = m_base + mc;
            if (m_abs < M) {
                const SfQ8_1& b = q8_act[static_cast<size_t>(m_abs) * q8_row_stride + kb0 + kl];
                const uint4 qlo = *reinterpret_cast<const uint4*>(&b.qs[0]);
                const uint4 qhi = *reinterpret_cast<const uint4*>(&b.qs[4]);
                smem_qs[mc][kl][0] = qlo.x; smem_qs[mc][kl][1] = qlo.y;
                smem_qs[mc][kl][2] = qlo.z; smem_qs[mc][kl][3] = qlo.w;
                smem_qs[mc][kl][4] = qhi.x; smem_qs[mc][kl][5] = qhi.y;
                smem_qs[mc][kl][6] = qhi.z; smem_qs[mc][kl][7] = qhi.w;
                smem_d[mc][kl]     = b.d;
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) smem_qs[mc][kl][w] = 0u;
                smem_d[mc][kl] = 0.0f;
            }
        }
        __syncthreads();

        if (rt < num_rt) {
            const int r0 = rt * 16 + g;
            const int r1 = r0 + 8;
            const uint32_t* row0_w = reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(r0) * cols);
            const uint32_t* row1_w = reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(r1) * cols);
            const uint16_t* sc0_p  = scales + static_cast<size_t>(r0) * srow;
            const uint16_t* sc1_p  = scales + static_cast<size_t>(r1) * srow;

            for (int kl = 0; kl < kb_len; ++kl) {
                const int kb = kb0 + kl;
                const uint32_t a0 = row0_w[kb * 8 + t];
                const uint32_t a1 = row1_w[kb * 8 + t];
                const uint32_t a2 = row0_w[kb * 8 + 4 + t];
                const uint32_t a3 = row1_w[kb * 8 + 4 + t];
                const float dw0   = fp16_bits_to_f32(sc0_p[kb]);
                const float dw1   = fp16_bits_to_f32(sc1_p[kb]);

                #pragma unroll
                for (int mt = 0; mt < MTile; ++mt) {
                    const int col_base = 8 * mt;
                    const uint32_t b0 = smem_qs[col_base + g][kl][t];
                    const uint32_t b1 = smem_qs[col_base + g][kl][4 + t];
                    const float dx0   = smem_d[col_base + 2 * t][kl];
                    const float dx1   = smem_d[col_base + 2 * t + 1][kl];

                    int32_t d_i32[4];
                    mma_s8_m16n8k32_zero(d_i32, a0, a1, a2, a3, b0, b1);

                    acc[mt][0] += static_cast<float>(d_i32[0]) * (dw0 * dx0);
                    acc[mt][1] += static_cast<float>(d_i32[1]) * (dw0 * dx1);
                    acc[mt][2] += static_cast<float>(d_i32[2]) * (dw1 * dx0);
                    acc[mt][3] += static_cast<float>(d_i32[3]) * (dw1 * dx1);
                }
            }
        }
        __syncthreads();
    }

    if (rt < num_rt) {
        const int r0 = rt * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int mt = 0; mt < MTile; ++mt) {
            const int m0 = m_base + 8 * mt + 2 * t;
            const int m1 = m0 + 1;
            if (m0 < M) {
                y[static_cast<size_t>(m0) * rows + r0] = acc[mt][0];
                y[static_cast<size_t>(m0) * rows + r1] = acc[mt][2];
            }
            if (m1 < M) {
                y[static_cast<size_t>(m1) * rows + r0] = acc[mt][1];
                y[static_cast<size_t>(m1) * rows + r1] = acc[mt][3];
            }
        }
    }
}

// Small-row / arbitrary-row HC8 CTA-per-(row, m) kernel (e.g. inj_hc8 [4, 8192] uses 8 warps across K!)
__global__ void hc8_small_rows_kernel(const int8_t* __restrict__ codes,
                                      const uint16_t* __restrict__ scales,
                                      int srow,
                                      const SfQ8_1* __restrict__ q8_act,
                                      int q8_row_stride,
                                      float* __restrict__ y,
                                      int rows, int cols, int M) {
    __shared__ float warp_sums[8];
    const int row  = static_cast<int>(blockIdx.x);
    const int m    = static_cast<int>(blockIdx.y);
    if (row >= rows || m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_kb = cols >> 5;

    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(row) * cols);
    const uint16_t* s_row = scales + static_cast<size_t>(row) * srow;
    const SfQ8_1*   x_row = q8_act + static_cast<size_t>(m) * q8_row_stride;

    float sum = 0.0f;
    // 256 threads = 32 blocks of 8 words per step!
    const int blk_in_step = tid >> 3; // 0..31
    const int word_in_blk = tid & 7;  // 0..7
    for (int kb_base = 0; kb_base < num_kb; kb_base += 32) {
        const int kb = kb_base + blk_in_step;
        if (kb < num_kb) {
            const int32_t qw = static_cast<int32_t>(w_row[kb * 8 + word_in_blk]);
            const int32_t qx = static_cast<int32_t>(x_row[kb].qs[word_in_blk]);
            const float   dw = fp16_bits_to_f32(s_row[kb]);
            sum += (dw * x_row[kb].d) * static_cast<float>(__dp4a(qw, qx, 0));
        }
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
}

static void launch_hc8_with_prequant(const LinearWeight& W, const SfQ8_1* d_q8, int q8_row_stride,
                                     float* d_y, int M, cudaStream_t stream) {
    if (M <= 0 || W.rows <= 0 || W.cols <= 0) return;
    if ((W.rows % 16) == 0 && W.rows >= 32) {
        const int num_rt = W.rows >> 4;
        if (M <= 8) {
            dim3 grid((num_rt + 3) / 4, 1);
            hc8_mma_kernel<1><<<grid, 128, 0, stream>>>(
                static_cast<const int8_t*>(W.data), W.hc8_scale, W.srow, d_q8, q8_row_stride, d_y, W.rows, W.cols, M);
        } else if (M <= 16) {
            dim3 grid((num_rt + 3) / 4, 1);
            hc8_mma_kernel<2><<<grid, 128, 0, stream>>>(
                static_cast<const int8_t*>(W.data), W.hc8_scale, W.srow, d_q8, q8_row_stride, d_y, W.rows, W.cols, M);
        } else {
            dim3 grid((num_rt + 3) / 4, (M + 31) / 32);
            hc8_mma_kernel<4><<<grid, 128, 0, stream>>>(
                static_cast<const int8_t*>(W.data), W.hc8_scale, W.srow, d_q8, q8_row_stride, d_y, W.rows, W.cols, M);
        }
    } else {
        dim3 grid(W.rows, M);
        hc8_small_rows_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const int8_t*>(W.data), W.hc8_scale, W.srow, d_q8, q8_row_stride, d_y, W.rows, W.cols, M);
    }
}

// ===========================================================================
// 5. BF16 Linear Kernels (Exact 17-bit hi+lo sm_121a BF16 Tensor Core MMA + Fast Small-M GEMV)
// ===========================================================================
// Multi-warp GEMV for M <= 4 (8 elements per uint4 load, full 48-SM parallelism even for rows=1..256!)
__global__ void bf16_gemv_multi_m_kernel(const uint16_t* __restrict__ w_bf16,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int rows, int cols, int M,
                                         int warps_per_row) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float smem_red[8 * 4];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int rows_per_cta = (static_cast<int>(blockDim.x) >> 5) / warps_per_row;
    const int local_row    = warp / warps_per_row;
    const int sub_warp_k   = warp % warps_per_row;
    const int row          = static_cast<int>(blockIdx.x) * rows_per_cta + local_row;
    const int m0           = static_cast<int>(blockIdx.y) * 4;
    if (row >= rows) return;

    const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * cols;
    const int vec8_cols   = cols >> 3;
    const int k_stride    = warps_per_row * 32;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (int v_idx = sub_warp_k * 32 + lane; v_idx < vec8_cols; v_idx += k_stride) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + v_idx * 8);
        const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
        const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16));
        const float w2 = bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
        const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16));
        const float w4 = bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu));
        const float w5 = bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16));
        const float w6 = bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu));
        const float w7 = bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16));

        auto dot8 = [&](int m_idx) -> float {
            const float4 x_lo = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m_idx) * cols + v_idx * 8);
            const float4 x_hi = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m_idx) * cols + v_idx * 8 + 4);
            return (w0 * x_lo.x + w1 * x_lo.y + w2 * x_lo.z + w3 * x_lo.w)
                 + (w4 * x_hi.x + w5 * x_hi.y + w6 * x_hi.z + w7 * x_hi.w);
        };
        if (m0 + 0 < M) s0 += dot8(m0 + 0);
        if (m0 + 1 < M) s1 += dot8(m0 + 1);
        if (m0 + 2 < M) s2 += dot8(m0 + 2);
        if (m0 + 3 < M) s3 += dot8(m0 + 3);
    }

    // Scalar tail if cols % 8 != 0
    for (int k = vec8_cols * 8 + sub_warp_k * 32 + lane; k < cols; k += k_stride) {
        const float wk = bf16_bits_to_f32(w_row[k]);
        if (m0 + 0 < M) s0 += wk * x[static_cast<size_t>(m0 + 0) * cols + k];
        if (m0 + 1 < M) s1 += wk * x[static_cast<size_t>(m0 + 1) * cols + k];
        if (m0 + 2 < M) s2 += wk * x[static_cast<size_t>(m0 + 2) * cols + k];
        if (m0 + 3 < M) s3 += wk * x[static_cast<size_t>(m0 + 3) * cols + k];
    }

    s0 = warp_reduce_sum(s0);
    if (m0 + 1 < M) s1 = warp_reduce_sum(s1);
    if (m0 + 2 < M) s2 = warp_reduce_sum(s2);
    if (m0 + 3 < M) s3 = warp_reduce_sum(s3);

    if (warps_per_row == 1) {
        if (lane == 0) {
            if (m0 + 0 < M) y[static_cast<size_t>(m0 + 0) * rows + row] = s0;
            if (m0 + 1 < M) y[static_cast<size_t>(m0 + 1) * rows + row] = s1;
            if (m0 + 2 < M) y[static_cast<size_t>(m0 + 2) * rows + row] = s2;
            if (m0 + 3 < M) y[static_cast<size_t>(m0 + 3) * rows + row] = s3;
        }
    } else {
        if (lane == 0) {
            float* slot = smem_red + (local_row * warps_per_row + sub_warp_k) * 4;
            slot[0] = s0; slot[1] = s1; slot[2] = s2; slot[3] = s3;
        }
        __syncthreads();
        if (sub_warp_k == 0 && lane == 0) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (int w = 0; w < warps_per_row; ++w) {
                const float* slot = smem_red + (local_row * warps_per_row + w) * 4;
                t0 += slot[0]; t1 += slot[1]; t2 += slot[2]; t3 += slot[3];
            }
            if (m0 + 0 < M) y[static_cast<size_t>(m0 + 0) * rows + row] = t0;
            if (m0 + 1 < M) y[static_cast<size_t>(m0 + 1) * rows + row] = t1;
            if (m0 + 2 < M) y[static_cast<size_t>(m0 + 2) * rows + row] = t2;
            if (m0 + 3 < M) y[static_cast<size_t>(m0 + 3) * rows + row] = t3;
        }
    }
}

// Use the existing low-then-high BF16 order on pre-swizzled fragments.
// Stage several K steps before the dependent MMA chain starts.
__device__ __forceinline__ uint4 pack_draft_bf16(float4 v) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    const float2 a0 = __bfloat1622float2(a), b0 = __bfloat1622float2(b);
    const __nv_bfloat162 c = __floats2bfloat162_rn(v.x - a0.x, v.y - a0.y);
    const __nv_bfloat162 d = __floats2bfloat162_rn(v.z - b0.x, v.w - b0.y);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b),
                      *reinterpret_cast<const uint32_t*>(&c), *reinterpret_cast<const uint32_t*>(&d));
}

template<int MT>
__global__ __launch_bounds__(32)
void draft_bf16_mma8_kernel(const uint4* __restrict__ w, const float* __restrict__ x,
                            float* __restrict__ y, int cols, int M) {
    pdl_wait();
    pdl_launch_dependents();
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int c = lane & 3;
    float acc[MT][4] = {};
    // The draft cache only accepts K=2048. Bound the activation staging
    // to 16 fragments per lane while sharing W across both token tiles.
    constexpr int steps = 16 / MT;
    for (int base = 0; base < cols / 16; base += steps) {
        uint4 w4[steps], x4[MT][steps];
        #pragma unroll
        for (int i = 0; i < steps; ++i) {
            const int kb = base + i;
            const int k = kb * 16 + c * 4;
            w4[i] = w[(blockIdx.x * (cols / 16) + kb) * 32 + lane];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int m = min(mt * 8 + g, M - 1);
                x4[mt][i] = pack_draft_bf16(*reinterpret_cast<const float4*>(x + m * cols + k));
            }
        }
        #pragma unroll
        for (int i = 0; i < steps; ++i) {
            const uint4 a = w4[i];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint4 b = x4[mt][i];
                mma_bf16_m16n8k16(acc[mt], a.x, a.y, a.z, a.w, b.z, b.w);
                mma_bf16_m16n8k16(acc[mt], a.x, a.y, a.z, a.w, b.x, b.y);
            }
        }
    }
    const int r = blockIdx.x * 16 + g;
    const int rows = gridDim.x * 16;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int m = 8 * mt + 2 * c + i;
            if (m < M) {
                y[m * rows + r] = acc[mt][i];
                y[m * rows + r + 8] = acc[mt][i + 2];
            }
        }
    }
}

// Blackwell sm_121a 17-bit (hi + lo BF16 residual) Tensor Core GEMM for M >= 5 (rows % 16 == 0, cols % 16 == 0)
template <int MTile, int Warps = (MTile == 1 ? 1 : 4)>
__global__ __launch_bounds__(128)
void bf16_mma_hilo_kernel(const uint16_t* __restrict__ w_bf16,
                          const float* __restrict__ x,
                          float* __restrict__ y,
                          int rows, int cols, int M) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int kWarps  = Warps;
    constexpr int kMCols  = 8 * MTile;
    constexpr int kStageK = 64; // 64 cols = 4 k16 steps

    // Store packed bf16x2 words for hi and lo parts of X: [kMCols][kStageK / 2]
    __shared__ uint32_t smem_x_hi[kMCols][kStageK / 2 + 1];
    __shared__ uint32_t smem_x_lo[kMCols][kStageK / 2 + 1];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int c    = lane & 3;  // 0..3

    const int num_rt = (rows + 15) >> 4;
    int cta_x = static_cast<int>(blockIdx.x);
    int cta_y = static_cast<int>(blockIdx.y);
    if (gridDim.y > 1) {
        constexpr int kBandX = 64;
        const int linear  = cta_y * static_cast<int>(gridDim.x) + cta_x;
        const int band_id = linear / (kBandX * static_cast<int>(gridDim.y));
        const int rem     = linear % (kBandX * static_cast<int>(gridDim.y));
        const int band_w  = min(kBandX, static_cast<int>(gridDim.x) - band_id * kBandX);
        if (band_w > 0) {
            cta_y = rem / band_w;
            cta_x = band_id * kBandX + (rem % band_w);
        }
    }
    const int rt     = cta_x * kWarps + warp;
    const int m_base = cta_y * kMCols;

    float acc[MTile][4];
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    auto pack_bf2 = [](float a, float b, uint32_t& hi_out, uint32_t& lo_out) {
        const __nv_bfloat162 bhi = __floats2bfloat162_rn(a, b);
        const float2 fhi = __bfloat1622float2(bhi);
        const __nv_bfloat162 blo = __floats2bfloat162_rn(a - fhi.x, b - fhi.y);
        hi_out = *reinterpret_cast<const uint32_t*>(&bhi);
        lo_out = *reinterpret_cast<const uint32_t*>(&blo);
    };

    // One warp per 16 x 8 output tile distributes the 256-row router
    // and small draft projections across more SMs. Issue independent loads
    // for a 256-column span, preserving the original low-then-high order.
    if constexpr (MTile == 1 && Warps == 1) {
        if (rt >= num_rt) return;
        const int r0 = rt * 16 + g;
        const int r1 = r0 + 8;
        constexpr int steps = 16;
        const int m = min(m_base + g, M - 1);
        for (int base = 0; base < cols; base += steps * 16) {
            uint2 w0[steps], w1[steps];
            float4 xv[steps];
            #pragma unroll
            for (int i = 0; i < steps; ++i) {
                const int k = base + i * 16 + 4 * c;
                w0[i] = *reinterpret_cast<const uint2*>(w_bf16 + r0 * cols + k);
                w1[i] = *reinterpret_cast<const uint2*>(w_bf16 + r1 * cols + k);
                xv[i] = *reinterpret_cast<const float4*>(x + m * cols + k);
            }
            #pragma unroll
            for (int i = 0; i < steps; ++i) {
                const float4 v = xv[i];
                uint32_t hi0, hi1, lo0, lo1;
                pack_bf2(v.x, v.y, hi0, lo0);
                pack_bf2(v.z, v.w, hi1, lo1);
                mma_bf16_m16n8k16(acc[0], w0[i].x, w1[i].x, w0[i].y, w1[i].y, lo0, lo1);
                mma_bf16_m16n8k16(acc[0], w0[i].x, w1[i].x, w0[i].y, w1[i].y, hi0, hi1);
            }
        }
    } else {
        for (int k0 = 0; k0 < cols; k0 += kStageK) {
            const int k_len = min(kStageK, cols - k0);
            const int pairs = k_len >> 1;
            const int total_pairs = kMCols * pairs;

            for (int idx = tid; idx < total_pairs; idx += kWarps * 32) {
                const int mc = idx / pairs;
                const int kp = idx - mc * pairs;
                const int m_abs = m_base + mc;
                if (m_abs < M) {
                    const float2 xv = *reinterpret_cast<const float2*>(x + static_cast<size_t>(m_abs) * cols + k0 + 2 * kp);
                    uint32_t hi_w, lo_w;
                    pack_bf2(xv.x, xv.y, hi_w, lo_w);
                    smem_x_hi[mc][kp] = hi_w;
                    smem_x_lo[mc][kp] = lo_w;
                } else {
                    smem_x_hi[mc][kp] = 0u;
                    smem_x_lo[mc][kp] = 0u;
                }
            }
            __syncthreads();

            if (rt < num_rt) {
                const int r0 = rt * 16 + g;
                const int r1 = r0 + 8;
                const uint16_t* w0 = (r0 < rows) ? (w_bf16 + static_cast<size_t>(r0) * cols + k0) : nullptr;
                const uint16_t* w1 = (r1 < rows) ? (w_bf16 + static_cast<size_t>(r1) * cols + k0) : nullptr;

                for (int ks = 0; ks < k_len; ks += 16) {
                    const uint2 a_g  = w0 ? (*reinterpret_cast<const uint2*>(w0 + ks + 4 * c)) : make_uint2(0u, 0u);
                    const uint2 a_g8 = w1 ? (*reinterpret_cast<const uint2*>(w1 + ks + 4 * c)) : make_uint2(0u, 0u);
                    const int kp_base = (ks >> 1) + 2 * c;

                    #pragma unroll
                    for (int mt = 0; mt < MTile; ++mt) {
                        const int col_g = 8 * mt + g;
                        const uint32_t bhi0 = smem_x_hi[col_g][kp_base];
                        const uint32_t bhi1 = smem_x_hi[col_g][kp_base + 1];
                        const uint32_t blo0 = smem_x_lo[col_g][kp_base];
                        const uint32_t blo1 = smem_x_lo[col_g][kp_base + 1];

                        mma_bf16_m16n8k16(acc[mt], a_g.x, a_g8.x, a_g.y, a_g8.y, blo0, blo1);
                        mma_bf16_m16n8k16(acc[mt], a_g.x, a_g8.x, a_g.y, a_g8.y, bhi0, bhi1);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (rt < num_rt) {
        const int r0 = rt * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int mt = 0; mt < MTile; ++mt) {
            const int m0 = m_base + 8 * mt + 2 * c;
            const int m1 = m0 + 1;
            if (m0 < M) {
                if (r0 < rows) y[static_cast<size_t>(m0) * rows + r0] = acc[mt][0];
                if (r1 < rows) y[static_cast<size_t>(m0) * rows + r1] = acc[mt][2];
            }
            if (m1 < M) {
                if (r0 < rows) y[static_cast<size_t>(m1) * rows + r0] = acc[mt][1];
                if (r1 < rows) y[static_cast<size_t>(m1) * rows + r1] = acc[mt][3];
            }
        }
    }
}

// Fast Multi-Row-Fused Small-N BF16 Kernel (e.g. W.rows <= 8 like inj_bf16 [4, 8192] at M >= 5!):
// 1 CTA (256 threads) per token m computes ALL rows 0..rows-1 simultaneously in 1 pass over x[m, 0..cols-1]!
// W (<= 128 KiB) sits 100% hot in L1/L2 while x[m] is read ONCE!
__global__ __launch_bounds__(256)
void bf16_small_rows_fused_m_kernel(const uint16_t* __restrict__ w_bf16,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    int rows, int cols, int M) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float smem_warp[8][8]; // [warp][row <= 8]
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* xm = x + static_cast<size_t>(m) * cols;
    float acc[8] = {0,0,0,0,0,0,0,0};

    const int vec4_cols = cols >> 2;
    for (int v = tid; v < vec4_cols; v += 256) {
        const float4 xv = *reinterpret_cast<const float4*>(xm + v * 4);
        for (int r = 0; r < rows; ++r) {
            const uint2 wv = *reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(r) * cols + v * 4);
            acc[r] += bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) * xv.x
                    + bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16))     * xv.y
                    + bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) * xv.z
                    + bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16))     * xv.w;
        }
    }
    for (int r = 0; r < rows; ++r) {
        float s = warp_reduce_sum(acc[r]);
        if (lane == 0) smem_warp[warp][r] = s;
    }
    __syncthreads();
    if (tid < rows) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += smem_warp[w][tid];
        y[static_cast<size_t>(m) * rows + tid] = total;
    }
}

void launch_bf16_linear(const LinearWeight& W, const float* d_x, float* d_y, int M,
                        cudaStream_t stream, int reference_rows) {
    const int shape = reference_rows > 0 ? reference_rows : M;
    if (M <= 0 || W.rows <= 0 || W.cols <= 0) return;
    if (W.rows <= 8 && (W.cols % 4) == 0 && shape >= 4) {
        launch_pdl(M, 256, stream, bf16_small_rows_fused_m_kernel,
            static_cast<const uint16_t*>(W.data), d_x, d_y, W.rows, W.cols, M);
        return;
    }
    if (shape >= 5 && W.rows >= 64 && (W.rows % 16) == 0 && (W.cols % 16) == 0) {
        const int num_rt = W.rows >> 4;
        if (W.rows >= 512 && (num_rt % 4) == 0 && M > 8 && M <= 16) {
            // Avoid 2x weight reads for M=9..16 (Layer-1 PLE key/value) while keeping
            // zero-smem 1-warp tiles for M <= 8.
            if (W.rows <= 2048) {
                launch_pdl(dim3(num_rt / 2, 1), 64, stream, bf16_mma_hilo_kernel<2, 2>,
                    static_cast<const uint16_t*>(W.data), d_x, d_y, W.rows, W.cols, M);
            } else {
                launch_pdl(dim3(num_rt / 4, 1), 128, stream, bf16_mma_hilo_kernel<2, 4>,
                    static_cast<const uint16_t*>(W.data), d_x, d_y, W.rows, W.cols, M);
            }
        } else if ((W.cols % 256) == 0 && (shape <= 32 || (shape <= 256 && W.rows <= 512))) {
            dim3 grid(num_rt, (M + 7) / 8);
            launch_pdl(grid, 32, stream, bf16_mma_hilo_kernel<1, 1>,
                static_cast<const uint16_t*>(W.data), d_x, d_y, W.rows, W.cols, M);
        } else {
            dim3 grid((num_rt + 3) / 4, (M + 31) / 32);
            launch_pdl(grid, 128, stream, bf16_mma_hilo_kernel<4, 4>,
                static_cast<const uint16_t*>(W.data), d_x, d_y, W.rows, W.cols, M);
        }
    } else {
        int warps_per_row = 1;
        if (W.rows <= 8) warps_per_row = 8;
        else if (W.rows <= 64) warps_per_row = 4;
        else if (W.rows <= 256) warps_per_row = 2;

        constexpr int kBlockWarps = 8;
        const int rows_per_cta = kBlockWarps / warps_per_row;
        dim3 grid((W.rows + rows_per_cta - 1) / rows_per_cta, (M + 3) / 4);
        launch_pdl(grid, kBlockWarps * 32, stream, bf16_gemv_multi_m_kernel,
            static_cast<const uint16_t*>(W.data), d_x, d_y, W.rows, W.cols, M, warps_per_row);
    }
}

// ===========================================================================
// 6. NVFP4_PLANES (Type 45, DFlash2) Blackwell sm_121a FP16 Tensor Core & GEMV Kernels
// ===========================================================================
// Fast M <= 2 warp-per-row hardware cvt.rn.f16x2.e2m1x2 streaming kernel
__global__ void nvfp4_planes_gemv_kernel(const uint8_t* __restrict__ base_ptr,
                                         const float* __restrict__ d_scale_ptr,
                                         float h_scale,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int rows, int cols, int M) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int kWarps = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (row >= rows) return;

    const float global_scale = d_scale_ptr ? (*d_scale_ptr) : h_scale;
    const uint8_t* row_codes = base_ptr + static_cast<size_t>(row) * (cols >> 1);
    const uint8_t* scales_base = base_ptr + static_cast<size_t>(rows) * (cols >> 1);

    float s0 = 0.0f, s1 = 0.0f;

    // 32 lanes * 8 FP4 values (4 bytes = uint32_t) = 256 cols per step!
    // If cols % 256 != 0 (e.g. cols % 64 == 0), step by 64 (8 lanes active or 2 bytes/lane -> 128, or 1 uint32 per lane up to cols/8)
    const int n_words = cols >> 3; // cols / 8 (since cols % 64 == 0, n_words % 8 == 0)
    for (int w_idx = lane; w_idx < n_words; w_idx += 32) {
        const int k_base = w_idx * 8;
        const int grp    = k_base >> 4; // k / 16
        const float sc   = ue4m3_to_f32(scales_base[nvfp4_planes_scale_index(row, grp, cols)]);
        const uint32_t raw4 = ld_cs_u32(row_codes + w_idx * 4);

        uint32_t f16x2[4];
        cvt_e2m1x8_to_f16x2(raw4, f16x2);

        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[0]));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[1]));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[2]));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[3]));

        const float4 x0_lo = *reinterpret_cast<const float4*>(x + k_base);
        const float4 x0_hi = *reinterpret_cast<const float4*>(x + k_base + 4);
        s0 += sc * ((p0.x * x0_lo.x + p0.y * x0_lo.y + p1.x * x0_lo.z + p1.y * x0_lo.w) +
                    (p2.x * x0_hi.x + p2.y * x0_hi.y + p3.x * x0_hi.z + p3.y * x0_hi.w));

        if (M > 1) {
            const float4 x1_lo = *reinterpret_cast<const float4*>(x + cols + k_base);
            const float4 x1_hi = *reinterpret_cast<const float4*>(x + cols + k_base + 4);
            s1 += sc * ((p0.x * x1_lo.x + p0.y * x1_lo.y + p1.x * x1_lo.z + p1.y * x1_lo.w) +
                        (p2.x * x1_hi.x + p2.y * x1_hi.y + p3.x * x1_hi.z + p3.y * x1_hi.w));
        }
    }

    s0 = warp_reduce_sum(s0);
    if (M > 1) s1 = warp_reduce_sum(s1);
    if (lane == 0) {
        y[row] = s0 * global_scale;
        if (M > 1) y[rows + row] = s1 * global_scale;
    }
}

// Blackwell sm_121a FP16 Tensor Core GEMM (m16n8k16) for NVFP4_PLANES (M >= 3, e.g. B=8 DFlash2 & prefill!)
// Uses dynamic per-stage FP32 power-of-two/max scaling on X so FP16 activations never overflow/underflow!
template <int MTile>
__global__ __launch_bounds__(128, 2)
void nvfp4_planes_mma_kernel(const uint8_t* __restrict__ base_ptr,
                             const float* __restrict__ d_scale_ptr,
                             float h_scale,
                             const float* __restrict__ x,
                             float* __restrict__ y,
                             int rows, int cols, int M) {
    constexpr int kWarps  = 4;
    constexpr int kMCols  = 8 * MTile;
    constexpr int kStageK = 64; // 64 cols = 4 groups of 16

    __shared__ uint32_t smem_x_f16x2[kMCols][kStageK / 2 + 1];
    __shared__ float    smem_x_scale[kMCols];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int c    = lane & 3;  // 0..3

    const int num_rt = (rows + 15) >> 4;
    int cta_x = static_cast<int>(blockIdx.x);
    int cta_y = static_cast<int>(blockIdx.y);
    if (gridDim.y > 1) {
        constexpr int kBandX = 64;
        const int linear  = cta_y * static_cast<int>(gridDim.x) + cta_x;
        const int band_id = linear / (kBandX * static_cast<int>(gridDim.y));
        const int rem     = linear % (kBandX * static_cast<int>(gridDim.y));
        const int band_w  = min(kBandX, static_cast<int>(gridDim.x) - band_id * kBandX);
        if (band_w > 0) {
            cta_y = rem / band_w;
            cta_x = band_id * kBandX + (rem % band_w);
        }
    }
    const int rt     = cta_x * kWarps + warp;
    const int m_base = cta_y * kMCols;

    const float global_scale = d_scale_ptr ? (*d_scale_ptr) : h_scale;
    const uint8_t* scales_base = base_ptr + static_cast<size_t>(rows) * (cols >> 1);

    pdl_wait();
    pdl_launch_dependents();
    float acc[MTile][4];
    #pragma unroll
    for (int mt = 0; mt < MTile; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    for (int k0 = 0; k0 < cols; k0 += kStageK) {
        // Compute per-token max over this 64-element slice so FP16 never overflows even for huge activations!
        for (int mc = warp; mc < kMCols; mc += kWarps) {
            const int m_abs = m_base + mc;
            float amax = 0.0f;
            if (m_abs < M) {
                const float2 v = *reinterpret_cast<const float2*>(x + static_cast<size_t>(m_abs) * cols + k0 + 2 * lane);
                amax = fmaxf(fabsf(v.x), fabsf(v.y));
            }
            amax = warp_reduce_max(amax);
            const float sc_x  = (amax > 0.0f) ? (amax * (1.0f / 2048.0f)) : 1.0f;
            const float inv_x = (amax > 0.0f) ? (2048.0f / amax) : 0.0f;
            if (lane == 0) smem_x_scale[mc] = sc_x;
            if (m_abs < M) {
                const float2 v = *reinterpret_cast<const float2*>(x + static_cast<size_t>(m_abs) * cols + k0 + 2 * lane);
                const __half2_raw h2r = __floats2half2_rn(v.x * inv_x, v.y * inv_x);
                smem_x_f16x2[mc][lane] = static_cast<uint32_t>(h2r.x) | (static_cast<uint32_t>(h2r.y) << 16);
            } else {
                smem_x_f16x2[mc][lane] = 0u;
            }
        }
        __syncthreads();

        if (rt < num_rt) {
            const int r0 = rt * 16 + g;
            const int r1 = r0 + 8;
            const uint8_t* w0 = base_ptr + static_cast<size_t>(r0) * (cols >> 1) + (k0 >> 1);
            const uint8_t* w1 = base_ptr + static_cast<size_t>(r1) * (cols >> 1) + (k0 >> 1);

            float stage_acc[MTile][4];
            #pragma unroll
            for (int mt = 0; mt < MTile; ++mt) {
                stage_acc[mt][0] = stage_acc[mt][1] = stage_acc[mt][2] = stage_acc[mt][3] = 0.0f;
            }

            #pragma unroll
            for (int gs = 0; gs < 4; ++gs) {
                const int grp = (k0 >> 4) + gs;
                const uint32_t hsw0 = dup_fp16_scale_u32(ue4m3_to_f32(scales_base[nvfp4_planes_scale_index(r0, grp, cols)]));
                const uint32_t hsw1 = dup_fp16_scale_u32(ue4m3_to_f32(scales_base[nvfp4_planes_scale_index(r1, grp, cols)]));

                // 16 elements = 8 bytes per row; lane c in 0..3 reads 2 bytes (4 FP4 elements: 4*c .. 4*c+3)
                const uint16_t raw0 = *reinterpret_cast<const uint16_t*>(w0 + gs * 8 + 2 * c);
                const uint16_t raw1 = *reinterpret_cast<const uint16_t*>(w1 + gs * 8 + 2 * c);
                const uint32_t raw_both = static_cast<uint32_t>(raw0) | (static_cast<uint32_t>(raw1) << 16);

                uint32_t f16x2[4];
                cvt_e2m1x8_to_f16x2(raw_both, f16x2);

                const uint32_t a0 = scale_f16x2_u32(f16x2[0], hsw0); // row g,   (4c, 4c+1)
                const uint32_t a2 = scale_f16x2_u32(f16x2[1], hsw0); // row g,   (4c+2, 4c+3)
                const uint32_t a1 = scale_f16x2_u32(f16x2[2], hsw1); // row g+8, (4c, 4c+1)
                const uint32_t a3 = scale_f16x2_u32(f16x2[3], hsw1); // row g+8, (4c+2, 4c+3)

                const int kp_base = gs * 8 + 2 * c;
                #pragma unroll
                for (int mt = 0; mt < MTile; ++mt) {
                    const int col_g = 8 * mt + g;
                    const uint32_t b0 = smem_x_f16x2[col_g][kp_base];
                    const uint32_t b1 = smem_x_f16x2[col_g][kp_base + 1];
                    mma_f16_m16n8k16(stage_acc[mt], a0, a1, a2, a3, b0, b1);
                }
            }

            #pragma unroll
            for (int mt = 0; mt < MTile; ++mt) {
                const float sx0 = smem_x_scale[8 * mt + 2 * c];
                const float sx1 = smem_x_scale[8 * mt + 2 * c + 1];
                acc[mt][0] += stage_acc[mt][0] * sx0;
                acc[mt][1] += stage_acc[mt][1] * sx1;
                acc[mt][2] += stage_acc[mt][2] * sx0;
                acc[mt][3] += stage_acc[mt][3] * sx1;
            }
        }
        __syncthreads();
    }

    if (rt < num_rt) {
        const int r0 = rt * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int mt = 0; mt < MTile; ++mt) {
            const int m0 = m_base + 8 * mt + 2 * c;
            const int m1 = m0 + 1;
            if (m0 < M) {
                y[static_cast<size_t>(m0) * rows + r0] = acc[mt][0] * global_scale;
                y[static_cast<size_t>(m0) * rows + r1] = acc[mt][2] * global_scale;
            }
            if (m1 < M) {
                y[static_cast<size_t>(m1) * rows + r0] = acc[mt][1] * global_scale;
                y[static_cast<size_t>(m1) * rows + r1] = acc[mt][3] * global_scale;
            }
        }
    }
}

// One block per (64 columns, eight tokens). Lay out [kb][mt][group][lane]
// so that each projection can reuse the same coalesced MMA B fragments.
__global__ void planes_pack8_kernel(const float* __restrict__ x, uint32_t* __restrict__ packed,
                                    float* __restrict__ scales, int cols, int M,
                                    const float* __restrict__ up) {
    pdl_wait();
    pdl_launch_dependents();
    const int warp = threadIdx.x >> 5;
    const int m = blockIdx.y * 8 + warp;
    const int lane = threadIdx.x & 31;
    const int kb = blockIdx.x;
    const int stage = kb * gridDim.y + blockIdx.y;
    const int offset = min(m, M - 1) * cols + kb * 64 + 2 * lane;
    float2 v = *reinterpret_cast<const float2*>(x + offset);
    if (up) {
        const float2 u = *reinterpret_cast<const float2*>(up + offset);
        v = make_float2(fast_silu(v.x) * u.x, fast_silu(v.y) * u.y);
    }
    const float amax = warp_reduce_max(fmaxf(fabsf(v.x), fabsf(v.y)));
    const float inv = amax > 0.0f ? 2048.0f / amax : 0.0f;
    if (lane == 0) scales[stage * 8 + warp] = amax > 0.0f ? amax * (1.0f / 2048.0f) : 1.0f;
    const __half2_raw h = __floats2half2_rn(v.x * inv, v.y * inv);
    const int idx = stage * 256 + (lane >> 3) * 64 + warp * 8 + (lane & 7);
    packed[idx] = static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

__device__ __forceinline__ uint32_t planes_scale_pair(uint32_t raw) {
    const uint32_t s = raw & 127u;
    const uint16_t dup = s == 127u ? 0u : s * 0x101u;
    uint32_t result;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(dup));
    return result;
}

// One warp per output tile avoids a CTA rendezvous for the small K/V
// projections. Keep the 64-column accumulation boundary of the tiled path.
struct PlaneOutput {
    const uint8_t* w;
    const float* scale;
    float* y;
    float multiplier;
    int rows;
};

template<int MT>
__device__ __forceinline__ void planes_step(float (&tile)[MT][4], const uint2* packed,
                                             int kb, int group, uint4 a) {
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const uint2 b = packed[(kb * MT + mt) * 128 + group * 32 + (threadIdx.x & 31)];
        mma_f16_m16n8k16(tile[mt], a.x, a.y, a.z, a.w, b.x, b.y);
    }
}

__device__ __forceinline__ void planes_store(float* y, int rows, int r, int m, int M,
                                              const float* acc, float multiplier) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (m + i < M) {
            y[(m + i) * rows + r] = acc[i] * multiplier;
            y[(m + i) * rows + r + 8] = acc[i + 2] * multiplier;
        }
    }
}

template<int MT>
__global__ void planes_mma8_kernel(PlaneOutput a, PlaneOutput second, PlaneOutput third,
                                   const uint2* __restrict__ packed, const float2* __restrict__ scales,
                                   int cols, int M) {
    int row = blockIdx.x * 16;
    if (row >= a.rows) {
        row -= a.rows;
        a = second;
        if (row >= second.rows) {
            row -= second.rows;
            a = third;
        }
    }
    const uint8_t* w = a.w;
    float* y = a.y;
    const int rows = a.rows;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int r0 = row + g;
    const int r1 = r0 + 8;
    const int stride = cols >> 1;
    const uint8_t* w_scales = w + static_cast<size_t>(rows) * stride;
    const float multiplier = a.scale ? *a.scale : a.multiplier;
    pdl_wait();
    pdl_launch_dependents();
    float acc[MT][4] = {};
    #pragma unroll 4
    for (int kb = 0; kb < (cols >> 6); ++kb) {
        const uint32_t sw0 = *reinterpret_cast<const uint32_t*>(w_scales + nvfp4_planes_scale_index(r0, 4 * kb, cols));
        const uint32_t sw1 = *reinterpret_cast<const uint32_t*>(w_scales + nvfp4_planes_scale_index(r1, 4 * kb, cols));
        float tile[MT][4] = {};
        #pragma unroll
        for (int gs = 0; gs < 4; ++gs) {
            const int offset = kb * 32 + gs * 8 + 2 * c;
            const uint32_t q0 = *reinterpret_cast<const uint16_t*>(w + r0 * stride + offset);
            const uint32_t q1 = *reinterpret_cast<const uint16_t*>(w + r1 * stride + offset);
            const uint32_t s0 = planes_scale_pair(sw0 >> (8 * gs));
            const uint32_t s1 = planes_scale_pair(sw1 >> (8 * gs));
            uint32_t f[4];
            cvt_e2m1x8_to_f16x2(q0 | (q1 << 16), f);
            planes_step(tile, packed, kb, gs,
                make_uint4(scale_f16x2_u32(f[0], s0), scale_f16x2_u32(f[2], s1),
                           scale_f16x2_u32(f[1], s0), scale_f16x2_u32(f[3], s1)));
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const float2 scale = scales[(kb * MT + mt) * 4 + c];
            acc[mt][0] += tile[mt][0] * scale.x;
            acc[mt][1] += tile[mt][1] * scale.y;
            acc[mt][2] += tile[mt][2] * scale.x;
            acc[mt][3] += tile[mt][3] * scale.y;
        }
    }
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        planes_store(y, rows, r0, 8 * mt + 2 * c, M, acc[mt], multiplier);
}

__device__ __forceinline__ __half2 draft_unpack_scales(uint32_t s) {
    unsigned word;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(word) : "h"(static_cast<uint16_t>(s)));
    return *reinterpret_cast<__half2*>(&word);
}

__device__ __forceinline__ uint32_t draft_mul_scale(uint32_t pair, __half2 sc) {
    __half2 a = *reinterpret_cast<__half2*>(&pair);
    __half2 p = __hmul2(a, sc);
    return *reinterpret_cast<uint32_t*>(&p);
}

// Four warps compute independent 64-column contributions. One warp per
// token tile folds them in the same order as planes_mma8_kernel.
// A split reduction over running sums would change FP32 rounding.
template<int MT>
__device__ __forceinline__ void draft_planes_mma8_tile(
    PlaneOutput a, int row, const uint2* __restrict__ packed,
    const float2* __restrict__ scales, int cols, int M) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int r0 = row + g;
    const int rows = a.rows;
    float* y = a.y;
    const float multiplier = a.scale ? *a.scale : a.multiplier;
    const auto* w = reinterpret_cast<const uint4*>(a.w);
    const auto* sw = reinterpret_cast<const uint2*>(a.w + rows * (cols / 2));
    const int nk = cols >> 6;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int kb = warp + step * 4;
        if (kb < nk) {
            const int index = (row >> 4) * nk + kb;
            if ((lane & 7) == 0)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(w + index * 32 + lane));
            if (lane == 0)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(sw + index * 8));
        }
    }
    pdl_wait();
    pdl_launch_dependents();
    float acc[4] = {};
    constexpr int chunk = 32;
    __shared__ float4 partials[MT][chunk][32];
    for (int base = 0; base < nk; base += chunk) {
        const int end = min(nk, base + chunk);
        #pragma unroll 4
        for (int kb = base + warp; kb < end; kb += 4) {
            const int index = (row >> 4) * nk + kb;
            const uint4 q = w[index * 32 + lane];
            const uint32_t data[4] = {q.x, q.y, q.z, q.w};
            const uint2 s = sw[index * 8 + g];
            float tile[MT][4] = {};
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const __half2 s0 = draft_unpack_scales(s.x >> (pair * 16));
                const __half2 s1 = draft_unpack_scales(s.y >> (pair * 16));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int i = 2 * pair + h;
                    const __half2 a0 = h ? __high2half2(s0) : __low2half2(s0);
                    const __half2 a1 = h ? __high2half2(s1) : __low2half2(s1);
                    uint32_t f[4];
                    cvt_e2m1x8_to_f16x2(data[i], f);
                    planes_step(tile, packed, kb, i,
                        make_uint4(draft_mul_scale(f[0], a0), draft_mul_scale(f[2], a1),
                                   draft_mul_scale(f[1], a0), draft_mul_scale(f[3], a1)));
                }
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const auto& v = tile[mt];
                partials[mt][kb - base][lane] = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
        __syncthreads();
        if (warp < MT) {
            #pragma unroll 8
            for (int kb = base; kb < end; ++kb) {
                const float4 t = partials[warp][kb - base][lane];
                const float2 s = scales[(kb * MT + warp) * 4 + c];
                acc[0] += t.x * s.x;
                acc[1] += t.y * s.y;
                acc[2] += t.z * s.x;
                acc[3] += t.w * s.y;
            }
        }
        __syncthreads();
    }
    if (warp < MT) planes_store(y, rows, r0, 8 * warp + 2 * c, M, acc, multiplier);
}

template<int MT>
__global__ __launch_bounds__(128)
void draft_planes_mma8_kernel(PlaneOutput a, PlaneOutput second, PlaneOutput third,
                              const uint2* __restrict__ packed, const float2* __restrict__ scales,
                              int cols, int M) {
    int row = blockIdx.x * 16;
    if (row >= a.rows) {
        row -= a.rows;
        a = second;
        if (row >= second.rows) {
            row -= second.rows;
            a = third;
        }
    }
    draft_planes_mma8_tile<MT>(a, row, packed, scales, cols, M);
}

// One independent y-slice per (layer, K/V). All ten projections consume the
// same activation pack. Keep the original per-64-column FP32 reduction order.
struct DfKvPlanes {
    PlaneOutput output[2 * kDfLayers];
};
static_assert(sizeof(PlaneOutput) == 32 && alignof(PlaneOutput) == 8);
static_assert(offsetof(PlaneOutput, w) == 0 && offsetof(PlaneOutput, scale) == 8);
static_assert(offsetof(PlaneOutput, y) == 16 && offsetof(PlaneOutput, multiplier) == 24);
static_assert(offsetof(PlaneOutput, rows) == 28);
static_assert(sizeof(DfKvPlanes) == 320 && alignof(DfKvPlanes) == 8);

template<int MT>
__global__ __launch_bounds__(128)
void df_kv_planes_mma8_kernel(DfKvPlanes batch, const uint2* __restrict__ packed,
                               const float2* __restrict__ scales, int M) {
    draft_planes_mma8_tile<MT>(batch.output[blockIdx.y], blockIdx.x * 16,
                               packed, scales, kHiddenSize, M);
}

// Row-wise FP32 -> Scaled FP16 Activation Pre-Conversion (1 pass before high-M NVFP4_PLANES prefill GEMM!)
__global__ __launch_bounds__(256)
void quantize_row_scaled_f16_kernel(const float* __restrict__ x,
                                    uint32_t* __restrict__ out_f16x2,
                                    float* __restrict__ out_row_scale,
                                    int M, int cols) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ float smem_max[8];
    __shared__ float smem_inv;
    const int m    = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* xm = x + static_cast<size_t>(m) * cols;
    float amax = 0.0f;
    for (int k = tid * 4; k < cols; k += 256 * 4) {
        const float4 v = *reinterpret_cast<const float4*>(xm + k);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) smem_max[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float gmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, smem_max[w]);
        const float sc = (gmax > 0.0f) ? (gmax * (1.0f / 2048.0f)) : 1.0f;
        out_row_scale[m] = sc;
        smem_inv = (gmax > 0.0f) ? (2048.0f / gmax) : 0.0f;
    }
    __syncthreads();

    const float inv = smem_inv;
    uint32_t* ym = out_f16x2 + static_cast<size_t>(m) * (cols >> 1);
    for (int kp = tid * 2; kp < (cols >> 1); kp += 256 * 2) {
        const float4 v = *reinterpret_cast<const float4*>(xm + kp * 2);
        const __half2_raw h0r = __floats2half2_rn(v.x * inv, v.y * inv);
        const __half2_raw h1r = __floats2half2_rn(v.z * inv, v.w * inv);
        ym[kp]     = static_cast<uint32_t>(h0r.x) | (static_cast<uint32_t>(h0r.y) << 16);
        ym[kp + 1] = static_cast<uint32_t>(h1r.x) | (static_cast<uint32_t>(h1r.y) << 16);
    }
}

// High-TFLOPS Zero-Spill NVFP4_PLANES Prefill Kernel (BN=64 x BM=64 x BK=64: 256 threads = 4 N-warps x 2 M-warps, MTile=4 each -> 0 spills!)
// Cooperative 256-thread hardware cvt.rn.f16x2.e2m1x2 weight decode into shared memory -> 8 warps blast HMMA.16816!
__global__ __launch_bounds__(256)
void nvfp4_planes_prefill_bm64_bn64_kernel(const uint8_t* __restrict__ base_ptr,
                                           const float* __restrict__ d_scale_ptr,
                                           float h_scale,
                                           const uint32_t* __restrict__ x_f16x2,
                                           const float* __restrict__ x_row_scale,
                                           float* __restrict__ y,
                                           int rows, int cols, int M) {
    pdl_wait();
    pdl_launch_dependents();
    __shared__ uint32_t smem_w[64][33]; // 64 weight rows x 32 f16x2 (64 K-elems) = 8.25 KiB
    __shared__ uint32_t smem_x[64][33]; // 64 token  rows x 32 f16x2 (64 K-elems) = 8.25 KiB

    const int tid    = static_cast<int>(threadIdx.x); // 0..256
    const int warp   = tid >> 5;                      // 0..7
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int c      = lane & 3;
    const int warp_n = warp >> 1;                     // 0..3 (4 N-warps = 64 rows)
    const int warp_m = warp & 1;                      // 0..1 (2 M-warps = 64 tokens)

    int cta_x = static_cast<int>(blockIdx.x);
    int cta_y = static_cast<int>(blockIdx.y);
    if (gridDim.y > 1) {
        constexpr int kBandX = 32;
        const int linear  = cta_y * static_cast<int>(gridDim.x) + cta_x;
        const int band_id = linear / (kBandX * static_cast<int>(gridDim.y));
        const int rem     = linear % (kBandX * static_cast<int>(gridDim.y));
        const int band_w  = min(kBandX, static_cast<int>(gridDim.x) - band_id * kBandX);
        if (band_w > 0) {
            cta_y = rem / band_w;
            cta_x = band_id * kBandX + (rem % band_w);
        }
    }

    const int r_cta = cta_x * 64;
    const int m_cta = cta_y * 64;
    const float global_scale = d_scale_ptr ? (*d_scale_ptr) : h_scale;
    const uint8_t* scales_base = base_ptr + static_cast<size_t>(rows) * (cols >> 1);
    const int half_cols = cols >> 1;

    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    // 256 threads decode 64 rows * 4 groups = 256 (row, group16) cells -> EXACTLY 1 (row_local, gs) PER THREAD!!
    const int w_rl = tid >> 2; // 0..63
    const int w_gs = tid & 3;  // 0..3

    for (int k0 = 0; k0 < cols; k0 += 64) {
        // 1. Decode 64 x 64 NVFP4 weights into smem_w (1 thread = 16 FP4 weights = 8 bytes = uint2!)
        const int r_abs = r_cta + w_rl;
        if (r_abs < rows) {
            const int grp = (k0 >> 4) + w_gs;
            const uint32_t hsw = dup_fp16_scale_u32(ue4m3_to_f32(scales_base[nvfp4_planes_scale_index(r_abs, grp, cols)]));
            const uint2 q8 = *reinterpret_cast<const uint2*>(
                base_ptr + static_cast<size_t>(r_abs) * half_cols + (k0 >> 1) + w_gs * 8);
            uint32_t f_lo[4], f_hi[4];
            cvt_e2m1x8_to_f16x2(q8.x, f_lo);
            cvt_e2m1x8_to_f16x2(q8.y, f_hi);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                smem_w[w_rl][w_gs * 8 + j]     = scale_f16x2_u32(f_lo[j], hsw);
                smem_w[w_rl][w_gs * 8 + 4 + j] = scale_f16x2_u32(f_hi[j], hsw);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem_w[w_rl][w_gs * 8 + j] = 0u;
        }

        // 2. Stage 64 x 32 f16x2 pre-converted activations into smem_x (256 threads * 8 words = 2048 words!)
        const int x_mc = tid >> 2;         // 0..63
        const int x_kp = (tid & 3) * 8;    // 0, 8, 16, 24
        const int m_abs = m_cta + x_mc;
        if (m_abs < M) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(x_f16x2 + static_cast<size_t>(m_abs) * half_cols + (k0 >> 1) + x_kp);
            const uint4 v1 = *reinterpret_cast<const uint4*>(x_f16x2 + static_cast<size_t>(m_abs) * half_cols + (k0 >> 1) + x_kp + 4);
            smem_x[x_mc][x_kp + 0] = v0.x; smem_x[x_mc][x_kp + 1] = v0.y;
            smem_x[x_mc][x_kp + 2] = v0.z; smem_x[x_mc][x_kp + 3] = v0.w;
            smem_x[x_mc][x_kp + 4] = v1.x; smem_x[x_mc][x_kp + 5] = v1.y;
            smem_x[x_mc][x_kp + 6] = v1.z; smem_x[x_mc][x_kp + 7] = v1.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) smem_x[x_mc][x_kp + j] = 0u;
        }
        __syncthreads();

        // 3. Pure Tensor Core inner loop (4 k16 steps x 4 M-tiles = 16 HMMA.16816 instructions per warp!)
        const int rl0 = warp_n * 16 + g;
        const int rl1 = rl0 + 8;
        #pragma unroll
        for (int gs = 0; gs < 4; ++gs) {
            const int kp = gs * 8 + 2 * c;
            const uint32_t a0 = smem_w[rl0][kp];
            const uint32_t a2 = smem_w[rl0][kp + 1];
            const uint32_t a1 = smem_w[rl1][kp];
            const uint32_t a3 = smem_w[rl1][kp + 1];

            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int col_g = warp_m * 32 + 8 * mt + g;
                const uint32_t b0 = smem_x[col_g][kp];
                const uint32_t b1 = smem_x[col_g][kp + 1];
                mma_f16_m16n8k16(acc[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int r0 = r_cta + warp_n * 16 + g;
    const int r1 = r0 + 8;
    if (r0 < rows) {
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int m0 = m_cta + warp_m * 32 + 8 * mt + 2 * c;
            const int m1 = m0 + 1;
            if (m0 < M) {
                const float sc0 = x_row_scale[m0] * global_scale;
                y[static_cast<size_t>(m0) * rows + r0] = acc[mt][0] * sc0;
                if (r1 < rows) y[static_cast<size_t>(m0) * rows + r1] = acc[mt][2] * sc0;
            }
            if (m1 < M) {
                const float sc1 = x_row_scale[m1] * global_scale;
                y[static_cast<size_t>(m1) * rows + r0] = acc[mt][1] * sc1;
                if (r1 < rows) y[static_cast<size_t>(m1) * rows + r1] = acc[mt][3] * sc1;
            }
        }
    }
}

// Share the activation pack across Q/K/V, gate/up, or committed K/V.
// Each warp selects exactly one projection and uses its own row stride and scale.
static bool launch_planes_group(const float* x, int M, const GemmWeightCache* cache,
                                void* workspace, cudaStream_t stream,
                                const LinearWeight& w0, float* y0,
                                const LinearWeight* w1 = nullptr, float* y1 = nullptr,
                                const LinearWeight* w2 = nullptr, float* y2 = nullptr,
                                const float* swiglu_up = nullptr) {
    const int cols = w0.cols;
    if (!workspace || M < 1 || M > 16 || cols <= 0 || cols > kMaxQ8Cols || cols % 64) return false;
    auto valid = [cols](const LinearWeight& w, float* y) {
        return w.dtype == TensorDType::NVFP4_PLANES && w.cols == cols &&
               w.rows > 0 && w.rows % 16 == 0 && w.data && y;
    };
    if (!valid(w0, y0) || (w1 && !valid(*w1, y1)) || (w2 && !valid(*w2, y2))) return false;
    auto output = [](const LinearWeight& w, float* y) {
        return PlaneOutput{static_cast<const uint8_t*>(w.data), w.d_scale, y, w.h_scale, w.rows};
    };
    PlaneOutput a = output(w0, y0);
    PlaneOutput b = w1 ? output(*w1, y1) : PlaneOutput{};
    PlaneOutput c = w2 ? output(*w2, y2) : PlaneOutput{};
    const GemmWorkspaceView ws = make_workspace_view(workspace);
    static_assert(16 * (kMaxQ8Cols / 64) <= kWorkspaceChunkM * kNumExpertsUsed);
    const int mt = (M + 7) / 8;
    launch_pdl(dim3(cols / 64, mt), 256, stream, planes_pack8_kernel,
        x, reinterpret_cast<uint32_t*>(ws.f16_act), ws.f16_row_scale, cols, M, swiglu_up);
    const int tiles = (a.rows + b.rows + c.rows) / 16;
    const auto* packed = reinterpret_cast<const uint2*>(ws.f16_act);
    const auto* scales = reinterpret_cast<const float2*>(ws.f16_row_scale);
    const auto* p0 = cache ? cache->find_draft_projection(w0) : nullptr;
    const auto* p1 = cache && w1 ? cache->find_draft_projection(*w1) : nullptr;
    const auto* p2 = cache && w2 ? cache->find_draft_projection(*w2) : nullptr;
    if (p0 && (!w1 || p1) && (!w2 || p2)) {
        a.w = p0;
        b.w = p1;
        c.w = p2;
        const auto kernel = mt == 1 ? draft_planes_mma8_kernel<1> : draft_planes_mma8_kernel<2>;
        launch_pdl(tiles, 128, stream, kernel, a, b, c, packed, scales, cols, M);
    } else {
        const auto kernel = mt == 1 ? planes_mma8_kernel<1> : planes_mma8_kernel<2>;
        launch_pdl(tiles, 32, stream, kernel, a, b, c, packed, scales, cols, M);
    }
    return true;
}

static void launch_nvfp4_planes_linear(const LinearWeight& W, const float* d_x, float* d_y, int M,
                                       const GemmWeightCache* cache, void* workspace, cudaStream_t stream) {
    if (M <= 0 || W.rows <= 0 || W.cols <= 0) return;
    if (launch_planes_group(d_x, M, cache, workspace, stream, W, d_y)) return;
    if (M <= 2 || (W.rows % 16) != 0 || (W.cols % 64) != 0) {
        for (int m0 = 0; m0 < M; m0 += 2) {
            const int cur_m = min(2, M - m0);
            dim3 grid((W.rows + 3) / 4, 1);
            launch_pdl(grid, 128, stream, nvfp4_planes_gemv_kernel,
                static_cast<const uint8_t*>(W.data), W.d_scale, W.h_scale,
                d_x + static_cast<size_t>(m0) * W.cols,
                d_y + static_cast<size_t>(m0) * W.rows,
                W.rows, W.cols, cur_m);
        }
    } else if (M <= 8) {
        const int num_rt = W.rows >> 4;
        dim3 grid((num_rt + 3) / 4, 1);
        launch_pdl(grid, 128, stream, nvfp4_planes_mma_kernel<1>,
            static_cast<const uint8_t*>(W.data), W.d_scale, W.h_scale, d_x, d_y, W.rows, W.cols, M);
    } else if (M <= 16) {
        const int num_rt = W.rows >> 4;
        dim3 grid((num_rt + 3) / 4, 1);
        launch_pdl(grid, 128, stream, nvfp4_planes_mma_kernel<2>,
            static_cast<const uint8_t*>(W.data), W.d_scale, W.h_scale, d_x, d_y, W.rows, W.cols, M);
    } else if (workspace != nullptr && W.cols <= kMaxQ8Cols) {
        const GemmWorkspaceView ws = make_workspace_view(workspace);
        for (int m0 = 0; m0 < M; m0 += kWorkspaceChunkM) {
            const int cur_m = min(kWorkspaceChunkM, M - m0);
            uint32_t* d_xf16 = reinterpret_cast<uint32_t*>(ws.f16_act);
            launch_pdl(cur_m, 256, stream, quantize_row_scaled_f16_kernel,
                d_x + static_cast<size_t>(m0) * W.cols, d_xf16, ws.f16_row_scale, cur_m, W.cols);
            dim3 grid((W.rows + 63) / 64, (cur_m + 63) / 64);
            launch_pdl(grid, 256, stream, nvfp4_planes_prefill_bm64_bn64_kernel,
                static_cast<const uint8_t*>(W.data), W.d_scale, W.h_scale,
                d_xf16, ws.f16_row_scale, d_y + static_cast<size_t>(m0) * W.rows,
                W.rows, W.cols, cur_m);
        }
    } else {
        const int num_rt = W.rows >> 4;
        dim3 grid((num_rt + 3) / 4, (M + 31) / 32);
        launch_pdl(grid, 128, stream, nvfp4_planes_mma_kernel<4>,
            static_cast<const uint8_t*>(W.data), W.d_scale, W.h_scale, d_x, d_y, W.rows, W.cols, M);
    }
}

// ===========================================================================
// 7. F32 / F16 Completeness Fallbacks
// ===========================================================================
template <typename WT>
__global__ void dense_fp_fallback_kernel(const WT* __restrict__ w, const float* __restrict__ x,
                                         float* __restrict__ y, int rows, int cols, int M) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int m    = static_cast<int>(blockIdx.y);
    if (row >= rows || m >= M) return;

    const WT* w_row = w + static_cast<size_t>(row) * cols;
    const float* x_row = x + static_cast<size_t>(m) * cols;
    float acc = 0.0f;
    for (int k = lane; k < cols; k += 32) {
        float wk;
        if constexpr (sizeof(WT) == 2) {
            wk = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(&w_row[k]));
        } else {
            wk = static_cast<float>(w_row[k]);
        }
        acc += wk * x_row[k];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * rows + row] = acc;
}

} // namespace gemm_internal

// ===========================================================================
// Public Entry Points: launch_linear / launch_linear_pair / launch_linear_triple
// ===========================================================================
void launch_linear(const LinearWeight& W, const float* d_x, float* d_y, int M,
                   const GemmWeightCache* cache, void* workspace, cudaStream_t stream, bool use_int8) {
    using namespace gemm_internal;
    if (M <= 0 || W.rows <= 0 || W.cols <= 0 || !W.data || !d_x || !d_y) return;

    switch (W.dtype) {
        case TensorDType::BF16:
            if (cache && M >= 5 && M <= 16) {
                if (const auto* packed = cache->find_draft_projection(W)) {
                    const auto kernel = M <= 8 ? draft_bf16_mma8_kernel<1> : draft_bf16_mma8_kernel<2>;
                    launch_pdl(W.rows / 16, 32, stream, kernel,
                        reinterpret_cast<const uint4*>(packed), d_x, d_y, W.cols, M);
                    return;
                }
            }
            launch_bf16_linear(W, d_x, d_y, M, stream);
            return;
        case TensorDType::NVFP4_PLANES:
            launch_nvfp4_planes_linear(W, d_x, d_y, M, cache, workspace, stream);
            return;
        case TensorDType::F32: {
            dim3 grid((W.rows + 3) / 4, M);
            dense_fp_fallback_kernel<float><<<grid, 128, 0, stream>>>(
                static_cast<const float*>(W.data), d_x, d_y, W.rows, W.cols, M);
            return;
        }
        case TensorDType::F16: {
            dim3 grid((W.rows + 3) / 4, M);
            dense_fp_fallback_kernel<uint16_t><<<grid, 128, 0, stream>>>(
                static_cast<const uint16_t*>(W.data), d_x, d_y, W.rows, W.cols, M);
            return;
        }
        default:
            break;
    }

    if (use_int8 && launch_dense_i8(d_x, M, cache, workspace, stream, W, d_y)) return;
    // Q6_K, Q8_0, HC8 require Q8_1 quantized activations in workspace (chunked at kWorkspaceChunkM = 512)
    const GemmWorkspaceView ws = make_workspace_view(workspace);
    const int num_kb = W.cols >> 5;
    const SwizzledQ6_K* s_q6 = cache ? cache->find_q6k(W.data) : nullptr;
    const SwizzledQ8_0* s_q8 = cache ? cache->find_q80(W.data) : nullptr;

    for (int m0 = 0; m0 < M; m0 += kWorkspaceChunkM) {
        const int cur_m = (M - m0 < kWorkspaceChunkM) ? (M - m0) : kWorkspaceChunkM;
        const float* x_chunk = d_x + static_cast<size_t>(m0) * W.cols;
        float* y_chunk       = d_y + static_cast<size_t>(m0) * W.rows;

        if (W.dtype == TensorDType::Q6_K && s_q6 && W.rows % 16 == 0 && W.cols % 256 == 0) {
            Q6KMultiTarget tgt{};
            tgt.s0 = *s_q6; tgt.y0 = y_chunk; tgt.rt0 = W.rows >> 4;
            launch_q6k_from_float(tgt, ws.q8_act, num_kb, W.cols, cur_m, stream, x_chunk);
            continue;
        }
        launch_quantize_q8_1(x_chunk, ws.q8_act, cur_m, W.cols, stream);

        if (W.dtype == TensorDType::Q6_K) {
            launch_q6_k_with_prequant(W, s_q6, ws.q8_act, num_kb, y_chunk, W.rows, cur_m, stream);
        } else if (W.dtype == TensorDType::Q8_0) {
            launch_q8_0_with_prequant(W, s_q8, ws.q8_act, num_kb, y_chunk, W.rows, cur_m, stream);
        } else if (W.dtype == TensorDType::HC8) {
            launch_hc8_with_prequant(W, ws.q8_act, num_kb, y_chunk, cur_m, stream);
        }
    }
}

GdnQ6Projection prepare_gdn_q6_projection(const LinearWeight& w, int M,
                                          const GemmWeightCache* cache, void* workspace, bool use_int8) {
    using namespace gemm_internal;
    if (!workspace || !cache || M <= 32 || M > kWorkspaceChunkM ||
        w.dtype != TensorDType::Q6_K || w.cols != kGdnValueDim || w.rows != kHiddenSize) return {};
    if (const auto* p = use_int8 ? cache->find_projection(w) : nullptr) {
        if (!p->scales) return {};
        const auto ws = make_workspace_view(workspace);
        return {nullptr, nullptr,
                {reinterpret_cast<uint2*>(ws.f16_act), reinterpret_cast<float*>(ws.q8_act)},
                p->fragments, reinterpret_cast<const float2*>(p->scales)};
    }
    const auto* swiz = cache->find_q6k(w.data);
    if (!swiz) return {};
    return {reinterpret_cast<Q6ActSlab<kQ6Tokens>*>(make_workspace_view(workspace).q8_act), swiz};
}

void launch_gdn_q6_projection(GdnQ6Projection input, float* y, int M, cudaStream_t stream) {
    using namespace gemm_internal;
    if (input.i8.codes) {
        launch_gdn_i8_projection(input, y, M, stream);
        return;
    }
    Q6KMultiTarget tgt{};
    tgt.s0 = *input.weight;
    tgt.rt0 = tgt.s0.rows / 16;
    tgt.y0 = y;
    launch_q6k_prefill(tgt, input.slabs, tgt.s0.cols, M, stream);
}

void* prepare_gdn_decode_q6_slabs(const LinearWeight& w, int M,
                                  const GemmWeightCache* cache, void* workspace) {
    using namespace gemm_internal;
    if (!workspace || !cache || M <= 0 || M > 16 ||
        w.dtype != TensorDType::Q6_K || w.cols != kGdnValueDim || w.rows != kHiddenSize) return nullptr;
    if (!cache->find_q6k(w.data)) return nullptr;
    return make_workspace_view(workspace).q8_act;
}

void launch_gdn_decode_q6_projection(const LinearWeight& w, const GemmWeightCache* cache,
                                     void* workspace, float* y, int M, cudaStream_t stream) {
    using namespace gemm_internal;
    const auto* swiz = cache ? cache->find_q6k(w.data) : nullptr;
    if (!swiz || !workspace || M <= 0 || M > 16) return;
    Q6KMultiTarget tgt{};
    tgt.s0 = *swiz;
    tgt.rt0 = swiz->rows >> 4;
    tgt.y0 = y;
    const auto ws = make_workspace_view(workspace);
    if (M <= 8) {
        const auto* slabs = reinterpret_cast<const Q6ActSlab<8>*>(ws.q8_act);
        launch_pdl(tgt.rt0, 16 * 32, stream, swizzled_q6_k_decode_kernel<16, 1>, tgt, slabs, M);
    } else {
        const auto* slabs = reinterpret_cast<const Q6ActSlab<16>*>(ws.q8_act);
        launch_pdl(tgt.rt0, 16 * 32, stream, swizzled_q6_k_decode_kernel<16, 2>, tgt, slabs, M);
    }
}

void launch_draft_down(const LinearWeight& down, const float* gate, const float* up, float* tmp,
                       float* out, int rows, const GemmWeightCache* cache, void* workspace, cudaStream_t stream) {
    // Fuse the elementwise product into the block-scaled pack. This keeps
    // the same FP32 operation order as the two-kernel reference.
    static const bool fuse = !std::getenv("SF_DISABLE_DRAFT_SWIGLU");
    if (fuse && gemm_internal::launch_planes_group(gate, rows, cache, workspace, stream, down, out,
                                                  nullptr, nullptr, nullptr, nullptr, up)) return;
    launch_swiglu_f32(gate, up, tmp, rows * down.cols, stream);
    launch_linear(down, tmp, out, rows, cache, workspace, stream);
}

bool launch_df_kv_projection5(const DFlash2Weights& df, const float* x,
                              float* k, float* v, int rows,
                              const GemmWeightCache* cache, void* workspace, cudaStream_t stream) {
    using namespace gemm_internal;
    if (!cache || !workspace || !x || !k || !v || rows < 1 || rows > 16) return false;
    constexpr int width = kDfKvHeads * kDfHeadDim;
    DfKvPlanes batch{};
    for (int l = 0; l < kDfLayers; ++l) {
        for (int side = 0; side < 2; ++side) {
            const auto& w = side ? df.layers[l].v_proj : df.layers[l].k_proj;
            if (w.dtype != TensorDType::NVFP4_PLANES || w.cols != kHiddenSize || w.rows != width)
                return false;
            const auto* packed = cache->find_draft_projection(w);
            if (!packed) return false;
            float* y = (side ? v : k) + l * rows * width;
            batch.output[l * 2 + side] = {packed, w.d_scale, y, w.h_scale, width};
        }
    }
    const GemmWorkspaceView ws = make_workspace_view(workspace);
    const int mt = (rows + 7) / 8;
    launch_pdl(dim3(kHiddenSize / 64, mt), 256, stream, planes_pack8_kernel,
               x, reinterpret_cast<uint32_t*>(ws.f16_act), ws.f16_row_scale, kHiddenSize, rows, static_cast<const float*>(nullptr));
    const auto kernel = mt == 1 ? df_kv_planes_mma8_kernel<1> : df_kv_planes_mma8_kernel<2>;
    launch_pdl(dim3(width / 16, 2 * kDfLayers), 128, stream, kernel, batch,
               reinterpret_cast<const uint2*>(ws.f16_act), reinterpret_cast<const float2*>(ws.f16_row_scale), rows);
    return true;
}

void launch_linear_pair(const LinearWeight& W0, float* d_y0,
                        const LinearWeight& W1, float* d_y1,
                        const float* d_x, int M,
                        const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                        bool use_int8, bool prequant_q8) {
    using namespace gemm_internal;
    if (M <= 0) return;

    if (W0.dtype == TensorDType::NVFP4_PLANES &&
        launch_planes_group(d_x, M, cache, workspace, stream, W0, d_y0, &W1, d_y1)) return;

    if (!use_int8 && launch_dense_fp4(d_x, M, cache, workspace, stream, W0, d_y0, W1, d_y1)) return;
    if (use_int8 && launch_dense_i8(d_x, M, cache, workspace, stream, W0, d_y0, &W1, d_y1)) return;
    // Fast fused single-quantize + single-kernel path when both are Q6_K of same K!
    if (W0.dtype == TensorDType::Q6_K && W1.dtype == TensorDType::Q6_K && W0.cols == W1.cols && workspace != nullptr) {
        const GemmWorkspaceView ws = make_workspace_view(workspace);
        const int num_kb = W0.cols >> 5;
        const SwizzledQ6_K* s0 = cache ? cache->find_q6k(W0.data) : nullptr;
        const SwizzledQ6_K* s1 = cache ? cache->find_q6k(W1.data) : nullptr;

        for (int m0 = 0; m0 < M; m0 += kWorkspaceChunkM) {
            const int cur_m = (M - m0 < kWorkspaceChunkM) ? (M - m0) : kWorkspaceChunkM;
            const float* x_chunk = d_x + static_cast<size_t>(m0) * W0.cols;
            const bool pq = prequant_q8 && m0 == 0 && M <= kWorkspaceChunkM;

            if (s0 && s1) {
                Q6KMultiTarget tgt{};
                tgt.s0 = *s0; tgt.y0 = d_y0 + static_cast<size_t>(m0) * W0.rows; tgt.rt0 = W0.rows >> 4;
                tgt.s1 = *s1; tgt.y1 = d_y1 + static_cast<size_t>(m0) * W1.rows; tgt.rt1 = W1.rows >> 4;
                launch_q6k_from_float(tgt, ws.q8_act, num_kb, W0.cols, cur_m, stream, x_chunk, pq);
            } else {
                if (!pq) launch_quantize_q8_1(x_chunk, ws.q8_act, cur_m, W0.cols, stream);
                launch_q6_k_with_prequant(W0, s0, ws.q8_act, num_kb,
                                          d_y0 + static_cast<size_t>(m0) * W0.rows, W0.rows, cur_m, stream);
                launch_q6_k_with_prequant(W1, s1, ws.q8_act, num_kb,
                                          d_y1 + static_cast<size_t>(m0) * W1.rows, W1.rows, cur_m, stream);
            }
        }
        return;
    }

    launch_linear(W0, d_x, d_y0, M, cache, workspace, stream, use_int8);
    launch_linear(W1, d_x, d_y1, M, cache, workspace, stream, use_int8);
}

void launch_linear_triple(const LinearWeight& W0, float* d_y0,
                          const LinearWeight& W1, float* d_y1,
                          const LinearWeight& W2, float* d_y2,
                          const float* d_x, int M,
                          const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                          bool use_int8, bool prequant_q8) {
    using namespace gemm_internal;
    if (M <= 0) return;

    if (W0.dtype == TensorDType::NVFP4_PLANES &&
        launch_planes_group(d_x, M, cache, workspace, stream, W0, d_y0, &W1, d_y1, &W2, d_y2)) return;

    if (!use_int8 && launch_dense_fp4(d_x, M, cache, workspace, stream, W0, d_y0, W1, d_y1, &W2, d_y2)) return;
    if (use_int8 && launch_dense_i8(d_x, M, cache, workspace, stream, W0, d_y0, &W1, d_y1, &W2, d_y2)) return;
    // Fast fused single-quantize + single-kernel path when all 3 are Q6_K of same K (e.g. QSA q + k + v!)
    if (W0.dtype == TensorDType::Q6_K && W1.dtype == TensorDType::Q6_K && W2.dtype == TensorDType::Q6_K &&
        W0.cols == W1.cols && W0.cols == W2.cols && workspace != nullptr) {
        const GemmWorkspaceView ws = make_workspace_view(workspace);
        const int num_kb = W0.cols >> 5;
        const SwizzledQ6_K* s0 = cache ? cache->find_q6k(W0.data) : nullptr;
        const SwizzledQ6_K* s1 = cache ? cache->find_q6k(W1.data) : nullptr;
        const SwizzledQ6_K* s2 = cache ? cache->find_q6k(W2.data) : nullptr;

        for (int m0 = 0; m0 < M; m0 += kWorkspaceChunkM) {
            const int cur_m = (M - m0 < kWorkspaceChunkM) ? (M - m0) : kWorkspaceChunkM;
            const float* x_chunk = d_x + static_cast<size_t>(m0) * W0.cols;
            const bool pq = prequant_q8 && m0 == 0 && M <= kWorkspaceChunkM;

            if (s0 && s1 && s2) {
                Q6KMultiTarget tgt{};
                tgt.s0 = *s0; tgt.y0 = d_y0 + static_cast<size_t>(m0) * W0.rows; tgt.rt0 = W0.rows >> 4;
                tgt.s1 = *s1; tgt.y1 = d_y1 + static_cast<size_t>(m0) * W1.rows; tgt.rt1 = W1.rows >> 4;
                tgt.s2 = *s2; tgt.y2 = d_y2 + static_cast<size_t>(m0) * W2.rows; tgt.rt2 = W2.rows >> 4;
                launch_q6k_from_float(tgt, ws.q8_act, num_kb, W0.cols, cur_m, stream, x_chunk, pq);
            } else {
                if (!pq) launch_quantize_q8_1(x_chunk, ws.q8_act, cur_m, W0.cols, stream);
                launch_q6_k_with_prequant(W0, s0, ws.q8_act, num_kb,
                                          d_y0 + static_cast<size_t>(m0) * W0.rows, W0.rows, cur_m, stream);
                launch_q6_k_with_prequant(W1, s1, ws.q8_act, num_kb,
                                          d_y1 + static_cast<size_t>(m0) * W1.rows, W1.rows, cur_m, stream);
                launch_q6_k_with_prequant(W2, s2, ws.q8_act, num_kb,
                                          d_y2 + static_cast<size_t>(m0) * W2.rows, W2.rows, cur_m, stream);
            }
        }
        return;
    }

    launch_linear(W0, d_x, d_y0, M, cache, workspace, stream, use_int8);
    launch_linear(W1, d_x, d_y1, M, cache, workspace, stream, use_int8);
    launch_linear(W2, d_x, d_y2, M, cache, workspace, stream, use_int8);
}

} // namespace sf::kernels
