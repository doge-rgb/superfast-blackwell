// kernels/gemm/sf_moe.cu — Fused 100% GPU-Resident Blackwell sm_121a NVFP4 MoE + Gated Q6_K Shared Expert
// Scalar-order and unmasked M=1 use FP32 activations. Decode streams
// NVFP4 weights with a fixed eight-way split K and two activation terms.
// Wider prefill uses the sequential-K and grouped NVFP4 kernels.

#include "sf_pdl.cuh"
#include "sf_gemm_common.cuh"
#include "sf_q6_prefill.cuh"
#include <cstdlib>
#include <type_traits>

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

// One warp handles a full 32-value activation block. The shared Q6_K
// projection consumes just the codes and scale of each SfQ8_1.
__global__ void quantize_q6_swiglu_kernel(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          SfQ8_1* __restrict__ dst) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const float value = fast_silu(gate[i]) * up[i];
    // Match quantize_block32_subwarp8's float4 pairs, then its eight-lane tree.
    float mx = fabsf(value);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(value * inv)));
    SfQ8_1& b = dst[i >> 5];
    reinterpret_cast<int8_t*>(b.qs)[lane] = static_cast<int8_t>(q);
    if (lane == 0) b.d = mx * (1.0f / 127.0f);
}

struct Q6WeightRange {
    const uint8_t* base;
    uint32_t bytes;
};

struct SharedExpertPrefetch {
    Q6WeightRange gate, up, down;
};

Q6WeightRange q6_weight_range(const SwizzledQ6_K* w) {
    if (!w || !w->ql_swiz) return {};
    // The workspace carves ql, qh, sc, d in order. The first three planes
    // use 2048, 1024, 256 bytes per 16x256 tile, so align256 adds no gaps.
    const uint32_t tiles = (w->rows / 16) * (w->cols / 256);
    const uint32_t bytes = tiles * 16 * sizeof(BlockQ6_K);
    const auto end = reinterpret_cast<uintptr_t>(w->d_swiz) + tiles * 8 * sizeof(uint32_t);
    if (reinterpret_cast<uintptr_t>(w->ql_swiz) + bytes != end) return {};
    return {reinterpret_cast<const uint8_t*>(w->ql_swiz), bytes};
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
                         float* __restrict__ scales, int M,
                         SfQ8_1* __restrict__ scratch, SharedExpertPrefetch weights_l2) {
    pdl_wait();
    pdl_launch_dependents();
    const int tid = threadIdx.x;
    {
        // Staged narrow decode (M <= 8 on Threads=512, M=9..16 on Threads=256) packs
        // Q6ActSlab<8/16> for shared gate/up and uses idle warps to L2-prefetch shared weights.
        constexpr int pack_ctas = kHiddenSize / 64;
        const bool merged = (Threads == 512) && (gridDim.x == kNumExperts / 16 + pack_ctas);
        const int pack = int(blockIdx.x) - kNumExperts / 16 - int(!merged);
        if (pack >= 0) {
            if constexpr (Threads == 512) {
                const int first_idle = merged ? 96 : 64;
                if (tid < 64) {
                    pack_q6_slab(x, reinterpret_cast<Q6ActSlab<8>*>(scratch),
                                 kHiddenSize, M, 2 * pack + tid / 32, 0, tid & 31);
                } else if (tid < first_idle) {
                    if (pack < M) moe_compute_shexp_gate(gate, x, scales, pack, tid & 31);
                } else {
                    // Stripe whole cache lines across idle warps. Carry the line
                    // index between ranges, never a pointer across allocations.
                    const unsigned idle = Threads - first_idle;
                    unsigned line = pack * idle + (tid - first_idle);
                    auto prefetch = [&](Q6WeightRange range) {
                        const unsigned lines = range.bytes / 128;
                        #pragma unroll 1
                        for (; line < lines; line += pack_ctas * idle)
                            asm volatile("prefetch.global.L2 [%0];" :: "l"(range.base + line * 128));
                        line -= lines;
                    };
                    prefetch(weights_l2.gate);
                    prefetch(weights_l2.up);
                    prefetch(weights_l2.down);
                }
            } else {
                // Threads == 256 with gridDim.y == 2 (M in 9..16): 64 CTAs pack all 64 k32 blocks!
                if (tid < 64) {
                    pack_q6_slab(x, reinterpret_cast<Q6ActSlab<16>*>(scratch),
                                 kHiddenSize, M, 2 * pack + int(blockIdx.y), 0, tid);
                } else {
                    constexpr unsigned idle = Threads - 64;
                    const unsigned cta_id = static_cast<unsigned>(blockIdx.y) * pack_ctas + static_cast<unsigned>(pack);
                    const unsigned stride = 2u * pack_ctas * idle;
                    unsigned line = cta_id * idle + static_cast<unsigned>(tid - 64);
                    auto prefetch = [&](Q6WeightRange range) {
                        const unsigned lines = range.bytes / 128;
                        #pragma unroll 1
                        for (; line < lines; line += stride)
                            asm volatile("prefetch.global.L2 [%0];" :: "l"(range.base + line * 128));
                        line -= lines;
                    };
                    prefetch(weights_l2.gate);
                    prefetch(weights_l2.up);
                    prefetch(weights_l2.down);
                }
            }
            return;
        }
    }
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

// One CTA owns a 16 x 8 logit tile. Four warps stream consecutive K16
// panels into alternating buffers. Only the consumer warp owns the running
// accumulator, preserving the original order across all 128 K steps.
__global__ __launch_bounds__(128, 4)
void bf16_swiz_router_kernel(const uint4* __restrict__ w, const float* x, float* __restrict__ y,
                              const uint16_t* __restrict__ gate, float* __restrict__ scales, int M,
                              SfQ8_1* __restrict__ scratch, SharedExpertPrefetch weights_l2) {
    constexpr int steps = 16, threads = 128, slots = steps * 32;
    constexpr int panels = kHiddenSize / (16 * steps);
    constexpr int tiles = kNumExperts / 16, packs = kHiddenSize / 64;
    const int tid = threadIdx.x, lane = tid & 31;
    const int rt = blockIdx.x, mt = blockIdx.y;
    const int m0 = mt * 8;
    const uint4* weight = rt < tiles ? w + rt * panels * slots : nullptr;
    if (rt < tiles) {
        #pragma unroll
        for (int i = tid; i < panels * slots / 8; i += threads)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(weight + i * 8));
    }
    pdl_wait();
    pdl_launch_dependents();
    if (rt >= tiles) {
        if (gridDim.x == tiles + 1) {
            for (int m = m0 + tid / 32; m < min(m0 + 8, M); m += 4)
                moe_compute_shexp_gate(gate, x, scales, m, lane);
        } else if (tid < 64) {
            const int kb = 2 * (rt - tiles);
            if (M <= 8)
                pack_q6_slab(x, reinterpret_cast<Q6ActSlab<8>*>(scratch),
                             kHiddenSize, M, kb + tid / 32, 0, lane);
            else
                pack_q6_slab(x, reinterpret_cast<Q6ActSlab<16>*>(scratch),
                             kHiddenSize, M, kb + mt, 0, tid);
        } else {
            const int pack = rt - tiles + mt * packs;
            unsigned line = pack * 64 + (tid - 64);
            auto prefetch = [&](Q6WeightRange range) {
                const unsigned lines = range.bytes / 128;
                #pragma unroll 1
                for (; line < lines; line += packs * gridDim.y * 64)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(range.base + line * 128));
                line -= lines;
            };
            prefetch(weights_l2.gate);
            prefetch(weights_l2.up);
            prefetch(weights_l2.down);
            if (tid < 96 && pack < M)
                moe_compute_shexp_gate(gate, x, scales, pack, lane);
        }
        return;
    }

    __shared__ uint4 weights[2][slots], activation[2][slots];
    const float* row = x + min(m0 + lane / 4, M - 1) * kHiddenSize + 4 * (lane & 3);
    float4 raw[slots / threads];
    auto stage = [&](int panel) {
        #pragma unroll
        for (int i = 0; i < slots / threads; ++i) {
            const int slot = i * threads + tid;
            cp_async16_cg(&weights[panel & 1][slot], weight + panel * slots + slot);
            raw[i] = *reinterpret_cast<const float4*>(row + (panel * steps + slot / 32) * 16);
        }
        cp_async_commit();
    };
    auto publish = [&](int panel) {
        #pragma unroll
        for (int i = 0; i < slots / threads; ++i) {
            auto pair = [](float u, float v) {
                const __nv_bfloat162 hi = __floats2bfloat162_rn(u, v);
                const float2 f = __bfloat1622float2(hi);
                const __nv_bfloat162 lo = __floats2bfloat162_rn(u - f.x, v - f.y);
                return make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                                  *reinterpret_cast<const uint32_t*>(&hi));
            };
            const uint2 b0 = pair(raw[i].x, raw[i].y), b1 = pair(raw[i].z, raw[i].w);
            activation[panel & 1][i * threads + tid] = make_uint4(b0.x, b1.x, b0.y, b1.y);
        }
    };
    float acc[4] = {};
    stage(0);
    publish(0);
    #pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        cp_async_wait<0>();
        __syncthreads();
        if (panel + 1 < panels) stage(panel + 1);
        if (tid < 32) {
            #pragma unroll
            for (int i = 0; i < steps; ++i) {
                const uint4 a = weights[panel & 1][i * 32 + lane];
                const uint4 b = activation[panel & 1][i * 32 + lane];
                mma_bf16_m16n8k16(acc, a.x, a.y, a.z, a.w, b.x, b.y);
                mma_bf16_m16n8k16(acc, a.x, a.y, a.z, a.w, b.z, b.w);
            }
        }
        if (panel + 1 < panels) publish(panel + 1);
    }
    if (tid < 32) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int m = m0 + 2 * (lane & 3) + t;
            if (m < M) {
                const int idx = m * kNumExperts + rt * 16 + lane / 4;
                y[idx] = acc[t];
                y[idx + 8] = acc[t + 2];
            }
        }
    }
}

// Wide 256-way router. Share each rounded activation and its residual
// across all expert rows in the CTA, with one packed vector per K=4.
// The K order and low-then-high products match bf16_mma_hilo_kernel.
__global__ __launch_bounds__(128)
void bf16_wide_router_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                              float* __restrict__ y, int M) {
    // Each of four warps computes 32 experts for 16 tokens.
    constexpr int Threads = 128, NT = 64, MT = 32, K = 32;
    constexpr int A = 2, B = 2, V = 2;
    static_assert(kNumExperts % NT == 0 && kHiddenSize % K == 0);
    __shared__ __align__(128) uint4 weights[2][NT * K / 8];
    __shared__ __align__(128) uint4 activations[2][MT * K / 4];
    const int tid = threadIdx.x, lane = tid & 31;
    const int e0 = (tid / 32 % 2) * 32;
    const int m0 = (tid / 64) * 16;
    const int g = lane / 4, c = lane % 4;
    const int row0 = blockIdx.x * NT;
    const int tok0 = blockIdx.y * MT;

    // Load the next weight tile asynchronously. Prefetch FP32 inputs
    // into registers, then pack them after consuming the current stage.
    float4 raw[V];
    auto stage = [&](int s, int k) {
        #pragma unroll
        for (int i = tid; i < NT * K / 8; i += Threads) {
            const int row = i / 4;
            const int col = i & 3;
            cp_async16_cg(weights[s] + (i ^ ((row >> 1) & 3)),
                          w + (row0 + row) * kHiddenSize + k + 8 * col);
        }
        cp_async_commit();
        #pragma unroll
        for (int j = 0; j < V; ++j) {
            const int i = tid + j * Threads;
            const int tok = min(tok0 + i / 8, M - 1);
            raw[j] = *reinterpret_cast<const float4*>(x + tok * kHiddenSize + k + 4 * (i % 8));
        }
    };
    auto convert = [&](int s) {
        #pragma unroll
        for (int j = 0; j < V; ++j) {
            const int i = tid + j * Threads;
            const float4 v = raw[j];
            const auto h0 = __floats2bfloat162_rn(v.x, v.y);
            const auto h1 = __floats2bfloat162_rn(v.z, v.w);
            const float2 x0 = __bfloat1622float2(h0);
            const float2 x1 = __bfloat1622float2(h1);
            const auto l0 = __floats2bfloat162_rn(v.x - x0.x, v.y - x0.y);
            const auto l1 = __floats2bfloat162_rn(v.z - x1.x, v.w - x1.y);
            activations[s][i ^ (((i >> 3) & 1) << 2)] =
                make_uint4(*reinterpret_cast<const uint32_t*>(&l0),
                           *reinterpret_cast<const uint32_t*>(&l1),
                           *reinterpret_cast<const uint32_t*>(&h0),
                           *reinterpret_cast<const uint32_t*>(&h1));
        }
    };

    float acc[A][B][4] = {};
    stage(0, 0);
    convert(0);
    #pragma unroll 1
    for (int k = 0; k < kHiddenSize; k += K) {
        const int s = (k / K) & 1;
        cp_async_wait<0>();
        __syncthreads();
        if (k + K < kHiddenSize) stage(1 - s, k + K);
        #pragma unroll
        for (int j = 0; j < K / 16; ++j) {
            uint4 act[B];
            #pragma unroll
            for (int i = 0; i < B; ++i) {
                const int t = m0 + i * 8 + g;
                act[i] = activations[s][8 * t + ((4 * j + c) ^ ((t & 1) << 2))];
            }
            #pragma unroll
            for (int r = 0; r < A; ++r) {
                const int row = e0 + 16 * r + g;
                const int slot = 4 * row + ((2 * j + c / 2) ^ ((row >> 1) & 3));
                const uint2 a0 = reinterpret_cast<const uint2*>(weights[s] + slot)[c & 1];
                const uint2 a1 = reinterpret_cast<const uint2*>(weights[s] + slot + 32)[c & 1];
                #pragma unroll
                for (int i = 0; i < B; ++i) {
                    const auto b = act[i];
                    mma_bf16_m16n8k16(acc[r][i], a0.x, a1.x, a0.y, a1.y, b.x, b.y);
                    mma_bf16_m16n8k16(acc[r][i], a0.x, a1.x, a0.y, a1.y, b.z, b.w);
                }
            }
        }
        if (k + K < kHiddenSize) convert(1 - s);
    }
    #pragma unroll
    for (int i = 0; i < B; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tok = tok0 + m0 + i * 8 + c * 2 + j;
            if (tok < M) {
                #pragma unroll
                for (int r = 0; r < A; ++r) {
                    const int idx = tok * kNumExperts + row0 + e0 + 16 * r + g;
                    y[idx] = acc[r][i][j];
                    y[idx + 8] = acc[r][i][j + 2];
                }
            }
        }
    }
}

__device__ __forceinline__ int32_t moe_top8_row(const float* __restrict__ logits_256,
                                                 int32_t* __restrict__ out_topk_ids,
                                                 float* __restrict__ out_topk_w, int m) {
    const int lane = threadIdx.x & 31;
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
    return picked_e;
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
    if constexpr (!ComputeGate) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int m    = static_cast<int>(blockIdx.x) * 4 + warp;
    if (m >= M) return;

    if constexpr (ComputeGate) moe_compute_shexp_gate(shexp_gate_inp_bf16, mixed_x, out_shexp_scale, m, lane);
    moe_top8_row(logits_256, out_topk_ids, out_topk_w, m);
}

// ===========================================================================
// 2. Scalar-order NVFP4 streaming. Each warp reduces one row as in M=1.
// Grouping by expert improves cache reuse without changing a row's order.
// Load four contiguous vectors and pair the low and high halves in registers.
// ===========================================================================
__global__ __launch_bounds__(128)
void moe_scalar_gate_up_swiglu_kernel(const uint8_t* __restrict__ experts_base,
                                      uint64_t expert_stride,
                                      const int32_t* __restrict__ topk_ids,
                                      const float* __restrict__ mixed_x,
                                      float* __restrict__ out_interm,
                                      const int32_t* __restrict__ sorted_pairs,
                                      const int32_t* __restrict__ valid) {
    const int item = blockIdx.y;
    if (sorted_pairs && item >= *valid) return;
    const int pair = sorted_pairs ? sorted_pairs[item] : item;
    mixed_x += (pair / kNumExpertsUsed) * kHiddenSize;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row  = (static_cast<int>(blockIdx.x) + blockIdx.z * 8) * 4 + warp;
    if (row >= kExpertFfSize) return;

    const int e = topk_ids[pair];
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
        const float* x16 = mixed_x + (b * 4 + sub_s) * 16;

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

            const float s = (p0.x * x0.x + p0.y * x2.x + p1.x * x0.y + p1.y * x2.y)
                          + (p2.x * x0.z + p2.y * x2.z + p3.x * x0.w + p3.y * x2.w)
                          + (p4.x * x1.x + p4.y * x3.x + p5.x * x1.y + p5.y * x3.y)
                          + (p6.x * x1.z + p6.y * x3.z + p7.x * x1.w + p7.y * x3.w);
            return d_sub * s;
        };

        g_acc += dot_sub16(gate_row[b]);
        u_acc += dot_sub16(up_row[b]);
    }

    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);

    if (lane == 0) {
        out_interm[pair * kExpertFfSize + row] = fast_silu(g_acc * s_gate) * (u_acc * s_up);
    }
}

__global__ __launch_bounds__(128)
void moe_scalar_down_and_combine_kernel(const uint8_t* __restrict__ experts_base,
                                        uint64_t expert_stride,
                                        const int32_t* __restrict__ topk_ids,
                                        const float* __restrict__ topk_w,
                                        const float* __restrict__ shexp_scale,
                                        const float* __restrict__ interm_8x512,
                                        float* __restrict__ inout_block_out,
                                        const uint8_t* active) {
    const int token = blockIdx.y;
    const int group = blockIdx.x + blockIdx.z * 8;
    inout_block_out += token * kHiddenSize;
    if (active && !active[token]) {
        if (threadIdx.x < 4) inout_block_out[4 * group + threadIdx.x] = 0.0f;
        return;
    }
    topk_ids += token * kNumExpertsUsed;
    topk_w += token * kNumExpertsUsed;
    interm_8x512 += token * kNumExpertsUsed * kExpertFfSize;
    shexp_scale += token;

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

    __syncthreads();

    const int row = group * 4 + warp;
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

        const float* x16 = interm_8x512 + slot * kExpertFfSize + (blk_idx * 4 + sub_s) * 16;
        const float4 x0 = *reinterpret_cast<const float4*>(x16 + 0);
        const float4 x1 = *reinterpret_cast<const float4*>(x16 + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(x16 + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(x16 + 12);

        float dot = d_sub * ((p0.x * x0.x + p0.y * x2.x + p1.x * x0.y + p1.y * x2.y) +
                             (p2.x * x0.z + p2.y * x2.z + p3.x * x0.w + p3.y * x2.w) +
                             (p4.x * x1.x + p4.y * x3.x + p5.x * x1.y + p5.y * x3.y) +
                             (p6.x * x1.z + p6.y * x3.z + p7.x * x1.w + p7.y * x3.w));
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
    pdl_wait();
    pdl_launch_dependents();
    const int r = blockIdx.x;
    if (!active || active[r / kNumExpertsUsed])
        prep_split8_f16<kExpertFfSize>(x, out, scale, r);
}

__device__ __forceinline__ void moe_build_routes(
        const int32_t* __restrict__ topk_ids, int32_t* __restrict__ out_offsets,
        int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ tile_expert,
        int32_t* __restrict__ tile_off, int32_t* __restrict__ tile_cnt,
        int32_t* __restrict__ out_num_tiles, int M, int tile_m, const uint8_t* active) {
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
    pdl_wait();
    pdl_launch_dependents();
    if (blockIdx.x != 0) {
        static_assert(kHiddenSize == 256 * 8);
        const int r = blockIdx.x - 1;
        if (!active || active[r]) prep_split8_f16<kHiddenSize>(x, out_f16, scale, r);
        return;
    }
    moe_build_routes(topk_ids, out_offsets, sorted_pairs, tile_expert, tile_off,
                     tile_cnt, out_num_tiles, M, tile_m, active);
}

// ===========================================================================
// 4. Masked decode with persistent cp.async.bulk 16-row streaming and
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
// Streaming kernels load whole rows. Give the weight transfer a lower
// L2 retention priority so activations remain available to other blocks.
template<bool Stream = false>
__device__ __forceinline__ void bulk_load_smem(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    if constexpr (Stream) {
        uint64_t policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     :: "r"(smem_u32_addr(dst)), "l"(src), "r"(bytes), "r"(smem_u32_addr(bar)), "l"(policy) : "memory");
    } else {
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(smem_u32_addr(dst)), "l"(src), "r"(bytes), "r"(smem_u32_addr(bar)) : "memory");
    }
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

// A single 18 KiB weight stage plus 4.5 KiB of split-K partials
// leaves room for four resident blocks. Each block computes eight
// gate and eight up rows, pairing them within the same HMMA.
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
    pdl_wait();
    pdl_launch_dependents();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int kBlocksPerRow = kHiddenSize / 64;                      // 32
    constexpr int kRowBytes     = kBlocksPerRow * sizeof(BlockNvfp4);    // 1152 B (16B aligned!)
    constexpr int kHalfBytes    = 8 * kRowBytes;                         // 9216 B
    constexpr int kStageBytes   = 2 * kHalfBytes;                        // 18432 B
    constexpr int kSubTiles     = kExpertFfSize / 8;                     // 64 subtiles per expert tile

    // Skew two-row chunks so the eight groups no longer all address
    // the same bank range at the 1152-byte row pitch.
    constexpr int kChunks = 4;
    constexpr int kChunkBytes = kHalfBytes / kChunks;
    constexpr int kPitch = kChunkBytes + 16;
    __shared__ __align__(128) uint8_t smem_tile[2 * kChunks * kPitch];
    __shared__ float partial[8][16][9];
    __shared__ __align__(8) uint64_t bar;

    const int work = *d_num_tiles * kSubTiles;
    if (static_cast<int>(blockIdx.x) >= work) return;
    if (threadIdx.x == 0) {
        mb_init_1(&bar);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // A bounded grid avoids launching blocks for every possible route.
    uint32_t phase = 0;
    for (int item = blockIdx.x; item < work; item += gridDim.x, phase ^= 1u) {
        const int ti = item / kSubTiles;
        const int r0 = (item % kSubTiles) * 8;
        const int tid  = static_cast<int>(threadIdx.x); // 0..255
        const int wp   = tid >> 5;                      // 0..7 (each warp owns 4 BlockNvfp4 blocks: kb = wp + 8*j!)
        const int lane = tid & 31;
        const int g    = lane >> 2;                     // 0..7
        const int c    = lane & 3;                      // 0..3

        const uint8_t* exp_ptr = experts_base + static_cast<uint64_t>(tile_expert[ti]) * expert_stride;
        if (tid < 32) {
            __syncwarp();
            const uint8_t* src_g   = exp_ptr + static_cast<size_t>(r0) * kRowBytes;
            const uint8_t* src_u   = exp_ptr + kExpertMatrixBytes + static_cast<size_t>(r0) * kRowBytes;
            if (lane == 0) mb_expect_tx(&bar, kStageBytes);
            __syncwarp();
            if (lane < 2 * kChunks) {
                const auto* src = (lane < kChunks ? src_g : src_u) + (lane % kChunks) * kChunkBytes;
                bulk_load_smem<true>(smem_tile + lane * kPitch, src, kChunkBytes, &bar);
            }
        }
        uint2 xb[4][4];
        const int t_off = tile_off[ti];
        const int t_cnt = tile_cnt[ti];
        const float4 tail = *reinterpret_cast<const float4*>(exp_ptr + 3 * kExpertMatrixBytes);
        int epilogue_pair = 0;
        float epilogue_scale = 0.0f;
        if (tid < t_cnt * 8) {
            epilogue_pair = sorted_pairs[t_off + tid / 8];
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

        // All prior readers of the partial sums have finished here.
        __syncthreads();
        mb_wait_parity(&bar, phase);

        const auto* gate_row = smem_tile + g * kRowBytes + (g / 2) * 16;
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

        // Keep the eight-way FP32 reduction tree independent of routing.
        const int c0 = 2 * c;
        const int c1 = c0 + 1;
        if (c0 < t_cnt) {
            partial[c0][g][wp]     = acc[0];
            partial[c0][g + 8][wp] = acc[2];
        }
        if (c1 < t_cnt) {
            partial[c1][g][wp]     = acc[1];
            partial[c1][g + 8][wp] = acc[3];
        }
        // Publish the sums and permit the next weight transfer.
        __syncthreads();

        if (tid < t_cnt * 8) {
            const int col = tid >> 3;
            const int rl  = tid & 7;
            const float* pg = partial[col][rl];
            const float* pu = partial[col][rl + 8];
            const float g_sum = ((pg[0] + pg[4]) + (pg[2] + pg[6])) + ((pg[1] + pg[5]) + (pg[3] + pg[7]));
            const float u_sum = ((pu[0] + pu[4]) + (pu[2] + pu[6])) + ((pu[1] + pu[5]) + (pu[3] + pu[7]));
            const int pair_idx = epilogue_pair;
            const float sx     = epilogue_scale;
            out_routed_interm[static_cast<size_t>(pair_idx) * kExpertFfSize + r0 + rl] =
                fast_silu(g_sum * (sx * tail.x)) * (u_sum * (sx * tail.y));
        }
    }
#endif
}

template<bool Bf16Down>
__device__ __forceinline__ void moe_store_down(float* dst, int offset, float value) {
    if constexpr (Bf16Down)
        reinterpret_cast<__nv_bfloat16*>(dst)[offset] = __float2bfloat16_rn(value);
    else
        dst[offset] = value;
}

// Each block streams 16 down rows and scatters by original token and expert slot.
template<bool Bf16Down>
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
    pdl_wait();
    pdl_launch_dependents();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr int kBlocksPerRow = kExpertFfSize / 64;                    // 8
    constexpr int kRowBytes     = kBlocksPerRow * sizeof(BlockNvfp4);    // 288 B (16B aligned!)
    constexpr int kStageBytes   = 16 * kRowBytes;                        // 4608 B
    constexpr int kSubTiles     = kHiddenSize / 16;                      // 128 subtiles per expert tile

    __shared__ __align__(128) uint8_t smem_tile[kStageBytes];
    __shared__ float partial[8][16][9];
    __shared__ __align__(8) uint64_t bar;

    const int work = *d_num_tiles * kSubTiles;
    if (static_cast<int>(blockIdx.x) >= work) return;
    if (threadIdx.x == 0) {
        mb_init_1(&bar);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // A bounded grid avoids launching blocks for every possible route.
    uint32_t phase = 0;
    for (int item = blockIdx.x; item < work; item += gridDim.x, phase ^= 1u) {
        const int ti = item / kSubTiles;
        const int r0 = (item % kSubTiles) * 16;
        const int tid  = static_cast<int>(threadIdx.x); // 0..255
        const int wp   = tid >> 5;                      // 0..7 (each warp owns 1 BlockNvfp4 block: kb = wp!)
        const int lane = tid & 31;
        const int g    = lane >> 2;
        const int c    = lane & 3;

        const uint8_t* exp_ptr = experts_base + static_cast<uint64_t>(tile_expert[ti]) * expert_stride;
        if (tid == 0) {
            const uint8_t* src_d   = exp_ptr + 2 * kExpertMatrixBytes + static_cast<size_t>(r0) * kRowBytes;
            mb_expect_tx(&bar, kStageBytes);
            bulk_load_smem<true>(smem_tile, src_d, kStageBytes, &bar);
        }
        uint2 xb[4];
        const int t_off = tile_off[ti];
        const int t_cnt = tile_cnt[ti];
        const float4 tail = *reinterpret_cast<const float4*>(exp_ptr + 3 * kExpertMatrixBytes);
        int epilogue_pair = 0;
        float epilogue_scale = 0.0f;
        if (tid < t_cnt * 16) {
            epilogue_pair = sorted_pairs[t_off + tid / 16];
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

        // All prior readers of the partial sums have finished here.
        __syncthreads();
        mb_wait_parity(&bar, phase);

        const BlockNvfp4& bd0 = reinterpret_cast<const BlockNvfp4*>(smem_tile + g * kRowBytes)[wp];
        const BlockNvfp4& bd1 = reinterpret_cast<const BlockNvfp4*>(smem_tile + (g + 8) * kRowBytes)[wp];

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

        // Keep the eight-way FP32 reduction tree independent of routing.
        const int c0 = 2 * c;
        const int c1 = c0 + 1;
        if (c0 < t_cnt) {
            partial[c0][g][wp]     = acc[0];
            partial[c0][g + 8][wp] = acc[2];
        }
        if (c1 < t_cnt) {
            partial[c1][g][wp]     = acc[1];
            partial[c1][g + 8][wp] = acc[3];
        }
        // Publish the sums and permit the next weight transfer.
        __syncthreads();

        if (tid < t_cnt * 16) {
            const int col = tid >> 4;
            const int rl  = tid & 15;
            const float* pd = partial[col][rl];
            const float d_sum = ((pd[0] + pd[4]) + (pd[2] + pd[6])) + ((pd[1] + pd[5]) + (pd[3] + pd[7]));
            const int pair_idx = epilogue_pair;
            const float sx     = epilogue_scale;
            moe_store_down<Bf16Down>(out_routed_down, pair_idx * kHiddenSize + r0 + rl,
                                     d_sum * (sx * tail.z));
        }
    }
#endif
}

// ===========================================================================
// 5. Grouped MoE from M=12 uses native Blackwell sm_121a mxf4nvf4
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
template <int NBL, int Cols, bool LaneOrder, bool OneTerm, int RowThreads = 32>
__device__ __forceinline__ void moe_fp4_quantize_row(
        const float* __restrict__ x, uint8_t* __restrict__ out_a4_codes,
        uint8_t* __restrict__ out_a4_scales, float* __restrict__ out_gs, int r, bool live = true) {
    constexpr int kNb = Cols / 16;
    static_assert(NBL * RowThreads == kNb);
    const int lane = threadIdx.x % RowThreads;
    const float* xr = x + static_cast<size_t>(live ? r : 0) * Cols;
    float bm[NBL];
    float amax = 0.0f;

    #pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + RowThreads * i;
        const float4* p4 = reinterpret_cast<const float4*>(xr + 16 * b);
        float m = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = live ? p4[q] : float4{};
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        bm[i] = m;
        amax  = fmaxf(amax, m);
    }
    amax = warp_reduce_max(amax);
    if constexpr (RowThreads == 128) {
        // Four warps per row. An inactive half-CTA participates in the
        // barrier but neither reads its padded row nor publishes any codes.
        __shared__ float maxima[8];
        if ((lane & 31) == 0) maxima[threadIdx.x / 32] = amax;
        __syncthreads();
        if (!live) return;
        const float* mx = maxima + (threadIdx.x / 128) * 4;
        amax = fmaxf(fmaxf(mx[0], mx[1]), fmaxf(mx[2], mx[3]));
    }

    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) out_gs[r] = g;
    const float raw_inv_g = (g > 0.0f) ? (1.0f / g) : 0.0f;
    const float inv_g     = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;

    static_assert(!OneTerm || LaneOrder);
    constexpr int terms = OneTerm ? 1 : 2;
    uint8_t* row_codes = out_a4_codes + static_cast<size_t>(r) * (terms * Cols / 2);
    uint8_t* row_scales = out_a4_scales + static_cast<size_t>(r) * (terms * kNb);

    #pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + RowThreads * i;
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
        if constexpr (OneTerm) {
            // Keep the first term's exact lane order. The compact plane
            // uses one uint2 of codes and one scale word per MMA lane.
            const bool high = (b & 2) != 0;
            const uint32_t p = __shfl_xor_sync(0xffffffffu, high ? w1[0] : w1[1], 2);
            const int slot = (b & ~3) + 2 * (b & 1) + high;
            reinterpret_cast<uint2*>(row_codes)[slot] =
                high ? make_uint2(p, w1[1]) : make_uint2(w1[0], p);
            row_scales[b] = static_cast<uint8_t>(sb1);
            continue;
        }

        const float m2    = residual_nvfp4(xv, w1, sd1_g);
        const __nv_fp8_storage_t sb2 = __nv_cvt_float_to_fp8(m2 * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd2   = fp16_bits_to_f32(__nv_cvt_fp8_to_halfraw(sb2, __NV_E4M3).x);
        const float sd2_g = sd2 * g;
        const float rinv2 = (sd2_g > 0.0f) ? (1.0f / sd2_g) : 0.0f;
        const float inv2  = isfinite(rinv2) ? rinv2 : 0.0f;
        uint32_t w2[2];
        pack_e2m1_sub16(xv, inv2, w2);

        if constexpr (LaneOrder) {
            // Pack both terms for a single MMA lane into one aligned vector.
            // A pair of lanes owns the two halves of each K=64 fragment.
            const bool high = (b & 2) != 0;
            const uint32_t p = __shfl_xor_sync(0xffffffffu, high ? w1[0] : w1[1], 2);
            const uint32_t q = __shfl_xor_sync(0xffffffffu, high ? w2[0] : w2[1], 2);
            const int slot = (b & ~3) + 2 * (b & 1) + high;
            reinterpret_cast<uint4*>(row_codes)[slot] =
                high ? make_uint4(p, w1[1], q, w2[1]) : make_uint4(w1[0], p, w2[0], q);
            const int sc = (b >> 2) * 8 + (b & 3);
            row_scales[sc]     = static_cast<uint8_t>(sb1);
            row_scales[sc + 4] = static_cast<uint8_t>(sb2);
        } else {
            const int b1 = (b >> 3) * 16 + (b & 7);
            const int b2 = b1 + 8;
            *reinterpret_cast<uint2*>(row_codes + 8 * b1) = make_uint2(w1[0], w1[1]);
            *reinterpret_cast<uint2*>(row_codes + 8 * b2) = make_uint2(w2[0], w2[1]);
            row_scales[b1] = static_cast<uint8_t>(sb1);
            row_scales[b2] = static_cast<uint8_t>(sb2);
        }
    }
}

template <int NBL, int Cols, bool LaneOrder = false, bool OneTerm = false>
__global__ __launch_bounds__(128)
void moe_fp4_quantize_kernel(const float* __restrict__ x,
                                   uint8_t* __restrict__ out_a4_codes,
                                   uint8_t* __restrict__ out_a4_scales,
                                   float* __restrict__ out_gs,
                                   int n_rows, const uint8_t* active = nullptr,
                                   const int32_t* live_pairs = nullptr) {
    if constexpr (LaneOrder) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int r    = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (r >= n_rows) return;
    if constexpr (LaneOrder) {
        // Gate/up gathers original rows. Down reads only the compact CSR prefix.
        if (active && !active[r]) return;
        if (live_pairs && r >= *live_pairs) return;
    }
    moe_fp4_quantize_row<NBL, Cols, LaneOrder, OneTerm>(x, out_a4_codes, out_a4_scales, out_gs, r);
}

// CTA 0 selects experts and builds the CSR from shared IDs. The remaining
// CTAs pack the same layer input independently, two rows per CTA. Neither
// output aliases the shared expert's Q8 slabs.
template<bool OneTerm>
__global__ __launch_bounds__(256)
void moe_decode_routes_kernel(const float* __restrict__ logits, const float* __restrict__ x,
                              int32_t* __restrict__ ids, float* __restrict__ weights,
                              int32_t* __restrict__ offsets, int32_t* __restrict__ pairs,
                              int32_t* __restrict__ tile_expert, int32_t* __restrict__ tile_off,
                              int32_t* __restrict__ tile_cnt, int32_t* __restrict__ num_tiles,
                              uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                              float* __restrict__ gs, int M, const uint8_t* active) {
    pdl_wait();
    pdl_launch_dependents();
    if (blockIdx.x != 0) {
        const int r = (blockIdx.x - 1) * 2 + threadIdx.x / 128;
        moe_fp4_quantize_row<1, kHiddenSize, true, OneTerm, 128>(
            x, codes, scales, gs, r, r < M && active[r]);
        return;
    }

    __shared__ int32_t picks[16 * kNumExpertsUsed];
    const int lane = threadIdx.x & 31;
    for (int m = threadIdx.x / 32; m < M; m += 8) {
        const int e = moe_top8_row(logits, ids, weights, m);
        if (lane < kNumExpertsUsed) picks[m * kNumExpertsUsed + lane] = e;
    }
    // The first barrier in moe_build_routes also publishes picks.
    moe_build_routes(picks, offsets, pairs, tile_expert, tile_off, tile_cnt, num_tiles, M, 16, active);
}

// Split K over eight warps. A is 8 gate + 8 up rows (or 16 down rows),
// B is one or two groups of eight tokens in the quantizer's lane order.
// Each warp writes one 16 x 8 FP32 tile. XOR the column-pair bits into
// the bank index so both MMA lanes and contiguous output rows use all banks.
__device__ __forceinline__ int moe_partial_index(int col, int row) {
    return (col * 16 + row) ^ ((col & 6) << 2);
}

__device__ __forceinline__ float moe_sum_split8(const float partial[8][128], int i) {
    return ((partial[0][i] + partial[4][i]) + (partial[2][i] + partial[6][i])) +
           ((partial[1][i] + partial[5][i]) + (partial[3][i] + partial[7][i]));
}

template<bool GateUp, bool Bf16Down = false, bool Pipeline = false, bool OneTerm = false, bool Duo = false, bool EarlyTransfer = false, bool Max8 = false>
__global__ __launch_bounds__(256, GateUp ? 4 : Max8 ? 6 : 5)
void moe_fp4_bulk_kernel(const uint8_t* __restrict__ experts_base,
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
    if constexpr (!EarlyTransfer) {
        pdl_wait();
        pdl_launch_dependents();
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr int K = GateUp ? kHiddenSize : kExpertFfSize;
    // Pair adjacent gate/up subtiles, reuse both terms of each
    // activation fragment and preserve the split-K accumulation order.
    constexpr int kTiles = Duo ? 2 : 1;
    constexpr int kColTiles = Max8 ? 1 : 2;
    static_assert(!Duo || (GateUp && !Pipeline));
    constexpr int kRows = GateUp ? 8 : 16;
    constexpr int kSubTiles = (GateUp ? kExpertFfSize : kHiddenSize) / (kRows * kTiles);
    constexpr int kBlocks = K / 64;
    constexpr int kRowBytes = kBlocks * sizeof(BlockNvfp4);
    // Skew the 1152-byte rows by four banks. Down fits in one bulk copy.
    constexpr int kPitch = kRowBytes + (GateUp ? 16 : 0);
    static_assert(kBlocks == (GateUp ? 32 : 8) && kRowBytes % 16 == 0);
    constexpr int kStages = Pipeline ? 2 : 1;
    __shared__ __align__(128) uint8_t stages[kStages][kTiles * 16 * kPitch];
    __shared__ float partial[GateUp ? 1 : kColTiles][8][128];
    __shared__ __align__(8) uint64_t bar;
    static_assert(sizeof(stages) + sizeof(partial) + sizeof(bar) < 48 * 1024);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, c = lane & 3;
    if (tid == 7 * 32) {
        mb_init_1(&bar);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    const int first = blockIdx.x;
    const int work = *num_tiles * kSubTiles;
    __syncthreads();

    auto transfer = [&](int item, int slot) {
        if (warp == 7) {
            const int ti = item / kSubTiles;
            const int r0 = (item % kSubTiles) * kRows * kTiles;
            const auto* base = experts_base + static_cast<uint64_t>(tile_expert[ti]) * expert_stride;
            auto* stage = stages[slot];
            // Account only for payload bytes, excluding the row skew.
            if (lane == 0) mb_expect_tx(&bar, kTiles * 16 * kRowBytes);
            if constexpr (GateUp) {
                __syncwarp();
                if (lane < 16 * kTiles) {
                    const auto* src = base + ((lane & 8) ? kExpertMatrixBytes : 0)
                                           + (r0 + (lane / 16) * 8 + (lane & 7)) * kRowBytes;
                    bulk_load_smem<true>(stage + lane * kPitch, src, kRowBytes, &bar);
                }
            } else if (lane == 0) {
                const auto* src = base + 2 * kExpertMatrixBytes + r0 * kRowBytes;
                bulk_load_smem<true>(stage, src, 16 * kRowBytes, &bar);
            }
        }
    };

    // Only the route table and immutable weights are ready early. Even
    // empty CTAs must acquire the parent before releasing the next grid.
    if (first < work) transfer(first, 0);
    if constexpr (EarlyTransfer) {
        pdl_wait();
        pdl_launch_dependents();
    }
    uint32_t phase = 0;
    for (int item = first; item < work; item += gridDim.x, phase ^= 1u) {
        auto* stage = stages[Pipeline ? phase : 0];
        const int ti = item / kSubTiles;
        const int r0 = (item % kSubTiles) * kRows * kTiles;
        const auto* base = experts_base + static_cast<uint64_t>(tile_expert[ti]) * expert_stride;
        const int start = tile_off[ti], count = tile_cnt[ti];
        const float4 tail = *reinterpret_cast<const float4*>(base + 3 * kExpertMatrixBytes);
        const int col = tid / kRows, row = tid % kRows;
        int dst = 0;
        float sx = 0.0f;
        if (col < count) {
            const int pair = sorted_pairs[start + col];
            dst = GateUp ? start + col : pair;
            sx = gs[GateUp ? pair / kNumExpertsUsed : start + col];
        }

        int tok[kColTiles];
        #pragma unroll
        for (int h = 0; h < kColTiles; ++h) {
            const int t = group + 8 * h;
            const int pos = start + t;
            tok[h] = t < count ? (GateUp ? sorted_pairs[pos] / kNumExpertsUsed : pos) : -1;
        }

        float acc[kTiles][kColTiles][4] = {};
        // Two row tiles and two column tiles already keep 16 accumulators
        // live. Don't overlap four K steps in that register-limited case.
        #pragma unroll (Duo && !Max8 ? 1 : kBlocks / 8)
        for (int j = 0; j < kBlocks / 8; ++j) {
            const int kb = warp + 8 * j;
            uint4 b[kColTiles] = {};
            uint2 sb[kColTiles] = {};
            #pragma unroll
            for (int h = 0; h < kColTiles; ++h) {
                if (tok[h] >= 0) {
                    if constexpr (OneTerm) {
                        const uint2 q = reinterpret_cast<const uint2*>(codes + tok[h] * (K / 2))[kb * 4 + c];
                        b[h].x = q.x;
                        b[h].y = q.y;
                        sb[h].x = reinterpret_cast<const uint32_t*>(scales + tok[h] * (K / 16))[kb];
                    } else {
                        b[h] = reinterpret_cast<const uint4*>(codes + tok[h] * K)[kb * 4 + c];
                        sb[h] = reinterpret_cast<const uint2*>(scales + tok[h] * (K / 8))[kb];
                    }
                }
            }
            if (j == 0) {
                // All readers of the previous item's partials are done. Every
                // thread waits once per item, even for a one-column tail.
                __syncthreads();
                mb_wait_parity(&bar, phase);
                if constexpr (Pipeline) {
                    // Retire every waiter before advancing the single
                    // mbarrier to the next phase. Warp 7 fills the other
                    // buffer while the CTA consumes this tile.
                    __syncthreads();
                    const int next = item + gridDim.x;
                    if (next < work) transfer(next, phase ^ 1u);
                }
            }

            #pragma unroll
            for (int tile = 0; tile < kTiles; ++tile) {
                // The A fragment interleaves rows g and g+8 for each K half.
                // Even and odd lanes supply the corresponding four-byte scales.
                const auto& lo = reinterpret_cast<const BlockNvfp4*>(stage + (16 * tile + group) * kPitch)[kb];
                const auto& hi = reinterpret_cast<const BlockNvfp4*>(stage + (16 * tile + group + 8) * kPitch)[kb];
                const auto* q0 = reinterpret_cast<const uint32_t*>(lo.qs);
                const auto* q1 = reinterpret_cast<const uint32_t*>(hi.qs);
                const uint32_t a[4] = {q0[c], q1[c], q0[c + 4], q1[c + 4]};
                const auto* d = (lane & 1) ? hi.d : lo.d;
                const uint32_t sa = sanitize_ue4m3_x4(*reinterpret_cast<const uint32_t*>(d));
                #pragma unroll
                for (int h = 0; h < kColTiles; ++h) {
                    if (h == 1 && count <= 8) break;
                    mma_nvfp4_m16n8k64_ue4m3(acc[tile][h], a, b[h].x, b[h].y, sa, sb[h].x);
                    if constexpr (!OneTerm)
                        mma_nvfp4_m16n8k64_ue4m3(acc[tile][h], a, b[h].z, b[h].w, sa, sb[h].y);
                }
            }
        }
        auto publish = [&](int h, int tile) {
            float* p = partial[GateUp ? 0 : h][warp];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                p[moe_partial_index(2 * c + (i & 1), group + 8 * (i >> 1))] = acc[tile][h][i];
        };
        // Publishing the partials also retires all weight readers before
        // warp 7 can issue the next transfer. Only gate/up needs to reuse
        // its 4 KiB buffer when the tile has more than eight columns.
        const int i = moe_partial_index(col & 7, row);
        if constexpr (GateUp) {
            #pragma unroll
            for (int tile = 0; tile < kTiles; ++tile) {
                if (tile) __syncthreads();
                #pragma unroll
                for (int h = 0; h < kColTiles; ++h) {
                    if (h == 1 && count <= 8) break;
                    if (h == 1) __syncthreads();
                    publish(h, tile);
                    __syncthreads();
                    if (col < count && (Max8 || col / 8 == h)) {
                        const float gate = moe_sum_split8(partial[0], i);
                        const float up = moe_sum_split8(partial[0], i ^ 8);
                        out_dst[dst * kExpertFfSize + r0 + tile * 8 + row] =
                            fast_silu(gate * (sx * tail.x)) * (up * (sx * tail.y));
                    }
                }
            }
        } else {
            publish(0, 0);
            if constexpr (!Max8) {
                if (count > 8) publish(1, 0);
            }
            __syncthreads();
            if (col < count) {
                const float down = moe_sum_split8(partial[Max8 ? 0 : col / 8], i);
                moe_store_down<Bf16Down>(out_dst, dst * kHiddenSize + r0 + row, down * (sx * tail.z));
            }
        }
        if constexpr (!Pipeline) {
            const int next = item + gridDim.x;
            if (next < work) transfer(next, 0);
        }
    }
#endif
}

template<bool GateUp, bool EarlyTransfer>
auto select_moe_bulk(int rows, bool pipeline, bool one_term, bool duo = false) {
    auto select = [&](auto single) {
        // Top-8 picks are distinct, so an expert gets at most one pair per row.
        constexpr bool Max8 = decltype(single)::value;
        if constexpr (GateUp) {
            if (duo && !pipeline && !one_term)
                return moe_fp4_bulk_kernel<true, false, false, false, true, EarlyTransfer, Max8>;
        }
        if (pipeline)
            return one_term ? moe_fp4_bulk_kernel<GateUp, false, true, true, false, EarlyTransfer, Max8>
                            : moe_fp4_bulk_kernel<GateUp, false, true, false, false, EarlyTransfer, Max8>;
        return one_term ? moe_fp4_bulk_kernel<GateUp, false, false, true, false, EarlyTransfer, Max8>
                        : moe_fp4_bulk_kernel<GateUp, false, false, false, false, EarlyTransfer, Max8>;
    };
    return rows <= 8 ? select(std::true_type{}) : select(std::false_type{});
}

// High-occupancy 4-warp (GateUp, 19 KiB smem -> 20 warps/SM) / 8-warp (Down, 38 KiB smem -> 16 warps/SM)
// sequential-K native Blackwell mxf4nvf4 streaming kernel for unmasked M = 25..256 prefill:
//   - Streams weights in 8-block (288 B/row) cp.async.bulk chunks per warp (16-byte aligned!)
//   - Accumulates k = 0..(K/64)-1 sequentially in exact 0-ULP bitwise parity with moe_fp4_grouped_mxf4_kernel (M >= 257)!
template <bool GateUp>
__global__ __launch_bounds__(GateUp ? 128 : 256)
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
    pdl_wait();
    pdl_launch_dependents();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr int kWarps      = GateUp ? 4 : 8;
    constexpr int K           = GateUp ? kHiddenSize : kExpertFfSize;
    constexpr int kFullRowB   = (K / 64) * sizeof(BlockNvfp4); // 1152 B (GateUp) or 288 B (Down)
    constexpr int kChunkBlks  = 8;                             // 8 BlockNvfp4 = 288 B (16B aligned!)
    constexpr int kChunkRowB  = kChunkBlks * sizeof(BlockNvfp4);
    constexpr int kRowPitch   = kChunkRowB + 16;               // 304 B (16B aligned + bank skew!)
    constexpr int kNumChunks  = (K / 64) / kChunkBlks;         // 4 (GateUp) or 1 (Down)

    __shared__ __align__(128) uint8_t stage[kWarps][16 * kRowPitch];
    __shared__ __align__(8) uint64_t bars[kWarps];

    const int y = static_cast<int>(blockIdx.y);
    if (y >= *num_tiles) return;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int group = lane >> 2;
    const int c     = lane & 3;
    const int rb    = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int r0    = rb * (GateUp ? 8 : 16);

    const int expert = tile_expert[y];
    const int start  = tile_off[y];
    const int count  = tile_cnt[y];
    const uint8_t* base = experts_base + static_cast<uint64_t>(expert) * expert_stride;
    const uint8_t* src0 = base + (GateUp ? 0 : 2 * kExpertMatrixBytes) + static_cast<size_t>(r0) * kFullRowB;
    uint64_t* bar = &bars[warp];

    if (lane == 0) {
        mb_init_1(bar);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncwarp();

    const float4 tail = *reinterpret_cast<const float4*>(base + 3 * kExpertMatrixBytes);
    int tok[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int t = group + 8 * h;
        const int pos = start + (t < count ? t : 0);
        tok[h] = GateUp ? (sorted_pairs[pos] >> 3) : pos;
    }
    const uint4* a0  = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(tok[0]) * K) + c;
    const uint4* a1  = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(tok[1]) * K) + c;
    const uint2* asc = reinterpret_cast<const uint2*>(scales + static_cast<size_t>((lane & 1) ? tok[1] : tok[0]) * (K / 8));
    const uint8_t* b_row = stage[warp] + group * kRowPitch;

    float acc[2][4] = {};

    for (int ck = 0; ck < kNumChunks; ++ck) {
        if (ck > 0) __syncwarp();
        if (lane == 0) mb_expect_tx(bar, 16 * kChunkRowB);
        __syncwarp();
        if (lane < 16) {
            const uint8_t* row_src = GateUp
                ? (src0 + (lane >= 8 ? kExpertMatrixBytes : 0) + static_cast<size_t>(lane & 7) * kFullRowB + ck * kChunkRowB)
                : (src0 + static_cast<size_t>(lane) * kFullRowB + ck * kChunkRowB);
            bulk_load_smem<true>(stage[warp] + lane * kRowPitch, row_src, kChunkRowB, bar);
        }
        mb_wait_parity(bar, static_cast<uint32_t>(ck & 1));

        #pragma unroll
        for (int kl = 0; kl < kChunkBlks; ++kl) {
            const int k = ck * kChunkBlks + kl;
            const uint4 lo = a0[4 * k], hi = a1[4 * k];
            const uint2 as = asc[k];
            uint32_t b0[2], b1[2], sb[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint8_t* bp = b_row + r * (8 * kRowPitch) + kl * sizeof(BlockNvfp4);
                b0[r] = *reinterpret_cast<const uint32_t*>(bp + 4 + c * 4);
                b1[r] = *reinterpret_cast<const uint32_t*>(bp + 20 + c * 4);
                sb[r] = sanitize_ue4m3_x4(*reinterpret_cast<const uint32_t*>(bp));
            }
            uint32_t a[4]   = {lo.x, hi.x, lo.y, hi.y};
            uint32_t res[4] = {lo.z, hi.z, lo.w, hi.w};
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                mma_nvfp4_m16n8k64_ue4m3(acc[r], a, b0[r], b1[r], as.x, sb[r]);
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                mma_nvfp4_m16n8k64_ue4m3(acc[r], res, b0[r], b1[r], as.y, sb[r]);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int t = group + 8 * h;
        if (t >= count) continue;
        const float g = gs[tok[h]];
        if constexpr (GateUp) {
            const float sg = g * tail.x, su = g * tail.y;
            float* out = out_dst + static_cast<size_t>(start + t) * kExpertFfSize + r0 + c * 2;
            *reinterpret_cast<float2*>(out) = make_float2(
                fast_silu(acc[0][2 * h] * sg) * (acc[1][2 * h] * su),
                fast_silu(acc[0][2 * h + 1] * sg) * (acc[1][2 * h + 1] * su));
        } else {
            const float sd = g * tail.z;
            float* out = out_dst + static_cast<size_t>(sorted_pairs[start + t]) * kHiddenSize + r0 + c * 2;
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                *reinterpret_cast<float2*>(out + 8 * r) = make_float2(
                    acc[r][2 * h] * sd, acc[r][2 * h + 1] * sd);
        }
    }
#endif
}

// Wide prefill. Four warps use BK=128 to retain two CTAs per SM.
// Optional BF16 storage halves the traffic between down and combine.
// Both GEMMs and the weighted sum still accumulate in FP32.
template <bool IsGateUp, bool Bf16Down = false>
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
                const int offset = pair_idx * kHiddenSize + rb * kRowsBlock + warp_n * 32 + 2 * tig;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float x = acc[mt][r][2 * h] * sd;
                    const float y = acc[mt][r][2 * h + 1] * sd;
                    if constexpr (Bf16Down) {
                        reinterpret_cast<__nv_bfloat162*>(out_dst)[offset / 2 + 4 * r] =
                            __floats2bfloat162_rn(x, y);
                    } else {
                        *reinterpret_cast<float2*>(out_dst + offset + 8 * r) = make_float2(x, y);
                    }
                }
            }
        }
    }
#endif
}

// ===========================================================================
// 6. Deterministic k=0..7 Weighted Routed-Expert Sum + Gated Shared Expert
// ===========================================================================
template<bool Bf16Down>
__global__ __launch_bounds__(256)
void moe_deterministic_combine_kernel(const float* __restrict__ routed_down,
                                      const float* __restrict__ topk_w,
                                      const float* __restrict__ shexp_scale,
                                      float* __restrict__ inout_block_out,
                                      int M, const uint8_t* active) {
    pdl_wait();
    pdl_launch_dependents();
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
        const int offset = (m * kNumExpertsUsed + k) * kHiddenSize + d4;
        float4 rv;
        if constexpr (Bf16Down) {
            const auto raw = reinterpret_cast<const uint2*>(routed_down)[offset / 4];
            const auto lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const auto hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            rv = make_float4(lo.x, lo.y, hi.x, hi.y);
        } else {
            rv = *reinterpret_cast<const float4*>(routed_down + offset);
        }
        acc.x += w * rv.x;
        acc.y += w * rv.y;
        acc.z += w * rv.z;
        acc.w += w * rv.w;
    }

    *reinterpret_cast<float4*>(inout_block_out + static_cast<size_t>(m) * kHiddenSize + d4) = acc;
}

// The target graph is a single chain between MoE layers. Copy the node
// handle because CUDA owns the dependency array only until the next launch.
cudaError_t capture_tail(cudaStream_t stream, cudaGraphNode_t& tail) {
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t* deps = nullptr;
    size_t count = 0;
    const cudaError_t err = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, nullptr, &count);
    if (err != cudaSuccess) return err;
    if (status != cudaStreamCaptureStatusActive || count > 1) return cudaErrorIllegalState;
    tail = count ? deps[0] : nullptr;
    return cudaSuccess;
}

} // namespace

// ===========================================================================
// Public Entry Point: launch_moe_layer
// ===========================================================================
cudaError_t launch_moe_layer(const MoeLayerWeights& moe, int layer_idx, const float* d_mixed, float* d_block_out,
                             int M, const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                             const uint8_t* active_rows, bool scalar_order, bool capture, int reference_rows) {
    using namespace gemm_internal;
    (void)layer_idx;
    if (M <= 0 || !d_mixed || !d_block_out || !workspace) return cudaSuccess;

    const GemmWorkspaceView ws = make_workspace_view(workspace);

    for (int m0 = 0; m0 < M; m0 += kWorkspaceChunkM) {
        const int cur_m = (M - m0 < kWorkspaceChunkM) ? (M - m0) : kWorkspaceChunkM;
        const uint8_t* active = active_rows ? active_rows + m0 : nullptr;
        const float* x_chunk = d_mixed     + static_cast<size_t>(m0) * kHiddenSize;
        float* out_chunk     = d_block_out + static_cast<size_t>(m0) * kHiddenSize;

        // Scalar order fixes the BF16 reduction to the single-row GEMV
        // while still processing all rows in one grid.
        const auto* gate_w = static_cast<const uint16_t*>(moe.shexp_gate_inp.data);
        const bool bf16_router = !scalar_order && moe.router.dtype == TensorDType::BF16 &&
            moe.router.rows == kNumExperts && moe.router.cols == kHiddenSize && moe.router.data;
        const bool narrow_router = bf16_router && (active || cur_m >= 5) && cur_m <= 64;

        // Both branches read mixed. The BF16 router writes logits, picks and
        // the gate scale. The Q6_K expert writes q8_act, shexp_gu and out_chunk.
        // Only split the decode graph where the input and output are separate.
        const bool split_safe = narrow_router && active && moe.experts_base &&
            x_chunk != out_chunk && moe.shexp_gate.data && moe.shexp_up.data && moe.shexp_down.data &&
            moe.shexp_gate.dtype == TensorDType::Q6_K && moe.shexp_up.dtype == TensorDType::Q6_K &&
            moe.shexp_down.dtype == TensorDType::Q6_K;
#ifdef SF_DIRECT
        // Direct serializes QMDs in capture order. Keep router -> routes ->
        // shared -> routed linear so every adjacent pair can use a latch.
        constexpr bool parallel = false;
        const char* pdl_opt = capture ? std::getenv("SF_MOE_PDL") : nullptr;
        const bool narrow_pdl = capture && (!pdl_opt || std::atoi(pdl_opt) != 0);
#else
        const bool parallel = capture && split_safe;
#endif
        // Q6_K owns q8_act, so its branch cannot clobber the routed
        // expert's codes and scales in f16_act and f16_row_scale.
        static const bool allow_fusion = !std::getenv("SF_DISABLE_MOE_FUSION");
        const bool fused = allow_fusion && split_safe && cur_m <= 16;
        // Experimental, masked decode only. Keep prefill, scalar-order
        // and all default runs on their original activation precision.
        static const int one_term = [] {
            const char* value = std::getenv("SF_MOE_1TERM");
            return value ? std::atoi(value) : 0;
        }();
        const bool one_gu = active && (one_term == 1 || one_term == 2);
        const bool one_dn = active && (one_term == 1 || one_term == 3);
        static const bool stage_inputs = !std::getenv("SF_DISABLE_ROUTER_PACK");
        const bool can_stage = fused && stage_inputs && cur_m <= 16 && cache &&
            moe.shexp_gate.cols == kHiddenSize && moe.shexp_up.cols == kHiddenSize &&
            moe.shexp_gate.rows == kSharedExpertFfSize && moe.shexp_up.rows == kSharedExpertFfSize &&
            !cache->find_projection(moe.shexp_gate);
        const auto* packed_gate = can_stage ? cache->find_q6k(moe.shexp_gate.data) : nullptr;
        const auto* packed_up = can_stage ? cache->find_q6k(moe.shexp_up.data) : nullptr;
        const bool stage = packed_gate && packed_up;
        const auto& down = moe.shexp_down;
        const auto* packed_down = cur_m <= 32 && cache && down.data && down.dtype == TensorDType::Q6_K &&
                                  down.cols == kSharedExpertFfSize && down.rows == kHiddenSize
                                ? cache->find_q6k(down.data) : nullptr;
        auto launch_narrow = [&](dim3 grid, dim3 block, auto kernel, auto... args) {
#ifdef SF_DIRECT
            if (narrow_pdl) return launch_pdl(grid, block, stream, kernel, args...);
#endif
            PdlScope ordinary(false);
            launch_pdl(grid, block, stream, kernel, args...);
        };
        cudaGraphNode_t parent = nullptr, router_tail = nullptr;
        if (parallel && !stage) {
            const cudaError_t err = capture_tail(stream, parent);
            if (err != cudaSuccess) return err;
        }
        if (narrow_router) {
            const char* opt = std::getenv("SF_ROUTER_48");
            const bool merge = stage && cur_m <= 8 && opt && std::atoi(opt) != 0;
            const dim3 grid(kNumExperts / 16 + !merge + (stage ? kHiddenSize / 64 : 0), (cur_m + 7) / 8);
            const auto* w = static_cast<const uint16_t*>(moe.router.data);
            SharedExpertPrefetch weights_l2 = stage
                ? SharedExpertPrefetch{q6_weight_range(packed_gate), q6_weight_range(packed_up),
                                       q6_weight_range(packed_down)}
                : SharedExpertPrefetch{};
            const auto* swiz = cur_m <= 16 && cache ? cache->find_bf16_swiz(moe.router) : nullptr;
            if (swiz) {
#ifdef SF_DIRECT
                // The captured 40-layer chain favors all three matrices
                // at M=3..7 and less traffic outside that range.
                if (cur_m <= 2 || cur_m >= 8) weights_l2.down = {};
#endif
                const dim3 sw_grid(kNumExperts / 16 + (stage ? kHiddenSize / 64 : 1), grid.y);
                launch_narrow(sw_grid, 128, bf16_swiz_router_kernel,
                    swiz, x_chunk, ws.moe_logits, gate_w, ws.moe_shexp_scale, cur_m, ws.q8_act, weights_l2);
            } else if (cur_m <= 8) {
                launch_narrow(grid, 512, bf16_router_kernel<512>,
                    w, x_chunk, ws.moe_logits, gate_w, ws.moe_shexp_scale, cur_m, ws.q8_act, weights_l2);
            } else {
                launch_narrow(grid, 256, bf16_router_kernel<256>,
                    w, x_chunk, ws.moe_logits, gate_w, ws.moe_shexp_scale, cur_m, ws.q8_act, weights_l2);
            }
            if (parallel && stage) {
                // Both branches now depend on the router, which owns q8_act.
                const auto err = capture_tail(stream, parent);
                if (err != cudaSuccess) return err;
                if (!parent) return cudaErrorIllegalState;
            }
            if (fused) {
                auto* codes = reinterpret_cast<uint8_t*>(ws.f16_act);
                const auto routes = one_gu ? moe_decode_routes_kernel<true> : moe_decode_routes_kernel<false>;
                launch_narrow(1 + (cur_m + 1) / 2, 256, routes,
                    ws.moe_logits, x_chunk, ws.moe_topk_ids, ws.moe_topk_w, ws.moe_offsets,
                    ws.moe_sorted_pairs, ws.moe_tile_expert, ws.moe_tile_off, ws.moe_tile_cnt,
                    ws.moe_num_tiles, codes, codes + static_cast<size_t>(cur_m) * kHiddenSize,
                    ws.f16_row_scale, cur_m, active);
            } else {
                launch_narrow((cur_m + 3) / 4, 128, moe_softmax_top8_and_shexp_gate_kernel<false>,
                    ws.moe_logits, gate_w, x_chunk, ws.moe_topk_ids,
                    ws.moe_topk_w, ws.moe_shexp_scale, cur_m);
            }
        } else {
            if (bf16_router && cur_m > 64) {
                const dim3 grid(kNumExperts / 64, (cur_m + 31) / 32);
                bf16_wide_router_kernel<<<grid, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(moe.router.data), x_chunk, ws.moe_logits, cur_m);
            } else if (scalar_order && moe.router.dtype == TensorDType::BF16 && moe.router.data) {
                launch_bf16_linear(moe.router, x_chunk, ws.moe_logits, cur_m, stream, 1);
            } else {
                launch_linear(moe.router, x_chunk, ws.moe_logits, cur_m, cache, workspace, stream);
            }
            moe_softmax_top8_and_shexp_gate_kernel<true><<<(cur_m + 3) / 4, 128, 0, stream>>>(
                ws.moe_logits, gate_w, x_chunk, ws.moe_topk_ids,
                ws.moe_topk_w, ws.moe_shexp_scale, cur_m);
        }

        // Use tile_m = 16 uniformly across all decode / masked (active != nullptr) widths M = 1..64
        // AND unmasked M = 2..256 so every decode width M = 1..64 shares identical 8-warp mxf4nvf4 math!
        const int tile_m = cur_m <= 256 ? 16 : 64;
        auto build_routes = [&] {
            launch_narrow(1, 256, moe_build_csr_tiles_kernel,
                ws.moe_topk_ids, ws.moe_offsets, ws.moe_sorted_pairs, ws.moe_tile_expert,
                ws.moe_tile_off, ws.moe_tile_cnt, ws.moe_num_tiles, cur_m, tile_m, active,
                nullptr, nullptr, nullptr);
        };
        if (parallel) {
            // Q6_K uses q8_act. Build the CSR (and pack narrow activations)
            // on the router branch while the independent shared expert runs.
            if (!fused) build_routes();
            cudaError_t err = capture_tail(stream, router_tail);
            if (err != cudaSuccess) return err;
            if (!router_tail) return cudaErrorIllegalState;
            err = cudaStreamUpdateCaptureDependencies(stream, &parent, nullptr, parent ? 1 : 0,
                                                       cudaStreamSetCaptureDependencies);
            if (err != cudaSuccess) return err;
        }

        // 3. Shared Expert: Q6_K Gate + Up -> SwiGLU -> Down (written into out_chunk!)
        if (moe.shexp_gate.data && moe.shexp_up.data && moe.shexp_down.data) {
            float* d_sh_gate = ws.moe_shexp_gu;
            float* d_sh_up   = ws.moe_shexp_gu + static_cast<size_t>(cur_m) * kSharedExpertFfSize;
            if (stage) {
                launch_shared_pair_from_slabs(*packed_gate, *packed_up, d_sh_gate, d_sh_up,
                                              ws.q8_act, cur_m, stream);
            } else {
                launch_linear_pair(moe.shexp_gate, d_sh_gate, moe.shexp_up, d_sh_up,
                                   x_chunk, cur_m, cache, workspace, stream);
            }
            if (packed_down) {
                constexpr int threads = 128;
                static_assert(kSharedExpertFfSize % threads == 0);
                launch_narrow(cur_m * kSharedExpertFfSize / threads, threads, quantize_q6_swiglu_kernel,
                    d_sh_gate, d_sh_up, ws.q8_act);
                launch_q6_k_with_prequant(down, packed_down, ws.q8_act, kSharedExpertFfSize / 32,
                                          out_chunk, kHiddenSize, cur_m, stream);
            } else {
                launch_swiglu_f32(d_sh_gate, d_sh_up, d_sh_gate, cur_m * kSharedExpertFfSize, stream);
                launch_linear(down, d_sh_gate, out_chunk, cur_m, cache, workspace, stream);
            }
        } else {
            cudaMemsetAsync(out_chunk, 0, static_cast<size_t>(cur_m) * kHiddenSize * sizeof(float), stream);
        }

        // Join before launching the routed experts. Never replay an unjoined graph.
        if (router_tail) {
            const cudaError_t err = cudaStreamUpdateCaptureDependencies(
                stream, &router_tail, nullptr, 1, cudaStreamAddCaptureDependencies);
            if (err != cudaSuccess) return err;
        }

        // 4. Routed Experts (18.12 GiB 100% GPU-resident NVFP4_BLOCKS)
        if (!moe.experts_base) continue;

        if (scalar_order || (cur_m == 1 && !active)) {
            const int32_t* pairs = nullptr;
            if (cur_m > 1 || active) {
                moe_build_csr_tiles_kernel<<<1, 256, 0, stream>>>(
                    ws.moe_topk_ids, ws.moe_offsets, ws.moe_sorted_pairs, ws.moe_tile_expert,
                    ws.moe_tile_off, ws.moe_tile_cnt, ws.moe_num_tiles, cur_m, 8, active,
                    nullptr, nullptr, nullptr);
                pairs = ws.moe_sorted_pairs;
            }
            const dim3 gu_grid(8, kNumExpertsUsed * cur_m, kExpertFfSize / 32);
            moe_scalar_gate_up_swiglu_kernel<<<gu_grid, 128, 0, stream>>>(
                moe.experts_base, moe.expert_stride, ws.moe_topk_ids, x_chunk,
                ws.moe_routed_interm, pairs, ws.moe_offsets + kNumExperts);

            const dim3 down_grid(8, cur_m, kHiddenSize / 32);
            moe_scalar_down_and_combine_kernel<<<down_grid, 128, 0, stream>>>(
                moe.experts_base, moe.expert_stride, ws.moe_topk_ids, ws.moe_topk_w,
                ws.moe_shexp_scale, ws.moe_routed_interm, out_chunk, active);
        } else if (cur_m <= 256) {
            PdlScope pdl(capture);
            if (!parallel && !fused) build_routes();
            const int n_pairs = cur_m * kNumExpertsUsed;
            auto* codes = reinterpret_cast<uint8_t*>(ws.f16_act);
            auto* scales_gu = codes + static_cast<size_t>(cur_m) * kHiddenSize;
            auto* scales_dn = codes + static_cast<size_t>(n_pairs) * kExpertFfSize;

            if (active || cur_m <= 24) {
                // Decode / speculative tree M=1..64 (active != nullptr) and narrow M=2..24:
                // 8-warp persistent cp.async.bulk mxf4nvf4 split-K (0-ULP identical across all M=1..64!).
                if (!fused) {
                    const auto quant = one_gu ? moe_fp4_quantize_kernel<4, kHiddenSize, true, true>
                                              : moe_fp4_quantize_kernel<4, kHiddenSize, true>;
                    launch_narrow((cur_m + 3) / 4, 128, quant,
                        x_chunk, codes, scales_gu, ws.f16_row_scale, cur_m, active, nullptr);
                }
                // A/B the extra staging memory against CTA residency. 1
                // enables both projections, 2 gate/up only, 3 down only.
                static const int pipeline = [] {
                    const char* value = std::getenv("SF_MOE_PIPELINE");
                    return value ? std::atoi(value) : 0;
                }();
                const bool pipe_gu = pipeline == 1 || pipeline == 2;
                const bool pipe_dn = pipeline == 1 || pipeline == 3;
                static const bool duo = std::getenv("SF_MOE_DUO") != nullptr;
                // Only Direct's linear capture puts fused routes before down512.
                // Overlap GateUp's first bulk transfer with down512, while keeping
                // Down behind moe_fp4_quantize so 240+ bulk CTAs do not contend with M>8 quant.
                const bool early_gu = capture && !parallel && fused && packed_down;
                const auto gu = early_gu ? select_moe_bulk<true, true>(cur_m, pipe_gu, one_gu, duo)
                                         : select_moe_bulk<true, false>(cur_m, pipe_gu, one_gu, duo);
                const auto dn = select_moe_bulk<false, false>(cur_m, pipe_dn, one_dn);
                launch_pdl((pipe_gu ? 2 : 4) * kBlackwellSms, 256, stream, gu,
                    moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                    ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                    codes, scales_gu, ws.f16_row_scale, ws.moe_routed_interm);

                const int32_t* live_pairs = active ? ws.moe_offsets + kNumExperts : nullptr;
                const auto quant_dn = one_dn ? moe_fp4_quantize_kernel<1, kExpertFfSize, true, true>
                                             : moe_fp4_quantize_kernel<1, kExpertFfSize, true>;
                launch_pdl((n_pairs + 3) / 4, 128, stream, quant_dn,
                    ws.moe_routed_interm, codes, scales_dn, ws.f16_row_scale, n_pairs, nullptr, live_pairs);
                // With one 4 KiB partial tile, Max8 Down fits six 8-warp CTAs per SM.
                const int dn_ctas_per_sm = pipe_dn ? 4 : (cur_m <= 8 ? 6 : 5);
                launch_pdl(dn_ctas_per_sm * kBlackwellSms, 256, stream, dn,
                    moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                    ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                    codes, scales_dn, ws.f16_row_scale, ws.moe_routed_down);
            } else {
                // Unmasked prefill M = 25..256: 4-warp / 8-warp chunked cp.async.bulk sequential-K
                // (20 / 16 warps/SM AND 0-ULP bitwise identical to M >= 257 wide prefill!).
                const int max_active = (n_pairs < kNumExperts) ? n_pairs : kNumExperts;
                const int max_blks   = max_active + (n_pairs / tile_m);
                moe_fp4_quantize_kernel<4, kHiddenSize, true><<<(cur_m + 3) / 4, 128, 0, stream>>>(
                    x_chunk, codes, scales_gu, ws.f16_row_scale, cur_m);
                launch_pdl(dim3(kExpertFfSize / (4 * 8), max_blks), 128, stream, moe_fp4_stream_kernel<true>,
                    moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                    ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                    codes, scales_gu, ws.f16_row_scale, ws.moe_routed_interm);

                launch_pdl((n_pairs + 3) / 4, 128, stream, moe_fp4_quantize_kernel<1, kExpertFfSize, true>,
                    ws.moe_routed_interm, codes, scales_dn, ws.f16_row_scale, n_pairs,
                    static_cast<const uint8_t*>(nullptr), static_cast<const int32_t*>(nullptr));
                launch_pdl(dim3(kHiddenSize / (8 * 16), max_blks), 256, stream, moe_fp4_stream_kernel<false>,
                    moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                    ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                    codes, scales_dn, ws.f16_row_scale, ws.moe_routed_down);
            }

            const int total_vec4 = cur_m * (kHiddenSize >> 2);
            launch_pdl((total_vec4 + 255) / 256, 256, stream, moe_deterministic_combine_kernel<false>,
                ws.moe_routed_down, ws.moe_topk_w, ws.moe_shexp_scale, out_chunk, cur_m, active);
            if (pdl.status() != cudaSuccess) return pdl.status();
        } else {
            build_routes();
            const int n_pairs    = cur_m * kNumExpertsUsed;
            const int max_active = (n_pairs < kNumExperts) ? n_pairs : kNumExperts;
            const int max_blks   = max_active + (n_pairs / tile_m);

            // Carve 2-term NVFP4 planes inside ws.f16_act (80 MiB >= 18 MiB needed for 32,768 x 512!)
            uint8_t* a4_codes_gu  = reinterpret_cast<uint8_t*>(ws.f16_act);
            uint8_t* a4_scales_gu = a4_codes_gu + static_cast<size_t>(cur_m) * kHiddenSize;

            constexpr int rows_block = 128;
            dim3 gu_grid(kExpertFfSize / (rows_block / 2), max_blks);
            moe_fp4_quantize_kernel<4, kHiddenSize><<<(cur_m + 3) / 4, 128, 0, stream>>>(
                x_chunk, a4_codes_gu, a4_scales_gu, ws.f16_row_scale, cur_m);
            moe_fp4_grouped_mxf4_kernel<true><<<gu_grid, 128, 0, stream>>>(
                moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                a4_codes_gu, a4_scales_gu, ws.f16_row_scale, ws.moe_routed_interm);

            uint8_t* a4_codes_dn  = reinterpret_cast<uint8_t*>(ws.f16_act);
            uint8_t* a4_scales_dn = a4_codes_dn + static_cast<size_t>(n_pairs) * kExpertFfSize;

            // Preserve the long-prefill scratch policy for the 64-token tiles.
            const bool bf16_down = !active && cur_m >= 512 && (!reference_rows || reference_rows >= 512) &&
                                   cache && cache->bf16_moe_scratch;
            dim3 dn_grid(kHiddenSize / rows_block, max_blks);
            moe_fp4_quantize_kernel<1, kExpertFfSize><<<(n_pairs + 3) / 4, 128, 0, stream>>>(
                ws.moe_routed_interm, a4_codes_dn, a4_scales_dn, ws.f16_row_scale, n_pairs);
            auto down = bf16_down ? moe_fp4_grouped_mxf4_kernel<false, true>
                                  : moe_fp4_grouped_mxf4_kernel<false, false>;
            down<<<dn_grid, 128, 0, stream>>>(
                moe.experts_base, moe.expert_stride, ws.moe_tile_expert, ws.moe_tile_off,
                ws.moe_tile_cnt, ws.moe_num_tiles, ws.moe_sorted_pairs,
                a4_codes_dn, a4_scales_dn, ws.f16_row_scale, ws.moe_routed_down);

            const int total_vec4 = cur_m * (kHiddenSize >> 2);
            auto combine = bf16_down ? moe_deterministic_combine_kernel<true>
                                     : moe_deterministic_combine_kernel<false>;
            combine<<<(total_vec4 + 255) / 256, 256, 0, stream>>>(
                ws.moe_routed_down, ws.moe_topk_w, ws.moe_shexp_scale, out_chunk, cur_m, active);
        }
    }
    return cudaSuccess;
}

} // namespace sf::kernels
