// kernels/gemm/sf_gemm_workspace.cu — Workspace Allocation & Lossless sm_121a Tensor Core Weight Pre-Swizzler

#include "sf_gemm_common.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace sf::kernels {

namespace {

using namespace gemm_internal;

// Helper to extract unsigned 6-bit value [0..63] at index k in [0..255] of a Q6_K superblock
__device__ __forceinline__ uint8_t q6k_extract_u6(const BlockQ6_K& blk, int k) {
    const int half_idx = k >> 7;          // 0 or 1 (128-element half)
    const int rem128   = k & 127;
    const int quad     = rem128 >> 5;     // 0..3 (32-element quadrant)
    const int l        = rem128 & 31;     // 0..31

    const uint8_t ql_byte = blk.ql[half_idx * 64 + ((quad & 1) * 32) + l];
    const uint8_t low4    = (quad >= 2) ? (ql_byte >> 4) : (ql_byte & 0x0Fu);
    const uint8_t qh_byte = blk.qh[half_idx * 32 + l];
    const uint8_t high2   = (qh_byte >> (2 * quad)) & 0x03u;
    return static_cast<uint8_t>(low4 | (high2 << 4));
}

// GPU Kernel: Losslessly pre-swizzle raw GGUF Q8_0 [rows, cols] -> SwizzledQ8_0 (1.000x bytes!)
// Grid: (cols / 32, rows / 16), Block: 32 threads (1 warp)
__global__ void repack_q8_0_swizzled_kernel(const uint8_t* __restrict__ raw_bytes,
                                            uint4* __restrict__ out_frags,
                                            uint32_t* __restrict__ out_scales,
                                            int rows, int cols) {
    const int kb   = static_cast<int>(blockIdx.x);
    const int rt   = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int num_kb = cols / 32;
    const size_t row_bytes = static_cast<size_t>(num_kb) * sizeof(BlockQ8_0);

    const int r0 = rt * 16 + g;
    const int r1 = r0 + 8;

    const BlockQ8_0* b0 = reinterpret_cast<const BlockQ8_0*>(raw_bytes + static_cast<size_t>(r0) * row_bytes) + kb;
    const BlockQ8_0* b1 = reinterpret_cast<const BlockQ8_0*>(raw_bytes + static_cast<size_t>(r1) * row_bytes) + kb;

    auto pack4 = [](const int8_t* p) -> uint32_t {
        return (static_cast<uint32_t>(static_cast<uint8_t>(p[0])))
             | (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8)
             | (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16)
             | (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24);
    };

    uint4 frag;
    frag.x = pack4(b0->qs + 4 * t);
    frag.y = pack4(b1->qs + 4 * t);
    frag.z = pack4(b0->qs + 16 + 4 * t);
    frag.w = pack4(b1->qs + 16 + 4 * t);

    const size_t tile_blk_idx = static_cast<size_t>(rt) * num_kb + kb;
    out_frags[tile_blk_idx * 32 + lane] = frag;

    if (t == 0) {
        out_scales[tile_blk_idx * 8 + g] = static_cast<uint32_t>(b0->d) | (static_cast<uint32_t>(b1->d) << 16);
    }
}

// Quantize each 16-element group to the lowest-error of three UE4M3
// scales, then scatter the codes into native m16n8k64 fragment order.
__global__ __launch_bounds__(128)
void build_draft_nvfp4_head_kernel(const uint8_t* __restrict__ raw_q8_bytes,
                                   uint32_t* __restrict__ fragments,
                                   uint8_t* __restrict__ scales,
                                   const int32_t* __restrict__ ids, int base_rows) {
    const int v = blockIdx.x;
    const int token = ids && v < base_rows ? ids[v] : v;
    const int tid = threadIdx.x;
    const int kb = tid >> 2;
    const int sub = tid & 3;
    const BlockQ8_0* row_q8 = reinterpret_cast<const BlockQ8_0*>(
        raw_q8_bytes + static_cast<size_t>(token) * 64ULL * sizeof(BlockQ8_0));
    const BlockQ8_0& bq = row_q8[tid >> 1];
    const int half16    = (tid & 1) << 4;
    const float dw      = fp16_bits_to_f32(bq.d) * kDraftWeightScale;

    float w[16];
    float bmax = 0.0f;

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float val = dw * static_cast<float>(bq.qs[half16 + j]);
        w[j] = val;
        bmax = fmaxf(bmax, fabsf(val));

    }

    const uint8_t sb_init = static_cast<uint8_t>(
        __nv_cvt_float_to_fp8(bmax * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
    const int c_mid = (sb_init == 0x7Fu) ? 0x7Eu : static_cast<int>(sb_init);

    uint8_t  best_sb   = 0u;
    uint32_t best_w[2] = {0u, 0u};
    float    best_err2 = 1e38f;

    #pragma unroll
    for (int delta = -1; delta <= 1; ++delta) {
        const int cand_i   = min(126, max(0, c_mid + delta));
        const uint8_t cand = static_cast<uint8_t>(cand_i);
        const float sd     = ue4m3_to_f32(cand);
        const float inv    = (sd > 0.0f) ? (1.0f / sd) : 0.0f;
        uint32_t qw[2];
        pack_e2m1_sub16(w, inv, qw);

        float err2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t code = (qw[(j & 7) >> 2] >> (8 * (j & 3) + (j >= 8 ? 4 : 0))) & 15u;
            const float mag     = e2m1_mag_f32(code) * sd;
            const float deq     = (code & 8u) ? -mag : mag;
            const float diff    = w[j] - deq;
            err2 += diff * diff;
        }
        if (err2 < best_err2) {
            best_err2 = err2;
            best_sb   = cand;
            best_w[0] = qw[0];
            best_w[1] = qw[1];
        }
    }

    const int tile = (v >> 4) * 32 + kb;
    const int group = v & 7;
    const int high = (v >> 3) & 1;
    const int lane = group * 4 + 2 * (sub & 1);
    // Each lane holds [lo K lo row, lo K hi row, hi K lo row, hi K hi row].
    uint32_t* dst = fragments + (tile * 32 + lane) * 4 + high + (sub & 2);
    dst[0] = best_w[0];
    dst[4] = best_w[1];
    scales[(tile * 16 + group * 2 + high) * 4 + sub] = best_sb;
}

// GPU Kernel: Losslessly pre-swizzle raw GGUF Q6_K [rows, cols] -> SwizzledQ6_K (1.000x bytes!)
// Grid: (cols / 256, rows / 16), Block: 32 threads (1 warp)
__global__ void repack_q6_k_swizzled_kernel(const uint8_t* __restrict__ raw_bytes,
                                            uint2* __restrict__ out_ql,
                                            uint32_t* __restrict__ out_qh,
                                            uint32_t* __restrict__ out_sc,
                                            uint32_t* __restrict__ out_d,
                                            int rows, int cols) {
    const int sb   = static_cast<int>(blockIdx.x);
    const int rt   = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int num_sb = cols / 256;
    const size_t row_bytes = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);

    const int r0 = rt * 16 + g;
    const int r1 = r0 + 8;

    const BlockQ6_K& b0 = *(reinterpret_cast<const BlockQ6_K*>(raw_bytes + static_cast<size_t>(r0) * row_bytes) + sb);
    const BlockQ6_K& b1 = *(reinterpret_cast<const BlockQ6_K*>(raw_bytes + static_cast<size_t>(r1) * row_bytes) + sb);

    const size_t tile_sb_idx = static_cast<size_t>(rt) * num_sb + sb;

    if (t == 0) {
        out_d[tile_sb_idx * 8 + g] = static_cast<uint32_t>(b0.d) | (static_cast<uint32_t>(b1.d) << 16);
    }

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int k_s0 = 32 * p + 4 * t;
        const int k_s1 = 32 * p + 16 + 4 * t;

        uint32_t ql_x = 0, ql_y = 0, qh_w = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t u_s0_g  = q6k_extract_u6(b0, k_s0 + j);
            const uint8_t u_s0_g8 = q6k_extract_u6(b1, k_s0 + j);
            const uint8_t u_s1_g  = q6k_extract_u6(b0, k_s1 + j);
            const uint8_t u_s1_g8 = q6k_extract_u6(b1, k_s1 + j);

            const uint32_t b_ql0 = (u_s0_g & 0x0Fu) | ((u_s0_g8 & 0x0Fu) << 4);
            const uint32_t b_ql1 = (u_s1_g & 0x0Fu) | ((u_s1_g8 & 0x0Fu) << 4);
            const uint32_t b_qh  = ((u_s0_g >> 4) & 0x03u)
                                 | (((u_s0_g8 >> 4) & 0x03u) << 2)
                                 | (((u_s1_g >> 4) & 0x03u) << 4)
                                 | (((u_s1_g8 >> 4) & 0x03u) << 6);

            ql_x |= (b_ql0 << (8 * j));
            ql_y |= (b_ql1 << (8 * j));
            qh_w |= (b_qh  << (8 * j));
        }

        const size_t pair_idx = tile_sb_idx * 8 + p;
        out_ql[pair_idx * 32 + lane] = make_uint2(ql_x, ql_y);
        out_qh[pair_idx * 32 + lane] = qh_w;

        if (t == 0) {
            const uint32_t sc_pack = (static_cast<uint32_t>(static_cast<uint8_t>(b0.scales[2 * p])))
                                   | (static_cast<uint32_t>(static_cast<uint8_t>(b1.scales[2 * p])) << 8)
                                   | (static_cast<uint32_t>(static_cast<uint8_t>(b0.scales[2 * p + 1])) << 16)
                                   | (static_cast<uint32_t>(static_cast<uint8_t>(b1.scales[2 * p + 1])) << 24);
            out_sc[pair_idx * 8 + g] = sc_pack;
        }
    }
}

// Reorder four groups into one aligned MMA-ready vector per lane. Keep
// the original FP4 nibbles, with UE4M3 sign and 0x7f normalization applied once.
__global__ void repack_draft_planes_kernel(const uint8_t* __restrict__ w, uint4* __restrict__ q,
                                           uint2* __restrict__ scales, int rows, int cols) {
    const int lane = threadIdx.x;
    const int r0 = blockIdx.y * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int kb = blockIdx.x;
    const int rt = blockIdx.y;
    const int tile = rt * (cols >> 6) + kb;
    const int stride = cols >> 1;
    uint32_t qq[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = kb * 32 + i * 8 + 2 * (lane & 3);
        qq[i] = *reinterpret_cast<const uint16_t*>(w + r0 * stride + p) |
                (uint32_t(*reinterpret_cast<const uint16_t*>(w + r1 * stride + p)) << 16);
    }
    q[tile * 32 + lane] = make_uint4(qq[0], qq[1], qq[2], qq[3]);
    if ((lane & 3) == 0) {
        const uint8_t* src = w + rows * stride;
        auto read = [&](int r) {
            uint32_t z = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t s = src[nvfp4_planes_scale_index(r, 4 * kb + j, cols)] & 127u;
                z |= (s == 127u ? 0u : s) << (j * 8);
            }
            return z;
        };
        scales[tile * 8 + lane / 4] = make_uint2(read(r0), read(r1));
    }
}

// BF16 W cache follows exactly the MMA register order.
__global__ void repack_draft_bf16_kernel(const uint16_t* __restrict__ w, uint4* __restrict__ dst, int cols) {
    const int lane = threadIdx.x;
    const int r = 16 * blockIdx.y + lane / 4;
    const int off = r * cols + blockIdx.x * 16 + 4 * (lane & 3);
    const uint2 a = *reinterpret_cast<const uint2*>(w + off);
    const uint2 b = *reinterpret_cast<const uint2*>(w + off + 8 * cols);
    dst[(blockIdx.y * (cols / 16) + blockIdx.x) * 32 + lane] = make_uint4(a.x, b.x, a.y, b.y);
}

// Keep an independent optional allocation. An unavailable draft cache
// must leave the target's Q6_K and Q8_0 cache intact.
bool cache_draft_projections(const DFlash2Weights& df, GemmWeightCache& cache, cudaStream_t stream) {
    if (!df.loaded) return true;
    std::unordered_set<const void*> seen;
    std::vector<const LinearWeight*> weights;
    size_t bytes = 0;
    auto packed_bytes = [](const LinearWeight& w) {
        const size_t n = static_cast<size_t>(w.rows) * w.cols;
        return align256(w.dtype == TensorDType::BF16 ? n * sizeof(uint16_t) : n * 9 / 16);
    };
    auto add = [&](const LinearWeight& w) {
        if (!w.data || w.rows < 64 || w.rows > kDfFfSize || w.cols <= 0 || w.cols > kMaxQ8Cols) return;
        if (w.dtype == TensorDType::BF16) {
            if (w.rows % 16 || w.cols != kHiddenSize) return;
        } else if (w.dtype == TensorDType::NVFP4_PLANES) {
            if (w.rows % 128 || w.cols % 64) return;
        } else {
            return;
        }
        if (seen.insert(w.data).second) {
            weights.push_back(&w);
            bytes += packed_bytes(w);
        }
    };
    add(df.fc);
    add(df.sel_hidden_proj);
    for (const auto& l : df.layers) {
        add(l.attn_conv_proj);
        add(l.q_proj);
        add(l.k_proj);
        add(l.v_proj);
        add(l.o_proj);
        add(l.mlp_conv_proj);
        add(l.gate_proj);
        add(l.up_proj);
        add(l.down_proj);
    }
    if (!bytes) return true;

    uint8_t* dst = nullptr;
    const cudaError_t status = cudaMalloc(&dst, bytes);
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return true;
    }
    if (status != cudaSuccess) return false;
    cache.device_allocs.push_back(dst);
    for (const LinearWeight* w : weights) {
        auto* q = reinterpret_cast<uint4*>(dst);
        if (w->dtype == TensorDType::BF16) {
            repack_draft_bf16_kernel<<<dim3(w->cols / 16, w->rows / 16), 32, 0, stream>>>(
                static_cast<const uint16_t*>(w->data), q, w->cols);
        } else {
            auto* scales = reinterpret_cast<uint2*>(dst + w->rows * (w->cols / 2));
            repack_draft_planes_kernel<<<dim3(w->cols / 64, w->rows / 16), 32, 0, stream>>>(
                static_cast<const uint8_t*>(w->data), q, scales, w->rows, w->cols);
        }
        cache.draft_projections.emplace(w->data, GemmWeightCache::DraftProjection{dst, w->dtype, w->rows, w->cols});
        dst += packed_bytes(*w);
    }
    return cudaGetLastError() == cudaSuccess;
}

// Keep PLE key/value and the target routers in separate optional slabs so
// that a missing router allocation cannot take out the PLE cache.
bool cache_target_bf16(const ModelWeights& model, GemmWeightCache& cache, cudaStream_t stream,
                       bool routers) {
    std::unordered_set<const void*> seen;
    std::vector<const LinearWeight*> weights;
    size_t bytes = 0;
    auto add = [&](const LinearWeight& w) {
        if (!w.data || w.dtype != TensorDType::BF16 || w.cols != kHiddenSize ||
            w.rows <= 0 || (w.rows % 16) != 0) return;
        if (seen.insert(w.data).second) {
            weights.push_back(&w);
            bytes += align256(static_cast<size_t>(w.rows) * w.cols * sizeof(uint16_t));
        }
    };
    if (routers) {
        for (const auto& layer : model.layers)
            if (layer.moe.router.rows == kNumExperts) add(layer.moe.router);
    } else if (kPleLayer < kNumLayers && model.layers[kPleLayer].has_ple) {
        add(model.layers[kPleLayer].ple.ple_key);
        add(model.layers[kPleLayer].ple.ple_value);
    }
    if (!bytes) return true;

    uint8_t* dst = nullptr;
    const cudaError_t status = cudaMalloc(&dst, bytes);
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return true;
    }
    if (status != cudaSuccess) return false;
    cache.device_allocs.push_back(dst);
    for (const LinearWeight* w : weights) {
        auto* q = reinterpret_cast<uint4*>(dst);
        repack_draft_bf16_kernel<<<dim3(w->cols / 16, w->rows / 16), 32, 0, stream>>>(
            static_cast<const uint16_t*>(w->data), q, w->cols);
        cache.bf16_swiz_map.emplace(w->data, q);
        dst += align256(static_cast<size_t>(w->rows) * w->cols * sizeof(uint16_t));
    }
    return cudaGetLastError() == cudaSuccess;
}

// A signed Q8 code q is approximated by (q & ~15) + 7. Pair adjacent K
// blocks for each lane so the screen streams one uint4 per two IMMAs.
__global__ void pack_target_centers(const uint4* __restrict__ full, uint4* __restrict__ centers) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = (pair >> 5) * 64 + (pair & 31);
    const uint4 a = full[i], b = full[i + 32];
    constexpr unsigned mask = 0xf0f0f0f0u;
    centers[pair] = make_uint4((a.x & mask) | ((a.y & mask) >> 4),
                               (a.z & mask) | ((a.w & mask) >> 4),
                               (b.x & mask) | ((b.y & mask) >> 4),
                               (b.z & mask) | ((b.w & mask) >> 4));
}

// Bound the error of the entire rounded, 64-block FP32 calculation.
// W, C and X denote the scaled Q8 row, its center and the Q8 input.
// Integer dots are exact. Including the rounded scale product, each
// dot accumulation has error <= gamma_65 ||W|| ||X|| (or C instead
// of W), where gamma_65 < 4e-6. Hence the two computed logits differ
// by <= [(1+gamma_65)||W-C|| + 2 gamma_65 ||W||] ||X||. All norms
// sum nonnegative terms with < 16 rounding steps per path, including
// sqrt. The 1.001 factor covers their rounding and the final additions.
__global__ void target_error_norms(const BlockQ8_0* __restrict__ raw, float* __restrict__ radius,
                                   int* __restrict__ invalid) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    float w2 = 0.0f, e2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto& b = raw[row * 64 + i * 32 + lane];
        const float d = fp16_bits_to_f32(b.d);
        if (!isfinite(d)) atomicExch(invalid, 1);
        int w = 0, e = 0;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int q = b.qs[j];
            const int r = (q & 15) - 7;
            w += q * q;
            e += r * r;
        }
        w2 = fmaf(float(w), d * d, w2);
        e2 = fmaf(float(e), d * d, e2);
    }
    const float wn = sqrtf(warp_reduce_sum(w2));
    const float en = sqrtf(warp_reduce_sum(e2));
    if (!lane) radius[row] = 1.001f * (en + 0x1p-14f * wn);
}

bool prepare_target_bounds(const LinearWeight& w, GemmWeightCache& cache, cudaStream_t stream) {
    if (w.dtype != TensorDType::Q8_0 || w.cols != kHiddenSize || w.rows < 32768 ||
        w.rows > kHeadMaxTiles * 16 || w.rows % 128) return true;
    const auto* sw = cache.find_q80(w.data);
    if (!sw) return true;
    const size_t packed = static_cast<size_t>(w.rows) * kHiddenSize / 2;
    uint8_t* slab = nullptr;
    const auto err = cudaMalloc(&slab, packed + w.rows * sizeof(float) + sizeof(int));
    if (err == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return true;
    }
    if (err != cudaSuccess) return false;
    cache.device_allocs.push_back(slab);
    auto* centers = reinterpret_cast<uint2*>(slab);
    auto* radius = reinterpret_cast<float*>(slab + packed);
    auto* invalid = reinterpret_cast<int*>(radius + w.rows);
    if (cudaMemsetAsync(invalid, 0, sizeof(int), stream) != cudaSuccess) return false;
    pack_target_centers<<<packed / (256 * sizeof(uint4)), 256, 0, stream>>>(
        sw->frags, reinterpret_cast<uint4*>(centers));
    target_error_norms<<<w.rows / 4, 128, 0, stream>>>(
        static_cast<const BlockQ8_0*>(w.data), radius, invalid);
    cache.target_bounds = {w.data, w.rows, centers, radius, invalid};
    return cudaGetLastError() == cudaSuccess;
}

// The existing HC8 path rounds each scaled code to FP16 before its
// HMMA. Cache that same value in the lane order used by both projections.
__global__ void pack_hc8_hmma(const int8_t* codes, const uint16_t* scales,
                              int stride, uint4* dst) {
    const int lane = threadIdx.x;
    const int r = blockIdx.y * 16 + lane / 4;
    const int k = blockIdx.x * 16 + 4 * (lane & 3);
    auto unpack = [&](int row) {
        const float scale = fp16_bits_to_f32(scales[row * stride + k / 32]);
        const int8_t* x = codes + row * (gridDim.x * 16) + k;
        auto half2_bits = [&](int pair) {
            const __half2_raw v = __floats2half2_rn(scale * x[pair], scale * x[pair+1]);
            return unsigned(v.x) | (unsigned(v.y) << 16);
        };
        return make_uint2(half2_bits(0), half2_bits(2));
    };
    const uint2 a = unpack(r), b = unpack(r + 8);
    dst[(blockIdx.y * gridDim.x + blockIdx.x) * 32 + lane] = make_uint4(a.x, b.x, a.y, b.y);
}

// Each half of a Q6_K superblock shares a new symmetric INT8 scale.
// Fold the signed sub-block scales into the codes before requantizing.
// One block builds four k32 A fragments for a strip of sixteen channels.
__global__ void pack_q6_imma(const BlockQ6_K* raw, uint4* q, float2* scales) {
    const int lane = threadIdx.x & 31, step = threadIdx.x >> 5;
    const int r = blockIdx.y * 16 + (lane >> 2);
    const int k = (blockIdx.x & 1) * 128 + step * 32 + (lane & 3) * 4;
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    __shared__ int maxima[2][4][8];
    int z[2][8];
    float d[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const BlockQ6_K& b = raw[(r + 8*i) * (gridDim.x / 2) + blockIdx.x / 2];
        d[i] = fp16_bits_to_f32(b.d);
        int mx = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = k + (j / 4) * 16 + j % 4;
            z[i][j] = (int(q6k_extract_u6(b, p)) - 32) * int(b.scales[p >> 4]);
            mx = max(mx, abs(z[i][j]));
        }
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 1, 4));
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, 2, 4));
        if ((lane & 3) == 0) maxima[i][step][lane >> 2] = mx;
    }
    __syncthreads();
    uint2 bits[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int mx = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) mx = max(mx, maxima[i][j][lane >> 2]);
        const float inv = mx ? 127.0f / mx : 0.0f;
        d[i] *= float(mx) * (1.0f / 127.0f);
        auto pack = [&](int off) {
            unsigned v = 0;
            #pragma unroll
            for (int t = 0; t < 4; ++t)
                v |= (unsigned(__float2int_rn(z[i][off + t] * inv)) & 255u) << (t * 8);
            return v;
        };
        bits[i] = make_uint2(pack(0), pack(4));
    }
    q[tile * 128 + threadIdx.x] = make_uint4(bits[0].x, bits[1].x, bits[0].y, bits[1].y);
    if ((lane & 3) == 0 && step == 0) scales[tile * 8 + (lane >> 2)] = make_float2(d[0], d[1]);
}

// One thread per Q6_K sub-block. Search representable scales near both
// max/6 and max/4, minimizing reconstruction error against the source
// Q6_K values, including the signed sub-block multiplier.
__global__ __launch_bounds__(128)
void pack_dense_fp4(const BlockQ6_K* __restrict__ raw, uint32_t* __restrict__ fragments,
                     uint8_t* __restrict__ scales) {
    static_assert(kHiddenSize == 128 * 16);
    const int row = blockIdx.x, t = threadIdx.x;
    const auto& block = raw[row * 8 + (t >> 4)];
    const int sub = t & 15;
    const float gain = fp16_bits_to_f32(block.d) * block.scales[sub] * kDenseFp4WeightScale;
    float values[16], peak = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int code = int(q6k_extract_u6(block, sub * 16 + j)) - 32;
        values[j] = gain * code;
        peak = fmaxf(peak, fabsf(values[j]));
    }
    const int center = __nv_cvt_float_to_fp8(peak / 6.0f, __NV_SATFINITE, __NV_E4M3);
    uint32_t lo = 0, hi = 0;
    uint8_t scale = 0;
    float best = INFINITY;
    #pragma unroll 1
    for (int offset = -2; offset <= 5; ++offset) {
        const int index = min(126, max(0, center + offset));
        const float d = ue4m3_to_f32(index);
        uint32_t packed[2];
        pack_e2m1_sub16(values, d > 0 ? 1.0f / d : 0.0f, packed);
        float error = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned code = (packed[(j & 7) >> 2] >> ((j & 3) * 8 + (j >> 3) * 4)) & 15u;
            const float delta = values[j] - (code & 8u ? -d : d) * e2m1_mag_f32(code);
            error += delta * delta;
        }
        if (error < best) {
            best = error;
            scale = index;
            lo = packed[0];
            hi = packed[1];
        }
    }
    const int tile = (row >> 4) * 32 + (t >> 2);
    const int g = row & 7, high = (row >> 3) & 1;
    const int lane = g * 4 + 2 * (t & 1);
    auto* dst = fragments + (tile * 32 + lane) * 4 + high + (t & 2);
    dst[0] = lo;
    dst[4] = hi;
    scales[(tile * 16 + g * 2 + high) * 4 + (t & 3)] = scale;
}

// Keep the original Q6_K and INT8 caches for prefill and for every
// projection outside the selected set. Never enter this path in scalar order.
bool cache_dense_fp4(const ModelWeights& model, GemmWeightCache& cache, cudaStream_t stream) {
    const char* enabled = std::getenv("SF_DENSE_CACHE");
    if (!enabled || std::strcmp(enabled, "1") || std::getenv("SF_DISABLE_DENSE_CACHE")) return true;
    const char* group = std::getenv("SF_DENSE_CACHE_GROUP");
    const bool gdn = !group || !std::strcmp(group, "gdn");
    const bool qsa = !group || !std::strcmp(group, "qsa");
    if (!gdn && !qsa) return false;
    const char* first = std::getenv("SF_DENSE_CACHE_FIRST_LAYER");
    char* end = nullptr;
    const long start = first ? std::strtol(first, &end, 10) : 0;
    if ((first && (end == first || *end)) || start < 0 || start >= kNumLayers) return false;
    size_t bytes = 0;
    for (int i = int(start); i < kNumLayers; ++i) {
        const auto& l = model.layers[i];
        if (l.is_qsa ? !qsa : !gdn) continue;
        const LinearWeight* w[3] = {
            l.is_qsa ? &l.qsa.attn_q : &l.gdn.attn_qkv,
            l.is_qsa ? &l.qsa.attn_k : &l.gdn.attn_gate,
            l.is_qsa ? &l.qsa.attn_v : nullptr,
        };
        if (!w[0]->data || cache.dense_fp4_groups.count(w[0]->data)) continue;
        DenseFp4Group entry{};
        int rows = 0;
        for (int j = 0; j < (l.is_qsa ? 3 : 2); ++j) {
            const auto& src = *w[j];
            if (!src.data || src.dtype != TensorDType::Q6_K || src.cols != kHiddenSize ||
                src.rows <= 0 || src.rows > 16384 || src.rows % 64) {
                rows = 0;
                break;
            }
            entry.source[j] = src.data;
            entry.rows[j] = src.rows;
            rows += src.rows;
        }
        if (!rows) continue;
        cache.dense_fp4_groups.emplace(entry.source[0], entry);
        bytes += size_t(rows) * kHiddenSize / 16 * 9;
    }
    if (!bytes) return true;
    uint8_t* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return false;
    cache.device_allocs.push_back(p);
    for (auto& item : cache.dense_fp4_groups) {
        auto& entry = item.second;
        const size_t n = size_t(entry.rows[0] + entry.rows[1] + entry.rows[2]) * kHiddenSize;
        entry.fragments = reinterpret_cast<const uint4*>(p);
        entry.scales = reinterpret_cast<const uint32_t*>(p + n / 2);
        size_t offset = 0;
        for (int j = 0; j < 3 && entry.rows[j]; ++j) {
            pack_dense_fp4<<<entry.rows[j], 128, 0, stream>>>(
                static_cast<const BlockQ6_K*>(entry.source[j]),
                reinterpret_cast<uint32_t*>(p + offset / 2), p + n / 2 + offset / 16);
            offset += size_t(entry.rows[j]) * kHiddenSize;
        }
        p += n / 2 + n / 16;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool cache_target_projections(const ModelWeights& model, GemmWeightCache& cache, cudaStream_t stream) {
    std::vector<const LinearWeight*> weights;
    std::unordered_set<const void*> seen;
    size_t bytes = 0;
    const bool dense = !std::getenv("SF_DISABLE_DENSE_CACHE");
    const bool hc = !std::getenv("SF_DISABLE_HC_CACHE");
    auto add = [&](const LinearWeight& w) {
        if (!w.data || w.rows <= 0 || w.cols <= 0) return;
        const size_t n = static_cast<size_t>(w.rows) * w.cols;
        if (w.dtype == TensorDType::HC8) {
            if (!hc || !w.hc8_scale || w.srow < w.cols / 32 ||
                !((w.rows == kHcDim && w.cols == kHcLowRank) ||
                  (w.rows == kHcLowRank && w.cols == kHcDim))) return;
            if (!seen.insert(w.data).second) return;
            bytes += 2 * n;
        } else if (w.dtype == TensorDType::Q6_K) {
            if (!dense || (w.cols != 2048 && w.cols != 4096) || w.rows % 64 || w.rows > 16384) return;
            if (!seen.insert(w.data).second) return;
            bytes += n + n / 128 * sizeof(float);
        } else return;
        weights.push_back(&w);
    };
    for (const auto& l : model.layers) {
        add(l.hc_attn.down_hc8); add(l.hc_attn.up_hc8);
        add(l.hc_ffn.down_hc8); add(l.hc_ffn.up_hc8);
        if (l.is_qsa) {
            add(l.qsa.attn_q); add(l.qsa.attn_k); add(l.qsa.attn_v); add(l.qsa.attn_output);
        } else {
            add(l.gdn.attn_qkv); add(l.gdn.attn_gate); add(l.gdn.ssm_out);
        }
    }
    add(model.output_hc.down_hc8); add(model.output_hc.up_hc8);
    if (!bytes) return true;
    uint8_t* p = nullptr;
    const auto status = cudaMalloc(&p, bytes);
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return true;
    }
    if (status != cudaSuccess) return false;
    cache.device_allocs.push_back(p);
    for (const auto* w : weights) {
        const size_t n = static_cast<size_t>(w->rows) * w->cols;
        auto* fragments = reinterpret_cast<uint4*>(p);
        float* scales = nullptr;
        if (w->dtype == TensorDType::HC8) {
            pack_hc8_hmma<<<dim3(w->cols / 16, w->rows / 16), 32, 0, stream>>>(
                static_cast<const int8_t*>(w->data), w->hc8_scale, w->srow, fragments);
            p += 2 * n;
        } else {
            scales = reinterpret_cast<float*>(p + n);
            pack_q6_imma<<<dim3(w->cols / 128, w->rows / 16), 128, 0, stream>>>(
                static_cast<const BlockQ6_K*>(w->data), fragments, reinterpret_cast<float2*>(scales));
            p += n + n / 128 * sizeof(float);
        }
        cache.projections.emplace(w->data, GemmWeightCache::Projection{
            fragments, scales, w->hc8_scale, w->dtype, w->rows, w->cols});
    }
    return cudaGetLastError() == cudaSuccess;
}

void collect_cacheable_weights(const ModelWeights& m, std::vector<const LinearWeight*>& out) {
    std::unordered_set<const void*> seen;
    auto push = [&](const LinearWeight& lw) {
        if (!lw.data || lw.rows <= 0 || lw.cols <= 0) return;
        if (lw.dtype == TensorDType::Q6_K) {
            if ((lw.rows % 16) != 0 || (lw.cols % 256) != 0) return;
        } else if (lw.dtype == TensorDType::Q8_0) {
            if ((lw.rows % 16) != 0 || (lw.cols % 32) != 0) return;
        } else {
            return;
        }
        if (seen.insert(lw.data).second) {
            out.push_back(&lw);
        }
    };

    // Cache LM head (Q8_0 [248320, 2048] -> 540 MB in high-BW cudaMalloc!)
    // Note: token_embd is only row-gathered (16-64 rows * 2KB), so we don't duplicate token_embd unless aliased to lm_head.
    push(m.lm_head);
    for (const auto& projection : m.mtp_q8) push(projection);

    for (int l = 0; l < kNumLayers; ++l) {
        const auto& tl = m.layers[l];
        if (!tl.is_qsa) {
            push(tl.gdn.attn_qkv);
            push(tl.gdn.attn_gate);
            push(tl.gdn.ssm_out);
        } else {
            push(tl.qsa.attn_q);
            push(tl.qsa.attn_k);
            push(tl.qsa.attn_v);
            push(tl.qsa.attn_output);
        }
        push(tl.moe.shexp_gate);
        push(tl.moe.shexp_up);
        push(tl.moe.shexp_down);
    }
}

} // namespace

bool gemm_init_workspace(const ModelWeights& weights, int max_tokens, GemmWeightCache** out_cache,
                         void** out_workspace, size_t* out_workspace_bytes, cudaStream_t stream,
                         bool pack_target_projections) {
    (void)max_tokens; // Chunked internally at kWorkspaceChunkM (512) so any max_tokens works in fixed L2-friendly memory!

    if (out_cache) *out_cache = nullptr;
    if (out_workspace) *out_workspace = nullptr;
    if (out_workspace_bytes) *out_workspace_bytes = 0;

    size_t ws_bytes = 0;
    make_workspace_view(nullptr, &ws_bytes);

    void* d_ws = nullptr;
    if (cudaMalloc(&d_ws, ws_bytes) != cudaSuccess || !d_ws) {
        return false;
    }
    if (cudaMemsetAsync(d_ws, 0, ws_bytes, stream) != cudaSuccess) {
        cudaFree(d_ws);
        return false;
    }

    auto* cache = new GemmWeightCache();
    cache->ws_host = make_workspace_view(d_ws, nullptr);
    cache->bf16_moe_scratch = pack_target_projections && !std::getenv("SF_DISABLE_MOE_BF16");

    // Collect all unique Q6_K and Q8_0 (lm_head) matrices present in `weights` and pack into one contiguous cudaMalloc slab
    std::vector<const LinearWeight*> to_pack;
    collect_cacheable_weights(weights, to_pack);

    // The verifier always uses Q8_0. Allow a full-vocabulary draft comparison
    // without reserving the optional screening planes or changing graph replay.
    const char* exact = std::getenv("SF_EXACT_DRAFT_HEAD");
    const bool use_screen = !(exact && exact[0] == '1' && !exact[1]);
    auto screen_rows = [&](const LinearWeight* lw) {
        if (!use_screen || lw->rows < 32768 || lw->rows > 262144 ||
            lw->rows % 128 || lw->cols != kHiddenSize) return 0;
        if (weights.draft_vocab.enabled() && lw->data == weights.lm_head.data &&
            lw->rows == kVocabSize) return static_cast<int>(weights.draft_vocab.base.size());
        return lw->rows;
    };
    size_t total_cache_bytes = 0;
    for (const LinearWeight* lw : to_pack) {
        if (lw->dtype == TensorDType::Q8_0) {
            const size_t n_tiles = static_cast<size_t>(lw->rows / 16) * static_cast<size_t>(lw->cols / 32);
            total_cache_bytes += align256(n_tiles * 32 * sizeof(uint4));
            total_cache_bytes += align256(n_tiles * 8 * sizeof(uint32_t));
            if (const int base_rows = screen_rows(lw)) {
                const size_t padded = (base_rows + 63) & ~63;
                total_cache_bytes += align256(padded * 1024) + align256(padded * 128);
                if (base_rows != lw->rows) total_cache_bytes += align256(base_rows * sizeof(int32_t));
            }
        } else if (lw->dtype == TensorDType::Q6_K) {
            const size_t n_pairs = static_cast<size_t>(lw->rows / 16) * static_cast<size_t>(lw->cols / 256) * 8ULL;
            const size_t n_sb_t  = static_cast<size_t>(lw->rows / 16) * static_cast<size_t>(lw->cols / 256);
            total_cache_bytes += align256(n_pairs * 32 * sizeof(uint2));
            total_cache_bytes += align256(n_pairs * 32 * sizeof(uint32_t));
            total_cache_bytes += align256(n_pairs * 8 * sizeof(uint32_t));
            total_cache_bytes += align256(n_sb_t  * 8 * sizeof(uint32_t));
        }
    }

    if (total_cache_bytes > 0) {
        uint8_t* slab = nullptr;
        if (cudaMalloc(&slab, total_cache_bytes) == cudaSuccess && slab != nullptr) {
            cache->device_allocs.push_back(slab);
            size_t off = 0;
            auto carve_slab = [&](size_t bytes) -> void* {
                void* p = slab + off;
                off += align256(bytes);
                return p;
            };

            for (const LinearWeight* lw : to_pack) {
                if (lw->dtype == TensorDType::Q8_0) {
                    const int rt = lw->rows / 16;
                    const int kb = lw->cols / 32;
                    const size_t n_tiles = static_cast<size_t>(rt) * kb;
                    auto* d_frags  = static_cast<uint4*>(carve_slab(n_tiles * 32 * sizeof(uint4)));
                    auto* d_scales = static_cast<uint32_t*>(carve_slab(n_tiles * 8 * sizeof(uint32_t)));

                    dim3 grid(kb, rt);
                    repack_q8_0_swizzled_kernel<<<grid, 32, 0, stream>>>(
                        static_cast<const uint8_t*>(lw->data), d_frags, d_scales, lw->rows, lw->cols);

                    SwizzledQ8_0 entry{};
                    entry.frags  = d_frags;
                    entry.scales = d_scales;
                    entry.rows   = lw->rows;
                    entry.cols   = lw->cols;
                    cache->q80_map[lw->data] = entry;

                    if (const int base_rows = screen_rows(lw)) {
                        const int padded = (base_rows + 63) & ~63;
                        auto* frags = static_cast<uint4*>(carve_slab(padded * 1024));
                        auto* scales = static_cast<uint32_t*>(carve_slab(padded * 128));
                        int32_t* ids = nullptr;
                        if (base_rows != lw->rows) {
                            const size_t bytes = base_rows * sizeof(int32_t);
                            ids = static_cast<int32_t*>(carve_slab(bytes));
                            if (cudaMemcpyAsync(ids, weights.draft_vocab.base.data(), bytes,
                                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                                gemm_free_workspace(cache, d_ws);
                                return false;
                            }
                        }
                        build_draft_nvfp4_head_kernel<<<padded, 128, 0, stream>>>(
                            static_cast<const uint8_t*>(lw->data), reinterpret_cast<uint32_t*>(frags),
                            reinterpret_cast<uint8_t*>(scales), ids, base_rows);
                        cache->draft_head_map[lw->data] = DraftNvfp4Head{frags, scales, ids, base_rows,
                            ids ? weights.draft_vocab.frequent_rows : 0};
                    }
                } else if (lw->dtype == TensorDType::Q6_K) {
                    const int rt = lw->rows / 16;
                    const int sb = lw->cols / 256;
                    const size_t n_sb_t  = static_cast<size_t>(rt) * sb;
                    const size_t n_pairs = n_sb_t * 8ULL;

                    auto* d_ql = static_cast<uint2*>(carve_slab(n_pairs * 32 * sizeof(uint2)));
                    auto* d_qh = static_cast<uint32_t*>(carve_slab(n_pairs * 32 * sizeof(uint32_t)));
                    auto* d_sc = static_cast<uint32_t*>(carve_slab(n_pairs * 8 * sizeof(uint32_t)));
                    auto* d_d  = static_cast<uint32_t*>(carve_slab(n_sb_t  * 8 * sizeof(uint32_t)));

                    dim3 grid(sb, rt);
                    repack_q6_k_swizzled_kernel<<<grid, 32, 0, stream>>>(
                        static_cast<const uint8_t*>(lw->data), d_ql, d_qh, d_sc, d_d, lw->rows, lw->cols);

                    SwizzledQ6_K entry{};
                    entry.ql_swiz = d_ql;
                    entry.qh_swiz = d_qh;
                    entry.sc_swiz = d_sc;
                    entry.d_swiz  = d_d;
                    entry.rows    = lw->rows;
                    entry.cols    = lw->cols;
                    cache->q6k_map[lw->data] = entry;
                }
            }
        } else {
            // Clear sticky error if optional cache slab couldn't fit; direct zero-copy path still works 100%!
            cudaGetLastError();
        }
    }

    if (out_cache && !cache_draft_projections(weights.dflash2, *cache, stream)) {
        gemm_free_workspace(cache, d_ws);
        return false;
    }
    if (out_cache && (!cache_target_bf16(weights, *cache, stream, /*routers=*/false) ||
                      !cache_target_bf16(weights, *cache, stream, /*routers=*/true))) {
        gemm_free_workspace(cache, d_ws);
        return false;
    }

    if (out_cache && !prepare_target_bounds(weights.lm_head, *cache, stream)) {
        gemm_free_workspace(cache, d_ws);
        return false;
    }
    if (pack_target_projections && out_cache &&
        (!cache_target_projections(weights, *cache, stream) || !cache_dense_fp4(weights, *cache, stream))) {
        gemm_free_workspace(cache, d_ws);
        return false;
    }
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) {
        gemm_free_workspace(cache, d_ws);
        return false;
    }

    if (out_cache) *out_cache = cache;
    else {
        for (void* p : cache->device_allocs) cudaFree(p);
        delete cache;
    }
    if (out_workspace) *out_workspace = d_ws;
    if (out_workspace_bytes) *out_workspace_bytes = ws_bytes;
    return true;
}

void gemm_free_workspace(GemmWeightCache* cache, void* workspace) {
    if (cache) {
        for (void* p : cache->device_allocs) {
            if (p) cudaFree(p);
        }
        delete cache;
    }
    if (workspace) {
        cudaFree(workspace);
    }
}

} // namespace sf::kernels
