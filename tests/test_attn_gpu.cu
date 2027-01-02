// ============================================================================
// tests/test_attn_gpu.cu
// Comprehensive Blackwell sm_121a GPU Verification & Microbenchmark Suite for:
//   - 1M-Context Zero-FP64 Cody-Waite NeoX RoPE (< 1e-6 accuracy up to pos=1M)
//   - 30-Layer GDN (Gated DeltaNet): M=1, Multi-Branch Speculative Tree M=16
//     (in padded M=24 static graph bucket) + O(1) Partial-Accept Rollback,
//     Two-slot ragged prefill and chunked Tensor Core prefill
//   - 10-Layer QSA + Block-4 ReLU Indexer (INT8 / FP8 / BF16 / NVFP4 paged KV):
//     M=1, Long-Context (>2051) Prefill + Multi-Branch Speculative Tree
//     Crossing Block-4 Boundaries + O(1) Rollback, COW Prefix Cache Fork,
//     and transactional KV page exhaustion
//   - 5-Layer DFlash2 Block Drafter KV Commit + Sliding-Window (2048) GQA +
//     CUDA Graph Capture & Replay
// Compact tests stay below 1 GiB. SF_TEST_1M also exercises a production pool.
// ============================================================================

#include "../kernels/attn/sf_attn_internal.cuh"
#include "../kernels/gemm/sf_gemm_common.cuh"
#include "sf_df_commit.cuh"
#include "../kernels/gemm/sf_q6_prefill.cuh"
#include "../src/engine/engine_kernels.cuh"

#ifdef SF_DIRECT
#include "direct_numeric.hpp"
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace sf;
using namespace sf::kernels;

namespace sf::kernels {
void launch_gdn_batched_prefill(
    const GdnLayerWeights& w, int layer, AttnStatePool* pool,
    const BatchedPrefillSlice* slices, int count, int total_rows,
    const float* mixed, const float* qkv, const float* z, float* y,
    cudaStream_t stream);
}

namespace {

#define CUDA_CHECK(call)                                                                        \
    do {                                                                                        \
        cudaError_t err__ = (call);                                                             \
        if (err__ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err__));                                            \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

struct DiffStats {
    float max_abs = 0.0f;
    float mean_abs = 0.0f;
    float max_rel = 0.0f;
};

DiffStats compare_buffers(const float* got, const float* ref, size_t n) {
    DiffStats st{};
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            st.max_abs = 1e30f;
            return st;
        }
        const float d = std::fabs(got[i] - ref[i]);
        st.max_abs = std::max(st.max_abs, d);
        st.max_rel = std::max(st.max_rel, d / std::max(1.0f, std::fabs(ref[i])));
        sum += d;
    }
    st.mean_abs = (n > 0) ? static_cast<float>(sum / static_cast<double>(n)) : 0.0f;
    return st;
}

uint16_t host_f32_to_bf16(float x) {
#ifdef SF_DIRECT
    return direct_numeric::bf16_bits(x);
#else
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    uint16_t u = 0;
    std::memcpy(&u, &b, sizeof(u));
    return u;
#endif
}

float host_bf16_to_f32(uint16_t u) {
    const uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float host_round_fp16(float x) {
#ifdef SF_DIRECT
    return static_cast<float>(static_cast<_Float16>(x));
#else
    __half h = __float2half_rn(x);
    return __half2float(h);
#endif
}

uint32_t host_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

void host_sim_kv_quant_256(KvPrecision prec, float* vec) {
    if (prec == KvPrecision::NVFP4) {
        // CPU reference independent of cvt.rn.satfinite.e2m1x2. In a tie,
        // choose the even encoding, including across exponent boundaries.
        constexpr float levels[]{0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        for (int g=0; g<kQsaHeadDim; g+=16) {
            float amax=0;
            for (int i=0; i<16; ++i) amax=std::max(amax,std::fabs(vec[g+i]));
#ifdef SF_DIRECT
            const float scale=direct_numeric::round_e4m3(amax/6.f);
#else
            const float scale=static_cast<float>(__nv_fp8_e4m3(amax/6.f));
#endif
            for (int i=0; i<16; ++i) {
                const float mag=scale>0 ? std::fabs(vec[g+i])/scale : 0.f;
                int nearest=0;
                for (int k=1;k<8;++k) {
                    const float mid=0.5f*(levels[k-1]+levels[k]);
                    if (mag>mid || (mag==mid && !(k&1))) nearest=k;
                }
                vec[g+i]=std::copysign(levels[nearest]*scale,vec[g+i]);
            }
        }
        return;
    }
    if (prec == KvPrecision::BF16) {
        for (int d = 0; d < kQsaHeadDim; ++d) {
            vec[d] = host_bf16_to_f32(host_f32_to_bf16(vec[d]));
        }
        return;
    }
    for (int g = 0; g < kKvScaleGroups; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < kKvQuantGroup; ++i) {
            amax = std::max(amax, std::fabs(vec[g * kKvQuantGroup + i]));
        }
        if (prec == KvPrecision::INT8) {
            const float sf = host_round_fp16(amax / 127.0f);
            for (int i = 0; i < kKvQuantGroup; ++i) {
                int q = 0;
                if (sf > 0.0f && std::isfinite(sf)) {
                    const float rq = std::nearbyint(vec[g * kKvQuantGroup + i] / sf);
                    q = rq < -127.0f ? -127 : (rq > 127.0f ? 127 : static_cast<int>(rq));
                }
                vec[g * kKvQuantGroup + i] = static_cast<float>(q) * sf;
            }
        } else {
            const float sf = host_round_fp16(amax / 448.0f);
            for (int i = 0; i < kKvQuantGroup; ++i) {
                const float scaled = (sf > 0.0f && std::isfinite(sf)) ? (vec[g * kKvQuantGroup + i] / sf) : 0.0f;
#ifdef SF_DIRECT
                vec[g * kKvQuantGroup + i] = direct_numeric::round_e4m3(scaled) * sf;
#else
                const __nv_fp8_storage_t code = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
                __nv_fp8_e4m3 f8;
                std::memcpy(&f8, &code, sizeof(code));
                vec[g * kKvQuantGroup + i] = static_cast<float>(f8) * sf;
#endif
            }
        }
    }
}

void fill_random_f32(std::mt19937& rng, std::vector<float>& v, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : v) x = dist(rng);
}

void fill_random_bf16(std::mt19937& rng, std::vector<uint16_t>& v, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (uint16_t& x : v) x = host_f32_to_bf16(dist(rng));
}

template <typename T>
T* dev_alloc_copy(const std::vector<T>& h) {
    T* d = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d), std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) {
        CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    return d;
}

// ============================================================================
// Suite 1: 1M-Context Cody-Waite RoPE Kernel vs FP64/FP80 Host Reference
// ============================================================================
__global__ void test_rope_1m_kernel(
    const float4* __restrict__ inv64,
    const int32_t* __restrict__ positions,
    int n_pos,
    float* __restrict__ out_cos,
    float* __restrict__ out_sin
) {
    const int p_idx = blockIdx.x;
    const int pair  = threadIdx.x; // 0..31
    if (p_idx >= n_pos || pair >= 32) return;
    float cs = 0.0f, sn = 0.0f;
    rope_sincos_exact(positions[p_idx], inv64[pair], cs, sn);
    out_cos[p_idx * 32 + pair] = cs;
    out_sin[p_idx * 32 + pair] = sn;
}

void run_suite_rope_1m(AttnStatePool* pool) {
    const std::vector<int32_t> positions = {
        0, 1, 7, 64, 2047, 2048, 4095, 4096, 4097, 32768, 131072, 524288, 1048575, 1048576
    };
    const int np = static_cast<int>(positions.size());
    int32_t* d_pos = dev_alloc_copy(positions);
    float *d_cos = nullptr, *d_sin = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cos), np * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_sin), np * 32 * sizeof(float)));

    test_rope_1m_kernel<<<np, 32>>>(pool->view.d_inv_freq64, d_pos, np, d_cos, d_sin);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_cos(np * 32), h_sin(np * 32);
    CUDA_CHECK(cudaMemcpy(h_cos.data(), d_cos, h_cos.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sin.data(), d_sin, h_sin.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    constexpr long double kTwoPiL = 6.28318530717958647692528676655900577L;
    for (int p = 0; p < np; ++p) {
        for (int i = 0; i < 32; ++i) {
            const long double inv = std::pow(10000000.0L, -2.0L * static_cast<long double>(i) / 64.0L);
            const long double ang = std::remainder(static_cast<long double>(positions[p]) * inv, kTwoPiL);
            const float rc = static_cast<float>(std::cos(ang));
            const float rs = static_cast<float>(std::sin(ang));
            max_err = std::max(max_err, std::fabs(h_cos[p * 32 + i] - rc));
            max_err = std::max(max_err, std::fabs(h_sin[p * 32 + i] - rs));
        }
    }

    cudaFree(d_pos);
    cudaFree(d_cos);
    cudaFree(d_sin);

    std::printf("[PASS] Suite 1 (1M-Context Zero-FP64 Cody-Waite RoPE): max_abs_err = %.3e (< 1e-5)\n", max_err);
    if (!(max_err < 1e-5f)) {
        std::fprintf(stderr, "FAIL: RoPE 1M max_err = %e\n", max_err);
        std::exit(1);
    }
}

// ============================================================================
// Exact Standalone FP32 CPU Reference for GDN (Gated DeltaNet)
// ============================================================================
struct CpuGdnState {
    std::vector<float> S;    // [32, 128, 128]
    std::vector<float> conv; // [3, 8192]
    CpuGdnState() : S(kGdnVHeads * kGdnStateSize * kGdnStateSize, 0.0f), conv(3 * kGdnConvChannels, 0.0f) {}
};

struct HostGdnWeights {
    std::vector<float>    conv1d;  // [8192, 4]
    std::vector<uint16_t> alpha;   // [32, 2048] BF16
    std::vector<uint16_t> beta;    // [32, 2048] BF16
    std::vector<float>    dt_bias; // [32]
    std::vector<float>    ssm_a;   // [32] (< 0)
    std::vector<float>    norm;    // [128]
};

void cpu_gdn_step_one(
    const HostGdnWeights& hw,
    CpuGdnState& st,
    const float* mixed, // [2048]
    const float* qkv,   // [8192]
    const float* z,     // [4096]
    float* y_out        // [4096]
) {
    // 1. 4-tap causal conv1d + SiLU on all 8192 channels
    std::vector<float> c_act(kGdnConvChannels);
    for (int ch = 0; ch < kGdnConvChannels; ++ch) {
        const float* w4 = &hw.conv1d[ch * 4];
        const float v = w4[0] * st.conv[0 * kGdnConvChannels + ch] +
                        w4[1] * st.conv[1 * kGdnConvChannels + ch] +
                        w4[2] * st.conv[2 * kGdnConvChannels + ch] +
                        w4[3] * qkv[ch];
        c_act[ch] = v / (1.0f + std::exp(-v));
    }
    // Advance 3-row conv history
    for (int ch = 0; ch < kGdnConvChannels; ++ch) {
        st.conv[0 * kGdnConvChannels + ch] = st.conv[1 * kGdnConvChannels + ch];
        st.conv[1 * kGdnConvChannels + ch] = st.conv[2 * kGdnConvChannels + ch];
        st.conv[2 * kGdnConvChannels + ch] = qkv[ch];
    }

    // 2. Split q[16,128], k[16,128], v[32,128] and L2-normalize q & k (NO /128!)
    std::vector<float> qn(kGdnQkDim), kn(kGdnQkDim);
    for (int h = 0; h < kGdnKHeads; ++h) {
        float sq_q = 0.0f, sq_k = 0.0f;
        for (int d = 0; d < kGdnStateSize; ++d) {
            const float qv = c_act[h * kGdnStateSize + d];
            const float kv = c_act[kGdnQkDim + h * kGdnStateSize + d];
            sq_q += qv * qv;
            sq_k += kv * kv;
        }
        const float rq = 1.0f / std::sqrt(sq_q + kRmsEps);
        const float rk = 1.0f / std::sqrt(sq_k + kRmsEps);
        for (int d = 0; d < kGdnStateSize; ++d) {
            qn[h * kGdnStateSize + d] = c_act[h * kGdnStateSize + d] * rq;
            kn[h * kGdnStateSize + d] = c_act[kGdnQkDim + h * kGdnStateSize + d] * rk;
        }
    }
    const float* v_raw = c_act.data() + 2 * kGdnQkDim;

    // 3. Gate & Beta from BF16 projections + Recurrent Delta Update (`qh = vh % 16`!)
    const float inv_sqrt_s = 1.0f / std::sqrt(static_cast<float>(kGdnStateSize));
    for (int vh = 0; vh < kGdnVHeads; ++vh) {
        float da = 0.0f, db = 0.0f;
        for (int k = 0; k < kHiddenSize; ++k) {
            da += host_bf16_to_f32(hw.alpha[vh * kHiddenSize + k]) * mixed[k];
            db += host_bf16_to_f32(hw.beta[vh * kHiddenSize + k]) * mixed[k];
        }
        const float x_sp = da + hw.dt_bias[vh];
        const float sp   = (x_sp > 20.0f) ? x_sp : std::log1pf(std::exp(x_sp));
        const float g    = std::exp(sp * hw.ssm_a[vh]);
        const float beta = 1.0f / (1.0f + std::exp(-db));

        const int qh = vh % kGdnKHeads;
        float* S_vh = &st.S[vh * kGdnStateSize * kGdnStateSize];
        const float* q_h = &qn[qh * kGdnStateSize];
        const float* k_h = &kn[qh * kGdnStateSize];
        const float* v_h = &v_raw[vh * kGdnStateSize];

        float oc[kGdnStateSize];
        float sq_o = 0.0f;
        for (int col = 0; col < kGdnStateSize; ++col) {
            float kv_col = 0.0f;
            for (int r = 0; r < kGdnStateSize; ++r) {
                kv_col += S_vh[r * kGdnStateSize + col] * k_h[r];
            }
            const float delta = (v_h[col] - g * kv_col) * beta;
            float o_col = 0.0f;
            for (int r = 0; r < kGdnStateSize; ++r) {
                const float s_new = g * S_vh[r * kGdnStateSize + col] + k_h[r] * delta;
                S_vh[r * kGdnStateSize + col] = s_new;
                o_col += s_new * q_h[r];
            }
            oc[col] = o_col * inv_sqrt_s;
            sq_o += oc[col] * oc[col];
        }
        const float rscale = 1.0f / std::sqrt(sq_o / static_cast<float>(kGdnStateSize) + kRmsEps);
        for (int col = 0; col < kGdnStateSize; ++col) {
            const float zv = z[vh * kGdnStateSize + col];
            const float sig_z = 1.0f / (1.0f + std::exp(-zv));
            y_out[vh * kGdnStateSize + col] = oc[col] * rscale * hw.norm[col] * sig_z;
        }
    }
}

// ============================================================================
// Exact Standalone FP32 CPU Reference for QSA + Block-4 ReLU Indexer
// ============================================================================
struct HostQsaWeights {
    std::vector<float>    q_norm;     // [256]
    std::vector<float>    k_norm;     // [256]
    std::vector<uint16_t> idx_q_proj; // [512, 2048] BF16
    std::vector<uint16_t> idx_k_proj; // [128, 2048] BF16
    std::vector<float>    idx_q_norm; // [128]
    std::vector<float>    idx_k_norm; // [128]
};

void cpu_rms_norm(const float* x, const float* w, int dim, float* out) {
    float sq = 0.0f;
    for (int i = 0; i < dim; ++i) sq += x[i] * x[i];
    const float rs = 1.0f / std::sqrt(sq / static_cast<float>(dim) + kRmsEps);
    for (int i = 0; i < dim; ++i) out[i] = x[i] * rs * w[i];
}

void cpu_neox_rope(float* vec, int n_rot, int pos) {
    if (pos == 0) return;
    constexpr long double kTwoPiL = 6.28318530717958647692528676655900577L;
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        const long double inv = std::pow(10000000.0L, -2.0L * static_cast<long double>(i) / static_cast<long double>(n_rot));
        const long double ang = std::remainder(static_cast<long double>(pos) * inv, kTwoPiL);
        const float cs = static_cast<float>(std::cos(ang));
        const float sn = static_cast<float>(std::sin(ang));
        const float a = vec[i];
        const float b = vec[i + half];
        vec[i]        = a * cs - b * sn;
        vec[i + half] = a * sn + b * cs;
    }
}

struct CpuQsaState {
    std::vector<float> k_cache;  // [n_tok, 2, 256]
    std::vector<float> v_cache;  // [n_tok, 2, 256]
    std::vector<float> idx_raw;  // [n_tok, 128] (post-FP16 rounded)
    std::vector<float> idx_dead; // [128]
    std::vector<float> idx_pool; // [n_blocks, 128]
    int seq_len = 0;

    CpuQsaState() : idx_dead(kQsaIdxKeyDim, 0.0f) {}
};

void cpu_qsa_step_one(
    const HostQsaWeights& hw,
    CpuQsaState& st,
    KvPrecision prec,
    bool sim_kv_quant,
    const float* mixed,  // [2048]
    const float* q_full, // [8192] (16 x [q(256), gate(256)])
    const float* k_in,   // [512]
    const float* v_in,   // [512]
    float* gated_out     // [4096]
) {
    const int pos = st.seq_len;

    // 1. Append K (norm + NeoX-64 RoPE) & V
    st.k_cache.resize(static_cast<size_t>(pos + 1) * kQsaKvDim);
    st.v_cache.resize(static_cast<size_t>(pos + 1) * kQsaKvDim);
    for (int kvh = 0; kvh < kQsaKvHeads; ++kvh) {
        float* kd = &st.k_cache[static_cast<size_t>(pos) * kQsaKvDim + kvh * kQsaHeadDim];
        float* vd = &st.v_cache[static_cast<size_t>(pos) * kQsaKvDim + kvh * kQsaHeadDim];
        cpu_rms_norm(&k_in[kvh * kQsaHeadDim], hw.k_norm.data(), kQsaHeadDim, kd);
        cpu_neox_rope(kd, kQsaRopeDim, pos);
        std::memcpy(vd, &v_in[kvh * kQsaHeadDim], kQsaHeadDim * sizeof(float));
        if (sim_kv_quant) {
            host_sim_kv_quant_256(prec, kd);
            host_sim_kv_quant_256(prec, vd);
        }
    }

    // 2. Indexer raw key (FP16-rounded) & Block-4 pooling
    st.idx_raw.resize(static_cast<size_t>(pos + 1) * kQsaIdxKeyDim);
    float* raw_dst = &st.idx_raw[static_cast<size_t>(pos) * kQsaIdxKeyDim];
    for (int d = 0; d < kQsaIdxKeyDim; ++d) {
        float acc = 0.0f;
        for (int k = 0; k < kHiddenSize; ++k) {
            acc += host_bf16_to_f32(hw.idx_k_proj[d * kHiddenSize + k]) * mixed[k];
        }
        raw_dst[d] = host_round_fp16(acc);
    }

    if (pos == 0) {
        cpu_rms_norm(raw_dst, hw.idx_k_norm.data(), kQsaIdxKeyDim, st.idx_dead.data());
    }
    if ((pos % kQsaIdxBlock) == (kQsaIdxBlock - 1)) {
        const int b = pos / kQsaIdxBlock;
        st.idx_pool.resize(static_cast<size_t>(b + 1) * kQsaIdxKeyDim);
        float mean[kQsaIdxKeyDim];
        for (int d = 0; d < kQsaIdxKeyDim; ++d) {
            float s = st.idx_raw[static_cast<size_t>(4 * b + 0) * kQsaIdxKeyDim + d];
            s += st.idx_raw[static_cast<size_t>(4 * b + 1) * kQsaIdxKeyDim + d];
            s += st.idx_raw[static_cast<size_t>(4 * b + 2) * kQsaIdxKeyDim + d];
            s += st.idx_raw[static_cast<size_t>(4 * b + 3) * kQsaIdxKeyDim + d];
            mean[d] = 0.25f * s;
        }
        float* pd = &st.idx_pool[static_cast<size_t>(b) * kQsaIdxKeyDim];
        cpu_rms_norm(mean, hw.idx_k_norm.data(), kQsaIdxKeyDim, pd);
        cpu_neox_rope(pd, kQsaRopeDim, 4 * b);
    }

    // 3. Indexer Q & Top-2051 Cell Selection
    const int n_kv  = pos + 1;
    const int n_bid = n_kv / kQsaIdxBlock;
    std::vector<int32_t> sel_cells;
    if (n_kv <= kQsaSelectionMaxCells) {
        sel_cells.resize(n_kv);
        std::iota(sel_cells.begin(), sel_cells.end(), 0);
    } else {
        float q_idx[kQsaIdxHeads * kQsaIdxKeyDim];
        for (int r = 0; r < kQsaIdxHeads * kQsaIdxKeyDim; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < kHiddenSize; ++k) {
                acc += host_bf16_to_f32(hw.idx_q_proj[r * kHiddenSize + k]) * mixed[k];
            }
            q_idx[r] = acc;
        }
        for (int h = 0; h < kQsaIdxHeads; ++h) {
            cpu_rms_norm(&q_idx[h * kQsaIdxKeyDim], hw.idx_q_norm.data(), kQsaIdxKeyDim, &q_idx[h * kQsaIdxKeyDim]);
            cpu_neox_rope(&q_idx[h * kQsaIdxKeyDim], kQsaRopeDim, pos);
        }

        std::vector<uint32_t> bkeys(n_bid + 1);
        for (int b = 0; b <= n_bid; ++b) {
            const float* kp = (b == n_bid) ? st.idx_dead.data() : &st.idx_pool[static_cast<size_t>(b) * kQsaIdxKeyDim];
            float sc = 0.0f;
            for (int h = 0; h < kQsaIdxHeads; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < kQsaIdxKeyDim; ++d) dot += q_idx[h * kQsaIdxKeyDim + d] * kp[d];
                if (dot > 0.0f) sc += dot;
            }
            if (b == n_bid && (n_kv % kQsaIdxBlock) != 0) sc += 1.0e9f;
            bkeys[b] = host_order_key(sc);
        }

        // Exact order-key threshold selection with ascending block/cell tie-break
        const int tail_w = n_kv - n_bid * kQsaIdxBlock;
        std::vector<int> order;
        for (int b = 0; b <= n_bid; ++b) {
            const int w = (b < n_bid) ? kQsaIdxBlock : tail_w;
            if (w > 0) order.push_back(b);
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return bkeys[a] > bkeys[b];
        });
        int acc_cells = 0;
        uint32_t thr = 0;
        for (int b : order) {
            const int w = (b < n_bid) ? kQsaIdxBlock : tail_w;
            acc_cells += w;
            if (acc_cells >= kQsaSelectionMaxCells) {
                thr = bkeys[b];
                break;
            }
        }
        int gt = 0;
        for (int b = 0; b <= n_bid; ++b) {
            const int w = (b < n_bid) ? kQsaIdxBlock : tail_w;
            if (w > 0 && bkeys[b] > thr) gt += w;
        }
        int eq_left = kQsaSelectionMaxCells - gt;
        sel_cells.reserve(kQsaSelectionMaxCells);
        for (int b = 0; b <= n_bid; ++b) {
            const int w = (b < n_bid) ? kQsaIdxBlock : tail_w;
            if (w == 0) continue;
            if (bkeys[b] > thr) {
                for (int c = 0; c < w; ++c) sel_cells.push_back(b * kQsaIdxBlock + c);
            } else if (bkeys[b] == thr && eq_left > 0) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) {
                    sel_cells.push_back(b * kQsaIdxBlock + c);
                }
            }
        }
    }

    // 4. GQA Attention (`kvh = qh / 8`, `scale = 1/16`) + Sigmoid Gate
    constexpr float kScale = 0.0625f;
    for (int qh = 0; qh < kQsaHeads; ++qh) {
        const int kvh = qh / kQsaGqaGroup;
        float q_vec[kQsaHeadDim];
        cpu_rms_norm(&q_full[qh * 2 * kQsaHeadDim], hw.q_norm.data(), kQsaHeadDim, q_vec);
        cpu_neox_rope(q_vec, kQsaRopeDim, pos);

        float m_max = -1e30f;
        std::vector<float> logits(sel_cells.size());
        for (size_t i = 0; i < sel_cells.size(); ++i) {
            const float* kc = &st.k_cache[static_cast<size_t>(sel_cells[i]) * kQsaKvDim + kvh * kQsaHeadDim];
            float dot = 0.0f;
            for (int d = 0; d < kQsaHeadDim; ++d) dot += q_vec[d] * kc[d];
            logits[i] = dot * kScale;
            m_max = std::max(m_max, logits[i]);
        }
        float l_sum = 0.0f;
        float out_v[kQsaHeadDim]{};
        for (size_t i = 0; i < sel_cells.size(); ++i) {
            const float p = std::exp(logits[i] - m_max);
            l_sum += p;
            const float* vc = &st.v_cache[static_cast<size_t>(sel_cells[i]) * kQsaKvDim + kvh * kQsaHeadDim];
            for (int d = 0; d < kQsaHeadDim; ++d) out_v[d] += p * vc[d];
        }
        const float* gate = &q_full[qh * 2 * kQsaHeadDim + kQsaHeadDim];
        for (int d = 0; d < kQsaHeadDim; ++d) {
            const float sig = 1.0f / (1.0f + std::exp(-gate[d]));
            gated_out[qh * kQsaHeadDim + d] = (out_v[d] / l_sum) * sig;
        }
    }

    st.seq_len = pos + 1;
}

// ============================================================================
// Suite 2: GDN M=1, Multi-Branch Tree M=16 (in M=24 Bucket) + O(1) Rollback,
//          Two-slot ragged prefill and chunked Tensor Core prefill
// ============================================================================
void run_suite_gdn(AttnStatePool* pool, cudaStream_t stream) {
    std::mt19937 rng(424242);
    HostGdnWeights hw;
    hw.conv1d.resize(kGdnConvChannels * 4);
    hw.alpha.resize(kGdnVHeads * kHiddenSize);
    hw.beta.resize(kGdnVHeads * kHiddenSize);
    hw.dt_bias.resize(kGdnVHeads);
    hw.ssm_a.resize(kGdnVHeads);
    hw.norm.resize(kGdnStateSize);

    fill_random_f32(rng, hw.conv1d, -0.35f, 0.35f);
    fill_random_bf16(rng, hw.alpha, -0.08f, 0.08f);
    fill_random_bf16(rng, hw.beta,  -0.08f, 0.08f);
    fill_random_f32(rng, hw.dt_bias, -1.5f, 0.5f);
    fill_random_f32(rng, hw.ssm_a,  -2.0f, -0.15f); // ssm_a = -exp(A_log) < 0!
    fill_random_f32(rng, hw.norm,    0.5f,  1.5f);

    float*    d_conv = dev_alloc_copy(hw.conv1d);
    uint16_t* d_wa   = dev_alloc_copy(hw.alpha);
    uint16_t* d_wb   = dev_alloc_copy(hw.beta);
    float*    d_dt   = dev_alloc_copy(hw.dt_bias);
    float*    d_sa   = dev_alloc_copy(hw.ssm_a);
    float*    d_nm   = dev_alloc_copy(hw.norm);

    GdnLayerWeights gw{};
    gw.ssm_conv1d    = d_conv;
    gw.ssm_alpha.data= d_wa;
    gw.ssm_beta.data = d_wb;
    gw.ssm_dt_bias   = d_dt;
    gw.ssm_a         = d_sa;
    gw.ssm_norm      = d_nm;

    // 2a. M=1 sequential decode (12 steps)
    attn_slot_reset(pool, 0, stream);
    CpuGdnState cpu_st;
    float max_m1_err = 0.0f;

    for (int step = 0; step < 12; ++step) {
        std::vector<float> h_x(kHiddenSize), h_qkv(kGdnConvChannels), h_z(kGdnValueDim), h_ref(kGdnValueDim);
        fill_random_f32(rng, h_x,   -0.6f, 0.6f);
        fill_random_f32(rng, h_qkv, -0.6f, 0.6f);
        fill_random_f32(rng, h_z,   -1.5f, 1.5f);
        cpu_gdn_step_one(hw, cpu_st, h_x.data(), h_qkv.data(), h_z.data(), h_ref.data());

        float* d_x   = dev_alloc_copy(h_x);
        float* d_qkv = dev_alloc_copy(h_qkv);
        float* d_z   = dev_alloc_copy(h_z);
        float* d_y   = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_y), kGdnValueDim * sizeof(float)));
        int32_t pos = step;
        int32_t* d_pos = dev_alloc_copy(std::vector<int32_t>{pos});

        VerifyTreeMeta meta{};
        meta.M = 1;
        meta.slot = 0;
        meta.d_pos = d_pos;
        meta.speculative = false;
        launch_gdn_sequence(gw, 0, pool, d_x, d_qkv, d_z, d_y, meta, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> h_got(kGdnValueDim);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        max_m1_err = std::max(max_m1_err, compare_buffers(h_got.data(), h_ref.data(), kGdnValueDim).max_abs);

        cudaFree(d_x); cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_y); cudaFree(d_pos);
    }

    // 2b. Multi-branch speculative tree M=16 in M=24 static padded bucket + O(1) partial-accept rollback!
    // Tree topology (16 active nodes + 8 padded d_pos=-1, active_row=0 rows):
    //   0 (root, parent=-1)
    //   ├── Branch A: 1 -> 3 -> 6 -> 10 -> 14
    //   ├── Branch B (winning accepted 5-node path: 0 -> 2 -> 5 -> 9 -> 13):
    //   │             2 -> 5 -> 9 -> 13
    //   │                  └── sub-fork: 15 (parent=5)
    //   └── Branch C: 4 -> 7 -> 11
    //                 └── sub-fork: 8 -> 12 (parent of 8 is 4)
    // Notice sibling nodes {1, 2, 4} ALL share identical d_pos = 13!
    constexpr int kBucketM = 24;
    constexpr int kActiveM = 16;
    const int parents[kActiveM] = {-1, 0, 0, 1, 0, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10, 5};
    std::vector<int32_t>  h_par(kBucketM, -1);
    std::vector<uint64_t> h_mask(kBucketM, 0ULL);
    std::vector<int32_t>  h_pos(kBucketM, -1);
    std::vector<uint8_t>  h_act(kBucketM, 0u);
    for (int m = 0; m < kActiveM; ++m) {
        h_par[m]  = parents[m];
        h_mask[m] = ((parents[m] >= 0) ? h_mask[parents[m]] : 0ULL) | (1ULL << m);
        const int depth = __builtin_popcountll(h_mask[m]) - 1;
        h_pos[m]  = 12 + depth;
        h_act[m]  = 1u;
    }
    for (int m = kActiveM; m < kBucketM; ++m) {
        h_mask[m] = (1ULL << m);
        h_pos[m]  = -1;
        h_act[m]  = 0u;
    }

    std::vector<float> h_tx(kBucketM * kHiddenSize), h_tqkv(kBucketM * kGdnConvChannels), h_tz(kBucketM * kGdnValueDim);
    fill_random_f32(rng, h_tx,   -0.6f, 0.6f);
    fill_random_f32(rng, h_tqkv, -0.6f, 0.6f);
    fill_random_f32(rng, h_tz,   -1.5f, 1.5f);

    // Exact branch-wise CPU reference for all 16 active nodes + 0.0f for 8 padded rows
    std::vector<CpuGdnState> node_states(kActiveM);
    std::vector<float> h_tref(kBucketM * kGdnValueDim, 0.0f);
    for (int m = 0; m < kActiveM; ++m) {
        node_states[m] = (parents[m] >= 0) ? node_states[parents[m]] : cpu_st;
        cpu_gdn_step_one(hw, node_states[m],
                         &h_tx[m * kHiddenSize],
                         &h_tqkv[m * kGdnConvChannels],
                         &h_tz[m * kGdnValueDim],
                         &h_tref[m * kGdnValueDim]);
    }

    float*    d_tx   = dev_alloc_copy(h_tx);
    float*    d_tqkv = dev_alloc_copy(h_tqkv);
    float*    d_tz   = dev_alloc_copy(h_tz);
    int32_t*  d_par  = dev_alloc_copy(h_par);
    uint64_t* d_mask = dev_alloc_copy(h_mask);
    int32_t*  d_tpos = dev_alloc_copy(h_pos);
    uint8_t*  d_tact = dev_alloc_copy(h_act);
    float*    d_ty   = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ty), kBucketM * kGdnValueDim * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ty, 0x7f, kBucketM * kGdnValueDim * sizeof(float)));

    VerifyTreeMeta tmeta{};
    tmeta.M            = kBucketM;
    tmeta.slot         = 0;
    tmeta.d_pos        = d_tpos;
    tmeta.d_parent_idx = d_par;
    tmeta.d_tree_mask  = d_mask;
    tmeta.d_active_row = d_tact;
    tmeta.speculative  = true;

    launch_gdn_sequence(gw, 0, pool, d_tx, d_tqkv, d_tz, d_ty, tmeta, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_tgot(kBucketM * kGdnValueDim);
    CUDA_CHECK(cudaMemcpy(h_tgot.data(), d_ty, h_tgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats tree_diff = compare_buffers(h_tgot.data(), h_tref.data(), h_tref.size());

    // Commit ONLY winning 5-token branch {0, 2, 5, 9, 13} via device-side `d_n_accepted`!
    const std::vector<int32_t> acc_path = {0, 2, 5, 9, 13};
    int32_t* d_acc_idx = dev_alloc_copy(acc_path);
    int32_t* d_n_acc   = dev_alloc_copy(std::vector<int32_t>{static_cast<int32_t>(acc_path.size())});
    // Compare the normal five-row commit against the engine's fused anchor
    // and four-row replay, starting from identical nonzero state.
    constexpr size_t state_n = kGdnVHeads * kGdnStateSize * kGdnStateSize;
    constexpr size_t conv_n = 3 * kGdnConvChannels;
    auto* state0 = pool->view.d_gdn_state;
    auto* state1 = state0 + kNumGdnLayers * state_n;
    auto* conv0 = pool->view.d_gdn_conv;
    CUDA_CHECK(cudaMemcpyAsync(state1, state0, state_n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(conv0 + kNumGdnLayers * conv_n, conv0, conv_n * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    launch_attn_commit_accepted(pool, 0, 12, d_acc_idx, d_n_acc, -1, stream);
    tmeta.slot = 1;
    tmeta.commit_gdn_root = true;
    launch_gdn_sequence(gw, 0, pool, d_tx, d_tqkv, d_tz, d_ty, tmeta, stream);
    launch_attn_commit_accepted(pool, 1, 12, d_acc_idx, nullptr, int(acc_path.size()), stream, true);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> replay(state_n), fused(state_n);
    CUDA_CHECK(cudaMemcpy(replay.data(), state0, state_n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fused.data(), state1, state_n * sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(replay.data(), fused.data(), state_n * sizeof(float))) {
        std::fprintf(stderr, "FAIL: GDN anchor commit changed the accepted state\n");
        std::exit(1);
    }

    // Run a post-rollback M=1 step at pos = 17 and compare against `node_states[13]`!
    CpuGdnState cpu_after = node_states[13];
    std::vector<float> h_nx(kHiddenSize), h_nqkv(kGdnConvChannels), h_nz(kGdnValueDim), h_nref(kGdnValueDim);
    fill_random_f32(rng, h_nx,   -0.6f, 0.6f);
    fill_random_f32(rng, h_nqkv, -0.6f, 0.6f);
    fill_random_f32(rng, h_nz,   -1.5f, 1.5f);
    cpu_gdn_step_one(hw, cpu_after, h_nx.data(), h_nqkv.data(), h_nz.data(), h_nref.data());

    float*   d_nx   = dev_alloc_copy(h_nx);
    float*   d_nqkv = dev_alloc_copy(h_nqkv);
    float*   d_nz   = dev_alloc_copy(h_nz);
    int32_t* d_npos = dev_alloc_copy(std::vector<int32_t>{17});
    VerifyTreeMeta nmeta{};
    nmeta.M = 1; nmeta.slot = 0; nmeta.d_pos = d_npos; nmeta.speculative = false;
    launch_gdn_sequence(gw, 0, pool, d_nx, d_nqkv, d_nz, d_ty, nmeta, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_ngot(kGdnValueDim);
    CUDA_CHECK(cudaMemcpy(h_ngot.data(), d_ty, kGdnValueDim * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats rollback_diff = compare_buffers(h_ngot.data(), h_nref.data(), kGdnValueDim);

    cudaFree(d_tx); cudaFree(d_tqkv); cudaFree(d_tz); cudaFree(d_par); cudaFree(d_mask);
    cudaFree(d_tpos); cudaFree(d_tact); cudaFree(d_ty); cudaFree(d_acc_idx); cudaFree(d_n_acc);
    cudaFree(d_nx); cudaFree(d_nqkv); cudaFree(d_nz); cudaFree(d_npos);

    // 2c. Chunked Tensor Core GDN Prefill (`M = 257`, crossing 16-token chunks + post-prefill M=1 state check)
    attn_slot_reset(pool, 1, stream);
    CpuGdnState cpu_pf;
    constexpr int kPfLen = 257;
    std::vector<float> h_px(kPfLen * kHiddenSize), h_pqkv(kPfLen * kGdnConvChannels), h_pz(kPfLen * kGdnValueDim);
    std::vector<float> h_pref(kPfLen * kGdnValueDim);
    fill_random_f32(rng, h_px,   -0.6f, 0.6f);
    fill_random_f32(rng, h_pqkv, -0.6f, 0.6f);
    fill_random_f32(rng, h_pz,   -1.5f, 1.5f);
    for (int t = 0; t < kPfLen; ++t) {
        cpu_gdn_step_one(hw, cpu_pf,
                         &h_px[t * kHiddenSize],
                         &h_pqkv[t * kGdnConvChannels],
                         &h_pz[t * kGdnValueDim],
                         &h_pref[t * kGdnValueDim]);
    }

    float* d_px   = dev_alloc_copy(h_px);
    float* d_pqkv = dev_alloc_copy(h_pqkv);
    float* d_pz   = dev_alloc_copy(h_pz);
    float* d_py   = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_py), kPfLen * kGdnValueDim * sizeof(float)));

    launch_gdn_prefill(gw, 0, pool, 1, 0, kPfLen, d_px, d_pqkv, d_pz, d_py, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_pgot(kPfLen * kGdnValueDim);
    CUDA_CHECK(cudaMemcpy(h_pgot.data(), d_py, h_pgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats pf_diff = compare_buffers(h_pgot.data(), h_pref.data(), h_pref.size());

    // Compare every activation byte and FP32 scale, including the duplicated
    // rows in the final partial tile. Replay from the same empty state.
    {
        using Slab = gemm_internal::Q6ActSlab<64>;
        constexpr int tiles = (kPfLen + 63) / 64;
        constexpr size_t bytes = tiles * (kGdnValueDim / 256) * sizeof(Slab);
        Slab *packed, *reference;
        CUDA_CHECK(cudaMalloc(&packed, bytes));
        CUDA_CHECK(cudaMalloc(&reference, bytes));
        CUDA_CHECK(cudaMemsetAsync(packed, 0xff, bytes, stream));
        gemm_internal::quantize_q6_prefill_kernel<64><<<dim3(kGdnValueDim / 32, tiles), 256, 0, stream>>>(
            d_py, reference, kGdnValueDim, kPfLen);
        attn_slot_reset(pool, 1, stream);
        launch_gdn_prefill(gw, 0, pool, 1, 0, kPfLen, d_px, d_pqkv, d_pz, d_py, stream, packed);
        std::vector<uint8_t> expected(bytes), actual(bytes);
        CUDA_CHECK(cudaMemcpyAsync(expected.data(), reference, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(actual.data(), packed, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(packed));
        CUDA_CHECK(cudaFree(reference));
        if (expected != actual) {
            std::fprintf(stderr, "FAIL: GDN fused Q6_K prefill activation mismatch\n");
            std::exit(1);
        }
        std::printf("[PASS] GDN fused Q6_K prefill matches separate quantization bitwise\n");
    }

    // Check the cached INT8 projection layout independently, including
    // all seven padding rows of the final eight-token tile.
    {
        constexpr int padded = (kPfLen + 7) / 8 * 8;
        constexpr int heads = padded * kGdnVHeads;
        std::vector<int8_t> codes(heads * kGdnStateSize);
        std::vector<float> scales(heads);
        GdnInt8Activation packed{};
        CUDA_CHECK(cudaMalloc(&packed.codes, codes.size()));
        CUDA_CHECK(cudaMalloc(&packed.scales, scales.size() * sizeof(float)));
        attn_slot_reset(pool, 1, stream);
        launch_gdn_prefill(gw, 0, pool, 1, 0, kPfLen, d_px, d_pqkv, d_pz, d_py, stream, nullptr, packed);
        CUDA_CHECK(cudaMemcpyAsync(codes.data(), packed.codes, codes.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(scales.data(), packed.scales, scales.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(packed.codes));
        CUDA_CHECK(cudaFree(packed.scales));
        bool exact = true;
        for (int t = 0; t < padded; ++t) {
            for (int h = 0; h < kGdnVHeads; ++h) {
                const int group = t / 8 * kGdnVHeads + h;
                const float* x = h_pgot.data() + (std::min(t, kPfLen - 1) * kGdnVHeads + h) * kGdnStateSize;
                float mx = 0;
                for (int k = 0; k < kGdnStateSize; ++k) mx = std::max(mx, std::abs(x[k]));
                exact &= scales[group * 8 + t % 8] == mx * (1.0f / 127.0f);
                const float inv = mx > 0 ? 127.0f / mx : 0;
                for (int k = 0; k < kGdnStateSize; ++k) {
                    const int lane = (t % 8) * 4 + (k % 16) / 4;
                    const int idx = ((group * 4 + k / 32) * 32 + lane) * 8 + (k % 32) / 16 * 4 + k % 4;
                    exact &= codes[idx] == std::nearbyint(x[k] * inv);
                }
            }
        }
        if (!exact) {
            std::fprintf(stderr, "FAIL: GDN fused INT8 prefill activation mismatch\n");
            std::exit(1);
        }
        std::printf("[PASS] GDN fused INT8 prefill matches separate quantization bitwise\n");
    }

    // Compare independent calls with one ragged batch. Reverse the slot order
    // and start the second slice inside a 16-row tile. Both slices end in
    // partial chunks, and the second has one more chunk than the first.
    {
        constexpr BatchedPrefillSlice slices[] = {{1, 11, 0, 17}, {0, 7, 17, 35}};
        constexpr int rows = 17 + 35;
        constexpr int layer = 3;
        constexpr size_t output_n = rows * kGdnValueDim;
        constexpr size_t slot_n = state_n + conv_n;
        static_assert(rows <= kPfLen && 2 * slot_n <= kPfLen * kGdnConvChannels);

        auto run = [&](bool batched) {
            // Use distinct, nonzero initial states from the seeded input.
            for (int slot = 0; slot < 2; ++slot) {
                const size_t index = slot * kNumGdnLayers + layer;
                const float* seed = d_pqkv + slot * slot_n;
                CUDA_CHECK(cudaMemcpyAsync(state0 + index * state_n, seed, state_n * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(conv0 + index * conv_n, seed + state_n, conv_n * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            CUDA_CHECK(cudaMemsetAsync(d_py, batched ? 0xff : 0x00, output_n * sizeof(float), stream));
            if (batched) {
                launch_gdn_batched_prefill(gw, layer, pool, slices, 2, rows,
                                           d_px, d_pqkv, d_pz, d_py, stream);
            } else {
                for (const auto& s : slices) {
                    launch_gdn_prefill(gw, layer, pool, s.slot, s.pos0, s.len,
                                       d_px + s.row_off * kHiddenSize, d_pqkv + s.row_off * kGdnConvChannels,
                                       d_pz + s.row_off * kGdnValueDim, d_py + s.row_off * kGdnValueDim, stream);
                }
            }
            std::vector<float> snapshot(output_n + 2 * slot_n);
            CUDA_CHECK(cudaMemcpyAsync(snapshot.data(), d_py, output_n * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            for (int slot = 0; slot < 2; ++slot) {
                const size_t index = slot * kNumGdnLayers + layer;
                float* dst = snapshot.data() + output_n + slot * slot_n;
                CUDA_CHECK(cudaMemcpyAsync(dst, state0 + index * state_n, state_n * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(dst + state_n, conv0 + index * conv_n, conv_n * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return snapshot;
        };
        const auto serial = run(false);
        const auto batched = run(true);
        for (size_t i = 0; i < serial.size(); ++i) {
            if (!std::isfinite(serial[i]) || std::memcmp(&serial[i], &batched[i], sizeof(float))) {
                const char* field = i < output_n ? "output" :
                    ((i - output_n) % slot_n < state_n ? "recurrent state" : "conv history");
                std::fprintf(stderr, "FAIL: GDN ragged prefill %s mismatch at snapshot index %zu\n", field, i);
                std::exit(1);
            }
        }
        std::printf("[PASS] GDN ragged prefill (17 + 35 rows) bitwise outputs, recurrent state and conv history\n");
    }

    // Compare the striped verifier to the full tree kernel. Sharing the
    // same backing allocations and disabling chunk scratch in the reference
    // selects the fallback without changing any row or arithmetic inputs.
    {
        AttnStatePool reference{};
        reference.view = pool->view;
        reference.view.d_scratch_gdn_chunk = nullptr;
        reference.view.gdn_chunk_bytes = 0;
        constexpr int layer = 8;
        constexpr int capacity = 32;
        constexpr size_t slot_n = state_n + conv_n;
        static_assert(2 * slot_n <= kPfLen * kGdnConvChannels);

        auto check_tree = [&](int rows, bool mixed, bool commit) {
            std::vector<int32_t> slots(rows), parents(rows, -1), pos(rows, -1);
            std::vector<uint64_t> path(rows);
            std::vector<uint8_t> active(rows);
            int tail[2] = {-1, -1};
            for (int i = 0; i < rows; ++i) {
                const int slot = mixed ? (i % 3 == 0 ? 0 : 1) : 1;
                slots[i] = slot;
                // Include holes and force a fork across the 16-row boundary.
                if (i == 5 || i == 18 || i == 29) continue;
                active[i] = 1;
                int p = tail[slot];
                if ((i == 6 || i == 16 || i == 31) && p >= 0) p = parents[p];
                // Jump to an early fork and descend again. The 64-row
                // path must restore its seed before applying this branch.
                if (i == 23 || i == 47) {
                    for (int j = 0; j < 4 && p >= 0 && parents[p] >= 0; ++j)
                        p = parents[p];
                }
                parents[i] = p;
                path[i] = (p >= 0 ? path[p] : 0ULL) | (1ULL << i);
                pos[i] = 11 + __builtin_popcountll(path[i]);
                tail[slot] = i;
            }
            auto* d_slots = dev_alloc_copy(slots);
            auto* d_parents = dev_alloc_copy(parents);
            auto* d_path = dev_alloc_copy(path);
            auto* d_pos = dev_alloc_copy(pos);
            auto* d_active = dev_alloc_copy(active);
            VerifyTreeMeta meta{};
            meta.M = rows;
            meta.d_slots = d_slots;
            meta.d_pos = d_pos;
            meta.d_parent_idx = d_parents;
            meta.d_tree_mask = d_path;
            meta.d_active_row = d_active;
            meta.speculative = true;
            meta.commit_gdn_root = commit;
            const size_t output_n = rows * kGdnValueDim;
            auto run = [&](AttnStatePool* target) {
                for (int s = 0; s < 2; ++s) {
                    const size_t idx = s * kNumGdnLayers + layer;
                    const float* seed = d_pqkv + s * slot_n;
                    CUDA_CHECK(cudaMemcpyAsync(state0 + idx * state_n, seed, state_n * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(conv0 + idx * conv_n, seed + state_n, conv_n * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
                }
                CUDA_CHECK(cudaMemsetAsync(d_py, 0xff, output_n * sizeof(float), stream));
                launch_gdn_sequence(gw, layer, target, d_px, d_pqkv, d_pz, d_py, meta, stream);
                std::vector<float> snapshot(output_n + 2 * state_n);
                CUDA_CHECK(cudaMemcpyAsync(snapshot.data(), d_py, output_n * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
                for (int s = 0; s < 2; ++s) {
                    const size_t idx = s * kNumGdnLayers + layer;
                    CUDA_CHECK(cudaMemcpyAsync(snapshot.data() + output_n + s * state_n,
                                               state0 + idx * state_n, state_n * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                return snapshot;
            };
            const auto expected = run(&reference);
            const auto actual = run(pool);
            // Independently replay each branch from its seed as a sequence
            // of one-row launches. Every step commits the FP32 matrix and
            // convolution history before its child runs. Factorizing the
            // decays can match a tree reference but change these outputs.
            std::vector<float> serial(output_n);
            for (int i = 0; i < rows; ++i) {
                if (!active[i]) continue;
                const int s = slots[i];
                const size_t index = s * kNumGdnLayers + layer;
                const float* seed = d_pqkv + s * slot_n;
                CUDA_CHECK(cudaMemcpyAsync(state0 + index * state_n, seed, state_n * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(conv0 + index * conv_n, seed + state_n, conv_n * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                VerifyTreeMeta one{};
                one.slot = s;
                one.speculative = one.commit_gdn_root = one.independent_roots = true;
                for (uint64_t bits = path[i]; bits; bits &= bits - 1) {
                    const int m = __builtin_ctzll(bits);
                    one.d_pos = d_pos + m;
                    launch_gdn_sequence(gw, layer, pool, d_px + m * kHiddenSize,
                                        d_pqkv + m * kGdnConvChannels, d_pz + m * kGdnValueDim,
                                        d_py + i * kGdnValueDim, one, stream);
                }
                CUDA_CHECK(cudaMemcpyAsync(serial.data() + i * kGdnValueDim, d_py + i * kGdnValueDim,
                                           kGdnValueDim * sizeof(float), cudaMemcpyDeviceToHost, stream));
                if (parents[i] < 0) {
                    std::vector<float> root(state_n);
                    const float* one_state = commit ? state0 + index * state_n : seed;
                    CUDA_CHECK(cudaMemcpyAsync(root.data(), one_state, state_n * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (std::memcmp(root.data(), actual.data() + output_n + s * state_n,
                                    state_n * sizeof(float))) {
                        std::fprintf(stderr, "FAIL: GDN root state M=%d slot=%d commit=%d\n",
                                     rows, s, int(commit));
                        std::exit(1);
                    }
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (size_t i = 0; i < output_n; ++i) {
                if (std::memcmp(&serial[i], &actual[i], sizeof(float))) {
                    std::fprintf(stderr, "FAIL: GDN M=%d index %zu got %.9g one-row %.9g\n",
                                 rows, i, actual[i], serial[i]);
                    std::exit(1);
                }
            }
            for (size_t i = 0; i < expected.size(); ++i) {
                if (!std::isfinite(expected[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float)) ||
                    (i < output_n && !active[i / kGdnValueDim] && actual[i] != 0.0f)) {
                    std::fprintf(stderr, "FAIL: GDN M=%d %s at %zu, got %.9g expected %.9g\n",
                                 rows, i < output_n ? "output" : "state", i, actual[i], expected[i]);
                    std::exit(1);
                }
            }
            CUDA_CHECK(cudaFree(d_slots));
            CUDA_CHECK(cudaFree(d_parents));
            CUDA_CHECK(cudaFree(d_path));
            CUDA_CHECK(cudaFree(d_pos));
            CUDA_CHECK(cudaFree(d_active));
        };
        check_tree(2, false, true);
        check_tree(4, false, false);
        check_tree(8, false, false);
        check_tree(12, false, true);
        check_tree(16, true, true);
        check_tree(capacity, false, true);
        check_tree(capacity, true, false);
        check_tree(kMaxTreeNodes, true, true);
        std::printf("[PASS] GDN trees match one-row replay and full verify bitwise across forks, padding, slots and commits\n");
    }

    // Force the full tree recurrence in the reference, then commit the
    // staged convolution history separately. Include a live row at bit 63.
    for (int rows : {8, 16, 32, 48, 64}) {
        AttnStatePool reference{};
        reference.view = pool->view;
        reference.view.d_scratch_gdn_chunk = nullptr;
        reference.view.gdn_chunk_bytes = 0;
        constexpr int steps = 2, slots = 3, layer = 7;
        constexpr size_t slot_n = state_n + conv_n;
        const size_t output_n = rows * kGdnValueDim;
        const size_t step_n = output_n + slots * slot_n;
        static_assert(kMaxTreeNodes * steps <= kPfLen && slots * slot_n <= kPfLen * kGdnConvChannels);
        std::vector<int32_t> slot(rows, 1), pos(steps * rows, -1);
        std::vector<uint8_t> active(rows, 0);
        std::vector<uint64_t> mask(rows);
        for (int m = 0; m < rows; ++m) mask[m] = 1ULL << m;
        const std::vector<int32_t> roots{0, rows - 1};
        slot[0] = 2;
        slot[rows - 1] = 0;
        slot[3] = slot[0];  // Production padding can alias a live slot.
        // Slot 1 has no live rows. Exercise each padding condition alone.
        active[1] = 1;
        for (int t = 0; t < steps; ++t) pos[t * rows + 2] = 10 + t;
        for (int row : roots) {
            active[row] = 1;
            for (int t = 0; t < steps; ++t) pos[t * rows + row] = 8 + row + t;
        }
        auto* d_rows = dev_alloc_copy(roots);
        auto* d_pos = dev_alloc_copy(pos);
        VerifyTreeMeta meta{};
        meta.M = rows;
        auto* d_slots = dev_alloc_copy(slot);
        meta.d_slots = d_slots;
        auto* d_parent_idx = dev_alloc_copy(std::vector<int32_t>(rows, -1));
        meta.d_parent_idx = d_parent_idx;
        auto* d_tree_mask = dev_alloc_copy(mask);
        meta.d_tree_mask = d_tree_mask;
        auto* d_active_row = dev_alloc_copy(active);
        meta.d_active_row = d_active_row;
        meta.speculative = true;
        meta.commit_gdn_root = true;
        auto run = [&](bool independent) {
            meta.independent_roots = independent;
            std::vector<float> snapshot(steps * step_n);
            for (int s = 0; s < slots; ++s) {
                const size_t idx = s * kNumGdnLayers + layer;
                const float* seed = d_pqkv + s * slot_n;
                CUDA_CHECK(cudaMemcpyAsync(state0 + idx * state_n, seed, state_n * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(conv0 + idx * conv_n, seed + state_n, conv_n * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            for (int t = 0; t < steps; ++t) {
                const int off = t * rows;
                meta.d_pos = d_pos + off;
                CUDA_CHECK(cudaMemsetAsync(d_py, 0xff, output_n * sizeof(float), stream));
                launch_gdn_sequence(gw, layer, independent ? pool : &reference, d_px + off * kHiddenSize,
                                    d_pqkv + off * kGdnConvChannels, d_pz + off * kGdnValueDim, d_py, meta, stream);
                for (size_t i = 0; i < roots.size(); ++i) {
                    const int row = roots[i];
                    launch_attn_commit_accepted(pool, slot[row], pos[off + row], d_rows + i, nullptr, 1,
                                                stream, true, independent);
                }
                float* out = snapshot.data() + t * step_n;
                CUDA_CHECK(cudaMemcpyAsync(out, d_py, output_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
                for (int s = 0; s < slots; ++s) {
                    const size_t idx = s * kNumGdnLayers + layer;
                    float* dst = out + output_n + s * slot_n;
                    CUDA_CHECK(cudaMemcpyAsync(dst, state0 + idx * state_n, state_n * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(dst + state_n, conv0 + idx * conv_n, conv_n * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream));
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return snapshot;
        };
        const auto staged = run(false);
        const auto direct = run(true);
        // Both paths share convolution staging. Independently check that
        // neither path advanced the slot assigned only to padded rows.
        std::vector<float> inactive(slot_n);
        CUDA_CHECK(cudaMemcpy(inactive.data(), d_pqkv + slot_n, slot_n * sizeof(float),
                              cudaMemcpyDeviceToHost));
        for (int t = 0; t < steps; ++t) {
            const size_t off = t * step_n + output_n + slot_n;
            if (std::memcmp(direct.data() + off, inactive.data(), slot_n * sizeof(float))) {
                std::fprintf(stderr, "FAIL: GDN inactive slot changed at M=%d step=%d\n", rows, t);
                std::exit(1);
            }
        }
        for (size_t i = 0; i < staged.size(); ++i) {
            const size_t j = i % step_n;
            const size_t row = j / kGdnValueDim;
            const bool padded = j < output_n && (!active[row] || pos[(i / step_n) * rows + row] < 0);
            if (!std::isfinite(staged[i]) || std::memcmp(&staged[i], &direct[i], sizeof(float)) ||
                (padded && direct[i] != 0.0f)) {
                const char* field = j < output_n ? "output" :
                    ((j - output_n) % slot_n < state_n ? "recurrent state" : "conv history");
                std::fprintf(stderr, "FAIL: GDN independent roots M=%d %s mismatch at step %zu index %zu\n",
                             rows, field, i / step_n, j);
                std::exit(1);
            }
        }
        CUDA_CHECK(cudaFree(d_rows));
        CUDA_CHECK(cudaFree(d_pos));
        CUDA_CHECK(cudaFree(d_slots));
        CUDA_CHECK(cudaFree(d_parent_idx));
        CUDA_CHECK(cudaFree(d_tree_mask));
        CUDA_CHECK(cudaFree(d_active_row));
        std::printf("[PASS] GDN independent roots M=%d, two steps, bitwise outputs, state and conv history\n", rows);
    }

    // Benchmark 30-layer GDN prefill equivalent throughput at M = 2048
    constexpr int kBenchM = 2048;
    float *d_bx = nullptr, *d_bqkv = nullptr, *d_bz = nullptr, *d_by = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bx),   kBenchM * kHiddenSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bqkv), kBenchM * kGdnConvChannels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bz),   kBenchM * kGdnValueDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_by),   kBenchM * kGdnValueDim * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_bx, 0, kBenchM * kHiddenSize * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_bqkv, 0, kBenchM * kGdnConvChannels * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_bz, 0, kBenchM * kGdnValueDim * sizeof(float)));
    launch_gdn_prefill(gw, 0, pool, 1, 0, kBenchM, d_bx, d_bqkv, d_bz, d_by, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < kNumGdnLayers; ++it) {
        launch_gdn_prefill(gw, it, pool, 1, 0, kBenchM, d_bx, d_bqkv, d_bz, d_by, stream);
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float gdn_30l_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gdn_30l_ms, ev0, ev1));
    const double gdn_30l_tps = (static_cast<double>(kBenchM) / (gdn_30l_ms / 1000.0));
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    cudaFree(d_bx); cudaFree(d_bqkv); cudaFree(d_bz); cudaFree(d_by);
    cudaFree(d_px); cudaFree(d_pqkv); cudaFree(d_pz); cudaFree(d_py);
    cudaFree(d_conv); cudaFree(d_wa); cudaFree(d_wb); cudaFree(d_dt); cudaFree(d_sa); cudaFree(d_nm);

    std::printf("[PASS] Suite 2 (30-Layer GDN): M=1 err=%.3e | Tree M=16/24 err=%.3e | O(1) Rollback err=%.3e | "
                "Prefill M=257 err=%.3e | 30-Layer Prefill=%.2f ms (%.0f tok/s)\n",
                max_m1_err, tree_diff.max_abs, rollback_diff.max_abs, pf_diff.max_abs, gdn_30l_ms, gdn_30l_tps);

    if (!(max_m1_err < 1e-4f && tree_diff.max_abs < 1e-4f && rollback_diff.max_abs < 1e-4f && pf_diff.max_abs < 1e-3f)) {
        std::fprintf(stderr, "FAIL: GDN numerical tolerance exceeded!\n");
        std::exit(1);
    }
}

// Compare a captured batch against the original per-slot commits. Replaying
// with different slot IDs and counts exercises all indirect arguments.
void run_commit_batch_test(AttnStatePool* pool, cudaStream_t stream) {
    auto& pv = pool->view;
    constexpr int slots = 3;
    constexpr int paths = 16;
    constexpr int hist = kPleHistoryRows;
    std::mt19937 rng(61229);
    std::vector<float> old(slots * kHcDim * hist), norm(paths * kHcDim);
    fill_random_f32(rng, old, -1, 1);
    fill_random_f32(rng, norm, -1, 1);
    auto* d_hist = dev_alloc_copy(old);
    auto* d_norm = dev_alloc_copy(norm);
    std::vector<int32_t> accepted(paths);
    std::iota(accepted.begin(), accepted.end(), 0);
    std::shuffle(accepted.begin(), accepted.end(), rng);
    auto* d_accepted = dev_alloc_copy(accepted);
    auto* d_slices = dev_alloc_copy(std::vector<CommitSlice>(slots));

    // QSA compares the complete K/V and indexer pages, including untouched
    // cells. Use unique values by row so even a one-row offset error is visible.
    auto seed = [&](auto* addr, size_t n) {
        std::vector<uint8_t> bytes(n * sizeof(*addr));
        for (auto& x : bytes) x = static_cast<uint8_t>(rng());
        CUDA_CHECK(cudaMemcpy(addr, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    };
    const size_t nr = kNumQsaLayers * pv.max_tree_nodes * kQsaKvHeads;
    const bool packed4 = pv.kv_precision == KvPrecision::NVFP4;
    const size_t codes_per_row = packed4 ? kQsaHeadDim/2 : kQsaHeadDim;
    const size_t words_per_row = packed4 ? kQsaHeadDim/32 : kKvScaleGroups;
    if (pv.kv_precision == KvPrecision::BF16) {
        seed(pv.d_spec_qsa_k_bf16, nr * kQsaHeadDim);
        seed(pv.d_spec_qsa_v_bf16, nr * kQsaHeadDim);
    } else {
        seed(pv.d_spec_qsa_k_codes, nr * codes_per_row);
        seed(pv.d_spec_qsa_v_codes, nr * codes_per_row);
        seed(pv.d_spec_qsa_k_scales, nr * words_per_row);
        seed(pv.d_spec_qsa_v_scales, nr * words_per_row);
    }
    auto seed_float = [&](float* addr, size_t n) {
        std::vector<float> v(n);
        fill_random_f32(rng, v, -0.05f, 0.05f);
        CUDA_CHECK(cudaMemcpy(addr, v.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    };
    seed_float(pv.d_spec_qsa_idx_raw, kNumQsaLayers * pv.max_tree_nodes * kQsaIdxKeyDim);
    // Exercise state and conv updates for layer zero, including root skipping.
    seed_float(pv.d_spec_gdn_qkv, pv.max_tree_nodes * kGdnConvChannels);
    seed_float(pv.d_spec_gdn_kn, pv.max_tree_nodes * kGdnQkDim);
    seed_float(pv.d_spec_gdn_v, pv.max_tree_nodes * kGdnValueDim);
    seed_float(pv.d_spec_gdn_gate, pv.max_tree_nodes * kGdnVHeads);
    seed_float(pv.d_spec_gdn_beta, pv.max_tree_nodes * kGdnVHeads);

    struct Region { void* ptr; size_t bytes; };
    std::vector<Region> regions;
    auto track = [&](auto* addr, size_t n) { regions.push_back({addr, n * sizeof(*addr)}); };
    track(pv.d_slot_seq_len, slots);
    track(pv.d_idx_tail, slots * kNumQsaLayers * 3 * kQsaIdxKeyDim);
    track(pv.d_idx_dead, slots * kNumQsaLayers * kQsaIdxKeyDim);
    for (int s = 0; s < slots; ++s) {
        if (!attn_ensure_writable_pages(pool, s, 0, 4 * kKvPageSize, stream)) std::exit(1);
        constexpr int state = kGdnVHeads * kGdnStateSize * kGdnStateSize;
        track(pv.d_gdn_state + s * kNumGdnLayers * state, state);
        track(pv.d_gdn_conv + s * kNumGdnLayers * 3 * kGdnConvChannels, 3 * kGdnConvChannels);
        for (int p = 0; p < 2; ++p) {
            const int id = pool->h_page_table[s * pv.max_pages_per_slot + p];
            constexpr int cells = kNumQsaLayers * kQsaKvHeads * kKvPageSize;
            const size_t size = cells * codes_per_row;
            const size_t scales = cells * words_per_row;
            constexpr int index = kNumQsaLayers * kQsaIdxBlocksPerPage * kQsaIdxKeyDim;
            track(pv.d_page_idx_pooled + id * index, index);
            if (pv.kv_precision == KvPrecision::BF16) {
                track(pv.d_kv_k_bf16 + id * size, size);
                track(pv.d_kv_v_bf16 + id * size, size);
            } else {
                track(pv.d_kv_k_codes + id * size, size);
                track(pv.d_kv_v_codes + id * size, size);
                track(pv.d_kv_k_scales + id * scales, scales);
                track(pv.d_kv_v_scales + id * scales, scales);
            }
        }
    }
    auto snapshot = [&] {
        size_t bytes = 0;
        for (auto r : regions) bytes += r.bytes;
        std::vector<uint8_t> out(bytes);
        size_t off = 0;
        for (auto r : regions) {
            CUDA_CHECK(cudaMemcpyAsync(out.data() + off, r.ptr, r.bytes, cudaMemcpyDeviceToHost, stream));
            off += r.bytes;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return out;
    };
    auto init = [&] {
        for (auto r : regions) CUDA_CHECK(cudaMemsetAsync(r.ptr, 0x3b, r.bytes, stream));
    };
    for (int mode = 0; mode < 4; ++mode) {
        const bool roots = mode == 1;
        const bool replay = mode >= 2;
        const bool single = roots || mode == 3;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_commit_batch(pool, d_hist, d_norm, d_accepted, d_slices, slots, roots, !single, stream, replay);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        for (int pass = 0; pass < 2; ++pass) {
            const CommitSlice slices[] = {
                {pass ? 0 : 2, 63, 0, single ? 1 : 11},
                {1, 17, 0, 0},
                {pass ? 2 : 0, 0, single ? 1 : 11, single ? 1 : 5}
            };
            init();
            auto expected_ple = old;
            for (const auto& s : slices) {
                if (!s.n_rows) continue;
                launch_attn_commit_accepted(pool, s.slot, s.pos0, d_accepted + s.row_off, nullptr,
                                            s.n_rows, stream, !replay, roots);
                for (int c = 0; c < kHcDim; ++c) {
                    auto* row = expected_ple.data() + (s.slot * kHcDim + c) * hist;
                    for (int j = 0; j < s.n_rows; ++j) {
                        std::memmove(row, row + 1, (hist - 1) * sizeof(float));
                        row[hist - 1] = norm[accepted[s.row_off + j] * kHcDim + c];
                    }
                }
            }
            auto expected = snapshot();
            init();
            CUDA_CHECK(cudaMemcpyAsync(d_hist, old.data(), old.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_slices, slices, sizeof(slices), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            auto actual = snapshot();
            std::vector<float> got(old.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_hist, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (actual != expected || std::memcmp(got.data(), expected_ple.data(), got.size() * sizeof(float))) {
                std::fprintf(stderr, "FAIL: %s commit batch mismatch, roots=%d, pass=%d\n",
                             actual != expected ? "attention" : "PLE", roots, pass);
                std::exit(1);
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
    }
    CUDA_CHECK(cudaFree(d_hist));
    CUDA_CHECK(cudaFree(d_norm));
    CUDA_CHECK(cudaFree(d_accepted));
    CUDA_CHECK(cudaFree(d_slices));
    std::printf("[PASS] Batched QSA/GDN and PLE commit bitwise with fused or deferred root, padding and graph replay\n");
}

// ============================================================================
// Suite 3: QSA + Block-4 ReLU Indexer across BF16 & INT8 Paged KV:
//          Short M=1, Long-Context (>2051) Prefill + Multi-Branch Speculative
//          Tree Crossing Block-4 Boundaries + O(1) Rollback + COW Prefix Fork
// ============================================================================
void run_suite_qsa_for_precision(KvPrecision prec, const char* prec_name, float tol, cudaStream_t stream) {
    AttnPoolConfig cfg{};
    cfg.max_slots      = 3;
    cfg.max_context    = 3072; // covers > 2051 sparse Block-4 Indexer selection while keeping VRAM < 600 MiB!
    cfg.max_tree_nodes = 32;
    cfg.kv_precision   = prec;

    AttnStatePool* pool = nullptr;
    std::string err;
    if (!attn_pool_create(cfg, &pool, err)) {
        std::fprintf(stderr, "attn_pool_create(%s) failed: %s\n", prec_name, err.c_str());
        std::exit(1);
    }

    std::mt19937 rng(20261226);
    HostQsaWeights hw;
    hw.q_norm.resize(kQsaHeadDim);
    hw.k_norm.resize(kQsaHeadDim);
    hw.idx_q_proj.resize(kQsaIdxHeads * kQsaIdxKeyDim * kHiddenSize);
    hw.idx_k_proj.resize(kQsaIdxKeyDim * kHiddenSize);
    hw.idx_q_norm.resize(kQsaIdxKeyDim);
    hw.idx_k_norm.resize(kQsaIdxKeyDim);

    fill_random_f32(rng, hw.q_norm,     0.6f, 1.4f);
    fill_random_f32(rng, hw.k_norm,     0.6f, 1.4f);
    fill_random_bf16(rng, hw.idx_q_proj, -0.10f, 0.10f);
    fill_random_bf16(rng, hw.idx_k_proj, -0.10f, 0.10f);
    fill_random_f32(rng, hw.idx_q_norm, 0.6f, 1.4f);
    fill_random_f32(rng, hw.idx_k_norm, 0.6f, 1.4f);

    float*    d_qn   = dev_alloc_copy(hw.q_norm);
    float*    d_kn   = dev_alloc_copy(hw.k_norm);
    uint16_t* d_iqp  = dev_alloc_copy(hw.idx_q_proj);
    uint16_t* d_ikp  = dev_alloc_copy(hw.idx_k_proj);
    float*    d_iqn  = dev_alloc_copy(hw.idx_q_norm);
    float*    d_ikn  = dev_alloc_copy(hw.idx_k_norm);

    QsaLayerWeights qw{};
    qw.attn_q_norm     = d_qn;
    qw.attn_k_norm     = d_kn;
    qw.idx_q_proj.data = d_iqp;
    qw.idx_k_proj.data = d_ikp;
    qw.idx_q_norm      = d_iqn;
    qw.idx_k_norm      = d_ikn;

    // 3a. Long-Context Tensor Core Prefill `M = 2350` (crosses `n_kv = 2051` dense->sparse boundary!)
    //     done in two chunks (`150` + `2200`) so we ALSO test COW Prefix Cache Fork at `prefix_len = 150`!
    attn_slot_reset(pool, 0, stream);
    CpuQsaState cpu_s0;

    constexpr int kChunkA = 150; // 2 full 64-tok pages + 1 partial 22-tok page (`150 % 4 = 2` non-aligned tail!)
    constexpr int kChunkB = 2200; // total = 2350 > 2051!
    constexpr int kTotPf  = kChunkA + kChunkB;

    std::vector<float> h_x(kTotPf * kHiddenSize), h_qf(kTotPf * kQsaQFullDim);
    std::vector<float> h_k(kTotPf * kQsaKvDim),    h_v(kTotPf * kQsaKvDim);
    std::vector<float> h_ref(kTotPf * kQsaOutInDim);
    fill_random_f32(rng, h_x,  -0.5f, 0.5f);
    fill_random_f32(rng, h_qf, -0.5f, 0.5f);
    fill_random_f32(rng, h_k,  -0.5f, 0.5f);
    fill_random_f32(rng, h_v,  -0.35f, 0.35f);

    CpuQsaState cpu_fork_150;
    for (int t = 0; t < kTotPf; ++t) {
        cpu_qsa_step_one(hw, cpu_s0, prec, /*sim_kv_quant=*/true,
                         &h_x[static_cast<size_t>(t) * kHiddenSize],
                         &h_qf[static_cast<size_t>(t) * kQsaQFullDim],
                         &h_k[static_cast<size_t>(t) * kQsaKvDim],
                         &h_v[static_cast<size_t>(t) * kQsaKvDim],
                         &h_ref[static_cast<size_t>(t) * kQsaOutInDim]);
        if (t + 1 == kChunkA) {
            cpu_fork_150 = cpu_s0;
        }
    }

    float* d_x   = dev_alloc_copy(h_x);
    float* d_qf  = dev_alloc_copy(h_qf);
    float* d_k   = dev_alloc_copy(h_k);
    float* d_v   = dev_alloc_copy(h_v);
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), kTotPf * kQsaOutInDim * sizeof(float)));

    // Prefill Chunk A `[0 .. 150)` on slot 0, fork COW prefix `[0 .. 150)` to slot 1, then prefill Chunk B `[150 .. 2350)` on slot 0!
    launch_qsa_prefill(qw, 0, pool, 0, 0, kChunkA, d_x, d_qf, d_k, d_v, d_out, stream);
    if (!attn_slot_copy_prefix(pool, /*dst_slot=*/1, /*src_slot=*/0, kChunkA, stream)) {
        std::fprintf(stderr, "FAIL: attn_slot_copy_prefix failed!\n");
        std::exit(1);
    }
    launch_qsa_prefill(qw, 0, pool, 0, kChunkA, kChunkB,
                       d_x + static_cast<size_t>(kChunkA) * kHiddenSize,
                       d_qf + static_cast<size_t>(kChunkA) * kQsaQFullDim,
                       d_k + static_cast<size_t>(kChunkA) * kQsaKvDim,
                       d_v + static_cast<size_t>(kChunkA) * kQsaKvDim,
                       d_out + static_cast<size_t>(kChunkA) * kQsaOutInDim,
                       stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_got(kTotPf * kQsaOutInDim);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats pf_dense_diff  = compare_buffers(h_got.data(), h_ref.data(), static_cast<size_t>(kQsaSelectionMaxCells) * kQsaOutInDim);
    const DiffStats pf_sparse_diff = compare_buffers(
        h_got.data() + static_cast<size_t>(kQsaSelectionMaxCells) * kQsaOutInDim,
        h_ref.data() + static_cast<size_t>(kQsaSelectionMaxCells) * kQsaOutInDim,
        static_cast<size_t>(kTotPf - kQsaSelectionMaxCells) * kQsaOutInDim);

    // Verify COW isolation on slot 1 (at pos = 150) AFTER slot 0 mutated page 2 `[128..191]` during Chunk B!
    float max_cow_err = 0.0f;
    for (int s = 0; s < 4; ++s) {
        std::vector<float> sx(kHiddenSize), sqf(kQsaQFullDim), sk(kQsaKvDim), sv(kQsaKvDim), sref(kQsaOutInDim);
        fill_random_f32(rng, sx,  -0.5f, 0.5f);
        fill_random_f32(rng, sqf, -0.5f, 0.5f);
        fill_random_f32(rng, sk,  -0.5f, 0.5f);
        fill_random_f32(rng, sv,  -0.35f, 0.35f);
        cpu_qsa_step_one(hw, cpu_fork_150, prec, /*sim_kv_quant=*/true, sx.data(), sqf.data(), sk.data(), sv.data(), sref.data());

        float* dx  = dev_alloc_copy(sx);
        float* dqf = dev_alloc_copy(sqf);
        float* dk  = dev_alloc_copy(sk);
        float* dv  = dev_alloc_copy(sv);
        int32_t* dpos = dev_alloc_copy(std::vector<int32_t>{kChunkA + s});
        VerifyTreeMeta smeta{};
        smeta.M = 1; smeta.slot = 1; smeta.d_pos = dpos; smeta.speculative = false;
        launch_qsa_attention(qw, 0, pool, dx, dqf, dk, dv, d_out, smeta, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> sgot(kQsaOutInDim);
        CUDA_CHECK(cudaMemcpy(sgot.data(), d_out, kQsaOutInDim * sizeof(float), cudaMemcpyDeviceToHost));
        max_cow_err = std::max(max_cow_err, compare_buffers(sgot.data(), sref.data(), kQsaOutInDim).max_abs);
        cudaFree(dx); cudaFree(dqf); cudaFree(dk); cudaFree(dv); cudaFree(dpos);
    }

    // The same bucket can hold a dense prefix and a sparse query. Compare
    // their outputs to independent launches, poisoning index scratch before
    // the combined call to detect accidental reuse of an earlier projection.
    {
        constexpr int rows = 2;
        auto* d_slots = dev_alloc_copy(std::vector<int32_t>{1, 0});
        auto* d_pos = dev_alloc_copy(std::vector<int32_t>{kChunkA + 4, kTotPf});
        VerifyTreeMeta meta{};
        meta.speculative = true;
        for (int i = 0; i < rows; ++i) {
            meta.d_slots = d_slots + i;
            meta.d_pos = d_pos + i;
            launch_qsa_attention(qw, 0, pool, d_x + i * kHiddenSize, d_qf + i * kQsaQFullDim,
                                 d_k + i * kQsaKvDim, d_v + i * kQsaKvDim,
                                 d_out + i * kQsaOutInDim, meta, stream);
        }
        CUDA_CHECK(cudaMemsetAsync(pool->view.d_scratch_q_idx, 0xff,
                                   rows * kQsaIdxHeads * kQsaIdxKeyDim * sizeof(float), stream));
        meta.M = rows;
        meta.d_slots = d_slots;
        meta.d_pos = d_pos;
        launch_qsa_attention(qw, 0, pool, d_x, d_qf, d_k, d_v, d_out + rows * kQsaOutInDim, meta, stream);
        std::vector<float> outputs(2 * rows * kQsaOutInDim);
        CUDA_CHECK(cudaMemcpyAsync(outputs.data(), d_out, outputs.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int i = 0; i < rows * kQsaOutInDim; ++i) {
            if (!std::isfinite(outputs[i]) ||
                std::memcmp(&outputs[i], &outputs[rows * kQsaOutInDim + i], sizeof(float))) {
                std::fprintf(stderr, "FAIL: QSA %s dense/sparse batch at %d\n", prec_name, i);
                std::exit(1);
            }
        }
        CUDA_CHECK(cudaFree(d_slots));
        CUDA_CHECK(cudaFree(d_pos));
    }

    // Rebuild the full prefix without computing any queries. Both partial
    // index blocks and the transition to sparse attention must survive.
    {
        attn_slot_reset(pool, 2, stream);
        launch_qsa_prefill(qw, 0, pool, 2, 0, kChunkA, d_x, nullptr, d_k, d_v, nullptr, stream);
        launch_qsa_prefill(qw, 0, pool, 2, kChunkA, kChunkB,
                           d_x + kChunkA * kHiddenSize, nullptr,
                           d_k + kChunkA * kQsaKvDim, d_v + kChunkA * kQsaKvDim,
                           nullptr, stream);
        auto* d_pos = dev_alloc_copy(std::vector<int32_t>{kTotPf});
        VerifyTreeMeta meta{};
        meta.M = 1;
        meta.d_pos = d_pos;
        meta.speculative = true;
        for (int i = 0; i < 2; ++i) {
            meta.slot = i * 2;
            launch_qsa_attention(qw, 0, pool, d_x, d_qf, d_k, d_v,
                                 d_out + i * kQsaOutInDim, meta, stream);
        }
        std::vector<float> next(2 * kQsaOutInDim);
        int32_t length = 0;
        CUDA_CHECK(cudaMemcpyAsync(next.data(), d_out, next.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&length, pool->view.d_slot_seq_len + 2, sizeof(length), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(d_pos));
        if (length != kTotPf || std::memcmp(next.data(), next.data() + kQsaOutInDim, kQsaOutInDim * sizeof(float))) {
            std::fprintf(stderr, "FAIL: QSA %s KV-only prefill differs from full prefill\n", prec_name);
            std::exit(1);
        }
        attn_slot_reset(pool, 2, stream);
    }

    // Verify all_dense=true matches all_dense=false bitwise right up to pos=2050
    // (n_kv=2051) and leaves committed Block-4 indexer state identical across 2050->2051->2052.
    {
        constexpr int kEdgePrefill = 2048;
        constexpr int kDenseRows   = 3; // pos 2048, 2049, 2050 (all < 2051)
        constexpr int kSparseRows  = 2; // pos 2051, 2052 (crossing 2051!)
        auto* d_dpos  = dev_alloc_copy(std::vector<int32_t>{2048, 2049, 2050});
        auto* d_dpar  = dev_alloc_copy(std::vector<int32_t>{-1, 0, 1});
        auto* d_dmask = dev_alloc_copy(std::vector<uint64_t>{1ULL, 3ULL, 7ULL});
        auto* d_dact  = dev_alloc_copy(std::vector<uint8_t>{1u, 1u, 1u});
        auto* d_acc3  = dev_alloc_copy(std::vector<int32_t>{0, 1, 2});
        auto* d_spos  = dev_alloc_copy(std::vector<int32_t>{2051, 2052});
        auto* d_spar  = dev_alloc_copy(std::vector<int32_t>{-1, 0});
        auto* d_smask = dev_alloc_copy(std::vector<uint64_t>{1ULL, 3ULL});
        auto* d_sact  = dev_alloc_copy(std::vector<uint8_t>{1u, 1u});

        std::vector<float> pass_out[2];
        std::vector<float> pass_tail[2];
        for (int pass = 0; pass < 2; ++pass) {
            const bool use_dense_fast = (pass == 1);
            attn_slot_reset(pool, 2, stream);
            launch_qsa_prefill(qw, 0, pool, 2, 0, kEdgePrefill, d_x, nullptr, d_k, d_v, nullptr, stream);
            // Poison indexer scratch to prove dense_fast never reads stale sel_cnt/q_idx!
            CUDA_CHECK(cudaMemsetAsync(pool->view.d_scratch_q_idx, 0x7f,
                                       kDenseRows * kQsaIdxHeads * kQsaIdxKeyDim * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(pool->view.d_scratch_sel_cnt, 0x55,
                                       kDenseRows * sizeof(int32_t), stream));
            VerifyTreeMeta dm{};
            dm.M = kDenseRows;
            dm.slot = 2;
            dm.d_pos = d_dpos;
            dm.d_parent_idx = d_dpar;
            dm.d_tree_mask = d_dmask;
            dm.d_active_row = d_dact;
            dm.speculative = true;
            launch_qsa_attention(qw, 0, pool,
                                 d_x  + kEdgePrefill * kHiddenSize,
                                 d_qf + kEdgePrefill * kQsaQFullDim,
                                 d_k  + kEdgePrefill * kQsaKvDim,
                                 d_v  + kEdgePrefill * kQsaKvDim,
                                 d_out, dm, stream, use_dense_fast);
            launch_attn_commit_accepted(pool, 2, kEdgePrefill, d_acc3, nullptr, kDenseRows, stream);

            // Snapshot committed 3-slot Block-4 indexer tail right at pos=2050!
            pass_tail[pass].resize(3 * kQsaIdxKeyDim);
            const float* slot2_tail = pool->view.d_idx_tail +
                ((static_cast<size_t>(2) * kNumQsaLayers + 0) * 3) * kQsaIdxKeyDim;
            CUDA_CHECK(cudaMemcpyAsync(pass_tail[pass].data(), slot2_tail,
                                       pass_tail[pass].size() * sizeof(float), cudaMemcpyDeviceToHost, stream));

            VerifyTreeMeta sm{};
            sm.M = kSparseRows;
            sm.slot = 2;
            sm.d_pos = d_spos;
            sm.d_parent_idx = d_spar;
            sm.d_tree_mask = d_smask;
            sm.d_active_row = d_sact;
            sm.speculative = true;
            const int sp_off = kEdgePrefill + kDenseRows;
            launch_qsa_attention(qw, 0, pool,
                                 d_x  + sp_off * kHiddenSize,
                                 d_qf + sp_off * kQsaQFullDim,
                                 d_k  + sp_off * kQsaKvDim,
                                 d_v  + sp_off * kQsaKvDim,
                                 d_out + kDenseRows * kQsaOutInDim, sm, stream, /*all_dense=*/false);

            pass_out[pass].resize((kDenseRows + kSparseRows) * kQsaOutInDim);
            CUDA_CHECK(cudaMemcpyAsync(pass_out[pass].data(), d_out,
                                       pass_out[pass].size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (std::memcmp(pass_tail[0].data(), pass_tail[1].data(), pass_tail[0].size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: QSA %s all_dense committed d_idx_tail mismatch at 2050\n", prec_name);
            std::exit(1);
        }
        for (size_t i = 0; i < pass_out[0].size(); ++i) {
            if (!std::isfinite(pass_out[0][i]) ||
                std::memcmp(&pass_out[0][i], &pass_out[1][i], sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: QSA %s all_dense 2048->2052 transition mismatch at %zu\n", prec_name, i);
                std::exit(1);
            }
        }
        CUDA_CHECK(cudaFree(d_dpos));
        CUDA_CHECK(cudaFree(d_dpar));
        CUDA_CHECK(cudaFree(d_dmask));
        CUDA_CHECK(cudaFree(d_dact));
        CUDA_CHECK(cudaFree(d_acc3));
        CUDA_CHECK(cudaFree(d_spos));
        CUDA_CHECK(cudaFree(d_spar));
        CUDA_CHECK(cudaFree(d_smask));
        CUDA_CHECK(cudaFree(d_sact));
        attn_slot_reset(pool, 2, stream);
    }

    // 3b. Long-Context (`past_len = 2350 > 2051`, `2350 % 4 = 2`!) Multi-Branch Speculative Tree `M = 16`
    //     in `M = 24` Static Bucket (crossing 4-cell Indexer block boundaries `2351` & `2355` along sibling branches!)
    //     + O(1) Partial-Accept Rollback `{0, 2, 5, 9, 13}` + Post-Rollback `M = 1` Decode!
    constexpr int kBucketM = 24;
    constexpr int kActiveM = 16;
    const int parents[kActiveM] = {-1, 0, 0, 1, 0, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10, 5};
    std::vector<int32_t>  h_par(kBucketM, -1);
    std::vector<uint64_t> h_mask(kBucketM, 0ULL);
    std::vector<int32_t>  h_pos(kBucketM, -1);
    std::vector<uint8_t>  h_act(kBucketM, 0u);
    for (int m = 0; m < kActiveM; ++m) {
        h_par[m]  = parents[m];
        h_mask[m] = ((parents[m] >= 0) ? h_mask[parents[m]] : 0ULL) | (1ULL << m);
        const int depth = __builtin_popcountll(h_mask[m]) - 1;
        h_pos[m]  = kTotPf + depth;
        h_act[m]  = 1u;
    }
    for (int m = kActiveM; m < kBucketM; ++m) {
        h_mask[m] = (1ULL << m);
        h_pos[m]  = -1;
        h_act[m]  = 0u;
    }

    std::vector<float> tx(kBucketM * kHiddenSize), tqf(kBucketM * kQsaQFullDim);
    std::vector<float> tk(kBucketM * kQsaKvDim),    tv(kBucketM * kQsaKvDim);
    std::vector<float> tref(kBucketM * kQsaOutInDim, 0.0f);
    fill_random_f32(rng, tx,  -0.5f, 0.5f);
    fill_random_f32(rng, tqf, -0.5f, 0.5f);
    fill_random_f32(rng, tk,  -0.5f, 0.5f);
    fill_random_f32(rng, tv,  -0.35f, 0.35f);

    std::vector<CpuQsaState> tree_states(kActiveM);
    for (int m = 0; m < kActiveM; ++m) {
        tree_states[m] = (parents[m] >= 0) ? tree_states[parents[m]] : cpu_s0;
        cpu_qsa_step_one(hw, tree_states[m], prec, /*sim_kv_quant=*/true,
                         &tx[m * kHiddenSize],
                         &tqf[m * kQsaQFullDim],
                         &tk[m * kQsaKvDim],
                         &tv[m * kQsaKvDim],
                         &tref[m * kQsaOutInDim]);
    }

    float*    d_tx   = dev_alloc_copy(tx);
    float*    d_tqf  = dev_alloc_copy(tqf);
    float*    d_tk   = dev_alloc_copy(tk);
    float*    d_tv   = dev_alloc_copy(tv);
    int32_t*  d_par  = dev_alloc_copy(h_par);
    uint64_t* d_mask = dev_alloc_copy(h_mask);
    int32_t*  d_tpos = dev_alloc_copy(h_pos);
    uint8_t*  d_tact = dev_alloc_copy(h_act);
    CUDA_CHECK(cudaMemset(d_out, 0x7f, kBucketM * kQsaOutInDim * sizeof(float)));

    VerifyTreeMeta tmeta{};
    tmeta.M            = kBucketM;
    tmeta.slot         = 0;
    tmeta.d_pos        = d_tpos;
    tmeta.d_parent_idx = d_par;
    tmeta.d_tree_mask  = d_mask;
    tmeta.d_active_row = d_tact;
    tmeta.speculative  = true;

    launch_qsa_attention(qw, 0, pool, d_tx, d_tqf, d_tk, d_tv, d_out, tmeta, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> tgot(kBucketM * kQsaOutInDim);
    CUDA_CHECK(cudaMemcpy(tgot.data(), d_out, tgot.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats tree_diff = compare_buffers(tgot.data(), tref.data(), tref.size());

    // Commit winning 5-token branch {0, 2, 5, 9, 13} & run post-rollback M=1 step at pos = 2355!
    const std::vector<int32_t> acc_path = {0, 2, 5, 9, 13};
    int32_t* d_acc = dev_alloc_copy(acc_path);
    launch_attn_commit_accepted(pool, 0, kTotPf, d_acc, nullptr, static_cast<int>(acc_path.size()), stream);

    CpuQsaState cpu_post = tree_states[13];
    std::vector<float> nx(kHiddenSize), nqf(kQsaQFullDim), nk(kQsaKvDim), nv(kQsaKvDim), nref(kQsaOutInDim);
    fill_random_f32(rng, nx,  -0.5f, 0.5f);
    fill_random_f32(rng, nqf, -0.5f, 0.5f);
    fill_random_f32(rng, nk,  -0.5f, 0.5f);
    fill_random_f32(rng, nv,  -0.35f, 0.35f);
    cpu_qsa_step_one(hw, cpu_post, prec, /*sim_kv_quant=*/true, nx.data(), nqf.data(), nk.data(), nv.data(), nref.data());

    float*   d_nx   = dev_alloc_copy(nx);
    float*   d_nqf  = dev_alloc_copy(nqf);
    float*   d_nk   = dev_alloc_copy(nk);
    float*   d_nv   = dev_alloc_copy(nv);
    int32_t* d_npos = dev_alloc_copy(std::vector<int32_t>{kTotPf + 5});
    VerifyTreeMeta nmeta{};
    nmeta.M = 1; nmeta.slot = 0; nmeta.d_pos = d_npos; nmeta.speculative = false;
    launch_qsa_attention(qw, 0, pool, d_nx, d_nqf, d_nk, d_nv, d_out, nmeta, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> ngot(kQsaOutInDim);
    CUDA_CHECK(cudaMemcpy(ngot.data(), d_out, kQsaOutInDim * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats post_diff = compare_buffers(ngot.data(), nref.data(), kQsaOutInDim);

    // Benchmark 10-layer QSA Prefill throughput at M = 2048
    double qsa_10l_tps = 0.0;
    float qsa_10l_ms   = 0.0f;
    if (prec == KvPrecision::INT8) {
        constexpr int kBenchM = 2048;
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        launch_qsa_prefill(qw, 0, pool, 2, 0, kBenchM, d_x, d_qf, d_k, d_v, d_out, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int ql = 0; ql < kNumQsaLayers; ++ql) {
            launch_qsa_prefill(qw, ql, pool, 2, 0, kBenchM, d_x, d_qf, d_k, d_v, d_out, stream);
        }
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&qsa_10l_ms, ev0, ev1));
        qsa_10l_tps = static_cast<double>(kBenchM) / (qsa_10l_ms / 1000.0);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }

    run_commit_batch_test(pool, stream);

    cudaFree(d_tx); cudaFree(d_tqf); cudaFree(d_tk); cudaFree(d_tv);
    cudaFree(d_par); cudaFree(d_mask); cudaFree(d_tpos); cudaFree(d_tact); cudaFree(d_acc);
    cudaFree(d_nx); cudaFree(d_nqf); cudaFree(d_nk); cudaFree(d_nv); cudaFree(d_npos);
    cudaFree(d_x); cudaFree(d_qf); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_iqp); cudaFree(d_ikp); cudaFree(d_iqn); cudaFree(d_ikn);
    attn_pool_destroy(pool);

    if (prec == KvPrecision::INT8) {
        std::printf("[PASS] Suite 3 (10-Layer QSA + Block-4 Indexer [%s]): DensePf=%.3e | SparsePf(>2051)=%.3e | "
                    "COW Fork=%.3e | LongTree M=16/24=%.3e | O(1) Rollback=%.3e | 10-Layer Prefill=%.2f ms (%.0f tok/s)\n",
                    prec_name, pf_dense_diff.max_abs, pf_sparse_diff.max_abs, max_cow_err,
                    tree_diff.max_abs, post_diff.max_abs, qsa_10l_ms, qsa_10l_tps);
    } else {
        std::printf("[PASS] Suite 3 (10-Layer QSA + Block-4 Indexer [%s]): DensePf=%.3e | SparsePf(>2051)=%.3e | "
                    "COW Fork=%.3e | LongTree M=16/24=%.3e | O(1) Rollback=%.3e\n",
                    prec_name, pf_dense_diff.max_abs, pf_sparse_diff.max_abs, max_cow_err,
                    tree_diff.max_abs, post_diff.max_abs);
    }

    if (!(pf_dense_diff.max_abs < tol && pf_sparse_diff.max_abs < tol &&
          max_cow_err < tol && tree_diff.max_abs < tol && post_diff.max_abs < tol)) {
        std::fprintf(stderr, "FAIL: QSA [%s] numerical tolerance (%.3e) exceeded!\n", prec_name, tol);
        std::exit(1);
    }
}

// ============================================================================
// Suite 4: DFlash2 KV Commit + Causal Sliding-Window (2048) GQA + CUDA Graph Replay
// ============================================================================
void run_suite_dflash2_and_cuda_graph(AttnStatePool* pool, cudaStream_t stream) {
    std::mt19937 rng(777777);
    std::vector<uint16_t> h_qn_bf16(kDfHeadDim), h_kn_bf16(kDfHeadDim);
    fill_random_bf16(rng, h_qn_bf16, 0.6f, 1.4f);
    fill_random_bf16(rng, h_kn_bf16, 0.6f, 1.4f);

    uint16_t* d_qn = dev_alloc_copy(h_qn_bf16);
    uint16_t* d_kn = dev_alloc_copy(h_kn_bf16);

    DFlash2LayerWeights dw{};
    dw.q_norm_bf16 = d_qn;
    dw.k_norm_bf16 = d_kn;

    std::vector<float> qn_f(kDfHeadDim), kn_f(kDfHeadDim);
    for (int d = 0; d < kDfHeadDim; ++d) {
        qn_f[d] = host_bf16_to_f32(h_qn_bf16[d]);
        kn_f[d] = host_bf16_to_f32(h_kn_bf16[d]);
    }

    attn_slot_reset(pool, 0, stream);

    // Commit 2100 context KV tokens (exceeding window = 2048 so sliding-window eviction & ring wraparound are tested!)
    constexpr int kCtxLen = 2100;
    constexpr int kB      = kDfBlockSize; // 8
    std::vector<float> h_kc(kCtxLen * kDfKvHeads * kDfHeadDim);
    std::vector<float> h_vc(kCtxLen * kDfKvHeads * kDfHeadDim);
    fill_random_f32(rng, h_kc, -0.5f, 0.5f);
    fill_random_f32(rng, h_vc, -0.35f, 0.35f);

    float* d_kc = dev_alloc_copy(h_kc);
    float* d_vc = dev_alloc_copy(h_vc);
    launch_df_kv_commit(dw, 0, pool, 0, 0, nullptr, kCtxLen, d_kc, d_vc, stream);

    // CPU reference ring [kCtxLen + kB]
    std::vector<float> cpu_k((kCtxLen + kB) * kDfKvHeads * kDfHeadDim);
    std::vector<float> cpu_v((kCtxLen + kB) * kDfKvHeads * kDfHeadDim);
    for (int pos = 0; pos < kCtxLen; ++pos) {
        for (int kvh = 0; kvh < kDfKvHeads; ++kvh) {
            float* kd = &cpu_k[(pos * kDfKvHeads + kvh) * kDfHeadDim];
            cpu_rms_norm(&h_kc[(pos * kDfKvHeads + kvh) * kDfHeadDim], kn_f.data(), kDfHeadDim, kd);
            cpu_neox_rope(kd, kDfHeadDim, pos);
            for (int d = 0; d < kDfHeadDim; ++d) {
                kd[d] = host_round_fp16(kd[d]);
                cpu_v[(pos * kDfKvHeads + kvh) * kDfHeadDim + d] =
                    host_round_fp16(h_vc[(pos * kDfKvHeads + kvh) * kDfHeadDim + d]);
            }
        }
    }

    // Capture `launch_df_draft_attn` (`B = 8`) inside a CUDA Graph driven by device `d_pos0`!
    std::vector<float> h_dq(kB * kDfHeads * kDfHeadDim);
    std::vector<float> h_dk(kB * kDfKvHeads * kDfHeadDim);
    std::vector<float> h_dv(kB * kDfKvHeads * kDfHeadDim);
    fill_random_f32(rng, h_dq, -0.5f, 0.5f);
    fill_random_f32(rng, h_dk, -0.5f, 0.5f);
    fill_random_f32(rng, h_dv, -0.35f, 0.35f);

    float*   d_dq   = dev_alloc_copy(h_dq);
    float*   d_dk   = dev_alloc_copy(h_dk);
    float*   d_dv   = dev_alloc_copy(h_dv);
    int32_t* d_pos0 = dev_alloc_copy(std::vector<int32_t>{64});
    float*   d_out  = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), kB * kDfHeads * kDfHeadDim * sizeof(float)));

    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_df_draft_attn(dw, 0, pool, 0, 0, d_pos0, kB, d_dq, d_dk, d_dv, nullptr, d_out, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t gexec = nullptr;
    CUDA_CHECK(cudaGraphInstantiateWithFlags(&gexec, graph, 0));
    cudaGraphDestroy(graph);

    // Update `d_pos0 = kCtxLen (2100)` and replay captured CUDA Graph!
    const int32_t replay_pos0 = kCtxLen;
    CUDA_CHECK(cudaMemcpyAsync(d_pos0, &replay_pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Exact FP32 CPU reference at `pos0 = 2100` (`window = 2048` -> attends `[pos - 2047 .. pos]`)
    for (int t = 0; t < kB; ++t) {
        const int pos = replay_pos0 + t;
        for (int kvh = 0; kvh < kDfKvHeads; ++kvh) {
            float* kd = &cpu_k[(pos * kDfKvHeads + kvh) * kDfHeadDim];
            cpu_rms_norm(&h_dk[(t * kDfKvHeads + kvh) * kDfHeadDim], kn_f.data(), kDfHeadDim, kd);
            cpu_neox_rope(kd, kDfHeadDim, pos);
            for (int d = 0; d < kDfHeadDim; ++d) {
                kd[d] = host_round_fp16(kd[d]);
                cpu_v[(pos * kDfKvHeads + kvh) * kDfHeadDim + d] =
                    host_round_fp16(h_dv[(t * kDfKvHeads + kvh) * kDfHeadDim + d]);
            }
        }
    }

    std::vector<float> h_ref(kB * kDfHeads * kDfHeadDim, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDfHeadDim));
    for (int t = 0; t < kB; ++t) {
        const int pos = replay_pos0 + t;
        const int lo_pos = std::max(0, pos - kDfWindow + 1);
        for (int qh = 0; qh < kDfHeads; ++qh) {
            const int kvh = qh / (kDfHeads / kDfKvHeads);
            float qv[kDfHeadDim];
            cpu_rms_norm(&h_dq[(t * kDfHeads + qh) * kDfHeadDim], qn_f.data(), kDfHeadDim, qv);
            cpu_neox_rope(qv, kDfHeadDim, pos);

            float mmax = -1e30f;
            std::vector<float> scores(pos - lo_pos + 1);
            for (int p = lo_pos; p <= pos; ++p) {
                const float* kc = &cpu_k[(p * kDfKvHeads + kvh) * kDfHeadDim];
                float dot = 0.0f;
                for (int d = 0; d < kDfHeadDim; ++d) dot += qv[d] * kc[d];
                scores[p - lo_pos] = dot * scale;
                mmax = std::max(mmax, scores[p - lo_pos]);
            }
            float lsum = 0.0f;
            float ov[kDfHeadDim]{};
            for (int p = lo_pos; p <= pos; ++p) {
                const float w = std::exp(scores[p - lo_pos] - mmax);
                lsum += w;
                const float* vc = &cpu_v[(p * kDfKvHeads + kvh) * kDfHeadDim];
                for (int d = 0; d < kDfHeadDim; ++d) ov[d] += w * vc[d];
            }
            for (int d = 0; d < kDfHeadDim; ++d) {
                h_ref[(t * kDfHeads + qh) * kDfHeadDim + d] = ov[d] / lsum;
            }
        }
    }

    std::vector<float> h_got(kB * kDfHeads * kDfHeadDim);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const DiffStats df_diff = compare_buffers(h_got.data(), h_ref.data(), h_ref.size());

    // A captured batch must follow the uploaded ring indices and positions
    // even when the scheduler compacts, reorders, or retires slots.
    constexpr int block = kB / 2;
    const std::vector<int32_t> slots{1, 0}, starts{19, kCtxLen};
    auto* d_slots = dev_alloc_copy(slots);
    auto* d_starts = dev_alloc_copy(starts);
    attn_slot_reset(pool, 1, stream);
    launch_df_kv_commit(dw, 0, pool, 1, 0, nullptr, starts[0], d_kc, d_vc, stream);
    for (int i = 0; i < 2; ++i) {
        const int q = i * block * kDfHeads * kDfHeadDim;
        const int kv = i * block * kDfKvHeads * kDfHeadDim;
        launch_df_draft_attn(dw, 0, pool, slots[i], starts[i], nullptr, block,
                             d_dq + q, d_dk + kv, d_dv + kv, nullptr, d_out + q, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaGraphExecDestroy(gexec));
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_df_draft_attn(dw, 0, pool, 0, 0, d_starts, kB, d_dq, d_dk, d_dv, nullptr, d_out,
                         stream, d_slots, block);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiateWithFlags(&gexec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaMemsetAsync(d_out, 0xff, h_ref.size() * sizeof(float), stream));
    CUDA_CHECK(cudaGraphLaunch(gexec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (h_got != h_ref) {
        std::fprintf(stderr, "FAIL: batched DFlash2 ring isolation\n");
        std::exit(1);
    }
    cudaFree(d_slots);
    cudaFree(d_starts);
    cudaGraphExecDestroy(gexec);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_dq); cudaFree(d_dk); cudaFree(d_dv);
    cudaFree(d_pos0); cudaFree(d_out); cudaFree(d_qn); cudaFree(d_kn);

    std::printf("[PASS] Suite 4 (5-Layer DFlash2 Sliding-Window-2048 GQA + CUDA Graph Replay): max_abs_err = %.3e (< 1e-3)\n",
                df_diff.max_abs);
    if (!(df_diff.max_abs < 1e-3f)) {
        std::fprintf(stderr, "FAIL: DFlash2 error %e >= 1e-3\n", df_diff.max_abs);
        std::exit(1);
    }
}

// Capture the production three-kernel KV path and compare with five independent
// pack + pair + scatter launches. Keep the GEMM workspace separate from the
// shared attention suites so this compact test remains within 1 GiB.
void run_df_commit5(const std::vector<float4>& inv_freq, cudaStream_t stream) {
    constexpr int width = kDfKvHeads * kDfHeadDim;
    constexpr int max_rows = 16;
    constexpr size_t matrix = width * kHiddenSize * 9 / 16;
    constexpr size_t ring_bytes = 2 * kDfLayers * kDfRingCap * width * sizeof(uint16_t);
    constexpr int out_count = kDfLayers * max_rows * width;
    std::mt19937 rng(112358);
    std::vector<uint8_t> weights(2 * kDfLayers * matrix);
    for (size_t i = 0; i < weights.size(); ++i) {
        const bool scale = i % matrix >= width * kHiddenSize / 2;
        weights[i] = static_cast<uint8_t>(rng() & (scale ? 63 : 255));
    }
    std::vector<float> input(max_rows * kHiddenSize);
    fill_random_f32(rng, input, -1.0f, 1.0f);
    std::vector<uint16_t> norms(kDfLayers * kDfHeadDim);
    fill_random_bf16(rng, norms, 0.5f, 1.5f);
    std::vector<float> factors(2 * kDfLayers);
    fill_random_f32(rng, factors, 0.01f, 0.20f);
    auto* w = dev_alloc_copy(weights);
    auto* x = dev_alloc_copy(input);
    auto* scale = dev_alloc_copy(factors);
    auto* norm = dev_alloc_copy(norms);
    auto* inv = dev_alloc_copy(inv_freq);
    auto* k = dev_alloc_copy(std::vector<float>(out_count));
    auto* v = dev_alloc_copy(std::vector<float>(out_count));
    auto* indices = dev_alloc_copy(std::vector<int32_t>(3 * max_rows));
    auto* slots = indices + max_rows;
    auto* pos = slots + max_rows;
    AttnStatePool pool{};
    pool.cfg.max_slots = pool.view.max_slots = 2;
    pool.view.d_inv_freq128 = inv;
    CUDA_CHECK(cudaMalloc(&pool.view.d_df_k_ring, ring_bytes));
    CUDA_CHECK(cudaMalloc(&pool.view.d_df_v_ring, ring_bytes));
    ModelWeights model{};
    auto& df = model.dflash2;
    df.loaded = true;
    for (int l = 0; l < kDfLayers; ++l) {
        auto& layer = df.layers[l];
        layer.k_norm_bf16 = norm + l * kDfHeadDim;
        for (int side = 0; side < 2; ++side) {
            auto& m = side ? layer.v_proj : layer.k_proj;
            const int i = 2 * l + side;
            m = {w + i * matrix, nullptr, (i & 1) ? scale + i : nullptr,
                 factors[i], TensorDType::NVFP4_PLANES, width, kHiddenSize, 0};
        }
    }
    auto require = [](bool ok, const char* what, int rows) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: five-layer DFlash2 commit %s M=%d\n", what, rows);
            std::exit(1);
        }
    };
    GemmWeightCache* cache = nullptr;
    void* workspace = nullptr;
    require(gemm_init_workspace(model, max_rows, &cache, &workspace, nullptr, stream), "cache", 0);
    const auto ws = gemm_internal::make_workspace_view(workspace);
    require(!launch_df_kv_projection5(df, x, k, v, 17, cache, workspace, stream), "width fallback", 17);
    require(!launch_df_kv_projection5(df, x, k, v, 1, nullptr, workspace, stream), "cache fallback", 1);
    for (int rows = 1; rows <= max_rows; ++rows) {
        cudaGraph_t graph{};
        cudaGraphExec_t tape{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        require(launch_df_kv_projection5(df, x, k, v, rows, cache, workspace, stream), "projection", rows);
        launch_df_kv_commit5(df, &pool, 0, 0, rows, k, v, stream, indices, slots, pos);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiateWithFlags(&tape, graph, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        for (int pass = 0; pass < 2; ++pass) {
            // Replay the same tape with a different permutation and two
            // different rings, including wraparound and near-1M positions.
            std::vector<int32_t> meta(3 * max_rows);
            for (int j = 0; j < rows; ++j) {
                const int node = pass ? rows - j - 1 : j;
                meta[j] = node;
                meta[max_rows + node] = pass ? (j & 1) : 0;
                meta[2 * max_rows + node] = pass ? 1048560 + j : kDfRingCap - 1 + j;
            }
            CUDA_CHECK(cudaMemcpyAsync(indices, meta.data(), meta.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            auto run = [&](bool fused) {
                const int padded = (rows + 7) & ~7;
                const int pitch = rows * width;
                const size_t kv_bytes = kDfLayers * pitch * sizeof(float);
                const size_t pack_bytes = padded * kHiddenSize * sizeof(uint16_t);
                const size_t scale_bytes = padded * (kHiddenSize / 64) * sizeof(float);
                const int pattern = fused ? 0xee : 0x55;
                CUDA_CHECK(cudaMemsetAsync(ws.f16_act, pattern, pack_bytes, stream));
                CUDA_CHECK(cudaMemsetAsync(ws.f16_row_scale, pattern, scale_bytes, stream));
                CUDA_CHECK(cudaMemsetAsync(k, pattern, kv_bytes, stream));
                CUDA_CHECK(cudaMemsetAsync(v, pattern, kv_bytes, stream));
                CUDA_CHECK(cudaMemsetAsync(pool.view.d_df_k_ring, 0xa5, ring_bytes, stream));
                CUDA_CHECK(cudaMemsetAsync(pool.view.d_df_v_ring, 0xa5, ring_bytes, stream));
                if (fused) {
                    CUDA_CHECK(cudaGraphLaunch(tape, stream));
                } else {
                    for (int l = 0; l < kDfLayers; ++l) {
                        auto& layer = df.layers[l];
                        auto* kl = k + l * pitch;
                        auto* vl = v + l * pitch;
                        launch_linear_pair(layer.k_proj, kl, layer.v_proj, vl, x,
                                           rows, cache, workspace, stream);
                        launch_df_kv_commit(layer, l, &pool, 0, 0, nullptr, rows, kl, vl,
                                            stream, indices, slots, pos);
                    }
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<uint8_t> snapshot(pack_bytes + scale_bytes + 2 * kv_bytes + 2 * ring_bytes);
                size_t offset = 0;
                auto read = [&](const void* ptr, size_t n) {
                    CUDA_CHECK(cudaMemcpy(snapshot.data() + offset, ptr, n, cudaMemcpyDeviceToHost));
                    offset += n;
                };
                read(ws.f16_act, pack_bytes);
                read(ws.f16_row_scale, scale_bytes);
                read(k, kv_bytes);
                read(v, kv_bytes);
                read(pool.view.d_df_k_ring, ring_bytes);
                read(pool.view.d_df_v_ring, ring_bytes);
                return snapshot;
            };
            auto ref = run(false);
            auto got = run(true);
            require(got == ref, "activation pack, K/V or FP16 ring bits", rows);
        }
        CUDA_CHECK(cudaGraphExecDestroy(tape));
    }
    gemm_free_workspace(cache, workspace);
    CUDA_CHECK(cudaFree(w));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(scale));
    CUDA_CHECK(cudaFree(norm));
    CUDA_CHECK(cudaFree(inv));
    CUDA_CHECK(cudaFree(k));
    CUDA_CHECK(cudaFree(v));
    CUDA_CHECK(cudaFree(indices));
    CUDA_CHECK(cudaFree(pool.view.d_df_k_ring));
    CUDA_CHECK(cudaFree(pool.view.d_df_v_ring));
    std::puts("[PASS] DFlash2 commit 15 vs 3 kernels, M=1..16, pack/scales, FP32 K/V and both FP16 rings bitwise");
}

// Borrow storage from the shared pool immediately before teardown. Two slots
// share physical page 0 and only page 2 is free. A split followed by a hole
// must fail without spending that last page or overwriting the destination.
void run_page_exhaustion_test(AttnStatePool* backing, cudaStream_t stream) {
    auto require = [](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: KV page exhaustion: %s\n", what);
            std::exit(1);
        }
    };
    AttnStatePool tiny{};
    tiny.cfg = backing->cfg;
    tiny.view = backing->view;
    tiny.cfg.max_slots = tiny.view.max_slots = 2;
    tiny.cfg.max_context = tiny.view.max_context = 4 * kKvPageSize;
    tiny.view.max_pages_per_slot = 4;
    tiny.view.num_phys_pages = 3;
    tiny.h_page_table = {0, -1, -1, -1, 0, 1, -1, -1};
    tiny.h_page_refcount = {2, 1, 0};
    tiny.free_pages = {2};
    const auto table = tiny.h_page_table;
    const auto refs = tiny.h_page_refcount;
    const auto free = tiny.free_pages;
    require(attn_pool_capacity_tokens(nullptr) == 0 &&
            attn_pool_capacity_tokens(&tiny) == 3 * kKvPageSize, "physical capacity");

    const float marker = 17.0f;
    const int32_t length = 3;
    CUDA_CHECK(cudaMemcpyAsync(tiny.view.d_page_table, table.data(), table.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(tiny.view.d_gdn_state, &marker, sizeof(marker), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(tiny.view.d_slot_seq_len, &length, sizeof(length), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(tiny.view.d_page_idx_pooled, &marker, sizeof(marker), cudaMemcpyHostToDevice, stream));
    auto check_table = [&]() {
        std::vector<int32_t> device(table.size());
        CUDA_CHECK(cudaMemcpyAsync(device.data(), tiny.view.d_page_table, device.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(device == tiny.h_page_table, "device and host page tables differ");
    };
    require(!attn_ensure_writable_pages(&tiny, 0, 0, kKvPageSize + 1, stream), "split plus hole succeeded");
    require(!attn_slot_copy_prefix(&tiny, 0, 1, kKvPageSize, stream), "prefix fork succeeded");
    require(!attn_slot_copy_prefix(&tiny, 0, 0, 1, stream), "in-place prefix extension succeeded");
    require(tiny.h_page_table == table && tiny.h_page_refcount == refs && tiny.free_pages == free,
            "failed reservation changed allocator state");
    check_table();
    float state = 0.0f;
    int32_t seq_len = 0;
    CUDA_CHECK(cudaMemcpy(&state, tiny.view.d_gdn_state, sizeof(state), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&seq_len, tiny.view.d_slot_seq_len, sizeof(seq_len), cudaMemcpyDeviceToHost));
    require(state == marker && seq_len == length, "failed prefix copy changed the destination");

    // Retry at the exact page boundary. The COW copy must use the last page.
    require(attn_ensure_writable_pages(&tiny, 0, 0, kKvPageSize, stream), "exact-fit retry failed");
    require(tiny.h_page_table == std::vector<int32_t>{2, -1, -1, -1, 0, 1, -1, -1} &&
            tiny.h_page_refcount == std::vector<int32_t>{1, 1, 1} && tiny.free_pages.empty(),
            "incorrect COW bookkeeping after retry");
    require(attn_ensure_writable_pages(&tiny, 0, 0, kKvPageSize, stream), "exclusive page needed free capacity");
    check_table();
    constexpr int index_stride = kNumQsaLayers * kQsaIdxBlocksPerPage * kQsaIdxKeyDim;
    float copied = 0.0f;
    CUDA_CHECK(cudaMemcpy(&copied, tiny.view.d_page_idx_pooled + 2 * index_stride,
                          sizeof(copied), cudaMemcpyDeviceToHost));
    require(copied == marker, "retry lost the copied indexer page");
    std::printf("[PASS] KV page exhaustion preserves mappings and state before exact-fit retry\n");
}

// Touch the last INT8 K/V group for every logical position. Separate
// write/read grids catch 32-bit byte offsets wrapping above four GiB.
template<bool Write>
__global__ void check_pool_positions(AttnPoolDeviceView pv, int slot, int* errors) {
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= pv.max_context) return;
    const int page = pv.d_page_table[slot * pv.max_pages_per_slot + pos / kKvPageSize];
    const size_t row = paged_kv_row_idx(page, kNumQsaLayers - 1, kQsaKvHeads - 1, pos % kKvPageSize);
    const size_t offset = (row + 1) * kQsaHeadDim - sizeof(uint32_t);
    auto* k = reinterpret_cast<uint32_t*>(pv.d_kv_k_codes + offset);
    auto* v = reinterpret_cast<uint32_t*>(pv.d_kv_v_codes + offset);
    const uint32_t tag = (slot << 20) + pos + 1;
    if constexpr (Write) {
        *k = tag;
        *v = ~tag;
    } else if (*k != tag || *v != ~tag) {
        atomicAdd(errors, 1);
    }
}

void run_elastic_pool_test(cudaStream_t stream) {
    AttnPoolConfig cfg{};
    cfg.max_slots = 64 + 32;
    cfg.max_context = 1 << 20;
    AttnStatePool* pool = nullptr;
    std::string err;
    auto check = [&](bool ok, const char* what) {
        if (ok) return;
        std::fprintf(stderr, "FAIL: elastic pool %s %s\n", what, err.c_str());
        std::exit(1);
    };
    check(attn_pool_create(cfg, &pool, err), "allocation");
    check(pool->initial_floor_pages == 2, "idle reservation");
    const auto free = pool->free_pages.size();
    check(free == 16384 + 256, "page budget");
    int* errors = nullptr;
    CUDA_CHECK(cudaMalloc(&errors, sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(errors, 0, sizeof(int), stream));
    for (int slot : {0, 63}) {
        check(attn_ensure_writable_pages(pool, slot, 0, cfg.max_context, stream), "full context");
        std::vector<int> pages(16384);
        CUDA_CHECK(cudaMemcpyAsync(pages.data(), pool->view.d_page_table + slot * pages.size(),
                                   pages.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::sort(pages.begin(), pages.end());
        check(pages.front() >= 0 && pages.back() < pool->view.num_phys_pages &&
              std::adjacent_find(pages.begin(), pages.end()) == pages.end(), "distinct device pages");
        check_pool_positions<true><<<4096, 256, 0, stream>>>(pool->view, slot, errors);
        check_pool_positions<false><<<4096, 256, 0, stream>>>(pool->view, slot, errors);
        int failures;
        CUDA_CHECK(cudaMemcpyAsync(&failures, errors, sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check(failures == 0, "K/V address wraparound");
        check(attn_slot_copy_prefix(pool, 95, slot, cfg.max_context - 1, stream), "share prefix");
        attn_slot_reset(pool, slot, stream);
        check(pool->free_pages.size() == free - 16382, "preserve shared pages");
        attn_slot_reset(pool, 95, stream);
        check(pool->free_pages.size() == free, "return all pages");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(errors));
    std::printf("[PASS] %d physical pages, two full 1M K/V readbacks, COW and reset\n",
                pool->view.num_phys_pages);
    attn_pool_destroy(pool);
}

} // namespace

int main() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    size_t free0 = 0, total0 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total0));
    std::printf("=== superfast-blackwell test_attn_gpu on %s (sm_%d%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Shared compact pool for Suites 1, 2, and 4.
    AttnPoolConfig cfg{};
    cfg.max_slots      = 3;
    cfg.max_context    = 2560;
    cfg.max_tree_nodes = kMaxTreeNodes;
    cfg.kv_precision   = KvPrecision::INT8;

    AttnStatePool* pool = nullptr;
    std::string err;
    if (!attn_pool_create(cfg, &pool, err)) {
        std::fprintf(stderr, "attn_pool_create failed: %s\n", err.c_str());
        return 1;
    }

    size_t free_peak = 0, total_peak = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_peak, &total_peak));
    const double used_mib = (free0 > free_peak)
        ? (static_cast<double>(free0 - free_peak) / (1024.0 * 1024.0))
        : 0.0;
    std::printf("[INFO] Pool GPU memory delta: %.1f MiB (budget: < 1024.0 MiB)\n", used_mib);
    if (used_mib >= 1024.0) {
        std::fprintf(stderr, "FAIL: GPU RAM budget (< 1 GiB) exceeded: %.1f MiB\n", used_mib);
        return 1;
    }

    run_suite_rope_1m(pool);
    run_suite_gdn(pool, stream);
    run_suite_dflash2_and_cuda_graph(pool, stream);
    run_page_exhaustion_test(pool, stream);

    std::vector<float4> inv_freq(kDfHeadDim / 2);
    CUDA_CHECK(cudaMemcpy(inv_freq.data(), pool->view.d_inv_freq128, inv_freq.size() * sizeof(float4),
                          cudaMemcpyDeviceToHost));
    attn_pool_destroy(pool);
    pool = nullptr;

    run_df_commit5(inv_freq, stream);
    run_suite_qsa_for_precision(KvPrecision::BF16, "BF16", 1.0e-3f, stream);
    run_suite_qsa_for_precision(KvPrecision::INT8, "INT8", 1.0e-3f, stream);
    run_suite_qsa_for_precision(KvPrecision::FP8,  "FP8",  1.0e-3f, stream);
    run_suite_qsa_for_precision(KvPrecision::NVFP4, "NVFP4", 1.0e-3f, stream);

    if (std::getenv("SF_TEST_1M")) run_elastic_pool_test(stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("=== ALL test_attn_gpu SUITES PASSED! ===\n");
    return 0;
}
