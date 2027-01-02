// tests/test_gemm_gpu.cu — Blackwell sm_121a GEMM, HC, MoE, PLE, LM-Head & DFlash2 Verification + Roofline Benchmark
// SF_TEST_1M adds a production-size draft and target head check.

#include "sf_kernels.cuh"
#include "sf_model.hpp"
#include "../kernels/gemm/sf_gemm_common.cuh"
#include "sf_pack.hpp"
#include "sf_paths.hpp"
#include "sf_pdl.cuh"

#ifdef SF_DIRECT
#include "direct_numeric.hpp"
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

#define CHECK_CUDA(call)                                                                      \
    do {                                                                                      \
        cudaError_t err__ = (call);                                                           \
        if (err__ != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n", __FILE__, __LINE__,        \
                         cudaGetErrorString(err__), static_cast<int>(err__));                 \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

using namespace sf;
using namespace sf::kernels;

// Test both launch schedules in this process and leave any caller-selected
// benchmark flags intact. No other host thread launches during these checks.
struct ScopedFlag {
    const char* name;
    bool present;
    std::string saved;
    explicit ScopedFlag(const char* key) : name(key), present(std::getenv(key) != nullptr),
                                           saved(present ? std::getenv(key) : "") {}
    void set(const char* value) const { if (setenv(name, value, 1)) std::abort(); }
    ~ScopedFlag() {
        if (present) set(saved.c_str());
        else if (unsetenv(name)) std::abort();
    }
};

// ---------------------------------------------------------------------------
// Exact Host Reference Conversion & Quantization Builders
// ---------------------------------------------------------------------------
uint16_t host_f32_to_fp16(float f) {
#ifdef SF_DIRECT
    return std::bit_cast<uint16_t>(static_cast<_Float16>(f));
#else
    __half h = __float2half_rn(f);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#endif
}

float host_fp16_to_f32(uint16_t bits) {
#ifdef SF_DIRECT
    return static_cast<float>(std::bit_cast<_Float16>(bits));
#else
    __half_raw hr;
    hr.x = bits;
    return __half2float(__half(hr));
#endif
}

uint16_t host_f32_to_bf16(float f) {
#ifdef SF_DIRECT
    return direct_numeric::bf16_bits(f);
#else
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t bits;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
#endif
}

float host_bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float host_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return kLut[nib & 0xFu];
}

float host_ue4m3_to_f32(uint8_t raw) {
    uint32_t u = raw & 0x7Fu;
    if (u == 0u || u == 0x7Fu) return 0.0f;
    uint32_t exp  = u >> 3;
    uint32_t mant = u & 0x7u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    return std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
}

float host_silu(float x) { return x / (1.0f + std::exp(-x)); }
float host_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

#pragma pack(push, 1)
struct HostQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
struct HostQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
struct HostIq4Nl {
    uint16_t d;
    uint8_t  qs[16];
};
struct HostNvfp4Blk {
    uint8_t  d[4];
    uint8_t  qs[32];
};
#pragma pack(pop)

// Build synthetic Q8_0 matrix & exact dequantized FP32 reference [rows, cols]
void make_q8_0_matrix(int rows, int cols, std::mt19937& rng,
                      std::vector<HostQ8_0>& out_q8, std::vector<float>& out_f32) {
    const int nb = cols / 32;
    out_q8.resize(static_cast<size_t>(rows) * nb);
    out_f32.resize(static_cast<size_t>(rows) * cols);
    std::uniform_real_distribution<float> dist_d(0.002f, 0.025f);
    std::uniform_int_distribution<int> dist_q(-127, 127);

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            HostQ8_0& blk = out_q8[static_cast<size_t>(r) * nb + b];
            blk.d = host_f32_to_fp16(dist_d(rng));
            float df = host_fp16_to_f32(blk.d);
            for (int j = 0; j < 32; ++j) {
                blk.qs[j] = static_cast<int8_t>(dist_q(rng));
                out_f32[static_cast<size_t>(r) * cols + b * 32 + j] = df * static_cast<float>(blk.qs[j]);
            }
        }
    }
}

// Build synthetic Q6_K matrix & exact dequantized FP32 reference [rows, cols]
void make_q6_k_matrix(int rows, int cols, std::mt19937& rng,
                      std::vector<HostQ6_K>& out_q6, std::vector<float>& out_f32) {
    const int nsb = cols / 256;
    out_q6.resize(static_cast<size_t>(rows) * nsb);
    out_f32.resize(static_cast<size_t>(rows) * cols);
    std::uniform_real_distribution<float> dist_d(0.0005f, 0.008f);
    std::uniform_int_distribution<int> dist_sc(-32, 32);
    std::uniform_int_distribution<int> dist_u6(0, 63);

    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            HostQ6_K& blk = out_q6[static_cast<size_t>(r) * nsb + sb];
            std::memset(&blk, 0, sizeof(blk));
            blk.d = host_f32_to_fp16(dist_d(rng));
            float df = host_fp16_to_f32(blk.d);
            for (int s = 0; s < 16; ++s) {
                int sv = dist_sc(rng);
                if (sv == 0) sv = 1;
                blk.scales[s] = static_cast<int8_t>(sv);
            }
            for (int h = 0; h < 2; ++h) {
                for (int l = 0; l < 32; ++l) {
                    int u0 = dist_u6(rng), u1 = dist_u6(rng), u2 = dist_u6(rng), u3 = dist_u6(rng);
                    blk.ql[h * 64 + l]      = static_cast<uint8_t>((u0 & 0xF) | ((u2 & 0xF) << 4));
                    blk.ql[h * 64 + 32 + l] = static_cast<uint8_t>((u1 & 0xF) | ((u3 & 0xF) << 4));
                    blk.qh[h * 32 + l]      = static_cast<uint8_t>(((u0 >> 4) & 3) | (((u1 >> 4) & 3) << 2) |
                                                                   (((u2 >> 4) & 3) << 4) | (((u3 >> 4) & 3) << 6));
                    int is = l / 16;
                    float* dst = out_f32.data() + static_cast<size_t>(r) * cols + sb * 256 + h * 128;
                    dst[l + 0]  = df * static_cast<float>(blk.scales[h * 8 + is + 0]) * static_cast<float>(u0 - 32);
                    dst[l + 32] = df * static_cast<float>(blk.scales[h * 8 + is + 2]) * static_cast<float>(u1 - 32);
                    dst[l + 64] = df * static_cast<float>(blk.scales[h * 8 + is + 4]) * static_cast<float>(u2 - 32);
                    dst[l + 96] = df * static_cast<float>(blk.scales[h * 8 + is + 6]) * static_cast<float>(u3 - 32);
                }
            }
        }
    }
}

// Build synthetic HC8 matrix & exact dequantized FP32 reference [rows, cols]
void make_hc8_matrix(int rows, int cols, std::mt19937& rng,
                     std::vector<int8_t>& codes, std::vector<uint16_t>& scales, int& srow,
                     std::vector<float>& out_f32) {
    const int nb = cols / 32;
    srow = (nb + 7) & ~7;
    codes.resize(static_cast<size_t>(rows) * cols);
    scales.assign(static_cast<size_t>(rows) * srow, 0);
    out_f32.resize(static_cast<size_t>(rows) * cols);
    std::uniform_real_distribution<float> dist_d(0.001f, 0.015f);
    std::uniform_int_distribution<int> dist_q(-127, 127);

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint16_t dh = host_f32_to_fp16(dist_d(rng));
            scales[static_cast<size_t>(r) * srow + b] = dh;
            float df = host_fp16_to_f32(dh);
            for (int j = 0; j < 32; ++j) {
                int8_t q = static_cast<int8_t>(dist_q(rng));
                codes[static_cast<size_t>(r) * cols + b * 32 + j] = q;
                out_f32[static_cast<size_t>(r) * cols + b * 32 + j] = df * static_cast<float>(q);
            }
        }
    }
}

// Build synthetic NVFP4_PLANES (type 45: adjacent nibbles + swizzled 512B UE4M3 scale tiles)
void make_nvfp4_planes_matrix(int rows, int cols, float global_scale, std::mt19937& rng,
                              std::vector<uint8_t>& raw_planes, std::vector<float>& out_f32) {
    const size_t code_bytes  = static_cast<size_t>(rows) * (cols / 2);
    const size_t scale_bytes = static_cast<size_t>(rows) * (cols / 16);
    raw_planes.assign(code_bytes + scale_bytes, 0);
    out_f32.resize(static_cast<size_t>(rows) * cols);

    std::uniform_int_distribution<int> dist_nib(0, 15);
    // Include subnormals (1..7), normals (8..64), and occasional 0x7F NaN (-> 0.0f) to verify edge cases!
    std::uniform_int_distribution<int> dist_sc(1, 66);

    uint8_t* codes  = raw_planes.data();
    uint8_t* scales = raw_planes.data() + code_bytes;
    const int ng = cols / 16;

    auto scale_idx = [&](int r, int g) -> size_t {
        return (static_cast<size_t>(r / 128) * static_cast<size_t>(cols / 64) + static_cast<size_t>(g / 4)) * 512ULL
             + static_cast<size_t>(r & 31) * 16ULL
             + static_cast<size_t>((r & 127) >> 5) * 4ULL
             + static_cast<size_t>(g & 3);
    };

    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < ng; ++g) {
            int raw_s = dist_sc(rng);
            uint8_t sb = (raw_s == 66) ? 0x7Fu : static_cast<uint8_t>(raw_s);
            scales[scale_idx(r, g)] = sb;
            float sf = host_ue4m3_to_f32(sb) * global_scale;
            for (int b = 0; b < 8; ++b) {
                uint8_t n0 = static_cast<uint8_t>(dist_nib(rng));
                uint8_t n1 = static_cast<uint8_t>(dist_nib(rng));
                codes[static_cast<size_t>(r) * (cols / 2) + g * 8 + b] = static_cast<uint8_t>(n0 | (n1 << 4));
                out_f32[static_cast<size_t>(r) * cols + g * 16 + 2 * b]     = sf * host_e2m1_to_f32(n0);
                out_f32[static_cast<size_t>(r) * cols + g * 16 + 2 * b + 1] = sf * host_e2m1_to_f32(n1);
            }
        }
    }
}

// Build synthetic NVFP4_BLOCKS (type 40: split-8 nibbles per 16-element sub-block!)
void make_nvfp4_blocks_matrix(int rows, int cols, float tensor_scale, std::mt19937& rng,
                              std::vector<HostNvfp4Blk>& out_blks, std::vector<float>& out_f32) {
    const int nb = cols / 64;
    out_blks.resize(static_cast<size_t>(rows) * nb);
    out_f32.resize(static_cast<size_t>(rows) * cols);

    std::uniform_int_distribution<int> dist_nib(0, 15);
    std::uniform_int_distribution<int> dist_sc(4, 56);

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            HostNvfp4Blk& blk = out_blks[static_cast<size_t>(r) * nb + b];
            for (int s = 0; s < 4; ++s) {
                blk.d[s] = static_cast<uint8_t>(dist_sc(rng));
                float sf = host_ue4m3_to_f32(blk.d[s]) * tensor_scale;
                for (int j = 0; j < 8; ++j) {
                    uint8_t n_lo = static_cast<uint8_t>(dist_nib(rng));
                    uint8_t n_hi = static_cast<uint8_t>(dist_nib(rng));
                    blk.qs[s * 8 + j] = static_cast<uint8_t>(n_lo | (n_hi << 4));
                    out_f32[static_cast<size_t>(r) * cols + b * 64 + s * 16 + j]     = sf * host_e2m1_to_f32(n_lo);
                    out_f32[static_cast<size_t>(r) * cols + b * 64 + s * 16 + j + 8] = sf * host_e2m1_to_f32(n_hi);
                }
            }
        }
    }
}

void cpu_gemm_nt(const float* x, const float* w, float* y, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        for (int n = 0; n < N; ++n) {
            const float* wn = w + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(xm[k]) * static_cast<double>(wn[k]);
            y[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }
}

struct ErrStats {
    float max_abs  = 0.0f;
    float rel_l2   = 0.0f;
    float max_rel  = 0.0f;
};

ErrStats compare_tensors(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats s{};
    double diff_sq = 0.0, ref_sq = 0.0;
    float max_ref = 1e-6f;
    for (float v : ref) max_ref = std::max(max_ref, std::fabs(v));

    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            s.max_abs = INFINITY;
            s.rel_l2  = INFINITY;
            return s;
        }
        float d = std::fabs(got[i] - ref[i]);
        s.max_abs = std::max(s.max_abs, d);
        s.max_rel = std::max(s.max_rel, d / std::max(std::fabs(ref[i]), max_ref));
        diff_sq += static_cast<double>(d) * static_cast<double>(d);
        ref_sq  += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    s.rel_l2 = static_cast<float>(std::sqrt(diff_sq / std::max(ref_sq, 1e-12)));
    return s;
}

int g_pass = 0;
int g_fail = 0;

void check_err(const char* name, const ErrStats& e, float max_rel_l2_tol, float max_norm_err_tol = 1e-2f) {
    bool ok = std::isfinite(e.max_abs) && (e.rel_l2 <= max_rel_l2_tol) && (e.max_rel <= max_norm_err_tol * 2.5f);
    std::printf("  [%s] %-46s | rel_L2 = %.6f (tol %.4f) | max_abs = %.6f\n",
                ok ? "PASS" : "FAIL", name, e.rel_l2, max_rel_l2_tol, e.max_abs);
    if (ok) ++g_pass;
    else ++g_fail;
}

void check_cond(const char* name, bool ok, const char* detail = "") {
    std::printf("  [%s] %-46s %s\n", ok ? "PASS" : "FAIL", name, detail);
    if (ok) ++g_pass;
    else ++g_fail;
}

// The fixture in suite 7 has center winner 0 and exact winners 1 and 2.
// Use MoE and HC scratch for the metadata and inputs during this isolated test.
void check_tree_head(const LinearWeight& w, GemmWeightCache* cache, void* workspace, cudaStream_t stream) {
    const auto ws = gemm_internal::make_workspace_view(workspace);
    constexpr int rows = 64;
    int* parents = ws.moe_topk_ids;
    int* tokens = parents + rows;
    int* out = tokens + rows;
    auto* active = reinterpret_cast<uint8_t*>(out + rows);
    float* x = ws.hc_xn;
    std::vector<float> h(rows * kHiddenSize);
    int hp[rows], ht[rows]{}, got[rows]{};
    uint8_t ha[rows]{};
    std::fill_n(hp, rows, -1);
    for (int root : {0, 32}) {
        std::fill_n(&h[root * kHiddenSize], kHiddenSize, 1.f);
        ha[root] = 1;
        for (int i = 1; i <= 6; ++i) {
            hp[root + i] = root;
            ha[root + i] = i != 3;
        }
        ht[root + 1] = -1;
        ht[root + 2] = w.rows;
        ht[root + 3] = 1; // this winning child is inactive
        ht[root + 4] = 3;
        ht[root + 5] = 0;
        ht[root + 6] = 2;
        h[(root + 3) * kHiddenSize] = INFINITY;
        h[(root + 7) * kHiddenSize] = 1.f; // loose bound on another inactive row
    }
    CHECK_CUDA(cudaMemcpyAsync(x, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(parents, hp, sizeof(hp), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(active, ha, sizeof(ha), cudaMemcpyHostToDevice, stream));
    launch_lm_head_logits(w, x, ws.moe_routed_down, 1, cache, workspace, stream);
    float exact[3];
    CHECK_CUDA(cudaMemcpyAsync(exact, ws.moe_routed_down, sizeof(exact), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    bool ok = exact[0] < exact[1] && exact[1] == exact[2];
    auto check = [&](int n, int limit, bool hit) {
        CHECK_CUDA(cudaMemcpyAsync(tokens, ht, sizeof(ht), cudaMemcpyHostToDevice, stream));
        launch_lm_head_argmax(w, x, out, n, cache, workspace, stream, active, parents, tokens, limit);
        gemm_internal::TargetBoundsPass pass{};
        CHECK_CUDA(cudaMemcpyAsync(&pass, ws.head_part_sumexp, sizeof(pass), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got, out, n * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int m = 0; m < n; ++m) ok &= got[m] == (m % 32 == 0 ? 1 : 0);
        ok &= !pass.full && pass.seed[0] == 0 && pass.cut[0] == exact[hit ? 2 : 0];
        ok &= pass.count[0] == (hit ? 2 : 3);
        for (int i : {3, 7}) ok &= pass.norm[i] == 0 && pass.count[i] == 0;
    };
    check(8, 0, false);
    for (int i = 1; i <= 3; ++i) {
        ht[4] = ht[5] = ht[6] = 0;
        ht[3 + i] = 2;
        check(8, i - 1, false);
        check(8, i, true);
    }
    check(32, 3, true);
    check(64, 3, true);
    check_cond("Q8 tree cut 0-3 children, ties, invalid IDs and unsafe padding M=8/32/64", ok);

    // Replay an all-padding graph with a genuinely loose row activated,
    // then disable that same row. Neither the memo nor a stale fallback
    // decision may leak into the next replay.
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    {
        PdlScope pdl(true);
        launch_lm_head_argmax(w, x, out, 8, cache, workspace, stream, active, parents, tokens);
        CHECK_CUDA(pdl.status());
    }
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaMemsetAsync(ws.target_memo, 0, sizeof(*ws.target_memo), stream));
    std::fill_n(ha, rows, 0);
    ok = true;
    for (int enabled : {0, 1, 0}) {
        ha[7] = enabled;
        CHECK_CUDA(cudaMemcpyAsync(active, ha, sizeof(ha), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        gemm_internal::TargetBoundsPass pass{};
        CHECK_CUDA(cudaMemcpyAsync(&pass, ws.head_part_sumexp, sizeof(pass), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got, out, 8 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int i = 0; i < 8; ++i) ok &= got[i] == (i == 7 ? enabled : 0);
        ok &= pass.full == enabled;
    }
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    check_cond("Q8 target active-row replay toggles dense fallback", ok);
}

// Compare the union against the two independently projected dense rows.
// The proxy tail approximates the normalizer, so reuse each measured LSE
// while checking the logits, quarter weighting and ordering bit for bit.
void check_joint_head(const LinearWeight& w, const float* x, int steps, int K, int keep,
                      const GemmWeightCache* cache, void* workspace, cudaStream_t stream) {
    const auto ws = gemm_internal::make_workspace_view(workspace);
    const int rows = steps + 1, n = rows * K;
    const bool screened = cache && cache->find_draft_head(w.data);
    auto* ids = ws.moe_topk_ids;
    auto* lp = ws.moe_topk_w;
    std::vector<int> base(n), got(n);
    std::vector<float> logits(rows * w.rows), base_lp(n), got_lp(n), lse(rows);
    auto read = [&](auto& host, auto* device) {
        CHECK_CUDA(cudaMemcpyAsync(host.data(), device, host.size() * sizeof(host[0]),
                                   cudaMemcpyDeviceToHost, stream));
    };
    launch_lm_head_logits(w, x, ws.moe_routed_down, rows, cache, workspace, stream);
    read(logits, ws.moe_routed_down);
    launch_lm_head_topk_logprobs(w, x, ids, lp, rows, K, cache, workspace, stream, false, nullptr, steps, keep);
    read(base, ids);
    read(base_lp, lp);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    bool ok = true;
    for (int trial = 0; trial < 6; ++trial) {
        // Repeating the same root in both lists exercises duplicate removal
        // and noncontiguous input. Otherwise MTP occupies the padded row.
        const int mtp = trial == 5 ? 0 : steps;
        const int q = trial == 5 ? 2 : trial;
        auto project = [&] {
            launch_lm_head_topk_logprobs(w, x, ids, lp, steps, K, cache, workspace, stream, false, nullptr,
                                         steps, keep, x + mtp * kHiddenSize, q);
        };
        if (screened && q == 2) {
            cudaGraph_t graph;
            cudaGraphExec_t replay;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            {
                PdlScope pdl(true);
                project();
                CHECK_CUDA(pdl.status());
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&replay, graph, 0));
            CHECK_CUDA(cudaGraphLaunch(replay, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaGraphExecDestroy(replay));
            CHECK_CUDA(cudaGraphDestroy(graph));
        } else {
            project();
        }
        read(got, ids);
        read(got_lp, lp);
        read(lse, ws.f16_row_scale);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (screened && q == 0) {
            const int candidates = 128 * keep;
            std::vector<int> selected(rows * candidates);
            std::vector<float> scores(rows * candidates);
            read(selected, ws.head_part_ids);
            read(scores, ws.head_part_vals);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int j = 0; j < rows * candidates; ++j)
                ok &= selected[j] >= 0 && selected[j] < w.rows &&
                      !std::memcmp(&scores[j], &logits[(j / candidates) * w.rows + selected[j]], sizeof(float));
        }
        std::vector<int> candidates;
        for (int m = 0; m < rows; ++m) {
            const int ref = m == steps ? mtp : m;
            for (int k = 0; k < K; ++k) {
                const int j = ref * K + k;
                const int id = base[j];
                if (id < 0 || id >= w.rows) { ok = false; continue; }
                if (m) ok &= got[m * K + k] == id && got_lp[m * K + k] == base_lp[j];
                ok &= base_lp[j] == logits[ref * w.rows + id] - lse[m];
                if (!m || m == steps) candidates.push_back(id);
            }
        }
        auto value = [&](int id) {
            // Keep both single-precision products rounded before addition.
            volatile float df = (4 - q) * (logits[id] - lse[0]);
            volatile float other = q * (logits[mtp * w.rows + id] - lse[steps]);
            return (df + other) * 0.25f;
        };
        std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
            return value(a) != value(b) ? value(a) > value(b) : a < b;
        });
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        for (int k = 0; k < K; ++k)
            ok &= k < int(candidates.size()) && got[k] == candidates[k] && got_lp[k] == value(candidates[k]);
    }
    char label[112];
    std::snprintf(label, sizeof(label), "Joint %s M=%d keep=%d K=%d, Q8 union and quarters 0..4",
                  screened ? "NVFP4" : cache ? "cached" : "uncached", steps, keep, K);
    check_cond(label, ok);
}

} // namespace

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== SUPERFAST-BLACKWELL sm_121a GEMM / HC / MoE / PLE / LM-HEAD GPU TEST ===\n");
    std::printf("GPU: %s (sm_%d%d, %d SMs, %.1f MiB L2)\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

    size_t free_before = 0, total_mem = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_before, &total_mem));

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_x(-1.2f, 1.2f);

    // Initialize shared GemmWorkspace (~68 MiB) via empty ModelWeights first
    ModelWeights empty_mw{};
    GemmWeightCache* base_cache = nullptr;
    void* d_workspace = nullptr;
    size_t ws_bytes = 0;
    bool ws_ok = gemm_init_workspace(empty_mw, 256, &base_cache, &d_workspace, &ws_bytes, stream, true);
    char ws_info[128];
    std::snprintf(ws_info, sizeof(ws_info), "| workspace = %.2f MiB", ws_bytes / (1024.0 * 1024.0));
    check_cond("gemm_init_workspace (<750 MiB fixed chunk=4096 budget)", ws_ok && ws_bytes < 750ULL * 1024 * 1024, ws_info);

    // -----------------------------------------------------------------------
    // 1. RMSNorm (F32 & BF16 weights), SwiGLU, DFlash2 Dynamic 2-Tap Conv
    // -----------------------------------------------------------------------
    std::printf("\n[1/7] RMSNorm, SwiGLU & DFlash2 Dynamic 2-Tap Grouped Causal Conv...\n");
    {
        const int M = 16, C = 2048;
        std::vector<float> hx(M * C), hw_f32(C), href_f32(M * C), href_bf16(M * C), hgot(M * C);
        std::vector<uint16_t> hw_bf16(C);
        for (auto& v : hx) v = dist_x(rng);
        for (int i = 0; i < C; ++i) {
            hw_f32[i]  = 0.5f + 0.5f * dist_x(rng);
            hw_bf16[i] = host_f32_to_bf16(hw_f32[i]);
        }
        for (int m = 0; m < M; ++m) {
            double sq = 0.0;
            for (int i = 0; i < C; ++i) sq += static_cast<double>(hx[m * C + i]) * hx[m * C + i];
            float inv = 1.0f / std::sqrt(static_cast<float>(sq / C) + kRmsEps);
            for (int i = 0; i < C; ++i) {
                href_f32[m * C + i]  = hx[m * C + i] * inv * hw_f32[i];
                href_bf16[m * C + i] = hx[m * C + i] * inv * host_bf16_to_f32(hw_bf16[i]);
            }
        }
        float *dx, *dw_f32, *dy;
        uint16_t* dw_bf16;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 4));
        CHECK_CUDA(cudaMalloc(&dw_f32, hw_f32.size() * 4));
        CHECK_CUDA(cudaMalloc(&dw_bf16, hw_bf16.size() * 2));
        CHECK_CUDA(cudaMalloc(&dy, hgot.size() * 4));
        CHECK_CUDA(cudaMemcpyAsync(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(dw_f32, hw_f32.data(), hw_f32.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(dw_bf16, hw_bf16.data(), hw_bf16.size() * 2, cudaMemcpyHostToDevice, stream));

        launch_rms_norm_f32w(dx, dw_f32, dy, M, C, kRmsEps, stream);
        CHECK_CUDA(cudaMemcpyAsync(hgot.data(), dy, hgot.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        check_err("launch_rms_norm_f32w [16, 2048]", compare_tensors(hgot, href_f32), 1e-5f);

        launch_rms_norm_bf16w(dx, dw_bf16, dy, M, C, kRmsEps, stream);
        CHECK_CUDA(cudaMemcpyAsync(hgot.data(), dy, hgot.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        check_err("launch_rms_norm_bf16w [16, 2048]", compare_tensors(hgot, href_bf16), 1e-5f);

        // SwiGLU + DFlash2 dyn_conv2 (pre & post_add with seg_len=8 across M=16)
        std::vector<float> h_dyn(M * 512), h_conv_pre(M * C), h_conv_post(M * C);
        std::vector<uint16_t> h_base(4 * C);
        for (auto& v : h_dyn) v = 0.2f * dist_x(rng);
        for (auto& b : h_base) b = host_f32_to_bf16(0.3f * dist_x(rng));
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < C; ++c) {
                int g = c / 16;
                float pre = (host_bf16_to_f32(h_base[c]) + h_dyn[m * 512 + g]) * hx[m * C + c];
                float pst = (host_bf16_to_f32(h_base[4096 + c]) + h_dyn[m * 512 + 256 + g]) * hx[m * C + c];
                if ((m % 8) != 0) {
                    pre += (host_bf16_to_f32(h_base[2048 + c]) + h_dyn[m * 512 + 128 + g]) * hx[(m - 1) * C + c];
                    pst += (host_bf16_to_f32(h_base[6144 + c]) + h_dyn[m * 512 + 384 + g]) * hx[(m - 1) * C + c];
                }
                h_conv_pre[m * C + c]  = pre;
                h_conv_post[m * C + c] = pre + pst;
            }
        }
        float* d_dyn;
        uint16_t* d_base;
        CHECK_CUDA(cudaMalloc(&d_dyn, h_dyn.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_base, h_base.size() * 2));
        CHECK_CUDA(cudaMemcpyAsync(d_dyn, h_dyn.data(), h_dyn.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_base, h_base.data(), h_base.size() * 2, cudaMemcpyHostToDevice, stream));

        launch_df_dyn_conv2(dx, d_dyn, d_base, dy, M, 8, false, stream);
        CHECK_CUDA(cudaMemcpyAsync(hgot.data(), dy, hgot.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        check_err("launch_df_dyn_conv2 pre (seg_len=8, M=16)", compare_tensors(hgot, h_conv_pre), 1e-5f);

        launch_df_dyn_conv2(dx, d_dyn, d_base, dy, M, 8, true, stream);
        CHECK_CUDA(cudaMemcpyAsync(hgot.data(), dy, hgot.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        check_err("launch_df_dyn_conv2 post_add (seg_len=8, M=16)", compare_tensors(hgot, h_conv_post), 1e-5f);

        CHECK_CUDA(cudaFree(d_dyn));
        CHECK_CUDA(cudaFree(d_base));
        CHECK_CUDA(cudaFree(dx));
        CHECK_CUDA(cudaFree(dw_f32));
        CHECK_CUDA(cudaFree(dw_bf16));
        CHECK_CUDA(cudaFree(dy));
    }

    // -----------------------------------------------------------------------
    // 2. Dense Linear Projections across ALL TensorDTypes & M = 1, 8, 24, 128
    // -----------------------------------------------------------------------
    std::printf("\n[2/7] Dense Linear (Q6_K cached/uncached/triple, Q8_0, NVFP4_PLANES, BF16 17-bit, HC8)...\n");
    {
        const int K = 2048;
        const int N0 = 1024, N1 = 512, N2 = 512;
        const int M_max = 128;

        std::vector<float> hx(M_max * K);
        for (auto& v : hx) v = dist_x(rng);
        float* dx;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 4));
        CHECK_CUDA(cudaMemcpyAsync(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, stream));

        // 2a. Q6_K (Direct Zero-Copy AND Pre-Swizzled sm_121a Tensor Core Cache + Fused Triple!)
        std::vector<HostQ6_K> q6_0, q6_1, q6_2;
        std::vector<float> wf_0, wf_1, wf_2;
        make_q6_k_matrix(N0, K, rng, q6_0, wf_0);
        make_q6_k_matrix(N1, K, rng, q6_1, wf_1);
        make_q6_k_matrix(N2, K, rng, q6_2, wf_2);

        void *dq6_0, *dq6_1, *dq6_2;
        float *dy0, *dy1, *dy2;
        CHECK_CUDA(cudaMalloc(&dq6_0, q6_0.size() * sizeof(HostQ6_K)));
        CHECK_CUDA(cudaMalloc(&dq6_1, q6_1.size() * sizeof(HostQ6_K)));
        CHECK_CUDA(cudaMalloc(&dq6_2, q6_2.size() * sizeof(HostQ6_K)));
        CHECK_CUDA(cudaMalloc(&dy0, M_max * N0 * 4));
        CHECK_CUDA(cudaMalloc(&dy1, M_max * N1 * 4));
        CHECK_CUDA(cudaMalloc(&dy2, M_max * N2 * 4));
        CHECK_CUDA(cudaMemcpyAsync(dq6_0, q6_0.data(), q6_0.size() * sizeof(HostQ6_K), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(dq6_1, q6_1.data(), q6_1.size() * sizeof(HostQ6_K), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(dq6_2, q6_2.data(), q6_2.size() * sizeof(HostQ6_K), cudaMemcpyHostToDevice, stream));

        LinearWeight W0{dq6_0, nullptr, nullptr, 1.0f, TensorDType::Q6_K, N0, K, 0};
        LinearWeight W1{dq6_1, nullptr, nullptr, 1.0f, TensorDType::Q6_K, N1, K, 0};
        LinearWeight W2{dq6_2, nullptr, nullptr, 1.0f, TensorDType::Q6_K, N2, K, 0};

        // Populate a temporary ModelWeights to test GemmWeightCache lossless pre-swizzling too!
        ModelWeights synth_mw{};
        synth_mw.layers[3].is_qsa     = true;
        synth_mw.layers[3].qsa.attn_q = W0;
        synth_mw.layers[3].qsa.attn_k = W1;
        synth_mw.layers[3].qsa.attn_v = W2;
        // Also cover a complete 128-tile K=4096 output projection.
        uint8_t* wide = nullptr;
        const size_t chunk = q6_0.size() * sizeof(HostQ6_K);
        CHECK_CUDA(cudaMalloc(&wide, 4 * chunk));
        for (int i = 0; i < 4; ++i)
            CHECK_CUDA(cudaMemcpyAsync(wide + i * chunk, dq6_0, chunk, cudaMemcpyDeviceToDevice, stream));
        const LinearWeight out4096{wide, nullptr, nullptr, 1.0f, TensorDType::Q6_K, 2048, 4096, 0};
        synth_mw.layers[3].qsa.attn_output = out4096;

        GemmWeightCache* q6_cache = nullptr;
        void* q6_ws = nullptr;
        size_t q6_ws_sz = 0;
        CHECK_CUDA(cudaStreamSynchronize(stream));
        gemm_init_workspace(synth_mw, 256, &q6_cache, &q6_ws, &q6_ws_sz, stream);
        {
            ScopedFlag mode("SF_Q6_STREAM");
            bool same = q6_cache && q6_cache->find_q6k(wide) && q6_cache->find_q6k(dq6_0) &&
                        q6_cache->find_q6k(dq6_1) && q6_cache->find_q6k(dq6_2);
            for (int rows : {1, 5, 8, 9, 12, 16}) {
                for (int projections : {1, 2, 3}) {
                    const int outputs = projections == 2 ? N0 + N1 : 2048;
                    std::vector<float> ref(rows * outputs), got(ref.size());
                    auto run = [&](const char* mask, std::vector<float>& result) {
                        mode.set(mask);
                        CHECK_CUDA(cudaMemsetAsync(dy0, 0xff, rows * 2048 * sizeof(float), stream));
                        if (projections == 1)
                            launch_linear(out4096, dx, dy0, rows, q6_cache, q6_ws, stream);
                        else if (projections == 2)
                            launch_linear_pair(W0, dy0, W1, dy0 + rows * N0, dx, rows, q6_cache, q6_ws, stream);
                        else
                            launch_linear_triple(W0, dy0, W1, dy0 + rows * N0, W2, dy0 + rows * (N0 + N1),
                                                 dx, rows, q6_cache, q6_ws, stream);
                        CHECK_CUDA(cudaMemcpyAsync(result.data(), dy0, result.size() * sizeof(float),
                                                   cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaStreamSynchronize(stream));
                    };
                    run("0", ref);
                    run("3", got);
                    same &= std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); });
                    same &= std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0;
                }
            }
            check_cond("Q6_K streaming vs staged pair/triple K=2048 and split K=4096 bitwise", same);
        }

        for (int M : {1, 8, 24, 128}) {
            std::vector<float> ref0(M * N0), ref1(M * N1), ref2(M * N2);
            cpu_gemm_nt(hx.data(), wf_0.data(), ref0.data(), M, N0, K);
            cpu_gemm_nt(hx.data(), wf_1.data(), ref1.data(), M, N1, K);
            cpu_gemm_nt(hx.data(), wf_2.data(), ref2.data(), M, N2, K);

            std::vector<float> got_uncached(M * N0), got0(M * N0), got1(M * N1), got2(M * N2);
            launch_linear(W0, dx, dy0, M, nullptr, q6_ws, stream);
            CHECK_CUDA(cudaMemcpyAsync(got_uncached.data(), dy0, got_uncached.size() * 4, cudaMemcpyDeviceToHost, stream));

            launch_linear_triple(W0, dy0, W1, dy1, W2, dy2, dx, M, q6_cache, q6_ws, stream);
            CHECK_CUDA(cudaMemcpyAsync(got0.data(), dy0, got0.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got1.data(), dy1, got1.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got2.data(), dy2, got2.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            char lbl_u[96], lbl_c[96], lbl_p[96];
            std::snprintf(lbl_u, sizeof(lbl_u), "Q6_K zero-copy direct M=%d [1024x2048]", M);
            std::snprintf(lbl_c, sizeof(lbl_c), "Q6_K sm_121a m16n8k16 fused-triple M=%d", M);
            std::snprintf(lbl_p, sizeof(lbl_p), "Q6_K cached vs zero-copy bit/ULP parity M=%d", M);
            check_err(lbl_u, compare_tensors(got_uncached, ref0), 4e-3f);
            check_err(lbl_c, compare_tensors(got0, ref0), 4e-3f);
            check_err(lbl_p, compare_tensors(got0, got_uncached), 1e-5f);
            if (M == 24) {
                check_err("Q6_K fused-triple W1 & W2 M=24 [512x2048]", compare_tensors(got2, ref2), 4e-3f);
            }
        }

        // Compare both split-K shapes to the unsplit 33-row prefill
        // projection, including partial tiles on either side of M=16.
        auto check_split = [&](const LinearWeight& w, const char* label) {
            std::vector<float> ref(33 * w.rows), got(33 * w.rows);
            launch_linear(w, dx, dy0, 33, q6_cache, q6_ws, stream);
            CHECK_CUDA(cudaMemcpyAsync(ref.data(), dy0, ref.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            bool equal = true;
            // Exercise both narrow folds against the independent 33-row
            // prefill schedule. A poisoned extra row catches padded stores.
            for (int m : {1, 2, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 32}) {
                const size_t bytes = m * w.rows * sizeof(float);
                const size_t extent = bytes + w.rows * sizeof(float);
                CHECK_CUDA(cudaMemsetAsync(dy0, 0xff, extent, stream));
                launch_linear(w, dx, dy0, m, q6_cache, q6_ws, stream);
                CHECK_CUDA(cudaMemcpyAsync(got.data(), dy0, extent, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                equal &= std::memcmp(ref.data(), got.data(), bytes) == 0;
                const auto* raw = reinterpret_cast<const uint8_t*>(got.data());
                equal &= std::all_of(raw + bytes, raw + extent, [](uint8_t v) { return v == 0xff; });
            }
            check_cond(label, equal);
        };
        // Compare the two-warp M=128 tile to the original 64-row slab
        // schedule, including a tail with no second slab to read.
        auto check_wide = [&](const LinearWeight& w, const char* label) {
            constexpr int rows = 197;
            float *input, *output;
            CHECK_CUDA(cudaMalloc(&input, rows * w.cols * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&output, rows * w.rows * sizeof(float)));
            for (int i = 0; i < rows * w.cols; i += hx.size()) {
                const size_t count = std::min(hx.size(), static_cast<size_t>(rows * w.cols - i));
                CHECK_CUDA(cudaMemcpyAsync(input + i, hx.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
            std::vector<float> reference(rows * w.rows), result(reference.size());
            for (int i : {0, 64, 128}) {
                launch_linear(w, input + i * w.cols, output + i * w.rows, i == 128 ? rows - i : 64,
                              q6_cache, q6_ws, stream);
            }
            CHECK_CUDA(cudaMemcpyAsync(reference.data(), output, reference.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            bool equal = true;
            for (int m : {128, 129, rows}) {
                const size_t bytes = m * w.rows * sizeof(float);
                CHECK_CUDA(cudaMemsetAsync(output, 0xff, bytes, stream));
                launch_linear(w, input, output, m, q6_cache, q6_ws, stream);
                CHECK_CUDA(cudaMemcpyAsync(result.data(), output, bytes, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                equal &= std::memcmp(reference.data(), result.data(), bytes) == 0;
            }
            check_cond(label, equal);
            CHECK_CUDA(cudaFree(input));
            CHECK_CUDA(cudaFree(output));
        };
        check_wide(W0, "Q6_K M=128/129/197 vs 64-row slabs bitwise, K=2048");
        check_split(W0, "Q6_K split-K vs prefill bitwise, K=2048");
        gemm_free_workspace(q6_cache, q6_ws);
        CHECK_CUDA(cudaFree(wide));
        // The same 1024 x 2048 blocks also form a 512 x 4096 matrix.
        synth_mw.layers[3].qsa.attn_q = {};
        const LinearWeight out{dq6_0, nullptr, nullptr, 1.0f, TensorDType::Q6_K, N0 / 2, K * 2, 0};
        synth_mw.layers[3].qsa.attn_output = out;
        gemm_init_workspace(synth_mw, 256, &q6_cache, &q6_ws, &q6_ws_sz, stream);
        check_split(out, "Q6_K split-K vs prefill bitwise, K=4096");
        check_wide(out, "Q6_K M=128/129/197 vs 64-row slabs bitwise, K=4096");
        gemm_free_workspace(q6_cache, q6_ws);
        // Compare both INT8 schedules, including a K=4096 output projection.
        // Keep the lossless Q6_K tests above separate from the optional cache.
        if (!std::getenv("SF_DISABLE_DENSE_CACHE")) {
            auto init_i8 = [&]() {
                return gemm_init_workspace(synth_mw, 256, &q6_cache, &q6_ws, &q6_ws_sz, stream, true);
            };
            if (!init_i8() || !q6_cache->find_projection(out)) {
                std::fprintf(stderr, "Q6_K attention cache initialization failed\n");
                return 1;
            }
            check_split(out, "INT8 decode vs prefill bitwise, K=4096");
            check_wide(out, "INT8 full and partial tiles bitwise, K=4096");
            gemm_free_workspace(q6_cache, q6_ws);

            synth_mw.layers[3].qsa.attn_output = {};
            synth_mw.layers[3].qsa.attn_q = W0;
            if (!init_i8() || !q6_cache->find_projection(W0) ||
                !q6_cache->find_projection(W1) || !q6_cache->find_projection(W2)) {
                std::fprintf(stderr, "Q6_K attention triple cache initialization failed\n");
                return 1;
            }
            check_split(W0, "INT8 decode vs prefill bitwise, K=2048");
            check_wide(W0, "INT8 full and partial tiles bitwise, K=2048");
            constexpr int count = 17;
            launch_linear_triple(W0, dy0, W1, dy1, W2, dy2, dx, count, q6_cache, q6_ws, stream);
            auto compare_i8 = [&](const char* label, const std::vector<float>& w, int n, const float* y) {
                std::vector<float> ref(count * n), got(count * n);
                CHECK_CUDA(cudaMemcpyAsync(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                cpu_gemm_nt(hx.data(), w.data(), ref.data(), count, n, K);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                check_err(label, compare_tensors(got, ref), 1e-2f);
            };
            compare_i8("INT8 attention Q vs dequantized Q6_K", wf_0, N0, dy0);
            compare_i8("INT8 attention K vs dequantized Q6_K", wf_1, N1, dy1);
            compare_i8("INT8 attention V vs dequantized Q6_K", wf_2, N2, dy2);
            gemm_free_workspace(q6_cache, q6_ws);
        }
        CHECK_CUDA(cudaFree(dq6_0));
        CHECK_CUDA(cudaFree(dq6_1));
        CHECK_CUDA(cudaFree(dq6_2));

        // Exercise the actual DFlash2 cache initialization and dispatch,
        // with arbitrary scale bytes and three chunks of K in down_proj.
        {
            ModelWeights model{};
            model.dflash2.loaded = true;
            auto& layer = model.dflash2.layers[0];
            std::mt19937 gen(703);
            constexpr size_t group_bytes = (N0 + N1 + N2) * K * 9 / 16;
            std::vector<uint8_t> planes(group_bytes + N0 * kDfFfSize * 9 / 16);
            std::vector<uint16_t> bf(N1 * K);
            for (auto& v : planes) v = static_cast<uint8_t>(gen());
            for (auto& v : bf) v = host_f32_to_bf16(static_cast<int>(gen() % 1024) * 0.001f - 0.5f);
            uint8_t* p;
            uint16_t* b;
            CHECK_CUDA(cudaMalloc(&p, planes.size()));
            CHECK_CUDA(cudaMalloc(&b, bf.size() * sizeof(uint16_t)));
            CHECK_CUDA(cudaMemcpyAsync(p, planes.data(), planes.size(), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(b, bf.data(), bf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            auto weight = [&](int off, int rows, int cols, float multiplier) {
                return LinearWeight{p + off, nullptr, nullptr, multiplier, TensorDType::NVFP4_PLANES, rows, cols, 0};
            };
            layer.q_proj = weight(0, N0, K, 0.12f);
            layer.k_proj = weight(N0 * K * 9 / 16, N1, K, 0.37f);
            layer.v_proj = weight((N0 + N1) * K * 9 / 16, N2, K, 0.09f);
            layer.down_proj = weight(group_bytes, N0, kDfFfSize, 0.05f);
            layer.attn_conv_proj = {b, nullptr, nullptr, 1.0f, TensorDType::BF16, N1, K, 0};

            GemmWeightCache* cache = nullptr;
            void* workspace = nullptr;
            const bool ready = gemm_init_workspace(model, 8, &cache, &workspace, nullptr, stream);
            check_cond("DFlash2 swizzled projection cache", ready && cache && cache->draft_projections.size() == 5);
            if (ready && cache) {
                for (int M = 1; M <= 8; ++M) {
                    auto run = [&](GemmWeightCache* use_cache) {
                        std::vector<float> values(M * (2 * N0 + 2 * N1 + N2));
                        size_t offset = 0;
                        auto read = [&](float* src, int rows) {
                            CHECK_CUDA(cudaMemcpyAsync(values.data() + offset, src, M * rows * sizeof(float),
                                                       cudaMemcpyDeviceToHost, stream));
                            offset += M * rows;
                        };
                        // Poison cached output buffers so a missing component
                        // cannot survive from the uncached reference launch.
                        CHECK_CUDA(cudaMemsetAsync(dy0, 0xff, M * N0 * sizeof(float), stream));
                        CHECK_CUDA(cudaMemsetAsync(dy1, 0xff, M * N1 * sizeof(float), stream));
                        CHECK_CUDA(cudaMemsetAsync(dy2, 0xff, M * N2 * sizeof(float), stream));
                        launch_linear_triple(layer.q_proj, dy0, layer.k_proj, dy1, layer.v_proj, dy2,
                                             dx, M, use_cache, workspace, stream);
                        read(dy0, N0);
                        read(dy1, N1);
                        read(dy2, N2);
                        CHECK_CUDA(cudaMemsetAsync(dy0, 0xff, M * N0 * sizeof(float), stream));
                        launch_linear(layer.down_proj, dx, dy0, M, use_cache, workspace, stream);
                        read(dy0, N0);
                        launch_linear(layer.attn_conv_proj, dx, dy1, M, use_cache, workspace, stream);
                        read(dy1, N1);
                        CHECK_CUDA(cudaStreamSynchronize(stream));
                        return values;
                    };
                    auto expected = run(nullptr);
                    auto actual = run(cache);
                    char label[96];
                    std::snprintf(label, sizeof(label), "DFlash2 NVFP4 and BF16 cache bitwise M=%d", M);
                    check_cond(label, std::all_of(expected.begin(), expected.end(), [](float v) { return std::isfinite(v); }) &&
                                       !std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)));
                }
            }
            gemm_free_workspace(cache, workspace);
            CHECK_CUDA(cudaFree(p));
            CHECK_CUDA(cudaFree(b));
        }

        // 2b. NVFP4_PLANES (type 45) across M = 1, 2 (streaming GEMV) and M = 8, 64 (sm_121a m16n8k16 FP16 MMA)
        {
            std::vector<uint8_t> h_planes;
            std::vector<float> wf_p;
            const float gs = 0.03125f;
            make_nvfp4_planes_matrix(N0, K, gs, rng, h_planes, wf_p);
            void* d_planes;
            float* d_gs;
            CHECK_CUDA(cudaMalloc(&d_planes, h_planes.size()));
            CHECK_CUDA(cudaMalloc(&d_gs, sizeof(float)));
            CHECK_CUDA(cudaMemcpyAsync(d_planes, h_planes.data(), h_planes.size(), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_gs, &gs, sizeof(float), cudaMemcpyHostToDevice, stream));

            LinearWeight Wp{d_planes, nullptr, d_gs, gs, TensorDType::NVFP4_PLANES, N0, K, 0};
            for (int M : {1, 2, 8, 64}) {
                std::vector<float> ref(M * N0), got(M * N0);
                cpu_gemm_nt(hx.data(), wf_p.data(), ref.data(), M, N0, K);
                launch_linear(Wp, dx, dy0, M, nullptr, d_workspace, stream);
                CHECK_CUDA(cudaMemcpyAsync(got.data(), dy0, got.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "NVFP4_PLANES sm_121a e2m1x2 M=%d [1024x2048]", M);
                check_err(lbl, compare_tensors(got, ref), 8e-4f);
                if (M == 8) {
                    // Distinct multipliers expose routing errors, including a
                    // mix of device and inline scales within a single grid.
                    auto twice = Wp, half = Wp;
                    twice.d_scale = half.d_scale = nullptr;
                    twice.h_scale = gs * 2;
                    half.h_scale = gs * 0.5f;
                    auto compare = [&](float* device, float factor, const char* label) {
                        auto expected = got;
                        for (float& v : expected) v *= factor;
                        std::vector<float> actual(got.size());
                        CHECK_CUDA(cudaMemcpyAsync(actual.data(), device, actual.size() * sizeof(float),
                                                   cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaStreamSynchronize(stream));
                        check_err(label, compare_tensors(actual, expected), 0.0f);
                    };
                    launch_linear_triple(Wp, dy0, twice, dy1, half, dy2, dx, M, nullptr, d_workspace, stream);
                    compare(dy0, 1, "Grouped NVFP4 Q");
                    compare(dy1, 2, "Grouped NVFP4 K");
                    compare(dy2, 0.5f, "Grouped NVFP4 V");
                    launch_linear_pair(half, dy0, Wp, dy1, dx, M, nullptr, d_workspace, stream);
                    compare(dy0, 0.5f, "Grouped NVFP4 gate");
                    compare(dy1, 1, "Grouped NVFP4 up");
                }
            }
            CHECK_CUDA(cudaFree(d_planes));
            CHECK_CUDA(cudaFree(d_gs));
        }

        // 2c. BF16 across M = 1 (multi-warp GEMV) and M = 8, 64 (17-bit hi+lo BF16 Tensor Core!)
        {
            std::vector<uint16_t> h_bf16(N0 * K);
            std::vector<float> wf_b(N0 * K);
            for (int i = 0; i < N0 * K; ++i) {
                h_bf16[i] = host_f32_to_bf16(0.25f * dist_x(rng));
                wf_b[i]   = host_bf16_to_f32(h_bf16[i]);
            }
            void* d_bf16;
            CHECK_CUDA(cudaMalloc(&d_bf16, h_bf16.size() * 2));
            CHECK_CUDA(cudaMemcpyAsync(d_bf16, h_bf16.data(), h_bf16.size() * 2, cudaMemcpyHostToDevice, stream));
            LinearWeight Wb{d_bf16, nullptr, nullptr, 1.0f, TensorDType::BF16, N0, K, 0};

            for (int M : {1, 8, 64}) {
                std::vector<float> ref(M * N0), got(M * N0);
                cpu_gemm_nt(hx.data(), wf_b.data(), ref.data(), M, N0, K);
                launch_linear(Wb, dx, dy0, M, nullptr, d_workspace, stream);
                CHECK_CUDA(cudaMemcpyAsync(got.data(), dy0, got.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "BF16 (17-bit hi+lo MMA / GEMV) M=%d [1024x2048]", M);
                check_err(lbl, compare_tensors(got, ref), 2e-5f);
            }
            CHECK_CUDA(cudaFree(d_bf16));
        }

        CHECK_CUDA(cudaFree(dy0));
        CHECK_CUDA(cudaFree(dy1));
        CHECK_CUDA(cudaFree(dy2));
        CHECK_CUDA(cudaFree(dx));
    }

    // -----------------------------------------------------------------------
    // 3. Embedding Gather (w/ Padded-Row Clamping) + 4-Stream HC8 / BF16 gr_read & gr_write
    // -----------------------------------------------------------------------
    std::printf("\n[3/7] Q8_0 Embedding Gather + 4-Stream Gated Hyper-Connections (HC8 & BF16 + DFlash2 Tap)...\n");
    {
        const int V_sub = 1024, M = 68;
        std::vector<HostQ8_0> emb_q8;
        std::vector<float> emb_f32;
        make_q8_0_matrix(V_sub, kHiddenSize, rng, emb_q8, emb_f32);

        // Include negative (-1) and out-of-range (999999) padded graph row tokens -> must clamp to 0!
        std::vector<int32_t> h_toks = {5, 19, -1, 512, 999999, 0, 777, 1023, 42, 88, -5, 300};
        while (static_cast<int>(h_toks.size()) < M) h_toks.push_back(static_cast<int32_t>(h_toks.size() * 13 % V_sub));
        void* d_emb_w;
        int32_t* d_toks;
        float *d_out_emb, *d_R;
        CHECK_CUDA(cudaMalloc(&d_emb_w, emb_q8.size() * sizeof(HostQ8_0)));
        CHECK_CUDA(cudaMalloc(&d_toks, M * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_out_emb, M * kHiddenSize * 4));
        CHECK_CUDA(cudaMalloc(&d_R, M * kHcDim * 4));
        CHECK_CUDA(cudaMemcpyAsync(d_emb_w, emb_q8.data(), emb_q8.size() * sizeof(HostQ8_0), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_toks, h_toks.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        LinearWeight W_emb{d_emb_w, nullptr, nullptr, 1.0f, TensorDType::Q8_0, V_sub, kHiddenSize, 0};
        launch_embedding_gather(W_emb, d_toks, M, d_out_emb, d_R, stream);

        std::vector<float> got_R(M * kHcDim), ref_R(M * kHcDim);
        CHECK_CUDA(cudaMemcpyAsync(got_R.data(), d_R, got_R.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        for (int m = 0; m < M; ++m) {
            int t = (h_toks[m] < 0 || h_toks[m] >= V_sub) ? 0 : h_toks[m];
            for (int c = 0; c < kHcCount; ++c) {
                std::memcpy(&ref_R[(m * kHcCount + c) * kHiddenSize],
                            &emb_f32[t * kHiddenSize], kHiddenSize * sizeof(float));
            }
        }
        check_err("launch_embedding_gather (Q8_0 + padded tok clamp)", compare_tensors(got_R, ref_R), 1e-6f);

        // Now test fused launch_hc_read (with fused previous gr_write + HC8 down/up + BF16 inject + DFlash2 strided tap!)
        std::vector<float> h_norm(kHcDim), h_prev_bo(M * kHiddenSize), h_prev_inj(M * kHcCount);
        for (auto& v : h_norm) v = 0.8f + 0.3f * dist_x(rng);
        for (auto& v : h_prev_bo) v = 0.5f * dist_x(rng);
        for (auto& v : h_prev_inj) v = dist_x(rng);

        std::vector<int8_t> dn_c, up_c;
        std::vector<uint16_t> dn_s, up_s, inj_bf16(kHcCount * kHcDim);
        int dn_srow = 0, up_srow = 0;
        std::vector<float> dn_f, up_f, inj_f(kHcCount * kHcDim);
        make_hc8_matrix(kHcLowRank, kHcDim, rng, dn_c, dn_s, dn_srow, dn_f);
        make_hc8_matrix(kHcDim, kHcLowRank, rng, up_c, up_s, up_srow, up_f);
        for (size_t i = 0; i < inj_bf16.size(); ++i) {
            inj_bf16[i] = host_f32_to_bf16(0.15f * dist_x(rng));
            inj_f[i]    = host_bf16_to_f32(inj_bf16[i]);
        }

        // Exact CPU reference for gr_write + gr_read
        std::vector<float> ref_mixed(M * kHiddenSize), ref_inj(M * kHcCount);
        for (int m = 0; m < M; ++m) {
            std::vector<float> xn(kHcDim);
            for (int c = 0; c < kHcCount; ++c) {
                float g = 2.0f * host_sigmoid(h_prev_inj[m * kHcCount + c] * 0.25f);
                double sq = 0.0;
                for (int d = 0; d < kHiddenSize; ++d) {
                    ref_R[(m * kHcCount + c) * kHiddenSize + d] += h_prev_bo[m * kHiddenSize + d] * g;
                    double rv = ref_R[(m * kHcCount + c) * kHiddenSize + d];
                    sq += rv * rv;
                }
                float inv = 1.0f / std::sqrt(static_cast<float>(sq / kHiddenSize) + kRmsEps);
                for (int d = 0; d < kHiddenSize; ++d) {
                    xn[c * kHiddenSize + d] = ref_R[(m * kHcCount + c) * kHiddenSize + d] * inv * h_norm[c * kHiddenSize + d];
                }
            }
            for (int c = 0; c < kHcCount; ++c) {
                double s = 0.0;
                for (int i = 0; i < kHcDim; ++i) s += static_cast<double>(inj_f[c * kHcDim + i]) * xn[i];
                ref_inj[m * kHcCount + c] = static_cast<float>(s);
            }
            std::vector<float> lo(kHcLowRank);
            for (int k = 0; k < kHcLowRank; ++k) {
                double s = 0.0;
                for (int i = 0; i < kHcDim; ++i) s += static_cast<double>(dn_f[k * kHcDim + i]) * xn[i];
                lo[k] = host_silu(static_cast<float>(s) * 0.25f);
            }
            for (int d = 0; d < kHiddenSize; ++d) {
                float sum_c = 0.0f;
                for (int c = 0; c < kHcCount; ++c) {
                    int r = c * kHiddenSize + d;
                    double u = 0.0;
                    for (int k = 0; k < kHcLowRank; ++k) u += static_cast<double>(up_f[r * kHcLowRank + k]) * lo[k];
                    sum_c += xn[r] * host_sigmoid(static_cast<float>(u));
                }
                ref_mixed[m * kHiddenSize + d] = 0.25f * sum_c;
            }
        }

        float *d_norm, *d_prev_bo, *d_prev_inj, *d_mixed, *d_out_inj, *d_tap;
        void *d_dn_c, *d_up_c, *d_inj_b;
        uint16_t *d_dn_s, *d_up_s;
        CHECK_CUDA(cudaMalloc(&d_norm, h_norm.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_prev_bo, h_prev_bo.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_prev_inj, h_prev_inj.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_mixed, M * kHiddenSize * 4));
        CHECK_CUDA(cudaMalloc(&d_out_inj, M * kHcCount * 4));
        CHECK_CUDA(cudaMalloc(&d_tap, M * kDfTapDim * 4));
        CHECK_CUDA(cudaMalloc(&d_dn_c, dn_c.size()));
        CHECK_CUDA(cudaMalloc(&d_dn_s, dn_s.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_up_c, up_c.size()));
        CHECK_CUDA(cudaMalloc(&d_up_s, up_s.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_inj_b, inj_bf16.size() * 2));

        CHECK_CUDA(cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_prev_bo, h_prev_bo.data(), h_prev_bo.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_prev_inj, h_prev_inj.data(), h_prev_inj.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dn_c, dn_c.data(), dn_c.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dn_s, dn_s.data(), dn_s.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_up_c, up_c.data(), up_c.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_up_s, up_s.data(), up_s.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_inj_b, inj_bf16.data(), inj_bf16.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_tap, 0, M * kDfTapDim * 4, stream));

        HcWeights hc{};
        hc.norm_f32  = d_norm;
        hc.down_hc8  = LinearWeight{d_dn_c, d_dn_s, nullptr, 1.0f, TensorDType::HC8, kHcLowRank, kHcDim, dn_srow};
        hc.up_hc8    = LinearWeight{d_up_c, d_up_s, nullptr, 1.0f, TensorDType::HC8, kHcDim, kHcLowRank, up_srow};
        hc.inj_bf16  = LinearWeight{d_inj_b, nullptr, nullptr, 1.0f, TensorDType::BF16, kHcCount, kHcDim, 0};
        hc.has_inject = true;

        // Tap slot #2 (offset 2 * 2048 inside stride 10240)
        launch_hc_read(hc, d_R, d_prev_bo, d_prev_inj, d_mixed, d_out_inj, M, d_workspace, stream,
                       d_tap + 2 * kHiddenSize, kDfTapDim);

        std::vector<float> got_mix(M * kHiddenSize), got_inj(M * kHcCount), got_tap_all(M * kDfTapDim);
        CHECK_CUDA(cudaMemcpyAsync(got_R.data(), d_R, got_R.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_mix.data(), d_mixed, got_mix.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_inj.data(), d_out_inj, got_inj.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_tap_all.data(), d_tap, got_tap_all.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> got_tap2(M * kHiddenSize);
        for (int m = 0; m < M; ++m) {
            std::memcpy(&got_tap2[m * kHiddenSize], &got_tap_all[m * kDfTapDim + 2 * kHiddenSize], kHiddenSize * 4);
        }
        check_err("launch_hc_read fused gr_write -> R_inout", compare_tensors(got_R, ref_R), 1e-6f);
        check_err("launch_hc_read HC8 mixed [68, 2048]", compare_tensors(got_mix, ref_mixed), 2e-3f);
        check_err("launch_hc_read BF16 inject [68, 4]", compare_tensors(got_inj, ref_inj), 2e-5f);
        check_err("launch_hc_read strided DFlash2 tap [68, 10240]", compare_tensors(got_tap2, got_mix), 1e-6f);

        // Also test 0-ULP bit-exact determinism (duplicate batch rows, run-to-run, and M=8 vs M=16 vs M=24 bucket parity)
        // plus M_big = 68 (M >= 48 single-sweep hc_fused_write_norm_inj_f16_kernel + Split-K=8 Tensor Core path)!
        {
            const int M_big = 68;
            std::vector<float> h_R68(M_big * kHcDim), h_bo68(M_big * kHiddenSize), h_pi68(M_big * kHcCount);
            std::vector<float> ref_R68(M_big * kHcDim), ref_mix68(M_big * kHiddenSize), ref_inj68(M_big * kHcCount);
            for (int m = 0; m < M_big; ++m) {
                const int src = m % 12; // tile rows 0..11 cyclically so rows 0..11 and 12..23 are exact duplicates!
                const int t = (h_toks[src] < 0 || h_toks[src] >= V_sub) ? 0 : h_toks[src];
                for (int c = 0; c < kHcCount; ++c) {
                    std::memcpy(&h_R68[(m * kHcCount + c) * kHiddenSize], &emb_f32[t * kHiddenSize], kHiddenSize * 4);
                }
                std::memcpy(&h_bo68[m * kHiddenSize], &h_prev_bo[src * kHiddenSize], kHiddenSize * 4);
                std::memcpy(&h_pi68[m * kHcCount], &h_prev_inj[src * kHcCount], kHcCount * 4);
                std::memcpy(&ref_R68[m * kHcDim], &ref_R[src * kHcDim], kHcDim * 4);
                std::memcpy(&ref_mix68[m * kHiddenSize], &ref_mixed[src * kHiddenSize], kHiddenSize * 4);
                std::memcpy(&ref_inj68[m * kHcCount], &ref_inj[src * kHcCount], kHcCount * 4);
            }
            float *d_R68, *d_bo68, *d_pi68, *d_mix68, *d_inj68;
            CHECK_CUDA(cudaMalloc(&d_R68, h_R68.size() * 4));
            CHECK_CUDA(cudaMalloc(&d_bo68, h_bo68.size() * 4));
            CHECK_CUDA(cudaMalloc(&d_pi68, h_pi68.size() * 4));
            CHECK_CUDA(cudaMalloc(&d_mix68, ref_mix68.size() * 4));
            CHECK_CUDA(cudaMalloc(&d_inj68, ref_inj68.size() * 4));
            CHECK_CUDA(cudaMemcpyAsync(d_R68, h_R68.data(), h_R68.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_bo68, h_bo68.data(), h_bo68.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pi68, h_pi68.data(), h_pi68.size() * 4, cudaMemcpyHostToDevice, stream));
            launch_hc_read(hc, d_R68, d_bo68, d_pi68, d_mix68, d_inj68, M_big, d_workspace, stream);
            std::vector<float> got_R68(M_big * kHcDim), got_mix68(M_big * kHiddenSize), got_inj68(M_big * kHcCount);
            CHECK_CUDA(cudaMemcpyAsync(got_R68.data(), d_R68, got_R68.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_mix68.data(), d_mix68, got_mix68.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_inj68.data(), d_inj68, got_inj68.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            check_err("launch_hc_read M=68 single-sweep gr_write+inj", compare_tensors(got_inj68, ref_inj68), 2e-5f);
            check_err("launch_hc_read M=68 TensorCore HC8 mixed", compare_tensors(got_mix68, ref_mix68), 2e-3f);

            if (!std::getenv("SF_DISABLE_HC_CACHE")) {
                ModelWeights model{};
                model.layers[0].hc_attn = hc;
                GemmWeightCache* cache = nullptr;
                void* scratch = nullptr;
                if (!gemm_init_workspace(model, M_big, &cache, &scratch, nullptr, stream, true) ||
                    !cache->find_projection(hc.down_hc8) || !cache->find_projection(hc.up_hc8)) {
                    std::fprintf(stderr, "HC8 projection cache initialization failed\n");
                    return 1;
                }
                for (int width : {16, 24, M_big}) {
                    std::vector<float> cached(width * kHiddenSize), reference(cached.size());
                    const size_t bytes = cached.size() * sizeof(float);
                    for (bool packed : {false, true}) {
                        CHECK_CUDA(cudaMemcpyAsync(d_R68, h_R68.data(), width * kHcDim * sizeof(float),
                                                   cudaMemcpyHostToDevice, stream));
                        launch_hc_read(hc, d_R68, d_bo68, d_pi68, d_mix68, d_inj68, width,
                                       scratch, stream, nullptr, 0, 0, packed ? cache : nullptr);
                        CHECK_CUDA(cudaMemcpyAsync((packed ? cached : reference).data(), d_mix68,
                                                  bytes, cudaMemcpyDeviceToHost, stream));
                    }
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    check_cond("Cached HC8 vs on-the-fly FP16 HMMA bitwise",
                               std::memcmp(cached.data(), reference.data(), bytes) == 0);
                }
                if (!std::getenv("SF_HC_TF32")) {
                    // M=24 uses the original unfused normalization, staged
                    // down, standalone split reduction and separate up mix.
                    // Compare the same rows at narrow widths, including M=1
                    // with an HMMA reference shape instead of scalar dispatch.
                    const auto ws = gemm_internal::make_workspace_view(scratch);
                    auto snapshot = [&](int rows, const GemmWeightCache* view) {
                        CHECK_CUDA(cudaMemcpyAsync(d_R68, h_R68.data(), rows * kHcDim * sizeof(float),
                                                   cudaMemcpyHostToDevice, stream));
                        const int poison = view ? 0xa5 : 0x5a;
                        CHECK_CUDA(cudaMemsetAsync(d_mix68, poison, rows * kHiddenSize * sizeof(float), stream));
                        CHECK_CUDA(cudaMemsetAsync(d_inj68, poison, rows * kHcCount * sizeof(float), stream));
                        CHECK_CUDA(cudaMemsetAsync(ws.hc_lo, poison, rows * 8 * kHcLowRank * sizeof(float), stream));
                        const bool q8 = launch_hc_read(hc, d_R68, d_bo68, d_pi68, d_mix68, d_inj68,
                                                       rows, scratch, stream, nullptr, 0, 8, view, {}, true);
                        if (!q8) gemm_internal::launch_quantize_q8_1(d_mix68, ws.q8_act, rows, kHiddenSize, stream);
                        // Store a row at a time so the leading narrow rows
                        // can be compared byte-for-byte, including all 8 splits.
                        const size_t stride = sizeof(float) * (kHcDim + 1 + 8 * kHcLowRank + kHiddenSize + kHcCount)
                                            + sizeof(uint16_t) * kHcDim
                                            + sizeof(gemm_internal::SfQ8_1) * (kHiddenSize / 32);
                        std::vector<uint8_t> result(rows * stride);
                        size_t offset = 0;
                        const auto save = [&](const auto* src, int count) {
                            const size_t bytes = count * sizeof(*src);
                            CHECK_CUDA(cudaMemcpy2DAsync(result.data() + offset, stride, src, bytes, bytes, rows,
                                                        cudaMemcpyDeviceToHost, stream));
                            offset += bytes;
                        };
                        save(d_R68, kHcDim);
                        save(ws.f16_act, kHcDim);
                        save(ws.f16_row_scale, 1);
                        for (int s = 0; s < 8; ++s) save(ws.hc_lo + s * rows * kHcLowRank, kHcLowRank);
                        save(d_mix68, kHiddenSize);
                        save(d_inj68, kHcCount);
                        save(ws.q8_act, kHiddenSize / 32);
                        CHECK_CUDA(cudaStreamSynchronize(stream));
                        return result;
                    };
                    const auto raw = snapshot(24, nullptr);
                    for (int width : {1, 4, 5, 6, 8, 9, 10, 12, 15, 16}) {
                        const auto got = snapshot(width, cache);
                        char label[112];
                        std::snprintf(label, sizeof(label), "HC8 M=%d residual, packed, scale, split, mix, injection, Q8 vs M=24 bitwise", width);
                        check_cond(label, std::memcmp(got.data(), raw.data(), got.size()) == 0);
                    }

                    // One BF16 write, a unit-gate update and a final FP32
                    // read. Compare the stored residual against host rounding.
                    auto* side = reinterpret_cast<uint16_t*>(gemm_internal::make_workspace_view(scratch).ple_norm_tmp);
                    const size_t r_bytes = h_R68.size() * sizeof(float);
                    CHECK_CUDA(cudaMemcpyAsync(d_R68, h_R68.data(), r_bytes, cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_pi68, 0, h_pi68.size() * sizeof(float), stream));
                    for (int pass = 0; pass < 3; ++pass) {
                        launch_hc_read(hc, d_R68, pass == 1 ? d_bo68 : nullptr, pass == 1 ? d_pi68 : nullptr,
                                       d_mix68, d_inj68, M_big, scratch, stream, nullptr, 0, 512, cache,
                                       HcPrefillResidual{side, pass == 0, pass == 2});
                    }
                    std::vector<float> restored(h_R68.size()), rounded(h_R68.size());
                    std::vector<float> mix(ref_mix68.size()), reference(mix.size());
                    CHECK_CUDA(cudaMemcpyAsync(restored.data(), d_R68, r_bytes, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(mix.data(), d_mix68, mix.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    launch_hc_read(hc, d_R68, nullptr, nullptr, d_mix68, d_inj68,
                                   M_big, scratch, stream, nullptr, 0, 512, cache);
                    CHECK_CUDA(cudaMemcpyAsync(reference.data(), d_mix68, mix.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_pi68, h_pi68.data(), h_pi68.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    auto bf = [](float x) { return host_bf16_to_f32(host_f32_to_bf16(x)); };
                    for (size_t k = 0; k < rounded.size(); ++k) {
                        const size_t b = k / kHcDim * kHiddenSize + k % kHiddenSize;
                        rounded[k] = bf(bf(h_R68[k]) + h_bo68[b]);
                    }
                    check_err("BF16 prefill HC residual round trip", compare_tensors(restored, rounded), 0.0f);
                    check_err("BF16 prefill HC mix vs restored FP32", compare_tensors(mix, reference), 2e-3f);
                }
                gemm_free_workspace(cache, scratch);
            }

            // 1. Strict 0-ULP (tol = 0.0f!) duplicate-row batch determinism at M=68
            std::vector<float> row0_11(got_mix68.begin(), got_mix68.begin() + 12 * kHiddenSize);
            std::vector<float> row12_23(got_mix68.begin() + 12 * kHiddenSize, got_mix68.begin() + 24 * kHiddenSize);
            check_err("launch_hc_read 0-ULP duplicate-row batch determinism (M=68)", compare_tensors(row0_11, row12_23), 0.0f);

            // 2. Strict 0-ULP (tol = 0.0f!) run-to-run & duplicate-row & M=8 (MTile=1) vs M=24 (MTile=2) bucket parity!
            CHECK_CUDA(cudaMemcpyAsync(d_R68, h_R68.data(), 24 * kHcDim * 4, cudaMemcpyHostToDevice, stream));
            launch_hc_read(hc, d_R68, d_bo68, d_pi68, d_mix68, d_inj68, 24, d_workspace, stream);
            std::vector<float> got_mix24_a(24 * kHiddenSize), got_mix24_b(24 * kHiddenSize), got_mix8(8 * kHiddenSize);
            CHECK_CUDA(cudaMemcpyAsync(got_mix24_a.data(), d_mix68, got_mix24_a.size() * 4, cudaMemcpyDeviceToHost, stream));

            CHECK_CUDA(cudaMemcpyAsync(d_R68, h_R68.data(), 24 * kHcDim * 4, cudaMemcpyHostToDevice, stream));
            launch_hc_read(hc, d_R68, d_bo68, d_pi68, d_mix68, d_inj68, 24, d_workspace, stream);
            CHECK_CUDA(cudaMemcpyAsync(got_mix24_b.data(), d_mix68, got_mix24_b.size() * 4, cudaMemcpyDeviceToHost, stream));

            CHECK_CUDA(cudaMemcpyAsync(d_R68, h_R68.data(), 8 * kHcDim * 4, cudaMemcpyHostToDevice, stream));
            launch_hc_read(hc, d_R68, d_bo68, d_pi68, d_mix68, d_inj68, 8, d_workspace, stream);
            CHECK_CUDA(cudaMemcpyAsync(got_mix8.data(), d_mix68, got_mix8.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> m24_r0_11(got_mix24_a.begin(), got_mix24_a.begin() + 12 * kHiddenSize);
            std::vector<float> m24_r12_23(got_mix24_a.begin() + 12 * kHiddenSize, got_mix24_a.begin() + 24 * kHiddenSize);
            std::vector<float> m24_first8(got_mix24_a.begin(), got_mix24_a.begin() + 8 * kHiddenSize);
            check_err("launch_hc_read 0-ULP run-to-run determinism (M=24)", compare_tensors(got_mix24_a, got_mix24_b), 0.0f);
            check_err("launch_hc_read 0-ULP duplicate-row determinism (M=24)", compare_tensors(m24_r0_11, m24_r12_23), 0.0f);
            check_err("launch_hc_read 0-ULP M=8 (MTile=1) vs M=24 (MTile=2) parity", compare_tensors(got_mix8, m24_first8), 0.0f);

            // Exercise every partially filled up-projection tile and verify
            // that padding lanes cannot affect valid rows or their taps.
            for (int rows : {3, 5, 6, 7, 9, 10, 17}) {
                CHECK_CUDA(cudaMemcpyAsync(d_R68, h_R68.data(), rows * kHcDim * sizeof(float), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_tap, 0, rows * kDfTapDim * sizeof(float), stream));
                launch_hc_read(hc, d_R68, d_bo68, d_pi68, d_mix68, d_inj68, rows, d_workspace, stream,
                               d_tap + 2 * kHiddenSize, kDfTapDim, 8);
                CHECK_CUDA(cudaMemcpy2DAsync(got_tap2.data(), kHiddenSize * sizeof(float), d_tap + 2 * kHiddenSize,
                                             kDfTapDim * sizeof(float), kHiddenSize * sizeof(float), rows,
                                             cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                char label[96];
                std::snprintf(label, sizeof(label), "HC8 partial tile M=%d tap vs M=24 bitwise", rows);
                check_cond(label, std::memcmp(got_tap2.data(), got_mix24_a.data(), rows * kHiddenSize * sizeof(float)) == 0);
            }

            const auto workspace = gemm_internal::make_workspace_view(d_workspace);
            for (int rows : {1, 3, 8, 16, 31, 32}) {
                CHECK_CUDA(cudaMemcpyAsync(d_R68, h_R68.data(), rows * kHcDim * sizeof(float), cudaMemcpyHostToDevice, stream));
                launch_hc_read(hc, d_R68, d_bo68, d_pi68, d_mix68, d_inj68, rows, d_workspace, stream, nullptr, 0, 1);
                std::vector<float> fused(rows * kHcCount), separate(fused.size());
                const size_t bytes = fused.size() * sizeof(float);
                CHECK_CUDA(cudaMemcpyAsync(fused.data(), d_inj68, bytes, cudaMemcpyDeviceToHost, stream));
                gemm_internal::launch_bf16_linear(hc.inj_bf16, workspace.hc_xn, d_inj68, rows, stream, 1);
                CHECK_CUDA(cudaMemcpyAsync(separate.data(), d_inj68, bytes, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                char label[96];
                std::snprintf(label, sizeof(label), "HC8 down + BF16 injection vs standalone M=%d", rows);
                check_cond(label, std::memcmp(fused.data(), separate.data(), bytes) == 0);
            }

            CHECK_CUDA(cudaMemsetAsync(d_R68, 0, 8 * kHcDim * sizeof(float), stream));
            launch_hc_read(hc, d_R68, nullptr, nullptr, d_mix68, nullptr, 8, d_workspace, stream);
            CHECK_CUDA(cudaMemcpyAsync(got_mix8.data(), d_mix68, got_mix8.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            check_cond("HC8 zero row with no injection", std::all_of(got_mix8.begin(), got_mix8.end(), [](float x) { return x == 0.0f; }));

            CHECK_CUDA(cudaFree(d_R68)); CHECK_CUDA(cudaFree(d_bo68)); CHECK_CUDA(cudaFree(d_pi68));
            CHECK_CUDA(cudaFree(d_mix68)); CHECK_CUDA(cudaFree(d_inj68));
        }

        CHECK_CUDA(cudaFree(d_norm)); CHECK_CUDA(cudaFree(d_prev_bo)); CHECK_CUDA(cudaFree(d_prev_inj));
        CHECK_CUDA(cudaFree(d_mixed)); CHECK_CUDA(cudaFree(d_out_inj)); CHECK_CUDA(cudaFree(d_tap));
        CHECK_CUDA(cudaFree(d_dn_c)); CHECK_CUDA(cudaFree(d_dn_s)); CHECK_CUDA(cudaFree(d_up_c));
        CHECK_CUDA(cudaFree(d_up_s)); CHECK_CUDA(cudaFree(d_inj_b));
        CHECK_CUDA(cudaFree(d_emb_w)); CHECK_CUDA(cudaFree(d_toks));
        CHECK_CUDA(cudaFree(d_out_emb)); CHECK_CUDA(cudaFree(d_R));
    }

    // -----------------------------------------------------------------------
    // 4. Fused GPU-Resident NVFP4_BLOCKS MoE + Shared Expert + Static CUDA Graph Test!
    // -----------------------------------------------------------------------
    std::printf("\n[4/7] Fused GPU-Resident NVFP4_BLOCKS MoE (M=1, M=16 Tree, M=64 Prefill + CUDA Graph)...\n");
    {
        // Populate 16 synthetic experts in a 256-expert slab? No: 256 * 1.769 MB = 453 MB (< 768 MiB budget!),
        // OR even faster CPU reference: populate 32 distinct expert blobs and set router rows 32..255 to -50.0f
        // so softmax-256 sums over ALL 256 experts while top-8 routes cleanly among the 32 populated experts (56.6 MB GPU RAM, 0.2s CPU ref)!
        const int kPopExperts = 32;
        std::vector<uint8_t> h_experts(static_cast<size_t>(kPopExperts) * kExpertBlobBytes, 0);
        std::vector<std::vector<float>> ref_gate(kPopExperts), ref_up(kPopExperts), ref_down(kPopExperts);

        for (int e = 0; e < kPopExperts; ++e) {
            float sg = 0.02f, su = 0.02f, sd = 0.02f;
            std::vector<HostNvfp4Blk> bg, bu, bd;
            make_nvfp4_blocks_matrix(kExpertFfSize, kHiddenSize, sg, rng, bg, ref_gate[e]);
            make_nvfp4_blocks_matrix(kExpertFfSize, kHiddenSize, su, rng, bu, ref_up[e]);
            make_nvfp4_blocks_matrix(kHiddenSize, kExpertFfSize, sd, rng, bd, ref_down[e]);

            uint8_t* dst = h_experts.data() + static_cast<size_t>(e) * kExpertBlobBytes;
            std::memcpy(dst, bg.data(), kExpertMatrixBytes);
            std::memcpy(dst + kExpertMatrixBytes, bu.data(), kExpertMatrixBytes);
            std::memcpy(dst + 2 * kExpertMatrixBytes, bd.data(), kExpertMatrixBytes);
            float tail[4] = {sg, su, sd, 0.0f};
            std::memcpy(dst + 3 * kExpertMatrixBytes, tail, 16);
        }

        // Router [256, 2048] BF16 (rows 0..31 active random, rows 32..255 biased negative via first element or small scale)
        std::vector<uint16_t> h_router_bf16(kNumExperts * kHiddenSize, 0);
        std::vector<float> h_router_f32(kNumExperts * kHiddenSize, 0.0f);
        for (int e = 0; e < kNumExperts; ++e) {
            float scale = (e < kPopExperts) ? 0.25f : 0.0f;
            for (int k = 0; k < kHiddenSize; ++k) {
                float v = scale * dist_x(rng);
                h_router_bf16[e * kHiddenSize + k] = host_f32_to_bf16(v);
                h_router_f32[e * kHiddenSize + k]  = host_bf16_to_f32(h_router_bf16[e * kHiddenSize + k]);
            }
        }
        // Make sure x[m, 0] > 0 and router[32..255, 0] = -16.0f so softmax-256 still includes their exp(-16) tail while top-8 stays in 0..31!
        for (int e = kPopExperts; e < kNumExperts; ++e) {
            h_router_bf16[e * kHiddenSize + 0] = host_f32_to_bf16(-12.0f);
            h_router_f32[e * kHiddenSize + 0]  = host_bf16_to_f32(h_router_bf16[e * kHiddenSize + 0]);
        }

        // Shared expert Q6_K + scalar gate BF16
        std::vector<uint16_t> h_sh_inp_bf16(kHiddenSize);
        std::vector<float> h_sh_inp_f32(kHiddenSize);
        for (int k = 0; k < kHiddenSize; ++k) {
            h_sh_inp_bf16[k] = host_f32_to_bf16(0.2f * dist_x(rng));
            h_sh_inp_f32[k]  = host_bf16_to_f32(h_sh_inp_bf16[k]);
        }
        std::vector<HostQ6_K> q6_sg, q6_su, q6_sd;
        std::vector<float> wf_sg, wf_su, wf_sd;
        make_q6_k_matrix(kSharedExpertFfSize, kHiddenSize, rng, q6_sg, wf_sg);
        make_q6_k_matrix(kSharedExpertFfSize, kHiddenSize, rng, q6_su, wf_su);
        make_q6_k_matrix(kHiddenSize, kSharedExpertFfSize, rng, q6_sd, wf_sd);

        const int M_max = 64;
        std::vector<float> hx(M_max * kHiddenSize);
        for (int m = 0; m < M_max; ++m) {
            for (int k = 0; k < kHiddenSize; ++k) hx[m * kHiddenSize + k] = dist_x(rng);
            hx[m * kHiddenSize + 0] = 1.5f; // guarantees router[32..255] logit = -18.0f
        }

        uint8_t* d_exp;
        void *d_router, *d_sh_inp, *d_sg, *d_su, *d_sd;
        float *dx, *dy;
        CHECK_CUDA(cudaMalloc(&d_exp, h_experts.size()));
        CHECK_CUDA(cudaMalloc(&d_router, h_router_bf16.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_sh_inp, h_sh_inp_bf16.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_sg, q6_sg.size() * sizeof(HostQ6_K)));
        CHECK_CUDA(cudaMalloc(&d_su, q6_su.size() * sizeof(HostQ6_K)));
        CHECK_CUDA(cudaMalloc(&d_sd, q6_sd.size() * sizeof(HostQ6_K)));
        constexpr int kRouteRows = 257, kWideRows = 513;
        CHECK_CUDA(cudaMalloc(&dx, kWideRows * kHiddenSize * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dy, kWideRows * kHiddenSize * sizeof(float)));

        CHECK_CUDA(cudaMemcpyAsync(d_exp, h_experts.data(), h_experts.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_router, h_router_bf16.data(), h_router_bf16.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sh_inp, h_sh_inp_bf16.data(), h_sh_inp_bf16.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sg, q6_sg.data(), q6_sg.size() * sizeof(HostQ6_K), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_su, q6_su.data(), q6_su.size() * sizeof(HostQ6_K), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sd, q6_sd.data(), q6_sd.size() * sizeof(HostQ6_K), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, stream));

        MoeLayerWeights moe{};
        moe.router         = LinearWeight{d_router, nullptr, nullptr, 1.0f, TensorDType::BF16, kNumExperts, kHiddenSize, 0};
        moe.experts_base   = d_exp;
        moe.expert_stride  = kExpertBlobBytes;
        moe.shexp_gate_inp = LinearWeight{d_sh_inp, nullptr, nullptr, 1.0f, TensorDType::BF16, 1, kHiddenSize, 0};
        moe.shexp_gate     = LinearWeight{d_sg, nullptr, nullptr, 1.0f, TensorDType::Q6_K, kSharedExpertFfSize, kHiddenSize, 0};
        moe.shexp_up       = LinearWeight{d_su, nullptr, nullptr, 1.0f, TensorDType::Q6_K, kSharedExpertFfSize, kHiddenSize, 0};
        moe.shexp_down     = LinearWeight{d_sd, nullptr, nullptr, 1.0f, TensorDType::Q6_K, kHiddenSize, kSharedExpertFfSize, 0};

        // With no routed experts, compare the cached shared path to three
        // unfused calls, including partial token tiles and the prefill boundary.
        {
            ModelWeights model{};
            auto& shared = model.layers[0].moe;
            shared = moe;
            shared.experts_base = nullptr;
            GemmWeightCache* cache = nullptr;
            void* workspace = nullptr;
            size_t bytes = 0;
            const bool ready = gemm_init_workspace(model, M_max, &cache, &workspace, &bytes, stream);
            bool equal = ready && cache && cache->find_q6k(shared.shexp_down.data);
            if (equal) {
                auto* gate = gemm_internal::make_workspace_view(workspace).moe_shexp_gu;
                for (int rows : {1, 2, 4, 7, 8, 9, 16, 17, 24, 32, 33}) {
                    auto* up = gate + rows * kSharedExpertFfSize;
                    std::vector<float> ref(rows * kHiddenSize), got(ref.size());
                    launch_linear_pair(shared.shexp_gate, gate, shared.shexp_up, up,
                                       dx, rows, cache, workspace, stream);
                    launch_swiglu_f32(gate, up, gate, rows * kSharedExpertFfSize, stream);
                    launch_linear(shared.shexp_down, gate, dy, rows, cache, workspace, stream);
                    const size_t n = ref.size() * sizeof(float);
                    CHECK_CUDA(cudaMemcpyAsync(ref.data(), dy, n, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemsetAsync(dy, 0xff, n, stream));
                    launch_moe_layer(shared, 0, dx, dy, rows, cache, workspace, stream);
                    CHECK_CUDA(cudaMemcpyAsync(got.data(), dy, n, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    equal &= std::memcmp(ref.data(), got.data(), n) == 0;
                }
            }
            check_cond("Cached shared Q6_K SwiGLU and down projection match unfused bitwise", equal);

            // Remove only the router entry to force the original projection,
            // preserving the Q6 slab pack and the rest of the fused route.
            bool exact = ready && cache && cache->find_bf16_swiz(moe.router);
            if (exact) {
                const auto ws = gemm_internal::make_workspace_view(workspace);
                struct Probe {
                    uint32_t logits[16 * kNumExperts];
                    int32_t ids[16 * kNumExpertsUsed];
                    float weights[16 * kNumExpertsUsed], gates[16];
                };
                uint8_t* mask = nullptr;
                CHECK_CUDA(cudaMalloc(&mask, 16));
                for (int rows = 1; rows <= 16; ++rows) {
                    CHECK_CUDA(cudaMemsetAsync(mask, 1, rows, stream));
                    if (rows > 1) CHECK_CUDA(cudaMemsetAsync(mask + rows - 1, 0, 1, stream));
                    auto run = [&](const MoeLayerWeights& layer, int poison) {
                        Probe p{};
                        CHECK_CUDA(cudaMemsetAsync(ws.moe_logits, 0xff, sizeof(p.logits), stream));
                        CHECK_CUDA(cudaMemsetAsync(ws.moe_shexp_scale, poison, sizeof(p.gates), stream));
                        CHECK_CUDA(launch_moe_layer(layer, 0, dx, dy, rows, cache, workspace, stream, mask));
                        auto read = [&](auto* dst, const auto* src, size_t n) {
                            CHECK_CUDA(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, stream));
                        };
                        read(p.logits, ws.moe_logits, sizeof(p.logits));
                        read(p.ids, ws.moe_topk_ids, rows * kNumExpertsUsed * sizeof(int32_t));
                        read(p.weights, ws.moe_topk_w, rows * kNumExpertsUsed * sizeof(float));
                        read(p.gates, ws.moe_shexp_scale, rows * sizeof(float));
                        CHECK_CUDA(cudaStreamSynchronize(stream));
                        return p;
                    };
                    for (bool tie : {false, true}) {
                        if (tie) CHECK_CUDA(cudaMemsetAsync(dx, 0, kHiddenSize * sizeof(float), stream));
                        auto entry = cache->bf16_swiz_map.extract(moe.router.data);
                        const auto ref = run(moe, 0xa5);
                        const auto ref_unstaged = run(shared, 0xa5);
                        cache->bf16_swiz_map.insert(std::move(entry));
                        const auto got = run(moe, 0xff);
                        const auto unstaged = run(shared, 0xff);
                        exact &= std::memcmp(&got, &ref, sizeof(Probe)) == 0;
                        exact &= std::memcmp(&unstaged, &ref_unstaged, sizeof(Probe)) == 0;
                        for (int i = rows * kNumExperts; i < 16 * kNumExperts; ++i)
                            exact &= got.logits[i] == 0xffffffffu;
                        if (tie) {
                            for (int i = 0; i < kNumExpertsUsed; ++i) exact &= got.ids[i] == i;
                            CHECK_CUDA(cudaMemcpyAsync(dx, hx.data(), kHiddenSize * sizeof(float),
                                                       cudaMemcpyHostToDevice, stream));
                        }
                    }
                }
                CHECK_CUDA(cudaFree(mask));
            }
            check_cond("Swizzled BF16 router M=1..16 matches raw logits, ties, scales and padded routes bitwise", exact);

            // Replay the cached router with a different mask each time.
            // Use the raw, separate-gate router as the serial reference.
            if (ready && cache) {
                ScopedFlag router("SF_ROUTER_48"), moe_pdl("SF_MOE_PDL");
                moe_pdl.set("1");
                auto* picks = gemm_internal::make_workspace_view(workspace).moe_topk_w;
                uint8_t* mask = nullptr;
                CHECK_CUDA(cudaMalloc(&mask, M_max));
                bool same = true;
                for (int rows : {1, 4, 7, 8, 16, 64}) {
                    const size_t n = rows * kHiddenSize * sizeof(float);
                    std::vector<float> serial(rows * kHiddenSize), replay(serial.size());
                    cudaGraph_t graph;
                    cudaGraphExec_t exec;
                    router.set("1");
                    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                    CHECK_CUDA(cudaMemsetAsync(picks, 0xff, rows * kNumExpertsUsed * sizeof(float), stream));
                    CHECK_CUDA(cudaMemsetAsync(gemm_internal::make_workspace_view(workspace).moe_shexp_scale,
                                               0xff, rows * sizeof(float), stream));
                    {
                        PdlScope scope(true);
                        CHECK_CUDA(launch_moe_layer(moe, 0, dx, dy, rows, cache, workspace, stream, mask,
                                                    /*scalar_order=*/false, /*capture=*/true));
                        CHECK_CUDA(scope.status());
                    }
                    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
                    router.set("0");
                    auto entry = cache->bf16_swiz_map.extract(moe.router.data);
                    for (int active : {rows, rows / 2, 0, 1}) {
                        CHECK_CUDA(cudaMemsetAsync(mask, 0, rows, stream));
                        if (active) CHECK_CUDA(cudaMemsetAsync(mask + rows - active, 1, active, stream));
                        CHECK_CUDA(launch_moe_layer(moe, 0, dx, dy, rows, cache, workspace, stream, mask));
                        CHECK_CUDA(cudaMemcpyAsync(serial.data(), dy, n, cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaMemsetAsync(dy, 0xff, n, stream));
                        CHECK_CUDA(cudaGraphLaunch(exec, stream));
                        CHECK_CUDA(cudaMemcpyAsync(replay.data(), dy, n, cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaStreamSynchronize(stream));
                        same &= std::memcmp(serial.data(), replay.data(), n) == 0;
                    }
                    cache->bf16_swiz_map.insert(std::move(entry));
                    CHECK_CUDA(cudaGraphExecDestroy(exec));
                    CHECK_CUDA(cudaGraphDestroy(graph));
                }
                CHECK_CUDA(cudaFree(mask));
                check_cond("MoE graph replay matches raw router and separate scalar gate across masks bitwise", same);
            }
            gemm_free_workspace(cache, workspace);
        }

        // Precompute exact CPU reference for all 64 rows
        std::vector<float> ref_all(M_max * kHiddenSize, 0.0f);
        for (int m = 0; m < M_max; ++m) {
            const float* xm = &hx[m * kHiddenSize];
            // Router softmax over ALL 256 -> top-8 -> renorm
            std::vector<float> logits(kNumExperts);
            float max_l = -1e38f;
            for (int e = 0; e < kNumExperts; ++e) {
                double s = 0.0;
                for (int k = 0; k < kHiddenSize; ++k) s += static_cast<double>(h_router_f32[e * kHiddenSize + k]) * xm[k];
                logits[e] = static_cast<float>(s);
                max_l = std::max(max_l, logits[e]);
            }
            std::vector<float> probs(kNumExperts);
            double sum_e = 0.0;
            for (int e = 0; e < kNumExperts; ++e) {
                probs[e] = std::exp(logits[e] - max_l);
                sum_e += probs[e];
            }
            for (int e = 0; e < kNumExperts; ++e) probs[e] = static_cast<float>(probs[e] / sum_e);

            std::vector<int> idx(kNumExperts);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) {
                return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b);
            });
            float sum8 = 0.0f;
            for (int k = 0; k < 8; ++k) sum8 += probs[idx[k]];
            float denom = std::max(sum8, 6.103515625e-5f);

            // Shared expert
            double sh_dot = 0.0;
            for (int k = 0; k < kHiddenSize; ++k) sh_dot += static_cast<double>(h_sh_inp_f32[k]) * xm[k];
            float sh_scale = host_sigmoid(static_cast<float>(sh_dot));
            std::vector<float> sh_g(kSharedExpertFfSize), sh_u(kSharedExpertFfSize), sh_h(kSharedExpertFfSize);
            cpu_gemm_nt(xm, wf_sg.data(), sh_g.data(), 1, kSharedExpertFfSize, kHiddenSize);
            cpu_gemm_nt(xm, wf_su.data(), sh_u.data(), 1, kSharedExpertFfSize, kHiddenSize);
            for (int i = 0; i < kSharedExpertFfSize; ++i) sh_h[i] = host_silu(sh_g[i]) * sh_u[i];
            cpu_gemm_nt(sh_h.data(), wf_sd.data(), &ref_all[m * kHiddenSize], 1, kHiddenSize, kSharedExpertFfSize);
            for (int d = 0; d < kHiddenSize; ++d) ref_all[m * kHiddenSize + d] *= sh_scale;

            // 8 Routed experts
            for (int k = 0; k < 8; ++k) {
                int e = idx[k];
                float w = probs[e] / denom;
                std::vector<float> rg(kExpertFfSize), ru(kExpertFfSize), rh(kExpertFfSize), rd(kHiddenSize);
                cpu_gemm_nt(xm, ref_gate[e].data(), rg.data(), 1, kExpertFfSize, kHiddenSize);
                cpu_gemm_nt(xm, ref_up[e].data(),   ru.data(), 1, kExpertFfSize, kHiddenSize);
                for (int i = 0; i < kExpertFfSize; ++i) rh[i] = host_silu(rg[i]) * ru[i];
                cpu_gemm_nt(rh.data(), ref_down[e].data(), rd.data(), 1, kHiddenSize, kExpertFfSize);
                for (int d = 0; d < kHiddenSize; ++d) ref_all[m * kHiddenSize + d] += w * rd[d];
            }
        }

        std::vector<float> got_m1_on_row0(kHiddenSize);
        for (int M : {1, 8, 16, 64}) {
            launch_moe_layer(moe, 0, dx, dy, M, base_cache, d_workspace, stream);
            std::vector<float> got(M * kHiddenSize), ref_slice(ref_all.begin(), ref_all.begin() + M * kHiddenSize);
            CHECK_CUDA(cudaMemcpyAsync(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            if (M == 1) std::memcpy(got_m1_on_row0.data(), got.data(), kHiddenSize * 4);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "launch_moe_layer NVFP4+Q6K_shexp (<1e-2) M=%d", M);
            check_err(lbl, compare_tensors(got, ref_slice), 9.5e-3f);
            if (M == 16) {
                std::vector<float> got_m16_row0(got.begin(), got.begin() + kHiddenSize);
                check_err("launch_moe_layer M=16 Grouped MMA vs M=1 Direct Parity",
                          compare_tensors(got_m16_row0, got_m1_on_row0), 2e-4f);
            }
        }

        // Capture & replay launch_moe_layer(M=16) inside a static CUDA Graph!
        cudaGraph_t graph;
        cudaGraphExec_t graph_exec;
        CHECK_CUDA(cudaMemsetAsync(dy, 0, 16 * kHiddenSize * 4, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_moe_layer(moe, 0, dx, dy, 16, base_cache, d_workspace, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
        std::vector<float> got_graph(16 * kHiddenSize), ref_16(ref_all.begin(), ref_all.begin() + 16 * kHiddenSize);
        CHECK_CUDA(cudaMemcpyAsync(got_graph.data(), dy, got_graph.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        check_err("launch_moe_layer Static CUDA Graph Capture+Replay M=16", compare_tensors(got_graph, ref_16), 9.5e-3f);
        CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
        CHECK_CUDA(cudaGraphDestroy(graph));

        // Move a fixed token among active and padded rows. Nontrivial
        // logits exercise the mixing weights as well as expert selection.
        {
            const auto view = gemm_internal::make_workspace_view(d_workspace);
            struct Probe {
                float logits[kNumExperts];
                int32_t ids[kNumExpertsUsed];
                float weights[kNumExpertsUsed];
                float hidden[kNumExpertsUsed * kExpertFfSize];
                float routed[kNumExpertsUsed * kHiddenSize];
                float output[kHiddenSize];
            };
            uint8_t* mask = nullptr;
            CHECK_CUDA(cudaMalloc(&mask, M_max));
            auto probe = [&](int rows, int row, bool scalar, bool masked = true) {
                CHECK_CUDA(cudaMemcpyAsync(dx + row * kHiddenSize, hx.data(), kHiddenSize * sizeof(float),
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(mask, 1, rows, stream));
                if (row > 1) CHECK_CUDA(cudaMemsetAsync(mask, 0, row / 2, stream));
                launch_moe_layer(moe, 0, dx, dy, rows, base_cache, d_workspace, stream,
                                 masked ? mask : nullptr, scalar);
                Probe p{};
                auto read = [&](auto& dst, const auto* src) {
                    CHECK_CUDA(cudaMemcpyAsync(dst, src, sizeof(dst), cudaMemcpyDeviceToHost, stream));
                };
                read(p.logits, view.moe_logits + row * kNumExperts);
                read(p.ids, view.moe_topk_ids + row * kNumExpertsUsed);
                read(p.weights, view.moe_topk_w + row * kNumExpertsUsed);
                // Scalar order fuses the down projection and the final sum.
                if (scalar || !masked) {
                    read(p.hidden, view.moe_routed_interm + row * kNumExpertsUsed * kExpertFfSize);
                } else {
                    read(p.routed, view.moe_routed_down + row * kNumExpertsUsed * kHiddenSize);
                }
                read(p.output, dy + row * kHiddenSize);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                return p;
            };
            for (bool scalar : {false, true}) {
                const Probe reference = scalar ? probe(1, 0, false, false) : probe(8, 0, false);
                bool equal = true;
                for (int rows : {1, 2, 4, 5, 8, 12, 16, 24, 32, 48, 64}) {
                    const Probe p = probe(rows, rows - 1, scalar);
                    equal &= std::memcmp(&reference, &p, sizeof(p)) == 0;
                }
                check_cond(scalar ? "MoE scalar order matches unmasked M=1 bitwise across widths"
                                  : "MoE masked router, routes and output match M=8 bitwise across widths", equal);
            }
            CHECK_CUDA(cudaFree(mask));
        }

        // Compare the wide router against the general two-term BF16
        // projection at both dispatch boundaries and on a partial tile.
        {
            MoeLayerWeights router_only{};
            router_only.router = moe.router;
            auto* logits = gemm_internal::make_workspace_view(d_workspace).moe_logits;
            for (int i = 0; i < kRouteRows; i += M_max) {
                const auto bytes = std::min(M_max, kRouteRows - i) * kHiddenSize * sizeof(float);
                CHECK_CUDA(cudaMemcpyAsync(dx + i * kHiddenSize, hx.data(), bytes, cudaMemcpyHostToDevice, stream));
            }
            bool exact = true;
            for (int rows : {65, 256, kRouteRows}) {
                std::vector<float> expected(rows * kNumExperts), actual(expected.size());
                const auto bytes = expected.size() * sizeof(float);
                launch_linear(moe.router, dx, dy, rows, base_cache, d_workspace, stream);
                CHECK_CUDA(cudaMemcpyAsync(expected.data(), dy, bytes, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(launch_moe_layer(router_only, 0, dx, dy, rows, base_cache, d_workspace, stream));
                CHECK_CUDA(cudaMemcpyAsync(actual.data(), logits, bytes, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                exact &= std::memcmp(expected.data(), actual.data(), bytes) == 0;
            }
            check_cond("Wide BF16 MoE router logits match the generic projection bitwise", exact);
        }

        // Tied logits force all rows through the same eight experts.
        // Exercise partial-sum buffer reuse and a one-row final wide tile.
        CHECK_CUDA(cudaMemsetAsync(d_router, 0, h_router_bf16.size() * 2, stream));
        MoeLayerWeights tied{};
        tied.router = moe.router;
        tied.experts_base = d_exp;
        tied.expert_stride = kExpertBlobBytes;
        const auto ws = gemm_internal::make_workspace_view(d_workspace);
        std::vector<float> duplicate(kWideRows * kHiddenSize);
        for (int i = 0; i < kWideRows; ++i)
            std::copy_n(hx.data(), kHiddenSize, duplicate.data() + i * kHiddenSize);
        CHECK_CUDA(cudaMemcpyAsync(dx, duplicate.data(), duplicate.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        for (int rows : {24, 129, kRouteRows}) {
            launch_moe_layer(tied, 0, dx, dy, rows, base_cache, d_workspace, stream);
            std::vector<float> out(rows * kHiddenSize);
            std::vector<int32_t> ids(rows * kNumExpertsUsed);
            CHECK_CUDA(cudaMemcpyAsync(out.data(), dy, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ids.data(), ws.moe_topk_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            bool exact = true, nonzero = false;
            for (size_t i = 0; i < ids.size(); ++i) exact &= ids[i] == static_cast<int>(i % kNumExpertsUsed);
            for (int i = 0; i < kHiddenSize; ++i) {
                exact &= std::isfinite(out[i]);
                nonzero |= out[i] != 0.0f;
            }
            for (int i = 1; i < rows; ++i)
                exact &= std::memcmp(out.data(), out.data() + i * kHiddenSize, kHiddenSize * sizeof(float)) == 0;
            char label[96];
            std::snprintf(label, sizeof(label), "MoE ties and duplicate rows M=%d", rows);
            check_cond(label, exact && nonzero);
        }

        // Exact one-hot router logits keep the routing and mixing weights
        // fixed when a batch changes size. Four experts see every token.
        // The other four cycle among seven groups, including short tails.
        std::fill(h_router_bf16.begin(), h_router_bf16.end(), 0);
        for (int e = 0; e < kPopExperts; ++e) {
            const int col = e < 8 ? 0 : 1 + (e - 8) / 4;
            h_router_bf16[e * kHiddenSize + col] = host_f32_to_bf16(e < 4 ? 3.0f : e < 8 ? 1.0f : 2.0f);
        }
        for (int i = 0; i < kWideRows; ++i) {
            const int pattern = i % 16;
            float* row = duplicate.data() + i * kHiddenSize;
            std::copy_n(hx.data() + pattern * kHiddenSize, kHiddenSize, row);
            std::fill_n(row, 7, 0.0f);
            row[0] = row[pattern % 7] = 1.0f;
        }
        CHECK_CUDA(cudaMemcpyAsync(d_router, h_router_bf16.data(), h_router_bf16.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(dx, duplicate.data(), duplicate.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        auto routed = [&](int rows, const uint8_t* active = nullptr) {
            launch_moe_layer(tied, 0, dx, dy, rows, base_cache, d_workspace, stream, active);
            std::vector<float> y(rows * kHiddenSize);
            CHECK_CUDA(cudaMemcpyAsync(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            return y;
        };
        const auto decode = routed(16);
        uint8_t* d_mask = nullptr;
        CHECK_CUDA(cudaMalloc(&d_mask, 64));
        std::vector<uint8_t> mask(64);
        bool masked_exact = true;
        for (int rows : {3, 5, 6, 10, 16, 64}) for (int period : {5, 1}) {
            for (int i = 0; i < 64; ++i) mask[i] = i % period != 0;
            CHECK_CUDA(cudaMemcpyAsync(d_mask, mask.data(), mask.size(), cudaMemcpyHostToDevice, stream));
            const auto y = routed(rows, d_mask);
            for (int i = 0; i < rows; ++i) {
                const float* row = y.data() + i * kHiddenSize;
                if (mask[i]) {
                    masked_exact &= std::memcmp(row, decode.data() + (i % 16) * kHiddenSize, kHiddenSize * sizeof(float)) == 0;
                } else {
                    masked_exact &= std::all_of(row, row + kHiddenSize, [](float x) { return x == 0.0f; });
                }
            }
        }
        CHECK_CUDA(cudaFree(d_mask));
        check_cond("MoE masked M=3..64 matches M=16 bitwise, including an empty route table", masked_exact);
        const auto wide = routed(kRouteRows);
        bool prefill_exact = true;
        for (int rows : {25, 60, 128, 129, 256}) {
            const auto y = routed(rows);
            prefill_exact &= std::memcmp(y.data(), wide.data(), y.size() * sizeof(float)) == 0;
        }
        check_cond("MoE two-term NVFP4 mixed routes M=25..256 match M=257 bitwise", prefill_exact);

        // Read the FP32 down vectors and rerun the same 16 input patterns
        // across the long-prefill dispatch boundary, including a tail row.
        {
            routed(kRouteRows);
            constexpr int pairs = 16 * kNumExpertsUsed;
            std::vector<float> weights(pairs), down(pairs * kHiddenSize);
            CHECK_CUDA(cudaMemcpy(weights.data(), ws.moe_topk_w, weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(down.data(), ws.moe_routed_down, down.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const bool bf16 = !std::getenv("SF_DISABLE_MOE_BF16");
            std::vector<float> expected(16 * kHiddenSize);
            for (int p = 0; p < pairs; ++p) {
                for (int d = 0; d < kHiddenSize; ++d) {
                    float x = down[p * kHiddenSize + d];
                    if (bf16) x = host_bf16_to_f32(host_f32_to_bf16(x));
                    auto& sum = expected[(p / kNumExpertsUsed) * kHiddenSize + d];
                    sum = std::fma(weights[p], x, sum);
                }
            }
            const auto large = routed(kWideRows);
            bool exact = true;
            for (int i = 0; i < kWideRows; ++i) {
                exact &= std::memcmp(large.data() + i * kHiddenSize, expected.data() + (i % 16) * kHiddenSize,
                                     kHiddenSize * sizeof(float)) == 0;
            }
            check_cond("MoE long prefill matches host down-storage conversion and FP32 combine", exact);
        }

        CHECK_CUDA(cudaFree(d_exp)); CHECK_CUDA(cudaFree(d_router)); CHECK_CUDA(cudaFree(d_sh_inp));
        CHECK_CUDA(cudaFree(d_sg)); CHECK_CUDA(cudaFree(d_su)); CHECK_CUDA(cudaFree(d_sd));
        CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(dy));
    }

    // -----------------------------------------------------------------------
    // 5. Layer-1 PLE Speculative Tree Verification vs Sequential Step-by-Step Parity!
    // -----------------------------------------------------------------------
    std::printf("\n[5/7] Layer-1 PLE (IQ4_NL 16-Head 3-Gram EOS=248044 Cut + Speculative Tree vs Sequential Parity)...\n");
    {
        // Build a compact 4096-row IQ4_NL table (ple.table_rows = 4096 wraps hash % table_rows cleanly!)
        const uint64_t kTestPleRows = 4096;
        std::vector<HostIq4Nl> h_table(kTestPleRows * 4);
        std::uniform_real_distribution<float> dist_pd(0.001f, 0.01f);
        std::uniform_int_distribution<int> dist_b(0, 255);
        for (auto& blk : h_table) {
            blk.d = host_f32_to_fp16(dist_pd(rng));
            for (int j = 0; j < 16; ++j) blk.qs[j] = static_cast<uint8_t>(dist_b(rng));
        }

        std::vector<uint16_t> h_pkey(kHcDim * kHiddenSize), h_pval(kHiddenSize * kHiddenSize), h_pconv(kHcDim * 4);
        std::vector<float> h_nk(kHcDim), h_nq(kHcDim), h_nc(kHcDim);
        for (auto& b : h_pkey)  b = host_f32_to_bf16(0.08f * dist_x(rng));
        for (auto& b : h_pval)  b = host_f32_to_bf16(0.08f * dist_x(rng));
        for (auto& h : h_pconv) h = host_f32_to_fp16(0.25f * dist_x(rng));
        for (int i = 0; i < kHcDim; ++i) {
            h_nk[i] = 0.9f + 0.1f * dist_x(rng);
            h_nq[i] = 0.9f + 0.1f * dist_x(rng);
            h_nc[i] = 0.9f + 0.1f * dist_x(rng);
        }

        uint8_t* d_table;
        void *d_pkey, *d_pval;
        uint16_t* d_pconv;
        float *d_nk, *d_nq, *d_nc;
        CHECK_CUDA(cudaMalloc(&d_table, h_table.size() * sizeof(HostIq4Nl)));
        CHECK_CUDA(cudaMalloc(&d_pkey, h_pkey.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_pval, h_pval.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_pconv, h_pconv.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_nk, h_nk.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_nq, h_nq.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_nc, h_nc.size() * 4));

        CHECK_CUDA(cudaMemcpyAsync(d_table, h_table.data(), h_table.size() * sizeof(HostIq4Nl), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pkey, h_pkey.data(), h_pkey.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pval, h_pval.data(), h_pval.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pconv, h_pconv.data(), h_pconv.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nk, h_nk.data(), h_nk.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nq, h_nq.data(), h_nq.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nc, h_nc.data(), h_nc.size() * 4, cudaMemcpyHostToDevice, stream));

        PleLayerWeights ple{};
        ple.table_iq4nl = d_table;
        ple.table_rows  = kTestPleRows;
        ple.ple_key     = LinearWeight{d_pkey, nullptr, nullptr, 1.0f, TensorDType::BF16, kHcDim, kHiddenSize, 0};
        ple.ple_value   = LinearWeight{d_pval, nullptr, nullptr, 1.0f, TensorDType::BF16, kHiddenSize, kHiddenSize, 0};
        ple.norm_key    = d_nk;
        ple.norm_query  = d_nq;
        ple.norm_conv   = d_nc;
        ple.conv1d_f16  = d_pconv;

        // Build a 7-node branching tree (+ 1 inactive padded row = 8 rows):
        //   0 (root, parent=-1, tok=101, prev2={248044, 55} -> tests EOS=248044 cut!)
        //   Branch A: 1 (p=0, tok=102) -> 3 (p=1, tok=103) -> 5 (p=3, tok=248044) -> 6 (p=5, tok=105) [winning 5-tok path: 0,1,3,5,6!]
        //   Branch B: 2 (p=0, tok=999) -> 4 (p=2, tok=888) [rejected draft branch!]
        //   Row 7: padded inactive row (active=0)
        const int M_tree = 8;
        std::vector<int32_t> tree_toks   = {101, 102, 999, 103, 888, 248044, 105, -1};
        std::vector<int32_t> tree_parent = {-1,  0,   0,   1,   2,   3,      5,   -1};
        std::vector<uint8_t> tree_active = {1,   1,   1,   1,   1,   1,      1,    0};
        std::vector<int32_t> tree_prev2  = {
            248044, 55,    // node 0
            55,     101,   // node 1
            55,     101,   // node 2
            101,    102,   // node 3
            101,    999,   // node 4
            102,    103,   // node 5
            103,    248044,// node 6 (newest predecessor is EOS 248044 -> cuts both c1 and c2 to 248044!)
            -1,     -1     // node 7 (inactive)
        };
        std::vector<int32_t> win_indices = {0, 1, 3, 5, 6}; // 5 accepted tokens!

        std::vector<float> init_hist(kHcDim * kPleHistoryRows), init_R_nodes(M_tree * kHcDim);
        for (auto& v : init_hist) v = 0.4f * dist_x(rng);
        for (auto& v : init_R_nodes) v = dist_x(rng);

        float *d_hist_tree, *d_hist_seq, *d_R_tree, *d_R_seq, *d_norm_stage;
        int32_t *d_t_toks, *d_t_par, *d_t_prev2, *d_acc_idx, *d_n_acc;
        uint8_t *d_t_act;
        CHECK_CUDA(cudaMalloc(&d_hist_tree, init_hist.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_hist_seq,  init_hist.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_R_tree,    init_R_nodes.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_R_seq,     kHcDim * 4));
        CHECK_CUDA(cudaMalloc(&d_norm_stage, M_tree * kHcDim * 4));
        CHECK_CUDA(cudaMalloc(&d_t_toks,    M_tree * 4));
        CHECK_CUDA(cudaMalloc(&d_t_par,     M_tree * 4));
        CHECK_CUDA(cudaMalloc(&d_t_prev2,   M_tree * 2 * 4));
        CHECK_CUDA(cudaMalloc(&d_t_act,     M_tree));
        CHECK_CUDA(cudaMalloc(&d_acc_idx,   win_indices.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_n_acc,     4));

        CHECK_CUDA(cudaMemcpyAsync(d_hist_tree, init_hist.data(), init_hist.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_hist_seq,  init_hist.data(), init_hist.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_R_tree,    init_R_nodes.data(), init_R_nodes.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_t_toks,    tree_toks.data(), M_tree * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_t_par,     tree_parent.data(), M_tree * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_t_prev2,   tree_prev2.data(), M_tree * 2 * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_t_act,     tree_active.data(), M_tree, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_acc_idx,   win_indices.data(), win_indices.size() * 4, cudaMemcpyHostToDevice, stream));
        int32_t h_n_acc = static_cast<int32_t>(win_indices.size());
        CHECK_CUDA(cudaMemcpyAsync(d_n_acc, &h_n_acc, 4, cudaMemcpyHostToDevice, stream));

        // Run Speculative Tree PLE (M=8 in 1 shot, keeping d_hist_tree clean, then device-side launch_ple_commit!)
        launch_ple_layer1(ple, d_t_toks, d_t_prev2, d_t_par, nullptr,
                          d_R_tree, d_hist_tree, d_norm_stage, M_tree, d_workspace, stream, d_t_act);
        launch_ple_commit(d_hist_tree, 0, d_norm_stage, d_acc_idx, d_n_acc, -1, stream);

        // Run 5-step Sequential M=1 Autoregressive Decode along winning path {0, 1, 3, 5, 6}
        std::vector<float> seq_R_out(win_indices.size() * kHcDim);
        for (size_t step = 0; step < win_indices.size(); ++step) {
            int node = win_indices[step];
            CHECK_CUDA(cudaMemcpyAsync(d_R_seq, &init_R_nodes[node * kHcDim], kHcDim * 4, cudaMemcpyHostToDevice, stream));
            launch_ple_layer1(ple, d_t_toks + node, d_t_prev2 + node * 2, nullptr, nullptr,
                              d_R_seq, d_hist_seq, nullptr, 1, d_workspace, stream, nullptr);
            CHECK_CUDA(cudaMemcpyAsync(&seq_R_out[step * kHcDim], d_R_seq, kHcDim * 4, cudaMemcpyDeviceToHost, stream));
        }

        std::vector<float> tree_R_all(M_tree * kHcDim), tree_R_win(win_indices.size() * kHcDim);
        std::vector<float> hist_tree_got(init_hist.size()), hist_seq_got(init_hist.size());
        CHECK_CUDA(cudaMemcpyAsync(tree_R_all.data(), d_R_tree, tree_R_all.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(hist_tree_got.data(), d_hist_tree, hist_tree_got.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(hist_seq_got.data(), d_hist_seq, hist_seq_got.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        for (size_t step = 0; step < win_indices.size(); ++step) {
            std::memcpy(&tree_R_win[step * kHcDim], &tree_R_all[win_indices[step] * kHcDim], kHcDim * 4);
        }
        // Note: Tree M=8 uses 17-bit BF16 Tensor Core for ple_key/ple_value while M=1 uses FP32*BF16 GEMV -> matches within < 3e-5!
        check_err("launch_ple_layer1 Speculative Tree vs M=1 R_out", compare_tensors(tree_R_win, seq_R_out), 5e-5f);
        check_err("launch_ple_commit O(1) History vs M=1 History", compare_tensors(hist_tree_got, hist_seq_got), 5e-5f);

        // Verify inactive padded row 7 was untouched!
        std::vector<float> row7_got(tree_R_all.begin() + 7 * kHcDim, tree_R_all.end());
        std::vector<float> row7_ref(init_R_nodes.begin() + 7 * kHcDim, init_R_nodes.end());
        check_err("launch_ple_layer1 Inactive Padded Row Untouched", compare_tensors(row7_got, row7_ref), 0.0f);

        CHECK_CUDA(cudaFree(d_table)); CHECK_CUDA(cudaFree(d_pkey)); CHECK_CUDA(cudaFree(d_pval));
        CHECK_CUDA(cudaFree(d_pconv)); CHECK_CUDA(cudaFree(d_nk)); CHECK_CUDA(cudaFree(d_nq)); CHECK_CUDA(cudaFree(d_nc));
        CHECK_CUDA(cudaFree(d_hist_tree)); CHECK_CUDA(cudaFree(d_hist_seq)); CHECK_CUDA(cudaFree(d_R_tree));
        CHECK_CUDA(cudaFree(d_R_seq)); CHECK_CUDA(cudaFree(d_norm_stage)); CHECK_CUDA(cudaFree(d_t_toks));
        CHECK_CUDA(cudaFree(d_t_par)); CHECK_CUDA(cudaFree(d_t_prev2)); CHECK_CUDA(cudaFree(d_t_act));
        CHECK_CUDA(cudaFree(d_acc_idx)); CHECK_CUDA(cudaFree(d_n_acc));
    }

    // -----------------------------------------------------------------------
    // 6. LM-Head Logits / Argmax / Top-16 Logprobs + DFlash2 Candidate Selector
    // -----------------------------------------------------------------------
    std::printf("\n[6/7] LM-Head (Logits, Zero-DRAM Argmax, Top-16 Log-Softmax) & DFlash2 Bilinear Selector...\n");
    {
        const int V_test = 4096, M = 8, K_top = 16, K_wide = 32;
        std::vector<HostQ8_0> head_q8;
        std::vector<float> head_f32;
        make_q8_0_matrix(V_test, kHiddenSize, rng, head_q8, head_f32);

        std::vector<float> hx(M * kHiddenSize);
        for (auto& v : hx) v = dist_x(rng);

        void* d_hw;
        float *dx, *d_logits, *d_top_lp;
        int32_t *d_argmax, *d_top_ids;
        CHECK_CUDA(cudaMalloc(&d_hw, head_q8.size() * sizeof(HostQ8_0)));
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_logits, M * V_test * 4));
        CHECK_CUDA(cudaMalloc(&d_argmax, M * 4));
        CHECK_CUDA(cudaMalloc(&d_top_ids, M * K_wide * 4));
        CHECK_CUDA(cudaMalloc(&d_top_lp, M * K_wide * 4));
        CHECK_CUDA(cudaMemcpyAsync(d_hw, head_q8.data(), head_q8.size() * sizeof(HostQ8_0), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice, stream));

        ModelWeights head_mw{};
        head_mw.lm_head = LinearWeight{d_hw, nullptr, nullptr, 1.0f, TensorDType::Q8_0, V_test, kHiddenSize, 0};
        GemmWeightCache* h_cache = nullptr;
        void* h_ws = nullptr;
        size_t h_ws_sz = 0;
        CHECK_CUDA(cudaStreamSynchronize(stream));
        gemm_init_workspace(head_mw, 64, &h_cache, &h_ws, &h_ws_sz, stream);

        launch_lm_head_logits(head_mw.lm_head, dx, d_logits, M, h_cache, h_ws, stream);
        launch_lm_head_argmax(head_mw.lm_head, dx, d_argmax, M, h_cache, h_ws, stream);
        launch_lm_head_topk_logprobs(head_mw.lm_head, dx, d_top_ids, d_top_lp, M, K_top, h_cache, h_ws, stream);

        std::vector<float> got_logits(M * V_test), ref_logits(M * V_test), got_lp(M * K_top), ref_lp(M * K_top);
        std::vector<int32_t> got_arg(M), got_ids(M * K_top);
        CHECK_CUDA(cudaMemcpyAsync(got_logits.data(), d_logits, got_logits.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_arg.data(), d_argmax, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_ids.data(), d_top_ids, got_ids.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_lp.data(), d_top_lp, got_lp.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cpu_gemm_nt(hx.data(), head_f32.data(), ref_logits.data(), M, V_test, kHiddenSize);
        check_err("launch_lm_head_logits sm_121a m16n8k32 [8, 4096]", compare_tensors(got_logits, ref_logits), 4e-3f);

        bool arg_match = true, topk_id_match = true;
        for (int m = 0; m < M; ++m) {
            // Compare fused block-argmax & fused block-topk against the EXACT GPU m16n8k32 logits!
            const float* gl = &got_logits[m * V_test];
            std::vector<int> ord(V_test);
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + K_top, ord.end(), [&](int a, int b) {
                return (gl[a] != gl[b]) ? (gl[a] > gl[b]) : (a < b);
            });
            if (got_arg[m] != ord[0]) arg_match = false;
            float mx = gl[ord[0]];
            double se = 0.0;
            for (int v = 0; v < V_test; ++v) se += std::exp(gl[v] - mx);
            float lse = mx + static_cast<float>(std::log(se));
            for (int k = 0; k < K_top; ++k) {
                if (got_ids[m * K_top + k] != ord[k]) topk_id_match = false;
                ref_lp[m * K_top + k] = gl[ord[k]] - lse;
            }
        }
        check_cond("launch_lm_head_argmax 100% exact token match", arg_match);
        check_cond("launch_lm_head_topk_logprobs 100% exact Top-16 IDs", topk_id_match);
        check_err("launch_lm_head_topk_logprobs exact Log-Softmax", compare_tensors(got_lp, ref_lp), 1e-5f);

        // DFlash2 Bilinear Candidate Selector (D1 = 7, top_k = 16, rank = 256)
        const int D1 = 7;
        std::vector<uint16_t> h_pred(V_test * kDfRank), h_succ(V_test * kDfRank);
        std::vector<float> h_sel_h(D1 * kDfRank);
        for (auto& b : h_pred) b = host_f32_to_bf16(0.4f * dist_x(rng));
        for (auto& b : h_succ) b = host_f32_to_bf16(0.4f * dist_x(rng));
        for (auto& v : h_sel_h) v = dist_x(rng);
        int32_t anchors[8] = {42, 0, 0, 0, 19, 0, 0, 0};

        uint16_t *d_pred, *d_succ;
        float *d_sel_h, *d_conf_a, *d_conf_b, *d_pairs;
        int32_t *d_anchor, *d_draft_a, *d_draft_b;
        CHECK_CUDA(cudaMalloc(&d_pred, h_pred.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_succ, h_succ.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_sel_h, h_sel_h.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(anchors)));
        CHECK_CUDA(cudaMalloc(&d_draft_a, D1 * 4));
        CHECK_CUDA(cudaMalloc(&d_draft_b, D1 * 4));
        CHECK_CUDA(cudaMalloc(&d_conf_a, D1 * 4));
        CHECK_CUDA(cudaMalloc(&d_conf_b, D1 * 4));
        CHECK_CUDA(cudaMalloc(&d_pairs, D1 * K_wide * K_wide * 4));

        CHECK_CUDA(cudaMemcpyAsync(d_pred, h_pred.data(), h_pred.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_succ, h_succ.data(), h_succ.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sel_h, h_sel_h.data(), h_sel_h.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_anchor, anchors, sizeof(anchors), cudaMemcpyHostToDevice, stream));

        // Test BOTH with d_out_pair_scores != nullptr AND d_out_pair_scores == nullptr!
        launch_df_candidate_select(d_anchor, d_top_ids, d_top_lp, d_sel_h, d_pred, d_succ,
                                   D1, K_top, kDfRank, d_draft_a, d_conf_a, d_pairs, stream);
        launch_df_candidate_select(d_anchor, d_top_ids, d_top_lp, d_sel_h, d_pred, d_succ,
                                   D1, K_top, kDfRank, d_draft_b, d_conf_b, nullptr, stream);

        std::vector<int32_t> got_da(D1), got_db(D1), ref_d(D1);
        std::vector<float> got_ca(D1), got_cb(D1), ref_c(D1);
        CHECK_CUDA(cudaMemcpyAsync(got_da.data(), d_draft_a, D1 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_db.data(), d_draft_b, D1 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_ca.data(), d_conf_a, D1 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_cb.data(), d_conf_b, D1 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int32_t cur_prev = anchors[0];
        for (int p = 0; p < D1; ++p) {
            std::vector<float> sc(K_top);
            int best_k = 0;
            for (int k = 0; k < K_top; ++k) {
                int32_t cid = got_ids[p * K_top + k];
                float dot = 0.0f;
                for (int r = 0; r < kDfRank; ++r) {
                    float ph = host_bf16_to_f32(h_pred[cur_prev * kDfRank + r]) * h_sel_h[p * kDfRank + r];
                    dot += ph * host_bf16_to_f32(h_succ[cid * kDfRank + r]);
                }
                sc[k] = got_lp[p * K_top + k] + dot;
                if (sc[k] > sc[best_k]) best_k = k;
            }
            float z = 0.0f;
            for (int k = 0; k < K_top; ++k) z += std::exp(sc[k] - sc[best_k]);
            ref_d[p] = got_ids[p * K_top + best_k];
            ref_c[p] = 1.0f / z;
            cur_prev = ref_d[p];
        }
        check_cond("launch_df_candidate_select exact greedy path (pair & direct)", got_da == ref_d && got_db == ref_d);
        check_cond("DFlash2 confidence bitwise vs direct walk",
                   std::memcmp(got_ca.data(), got_cb.data(), got_ca.size() * sizeof(float)) == 0);
        check_err("launch_df_candidate_select softmax confidence", compare_tensors(got_ca, ref_c), 1e-5f);

        // Reuse six positions as two blocks with different anchor tokens.
        constexpr int steps = 3, slots = 2, total = steps * slots;
        std::vector<float> single_pairs(total * K_top * K_top), batched_pairs(single_pairs.size());
        for (int s = 0; s < slots; ++s) {
            const int row = s * steps;
            launch_df_candidate_select(d_anchor + s * (steps + 1), d_top_ids + row * K_top,
                d_top_lp + row * K_top, d_sel_h + row * kDfRank, d_pred, d_succ, steps, K_top, kDfRank,
                d_draft_a + row, d_conf_a + row, d_pairs + row * K_top * K_top, stream);
        }
        CHECK_CUDA(cudaMemcpyAsync(single_pairs.data(), d_pairs, single_pairs.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemsetAsync(d_pairs, 0xff, single_pairs.size() * 4, stream));
        launch_df_candidate_select(d_anchor, d_top_ids, d_top_lp, d_sel_h, d_pred, d_succ, steps, K_top, kDfRank,
                                   d_draft_b, d_conf_b, d_pairs, stream, slots);
        CHECK_CUDA(cudaMemcpyAsync(batched_pairs.data(), d_pairs, batched_pairs.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_da.data(), d_draft_a, total * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_db.data(), d_draft_b, total * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_ca.data(), d_conf_a, total * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_cb.data(), d_conf_b, total * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        check_cond("DFlash2 independent anchors, pairs and walks agree with two separate selectors",
                   single_pairs == batched_pairs && std::equal(got_da.begin(), got_da.begin() + total, got_db.begin()) &&
                   std::equal(got_ca.begin(), got_ca.begin() + total, got_cb.begin()));

        check_joint_head(head_mw.lm_head, dx, 7, 32, 8, h_cache, h_ws, stream);
        check_joint_head(head_mw.lm_head, dx, 7, 16, 4, nullptr, h_ws, stream);

        // With zero log probabilities, the unsteered pair scores are the
        // exact bilinear terms. Recover them once and check all four weights.
        launch_lm_head_topk_logprobs(head_mw.lm_head, dx, d_top_ids, d_top_lp, M, K_wide, h_cache, h_ws, stream);
        std::vector<float> full_lp(M * K_wide), raw(D1 * K_wide * K_wide), weighted(raw.size());
        CHECK_CUDA(cudaMemcpyAsync(full_lp.data(), d_top_lp, full_lp.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemsetAsync(d_top_lp, 0, full_lp.size() * 4, stream));
        launch_df_candidate_select(d_anchor, d_top_ids, d_top_lp, d_sel_h, d_pred, d_succ, D1, K_wide,
                                   kDfRank, nullptr, nullptr, d_pairs, stream);
        CHECK_CUDA(cudaMemcpyAsync(raw.data(), d_pairs, raw.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpyAsync(d_top_lp, full_lp.data(), full_lp.size() * 4, cudaMemcpyHostToDevice, stream));
        bool selector_ok = true;
        for (int q = 0; q <= 4; ++q) {
            launch_df_candidate_select(d_anchor, d_top_ids, d_top_lp, d_sel_h, d_pred, d_succ, D1, K_wide,
                                       kDfRank, d_draft_a, d_conf_a, d_pairs, stream, 1, q);
            launch_df_candidate_select(d_anchor, d_top_ids, d_top_lp, d_sel_h, d_pred, d_succ, D1, K_wide,
                                       kDfRank, d_draft_b, d_conf_b, nullptr, stream, 1, q);
            CHECK_CUDA(cudaMemcpyAsync(weighted.data(), d_pairs, weighted.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_da.data(), d_draft_a, D1 * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_db.data(), d_draft_b, D1 * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_ca.data(), d_conf_a, D1 * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_cb.data(), d_conf_b, D1 * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            selector_ok &= got_da == got_db && got_ca == got_cb;
            for (int i = 0; i < int(raw.size()); ++i) {
                const int p = i / (K_wide * K_wide);
                volatile float edge = raw[i] * (p ? 1.f : 1.f - q * 0.25f);
                selector_ok &= weighted[i] == full_lp[p * K_wide + i % K_wide] + edge;
            }
        }
        check_cond("Top-32 selector p0 edge weighting, every pair and direct walk bitwise", selector_ok);

        gemm_free_workspace(h_cache, h_ws);
        CHECK_CUDA(cudaFree(d_pred)); CHECK_CUDA(cudaFree(d_succ)); CHECK_CUDA(cudaFree(d_sel_h));
        CHECK_CUDA(cudaFree(d_anchor)); CHECK_CUDA(cudaFree(d_draft_a)); CHECK_CUDA(cudaFree(d_draft_b));
        CHECK_CUDA(cudaFree(d_conf_a)); CHECK_CUDA(cudaFree(d_conf_b)); CHECK_CUDA(cudaFree(d_pairs));
        CHECK_CUDA(cudaFree(d_hw)); CHECK_CUDA(cudaFree(dx)); CHECK_CUDA(cudaFree(d_logits));
        CHECK_CUDA(cudaFree(d_argmax)); CHECK_CUDA(cudaFree(d_top_ids)); CHECK_CUDA(cudaFree(d_top_lp));
    }

    // -----------------------------------------------------------------------
    // 7. Blackwell sm_121a Roofline Benchmarks (< 1.5 GiB GPU RAM!) & Real .basalt Zero-Copy Spot-Check
    // -----------------------------------------------------------------------
    std::printf("\n[7/7] Blackwell sm_121a Roofline Benchmarks (<1.5 GiB RAM) & Real .basalt Zero-Copy Spot-Check...\n");
    gemm_free_workspace(base_cache, d_workspace);
    base_cache  = nullptr;
    d_workspace = nullptr;

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    // The center scores tie at rows 0, 1, 2, but rows 1 and 2 have
    // strictly higher exact scores. Sparse inputs force a dense fallback.
    {
        constexpr int vocab = 32768;
        std::vector<HostQ8_0> w(vocab * 64);
        uint32_t state = 17;
        for (int i = 0; i < vocab * 64; ++i) {
            auto& b = w[i];
            const int row = i / 64;
            b.d = i % 64 == 63 ? 1 : host_f32_to_fp16(row > 2 && (i & 1) ? -0.012f : 0.012f);
            for (auto& q : b.qs) {
                state = state * 1664525u + 1013904223u;
                q = row < 3 ? (row == 0 ? 112 : 127) :
                    (i % 64 == 0 ? 0 : static_cast<int>(state >> 24) - 128);
            }
        }
        uint8_t* raw;
        CHECK_CUDA(cudaMalloc(&raw, w.size() * sizeof(HostQ8_0)));
        CHECK_CUDA(cudaMemcpyAsync(raw, w.data(), w.size() * sizeof(HostQ8_0), cudaMemcpyHostToDevice, stream));
        ModelWeights model{};
        model.lm_head = {raw, nullptr, nullptr, 1.0f, TensorDType::Q8_0, vocab, kHiddenSize, 0};
        GemmWeightCache* cache = nullptr;
        void* workspace = nullptr;
        const bool ready = gemm_init_workspace(model, 16, &cache, &workspace, nullptr, stream);
        check_cond("Q8 target bound cache", ready && cache && cache->target_bounds.source == raw);
        if (ready && cache) {
            float* x;
            int32_t* out;
            CHECK_CUDA(cudaMalloc(&x, 16 * kHiddenSize * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&out, 16 * sizeof(int32_t)));
            std::vector<float> h(16 * kHiddenSize);
            // Replay the same captured graph through sparse, dense and memo paths.
            cudaGraph_t graph;
            cudaGraphExec_t replay;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            {
                PdlScope pdl(true);
                launch_lm_head_argmax(model.lm_head, x, out, 8, cache, workspace, stream);
                CHECK_CUDA(pdl.status());
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&replay, graph, 0));
            CHECK_CUDA(cudaGraphDestroy(graph));
            auto check = [&](int rows, const char* label, int first, bool full, bool hit = false) {
                CHECK_CUDA(cudaMemcpyAsync(x, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
                std::vector<int32_t> expected(rows), actual(rows);
                cache->target_bounds.source = nullptr;
                launch_lm_head_argmax(model.lm_head, x, out, rows, cache, workspace, stream);
                CHECK_CUDA(cudaMemcpyAsync(expected.data(), out, rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                cache->target_bounds.source = raw;
                if (rows == 8) CHECK_CUDA(cudaGraphLaunch(replay, stream));
                else launch_lm_head_argmax(model.lm_head, x, out, rows, cache, workspace, stream);
                gemm_internal::TargetBoundsPass pass{};
                CHECK_CUDA(cudaMemcpyAsync(&pass, cache->ws_host.head_part_sumexp, sizeof(pass),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(actual.data(), out, rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                bool ok = actual == expected && (first < 0 || actual[0] == first);
                ok &= bool(pass.full) == full && (pass.norm[0] < 0) == hit;
                if (rows == 1) ok &= pass.seed[0] == 0 && pass.count[0] == 3;
                check_cond(label, ok);
            };
            std::fill_n(h.data(), kHiddenSize, 1.0f);
            check(1, "Q8 target corrects coarse winner and breaks exact tie", 1, false);
            for (int j = 0; j < kHiddenSize; ++j) {
                const auto& b = w[771 * 64 + j / 32];
                h[15 * kHiddenSize + j] = b.qs[j % 32] * host_fp16_to_f32(b.d);
            }
            check(16, "Q8 target signed codes, signed scales and zero ties", 1, false);
            check(8, "Q8 target sparse graph replay", 1, false);
            std::fill(h.begin(), h.end(), 0.0f);
            h[0] = 1.0f;
            check(8, "Q8 target dense fallback", 1, true);
            check(8, "Q8 target repeated input", 1, false, true);
            const uint4* different_head = reinterpret_cast<const uint4*>(raw);
            CHECK_CUDA(cudaMemcpyAsync(&cache->ws_host.target_memo->frags, &different_head,
                                       sizeof(different_head), cudaMemcpyHostToDevice, stream));
            check(8, "Q8 target repeated input with different weight identity", 1, true);
            h[0] = -1.0f;
            check(8, "Q8 target changed code at identical scale", 3, true);
            std::fill_n(h.data(), kHiddenSize, 0x1p-30f);
            check(4, "Q8 target tiny scale fallback", 1, true);
            std::fill_n(h.data(), kHiddenSize, 0x1p100f);
            check(4, "Q8 target huge scale fallback", 1, true);
            std::fill_n(h.data(), kHiddenSize, 1.0f);
            h[0] = INFINITY;
            check(4, "Q8 target nonfinite activation scale fallback", -1, true);
            CHECK_CUDA(cudaGraphExecDestroy(replay));
            check_tree_head(model.lm_head, cache, workspace, stream);
            gemm_free_workspace(cache, workspace);
            cache = nullptr;
            workspace = nullptr;
            w.back().d = 0x7c00; // FP16 infinity in the last vocabulary row.
            CHECK_CUDA(cudaMemcpyAsync(raw + (w.size() - 1) * sizeof(HostQ8_0), &w.back(),
                                       sizeof(HostQ8_0), cudaMemcpyHostToDevice, stream));
            if (gemm_init_workspace(model, 16, &cache, &workspace, nullptr, stream) && cache) {
                h[0] = 1.0f;
                check(4, "Q8 target nonfinite weight scale fallback", -1, true);
            } else {
                check_cond("Q8 target workspace reinitialization", false);
            }
            CHECK_CUDA(cudaFree(x));
            CHECK_CUDA(cudaFree(out));
        }
        gemm_free_workspace(cache, workspace);
        CHECK_CUDA(cudaFree(raw));
    }

    // Benchmark A: Exact Q8_0 head and NVFP4 DFlash2 screen (65,536 x 2048 -> >5.8x L2 cache!)
    // Compare the fused argmax with uncached Q8_0 and time both heads.
    {
        constexpr int kBenchVocab = 65536; // >= 32768 triggers DraftNvfp4Head (142.6 MB Q8_0 + 75.5 MB NVFP4 proxy)
        const size_t head_bytes = static_cast<size_t>(kBenchVocab) * (kHiddenSize / 32) * sizeof(HostQ8_0);
        std::vector<HostQ8_0> h_bh(static_cast<size_t>(kBenchVocab) * (kHiddenSize / 32));
        for (size_t i = 0; i < h_bh.size(); ++i) {
            h_bh[i].d = host_f32_to_fp16(0.012f);
            for (int j = 0; j < 32; ++j) {
                h_bh[i].qs[j] = static_cast<int8_t>(((i * 1315423911ULL + j * 2654435761ULL) >> 24) & 0x7F) - 64;
            }
        }
        uint8_t* d_raw_head = nullptr;
        CHECK_CUDA(cudaMalloc(&d_raw_head, head_bytes));
        CHECK_CUDA(cudaMemcpyAsync(d_raw_head, h_bh.data(), head_bytes, cudaMemcpyHostToDevice, stream));

        ModelWeights bm_mw{};
        bm_mw.lm_head = LinearWeight{d_raw_head, nullptr, nullptr, 1.0f, TensorDType::Q8_0, kBenchVocab, kHiddenSize, 0};
        GemmWeightCache* bm_cache = nullptr;
        void* bm_ws = nullptr;
        size_t bm_ws_sz = 0;
        CHECK_CUDA(cudaStreamSynchronize(stream));
        gemm_init_workspace(bm_mw, 64, &bm_cache, &bm_ws, &bm_ws_sz, stream);

        // Align 24 synthetic decode rows with distinct target weights and leave 40 rows tied.
        std::vector<float> h_bx(64 * kHiddenSize, 0.0f);
        for (int m = 0; m < 24; ++m) {
            const int win_v = (m * 2713 + 77) % kBenchVocab;
            for (int k = 0; k < kHiddenSize; ++k) {
                const HostQ8_0& blk = h_bh[static_cast<size_t>(win_v) * 64 + (k >> 5)];
                const float wv = host_fp16_to_f32(blk.d) * static_cast<float>(blk.qs[k & 31]);
                h_bx[m * kHiddenSize + k] = 1.5f * dist_x(rng) + 1.2f * wv;
            }
        }
        float* d_bx;
        int32_t *d_btok, *d_btok_ref, *d_btop_ids;
        float* d_btop_lp;
        CHECK_CUDA(cudaMalloc(&d_bx, h_bx.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_btok, 64 * 4));
        CHECK_CUDA(cudaMalloc(&d_btok_ref, 32 * 4));
        CHECK_CUDA(cudaMalloc(&d_btop_ids, 64 * 16 * 4));
        CHECK_CUDA(cudaMalloc(&d_btop_lp, 64 * 16 * 4));
        CHECK_CUDA(cudaMemcpyAsync(d_bx, h_bx.data(), h_bx.size() * 4, cudaMemcpyHostToDevice, stream));

        // Compare selected tokens with the direct Q8_0 implementation.
        launch_lm_head_argmax(bm_mw.lm_head, d_bx, d_btok, 24, bm_cache, bm_ws, stream);
        launch_lm_head_argmax(bm_mw.lm_head, d_bx, d_btok_ref, 24, nullptr, bm_ws, stream);
        std::vector<int32_t> got_fused(24), got_exact(24);
        CHECK_CUDA(cudaMemcpyAsync(got_fused.data(), d_btok, 24 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(got_exact.data(), d_btok_ref, 24 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        check_cond("Q8_0 LM-Head Argmax Token Parity (M=24)", got_fused == got_exact);

        launch_lm_head_argmax(bm_mw.lm_head, d_bx, d_btok, 64, bm_cache, bm_ws, stream);
        std::vector<int32_t> wide_ids(64);
        CHECK_CUDA(cudaMemcpyAsync(wide_ids.data(), d_btok, 64 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        got_exact.resize(64, 0);
        check_cond("Q8_0 LM-Head Argmax M=64 including ties", wide_ids == got_exact);

        // Exercise the packed, approximate draft path at the actual seven-token width.
        launch_lm_head_topk_logprobs(bm_mw.lm_head, d_bx, d_btop_ids, d_btop_lp, 7, 16, bm_cache, bm_ws, stream);
        std::vector<int32_t> draft_ids(7 * 16);
        std::vector<float> draft_lps(7 * 16);
        CHECK_CUDA(cudaMemcpyAsync(draft_ids.data(), d_btop_ids, draft_ids.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(draft_lps.data(), d_btop_lp, draft_lps.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        bool valid_draft = true;
        for (int m = 0; m < 7; ++m) {
            for (int k = 0; k < 16; ++k) {
                const int j = m * 16 + k;
                valid_draft &= draft_ids[j] >= 0 && draft_ids[j] < kBenchVocab;
                valid_draft &= std::isfinite(draft_lps[j]) && draft_lps[j] <= 1e-5f;
                if (k > 0) valid_draft &= draft_lps[j] <= draft_lps[j - 1];
                for (int p = 0; p < k; ++p) valid_draft &= draft_ids[j] != draft_ids[m * 16 + p];
            }
        }
        check_cond("NVFP4 draft Top-16 unique ids and sorted logprobs (M=7)", valid_draft);

        if (bm_cache && bm_cache->find_draft_head(d_raw_head)) {
            // Inspect every rescored row before reusing the draft scratch.
            constexpr int candidates = 128 * 4;
            const auto ws = gemm_internal::make_workspace_view(bm_ws);
            std::vector<int32_t> ids(7 * candidates);
            std::vector<float> scores(7 * candidates), logits(7 * kBenchVocab);
            CHECK_CUDA(cudaMemcpyAsync(ids.data(), ws.head_part_ids, ids.size() * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(scores.data(), ws.head_part_vals, scores.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            launch_lm_head_logits(bm_mw.lm_head, d_bx, ws.moe_routed_down, 7, bm_cache, bm_ws, stream);
            CHECK_CUDA(cudaMemcpyAsync(logits.data(), ws.moe_routed_down, logits.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            bool exact = true;
            for (int j = 0; j < 7 * candidates; ++j) {
                exact &= ids[j] >= 0 && ids[j] < kBenchVocab &&
                         std::memcmp(&scores[j], &logits[(j / candidates) * kBenchVocab + ids[j]], sizeof(float)) == 0;
            }
            check_cond("All 3584 draft rescored logits match dense Q8_0 bitwise", exact);
            check_joint_head(bm_mw.lm_head, d_bx, 7, 16, 8, bm_cache, bm_ws, stream);
            check_joint_head(bm_mw.lm_head, d_bx, 15, 32, 8, bm_cache, bm_ws, stream);
            check_joint_head(bm_mw.lm_head, d_bx, 7, 32, 4, bm_cache, bm_ws, stream);
        }

        // Identical inputs must yield identical proposals across slot counts,
        // including a partial final group after a full 32-row batch.
        for (int rows : {14, 28, 56}) {
            std::vector<int32_t> expected(rows * 16), got(rows * 16);
            std::vector<float> expected_lp(rows * 16), got_lp(rows * 16);
            for (int base = 0; base < rows; base += 7)
                launch_lm_head_topk_logprobs(bm_mw.lm_head, d_bx + base * kHiddenSize,
                    d_btop_ids + base * 16, d_btop_lp + base * 16, 7, 16, bm_cache, bm_ws, stream);
            CHECK_CUDA(cudaMemcpyAsync(expected.data(), d_btop_ids, expected.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(expected_lp.data(), d_btop_lp, expected_lp.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            {
                PdlScope pdl(true);
                launch_lm_head_topk_logprobs(bm_mw.lm_head, d_bx, d_btop_ids, d_btop_lp,
                                             rows, 16, bm_cache, bm_ws, stream);
                CHECK_CUDA(pdl.status());
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
            CHECK_CUDA(cudaMemsetAsync(d_btop_ids, 0xff, got.size() * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_btop_lp, 0xff, got_lp.size() * 4, stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaMemcpyAsync(got.data(), d_btop_ids, got.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_lp.data(), d_btop_lp, got_lp.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
            char label[80];
            std::snprintf(label, sizeof(label), "DFlash2 batched graph vs seven-row drafts M=%d", rows);
            bool match = true;
            for (int j = 0; j < rows * 16; ++j) {
                if (expected[j] == got[j] && !std::memcmp(&expected_lp[j], &got_lp[j], sizeof(float))) continue;
                std::printf("  First mismatch at row %d candidate %d (id %d vs %d, lp %.9g vs %.9g)\n",
                            j / 16, j % 16, expected[j], got[j], expected_lp[j], got_lp[j]);
                match = false;
                break;
            }
            check_cond(label, match);
        }

        for (int M : {1, 8, 24}) {
            for (int w = 0; w < 4; ++w) launch_lm_head_argmax(bm_mw.lm_head, d_bx, d_btok, M, bm_cache, bm_ws, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const int iters = 24;
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < iters; ++i) {
                launch_lm_head_argmax(bm_mw.lm_head, d_bx, d_btok, M, bm_cache, bm_ws, stream);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            double avg_ms = ms / iters;
            double full_248k_est_ms = avg_ms * (static_cast<double>(kVocabSize) / kBenchVocab);
            double gbps   = (static_cast<double>(head_bytes) * iters) / (ms * 1e6);
            std::printf("  [PERF] Exact Q8_0 IMMA LM-Head Argmax M=%-2d : %5.3f ms (248K eq %5.3f ms = %5.3f ms/tok) | %6.1f effective Q8 GB/s\n",
                        M, avg_ms, full_248k_est_ms, full_248k_est_ms / M, gbps);
        }

        // Also benchmark Screened DFlash2 Top-16 Log-Softmax at M=8
        {
            for (int w = 0; w < 4; ++w) launch_lm_head_topk_logprobs(bm_mw.lm_head, d_bx, d_btop_ids, d_btop_lp, 8, 16, bm_cache, bm_ws, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const int iters = 24;
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < iters; ++i) {
                launch_lm_head_topk_logprobs(bm_mw.lm_head, d_bx, d_btop_ids, d_btop_lp, 8, 16, bm_cache, bm_ws, stream);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            double avg_ms = ms / iters;
            double full_248k_est_ms = avg_ms * (static_cast<double>(kVocabSize) / kBenchVocab);
            std::printf("  [PERF] Screened NVFP4 DFlash2 Top-16  M=8  : %5.3f ms (248K eq %5.3f ms)!\n",
                        avg_ms, full_248k_est_ms);
        }

        CHECK_CUDA(cudaFree(d_raw_head));
        h_bh.clear(); h_bh.shrink_to_fit();

        size_t free_peak = 0;
        CHECK_CUDA(cudaMemGetInfo(&free_peak, &total_mem));
        double used_mib = (free_before > free_peak) ? ((free_before - free_peak) / (1024.0 * 1024.0)) : 0.0;
        char mem_msg[128];
        std::snprintf(mem_msg, sizeof(mem_msg), "| high-water GPU RAM = %.1f MiB (< 1536 MiB limit)", used_mib);
        check_cond("Peak GPU RAM strictly < 1.5 GiB across entire suite", used_mib < 1500.0, mem_msg);

        CHECK_CUDA(cudaFree(d_bx));
        CHECK_CUDA(cudaFree(d_btok));
        CHECK_CUDA(cudaFree(d_btok_ref));
        CHECK_CUDA(cudaFree(d_btop_ids));
        CHECK_CUDA(cudaFree(d_btop_lp));
        gemm_free_workspace(bm_cache, bm_ws);
    }

    // The omitted middle has a larger exact score than the last special
    // token. The target must still select it after a compact draft pass.
    if (std::getenv("SF_TEST_1M")) {
        constexpr int rows = 7, k = 16, blocks = kHiddenSize / 32;
        HostQ8_0* raw;
        CHECK_CUDA(cudaMalloc(&raw, size_t(kVocabSize) * blocks * sizeof(HostQ8_0)));
        CHECK_CUDA(cudaMemsetAsync(raw, 0, size_t(kVocabSize) * blocks * sizeof(HostQ8_0), stream));
        auto set_row = [&](int id, int value) {
            HostQ8_0 weights[blocks]{};
            for (auto& block : weights) {
                block.d = host_f32_to_fp16(0.015625f);
                for (auto& q : block.qs) q = value;
            }
            CHECK_CUDA(cudaMemcpyAsync(raw + id * blocks, weights, sizeof(weights), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        };
        set_row(kDraftCommonRows, 100);
        set_row(kVocabSize - 1, 80);
        set_row(kDraftCommonRows - 1, 60);
        set_row(kDraftTailStart, 40);
        ModelWeights model{};
        model.lm_head = LinearWeight{reinterpret_cast<uint8_t*>(raw), nullptr, nullptr, 1.0f,
                                     TensorDType::Q8_0, kVocabSize, kHiddenSize, 0};
        GemmWeightCache* cache = nullptr;
        void* workspace = nullptr;
        const bool ready = gemm_init_workspace(model, 16, &cache, &workspace, nullptr, stream);
        check_cond("Production draft cache", ready && cache && cache->find_q80(raw) && cache->find_draft_head(raw));
        if (ready && cache && cache->find_q80(raw)) {
            float *x, *logprobs;
            int32_t* ids;
            std::vector<float> ones(rows * kHiddenSize, 1.f);
            CHECK_CUDA(cudaMalloc(&x, ones.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&logprobs, rows * k * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&ids, rows * k * sizeof(int32_t)));
            CHECK_CUDA(cudaMemcpyAsync(x, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            int32_t host[rows * k]{};
            GemmWeightCache direct{};
            direct.q80_map.emplace(raw, *cache->find_q80(raw));
            for (int mode : {0, 1, 2}) {
                const bool compact = mode != 0;
                const auto* view = mode == 2 ? &direct : cache;
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (int i = 0; i < 24; ++i)
                    launch_lm_head_topk_logprobs(model.lm_head, x, ids, logprobs, rows, k,
                                                 view, workspace, stream, compact);
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaMemcpyAsync(host, ids, sizeof(host), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                float ms;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                std::printf("[PERF] DFlash2 M=7 %s %.3f ms\n",
                            mode == 2 ? "compact Q8_0" : compact ? "compact" : "full", ms / 24);
                bool valid = true;
                for (int m = 0; m < rows; ++m) {
                    const int32_t* t = host + m * k;
                    valid &= compact ? (t[0] == kVocabSize - 1 && t[1] == kDraftCommonRows - 1 &&
                                        t[2] == kDraftTailStart) : t[0] == kDraftCommonRows;
                    for (int j = 0; j < k; ++j)
                        valid &= t[j] >= 0 && t[j] < kVocabSize &&
                                 (!compact || t[j] < kDraftCommonRows || t[j] >= kDraftTailStart);
                }
                check_cond(mode == 2 ? "Compact Q8_0 draft remaps tail IDs" :
                           compact ? "Compact draft remaps tail IDs" : "Full draft retains middle rows", valid);
            }
            launch_lm_head_argmax(model.lm_head, x, ids, rows, cache, workspace, stream);
            CHECK_CUDA(cudaMemcpyAsync(host, ids, rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            check_cond("Target still selects omitted draft ID", std::all_of(host, host + rows,
                       [](int id) { return id == kDraftCommonRows; }));
            CHECK_CUDA(cudaFree(x));
            CHECK_CUDA(cudaFree(ids));
            CHECK_CUDA(cudaFree(logprobs));
        }
        gemm_free_workspace(cache, workspace);

        // The fifth slot crosses the 32-row head chunk. Give its dynamic
        // list a different winner from slot zero. The unlisted row 40282
        // has the highest score and coincides with the first padding row.
        constexpr int slots = 5, total = slots * rows;
        auto& vocab = model.draft_vocab;
        vocab.base.resize(40282);
        std::iota(vocab.base.begin(), vocab.base.end(), 0);
        vocab.base.back() = kDraftCommonRows - 1;
        vocab.membership.resize((kVocabSize + 63) / 64);
        for (const int id : vocab.base) vocab.membership[id >> 6] |= uint64_t{1} << (id & 63);
        vocab.frequent_rows = vocab.base.size();
        // Include a second-tier winner above the first two 32768-row stripes.
        for (int id = 40283; id <= 99999; ++id) vocab.base.push_back(id);
        vocab.base.push_back(40282);
        vocab.extended = vocab.membership;
        for (int id : vocab.base) vocab.extended[id >> 6] |= uint64_t{1} << (id & 63);
        check_cond("Tier membership distinguishes a rare ID", vocab.in_second_tier(40282) &&
                   !vocab.in_second_tier(1) && !vocab.in_second_tier(-1));
        set_row(40282, 110);
        const int anchors[slots] = {kDraftCommonRows, kVocabSize - 1, 0, kDraftTailStart, kVocabSize - 1};
        std::vector<int32_t> ctx(slots * kDraftContextRows);
        DraftContext session;
        bool dedup = true;
        for (int s = 0; s < slots; ++s) {
            session.reset();
            auto* output = ctx.data() + s * kDraftContextRows;
            session.fill(vocab, {0, anchors[s], anchors[s]}, anchors[s], output);
            dedup &= output[0] == (anchors[s] ? anchors[s] : -1) && output[1] == -1;
        }
        check_cond("Draft context excludes base IDs, duplicates and prior sessions", dedup);
        const bool listed = gemm_init_workspace(model, total, &cache, &workspace, nullptr, stream) &&
                            cache && cache->find_draft_head(raw) && cache->find_draft_head(raw)->ids;
        check_cond("Compact draft cache with physical IDs", listed);
        if (listed) {
            float *x, *logprobs;
            int32_t *ids, *context;
            std::vector<float> ones(total * kHiddenSize, 1.f);
            CHECK_CUDA(cudaMalloc(&x, ones.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&logprobs, total * k * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&ids, total * k * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&context, ctx.size() * sizeof(int32_t)));
            CHECK_CUDA(cudaMemcpyAsync(x, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(context, ctx.data(), ctx.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            launch_lm_head_topk_logprobs(model.lm_head, x, ids, logprobs, total, k,
                                         cache, workspace, stream, true, context, rows);
            int32_t host[total * k]{};
            CHECK_CUDA(cudaMemcpyAsync(host, ids, sizeof(host), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            bool valid = true;
            for (int m = 0; m < total; ++m) {
                const int id = anchors[m / rows];
                const int32_t* t = host + m * k;
                valid &= t[0] == (id && id != kDraftTailStart ? id : kDraftCommonRows - 1);
                for (int j = 0; j < k; ++j)
                    valid &= t[j] == id || std::binary_search(vocab.base.begin(), vocab.base.begin() + vocab.frequent_rows, t[j]);
            }
            check_cond("Draft shortlist restores base and per-slot IDs across chunks, excluding padding", valid);
            launch_lm_head_topk_logprobs(model.lm_head, x, ids, logprobs, total, k,
                                         cache, workspace, stream, false, context, rows);
            CHECK_CUDA(cudaMemcpyAsync(host, ids, sizeof(host), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            valid = true;
            for (int m = 0; m < total; ++m) valid &= host[m * k] == 40282;
            check_cond("Extended draft shortlist searches all four stripes", valid);
            // The appended MTP row must retain the first slot's context.
            // A stride of steps instead of steps+1 would read anchors[1].
            constexpr int wide = 32;
            static_assert(total * k >= 16 * wide);
            valid = true;
            for (int steps : {7, 15}) {
                for (bool compact : {true, false}) {
                    launch_lm_head_topk_logprobs(model.lm_head, x, ids, logprobs, steps, wide,
                                                 cache, workspace, stream, compact, context, steps, 8,
                                                 x + steps * kHiddenSize, 2);
                    CHECK_CUDA(cudaMemcpyAsync(host, ids, (steps + 1) * wide * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    for (int p = 0; p <= steps; ++p) {
                        const int* t = host + p * wide;
                        valid &= t[0] == (compact ? anchors[0] : 40282) && t[compact ? 0 : 1] == anchors[0];
                        valid &= t[compact ? 1 : 2] == kDraftCommonRows - 1;
                        valid &= std::equal(t, t + wide, host);
                    }
                }
            }
            check_cond("Joint top-32 padded rows 7/15 share slot zero in both vocabulary tiers", valid);
            CHECK_CUDA(cudaFree(x));
            CHECK_CUDA(cudaFree(ids));
            CHECK_CUDA(cudaFree(logprobs));
            CHECK_CUDA(cudaFree(context));
        }
        gemm_free_workspace(cache, workspace);
        CHECK_CUDA(cudaFree(raw));
    }

    gemm_init_workspace(empty_mw, 64, &base_cache, &d_workspace, &ws_bytes, stream);

    const char* kModelPath = sf::default_model_path();
    struct stat st{};
    if (stat(kModelPath, &st) == 0) {
        BasaltPack pack;
        std::string err;
        PackOpenOptions opts{};
        opts.map_to_gpu = true;
        opts.prefault_weights = false;
        if (pack.open(kModelPath, err, opts)) {
            ModelWeights mw;
            if (mw.bind(pack, err)) {
                int32_t h_tok = 151644;
                int32_t h_prev2[2] = {248044, 100};
                int32_t *d_tok, *d_prev2, *d_arg;
                float *d_R, *d_mix, *d_inj, *d_qkv, *d_bo, *d_hist;
                CHECK_CUDA(cudaMalloc(&d_tok, 4));
                CHECK_CUDA(cudaMalloc(&d_prev2, 8));
                CHECK_CUDA(cudaMalloc(&d_arg, 4));
                CHECK_CUDA(cudaMalloc(&d_R, kHcDim * 4));
                CHECK_CUDA(cudaMalloc(&d_mix, kHiddenSize * 4));
                CHECK_CUDA(cudaMalloc(&d_inj, kHcCount * 4));
                CHECK_CUDA(cudaMalloc(&d_qkv, kGdnConvChannels * 4));
                CHECK_CUDA(cudaMalloc(&d_bo, kHiddenSize * 4));
                CHECK_CUDA(cudaMalloc(&d_hist, kHcDim * kPleHistoryRows * 4));
                CHECK_CUDA(cudaMemsetAsync(d_hist, 0, kHcDim * kPleHistoryRows * 4, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_tok, &h_tok, 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_prev2, h_prev2, 8, cudaMemcpyHostToDevice, stream));

                launch_embedding_gather(mw.token_embd, d_tok, 1, nullptr, d_R, stream);
                launch_hc_read(mw.layers[0].hc_attn, d_R, nullptr, nullptr, d_mix, d_inj, 1, d_workspace, stream);
                launch_linear(mw.layers[0].gdn.attn_qkv, d_mix, d_qkv, 1, nullptr, d_workspace, stream);
                launch_moe_layer(mw.layers[0].moe, 0, d_mix, d_bo, 1, nullptr, d_workspace, stream);
                launch_hc_write(d_R, d_bo, d_inj, 1, stream);
                launch_ple_layer1(mw.layers[1].ple, d_tok, d_prev2, nullptr, nullptr, d_R, d_hist, nullptr, 1, d_workspace, stream);
                launch_hc_read(mw.output_hc, d_R, nullptr, nullptr, d_mix, nullptr, 1, d_workspace, stream);
                launch_lm_head_argmax(mw.lm_head, d_mix, d_arg, 1, nullptr, d_workspace, stream);

                int32_t out_tok = -1;
                std::vector<float> h_bo(kHiddenSize);
                CHECK_CUDA(cudaMemcpyAsync(&out_tok, d_arg, 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_bo.data(), d_bo, h_bo.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                bool finite_bo = true;
                double bo_norm = 0.0;
                for (float v : h_bo) {
                    if (!std::isfinite(v)) finite_bo = false;
                    bo_norm += static_cast<double>(v) * v;
                }
                char b_msg[128];
                std::snprintf(b_msg, sizeof(b_msg), "| L0 MoE L2=%.3f, 248K argmax=%d", std::sqrt(bo_norm), out_tok);
                check_cond("Real .basalt Zero-Copy L0+PLE+248K-Head Smoke",
                           finite_bo && bo_norm > 0.0 && out_tok >= 0 && out_tok < kVocabSize, b_msg);

                CHECK_CUDA(cudaFree(d_tok)); CHECK_CUDA(cudaFree(d_prev2)); CHECK_CUDA(cudaFree(d_arg));
                CHECK_CUDA(cudaFree(d_R)); CHECK_CUDA(cudaFree(d_mix)); CHECK_CUDA(cudaFree(d_inj));
                CHECK_CUDA(cudaFree(d_qkv)); CHECK_CUDA(cudaFree(d_bo)); CHECK_CUDA(cudaFree(d_hist));
                mw.release();
            }
            pack.close();
        }
    }
    gemm_free_workspace(base_cache, d_workspace);
    base_cache  = nullptr;
    d_workspace = nullptr;

    // Benchmark B: Fused GDN Q6_K Pair (attn_qkv [8192,2048] + attn_gate [4096,2048] = 12288x2048, 20.64 MB) & NVFP4_PLANES (6144x2048)
    {
        const int N_qkv = 8192, N_gate = 4096, K = 2048;
        const size_t qkv_bytes  = static_cast<size_t>(N_qkv)  * (K / 256) * sizeof(HostQ6_K);
        const size_t gate_bytes = static_cast<size_t>(N_gate) * (K / 256) * sizeof(HostQ6_K);
        void *d_wq, *d_wg;
        CHECK_CUDA(cudaMalloc(&d_wq, qkv_bytes));
        CHECK_CUDA(cudaMalloc(&d_wg, gate_bytes));
        CHECK_CUDA(cudaMemsetAsync(d_wq, 0x25, qkv_bytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_wg, 0x25, gate_bytes, stream));

        ModelWeights bm_mw{};
        bm_mw.layers[0].is_qsa        = false;
        bm_mw.layers[0].gdn.attn_qkv  = LinearWeight{d_wq, nullptr, nullptr, 1.0f, TensorDType::Q6_K, N_qkv, K, 0};
        bm_mw.layers[0].gdn.attn_gate = LinearWeight{d_wg, nullptr, nullptr, 1.0f, TensorDType::Q6_K, N_gate, K, 0};
        GemmWeightCache* q6c = nullptr;
        void* q6w = nullptr;
        size_t q6ws = 0;
        CHECK_CUDA(cudaStreamSynchronize(stream));
        gemm_init_workspace(bm_mw, 4096, &q6c, &q6w, &q6ws, stream);

        float *d_x, *d_yq, *d_yg;
        CHECK_CUDA(cudaMalloc(&d_x,  4096 * K * 4));
        CHECK_CUDA(cudaMalloc(&d_yq, 4096 * N_qkv * 4));
        CHECK_CUDA(cudaMalloc(&d_yg, 4096 * N_gate * 4));
        CHECK_CUDA(cudaMemsetAsync(d_x, 0x3C, 4096 * K * 4, stream));

        for (int M : {1, 16, 128, 256, 4096}) {
            for (int w = 0; w < 6; ++w) {
                launch_linear_pair(bm_mw.layers[0].gdn.attn_qkv, d_yq, bm_mw.layers[0].gdn.attn_gate, d_yg,
                                   d_x, M, q6c, q6w, stream);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const int iters = 40;
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < iters; ++i) {
                launch_linear_pair(bm_mw.layers[0].gdn.attn_qkv, d_yq, bm_mw.layers[0].gdn.attn_gate, d_yg,
                                   d_x, M, q6c, q6w, stream);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            double total_bytes = static_cast<double>(qkv_bytes + gate_bytes) + (M * K + M * (N_qkv + N_gate)) * 4.0;
            double gbps = (total_bytes * iters) / (ms * 1e6);
            double tops = (2.0 * M * (N_qkv + N_gate) * K * iters) / (ms * 1e9);
            std::printf("  [PERF] Fused Q6_K Pair 12288x2048      M=%-3d : %6.3f ms | %6.1f GB/s | %6.2f TOPS\n",
                        M, ms / iters, gbps, tops);
        }

        // Also benchmark NVFP4_PLANES 6144x2048 (DFlash2 MLP gate/up size, 7.08 MB) at M=8 & M=256
        const int N_fp4 = 6144;
        const size_t fp4_bytes = static_cast<size_t>(N_fp4) * (K / 64) * 36;
        void* d_fp4;
        CHECK_CUDA(cudaMalloc(&d_fp4, fp4_bytes));
        CHECK_CUDA(cudaMemsetAsync(d_fp4, 0x22, fp4_bytes, stream));
        LinearWeight W_fp4{d_fp4, nullptr, nullptr, 0.02f, TensorDType::NVFP4_PLANES, N_fp4, K, 0};

        for (int M : {8, 256}) {
            for (int w = 0; w < 6; ++w) launch_linear(W_fp4, d_x, d_yq, M, nullptr, q6w, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const int iters = 50;
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < iters; ++i) launch_linear(W_fp4, d_x, d_yq, M, nullptr, q6w, stream);
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            double total_bytes = static_cast<double>(fp4_bytes) + (M * K + M * N_fp4) * 4.0;
            double gbps   = (total_bytes * iters) / (ms * 1e6);
            double tflops = (2.0 * M * N_fp4 * K * iters) / (ms * 1e9);
            std::printf("  [PERF] NVFP4_PLANES 6144x2048          M=%-3d : %6.3f ms | %6.1f GB/s | %6.2f TFLOPS\n",
                        M, ms / iters, gbps, tflops);
        }

        // Also benchmark Cold-L2 (16 distinct slabs = 69.6 MB > 24 MiB L2!) HC8 launch_hc_read across narrow and wide dispatch boundaries.
        {
            constexpr int kHcSlabs = 16;
            const size_t dnc_sz = static_cast<size_t>(kHcLowRank) * kHcDim;
            const size_t upc_sz = static_cast<size_t>(kHcDim) * kHcLowRank;
            const size_t dns_sz = static_cast<size_t>(kHcLowRank) * 256;
            const size_t ups_sz = static_cast<size_t>(kHcDim) * 8;
            const size_t inj_sz = static_cast<size_t>(4) * kHcDim;

            std::vector<int8_t> dn_c(dnc_sz, 3), up_c(upc_sz, 2);
            std::vector<uint16_t> dn_s(dns_sz, host_f32_to_fp16(0.005f)), up_s(ups_sz, host_f32_to_fp16(0.005f));
            std::vector<uint16_t> inj_b(inj_sz, host_f32_to_bf16(0.01f));
            std::vector<float> norm_w(kHcDim, 1.0f);

            int8_t *d_dnc_all, *d_upc_all;
            uint16_t *d_dns_all, *d_ups_all, *d_injb_all;
            float *d_nw, *d_hcr, *d_hcm, *d_hci;
            CHECK_CUDA(cudaMalloc(&d_dnc_all, dnc_sz * kHcSlabs));
            CHECK_CUDA(cudaMalloc(&d_upc_all, upc_sz * kHcSlabs));
            CHECK_CUDA(cudaMalloc(&d_dns_all, dns_sz * 2 * kHcSlabs));
            CHECK_CUDA(cudaMalloc(&d_ups_all, ups_sz * 2 * kHcSlabs));
            CHECK_CUDA(cudaMalloc(&d_injb_all, inj_sz * 2 * kHcSlabs));
            CHECK_CUDA(cudaMalloc(&d_nw, norm_w.size() * 4));
            CHECK_CUDA(cudaMalloc(&d_hcr, 512ULL * kHcDim * 4));
            CHECK_CUDA(cudaMalloc(&d_hcm, 512ULL * kHiddenSize * 4));
            CHECK_CUDA(cudaMalloc(&d_hci, 512ULL * kHcCount * 4));

            for (int s = 0; s < kHcSlabs; ++s) {
                CHECK_CUDA(cudaMemcpyAsync(d_dnc_all + s * dnc_sz, dn_c.data(), dnc_sz, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_upc_all + s * upc_sz, up_c.data(), upc_sz, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_dns_all + s * dns_sz, dn_s.data(), dns_sz * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ups_all + s * ups_sz, up_s.data(), ups_sz * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_injb_all + s * inj_sz, inj_b.data(), inj_sz * 2, cudaMemcpyHostToDevice, stream));
            }
            CHECK_CUDA(cudaMemcpyAsync(d_nw, norm_w.data(), norm_w.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_hcr, 0x3C, 512ULL * kHcDim * 4, stream));

            HcWeights bhc[kHcSlabs]{};
            for (int s = 0; s < kHcSlabs; ++s) {
                bhc[s].norm_f32   = d_nw;
                bhc[s].down_hc8   = LinearWeight{d_dnc_all + s * dnc_sz, d_dns_all + s * dns_sz, nullptr, 1.0f, TensorDType::HC8, kHcLowRank, kHcDim, 256};
                bhc[s].up_hc8     = LinearWeight{d_upc_all + s * upc_sz, d_ups_all + s * ups_sz, nullptr, 1.0f, TensorDType::HC8, kHcDim, kHcLowRank, 8};
                bhc[s].inj_bf16   = LinearWeight{d_injb_all + s * inj_sz, nullptr, nullptr, 1.0f, TensorDType::BF16, kHcCount, kHcDim, 0};
                bhc[s].has_inject = true;
            }

            for (int M : {1, 6, 8, 9, 12, 15, 16, 24, 32, 512}) {
                for (int w = 0; w < 8; ++w) launch_hc_read(bhc[w & (kHcSlabs - 1)], d_hcr, nullptr, nullptr, d_hcm, d_hci, M, q6w, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                const int iters = (M <= 32) ? 80 : 32;
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (int i = 0; i < iters; ++i) launch_hc_read(bhc[i & (kHcSlabs - 1)], d_hcr, nullptr, nullptr, d_hcm, d_hci, M, q6w, stream);
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                double per_call = ms / iters;
                std::printf("  [PERF] Cold-L2 HC8 launch_hc_read      M=%-3d : %6.3f ms/call -> 80x (40L) = %6.2f ms!\n",
                            M, per_call, per_call * 80.0);
            }

            CHECK_CUDA(cudaFree(d_dnc_all)); CHECK_CUDA(cudaFree(d_upc_all)); CHECK_CUDA(cudaFree(d_dns_all));
            CHECK_CUDA(cudaFree(d_ups_all)); CHECK_CUDA(cudaFree(d_injb_all)); CHECK_CUDA(cudaFree(d_nw));
            CHECK_CUDA(cudaFree(d_hcr)); CHECK_CUDA(cudaFree(d_hcm)); CHECK_CUDA(cudaFree(d_hci));
        }

        // Benchmark C. Keep the original Wave-4 routing stress case (large positive
        // logits lead to softmax underflow and many ties), then exercise all 256
        // experts with finite, centered activations. Count actual routes on device.
        {
            constexpr size_t slab_bytes = static_cast<size_t>(kNumExperts + 32) * kExpertBlobBytes;
            constexpr size_t elems = 4096ULL * kHiddenSize;
            uint8_t* d_exp_slab = nullptr;
            uint16_t* d_router_bf16 = nullptr;
            float *d_mx, *d_mo;
            CHECK_CUDA(cudaMalloc(&d_exp_slab, slab_bytes));
            CHECK_CUDA(cudaMalloc(&d_router_bf16, kNumExperts * kHiddenSize * 2));
            CHECK_CUDA(cudaMalloc(&d_mx, elems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_mo, elems * sizeof(float)));
            CHECK_CUDA(cudaMemsetAsync(d_exp_slab, 0x22, slab_bytes, stream));
            MoeLayerWeights bm_moe{};
            bm_moe.router = LinearWeight{d_router_bf16, nullptr, nullptr, 1.0f, TensorDType::BF16, kNumExperts, kHiddenSize, 0};
            bm_moe.expert_stride = kExpertBlobBytes;

            std::vector<uint16_t> h_rt(kNumExperts * kHiddenSize, host_f32_to_bf16(-0.5f));
            std::vector<float> h_mx(elems);
            const auto ws = gemm_internal::make_workspace_view(q6w);
            auto measure_moe = [&](int M, bool legacy) {
                auto launch = [&](int i) {
                    // Shift the base for small working sets to reduce reuse across iterations.
                    bm_moe.experts_base = d_exp_slab + (((legacy || M == 1) && (i & 1)) ? 32 * kExpertBlobBytes : 0);
                    launch_moe_layer(bm_moe, i, d_mx, d_mo, M, q6c, q6w, stream);
                };
                for (int w = 0; w < (M <= 64 ? 6 : 2); ++w) launch(w);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                const int iters = M <= 64 ? 40 : 8;
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (int i = 0; i < iters; ++i) launch(i);
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));

                int active = kNumExpertsUsed, tiles = kNumExpertsUsed;
                if (M > 1) {
                    int offsets[kNumExperts + 1];
                    CHECK_CUDA(cudaMemcpy(offsets, ws.moe_offsets, sizeof(offsets), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(&tiles, ws.moe_num_tiles, sizeof(tiles), cudaMemcpyDeviceToHost));
                    active = 0;
                    for (int e = 0; e < kNumExperts; ++e) active += offsets[e] != offsets[e+1];
                }
                const double per_layer = ms / iters;
                const double eq_40l = per_layer * 40.0;
                const double unique_rate = 3 * kExpertMatrixBytes * active / (per_layer * 1e6);
                std::printf("  [PERF] Routed NVFP4 MoE %-8s M=%-4d: %6.3f ms/L -> 40L = %6.2f ms | experts=%3d tiles=%4d | unique weights %6.1f GB/s\n",
                            legacy ? "wave4" : "balanced", M, per_layer, eq_40l, active, tiles, unique_rate);
                if (legacy && M == 8) {
                    char m8_msg[128];
                    std::snprintf(m8_msg, sizeof(m8_msg), "| 40L M=8 MoE = %.2f ms (<= 8.50 ms target!)", eq_40l);
                    check_cond("Wave-4 Target: 40x Cold-L2 M=8 MoE <= 8.5 ms", eq_40l <= 8.50, m8_msg);
                }
            };

            for (int e = 0; e < 32; ++e) {
                for (int k = 0; k < kHiddenSize; ++k) {
                    float v = (((e * 131 + k * 17) % 19) - 9) * 0.04f;
                    h_rt[e * kHiddenSize + k] = host_f32_to_bf16(v);
                }
            }
            for (size_t i = 0; i < 1024ULL * kHiddenSize; ++i) {
                const int residue = static_cast<int>((i * 73 + 19) % 23) - 11;
                // Explicitly reproduce the former size_t wraparound for apples-to-apples timing.
                h_mx[i] = (residue < 0 ? 0x1p64f : static_cast<float>(residue)) * 0.08f;
            }
            CHECK_CUDA(cudaMemcpyAsync(d_router_bf16, h_rt.data(), h_rt.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_mx, h_mx.data(), 1024ULL * kHiddenSize * 4, cudaMemcpyHostToDevice, stream));
            for (int M : {8, 16, 1024}) measure_moe(M, true);

            std::mt19937 route_rng(73);
            for (auto& v : h_rt) v = host_f32_to_bf16(dist_x(route_rng) * 0.04f);
            for (auto& v : h_mx) v = dist_x(route_rng);
            CHECK_CUDA(cudaMemcpyAsync(d_router_bf16, h_rt.data(), h_rt.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_mx, h_mx.data(), h_mx.size() * 4, cudaMemcpyHostToDevice, stream));
            for (int M : {1, 8, 16, 32, 64, 4096}) measure_moe(M, false);

            CHECK_CUDA(cudaFree(d_exp_slab));
            CHECK_CUDA(cudaFree(d_router_bf16));
            CHECK_CUDA(cudaFree(d_mx));
            CHECK_CUDA(cudaFree(d_mo));
        }

        CHECK_CUDA(cudaFree(d_fp4));
        CHECK_CUDA(cudaFree(d_x)); CHECK_CUDA(cudaFree(d_yq)); CHECK_CUDA(cudaFree(d_yg));
        CHECK_CUDA(cudaFree(d_wq)); CHECK_CUDA(cudaFree(d_wg));
        gemm_free_workspace(q6c, q6w);
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    gemm_free_workspace(base_cache, d_workspace);
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
