#pragma once
// kernels/gemm/sf_gemm_common.cuh — Internal Blackwell sm_121a Tensor Core, SIMD & Workspace Primitives

#include "sf_kernels.cuh"

#ifdef SF_DIRECT
#include "sf_gpu.hpp"
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace sf::kernels::gemm_internal {

// ---------------------------------------------------------------------------
// 1. Hardware Constants & Max Chunking Limits
// ---------------------------------------------------------------------------
inline constexpr int kBlackwellSms        = 48;
inline constexpr int kWarpSize            = 32;
inline constexpr int kWorkspaceChunkM     = 4096;  // 4096-token chunks (~685 MiB) -> 1 single 18.12 GiB MoE sweep for 4K prefill!
inline constexpr int kMaxMoeTiles         = 16384; // Covers 256 + (4096 * 8) / 8 = 4352 tiles with margin
inline constexpr int kMaxQ8Cols           = 10240; // Covers DFlash2 fc [2048, 10240] & HC [*, 8192]
inline constexpr int kMaxQ8BlocksPerRow   = kMaxQ8Cols / 32; // 320

// ---------------------------------------------------------------------------
// 2. Raw Packed Quantization Block Formats (100% binary match to .basalt)
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;       // IEEE FP16 block scale
    int8_t   qs[32];  // signed int8 codes
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct BlockQ6_K {
    uint8_t  ql[128];     // low 4 bits of 256 quants
    uint8_t  qh[64];      // high 2 bits of 256 quants
    int8_t   scales[16];  // signed int8 sub-block (16-elem) scales
    uint16_t d;           // IEEE FP16 superblock scale
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

struct BlockIq4Nl {
    uint16_t d;       // IEEE FP16 block scale
    uint8_t  qs[16];  // split-16 nibbles: low=0..15, high=16..31 into kIq4NlTable[16]
};
static_assert(sizeof(BlockIq4Nl) == 18, "BlockIq4Nl must be 18 bytes");

struct BlockNvfp4 {
    uint8_t  d[4];    // 4 UE4M3 block-16 scales (bit 7 masked off; 0x7F -> 0.0f)
    uint8_t  qs[32];  // split-8 nibbles per 16-elem sub-block: qs[8*s+j] low=16*s+j, high=16*s+j+8
};
static_assert(sizeof(BlockNvfp4) == 36, "BlockNvfp4 must be 36 bytes");
#pragma pack(pop)

// 16-byte-aligned Dynamic Activation Q8_1 Block (32 elements -> 48 bytes = 3 x uint4)
struct alignas(16) SfQ8_1 {
    uint32_t qs[8];     // 32 signed int8 quants packed as 8 x int8x4 words (+0..+31)
    float    d;         // amax / 127.0f (+32)
    float    sum_all;   // d * sum_{i=0..31} qs_i (+36)
    int32_t  sum_lo16;  // sum_{i=0..15} qs_i (+40)
    int32_t  sum_hi16;  // sum_{i=16..31} qs_i (+44)
};
static_assert(sizeof(SfQ8_1) == 48, "SfQ8_1 must be 48 bytes");

// ---------------------------------------------------------------------------
// 3. Pre-Swizzled Lossless Tensor Core Weight Cache Descriptors
// ---------------------------------------------------------------------------
// Swizzled Q8_0 (exact 1.000x byte size of raw Q8_0, 100% bit-lossless):
//   frags : [rows/16, cols/32, 32] uint4  (m16n8k32 A-fragments per warp lane)
//   scales: [rows/16, cols/32, 8]  uint32 (packed half2 {d_row[g], d_row[g+8]})
struct SwizzledQ8_0 {
    const uint4*    frags        = nullptr;
    const uint32_t* scales       = nullptr;
    int32_t         rows         = 0;
    int32_t         cols         = 0;
};

// Swizzled Q6_K (exact 1.000x byte size of raw Q6_K, 100% bit-lossless):
//   ql_swiz: [rows/16, cols/256, 8, 32] uint2  (low 4 bits for sub0 & sub1, rows g & g+8)
//   qh_swiz: [rows/16, cols/256, 8, 32] uint32 (high 2 bits for sub0 & sub1, rows g & g+8)
//   sc_swiz: [rows/16, cols/256, 8, 8]  uint32 (4 x int8 {sc0_g, sc0_g8, sc1_g, sc1_g8})
//   d_swiz : [rows/16, cols/256, 8]     uint32 (packed half2 {d_g, d_g8})
struct SwizzledQ6_K {
    const uint2*    ql_swiz      = nullptr;
    const uint32_t* qh_swiz      = nullptr;
    const uint32_t* sc_swiz      = nullptr;
    const uint32_t* d_swiz       = nullptr;
    int32_t         rows         = 0;
    int32_t         cols         = 0;
};

// DFlash-only proxy. The original Q8_0 tensor remains authoritative.
// Scale the small LM weights into the normal UE4M3 range before rounding.
inline constexpr float kDraftWeightScale = 256.0f;
struct DraftNvfp4Head {
    const uint4* frags = nullptr;      // [rows/16, 32, 32] MMA A fragments
    const uint32_t* scales = nullptr;  // [rows/16, 32, 8, 2] UE4M3x4
    const int32_t* ids = nullptr;      // optional compact row -> physical token ID
    int base_rows = 0;                 // excludes MMA padding
    int frequent_rows = 0;             // optional prefix, also unpadded
};

// Experimental Q6_K -> NVFP4 cache. The group is contiguous along N,
// in the same order as the output pointers of the pair/triple launch.
inline constexpr float kDenseFp4WeightScale = 256.0f;
struct DenseFp4Group {
    const uint4* fragments;
    const uint32_t* scales;
    const void* source[3];
    int rows[3];
};

// ---------------------------------------------------------------------------
// 4. Persistent Device Workspace Layout (Zero dynamic alloc during forward!)
// ---------------------------------------------------------------------------
inline constexpr uint64_t kGemmWorkspaceMagic = 0x534647454D4D5753ULL; // "SFGEMMWS"

inline constexpr size_t kRoutedDownBytes = size_t{kWorkspaceChunkM} * kNumExpertsUsed * kHiddenSize * sizeof(float);
inline constexpr int kHeadBatchRows = 64;
inline constexpr int kHeadMaxTiles = 512 * 32;
inline constexpr int kHeadPartEntries = kHeadBatchRows * kHeadMaxTiles;
inline constexpr int kHeadStatsEntries = kHeadBatchRows * 512;
inline constexpr int kBoundedHeadMaxM = 32;

static_assert(kHiddenSize == 64 * 32, "The bounded head uses 64 Q8 blocks per row.");
struct TargetBoundsPass {
    int full;
    int seed[kBoundedHeadMaxM], count[kBoundedHeadMaxM];
    float norm[kBoundedHeadMaxM], cut[kBoundedHeadMaxM];
};
// One tile result and up to one candidate per tile per input share head_part_ids.
static_assert(2 * kBoundedHeadMaxM * kHeadMaxTiles <= kHeadPartEntries);
static_assert((kBoundedHeadMaxM / 8) * kHeadMaxTiles * 32 * sizeof(float4) <= kRoutedDownBytes);
static_assert(sizeof(TargetBoundsPass) <= kHeadStatsEntries * sizeof(float));

struct TargetHeadMemo {
    SfQ8_1 x[64];
    const uint4* frags;
    int token;
};

struct GemmWorkspaceView {
    uint64_t magic              = 0;
    int32_t  max_chunk_m        = 0;
    int32_t  pad0               = 0;

    // Shared dynamic quantized / normalized activation staging
    SfQ8_1*  q8_act             = nullptr; // [kWorkspaceChunkM, kMaxQ8BlocksPerRow] (60 MiB)
    uint16_t* f16_act           = nullptr; // [kWorkspaceChunkM, kMaxQ8Cols] FP16/BF16 staging (80 MiB)
    float*   f16_row_scale      = nullptr; // [kWorkspaceChunkM] dynamic FP32 scale per row

    // Hyper-Connection & PLE temporaries
    float*   hc_xn              = nullptr; // [kWorkspaceChunkM, 8192] (16 MiB)
    float*   hc_lo              = nullptr; // [kWorkspaceChunkM, 256]  (512 KiB)
    float*   ple_emb            = nullptr; // [kWorkspaceChunkM, 2048] (4 MiB)
    float*   ple_val            = nullptr; // [kWorkspaceChunkM, 2048] (4 MiB)
    float*   ple_norm_tmp       = nullptr; // [kWorkspaceChunkM, 8192] (16 MiB; used when d_ple_norm_out == nullptr)

    // MoE device-only routing, CSR grouping & expert intermediates
    float*   moe_logits         = nullptr; // [kWorkspaceChunkM, 256]  (512 KiB)
    int32_t* moe_topk_ids       = nullptr; // [kWorkspaceChunkM, 8]
    float*   moe_topk_w         = nullptr; // [kWorkspaceChunkM, 8]
    float*   moe_shexp_scale    = nullptr; // [kWorkspaceChunkM]
    int32_t* moe_counts         = nullptr; // [256]
    int32_t* moe_offsets        = nullptr; // [257]
    int32_t* moe_write_pos      = nullptr; // [256]
    int32_t* moe_sorted_pairs   = nullptr; // [kWorkspaceChunkM * 8] ((m << 3) | k)
    int32_t* moe_tile_expert    = nullptr; // [kMaxMoeTiles]
    int32_t* moe_tile_off       = nullptr; // [kMaxMoeTiles]
    int32_t* moe_tile_cnt       = nullptr; // [kMaxMoeTiles]
    int32_t* moe_num_tiles      = nullptr; // [1]
    float*   moe_shexp_gu       = nullptr; // [kWorkspaceChunkM, 1024] (gate + up / swiglu)
    float*   moe_routed_interm  = nullptr; // [kWorkspaceChunkM * 8, 512]  (8 MiB)
    float*   moe_routed_down    = nullptr; // [kWorkspaceChunkM * 8, 2048] (256 MiB)

    // LM head reductions. The bounded path also uses spare entries in
    // head_part_ids for surviving vocabulary rows and moe_routed_down for centers.
    float*   head_part_vals     = nullptr; // [64, 512 * 32]
    int32_t* head_part_ids      = nullptr; // [64, 512 * 32]
    float*   head_part_max      = nullptr; // [64, 512]
    float*   head_part_sumexp   = nullptr; // [64, 512]
    TargetHeadMemo* target_memo = nullptr;

    // DFlash2 candidate selector scratch when d_out_pair_scores == nullptr
    float*   df_pair_scores     = nullptr; // [64 * 32 * 32]

};

} // namespace sf::kernels::gemm_internal

namespace sf::kernels {

struct GemmWeightCache {
    bool bf16_moe_scratch = false;
    std::vector<void*> device_allocs;
    std::unordered_map<const void*, gemm_internal::SwizzledQ6_K> q6k_map;
    std::unordered_map<const void*, gemm_internal::SwizzledQ8_0> q80_map;
    std::unordered_map<const void*, gemm_internal::DraftNvfp4Head> draft_head_map;
    std::unordered_map<const void*, gemm_internal::DenseFp4Group> dense_fp4_groups;
    gemm_internal::GemmWorkspaceView ws_host{};

    // HC uses the same FP16 values as the native HC8 HMMA kernel.
    // Q6_K attention weights use a separate symmetric INT8 image.
    struct Projection {
        const uint4* fragments;
        const float* scales;
        const uint16_t* hc8_scale;
        TensorDType dtype;
        int rows, cols;
    };
    std::unordered_map<const void*, Projection> projections;

    const Projection* find_projection(const LinearWeight& w) const noexcept {
        const auto it = projections.find(w.data);
        if (it == projections.end()) return nullptr;
        const auto& p = it->second;
        return p.dtype == w.dtype && p.rows == w.rows && p.cols == w.cols &&
               p.hc8_scale == w.hc8_scale ? &p : nullptr;
    }

    struct DraftProjection {
        const uint8_t* packed;
        TensorDType dtype;
        int rows, cols;
    };
    std::unordered_map<const void*, DraftProjection> draft_projections;

    const uint8_t* find_draft_projection(const LinearWeight& w) const noexcept {
        const auto it = draft_projections.find(w.data);
        if (it == draft_projections.end()) return nullptr;
        const auto& p = it->second;
        return p.dtype == w.dtype && p.rows == w.rows && p.cols == w.cols ? p.packed : nullptr;
    }

    // Pre-swizzled lossless MMA-order BF16 cache for hot target projections (PLE key/value, MoE routers)
    std::unordered_map<const void*, const uint4*> bf16_swiz_map;

    const uint4* find_bf16_swiz(const LinearWeight& w) const noexcept {
        if (!w.data || w.dtype != TensorDType::BF16 || w.cols != kHiddenSize || (w.rows % 16) != 0)
            return nullptr;
        const auto it = bf16_swiz_map.find(w.data);
        return (it != bf16_swiz_map.end()) ? it->second : nullptr;
    }

    struct TargetBounds {
        const void* source = nullptr;
        int rows = 0;
        const uint2* centers = nullptr;  // [rows/16, 32 K pairs, 32 lanes, 2]
        const float* radius = nullptr;
        const int* invalid = nullptr;
    } target_bounds;

    const gemm_internal::SwizzledQ6_K* find_q6k(const void* data) const noexcept {
        auto it = q6k_map.find(data);
        return (it != q6k_map.end()) ? &it->second : nullptr;
    }
    const gemm_internal::SwizzledQ8_0* find_q80(const void* data) const noexcept {
        auto it = q80_map.find(data);
        return (it != q80_map.end()) ? &it->second : nullptr;
    }
    const gemm_internal::DraftNvfp4Head* find_draft_head(const void* data) const noexcept {
        auto it = draft_head_map.find(data);
        return (it != draft_head_map.end()) ? &it->second : nullptr;
    }
};

} // namespace sf::kernels

namespace sf::kernels::gemm_internal {

bool launch_dense_i8(const float* x, int M, const GemmWeightCache* cache, void* workspace,
                     cudaStream_t stream, const LinearWeight& a, float* ya,
                     const LinearWeight* b = nullptr, float* yb = nullptr,
                     const LinearWeight* c = nullptr, float* yc = nullptr);
void launch_gdn_i8_projection(GdnQ6Projection input, float* y, int M, cudaStream_t stream);

// Extract host-side GemmWorkspaceView from opaque `workspace` pointer WITHOUT any device-to-host sync!
// Note: We embed an aligned host-readable / mirrored header OR compute deterministic offsets directly from base ptr!
// Computing deterministic 256-byte-aligned offsets from `(uint8_t*)workspace` works in 0 ns on CPU AND inside CUDA Graphs!
inline size_t align256(size_t x) noexcept { return (x + 255ULL) & ~255ULL; }

inline GemmWorkspaceView make_workspace_view(void* base_ptr, size_t* out_total_bytes = nullptr) noexcept {
    uint8_t* base = static_cast<uint8_t*>(base_ptr);
    size_t off = 0;
    auto carve = [&](size_t bytes) -> void* {
        size_t cur = off;
        off += align256(bytes);
        return base ? static_cast<void*>(base + cur) : nullptr;
    };

    GemmWorkspaceView v{};
    v.magic       = kGemmWorkspaceMagic;
    v.max_chunk_m = kWorkspaceChunkM;

    const size_t M = static_cast<size_t>(kWorkspaceChunkM);
    v.q8_act          = static_cast<SfQ8_1*>(carve(M * kMaxQ8BlocksPerRow * sizeof(SfQ8_1)));
    v.f16_act         = static_cast<uint16_t*>(carve(M * kMaxQ8Cols * sizeof(uint16_t)));
    v.f16_row_scale   = static_cast<float*>(carve(M * kNumExpertsUsed * sizeof(float)));

    v.hc_xn           = static_cast<float*>(carve(M * kHcDim * sizeof(float)));
    v.hc_lo           = static_cast<float*>(carve(M * kHcLowRank * sizeof(float)));
    v.ple_emb         = static_cast<float*>(carve(M * kHiddenSize * sizeof(float)));
    v.ple_val         = static_cast<float*>(carve(M * kHiddenSize * sizeof(float)));

    v.moe_logits      = static_cast<float*>(carve(M * kNumExperts * sizeof(float)));
    v.moe_topk_ids    = static_cast<int32_t*>(carve(M * kNumExpertsUsed * sizeof(int32_t)));
    v.moe_topk_w      = static_cast<float*>(carve(M * kNumExpertsUsed * sizeof(float)));
    v.moe_shexp_scale = static_cast<float*>(carve(M * sizeof(float)));
    v.moe_counts      = static_cast<int32_t*>(carve(kNumExperts * sizeof(int32_t)));
    v.moe_offsets     = static_cast<int32_t*>(carve((kNumExperts + 1) * sizeof(int32_t)));
    v.moe_write_pos   = static_cast<int32_t*>(carve(kNumExperts * sizeof(int32_t)));
    v.moe_sorted_pairs= static_cast<int32_t*>(carve(M * kNumExpertsUsed * sizeof(int32_t)));
    v.moe_tile_expert = static_cast<int32_t*>(carve(kMaxMoeTiles * sizeof(int32_t)));
    v.moe_tile_off    = static_cast<int32_t*>(carve(kMaxMoeTiles * sizeof(int32_t)));
    v.moe_tile_cnt    = static_cast<int32_t*>(carve(kMaxMoeTiles * sizeof(int32_t)));
    v.moe_num_tiles   = static_cast<int32_t*>(carve(16 * sizeof(int32_t)));
    v.moe_shexp_gu    = static_cast<float*>(carve(M * 2 * kSharedExpertFfSize * sizeof(float)));
    v.moe_routed_interm = static_cast<float*>(carve(M * kNumExpertsUsed * kExpertFfSize * sizeof(float)));
    v.moe_routed_down = static_cast<float*>(carve(kRoutedDownBytes));
    // Safe non-overlapping alias: PLE runs only before blk.1.hc_attn, never concurrently with MoE!
    v.ple_norm_tmp    = v.moe_routed_down;

    v.head_part_vals  = static_cast<float*>(carve(kHeadPartEntries * sizeof(float)));
    v.head_part_ids   = static_cast<int32_t*>(carve(kHeadPartEntries * sizeof(int32_t)));
    v.head_part_max   = static_cast<float*>(carve(kHeadStatsEntries * sizeof(float)));
    v.head_part_sumexp= static_cast<float*>(carve(kHeadStatsEntries * sizeof(float)));
    v.df_pair_scores  = static_cast<float*>(carve(64ULL * 32 * 32 * sizeof(float)));
    v.target_memo = static_cast<TargetHeadMemo*>(carve(sizeof(TargetHeadMemo)));
    if (out_total_bytes) *out_total_bytes = off;
    return v;
}

// ---------------------------------------------------------------------------
// 5. Device Math, Conversion, Cache-Streaming & Blackwell Tensor Core Helpers
// ---------------------------------------------------------------------------
#ifndef SF_DIRECT
__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half_raw hr;
    hr.x = bits;
    return __half2float(__half(hr));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16_raw br = __nv_bfloat16(__float2bfloat16_rn(v));
    return br.x;
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float v) {
    __half_raw hr = __float2half_rn(v);
    return hr.x;
}

__device__ __forceinline__ uint32_t dup_fp16_scale_u32(float s) {
    const uint32_t h = static_cast<uint32_t>(f32_to_fp16_bits(s));
    return h | (h << 16);
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Streaming L2-non-polluting global loads (verified 253-265 GB/s on Spark N1X sm_121a)
__device__ __forceinline__ uint4 ld_cs_v4(const void* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#else
    v = * static_cast<const uint4*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint2 ld_cs_v2(const void* ptr) {
    uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
#else
    v = * static_cast<const uint2*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
#else
    v = * static_cast<const uint32_t*>(ptr);
#endif
    return v;
}

// Exact UE4M3 byte -> FP32 (ignores bit 7; 0x7F NaN -> 0.0f; subnormal mant * 2^-9; zero ldexpf call!)
__device__ __forceinline__ float ue4m3_to_f32(uint8_t raw) {
    const uint32_t u = raw & 0x7Fu;
    if (u == 0u || u == 0x7Fu) return 0.0f;
    const uint32_t exp  = u >> 3;
    const uint32_t mant = u & 0x7u;
    if (exp == 0u) {
        return static_cast<float>(mant) * (1.0f / 512.0f);
    }
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}

// Native sm_121a hardware decode of 4 packed bytes (8 E2M1 FP4 nibbles) into 4 x f16x2 (uint32_t) registers
__device__ __forceinline__ void cvt_e2m1x8_to_f16x2(uint32_t packed_8fp4, uint32_t (&out_f16x2)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(out_f16x2[0]), "=r"(out_f16x2[1]), "=r"(out_f16x2[2]), "=r"(out_f16x2[3])
        : "r"(packed_8fp4));
#else
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t b = (packed_8fp4 >> (8 * j)) & 0xFFu;
        __half2 h2 = __floats2half2_rn(kLut[b & 0xFu], kLut[b >> 4]);
        out_f16x2[j] = *reinterpret_cast<const uint32_t*>(&h2);
    }
#endif
}

// Scale an f16x2 word by a duplicated f16x2 scale word in pure registers (zero address-taken stack frame!)
__device__ __forceinline__ uint32_t scale_f16x2_u32(uint32_t f16x2_bits, uint32_t scale_dup_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(f16x2_bits), "r"(scale_dup_bits));
    return r;
#else
    __half2_raw vr{static_cast<uint16_t>(f16x2_bits & 0xFFFFu), static_cast<uint16_t>(f16x2_bits >> 16)};
    __half2_raw sr{static_cast<uint16_t>(scale_dup_bits & 0xFFFFu), static_cast<uint16_t>(scale_dup_bits >> 16)};
    __half2_raw rr = __hmul2(__half2(vr), __half2(sr));
    return static_cast<uint32_t>(rr.x) | (static_cast<uint32_t>(rr.y) << 16);
#endif
}

// NVFP4_PLANES (type 45) swizzled 512-byte scale tile index (128 rows x 4 groups per tile)
__host__ __device__ __forceinline__ size_t nvfp4_planes_scale_index(int row, int group, int cols) {
    return (static_cast<size_t>(row / 128) * static_cast<size_t>(cols / 64) + static_cast<size_t>(group / 4)) * 512ULL
         + static_cast<size_t>(row & 31) * 16ULL
         + static_cast<size_t>((row & 127) >> 5) * 4ULL
         + static_cast<size_t>(group & 3);
}

// ---------------------------------------------------------------------------
// 6. Blackwell sm_121a Tensor Core MMA Wrappers
// ---------------------------------------------------------------------------

// INT8 m16n8k32: D = A[16,32] * B[8,32]^T + C (205.73 TOPS on Spark N1X)
__device__ __forceinline__ void mma_s8_m16n8k32_zero(int32_t (&d)[4], uint32_t a0, uint32_t a1,
                                                     uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// INT8 m16n8k16: D = A[16,16] * B[8,16]^T (exact sub-block 16 dot for Q6_K!)
__device__ __forceinline__ void mma_s8_m16n8k16_zero(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}

// FP16 -> FP32 m16n8k16: D += A[16,16] * B[8,16]^T (104.56 TFLOPS, lossless E2M1*UE4M3 weights!)
__device__ __forceinline__ void mma_f16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1,
                                                 uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// BF16 -> FP32 m16n8k16: D += A[16,16] * B[8,16]^T (104.56 TFLOPS)
__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1,
                                                  uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// Native Blackwell NVFP4 W4A4 m16n8k64 block-16 UE4M3 (452.54 TFLOPS on Spark N1X sm_121a)
__device__ __forceinline__ void mma_nvfp4_m16n8k64_ue4m3(float (&d)[4], const uint32_t (&a)[4],
                                                         uint32_t b0, uint32_t b1,
                                                         uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t kZero = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                   "r"(b0), "r"(b1),
                   "r"(sfa), "h"(kZero), "h"(kZero),
                   "r"(sfb), "h"(kZero), "h"(kZero));
#endif
}

// Shared-memory & async pipeline PTX helpers for sm_121a mxf4nvf4 & cp.async.bulk kernels
__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x4_b16(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#endif
}

__device__ __forceinline__ void cp_async8_ca(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_u32_addr(dst)), "l"(src));
#endif
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32_addr(dst)), "l"(src));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// Conflict-free 64-byte row swizzle for ldmatrix.m8n8.x4 on E2M1 activation tiles
__device__ __forceinline__ int fp4_swz(int rr, int lb) {
    return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15);
}

// Sanitize 4 packed UE4M3 scale bytes: mask off bit 7 and map 0x7F (hardware NaN) -> 0x00 (0.0f) branchlessly
__device__ __forceinline__ uint32_t sanitize_ue4m3_x4(uint32_t v) {
    const uint32_t m  = v & 0x7f7f7f7fu;
    const uint32_t hi = ((m + 0x01010101u) & 0x80808080u) >> 7;
    const uint32_t eq7f = (hi << 7) - hi;
    return m & ~eq7f;
}

__device__ __forceinline__ float e2m1_mag_f32(uint32_t c) {
    const uint32_t m = c & 7u;
    if (m < 2u) return 0.5f * static_cast<float>(m);
    return ((m & 1u) ? 1.5f : 1.0f) * static_cast<float>(1u << ((m >> 1) - 1u));
}

// Pack 16 scaled floats into split-8 E2M1 sub-block layout (byte j: low=x[j], high=x[j+8])
__device__ __forceinline__ void pack_e2m1_sub16(const float (&x)[16], float inv, uint32_t (&w)[2]) {
    w[0] = w[1] = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint16_t c;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
            : "=h"(c) : "f"(x[j] * inv), "f"(x[j + 8] * inv));
        w[j >> 2] |= static_cast<uint32_t>(c & 0xffu) << (8 * (j & 3));
    }
#endif
}

// Subtract dequantized E2M1 sub-block from x[16] in place and return residual max |x|
__device__ __forceinline__ float subtract_e2m1_sub16(float (&x)[16], const uint32_t (&w)[2], float sd_g) {
    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t c = (w[(j & 7) >> 2] >> (8 * (j & 3) + (j >= 8 ? 4 : 0))) & 15u;
        const float d = e2m1_mag_f32(c) * sd_g;
        x[j] -= (c & 8u) ? -d : d;
        m = fmaxf(m, fabsf(x[j]));
    }
    return m;
}

// ---------------------------------------------------------------------------
// 7. Dynamic Activation Quantization Kernel (FP32 [M, cols] -> SfQ8_1 [M, cols/32])
//    1 sub-warp of 8 threads quantizes 32 floats (1 float4 per thread!) in 1 pass
// ---------------------------------------------------------------------------
__device__ __forceinline__ void quantize_block32_subwarp8(const float* __restrict__ row_x,
                                                          int blk32_idx, int sub_lane,
                                                          SfQ8_1* __restrict__ out_blk) {
    const float4 v = *reinterpret_cast<const float4*>(row_x + blk32_idx * 32 + sub_lane * 4);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 8));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv_d)));
    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv_d)));
    const int q2 = max(-127, min(127, __float2int_rn(v.z * inv_d)));
    const int q3 = max(-127, min(127, __float2int_rn(v.w * inv_d)));

    const uint32_t packed = (static_cast<uint32_t>(q0 & 0xFF))
                          | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                          | (static_cast<uint32_t>(q2 & 0xFF) << 16)
                          | (static_cast<uint32_t>(q3 & 0xFF) << 24);
    out_blk->qs[sub_lane] = packed;

    int s4 = q0 + q1 + q2 + q3;
    // Reduce within half-subwarp of 4 lanes (0..3 = lo16, 4..7 = hi16)
    s4 += __shfl_xor_sync(0xffffffffu, s4, 1, 4);
    s4 += __shfl_xor_sync(0xffffffffu, s4, 2, 4);
    const int s_other = __shfl_xor_sync(0xffffffffu, s4, 4, 8);
    if (sub_lane == 0) {
        out_blk->d        = d;
        out_blk->sum_lo16 = s4;
        out_blk->sum_hi16 = s_other;
        out_blk->sum_all  = d * static_cast<float>(s4 + s_other);
    }
}

#endif // !SF_DIRECT

// Dense projection and activation quantization launchers (sf_dense_linear.cu)
void launch_bf16_linear(const LinearWeight& W, const float* d_x, float* d_y, int M,
                        cudaStream_t stream, int reference_rows = 0);

void launch_quantize_q8_1(const float* d_x, SfQ8_1* d_q8, int M, int cols, cudaStream_t stream);

void launch_shared_pair_from_slabs(const SwizzledQ6_K& gate, const SwizzledQ6_K& up, float* y0,
                                   float* y1, const SfQ8_1* scratch, int rows, cudaStream_t stream);

// Cross-TU declarations for cached/direct Q8_0 & Q6_K GEMMs (defined in sf_dense_linear.cu)
void launch_q8_0_with_prequant(const LinearWeight& W, const SwizzledQ8_0* swiz,
                               const SfQ8_1* d_q8, int q8_row_stride,
                               float* d_y, int y_row_stride, int M, cudaStream_t stream);

void launch_q6_k_with_prequant(const LinearWeight& W, const SwizzledQ6_K* swiz,
                               const SfQ8_1* d_q8, int q8_row_stride,
                               float* d_y, int y_row_stride, int M, cudaStream_t stream);

} // namespace sf::kernels::gemm_internal
