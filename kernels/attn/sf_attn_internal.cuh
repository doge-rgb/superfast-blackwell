#pragma once
// ============================================================================
// kernels/attn/sf_attn_internal.cuh
// Internal data structures & Blackwell sm_121a device primitives for:
//   - Multi-slot COW Paged Quantized KV Cache (INT8 / FP8 / BF16) + Block-4 Indexer
//   - 30-Layer Gated DeltaNet (GDN) Recurrent State & Tree Rollback Staging
//   - 10-Layer Qwen Sparse Attention (QSA) + Block-4 ReLU Indexer + Split-KV GQA
//   - 5-Layer DFlash2 Causal Sliding-Window (2048) GQA Block Drafter Attention
// ============================================================================

#include "sf_config.h"
#include "sf_model.hpp"
#include "sf_kernels.cuh"

#ifdef SF_DIRECT
#include "sf_gpu.hpp"
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sf::kernels {

// Quantization group width for INT8 and FP8 paged KV cache (256 / 64 = 4 FP16 scales per head)
inline constexpr int kKvQuantGroup          = 64;
inline constexpr int kKvScaleGroups         = kQsaHeadDim / kKvQuantGroup; // 4
inline constexpr int kQsaIdxBlocksPerPage   = kKvPageSize / kQsaIdxBlock;  // 64 / 4 = 16
inline constexpr int kQsaGqaGroup           = kQsaHeads / kQsaKvHeads;     // 16 / 2 = 8
inline constexpr int kQsaSelectionMaxCells  = kQsaIdxTopKCells + kQsaIdxBlock - 1; // 2048 + 3 = 2051

// Split-KV parallelism for decode/verify (32 splits x 2 KV heads = 64 CTAs even at M=1 -> saturates all SMs)
inline constexpr int kQsaDecodeSplits       = 32;

// DFlash2 ring capacity: window (2048) + headroom (64) = 2112 cells
inline constexpr int kDfRingCap             = kDfWindow + 64; // 2112
inline constexpr int kDfGqaGroup            = kDfHeads / kDfKvHeads; // 16 / 2 = 8
inline constexpr int kDfDecodeSplits        = 16;

// Maximum speculative branch completed indexer blocks per pass (max_tree_nodes / 4 + 2 <= 18, pad to 20)
inline constexpr int kMaxSpecIdxBlocks      = (kMaxTreeNodes / kQsaIdxBlock) + 4; // 20

// Maximum prefill batch chunk size for preallocated indexer/attention workspaces
inline constexpr int kAttnMaxPrefillChunk   = 4096;

// ============================================================================
// Device-side POD view of AttnStatePool (passed by value to CUDA kernels so
// every pointer is constant across CUDA Graph captures!)
// ============================================================================
struct AttnPoolDeviceView {
    int             max_slots           = 0;
    int             max_context         = 0;
    int             max_pages_per_slot  = 0;
    int             num_phys_pages      = 0;
    int             max_tree_nodes      = 0;
    KvPrecision     kv_precision        = KvPrecision::INT8;

    // Per-slot logical sequence length [max_slots] on device
    int32_t*        d_slot_seq_len      = nullptr;

    // Paged QSA KV + Block-4 Indexer Pool:
    // Page table: [max_slots, max_pages_per_slot] -> phys_page in [0, num_phys_pages) (-1 if unmapped)
    int32_t*        d_page_table        = nullptr;

    // Physical page storage across all 10 QSA layers:
    // Layout for INT8 / FP8:
    //   codes : [num_phys_pages, kNumQsaLayers, kQsaKvHeads, kKvPageSize, kQsaHeadDim] (uint8_t / int8_t)
    //   scales: [num_phys_pages, kNumQsaLayers, kQsaKvHeads, kKvPageSize, kKvScaleGroups] (uint16_t FP16 bits)
    // Layout for BF16:
    //   bf16  : [num_phys_pages, kNumQsaLayers, kQsaKvHeads, kKvPageSize, kQsaHeadDim] (uint16_t BF16 bits)
    uint8_t*        d_kv_k_codes        = nullptr;
    uint8_t*        d_kv_v_codes        = nullptr;
    uint16_t*       d_kv_k_scales       = nullptr;
    uint16_t*       d_kv_v_scales       = nullptr;
    uint16_t*       d_kv_k_bf16         = nullptr;
    uint16_t*       d_kv_v_bf16         = nullptr;

    // Paged Block-4 Indexer finalized pooled keys:
    // [num_phys_pages, kNumQsaLayers, kQsaIdxBlocksPerPage(16), kQsaIdxKeyDim(128)] FP32
    float*          d_page_idx_pooled   = nullptr;

    // Per-slot QSA Indexer running tail & spare ("dead") key:
    //   d_idx_tail: [max_slots, kNumQsaLayers, 3, 128] FP32
    //   d_idx_dead: [max_slots, kNumQsaLayers, 128]    FP32
    float*          d_idx_tail          = nullptr;
    float*          d_idx_dead          = nullptr;

    // Device table of each QSA layer's `indexer.k_norm.weight` pointer [kNumQsaLayers] (populated by launch_qsa_attention)
    const float**   d_qsa_idx_k_norm_ptrs = nullptr;

    // 30-Layer GDN Committed Recurrent States & Conv1D Rings:
    //   d_gdn_state: [max_slots, kNumGdnLayers(30), kGdnVHeads(32), 128, 128] FP32
    //   d_gdn_conv : [max_slots, kNumGdnLayers(30), 3, kGdnConvChannels(8192)] FP32
    float*          d_gdn_state         = nullptr;
    float*          d_gdn_conv          = nullptr;

    // 5-Layer DFlash2 2048-Window KV Rings (FP16 bits):
    //   d_df_k_ring: [max_slots, kDfLayers(5), kDfRingCap(2112), kDfKvHeads(2), kDfHeadDim(128)] uint16_t
    //   d_df_v_ring: [max_slots, kDfLayers(5), kDfRingCap(2112), kDfKvHeads(2), kDfHeadDim(128)] uint16_t
    uint16_t*       d_df_k_ring         = nullptr;
    uint16_t*       d_df_v_ring         = nullptr;

    // Exact Cody-Waite (hi12, mid12, lo24, 0) turns-per-token RoPE frequencies (0 FP64 instructions, 1-ULP to 16M ctx!):
    //   d_inv_freq64 : [32] float4 (theta = 1e7, n_rot = 64 for QSA & Indexer)
    //   d_inv_freq128: [64] float4 (theta = 1e7, n_rot = 128 for DFlash2)
    const float4*   d_inv_freq64        = nullptr;
    const float4*   d_inv_freq128       = nullptr;

    // ------------------------------------------------------------------------
    // Speculative Tree Staging Buffers (for O(1) commit / rollback!)
    // ------------------------------------------------------------------------
    // GDN staging across all 30 layers for [max_tree_nodes]:
    float*          d_spec_gdn_qkv      = nullptr; // [30, max_tree_nodes, 8192]
    float*          d_spec_gdn_kn       = nullptr; // [30, max_tree_nodes, 16, 128]
    float*          d_spec_gdn_v        = nullptr; // [30, max_tree_nodes, 32, 128]
    float*          d_spec_gdn_gate     = nullptr; // [30, max_tree_nodes, 32]
    float*          d_spec_gdn_beta     = nullptr; // [30, max_tree_nodes, 32]

    // QSA staging across all 10 layers for [max_tree_nodes]:
    uint8_t*        d_spec_qsa_k_codes  = nullptr; // [10, max_tree_nodes, 2, 256]
    uint8_t*        d_spec_qsa_v_codes  = nullptr; // [10, max_tree_nodes, 2, 256]
    uint16_t*       d_spec_qsa_k_scales = nullptr; // [10, max_tree_nodes, 2, 4]
    uint16_t*       d_spec_qsa_v_scales = nullptr; // [10, max_tree_nodes, 2, 4]
    uint16_t*       d_spec_qsa_k_bf16   = nullptr; // [10, max_tree_nodes, 2, 256]
    uint16_t*       d_spec_qsa_v_bf16   = nullptr; // [10, max_tree_nodes, 2, 256]
    float*          d_spec_qsa_idx_raw  = nullptr; // [10, max_tree_nodes, 128] (post-fp16 rounded raw key)

    // ------------------------------------------------------------------------
    // Transient Kernel Scratch Workspaces (reused across layers on stream)
    // ------------------------------------------------------------------------
    float*          d_scratch_q         = nullptr; // [max_work_rows, 16, 256] FP32 normed+rotated Q
    float*          d_scratch_q_idx     = nullptr; // [max_work_rows, 4, 128]  FP32 normed+rotated idx Q
    float*          d_scratch_k_idx     = nullptr; // [max_work_rows, 128]     FP32 raw idx K
    float*          d_scratch_branch_p  = nullptr; // [max_tree_nodes, kMaxSpecIdxBlocks, 128] branch pooled idx keys
    float*          d_scratch_scores    = nullptr; // [score_batch_rows, max_blocks_per_slot] block scores
    int32_t*        d_scratch_sel_ids   = nullptr; // [max_work_rows, kQsaSelectionMaxCells] selected logical pos
    int32_t*        d_scratch_sel_cnt   = nullptr; // [max_work_rows] selected count per row
    float*          d_scratch_split_o   = nullptr; // [max_tree_nodes, kQsaDecodeSplits, 16, 256] Split-KV partials
    float*          d_scratch_split_m   = nullptr; // [max_tree_nodes, kQsaDecodeSplits, 16]
    float*          d_scratch_split_l   = nullptr; // [max_tree_nodes, kQsaDecodeSplits, 16]
    float*          d_scratch_gdn_ab    = nullptr; // [max_work_rows, 2 * 32] GDN gate & beta
    void*           d_scratch_gdn_chunk = nullptr; // Chunked Tensor Core GDN prefill packet workspace
    size_t          gdn_chunk_bytes     = 0;
    int             max_work_rows       = 0;
    int             score_batch_rows    = 0;
    int             max_blocks_per_slot = 0;
    int32_t*        image_grids         = nullptr; // [slot,16,4] start, count, nx, ny
};
static_assert(sizeof(AttnPoolDeviceView) == 392 && alignof(AttnPoolDeviceView) == 8);
static_assert(offsetof(AttnPoolDeviceView, max_slots) == 0);
static_assert(offsetof(AttnPoolDeviceView, max_context) == 4);
static_assert(offsetof(AttnPoolDeviceView, max_pages_per_slot) == 8);
static_assert(offsetof(AttnPoolDeviceView, num_phys_pages) == 12);
static_assert(offsetof(AttnPoolDeviceView, max_tree_nodes) == 16);
static_assert(offsetof(AttnPoolDeviceView, kv_precision) == 20);
static_assert(offsetof(AttnPoolDeviceView, d_slot_seq_len) == 24);
static_assert(offsetof(AttnPoolDeviceView, d_page_table) == 32);
static_assert(offsetof(AttnPoolDeviceView, d_kv_k_codes) == 40);
static_assert(offsetof(AttnPoolDeviceView, d_kv_v_codes) == 48);
static_assert(offsetof(AttnPoolDeviceView, d_kv_k_scales) == 56);
static_assert(offsetof(AttnPoolDeviceView, d_kv_v_scales) == 64);
static_assert(offsetof(AttnPoolDeviceView, d_kv_k_bf16) == 72);
static_assert(offsetof(AttnPoolDeviceView, d_kv_v_bf16) == 80);
static_assert(offsetof(AttnPoolDeviceView, d_page_idx_pooled) == 88);
static_assert(offsetof(AttnPoolDeviceView, d_idx_tail) == 96);
static_assert(offsetof(AttnPoolDeviceView, d_idx_dead) == 104);
static_assert(offsetof(AttnPoolDeviceView, d_qsa_idx_k_norm_ptrs) == 112);
static_assert(offsetof(AttnPoolDeviceView, d_gdn_state) == 120);
static_assert(offsetof(AttnPoolDeviceView, d_gdn_conv) == 128);
static_assert(offsetof(AttnPoolDeviceView, d_df_k_ring) == 136);
static_assert(offsetof(AttnPoolDeviceView, d_df_v_ring) == 144);
static_assert(offsetof(AttnPoolDeviceView, d_inv_freq64) == 152);
static_assert(offsetof(AttnPoolDeviceView, d_inv_freq128) == 160);
static_assert(offsetof(AttnPoolDeviceView, d_spec_gdn_qkv) == 168);
static_assert(offsetof(AttnPoolDeviceView, d_spec_gdn_kn) == 176);
static_assert(offsetof(AttnPoolDeviceView, d_spec_gdn_v) == 184);
static_assert(offsetof(AttnPoolDeviceView, d_spec_gdn_gate) == 192);
static_assert(offsetof(AttnPoolDeviceView, d_spec_gdn_beta) == 200);
static_assert(offsetof(AttnPoolDeviceView, d_spec_qsa_k_codes) == 208);
static_assert(offsetof(AttnPoolDeviceView, d_spec_qsa_v_codes) == 216);
static_assert(offsetof(AttnPoolDeviceView, d_spec_qsa_k_scales) == 224);
static_assert(offsetof(AttnPoolDeviceView, d_spec_qsa_v_scales) == 232);
static_assert(offsetof(AttnPoolDeviceView, d_spec_qsa_k_bf16) == 240);
static_assert(offsetof(AttnPoolDeviceView, d_spec_qsa_v_bf16) == 248);
static_assert(offsetof(AttnPoolDeviceView, d_spec_qsa_idx_raw) == 256);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_q) == 264);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_q_idx) == 272);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_k_idx) == 280);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_branch_p) == 288);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_scores) == 296);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_sel_ids) == 304);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_sel_cnt) == 312);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_split_o) == 320);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_split_m) == 328);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_split_l) == 336);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_gdn_ab) == 344);
static_assert(offsetof(AttnPoolDeviceView, d_scratch_gdn_chunk) == 352);
static_assert(offsetof(AttnPoolDeviceView, gdn_chunk_bytes) == 360);
static_assert(offsetof(AttnPoolDeviceView, max_work_rows) == 368);
static_assert(offsetof(AttnPoolDeviceView, score_batch_rows) == 372);
static_assert(offsetof(AttnPoolDeviceView, max_blocks_per_slot) == 376);

struct PageSpinLock {
    std::atomic_flag flag = ATOMIC_FLAG_INIT;
    void lock() noexcept {
        while (flag.test_and_set(std::memory_order_acquire)) {}
    }
    void unlock() noexcept {
        flag.clear(std::memory_order_release);
    }
};

struct PageLockGuard {
    PageSpinLock& mu;
    explicit PageLockGuard(PageSpinLock& m) noexcept : mu(m) { mu.lock(); }
    ~PageLockGuard() { mu.unlock(); }
};

struct AttnStatePool {
    AttnPoolConfig              cfg;
    AttnPoolDeviceView          view;

    // Host-side Copy-On-Write (COW) physical page allocator & page table mirror
    PageSpinLock                page_mu;
    std::vector<int32_t>        h_page_table;     // [max_slots * max_pages_per_slot], -1 = unmapped
    std::vector<int32_t>        h_page_refcount;  // [num_phys_pages], 0 = free
    std::vector<int32_t>        free_pages;       // stack of free physical page IDs
    int                         initial_floor_pages = 0;

    // Owned device allocations for clean teardown
    std::vector<void*>          allocs;
    size_t                      allocated_bytes = 0;
};

// Host helper (implemented in sf_attn_pool.cu): ensures logical pages [p_begin, p_end) of `slot`
// are mapped to exclusive writable (`refcount == 1`) physical pages, performing COW copy if shared.
bool attn_ensure_writable_pages(AttnStatePool* pool, int slot, int tok_begin, int tok_end, cudaStream_t stream);

// ============================================================================
// Blackwell sm_121a Device Primitives & Math Helpers
// ============================================================================

#ifndef SF_DIRECT
__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = bits;
    return static_cast<float>(f8);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float clamp_finite_f32(float x) {
    if (!isfinite(x)) return 0.0f;
    return fmaxf(-65504.0f * 127.0f, fminf(65504.0f * 127.0f, x));
}

// High-accuracy zero-FP64 Cody-Waite (12+12+24 bit) sin/cos for 1M-16M context NeoX RoPE (< 1 ULP, 0 F64 SASS!)
__device__ __forceinline__ void rope_sincos_exact(int32_t pos, float4 inv_turns, float& out_cos, float& out_sin) {
    constexpr float kTwoPiF = 6.283185307179586476925286766559f;
    const float p_hi = static_cast<float>(pos & ~4095);
    const float p_lo = static_cast<float>(pos & 4095);
    float r = p_hi * inv_turns.x;
    r -= rintf(r);
    r = fmaf(p_lo, inv_turns.x, r);
    r -= rintf(r);
    r = fmaf(p_hi, inv_turns.y, r);
    r -= rintf(r);
    r = fmaf(p_lo, inv_turns.y, r);
    r -= rintf(r);
    r = fmaf(static_cast<float>(pos), inv_turns.z, r);
    r -= rintf(r);
    // The nearest-integer reduction above bounds the angle by pi.
    const float angle = r * kTwoPiF;
    __builtin_assume(fabsf(angle) < 4.0f);
    sincosf(angle, &out_sin, &out_cos);
}

// Blackwell / Hopper / Ampere Tensor Core BF16 m16n8k16 MMA: D = A * B + C (FP32 accumulate)
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(float (&d)[4],
                                                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Resolve VerifyTreeMeta per-row fields on device without ANY host sync:
//   - slot_m      : sequence slot in [0, max_slots)
//   - pos_m       : logical sequence position (< 0 if padded inactive row!)
//   - tree_mask_m : 64-bit ancestor bitmask within [0..M-1] (bit j=1 iff j <= m is ancestor of m, incl. self)
//   - parent_m    : immediate intra-tree parent in [0..m-1], or -1 if root of this pass
//   - past_len_m  : committed KV sequence length in `slot_m` BEFORE this pass
__device__ __forceinline__ bool resolve_tree_row(
    const VerifyTreeMeta& meta,
    const AttnPoolDeviceView& pv,
    int m,
    int& slot_m,
    int& pos_m,
    uint64_t& tree_mask_m,
    int& parent_m,
    int& past_len_m
) {
    if (m < 0 || m >= meta.M) {
        pos_m = -1;
        return false;
    }
    if (meta.d_active_row != nullptr && meta.d_active_row[m] == 0) {
        pos_m = -1;
        return false;
    }
    slot_m = (meta.d_slots != nullptr) ? meta.d_slots[m] : meta.slot;
    if (slot_m < 0 || slot_m >= pv.max_slots) {
        pos_m = -1;
        return false;
    }

    // Reconstruct tree_mask_m and parent_m regardless of which subset the caller provided
    if (meta.d_tree_mask != nullptr) {
        tree_mask_m = meta.d_tree_mask[m];
        if (tree_mask_m == 0ULL) {
            // Check if caller left mask 0 on an active row or padded row
            if (meta.d_pos != nullptr && meta.d_pos[m] < 0) {
                pos_m = -1;
                return false;
            }
            tree_mask_m = (m < 64) ? (1ULL << m) : 0ULL;
        }
        if (meta.d_parent_idx != nullptr) {
            parent_m = meta.d_parent_idx[m];
        } else {
            const uint64_t strict_anc = (m > 0 && m <= 64) ? (tree_mask_m & ((1ULL << m) - 1ULL)) : 0ULL;
            parent_m = (strict_anc != 0ULL) ? (63 - __clzll(strict_anc)) : -1;
        }
    } else if (meta.d_parent_idx != nullptr) {
        parent_m = meta.d_parent_idx[m];
        uint64_t mask = 0ULL;
        int cur = m;
        int guard = 0;
        while (cur >= 0 && cur < meta.M && cur < 64 && guard < 64) {
            mask |= (1ULL << cur);
            cur = meta.d_parent_idx[cur];
            ++guard;
        }
        tree_mask_m = mask;
    } else {
        // Linear chain (single slot) or multi-slot batch
        uint64_t mask = (m < 64) ? (1ULL << m) : 0ULL;
        int prev_same_slot = -1;
        for (int j = 0; j < m && j < 64; ++j) {
            if (meta.d_active_row != nullptr && meta.d_active_row[j] == 0) continue;
            const int sj = (meta.d_slots != nullptr) ? meta.d_slots[j] : meta.slot;
            const int pj = (meta.d_pos != nullptr) ? meta.d_pos[j] : 0;
            if (sj == slot_m && pj >= 0) {
                mask |= (1ULL << j);
                prev_same_slot = j;
            }
        }
        tree_mask_m = mask;
        parent_m = prev_same_slot;
    }

    const int depth = (tree_mask_m != 0ULL) ? (__popcll(tree_mask_m) - 1) : 0;

    if (meta.d_pos != nullptr) {
        pos_m = meta.d_pos[m];
        if (pos_m < 0) return false; // Padded inactive row in static CUDA Graph bucket!
        past_len_m = pos_m - depth;
    } else {
        int base = 0;
        if (meta.d_past_len != nullptr) {
            base = (meta.d_slots != nullptr) ? meta.d_past_len[slot_m] : meta.d_past_len[0];
        } else {
            base = pv.d_slot_seq_len[slot_m];
        }
        past_len_m = base;
        pos_m = base + depth;
    }
    if (past_len_m < 0) past_len_m = 0;
    return pos_m >= 0 && pos_m < pv.max_context;
}

// ============================================================================
// Paged KV Addressing & Quantize/Dequantize Helpers
// ============================================================================

// Text positions after a merged grid advance by max(nx,ny) cells.
__device__ inline int image_pos(const AttnPoolDeviceView& pv, int slot, int pos, int pair) {
    if (!pv.image_grids) return pos;
    const int32_t* grid = pv.image_grids + slot * kMaxImages * 4;
    int delta = 0;
    #pragma unroll 1
    for (int i=0; i<kMaxImages; ++i,grid+=4) {
        const int off=pos-grid[0], n=grid[1];
        if (!n || off<0) break;
        if (off<n) return grid[0]+delta+(pair%3==0 ? 0 : pair%3==1 ? off/grid[2] : off%grid[2]);
        delta += max(grid[2],grid[3])-n;
    }
    return pos+delta;
}

// Physical row index for (phys_page, qsa_layer, kv_head, cell_in_page):
//   ((((phys_page * kNumQsaLayers) + qsa_layer) * kQsaKvHeads + kv_head) * kKvPageSize + cell_in_page)
__device__ __forceinline__ size_t paged_kv_row_idx(int phys_page, int qsa_layer, int kv_head, int cell_in_page) {
    return ((((static_cast<size_t>(phys_page) * kNumQsaLayers) + static_cast<size_t>(qsa_layer)) * kQsaKvHeads +
             static_cast<size_t>(kv_head)) *
                kKvPageSize +
            static_cast<size_t>(cell_in_page));
}

// Physical row index for finalized Block-4 Indexer pooled key (16 blocks per 64-cell page):
//   (((phys_page * kNumQsaLayers) + qsa_layer) * kQsaIdxBlocksPerPage + block_in_page) * kQsaIdxKeyDim
__device__ __forceinline__ size_t paged_idx_pooled_offset(int phys_page, int qsa_layer, int block_in_page) {
    return (((static_cast<size_t>(phys_page) * kNumQsaLayers) + static_cast<size_t>(qsa_layer)) *
                kQsaIdxBlocksPerPage +
            static_cast<size_t>(block_in_page)) *
           kQsaIdxKeyDim;
}

// Speculative staging KV row index for (qsa_layer, node_m, kv_head):
__device__ __forceinline__ size_t spec_kv_row_idx(int max_tree_nodes, int qsa_layer, int node_m, int kv_head) {
    return ((static_cast<size_t>(qsa_layer) * static_cast<size_t>(max_tree_nodes) + static_cast<size_t>(node_m)) *
                kQsaKvHeads +
            static_cast<size_t>(kv_head));
}

// Physical strides. Scale storage is addressed in 16-bit words even
// when each word contains two neighboring E4M3 scales.
__device__ __forceinline__ int kv_codes(KvPrecision p) {
    return p == KvPrecision::NVFP4 ? kQsaHeadDim/2 : kQsaHeadDim;
}
__device__ __forceinline__ int kv_scales(KvPrecision p) {
    return p == KvPrecision::NVFP4 ? kQsaHeadDim/32 : kKvScaleGroups;
}
__device__ __forceinline__ float2 kv_e2m1_pair(uint16_t b) {
    uint32_t x;
    asm("{ .reg .b8 t; cvt.u8.u16 t,%1; cvt.rn.f16x2.e2m1x2 %0,t; }" : "=r"(x) : "h"(b));
    return make_float2(fp16_bits_to_f32(x & 65535), fp16_bits_to_f32(x >> 16));
}

// Quantize one 256-dim KV head row across 256 threads (thread d owns dim d in [0..255], 2 warps per 64-dim group)
__device__ __forceinline__ void quantize_kv_head256(
    KvPrecision prec,
    float val_d,
    int d,
    float* smem_wmax8, // [8] shared floats
    uint8_t* dst_codes,
    uint16_t* dst_scales,
    uint16_t* dst_bf16
) {
    if (prec == KvPrecision::BF16) {
        dst_bf16[d] = f32_to_bf16_bits(val_d);
        return;
    }
    const float x = clamp_finite_f32(val_d);
    float a = fabsf(x);
    if (prec == KvPrecision::NVFP4) {
        #pragma unroll
        for (int i = 8; i; i >>= 1)
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, i, 16));
        const uint8_t s = f32_to_fp8_e4m3(fminf(a / 6.f, 448.f));
        const float scale = fp8_e4m3_to_f32(s);
        const float v = scale > 0.f ? x / scale : 0.f;
        const float next = __shfl_xor_sync(0xffffffffu, v, 1);
        if (!(d & 1)) {
            uint16_t pair;
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t,%2,%1; cvt.u16.u8 %0,t; }"
                : "=h"(pair) : "f"(v), "f"(next));
            dst_codes[d / 2] = static_cast<uint8_t>(pair);
        }
        if (!(d & 15)) reinterpret_cast<uint8_t*>(dst_scales)[d / 16] = s;
        return;
    }
    a = warp_max_f32(a);
    if ((d & 31) == 0) smem_wmax8[d >> 5] = a;
    __syncthreads();
    const int g = d >> 6; // 0..3 (group of 64)
    const float amax = fmaxf(smem_wmax8[2 * g], smem_wmax8[2 * g + 1]);
    if (prec == KvPrecision::INT8) {
        const uint16_t sbits = f32_to_fp16_bits(amax / 127.0f);
        const float sf = fp16_bits_to_f32(sbits);
        int q = 0;
        if (sf > 0.0f && isfinite(sf)) {
            const float rq = rintf(x / sf);
            q = rq < -127.0f ? -127 : (rq > 127.0f ? 127 : static_cast<int>(rq));
        }
        reinterpret_cast<int8_t*>(dst_codes)[d] = static_cast<int8_t>(q);
        if ((d & 63) == 0) dst_scales[g] = sbits;
    } else {
        // KvPrecision::FP8 (E4M3 + FP16 group-64 scale)
        const uint16_t sbits = f32_to_fp16_bits(amax / 448.0f);
        const float sf = fp16_bits_to_f32(sbits);
        const float scaled = (sf > 0.0f && isfinite(sf)) ? (x / sf) : 0.0f;
        dst_codes[d] = f32_to_fp8_e4m3(scaled);
        if ((d & 63) == 0) dst_scales[g] = sbits;
    }
    __syncthreads();
}

// Load & dequantize 4 contiguous floats [d0..d0+3] from a quantized KV row (d0 must be 4-aligned)
__device__ __forceinline__ float4 load_kv_float4(
    KvPrecision prec,
    size_t row_idx,
    int d0,
    const uint8_t* codes_base,
    const uint16_t* scales_base,
    const uint16_t* bf16_base
) {
    if (prec == KvPrecision::BF16) {
        const uint2 u = *reinterpret_cast<const uint2*>(bf16_base + row_idx * kQsaHeadDim + d0);
        return make_float4(
            bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
            bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16)),
            bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
            bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16))
        );
    }
    if (prec == KvPrecision::NVFP4) {
        const float scale = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(scales_base)[row_idx * 16 + d0 / 16]);
        const uint16_t pair = reinterpret_cast<const uint16_t*>(codes_base)[row_idx * 64 + d0 / 4];
        const float2 a = kv_e2m1_pair(pair), b = kv_e2m1_pair(pair >> 8);
        return make_float4(scale*a.x, scale*a.y, scale*b.x, scale*b.y);
    }
    const uint16_t sbits = scales_base[row_idx * kKvScaleGroups + (d0 >> 6)];
    const float sc0 = fp16_bits_to_f32(sbits);
    const float sc  = isfinite(sc0) ? sc0 : 0.0f;
    const uint32_t packed = *reinterpret_cast<const uint32_t*>(codes_base + row_idx * kQsaHeadDim + d0);
    if (prec == KvPrecision::INT8) {
        const int8_t c0 = static_cast<int8_t>(packed & 0xffu);
        const int8_t c1 = static_cast<int8_t>((packed >> 8) & 0xffu);
        const int8_t c2 = static_cast<int8_t>((packed >> 16) & 0xffu);
        const int8_t c3 = static_cast<int8_t>((packed >> 24) & 0xffu);
        return make_float4(c0 * sc, c1 * sc, c2 * sc, c3 * sc);
    } else {
        const float f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(packed & 0xffu)) * sc;
        const float f1 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 8) & 0xffu)) * sc;
        const float f2 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 16) & 0xffu)) * sc;
        const float f3 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 24) & 0xffu)) * sc;
        return make_float4(f0, f1, f2, f3);
    }
}

// Single-element KV dequantize (for dimension-parallel V accumulation)
__device__ __forceinline__ float load_kv_scalar(
    KvPrecision prec,
    size_t row_idx,
    int d,
    const uint8_t* codes_base,
    const uint16_t* scales_base,
    const uint16_t* bf16_base
) {
    if (prec == KvPrecision::BF16) {
        return bf16_bits_to_f32(bf16_base[row_idx * kQsaHeadDim + d]);
    }
    if (prec == KvPrecision::NVFP4) {
        const float2 ab = kv_e2m1_pair(codes_base[row_idx * 128 + d / 2]);
        const float scale = fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(scales_base)[row_idx * 16 + d / 16]);
        return (d & 1 ? ab.y : ab.x) * scale;
    }
    const uint16_t sbits = scales_base[row_idx * kKvScaleGroups + (d >> 6)];
    const float sc0 = fp16_bits_to_f32(sbits);
    const float sc  = isfinite(sc0) ? sc0 : 0.0f;
    const uint8_t raw = codes_base[row_idx * kQsaHeadDim + d];
    if (prec == KvPrecision::INT8) {
        return static_cast<float>(static_cast<int8_t>(raw)) * sc;
    } else {
        return fp8_e4m3_to_f32(raw) * sc;
    }
}

#endif // !SF_DIRECT

} // namespace sf::kernels
