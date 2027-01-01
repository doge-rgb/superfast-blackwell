#pragma once
// ============================================================================
// src/engine/engine_kernels.cuh — CUDA-Graph Forward Pass Emitter & Device
//   Workspace Descriptors for 40-Layer qwen4exp + 5-Layer DFlash2 Runtime
//
// Compiled across both `nvcc -std=c++17` (`engine_kernels.cu`) and
// `g++ -std=c++20` (`engine.cpp`) — contains ZERO `<mutex>` / `<thread>`!
// ============================================================================

#include "sf_config.h"
#include "sf_kernels.cuh"
#include "sf_model.hpp"
#include "../vision/tower.hpp"

#include "sf_gpu.hpp"
#include <cstddef>
#include <cstdint>

namespace sf {

class NativeMtp;

// Coalesced device-side step metadata buffer (uploaded in 1 async H2D memcpy per decode step!)
struct alignas(64) DecodeStepMetaBlob {
    int32_t  token_ids[kMaxTreeNodes]{};     // [M] input token IDs (0 on padded rows)
    int32_t  slots[kMaxTreeNodes]{};         // [M] active slot index per row
    int32_t  positions[kMaxTreeNodes]{};     // [M] logical sequence position (-1 on padded rows!)
    int32_t  parent_idx[kMaxTreeNodes]{};    // [M] intra-batch tree parent row (-1 if root/padding)
    uint64_t tree_mask[kMaxTreeNodes]{};     // [M] 64-bit intra-batch ancestor mask (incl. self)
    int32_t  prev2_ids[kMaxTreeNodes * 2]{}; // [M, 2] preceding 2 token IDs for Layer-1 PLE 3-gram hash
    uint8_t  active_row[kMaxTreeNodes]{};    // [M] 1 = active, 0 = padded inactive row
    uint8_t  pad[64]{};
};
static_assert(sizeof(DecodeStepMetaBlob) == 2176 && alignof(DecodeStepMetaBlob) == 64);
static_assert(offsetof(DecodeStepMetaBlob, token_ids) == 0);
static_assert(offsetof(DecodeStepMetaBlob, slots) == 256);
static_assert(offsetof(DecodeStepMetaBlob, positions) == 512);
static_assert(offsetof(DecodeStepMetaBlob, parent_idx) == 768);
static_assert(offsetof(DecodeStepMetaBlob, tree_mask) == 1024);
static_assert(offsetof(DecodeStepMetaBlob, prev2_ids) == 1536);
static_assert(offsetof(DecodeStepMetaBlob, active_row) == 2048);
static_assert(offsetof(DecodeStepMetaBlob, pad) == 2112);

// Verification must use one precision for every bucket, including one-row
// references. Short prompts share the native Q6_K path. Classify requests
// before batching so unrelated arrivals cannot affect their arithmetic.
inline constexpr int kNativeDenseRows = 256;

// Contiguous causal blocks, compact-vocabulary requests first. Graphs read
// positions and ring indices here so a graph can serve any set of slots.
inline constexpr int kMaxDraftSlots = 16;
struct DraftBatchInput {
    int32_t tokens[kMaxTreeNodes];
    int32_t positions[kMaxDraftSlots];
    int32_t slots[kMaxDraftSlots];
    int32_t context[kMaxDraftSlots][kDraftContextRows]; // session-local token IDs, -1 for padding
};
static_assert(sizeof(DraftBatchInput) == 384 + kMaxDraftSlots * kDraftContextRows * 4 &&
              alignof(DraftBatchInput) == 4);
static_assert(offsetof(DraftBatchInput, tokens) == 0);
static_assert(offsetof(DraftBatchInput, positions) == 256);
static_assert(offsetof(DraftBatchInput, slots) == 320);
static_assert(offsetof(DraftBatchInput, context) == 384);

struct DraftShape {
    int count;
    int width;    // anchor plus causal mask tokens
    int compact;  // number of leading blocks scored against the compact head

    int top_k = kDfTopK;
    int keep = 4;
    int mtp_quarters = 0;
    int mtp_pending = 0;

    // Top-k, keep and the nonzero steering weight are fixed for an engine.
    // Distinguish the secondary unsteered block even when count is one.
    static constexpr int stride = kMaxDraftSlots + 1;
    static constexpr int capacity = 2 * (kDfMaxBlockSize - 1) * stride * stride;
    int index() const { return (mtp_quarters ? capacity / 2 : 0) + ((width - 2) * stride + count) * stride + compact; }
};

// Tree rows are provisional. Keep the matrix in registers while walking
// the tree and write it only once, after the accepted path is known.
constexpr bool fuse_gdn_root(int rows, bool independent_roots = false) noexcept {
    return rows == 1 || independent_roots;
}

// Pre-allocated GPU activation & graph-capture workspace (fixed device pointers!)
struct EngineGpuBuffers {
    NativeMtp*          mtp = nullptr;
    bool                mtp_residuals = false;
    int                 mtp_first_row = 0;
    // 1. Step metadata (device + pinned host staging)
    DecodeStepMetaBlob* d_meta        = nullptr;
    DecodeStepMetaBlob* h_meta_pinned = nullptr;
    int32_t*            d_past_lens   = nullptr; // [total_slots] committed seq_len before verify pass
    int32_t*            h_past_pinned = nullptr; // [total_slots]

    // 2. Target 40-layer activation buffers (sized for max(max_prefill_chunk, kMaxTreeNodes))
    int                 max_rows      = 4096;
    int                 total_slots   = 16;
    float*              d_R           = nullptr; // [max_rows, kHcDim(8192)]
    float*              d_mixed       = nullptr; // [max_rows, kHiddenSize(2048)]
    float*              d_block_out   = nullptr; // [max_rows, kHiddenSize(2048)]
    float*              d_inj_attn    = nullptr; // [max_rows, kHcCount(4)]
    float*              d_inj_ffn     = nullptr; // [max_rows, kHcCount(4)]
    float*              d_head_mixed  = nullptr; // [kMaxTreeNodes, kHiddenSize(2048)]

    // Sequence-mixing temporaries (reused across all 40 layers!)
    float*              d_qkv_or_qfull = nullptr; // [max_rows, 8192] (GDN attn_qkv[8192] / QSA attn_q[8192])
    float*              d_z_or_gated   = nullptr; // [max_rows, 4096] (GDN attn_gate[4096] / QSA gated[4096])
    float*              d_gdn_y        = nullptr; // [max_rows, 4096] (GDN recurrent out[4096])
    float*              d_qsa_k        = nullptr; // [max_rows, 512]
    float*              d_qsa_v        = nullptr; // [max_rows, 512]

    // Layer-1 PLE state & staging
    float*              d_ple_hist     = nullptr; // [total_slots, kHcDim(8192) * kPleHistoryRows(9)]
    float*              d_ple_norm_out = nullptr; // [max_rows, kHcDim(8192)]
    int32_t*            d_prefill_toks = nullptr; // [max_rows]
    int32_t*            d_prefill_prev2= nullptr; // [max_rows * 2]
    int32_t*            d_prefill_slots= nullptr; // [max_rows]
    int32_t*            d_prefill_parent=nullptr; // [max_rows] (-1 at each slot's first token in batched prefill)
    int32_t*            d_iota         = nullptr; // [max_rows] [0, 1, 2, ...]
    int32_t*            d_accepted_idx = nullptr; // [kMaxTreeNodes]
    int32_t*            h_accepted_pin = nullptr; // [kMaxTreeNodes]

    // LM Head outputs (decode/verify up to kMaxTreeNodes = 64)
    float*              d_logits       = nullptr; // [kMaxTreeNodes, kVocabSize(248320)]
    int32_t*            d_out_tokens   = nullptr; // mapped device pointer -> h_out_tokens
    int32_t*            h_out_tokens   = nullptr; // mapped pinned [kMaxTreeNodes]

    // 3. DFlash2 5-layer drafter buffers
    int                 max_df2_tap_rows = 2048;  // covers both kMaxTreeNodes(64) and 2048 prefill tail!
    float*              d_df2_taps       = nullptr; // [max_df2_tap_rows, kDfTapDim(10240)]
    float*              d_df2_commit_taps= nullptr; // [kMaxTreeNodes, kDfTapDim(10240)]
    float*              d_df2_ctx        = nullptr; // [max_df2_tap_rows, kHiddenSize(2048)]
    float*              d_df2_ctx_norm   = nullptr; // [max_df2_tap_rows, kHiddenSize(2048)]

    DraftBatchInput*    h_draft = nullptr;
    DraftBatchInput*    d_draft = nullptr;

    float*              d_df2_x          = nullptr; // [kMaxTreeNodes, 2048]
    float*              d_df2_xn         = nullptr; // [kMaxTreeNodes, 2048]
    float*              d_df2_dyn        = nullptr; // [kMaxTreeNodes, 512]
    float*              d_df2_conv_out   = nullptr; // [kMaxTreeNodes, 2048]
    float*              d_df2_q          = nullptr; // [kMaxTreeNodes, 2048]
    float*              d_df2_k          = nullptr; // [max_df2_tap_rows, 256] (shared w/ commit!)
    float*              d_df2_v          = nullptr; // [max_df2_tap_rows, 256] (shared w/ commit!)
    float*              d_df2_attn_out   = nullptr; // [kMaxTreeNodes, 2048]
    float*              d_df2_proj_out   = nullptr; // [kMaxTreeNodes, 2048]
    float*              d_df2_gate       = nullptr; // [kMaxTreeNodes, 6144]
    float*              d_df2_up         = nullptr; // [kMaxTreeNodes, 6144]
    float*              d_df2_swiglu     = nullptr; // [kMaxTreeNodes, 6144]
    float*              d_df2_final_norm = nullptr; // [kMaxTreeNodes, 2048]
    float*              d_df2_sel_h      = nullptr; // [kMaxTreeNodes, kDfRank(256)]

    // Mapped draft outputs, indexed by proposal row (without anchors).
    int32_t*            h_df2_top_ids    = nullptr; // [kMaxTreeNodes * 16]
    int32_t*            d_df2_top_ids    = nullptr;
    float*              h_df2_top_lps    = nullptr; // [kMaxTreeNodes * 16]
    float*              d_df2_top_lps    = nullptr;
    float*              h_df2_pairs      = nullptr; // [kMaxTreeNodes * 16 * 16]
    float*              d_df2_pairs      = nullptr;
    int32_t*            h_df2_draft_ids  = nullptr; // [kMaxTreeNodes]
    int32_t*            d_df2_draft_ids  = nullptr;
    float*              h_df2_conf       = nullptr; // [kMaxTreeNodes]
    float*              d_df2_conf       = nullptr;
};

// Allocate / release `EngineGpuBuffers` (returns total device bytes allocated in `out_bytes`)
bool alloc_engine_gpu_buffers(int max_prefill_chunk, int total_slots, EngineGpuBuffers& buf,
                              size_t* out_bytes, char* err_buf, size_t err_cap);
void free_engine_gpu_buffers(EngineGpuBuffers& buf);

// Zero Layer-1 PLE history for `slot`
void zero_slot_ple_history(EngineGpuBuffers& buf, int slot, cudaStream_t stream);

// Gather `n_keep` accepted DFlash2 tap rows `d_accepted_idx[0..n_keep-1]` from `d_df2_taps` -> `d_df2_commit_taps`
void launch_gather_df2_commit_taps(const float* d_src_taps, const int32_t* d_accepted_idx,
                                   float* d_dst_taps, int n_keep, cudaStream_t stream);

// Emit full 40-layer `qwen4exp` decode / speculative-tree verify forward pass for static bucket `M` (`1..64`).
// 100% CUDA-Graph capturable! All dynamic inputs are read from fixed device pointers in `buf`.
// Set capture only when constructing a graph. Any dependency error invalidates that graph.
cudaError_t emit_target_decode_forward(
    const ModelWeights& weights,
    const kernels::GemmWeightCache* gemm_cache,
    void* gemm_ws,
    kernels::AttnStatePool* attn_pool,
    EngineGpuBuffers& buf,
    int M,
    bool full_logits,
    bool record_df2_taps,
    cudaStream_t stream,
    bool independent_roots = false,
    bool scalar_order = false,
    bool capture = false,
    bool all_dense = false
);

// Emit full 40-layer `qwen4exp` chunked prefill forward pass (`chunk_len` contiguous tokens of `slot` at `pos0`).
// If `eval_last_token_head == true`, evaluates `output_hc` + LM head (`full_logits` -> `d_logits[0]`, else `d_out_tokens[0]`)
// on ONLY the final token `chunk_len - 1` (shaving a full 8 ms decode step off cold TTFT!).
// If `tap_tail_rows > 0`, records the last `tap_tail_rows` (`<= 2048`) rows' DFlash2 taps into `buf.d_df2_taps`
// and commits them directly into `slot`'s DFlash2 2048-entry sliding-window KV ring!
void emit_target_prefill_chunk(
    const ModelWeights& weights,
    const kernels::GemmWeightCache* gemm_cache,
    void* gemm_ws,
    kernels::AttnStatePool* attn_pool,
    EngineGpuBuffers& buf,
    int slot,
    int pos0,
    int chunk_len,
    bool eval_last_token_head,
    bool full_logits,
    int tap_tail_rows,
    cudaStream_t stream, const std::vector<vision::Span>& image_rows
);

// Per-slot slice descriptor for fused multi-slot batched prefill (`C = 2..64`)
struct BatchedPrefillSlice {
    int slot    = 0;
    int pos0    = 0;
    int row_off = 0;
    int len     = 0;
    int tap_off = 0;
    int tap_len = 0;
};

// Per-slot slice descriptor for fused multi-slot DFlash2 tap commit
struct Df2CommitSlice {
    int slot    = 0;
    int pos0    = 0;
    int row_off = 0;
    int n_rows  = 0;
};

// Emit fused multi-slot 40-layer prefill across `num_slices` (`1 <= num_slices <= kMaxTreeNodes`, `total_rows <= max_rows`).
// Sweeps all 40 layers' dense & 18.12 GiB MoE weights ONCE across all arriving requests, writing final-token
// representations into `buf.d_head_mixed [num_slices, 2048]` and evaluating `lm_head` (`d_out_tokens` / `d_logits`)!
void emit_target_batched_prefill(
    const ModelWeights& weights,
    const kernels::GemmWeightCache* gemm_cache,
    void* gemm_ws,
    kernels::AttnStatePool* attn_pool,
    EngineGpuBuffers& buf,
    const BatchedPrefillSlice* slices,
    int num_slices,
    int total_rows,
    bool any_greedy,
    bool any_full_logits,
    cudaStream_t stream
);

// With all_decode_rows, slices may be null. Commit the fixed number of rows
// using the accepted indices and slot/position metadata bound for the step.
// Otherwise scatter each host-specified slice after the shared projection.
void emit_dflash2_batched_commit_taps(
    const ModelWeights& weights,
    const kernels::GemmWeightCache* gemm_cache,
    void* gemm_ws,
    kernels::AttnStatePool* attn_pool,
    EngineGpuBuffers& buf,
    const Df2CommitSlice* slices,
    int num_slices,
    int total_rows,
    const float* d_tap_src,
    cudaStream_t stream,
    bool all_decode_rows = false
);

// Project & commit `n_rows` contiguous DFlash2 tap rows (`d_tap_src [n_rows, 10240]`) into `slot`'s DFlash2 KV rings
// starting at logical sequence position `pos0`.
void emit_dflash2_commit_taps(
    const ModelWeights& weights,
    const kernels::GemmWeightCache* gemm_cache,
    void* gemm_ws,
    kernels::AttnStatePool* attn_pool,
    EngineGpuBuffers& buf,
    int slot,
    int pos0,
    int n_rows,
    const float* d_tap_src,
    cudaStream_t stream
);

// All draft segments share projection GEMMs and retain independent rings.
cudaError_t emit_dflash2_draft_forward(
    const ModelWeights& weights,
    const kernels::GemmWeightCache* gemm_cache,
    void* gemm_ws,
    kernels::AttnStatePool* attn_pool,
    EngineGpuBuffers& buf,
    DraftShape shape,
    cudaStream_t stream, bool capture = false
);

} // namespace sf
