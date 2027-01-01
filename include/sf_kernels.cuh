#pragma once
// include/sf_kernels.cuh — Master CUDA Kernel Interface Contract (sm_121a Grace-Blackwell)
// Implementations split cleanly with ZERO symbol overlap:
//   - kernels/gemm/*.cu
//   - kernels/attn/*.cu

#include "sf_config.h"
#include "sf_model.hpp"

#ifdef SF_DIRECT
#include "sf_gpu.hpp"
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif
#include <cstdint>

namespace sf::kernels {

// ===========================================================================
// PART A: GEMM, MoE, Hyper-Connection, PLE & LM-Head Kernels
// ===========================================================================

// Optional GPU-side repacked weight cache. The original model weights remain immutable.
struct GemmWeightCache;

// Initialize / destroy optional Tensor Core weight cache & persistent GEMM/MoE workspace (`max_tokens` covers prefill chunks)
bool gemm_init_workspace(const ModelWeights& weights, int max_tokens, GemmWeightCache** out_cache,
                         void** out_workspace, size_t* out_workspace_bytes, cudaStream_t stream,
                         bool pack_target_projections = false);
void gemm_free_workspace(GemmWeightCache* cache, void* workspace);

// 1. Token Embedding Gather + 4-Stream Hyper-Connection Broadcast (CUDA-Graph safe! Reads `d_token_ids` on device!)
//    - `d_out_emb`: optional [M, 2048] FP32 (used by DFlash2 `x` input; pass nullptr if only `d_out_R` needed)
//    - `d_out_R`  : optional [M, 4, 2048] = [M, 8192] FP32 (`R[m, c, d] = emb[m, d]` for c=0..3)
void launch_embedding_gather(const LinearWeight& token_embd, const int32_t* d_token_ids, int M,
                             float* d_out_emb, float* d_out_R, cudaStream_t stream);

// A long prompt can reuse its PLE allocation for the intermediate
// residual between the first and last prefill projections.
struct HcPrefillResidual {
    uint16_t* data = nullptr;
    bool first = false;
    bool last = false;
};
bool use_bf16_hc_prefill(const ModelWeights& weights, const GemmWeightCache* cache);

// 2. Hyper-Connection Read & Optional Fused Previous Write (`gr_read` + optional `gr_write` of previous sublayer)
//    - If `d_prev_block_out != nullptr && d_prev_inject != nullptr`:
//        First updates `d_R_inout[m, c, d] += d_prev_block_out[m, d] * (2.0f * sigmoid(d_prev_inject[m, c] / 4.0f))`
//    - Computes per-stream RMSNorm (width 2048, eps=1e-6, * norm_f32), low-rank down (via `hc8` INT8 or `bf16`),
//      `lo = silu((down . xn) / 4.0f)`, `mixed[d] = mean_c(xn[c,d] * sigmoid(up[c,d] . lo))`,
//      and (if `hc.has_inject`) `d_out_inject[m, c] = inj[c] . xn`.
bool launch_hc_read(const HcWeights& hc, float* d_R_inout,
                    const float* d_prev_block_out, const float* d_prev_inject,
                    float* d_out_mixed, float* d_out_inject,
                    int M, void* workspace, cudaStream_t stream,
                    float* d_df2_tap_out = nullptr, int df2_tap_stride = 0,
                    int reference_rows = 0, const GemmWeightCache* cache = nullptr,
                    HcPrefillResidual compact = {}, bool emit_q8 = false);

// Standalone Hyper-Connection Write (`R[m, c, d] += block_out[m, d] * 2 * sigmoid(inject[m, c] / 4)`)
void launch_hc_write(float* d_R_inout, const float* d_block_out, const float* d_inject,
                     int M, cudaStream_t stream);

// 3. PLE (Per-Layer N-Gram Embedding) at Layer 1 (100% GPU-resident zero-copy IQ4_NL lookup + gated dilated-3 conv!)
//    - `d_token_ids`: [M] current token IDs
//    - `d_prev2_ids`: [M, 2] two preceding token IDs per row (`[m, 0] = t-2` oldest, `[m, 1] = t-1` newest; <0 or 248044 -> EOS cut!)
//    - `d_parent_idx`: optional [M] tree parent index within the M-token block (-1 if parent is committed history in `d_ple_hist`)
//      so tree verification computes exact causal dilated-3 taps (`t-9, t-6, t-3, t`) along every tree branch!
//    - `d_ple_hist`: [batch_slots, 8192, 9] FP32 conv history (NOT mutated during speculative verify when `d_ple_norm_out != nullptr`
//      so `launch_ple_commit` advances only accepted tree nodes in O(1)!)
//    - `d_seq_slots`: optional [M] slot index into `d_ple_hist` (nullptr => slot 0)
void launch_ple_layer1(const PleLayerWeights& ple, const int32_t* d_token_ids, const int32_t* d_prev2_ids,
                       const int32_t* d_parent_idx, const int32_t* d_seq_slots,
                       float* d_R_inout, const float* d_ple_hist, float* d_ple_norm_out,
                       int M, void* workspace, cudaStream_t stream,
                       const uint8_t* d_active_row = nullptr, bool scalar_order = false,
                       const GemmWeightCache* cache = nullptr);

// Commit accepted path's normalized PLE vectors `d_ple_norm_out[accepted_indices[0..n_acc-1]]` into `d_ple_hist[slot]`
// (`d_n_accepted` is a device int32 pointer so commit is 100% CUDA-Graph / zero-sync compatible; if `n_accepted_host >= 0`, uses host count)
void launch_ple_commit(float* d_ple_hist, int slot, const float* d_ple_norm_out,
                       const int32_t* d_accepted_indices, const int32_t* d_n_accepted, int n_accepted_host,
                       cudaStream_t stream);

// 4. Generic Dense Linear Projection (`Y[M, rows] = X[M, cols] @ W^T`)
//    Supports `Q6_K`, `Q8_0`, `BF16`, `NVFP4_PLANES`, `HC8` (and auto-uses `GemmWeightCache` if repacked!).
//    Input `d_x` is FP32 `[M, W.cols]`, output `d_y` is FP32 `[M, W.rows]`.
void launch_linear(const LinearWeight& W, const float* d_x, float* d_y, int M,
                   const GemmWeightCache* cache, void* workspace, cudaStream_t stream, bool use_int8 = true);

// Fused Pair / Triple Linear Projections sharing the same quantized activation `d_x[M, K]` (e.g. GDN `qkv + gate`, QSA `q + k + v`, DFlash2 `q+k+v` or `gate+up`)
void launch_linear_pair(const LinearWeight& W0, float* d_y0,
                        const LinearWeight& W1, float* d_y1,
                        const float* d_x, int M,
                        const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                        bool use_int8 = true, bool prequant_q8 = false);

void launch_linear_triple(const LinearWeight& W0, float* d_y0,
                          const LinearWeight& W1, float* d_y1,
                          const LinearWeight& W2, float* d_y2,
                          const float* d_x, int M,
                          const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                          bool use_int8 = true, bool prequant_q8 = false);

// 5. Fused GPU-Resident MoE Sublayer (Router BF16 + Softmax-256 + Top-8 + Renorm + NVFP4 Grouped Gate/Up/SwiGLU/Down + Gated Shared Expert!)
//    100% GPU-resident, zero host sync, 100% CUDA-Graph capturable for M=1, M=8..64 tree verify, and large-M prefill!
// Set reference_rows to the constituent prompt length for packed prefill
// so adding other requests cannot change down-projection precision.
// Pass capture=true only during target graph capture. Discard the graph on dependency errors.
cudaError_t launch_moe_layer(const MoeLayerWeights& moe, int layer_idx, const float* d_mixed, float* d_block_out,
                             int M, const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                             const uint8_t* active_rows = nullptr, bool scalar_order = false,
                             bool capture = false, int reference_rows = 0);

// 6. Plain RMSNorm (`y[m, i] = x[m, i] * rsqrt(mean(x[m]^2) + eps) * w[i]`; supports F32 or BF16 `w`)
void launch_rms_norm_f32w(const float* d_x, const float* d_w_f32, float* d_y, int M, int cols, float eps, cudaStream_t stream);
void launch_rms_norm_bf16w(const float* d_x, const uint16_t* d_w_bf16, float* d_y, int M, int cols, float eps, cudaStream_t stream);

// 7. DFlash2 Specific Elementwise / Conv / MLP / Candidate Selector Kernels
//    - Dynamic 2-tap group conv (`conv_group=16`, `groups=128`):
//      `is_post_add == false`: writes `[M, 2048]` FP32 pre-conv output (`dyn` cols `[0..256)`, `base` `[0..4096)`)
//      `is_post_add == true` : adds post-conv (`dyn` cols `[256..512)`, `base` `[4096..8192)`) into `d_out_or_residual[M, 2048]`
//      Note: `seg_len` resets the `t-1` tap at `m % seg_len == 0` (pass `seg_len = M` for single block, `seg_len = B` for batched blocks)
void launch_df_dyn_conv2(const float* d_x, const float* d_dyn_512, const uint16_t* d_base_bf16,
                         float* d_out_or_residual, int M, int seg_len, bool is_post_add, cudaStream_t stream);

//    - SwiGLU (`out[i] = silu(gate[i]) * up[i]`)
void launch_draft_down(const LinearWeight& down, const float* gate, const float* up, float* tmp,
                       float* out, int rows, const GemmWeightCache* cache, void* workspace, cudaStream_t stream);
void launch_swiglu_f32(const float* d_gate, const float* d_up, float* d_out, int n_elems, cudaStream_t stream);

// 8. LM Head (`output.weight` [248320, 2048]) & Speculative / DFlash2 Top-K Candidate Scoring
//    - Full logits `[M, 248320]` FP32
void launch_lm_head_logits(const LinearWeight& lm_head, const float* d_mixed, float* d_logits, int M,
                           const GemmWeightCache* cache, void* workspace, cudaStream_t stream);

//    - Fast fused Greedy Argmax (`d_out_tokens[M]`). Inactive rows return 0 and cannot force dense refinement.
//      With both tree arrays, up to three active children per parent tighten the exact Q8_0 lower bound.
void launch_lm_head_argmax(const LinearWeight& lm_head, const float* d_mixed, int32_t* d_out_tokens, int M,
                           const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                           const uint8_t* active_row = nullptr, const int32_t* parent_idx = nullptr,
                           const int32_t* token_ids = nullptr, int seed_children = 3,
                           bool prequant_q8 = false);

//    - Fused LM-Head Log-Softmax Top-K (K <= 32) for DFlash2. The proxy keeps 4 or 8 tokens per stripe.
//      For a single 7- or 15-step draft, mtp_mixed appends one MTP row in both [M+1,K] outputs.
//      Row zero combines both heads' candidates with MTP weight mtp_quarters / 4.
void launch_lm_head_topk_logprobs(const LinearWeight& lm_head, const float* d_normed_x,
                                  int32_t* d_top_ids, float* d_top_logprobs, int M, int top_k,
                                  const GemmWeightCache* cache, void* workspace, cudaStream_t stream,
                                  bool compact = false, const int32_t* d_context = nullptr, int rows_per_slot = 0,
                                  int keep = 4, const float* mtp_mixed = nullptr, int mtp_quarters = 0);

//    - DFlash2 Candidate Selector Rescoring (`score[p, k] = logprob[p, k] + sum_i bf16(pred[prev, i]) * sel_h[p, i] * bf16(succ[cand, i])`)
//      Computes both greedy linear draft path `d_out_draft_ids[D1]` + `d_out_conf[D1]` AND optional full `[D1, top_k, top_k]` transition
//      scores `d_out_pair_scores` so the tree planner can expand multi-branch speculative trees at low-confidence positions!
//      For multiple slots, anchors are at d_anchor_id[slot * (D1 + 1)] in the original masked blocks.
//      All candidate arrays use contiguous D1-row segments per slot, excluding anchors.
//      The MTP weight attenuates only the position-zero bilinear term.
void launch_df_candidate_select(const int32_t* d_anchor_id, const int32_t* d_top_ids, const float* d_top_logprobs,
                                const float* d_sel_h, const uint16_t* d_pred_codebook, const uint16_t* d_succ_codebook,
                                int D1, int top_k, int rank,
                                int32_t* d_out_draft_ids, float* d_out_conf, float* d_out_pair_scores,
                                cudaStream_t stream, int slots = 1, int mtp_quarters = 0);


// ===========================================================================
// PART B: Hybrid GDN + QSA Attention, KV/State Cache & DFlash2 Attn
// ===========================================================================

// Opaque GPU-resident multi-slot Paged Quantized KV + GDN Recurrent State Pool
// Holds:
//   - 30 GDN layers' recurrent state `[32, 128, 128]` + conv1d ring `[8192, 3]` per slot (+ speculative rollback staging!)
//   - 10 QSA layers' paged KV cache (`INT8` / `FP8` / `BF16`, 2 KV heads x 256 dim) + Block-4 Indexer pooled keys `[max_blocks, 128]` & tail `[3, 128]`
//   - 5 DFlash2 layers' 2048-window KV ring (`2` KV heads x `128` dim, FP16/BF16) per slot
struct AttnStatePool;

enum class KvPrecision : int {
    INT8 = 0,   // default: high accuracy + 2x bandwidth at 10K-128K+ context
    FP8  = 1,
    BF16 = 2,
    NVFP4 = 3,  // E2M1 pairs and one unsigned E4M3 scale per 16 values
};

struct AttnPoolConfig {
    int         max_slots       = 8;      // concurrent sequences / prefix-cache slots
    int         max_context     = 32768;  // max tokens per slot (or shared page pool capacity)
    int         max_tree_nodes  = kMaxTreeNodes;
    KvPrecision kv_precision    = KvPrecision::INT8;
    bool        vision = false;
    int         kv_pool_tokens  = 0;      // Shared across all slots. Zero follows max_context.
};

bool attn_pool_create(const AttnPoolConfig& cfg, AttnStatePool** out_pool, std::string& err);
void attn_pool_destroy(AttnStatePool* pool);
size_t attn_pool_allocated_bytes(const AttnStatePool* pool) noexcept;
int64_t attn_pool_capacity_tokens(const AttnStatePool* pool) noexcept;
// Reserve a writable range during admission, outside CUDA Graph capture.
bool attn_ensure_writable_pages(AttnStatePool* pool, int slot, int tok_begin, int tok_end, cudaStream_t stream);

// Reset a sequence slot to empty (pos = 0), or fork/copy `[0 .. prefix_len)` KV pages + GDN state from `src_slot` to `dst_slot`
constexpr int kMaxImages = 16;
bool attn_image_grids(AttnStatePool*, int slot, const int32_t* grids, cudaStream_t stream);
void attn_slot_reset(AttnStatePool* pool, int slot, cudaStream_t stream);
bool attn_slot_copy_prefix(AttnStatePool* pool, int dst_slot, int src_slot, int prefix_len, cudaStream_t stream);

// Speculative Tree / Batch Step Descriptor (device-resident fields allow 100% static CUDA Graph capture!)
struct VerifyTreeMeta {
    int             M               = 1;        // number of tokens in this pass (e.g. 1, 8, 16, 24, 32)
    int             slot            = 0;        // default slot when `d_slots == nullptr`
    const int32_t*  d_slots         = nullptr;  // optional [M] slot per row (for continuous batching C > 1)
    const int32_t*  d_pos           = nullptr;  // [M] logical sequence position of each token (for RoPE & KV write)
    const int32_t*  d_past_len      = nullptr;  // [1] or [max_slots] committed sequence length BEFORE this M-token verify pass
    const int32_t*  d_parent_idx    = nullptr;  // optional [M] intra-tree parent row index in [0..m-1] (-1 if parent is committed tail)
    const uint64_t* d_tree_mask     = nullptr;  // optional [M] 64-bit intra-tree visibility bitmask (bit j == 1 iff node j <= m is ancestor of m)
    const uint8_t*  d_active_row    = nullptr;  // optional [M] 1=active row, 0=padded inactive row in static CUDA Graph bucket
    bool            speculative     = false;    // if true, GDN & Indexer stage updates without corrupting committed state until `attn_commit_accepted`!
    // Engine-only optimization when the leading row of each slot is irrevocably accepted.
    bool            commit_gdn_root = false;
    // Every active row is the sole, irrevocable root of a distinct slot.
    // Use with speculative and commit_gdn_root. The commit call must set conv_committed.
    bool            independent_roots = false;
};
static_assert(sizeof(VerifyTreeMeta) == 64 && alignof(VerifyTreeMeta) == 8);
static_assert(offsetof(VerifyTreeMeta, M) == 0);
static_assert(offsetof(VerifyTreeMeta, slot) == 4);
static_assert(offsetof(VerifyTreeMeta, d_slots) == 8);
static_assert(offsetof(VerifyTreeMeta, d_pos) == 16);
static_assert(offsetof(VerifyTreeMeta, d_past_len) == 24);
static_assert(offsetof(VerifyTreeMeta, d_parent_idx) == 32);
static_assert(offsetof(VerifyTreeMeta, d_tree_mask) == 40);
static_assert(offsetof(VerifyTreeMeta, d_active_row) == 48);
static_assert(offsetof(VerifyTreeMeta, speculative) == 56);
static_assert(offsetof(VerifyTreeMeta, commit_gdn_root) == 57);
static_assert(offsetof(VerifyTreeMeta, independent_roots) == 58);

// 1. GDN (Gated DeltaNet) Sequence Mixer Post-Projection Kernel (`gdn_layer_idx` in 0..29, corresponding to model layer `l`)
//    Inputs already projected by the GEMM kernels (or fused):
//      `d_qkv`   : [M, 8192] FP32 (`attn_qkv @ mixed`)
//      `d_z`     : [M, 4096] FP32 (`attn_gate @ mixed`)
//      `d_mixed` : [M, 2048] FP32 (for BF16 `ssm_alpha` / `ssm_beta` projections)
//    Computes:
//      conv1d(4) + SiLU -> split q[16,128], k[16,128], v[32,128] -> L2-norm(q, k) -> alpha/dt/a gate & beta ->
//      recurrent delta update (`qh = head % 16`, `* 1/sqrt(128)`) along `VerifyTreeMeta` tree/chain/prefill ->
//      per-head RMSNorm(`ssm_norm`) * `sigmoid(z)` -> writes `d_y_out [M, 4096]` FP32 (ready for `ssm_out` GEMM!).
bool launch_gdn_recurrent(const GdnLayerWeights& w, int gdn_layer_idx, AttnStatePool* pool,
                          const float* d_mixed, const float* d_qkv, const float* d_z,
                          float* d_y_out, const VerifyTreeMeta& meta, cudaStream_t stream,
                          void* d_q6_slabs = nullptr);

// Alias without space (clean primary entry point):
inline bool launch_gdn_sequence(const GdnLayerWeights& w, int gdn_layer_idx, AttnStatePool* pool,
                                const float* d_mixed, const float* d_qkv, const float* d_z,
                                float* d_y_out, const VerifyTreeMeta& meta, cudaStream_t stream,
                                void* d_q6_slabs = nullptr) {
    return launch_gdn_recurrent(w, gdn_layer_idx, pool, d_mixed, d_qkv, d_z, d_y_out, meta, stream, d_q6_slabs);
}

namespace gemm_internal {
template<int Tokens> struct Q6ActSlab;
struct SwizzledQ6_K;
}

// Eight interleaved tokens per tile, with one INT8 scale per 128 channels.
struct GdnInt8Activation {
    uint2* codes = nullptr;
    float* scales = nullptr;
};
static_assert(sizeof(GdnInt8Activation) == 16 && alignof(GdnInt8Activation) == 8);
static_assert(offsetof(GdnInt8Activation, codes) == 0);
static_assert(offsetof(GdnInt8Activation, scales) == 8);

// A nonempty projection lets the GDN epilogue write straight into the
// existing GEMM workspace. Consume it before reusing that workspace.
struct GdnQ6Projection {
    gemm_internal::Q6ActSlab<64>* slabs = nullptr;
    const gemm_internal::SwizzledQ6_K* weight = nullptr;
    GdnInt8Activation i8{};
    const uint4* fragments = nullptr;
    const float2* scales = nullptr;
    explicit operator bool() const { return slabs || i8.codes; }
};
static_assert(sizeof(GdnQ6Projection) == 48 && alignof(GdnQ6Projection) == 8);
static_assert(offsetof(GdnQ6Projection, slabs) == 0);
static_assert(offsetof(GdnQ6Projection, weight) == 8);
static_assert(offsetof(GdnQ6Projection, i8) == 16);
static_assert(offsetof(GdnQ6Projection, fragments) == 32);
static_assert(offsetof(GdnQ6Projection, scales) == 40);
GdnQ6Projection prepare_gdn_q6_projection(const LinearWeight& w, int M,
                                          const GemmWeightCache* cache, void* workspace, bool use_int8 = true);
void launch_gdn_q6_projection(GdnQ6Projection input, float* y, int M, cudaStream_t stream);
void* prepare_gdn_decode_q6_slabs(const LinearWeight& w, int M,
                                  const GemmWeightCache* cache, void* workspace);
void launch_gdn_decode_q6_projection(const LinearWeight& w, const GemmWeightCache* cache,
                                     void* workspace, float* y, int M, cudaStream_t stream);

// With slabs or i8 supplied, d_y_out is recurrence scratch and the normalized,
// gated result is quantized directly into that destination.
// High-throughput Prefill GDN Chunk (`M` contiguous tokens of `slot` starting at `pos0`, mutating `slot`'s state directly)
void launch_gdn_prefill(const GdnLayerWeights& w, int gdn_layer_idx, AttnStatePool* pool, int slot, int pos0, int M,
                        const float* d_mixed, const float* d_qkv, const float* d_z,
                        float* d_y_out, cudaStream_t stream,
                        gemm_internal::Q6ActSlab<64>* slabs = nullptr, GdnInt8Activation i8 = {});

// 2. QSA (Qwen Sparse GQA Attention + Block-4 Indexer) Sequence Mixer (`qsa_layer_idx` in 0..9)
//    Inputs already projected by the GEMM kernels:
//      `d_q_full`: [M, 8192] FP32 (16 heads x [q(256), gate(256)] interleaved!)
//      `d_k`     : [M, 512]  FP32 (2 heads x 256)
//      `d_v`     : [M, 512]  FP32 (2 heads x 256)
//      `d_mixed` : [M, 2048] FP32 (for BF16 `indexer.q_proj` [512] and `indexer.k_proj` [128] when needed)
//    Computes:
//      QK RMSNorm + partial NeoX RoPE (64 of 256, base=1e7) + KV cache write + Block-4 Indexer append/pool/score/top-2048
//      (exact dense GQA when total_len <= 2048; Split-KV sparse GQA over top-512 blocks + tail when total_len > 2048!)
//      respecting `VerifyTreeMeta` causal/tree mask + output `attn * sigmoid(gate)` -> writes `d_gated_out [M, 4096]` FP32!
void launch_qsa_attention(const QsaLayerWeights& w, int qsa_layer_idx, AttnStatePool* pool,
                          const float* d_mixed, const float* d_q_full, const float* d_k, const float* d_v,
                          float* d_gated_out, const VerifyTreeMeta& meta, cudaStream_t stream,
                          bool all_dense = false);

// High-throughput Prefill QSA Chunk (`M` contiguous tokens of `slot` starting at `pos0`, Tensor Core Flash-Attention + Indexer pool)
// A null d_gated_out updates only the paged KV and indexer state. d_q_full may then be null.
void launch_qsa_prefill(const QsaLayerWeights& w, int qsa_layer_idx, AttnStatePool* pool, int slot, int pos0, int M,
                        const float* d_mixed, const float* d_q_full, const float* d_k, const float* d_v,
                        float* d_gated_out, cudaStream_t stream);

// 3. O(1) Speculative Tree Rollback / Commit across ALL 30 GDN + 10 QSA layers!
//    Advances `slot`'s committed GDN `[32, 128, 128]` states, conv1d `[8192, 3]` rings, and QSA KV + Indexer tail/pooled
//    ONLY along the `n_accepted` winning tree node indices `d_accepted_indices[0..n_accepted-1]` (in chronological order)!
//    Set conv_committed only for an independent root whose history advanced during verification.
void launch_attn_commit_accepted(AttnStatePool* pool, int slot, int past_len_before_verify,
                                 const int32_t* d_accepted_indices, const int32_t* d_n_accepted, int n_accepted_host,
                                 cudaStream_t stream, bool gdn_root_committed = false,
                                 bool conv_committed = false);

// One device-resident slice per distinct slot. A zero count pads a graph bucket.
// The scheduler reserves the writable page range before capture and keeps both
// arrays alive until the last consumer has completed. The verifier already
// advanced the GDN recurrent root (and the convolution for independent roots).
struct CommitSlice {
    int32_t slot, pos0, row_off, n_rows;
};
static_assert(sizeof(CommitSlice) == 16 && alignof(CommitSlice) == 4);
static_assert(offsetof(CommitSlice, slot) == 0 && offsetof(CommitSlice, pos0) == 4 &&
              offsetof(CommitSlice, row_off) == 8 && offsetof(CommitSlice, n_rows) == 12);

// Set replay_root when verification left the matrix untouched. Even a
// one-row acceptance must then replay the anchor. With a fused anchor,
// any_multirow may be false only when no slot keeps a descendant.
void launch_commit_batch(AttnStatePool* pool, float* d_ple_hist, const float* d_ple_norm_out,
                         const int32_t* d_accepted, const CommitSlice* d_slices, int count,
                         bool independent_roots, bool any_multirow, cudaStream_t stream,
                         bool replay_root = false);

// 4. DFlash2 Drafter KV Commit & Causal Sliding-Window (2048) GQA Attention (`df_layer_idx` in 0..4)
//    - `launch_df_kv_commit`: applies `k_norm` (BF16 [128]) + full 128-dim NeoX RoPE (theta=1e7) to `d_k_ctx [M, 256]`
//      and writes `(k_ctx, d_v_ctx)` into DFlash2's 2048-entry KV ring for `slot` at positions `pos0 .. pos0 + M - 1`
//      For a gathered batch, d_accepted indexes d_slots and d_positions from the original verify graph.
void launch_df_kv_commit(const DFlash2LayerWeights& w, int df_layer_idx, AttnStatePool* pool, int slot,
                         int pos0, const int32_t* d_pos0, int M,
                         const float* d_k_ctx, const float* d_v_ctx, cudaStream_t stream,
                         const int32_t* d_accepted = nullptr, const int32_t* d_slots = nullptr,
                         const int32_t* d_positions = nullptr);

//    - `launch_df_draft_attn`: applies `q_norm`/`k_norm` (BF16 [128]) + full 128-dim NeoX RoPE at `(pos0 + t)` to `B` draft rows,
//      writes `(k_draft, v_draft)` at `(pos0 + t) % ring_cap`, and runs causal sliding-window (`window=2048`, `16` Q / `2` KV / `dim=128`)
//      GQA attention against `[max(0, pos0 + t - 2047) .. pos0 + t]` (or using optional `d_tree_mask` if tree-drafting) -> `d_attn_out [B, 2048]` FP32!
void launch_df_draft_attn(const DFlash2LayerWeights& w, int df_layer_idx, AttnStatePool* pool, int slot,
                          int pos0, const int32_t* d_pos0, int B,
                          const float* d_q, const float* d_k, const float* d_v,
                          const uint64_t* d_tree_mask, float* d_attn_out, cudaStream_t stream,
                          const int32_t* d_slots = nullptr, int block_rows = 0);

} // namespace sf::kernels
