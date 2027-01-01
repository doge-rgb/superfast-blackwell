// ============================================================================
// src/engine/engine_kernels.cu — CUDA-Graph Forward Pass Emitter & Helper
//   Kernels for 40-Layer qwen4exp + 5-Layer DFlash2 Runtime (`sm_121a`)
// ============================================================================

#include "sf_pdl.cuh"
#include "sf_df_commit.cuh"
#include "engine_kernels.cuh"
#include "sf_mtp.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace sf {

namespace kernels {
void launch_gdn_batched_prefill(
    const GdnLayerWeights& w, int layer, AttnStatePool* pool,
    const BatchedPrefillSlice* slices, int count, int total_rows,
    const float* mixed, const float* qkv, const float* z, float* y,
    cudaStream_t stream);
}


namespace {

__global__ void gather_df2_taps_kernel(
    const float* __restrict__ src_taps,     // [M, kDfTapDim]
    const int32_t* __restrict__ accept_idx, // [n_keep]
    float* __restrict__ dst_taps,           // [n_keep, kDfTapDim]
    int n_keep
) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int row = static_cast<int>(blockIdx.y);
    if (row >= n_keep) return;
    const int src_row = accept_idx[row];
    const int col4    = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    constexpr int kVecCols = kDfTapDim / 4; // 10240 / 4 = 2560 float4s
    if (col4 < kVecCols) {
        const float4* sp = reinterpret_cast<const float4*>(src_taps + static_cast<size_t>(src_row) * kDfTapDim);
        float4*       dp = reinterpret_cast<float4*>(dst_taps + static_cast<size_t>(row) * kDfTapDim);
        dp[col4] = sp[col4];
    }
}

__global__ void gather_hc_rows_kernel(
    const float* __restrict__ src_R,     // [total_rows, kHcDim]
    const int32_t* __restrict__ row_idx, // [num_rows]
    float* __restrict__ dst_R,           // [num_rows, kHcDim]
    int num_rows
) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= num_rows) return;
    const int src_row = row_idx[row];
    const int col4    = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    constexpr int kVecCols = kHcDim / 4; // 8192 / 4 = 2048 float4s
    if (col4 < kVecCols) {
        const float4* sp = reinterpret_cast<const float4*>(src_R + static_cast<size_t>(src_row) * kHcDim);
        float4*       dp = reinterpret_cast<float4*>(dst_R + static_cast<size_t>(row) * kHcDim);
        dp[col4] = sp[col4];
    }
}

__global__ void fill_int32_array_kernel(int32_t* dst, int n, int32_t val, bool iota_mode) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] = iota_mode ? i : val;
    }
}

// Q6_K costs less bandwidth for the short reads in verification. The
// override compares both paths while keeping every graph bucket consistent.
bool packed_dense(int reference_rows) {
    static const bool all = std::getenv("SF_DENSE_INT8_DECODE") != nullptr;
    return all || reference_rows > kNativeDenseRows;
}

// A PLE commit precedes the first compact row, and the output HC reads
// only FP32. Select by request length so batching cannot change precision.
kernels::HcPrefillResidual hc_prefill_residual(uint16_t* scratch, int ref,
                                                int base, int layer, bool ffn) {
    if (!scratch || ref < 512 || layer < kPleLayer) return {};
    return {scratch + base * kHcDim, layer == kPleLayer && !ffn, layer == kNumLayers - 1 && ffn};
}

// Lookup DFlash2 tap slot [0..4] if layer `l` is `kDfTargetLayers[k] + 1` ({20, 24, 28, 32, 36}), else -1.
inline constexpr int df2_tap_slot_for_layer(int layer_idx) noexcept {
    for (int k = 0; k < kDfNumTargets; ++k) {
        if (kDfTargetLayers[k] + 1 == layer_idx) return k;
    }
    return -1;
}

} // namespace

bool alloc_engine_gpu_buffers(
    int max_prefill_chunk,
    int total_slots,
    EngineGpuBuffers& buf,
    size_t* out_bytes,
    char* err_buf,
    size_t err_cap
) {
    buf = EngineGpuBuffers{};
    buf.max_rows         = std::max(max_prefill_chunk, kMaxTreeNodes);
    buf.total_slots      = std::max(1, total_slots);
    buf.max_df2_tap_rows = std::max({max_prefill_chunk, kDfWindow, kMaxTreeNodes});
    size_t total_b       = 0;

    auto set_err = [&](const char* tag, cudaError_t rc) {
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "alloc_engine_gpu_buffers(%s): %s", tag, cudaGetErrorString(rc));
        }
    };

    auto dev_alloc = [&](void** out_p, size_t bytes, const char* tag) -> bool {
        const size_t aligned = std::max<size_t>((bytes + 255) & ~size_t(255), 256);
        const cudaError_t rc = cudaMalloc(out_p, aligned);
        if (rc != cudaSuccess) {
            *out_p = nullptr;
            set_err(tag, rc);
            return false;
        }
        cudaMemset(*out_p, 0, aligned);
        total_b += aligned;
        return true;
    };

    auto mapped_alloc = [&](void** out_h, void** out_d, size_t bytes, const char* tag) -> bool {
        const size_t aligned = std::max<size_t>((bytes + 63) & ~size_t(63), 64);
        cudaError_t rc = cudaHostAlloc(out_h, aligned, cudaHostAllocMapped | cudaHostAllocPortable);
        if (rc != cudaSuccess) {
            *out_h = nullptr;
            set_err(tag, rc);
            return false;
        }
        std::memset(*out_h, 0, aligned);
        rc = cudaHostGetDevicePointer(out_d, *out_h, 0);
        if (rc != cudaSuccess) {
            set_err(tag, rc);
            return false;
        }
        total_b += aligned;
        return true;
    };

    auto pinned_alloc = [&](void** out_h, size_t bytes, const char* tag) -> bool {
        const size_t aligned = std::max<size_t>((bytes + 63) & ~size_t(63), 64);
        const cudaError_t rc = cudaHostAlloc(out_h, aligned, cudaHostAllocDefault);
        if (rc != cudaSuccess) {
            *out_h = nullptr;
            set_err(tag, rc);
            return false;
        }
        std::memset(*out_h, 0, aligned);
        return true;
    };

    const size_t mr = static_cast<size_t>(buf.max_rows);
    const size_t ts = static_cast<size_t>(buf.total_slots);
    const size_t mt = static_cast<size_t>(kMaxTreeNodes);
    const size_t dt = static_cast<size_t>(buf.max_df2_tap_rows);

    bool ok =
        dev_alloc(reinterpret_cast<void**>(&buf.d_meta), sizeof(DecodeStepMetaBlob), "d_meta") &&
        pinned_alloc(reinterpret_cast<void**>(&buf.h_meta_pinned), sizeof(DecodeStepMetaBlob), "h_meta_pinned") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_past_lens), ts * sizeof(int32_t), "d_past_lens") &&
        pinned_alloc(reinterpret_cast<void**>(&buf.h_past_pinned), ts * sizeof(int32_t), "h_past_pinned") &&

        dev_alloc(reinterpret_cast<void**>(&buf.d_R),            mr * kHcDim * sizeof(float),      "d_R") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_mixed),        mr * kHiddenSize * sizeof(float), "d_mixed") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_block_out),    mr * kHiddenSize * sizeof(float), "d_block_out") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_inj_attn),     mr * kHcCount * sizeof(float),    "d_inj_attn") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_inj_ffn),      mr * kHcCount * sizeof(float),    "d_inj_ffn") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_head_mixed),   mt * kHiddenSize * sizeof(float), "d_head_mixed") &&

        dev_alloc(reinterpret_cast<void**>(&buf.d_qkv_or_qfull), mr * 8192ULL * sizeof(float),     "d_qkv_or_qfull") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_z_or_gated),   mr * 4096ULL * sizeof(float),     "d_z_or_gated") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_gdn_y),        mr * 4096ULL * sizeof(float),     "d_gdn_y") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_qsa_k),        mr * kQsaKvDim * sizeof(float),   "d_qsa_k") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_qsa_v),        mr * kQsaKvDim * sizeof(float),   "d_qsa_v") &&

        dev_alloc(reinterpret_cast<void**>(&buf.d_ple_hist),     ts * kHcDim * kPleHistoryRows * sizeof(float), "d_ple_hist") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_ple_norm_out), mr * kHcDim * sizeof(float),      "d_ple_norm_out") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_prefill_toks), mr * sizeof(int32_t),             "d_prefill_toks") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_prefill_prev2),mr * 2 * sizeof(int32_t),         "d_prefill_prev2") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_prefill_slots),mr * sizeof(int32_t),             "d_prefill_slots") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_prefill_parent),mr * sizeof(int32_t),            "d_prefill_parent") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_iota),         mr * sizeof(int32_t),             "d_iota") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_accepted_idx), mt * sizeof(int32_t),             "d_accepted_idx") &&
        pinned_alloc(reinterpret_cast<void**>(&buf.h_accepted_pin), mt * sizeof(int32_t),          "h_accepted_pin") &&

        dev_alloc(reinterpret_cast<void**>(&buf.d_logits),       mt * kVocabSize * sizeof(float),  "d_logits") &&
        mapped_alloc(reinterpret_cast<void**>(&buf.h_out_tokens),
                     reinterpret_cast<void**>(&buf.d_out_tokens), mt * sizeof(int32_t),            "out_tokens") &&

        // DFlash2 buffers
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_taps),        dt * kDfTapDim * sizeof(float),    "d_df2_taps") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_commit_taps), mt * kDfTapDim * sizeof(float),    "d_df2_commit_taps") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_ctx),         dt * kHiddenSize * sizeof(float),  "d_df2_ctx") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_ctx_norm),    dt * kHiddenSize * sizeof(float),  "d_df2_ctx_norm") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_draft), sizeof(DraftBatchInput), "d_draft") &&
        pinned_alloc(reinterpret_cast<void**>(&buf.h_draft), sizeof(DraftBatchInput), "h_draft") &&

        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_x),           mt * kHiddenSize * sizeof(float), "d_df2_x") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_xn),          mt * kHiddenSize * sizeof(float), "d_df2_xn") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_dyn),         mt * 512ULL * sizeof(float),      "d_df2_dyn") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_conv_out),    mt * kHiddenSize * sizeof(float), "d_df2_conv_out") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_q),           mt * kHiddenSize * sizeof(float), "d_df2_q") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_k),           dt * 256ULL * sizeof(float),                "d_df2_k") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_v),           dt * 256ULL * sizeof(float),                "d_df2_v") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_attn_out),    mt * kHiddenSize * sizeof(float), "d_df2_attn_out") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_proj_out),    mt * kHiddenSize * sizeof(float), "d_df2_proj_out") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_gate),        mt * kDfFfSize * sizeof(float),   "d_df2_gate") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_up),          mt * kDfFfSize * sizeof(float),   "d_df2_up") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_swiglu),      mt * kDfFfSize * sizeof(float),   "d_df2_swiglu") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_final_norm),  mt * kHiddenSize * sizeof(float), "d_df2_final_norm") &&
        dev_alloc(reinterpret_cast<void**>(&buf.d_df2_sel_h),       mt * kDfRank * sizeof(float), "d_df2_sel_h") &&

        mapped_alloc(reinterpret_cast<void**>(&buf.h_df2_top_ids),
                     reinterpret_cast<void**>(&buf.d_df2_top_ids),
                     mt * kDfMaxTopK * sizeof(int32_t), "df2_top_ids") &&
        mapped_alloc(reinterpret_cast<void**>(&buf.h_df2_top_lps),
                     reinterpret_cast<void**>(&buf.d_df2_top_lps),
                     mt * kDfMaxTopK * sizeof(float),   "df2_top_lps") &&
        mapped_alloc(reinterpret_cast<void**>(&buf.h_df2_pairs),
                     reinterpret_cast<void**>(&buf.d_df2_pairs),
                     mt * kDfMaxTopK * kDfMaxTopK * sizeof(float), "df2_pairs") &&
        mapped_alloc(reinterpret_cast<void**>(&buf.h_df2_draft_ids),
                     reinterpret_cast<void**>(&buf.d_df2_draft_ids),
                     mt * sizeof(int32_t), "df2_draft_ids") &&
        mapped_alloc(reinterpret_cast<void**>(&buf.h_df2_conf),
                     reinterpret_cast<void**>(&buf.d_df2_conf),
                     mt * sizeof(float), "df2_conf");

    if (!ok) {
        free_engine_gpu_buffers(buf);
        return false;
    }

    // Initialize `d_iota = [0, 1, ..., max_rows - 1]` once!
    fill_int32_array_kernel<<<(buf.max_rows + 255) / 256, 256>>>(buf.d_iota, buf.max_rows, 0, true);
    std::fill_n(buf.h_draft->tokens, kMaxTreeNodes, kDfMaskTokenId);
    std::memset(buf.h_draft->context, 0xff, sizeof(buf.h_draft->context));
    cudaDeviceSynchronize();

    if (out_bytes) *out_bytes = total_b;
    return true;
}

void free_engine_gpu_buffers(EngineGpuBuffers& buf) {
    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto hfree = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };

    dfree(buf.d_meta);
    hfree(buf.h_meta_pinned);
    dfree(buf.d_past_lens);
    hfree(buf.h_past_pinned);

    dfree(buf.d_R);
    dfree(buf.d_mixed);
    dfree(buf.d_block_out);
    dfree(buf.d_inj_attn);
    dfree(buf.d_inj_ffn);
    dfree(buf.d_head_mixed);

    dfree(buf.d_qkv_or_qfull);
    dfree(buf.d_z_or_gated);
    dfree(buf.d_gdn_y);
    dfree(buf.d_qsa_k);
    dfree(buf.d_qsa_v);

    dfree(buf.d_ple_hist);
    dfree(buf.d_ple_norm_out);
    dfree(buf.d_prefill_toks);
    dfree(buf.d_prefill_prev2);
    dfree(buf.d_prefill_slots);
    dfree(buf.d_prefill_parent);
    dfree(buf.d_iota);
    dfree(buf.d_accepted_idx);
    hfree(buf.h_accepted_pin);

    dfree(buf.d_logits);
    hfree(buf.h_out_tokens);
    buf.d_out_tokens = nullptr;

    dfree(buf.d_df2_taps);
    dfree(buf.d_df2_commit_taps);
    dfree(buf.d_df2_ctx);
    dfree(buf.d_df2_ctx_norm);
    dfree(buf.d_draft);
    hfree(buf.h_draft);

    dfree(buf.d_df2_x);
    dfree(buf.d_df2_xn);
    dfree(buf.d_df2_dyn);
    dfree(buf.d_df2_conv_out);
    dfree(buf.d_df2_q);
    dfree(buf.d_df2_k);
    dfree(buf.d_df2_v);
    dfree(buf.d_df2_attn_out);
    dfree(buf.d_df2_proj_out);
    dfree(buf.d_df2_gate);
    dfree(buf.d_df2_up);
    dfree(buf.d_df2_swiglu);
    dfree(buf.d_df2_final_norm);
    dfree(buf.d_df2_sel_h);

    hfree(buf.h_df2_top_ids);   buf.d_df2_top_ids   = nullptr;
    hfree(buf.h_df2_top_lps);   buf.d_df2_top_lps   = nullptr;
    hfree(buf.h_df2_pairs);     buf.d_df2_pairs     = nullptr;
    hfree(buf.h_df2_draft_ids); buf.d_df2_draft_ids = nullptr;
    hfree(buf.h_df2_conf);      buf.d_df2_conf      = nullptr;
}

void zero_slot_ple_history(EngineGpuBuffers& buf, int slot, cudaStream_t stream) {
    if (!buf.d_ple_hist || slot < 0 || slot >= buf.total_slots) return;
    constexpr size_t kPleSlotBytes = static_cast<size_t>(kHcDim) * kPleHistoryRows * sizeof(float);
    cudaMemsetAsync(
        reinterpret_cast<uint8_t*>(buf.d_ple_hist) + static_cast<size_t>(slot) * kPleSlotBytes,
        0, kPleSlotBytes, stream);
}

void launch_gather_df2_commit_taps(
    const float* d_src_taps,
    const int32_t* d_accepted_idx,
    float* d_dst_taps,
    int n_keep,
    cudaStream_t stream
) {
    if (n_keep <= 0 || !d_src_taps || !d_accepted_idx || !d_dst_taps) return;
    constexpr int kVecCols = kDfTapDim / 4; // 2560
    const dim3 grid((kVecCols + 255) / 256, static_cast<unsigned>(n_keep));
    kernels::launch_pdl(grid, 256, stream, gather_df2_taps_kernel, d_src_taps, d_accepted_idx, d_dst_taps, n_keep);
}

// ============================================================================
// Full 40-Layer qwen4exp Decode / Speculative-Tree Verify Forward Pass
// ============================================================================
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
    bool independent_roots,
    bool scalar_order,
    bool capture,
    bool all_dense
) {
    const bool use_int8 = packed_dense(1);
    kernels::PdlScope pdl(capture);
    // The reference width selects arithmetic only. Storage and launches
    // always use the actual row count, including for unpadded M=1.
    const int hc_reference_rows = scalar_order ? 1 : 8;
    kernels::VerifyTreeMeta tree_meta{};
    tree_meta.M            = M;
    tree_meta.slot         = 0;
    tree_meta.d_slots      = buf.d_meta->slots;
    tree_meta.d_pos        = buf.d_meta->positions;
    tree_meta.d_past_len   = buf.d_past_lens;
    tree_meta.d_parent_idx = buf.d_meta->parent_idx;
    tree_meta.d_tree_mask  = buf.d_meta->tree_mask;
    tree_meta.d_active_row = buf.d_meta->active_row;
    tree_meta.speculative  = true; // Stages GDN/QSA updates into `d_spec_*` so 100% static CUDA Graph captures!
    tree_meta.commit_gdn_root = fuse_gdn_root(M, independent_roots);
    tree_meta.independent_roots = independent_roots;

    // 1. Token Embedding Gather -> 4-Stream Hyper-Connection Broadcast `d_R [M, 8192]`
    kernels::launch_embedding_gather(
        weights.token_embd, buf.d_meta->token_ids, M, /*d_out_emb=*/nullptr, buf.d_R, stream);

    bool pending_ffn_write = false;
    int  gdn_ord           = 0;
    int  qsa_ord           = 0;

    // 2. All 40 Hybrid (30 GDN + 10 QSA + Layer-1 PLE + 40 MoE) Layers
    for (int l = 0; l < kNumLayers; ++l) {
        const TargetLayerWeights& lw = weights.layers[l];

        // Layer 1 PLE runs AFTER Layer 0's FFN write and BEFORE Layer 1's `hc_attn` read!
        if (l == kPleLayer && lw.has_ple) {
            if (pending_ffn_write) {
                kernels::launch_hc_write(buf.d_R, buf.d_block_out, buf.d_inj_ffn, M, stream);
                pending_ffn_write = false;
            }
            kernels::launch_ple_layer1(
                lw.ple,
                buf.d_meta->token_ids,
                buf.d_meta->prev2_ids,
                buf.d_meta->parent_idx,
                buf.d_meta->slots,
                buf.d_R,
                buf.d_ple_hist,
                buf.d_ple_norm_out,
                M, gemm_ws, stream,
                buf.d_meta->active_row, scalar_order, gemm_cache);
        }

        // Check if this layer's `hc_attn` read output `mixed [M, 2048]` is one of DFlash2's 5 taps ({20,24,28,32,36})
        const int tap_k = (record_df2_taps && weights.dflash2.loaded) ? df2_tap_slot_for_layer(l) : -1;
        float* tap_dst  = (tap_k >= 0) ? (buf.d_df2_taps + tap_k * kHiddenSize) : nullptr;

        // Pre-Attn Hyper-Connection Read (fusing previous layer's FFN write when pending!)
        const bool attn_q8 = kernels::launch_hc_read(
            lw.hc_attn,
            buf.d_R,
            pending_ffn_write ? buf.d_block_out : nullptr,
            pending_ffn_write ? buf.d_inj_ffn   : nullptr,
            buf.d_mixed,
            buf.d_inj_attn,
            M, gemm_ws, stream,
            tap_dst, (tap_k >= 0) ? kDfTapDim : 0, hc_reference_rows, gemm_cache, {}, !use_int8);
        pending_ffn_write = false;

        // Sequence-Mixing Sublayer (GDN vs QSA)
        if (!lw.is_qsa) {
            kernels::launch_linear_pair(
                lw.gdn.attn_qkv,  buf.d_qkv_or_qfull,
                lw.gdn.attn_gate, buf.d_z_or_gated,
                buf.d_mixed, M, gemm_cache, gemm_ws, stream, use_int8, attn_q8);

            void* gdn_slabs = kernels::prepare_gdn_decode_q6_slabs(
                lw.gdn.ssm_out, M, gemm_cache, gemm_ws);
            const bool fused_q6 = kernels::launch_gdn_sequence(
                lw.gdn, gdn_ord++, attn_pool,
                buf.d_mixed, buf.d_qkv_or_qfull, buf.d_z_or_gated,
                buf.d_gdn_y, tree_meta, stream, gdn_slabs);

            if (fused_q6) {
                kernels::launch_gdn_decode_q6_projection(
                    lw.gdn.ssm_out, gemm_cache, gemm_ws, buf.d_block_out, M, stream);
            } else {
                kernels::launch_linear(
                    lw.gdn.ssm_out, buf.d_gdn_y, buf.d_block_out,
                    M, gemm_cache, gemm_ws, stream, use_int8);
            }
        } else {
            kernels::launch_linear_triple(
                lw.qsa.attn_q, buf.d_qkv_or_qfull,
                lw.qsa.attn_k, buf.d_qsa_k,
                lw.qsa.attn_v, buf.d_qsa_v,
                buf.d_mixed, M, gemm_cache, gemm_ws, stream, use_int8, attn_q8);

            kernels::launch_qsa_attention(
                lw.qsa, qsa_ord++, attn_pool,
                buf.d_mixed, buf.d_qkv_or_qfull, buf.d_qsa_k, buf.d_qsa_v,
                buf.d_z_or_gated, tree_meta, stream, all_dense);

            kernels::launch_linear(
                lw.qsa.attn_output, buf.d_z_or_gated, buf.d_block_out,
                M, gemm_cache, gemm_ws, stream, use_int8);
        }

        // Pre-FFN Hyper-Connection Read (fusing Attn `gr_write`!) + Fused MoE
        kernels::launch_hc_read(
            lw.hc_ffn,
            buf.d_R,
            buf.d_block_out,
            buf.d_inj_attn,
            buf.d_mixed,
            buf.d_inj_ffn,
            M, gemm_ws, stream, nullptr, 0, hc_reference_rows, gemm_cache);

        const cudaError_t moe_status = kernels::launch_moe_layer(
            lw.moe, l, buf.d_mixed, buf.d_block_out,
            M, gemm_cache, gemm_ws, stream, tree_meta.d_active_row, scalar_order, capture);
        if (moe_status != cudaSuccess) return moe_status;
        pending_ffn_write = true;
    }

    // 3. Output Hyper-Connection Read (fusing Layer 39's FFN `gr_write`!) + LM Head
    const bool head_q8 = kernels::launch_hc_read(
        weights.output_hc,
        buf.d_R,
        pending_ffn_write ? buf.d_block_out : nullptr,
        pending_ffn_write ? buf.d_inj_ffn   : nullptr,
        buf.d_head_mixed,
        /*d_out_inject=*/nullptr,
        M, gemm_ws, stream, nullptr, 0, hc_reference_rows, gemm_cache, {}, !full_logits);

    if (full_logits) {
        kernels::launch_lm_head_logits(
            weights.lm_head, buf.d_head_mixed, buf.d_logits,
            M, gemm_cache, gemm_ws, stream);
    } else {
        kernels::launch_lm_head_argmax(
            weights.lm_head, buf.d_head_mixed, buf.d_out_tokens,
            M, gemm_cache, gemm_ws, stream, buf.d_meta->active_row,
            buf.d_meta->parent_idx, buf.d_meta->token_ids, 3, head_q8);
    }
    return pdl.status();
}

// ============================================================================
// High-TFLOPS 40-Layer Chunked Prefill Forward Pass
// ============================================================================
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
) {
    const bool use_int8 = packed_dense(chunk_len);
    if (chunk_len <= 0) return;
    // A new checkpoint can make the whole next chunk eligible. Commit each
    // circular KV position at most once, retaining only its newest value.
    const int tail_n   = (weights.dflash2.loaded && tap_tail_rows > 0)
                             ? std::min({tap_tail_rows, chunk_len, buf.max_df2_tap_rows, kDfWindow})
                             : 0;
    const int tail_off = chunk_len - tail_n;

    fill_int32_array_kernel<<<(chunk_len + 255) / 256, 256, 0, stream>>>(
        buf.d_prefill_slots, chunk_len, slot, false);

    kernels::launch_embedding_gather(
        weights.token_embd, buf.d_prefill_toks, chunk_len, /*d_out_emb=*/nullptr, buf.d_R, stream);

    // Replace only the image-pad rows. The 4 HC streams start with
    // identical embeddings, just as they do in the text gather.
    for (const auto& im : image_rows) {
        const int start = std::max(pos0,im.start);
        const int stop = std::min(pos0+chunk_len,im.start+int(im.rows.size()/kHiddenSize));
        if(start>=stop) continue;
        for(int hc=0;hc<kHcCount;++hc)
            cudaMemcpy2DAsync(buf.d_R+(start-pos0)*kHcDim+hc*kHiddenSize,kHcDim*sizeof(float),
                              im.rows.data()+(start-im.start)*kHiddenSize,kHiddenSize*sizeof(float),
                              kHiddenSize*sizeof(float),stop-start,cudaMemcpyHostToDevice,stream);
    }

    auto* hc_scratch = kernels::use_bf16_hc_prefill(weights, gemm_cache)
        ? reinterpret_cast<uint16_t*>(buf.d_ple_norm_out) : nullptr;
    bool pending_ffn_write = false;
    int  gdn_ord           = 0;
    int  qsa_ord           = 0;

    for (int l = 0; l < kNumLayers; ++l) {
        const TargetLayerWeights& lw = weights.layers[l];

        if (l == kPleLayer && lw.has_ple) {
            if (pending_ffn_write) {
                kernels::launch_hc_write(buf.d_R, buf.d_block_out, buf.d_inj_ffn, chunk_len, stream);
                pending_ffn_write = false;
            }
            kernels::launch_ple_layer1(
                lw.ple,
                buf.d_prefill_toks,
                buf.d_prefill_prev2,
                /*d_parent_idx=*/nullptr,
                buf.d_prefill_slots,
                buf.d_R,
                buf.d_ple_hist,
                buf.d_ple_norm_out,
                chunk_len, gemm_ws, stream,
                /*d_active_row=*/nullptr);
            // Commit normalized PLE outputs of this contiguous chunk into `slot`'s 9-row PLE history
            kernels::launch_ple_commit(
                buf.d_ple_hist, slot, buf.d_ple_norm_out,
                buf.d_iota, /*d_n_accepted=*/nullptr, chunk_len, stream);
        }

        kernels::launch_hc_read(
            lw.hc_attn,
            buf.d_R,
            pending_ffn_write ? buf.d_block_out : nullptr,
            pending_ffn_write ? buf.d_inj_ffn   : nullptr,
            buf.d_mixed,
            buf.d_inj_attn,
            chunk_len, gemm_ws, stream, nullptr, 0, 0, gemm_cache,
            hc_prefill_residual(hc_scratch, chunk_len, 0, l, false));
        pending_ffn_write = false;

        // Copy only the tail `<= 2048` rows' `d_mixed` into `d_df2_taps` via 2D async D2D memcpy!
        if (tail_n > 0) {
            const int tap_k = df2_tap_slot_for_layer(l);
            if (tap_k >= 0) {
                cudaMemcpy2DAsync(
                    buf.d_df2_taps + tap_k * kHiddenSize,
                    static_cast<size_t>(kDfTapDim) * sizeof(float),
                    buf.d_mixed + static_cast<size_t>(tail_off) * kHiddenSize,
                    static_cast<size_t>(kHiddenSize) * sizeof(float),
                    static_cast<size_t>(kHiddenSize) * sizeof(float),
                    static_cast<size_t>(tail_n),
                    cudaMemcpyDeviceToDevice,
                    stream);
            }
        }

        if (!lw.is_qsa) {
            kernels::launch_linear_pair(
                lw.gdn.attn_qkv,  buf.d_qkv_or_qfull,
                lw.gdn.attn_gate, buf.d_z_or_gated,
                buf.d_mixed, chunk_len, gemm_cache, gemm_ws, stream, use_int8);

            const auto projection = kernels::prepare_gdn_q6_projection(
                lw.gdn.ssm_out, chunk_len, gemm_cache, gemm_ws, use_int8);
            kernels::launch_gdn_prefill(
                lw.gdn, gdn_ord++, attn_pool, slot, pos0, chunk_len,
                buf.d_mixed, buf.d_qkv_or_qfull, buf.d_z_or_gated,
                buf.d_gdn_y, stream, projection.slabs, projection.i8);

            if (projection) {
                kernels::launch_gdn_q6_projection(projection, buf.d_block_out, chunk_len, stream);
            } else {
                kernels::launch_linear(
                    lw.gdn.ssm_out, buf.d_gdn_y, buf.d_block_out,
                    chunk_len, gemm_cache, gemm_ws, stream, use_int8);
            }
        } else {
            // Only KV and indexer state survive the last layer of an
            // intermediate chunk. DFlash2 taps are already gathered above.
            if (l == kNumLayers - 1 && !eval_last_token_head && !buf.mtp_residuals) {
                kernels::launch_linear_pair(
                    lw.qsa.attn_k, buf.d_qsa_k, lw.qsa.attn_v, buf.d_qsa_v,
                    buf.d_mixed, chunk_len, gemm_cache, gemm_ws, stream, use_int8);
                kernels::launch_qsa_prefill(
                    lw.qsa, qsa_ord, attn_pool, slot, pos0, chunk_len,
                    buf.d_mixed, nullptr, buf.d_qsa_k, buf.d_qsa_v, nullptr, stream);
                break;
            }
            kernels::launch_linear_triple(
                lw.qsa.attn_q, buf.d_qkv_or_qfull,
                lw.qsa.attn_k, buf.d_qsa_k,
                lw.qsa.attn_v, buf.d_qsa_v,
                buf.d_mixed, chunk_len, gemm_cache, gemm_ws, stream, use_int8);

            kernels::launch_qsa_prefill(
                lw.qsa, qsa_ord++, attn_pool, slot, pos0, chunk_len,
                buf.d_mixed, buf.d_qkv_or_qfull, buf.d_qsa_k, buf.d_qsa_v,
                buf.d_z_or_gated, stream);

            kernels::launch_linear(
                lw.qsa.attn_output, buf.d_z_or_gated, buf.d_block_out,
                chunk_len, gemm_cache, gemm_ws, stream, use_int8);
        }

        kernels::launch_hc_read(
            lw.hc_ffn,
            buf.d_R,
            buf.d_block_out,
            buf.d_inj_attn,
            buf.d_mixed,
            buf.d_inj_ffn,
            chunk_len, gemm_ws, stream, nullptr, 0, 0, gemm_cache,
            hc_prefill_residual(hc_scratch, chunk_len, 0, l, true));

        kernels::launch_moe_layer(
            lw.moe, l, buf.d_mixed, buf.d_block_out,
            chunk_len, gemm_cache, gemm_ws, stream);
        pending_ffn_write = true;
    }

    // Commit tail DFlash2 taps into `slot`'s DFlash2 2048-entry KV ring so DFlash2 is warm immediately!
    if (tail_n > 0) {
        emit_dflash2_commit_taps(
            weights, gemm_cache, gemm_ws, attn_pool, buf,
            slot, pos0 + tail_off, tail_n, buf.d_df2_taps, stream);
    }

    // MTP pairs each complete HC residual with the *next* input token. The
    // last row still follows the original fused write + output_hc below.
    const int first = buf.mtp_first_row;
    if (buf.mtp_residuals && pending_ffn_write && chunk_len > first + int(eval_last_token_head)) {
        kernels::launch_hc_write(buf.d_R + first * kHcDim, buf.d_block_out + first * kHiddenSize,
                                 buf.d_inj_ffn + first * kHcCount,
                                 chunk_len - first - int(eval_last_token_head), stream);
    }
    // Evaluate `output_hc` + LM head on ONLY the final token `chunk_len - 1` (`M = 1`)!
    if (eval_last_token_head) {
        const size_t last = static_cast<size_t>(chunk_len - 1);
        kernels::launch_hc_read(
            weights.output_hc,
            buf.d_R + last * kHcDim,
            pending_ffn_write ? (buf.d_block_out + last * kHiddenSize) : nullptr,
            pending_ffn_write ? (buf.d_inj_ffn   + last * kHcCount)    : nullptr,
            buf.d_head_mixed,
            /*d_out_inject=*/nullptr,
            /*M=*/1, gemm_ws, stream);

        if (full_logits) {
            kernels::launch_lm_head_logits(
                weights.lm_head, buf.d_head_mixed, buf.d_logits,
                /*M=*/1, gemm_cache, gemm_ws, stream);
        } else {
            kernels::launch_lm_head_argmax(
                weights.lm_head, buf.d_head_mixed, buf.d_out_tokens,
                /*M=*/1, gemm_cache, gemm_ws, stream);
        }
    }
}

// ============================================================================
// Fused Multi-Slot 40-Layer Batched Prefill (`C = 2..64` Concurrent Arrivals)
// ============================================================================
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
) {
    if (!slices || num_slices <= 0 || total_rows <= 0) return;
    const bool use_int8 = packed_dense(slices[0].len);

    bool any_taps = false;
    if (weights.dflash2.loaded && total_rows <= buf.max_df2_tap_rows) {
        for (int s = 0; s < num_slices; ++s) {
            if (slices[s].tap_len > 0) { any_taps = true; break; }
        }
    }

    // Batch HC rows only across prompts with the same normalization,
    // injection reduction, split-K and RMS storage policy. A split-K group
    // needs eight rows per token from the 4096-row low-rank scratch.
    auto hc_class = [](int n) {
        return n < 6 ? 0 : n < 48 ? 1 : n <= 128 ? 2 : n < 512 ? 3 : 4;
    };
    auto* hc_scratch = kernels::use_bf16_hc_prefill(weights, gemm_cache)
        ? reinterpret_cast<uint16_t*>(buf.d_ple_norm_out) : nullptr;
    auto read_hc = [&](const HcWeights& hc, bool write_prev, const float* in_inj, float* out_inj,
                       int layer, bool ffn) {
        for (int s = 0; s < num_slices;) {
            const int ref = slices[s].len;
            const int base = slices[s].row_off;
            const int cap = ref < 6 ? 5 : ref <= 128 ? 512 : total_rows;
            int n = ref;
            ++s;
            while (s < num_slices && hc_class(slices[s].len) == hc_class(ref) &&
                   n + slices[s].len <= cap) {
                n += slices[s++].len;
            }
            kernels::launch_hc_read(
                hc, buf.d_R + base * kHcDim,
                write_prev ? buf.d_block_out + base * kHiddenSize : nullptr,
                write_prev ? in_inj + base * kHcCount : nullptr,
                buf.d_mixed + base * kHiddenSize, out_inj + base * kHcCount,
                n, gemm_ws, stream, nullptr, 0, ref, gemm_cache,
                hc_prefill_residual(hc_scratch, ref, base, layer, ffn));
        }
    };

    kernels::launch_embedding_gather(
        weights.token_embd, buf.d_prefill_toks, total_rows, /*d_out_emb=*/nullptr, buf.d_R, stream);

    bool pending_ffn_write = false;
    int  gdn_ord           = 0;
    int  qsa_ord           = 0;

    for (int l = 0; l < kNumLayers; ++l) {
        const TargetLayerWeights& lw = weights.layers[l];

        if (l == kPleLayer && lw.has_ple) {
            if (pending_ffn_write) {
                kernels::launch_hc_write(buf.d_R, buf.d_block_out, buf.d_inj_ffn, total_rows, stream);
                pending_ffn_write = false;
            }
            kernels::launch_ple_layer1(
                lw.ple,
                buf.d_prefill_toks,
                buf.d_prefill_prev2,
                buf.d_prefill_parent,
                buf.d_prefill_slots,
                buf.d_R,
                buf.d_ple_hist,
                buf.d_ple_norm_out,
                total_rows, gemm_ws, stream,
                /*d_active_row=*/nullptr);
            for (int s = 0; s < num_slices; ++s) {
                if (slices[s].len > 0) {
                    kernels::launch_ple_commit(
                        buf.d_ple_hist, slices[s].slot, buf.d_ple_norm_out,
                        buf.d_iota + slices[s].row_off, /*d_n_accepted=*/nullptr, slices[s].len, stream);
                }
            }
        }

        read_hc(lw.hc_attn, pending_ffn_write, buf.d_inj_ffn, buf.d_inj_attn, l, false);
        pending_ffn_write = false;

        if (any_taps) {
            const int tap_k = df2_tap_slot_for_layer(l);
            if (tap_k >= 0) {
                cudaMemcpy2DAsync(
                    buf.d_df2_taps + tap_k * kHiddenSize,
                    static_cast<size_t>(kDfTapDim) * sizeof(float),
                    buf.d_mixed,
                    static_cast<size_t>(kHiddenSize) * sizeof(float),
                    static_cast<size_t>(kHiddenSize) * sizeof(float),
                    static_cast<size_t>(total_rows),
                    cudaMemcpyDeviceToDevice,
                    stream);
            }
        }

        if (!lw.is_qsa) {
            const int cur_gdn = gdn_ord++;
            kernels::launch_linear_pair(
                lw.gdn.attn_qkv,  buf.d_qkv_or_qfull,
                lw.gdn.attn_gate, buf.d_z_or_gated,
                buf.d_mixed, total_rows, gemm_cache, gemm_ws, stream, use_int8);

            kernels::launch_gdn_batched_prefill(
                lw.gdn, cur_gdn, attn_pool, slices, num_slices, total_rows,
                buf.d_mixed, buf.d_qkv_or_qfull, buf.d_z_or_gated, buf.d_gdn_y, stream);

            kernels::launch_linear(
                lw.gdn.ssm_out, buf.d_gdn_y, buf.d_block_out,
                total_rows, gemm_cache, gemm_ws, stream, use_int8);
        } else {
            const int cur_qsa = qsa_ord++;
            kernels::launch_linear_triple(
                lw.qsa.attn_q, buf.d_qkv_or_qfull,
                lw.qsa.attn_k, buf.d_qsa_k,
                lw.qsa.attn_v, buf.d_qsa_v,
                buf.d_mixed, total_rows, gemm_cache, gemm_ws, stream, use_int8);

            for (int s = 0; s < num_slices; ++s) {
                const size_t ro = static_cast<size_t>(slices[s].row_off);
                kernels::launch_qsa_prefill(
                    lw.qsa, cur_qsa, attn_pool, slices[s].slot, slices[s].pos0, slices[s].len,
                    buf.d_mixed        + ro * kHiddenSize,
                    buf.d_qkv_or_qfull + ro * 8192ULL,
                    buf.d_qsa_k        + ro * kQsaKvDim,
                    buf.d_qsa_v        + ro * kQsaKvDim,
                    buf.d_z_or_gated   + ro * 4096ULL,
                    stream);
            }

            kernels::launch_linear(
                lw.qsa.attn_output, buf.d_z_or_gated, buf.d_block_out,
                total_rows, gemm_cache, gemm_ws, stream, use_int8);
        }

        read_hc(lw.hc_ffn, true, buf.d_inj_attn, buf.d_inj_ffn, l, true);

        // Keep the single-row, narrow FP16 and wide NVFP4 paths distinct.
        for (int s = 0; s < num_slices;) {
            const int base = slices[s].row_off;
            const int ref = slices[s++].len;
            int n = ref;
            if (n > 24) {
                while (s < num_slices && slices[s].len > 24 && (slices[s].len >= 512) == (ref >= 512))
                    n += slices[s++].len;
            } else if (n > 1) {
                while (s < num_slices && slices[s].len > 1 && n + slices[s].len <= 24)
                    n += slices[s++].len;
            }
            kernels::launch_moe_layer(
                lw.moe, l, buf.d_mixed + base * kHiddenSize, buf.d_block_out + base * kHiddenSize,
                n, gemm_cache, gemm_ws, stream, nullptr, false, false, ref);
        }
        pending_ffn_write = true;
    }

    if (any_taps) {
        Df2CommitSlice df_slices[kMaxTreeNodes]{};
        int n_df = 0;
        for (int s = 0; s < num_slices && n_df < kMaxTreeNodes; ++s) {
            if (slices[s].tap_len > 0) {
                df_slices[n_df].slot    = slices[s].slot;
                df_slices[n_df].pos0    = slices[s].pos0 + slices[s].tap_off;
                df_slices[n_df].row_off = slices[s].row_off + slices[s].tap_off;
                df_slices[n_df].n_rows  = slices[s].tap_len;
                ++n_df;
            }
        }
        if (n_df > 0) {
            emit_dflash2_batched_commit_taps(
                weights, gemm_cache, gemm_ws, attn_pool, buf,
                df_slices, n_df, total_rows, buf.d_df2_taps, stream);
        }
    }

    if (pending_ffn_write) {
        kernels::launch_hc_write(buf.d_R, buf.d_block_out, buf.d_inj_ffn, total_rows, stream);
    }

    // Gather each request's final prompt row (`buf.d_accepted_idx[0..num_slices-1]`) into `buf.d_ple_norm_out`
    // and evaluate `output_hc` + `lm_head` across all `num_slices` requests in ONE fused launch!
    constexpr int kHcVecCols = kHcDim / 4; // 2048
    const dim3 ggrid((kHcVecCols + 255) / 256, static_cast<unsigned>(num_slices));
    gather_hc_rows_kernel<<<ggrid, 256, 0, stream>>>(
        buf.d_R, buf.d_accepted_idx, buf.d_ple_norm_out, num_slices);

    // A single prompt always uses FP32 activations for the final HC.
    for (int base = 0; base < num_slices; base += 5) {
        kernels::launch_hc_read(
            weights.output_hc, buf.d_ple_norm_out + base * kHcDim, nullptr, nullptr,
            buf.d_head_mixed + base * kHiddenSize, nullptr,
            std::min(5, num_slices - base), gemm_ws, stream);
    }

    if (any_greedy) {
        kernels::launch_lm_head_argmax(
            weights.lm_head, buf.d_head_mixed, buf.d_out_tokens,
            num_slices, gemm_cache, gemm_ws, stream);
    }
    if (any_full_logits) {
        kernels::launch_lm_head_logits(
            weights.lm_head, buf.d_head_mixed, buf.d_logits,
            num_slices, gemm_cache, gemm_ws, stream);
    }
}

// ============================================================================
// DFlash2 Context Tap Commit (`fc -> hidden_norm -> 5x (k_proj, v_proj -> ring)`)
// ============================================================================
#ifdef SF_DIRECT
// Capture-safe: only weight descriptors and the shape are captured. Batched
// decoding reads slot and position from the currently bound metadata.
static bool try_df_kv_commit5(const DFlash2Weights& df, const kernels::GemmWeightCache* cache,
                              void* workspace, kernels::AttnStatePool* pool, EngineGpuBuffers& buf,
                              int slot, int pos0, int rows, bool indexed, cudaStream_t stream) {
    static_assert(kDfWindow >= 16 * kDfLayers);
    static const bool disabled = std::getenv("SF_DISABLE_DF_KV_FUSION") != nullptr;
    if (disabled || rows > 16 || !pool ||
        !kernels::launch_df_kv_projection5(df, buf.d_df2_ctx_norm, buf.d_df2_k, buf.d_df2_v,
                                          rows, cache, workspace, stream)) return false;
    kernels::launch_df_kv_commit5(df, pool, slot, pos0, rows, buf.d_df2_k, buf.d_df2_v, stream,
                                  indexed ? buf.d_accepted_idx : nullptr,
                                  indexed ? buf.d_meta->slots : nullptr,
                                  indexed ? buf.d_meta->positions : nullptr);
    return true;
}
#endif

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
    bool all_decode_rows
) {
    const DFlash2Weights& df = weights.dflash2;
    if (!df.loaded || total_rows <= 0 || !d_tap_src) return;
    if (!all_decode_rows && (!slices || num_slices <= 0)) return;

    kernels::launch_linear(
        df.fc, d_tap_src, buf.d_df2_ctx, total_rows, gemm_cache, gemm_ws, stream);
    kernels::launch_rms_norm_bf16w(
        buf.d_df2_ctx, df.hidden_norm_bf16, buf.d_df2_ctx_norm,
        total_rows, kHiddenSize, kRmsEps, stream);

#ifdef SF_DIRECT
    if (all_decode_rows && try_df_kv_commit5(df, gemm_cache, gemm_ws, attn_pool, buf,
                                             0, 0, total_rows, true, stream)) return;
#endif
    for (int l = 0; l < kDfLayers; ++l) {
        const DFlash2LayerWeights& dl = df.layers[l];
        kernels::launch_linear_pair(
            dl.k_proj, buf.d_df2_k,
            dl.v_proj, buf.d_df2_v,
            buf.d_df2_ctx_norm, total_rows, gemm_cache, gemm_ws, stream);
        // The accepted rows still address the original slots and positions
        // until the next forward pass. Scatter all rings in one launch.
        if (all_decode_rows) {
            kernels::launch_df_kv_commit(
                dl, l, attn_pool, 0, 0, nullptr, total_rows, buf.d_df2_k, buf.d_df2_v, stream,
                buf.d_accepted_idx, buf.d_meta->slots, buf.d_meta->positions);
            continue;
        }
        for (int s = 0; s < num_slices; ++s) {
            if (slices[s].n_rows > 0) {
                const size_t ro = static_cast<size_t>(slices[s].row_off);
                kernels::launch_df_kv_commit(
                    dl, l, attn_pool, slices[s].slot, slices[s].pos0, /*d_pos0=*/nullptr, slices[s].n_rows,
                    buf.d_df2_k + ro * 256ULL,
                    buf.d_df2_v + ro * 256ULL,
                    stream);
            }
        }
    }
}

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
) {
    const DFlash2Weights& df = weights.dflash2;
    if (!df.loaded || n_rows <= 0 || !d_tap_src) return;

    kernels::launch_linear(
        df.fc, d_tap_src, buf.d_df2_ctx, n_rows, gemm_cache, gemm_ws, stream);
    kernels::launch_rms_norm_bf16w(
        buf.d_df2_ctx, df.hidden_norm_bf16, buf.d_df2_ctx_norm,
        n_rows, kHiddenSize, kRmsEps, stream);

#ifdef SF_DIRECT
    if (try_df_kv_commit5(df, gemm_cache, gemm_ws, attn_pool, buf,
                          slot, pos0, n_rows, false, stream)) return;
#endif
    for (int l = 0; l < kDfLayers; ++l) {
        const DFlash2LayerWeights& dl = df.layers[l];
        kernels::launch_linear_pair(
            dl.k_proj, buf.d_df2_k,
            dl.v_proj, buf.d_df2_v,
            buf.d_df2_ctx_norm, n_rows, gemm_cache, gemm_ws, stream);
        kernels::launch_df_kv_commit(
            dl, l, attn_pool, slot, pos0, /*d_pos0=*/nullptr, n_rows,
            buf.d_df2_k, buf.d_df2_v, stream);
    }
}

// ============================================================================
// Full 5-Layer DFlash2 batched draft pass
// ============================================================================
cudaError_t emit_dflash2_draft_forward(
    const ModelWeights& weights,
    const kernels::GemmWeightCache* gemm_cache,
    void* gemm_ws,
    kernels::AttnStatePool* attn_pool,
    EngineGpuBuffers& buf,
    DraftShape shape,
    cudaStream_t stream, bool capture
) {
    const DFlash2Weights& df = weights.dflash2;
    if (!df.loaded) return cudaSuccess;
    kernels::PdlScope pdl(capture);

    if (shape.count < 1 || shape.count > kMaxDraftSlots || shape.width < 2 ||
        shape.width > kDfMaxBlockSize || shape.compact < 0 || shape.compact > shape.count ||
        shape.count * shape.width > kMaxTreeNodes) return cudaErrorInvalidValue;
    const int B = shape.count * shape.width;
    const int D1 = shape.width - 1;

    // Gather one anchor and D1 masked rows per block.
    kernels::launch_embedding_gather(
        weights.token_embd, buf.d_draft->tokens, B, buf.d_df2_x, /*d_out_R=*/nullptr, stream);

    // 2. All 5 DFlash2 Sliding-Window GQA + 2-Tap Dynamic Conv + SwiGLU Layers
    for (int l = 0; l < kDfLayers; ++l) {
        const DFlash2LayerWeights& dl = df.layers[l];

        // Attention half wrapped in dynamic 2-tap group conv
        kernels::launch_rms_norm_bf16w(
            buf.d_df2_x, dl.attn_norm_bf16, buf.d_df2_xn, B, kHiddenSize, kRmsEps, stream);
        kernels::launch_linear(
            dl.attn_conv_proj, buf.d_df2_xn, buf.d_df2_dyn, B, gemm_cache, gemm_ws, stream);
        kernels::launch_df_dyn_conv2(
            buf.d_df2_xn, buf.d_df2_dyn, dl.attn_conv_base,
            buf.d_df2_conv_out, B, shape.width, /*is_post_add=*/false, stream);

        kernels::launch_linear_triple(
            dl.q_proj, buf.d_df2_q,
            dl.k_proj, buf.d_df2_k,
            dl.v_proj, buf.d_df2_v,
            buf.d_df2_conv_out, B, gemm_cache, gemm_ws, stream);

        kernels::launch_df_draft_attn(
            dl, l, attn_pool, 0, 0, buf.d_draft->positions, B,
            buf.d_df2_q, buf.d_df2_k, buf.d_df2_v,
            /*d_tree_mask=*/nullptr, buf.d_df2_attn_out, stream, buf.d_draft->slots, shape.width);

        kernels::launch_linear(
            dl.o_proj, buf.d_df2_attn_out, buf.d_df2_proj_out, B, gemm_cache, gemm_ws, stream);
        // CRITICAL: Convolve `d_df2_proj_out` (o_proj output) and ADD into residual `d_df2_x`!
        kernels::launch_df_dyn_conv2(
            buf.d_df2_proj_out, buf.d_df2_dyn, dl.attn_conv_base,
            buf.d_df2_x, B, shape.width, /*is_post_add=*/true, stream);

        // SwiGLU MLP half wrapped in dynamic 2-tap group conv
        kernels::launch_rms_norm_bf16w(
            buf.d_df2_x, dl.post_norm_bf16, buf.d_df2_xn, B, kHiddenSize, kRmsEps, stream);
        kernels::launch_linear(
            dl.mlp_conv_proj, buf.d_df2_xn, buf.d_df2_dyn, B, gemm_cache, gemm_ws, stream);
        kernels::launch_df_dyn_conv2(
            buf.d_df2_xn, buf.d_df2_dyn, dl.mlp_conv_base,
            buf.d_df2_conv_out, B, shape.width, /*is_post_add=*/false, stream);

        kernels::launch_linear_pair(
            dl.gate_proj, buf.d_df2_gate,
            dl.up_proj,   buf.d_df2_up,
            buf.d_df2_conv_out, B, gemm_cache, gemm_ws, stream);
        kernels::launch_draft_down(
            dl.down_proj, buf.d_df2_gate, buf.d_df2_up, buf.d_df2_swiglu,
            buf.d_df2_proj_out, B, gemm_cache, gemm_ws, stream);
        kernels::launch_df_dyn_conv2(
            buf.d_df2_proj_out, buf.d_df2_dyn, dl.mlp_conv_base,
            buf.d_df2_x, B, shape.width, /*is_post_add=*/true, stream);
    }

    // Exclude anchors and pack the rows of each vocabulary group together.
    for (int i = 0; i < shape.count; ++i) {
        kernels::launch_rms_norm_bf16w(
            buf.d_df2_x + (i * shape.width + 1) * kHiddenSize, df.norm_bf16,
            buf.d_df2_final_norm + i * D1 * kHiddenSize, D1, kHiddenSize, kRmsEps, stream);
    }
    // Use the spare row of the last eight-row tile for the native MTP head.
    float* mtp_row = nullptr;
    if (shape.mtp_quarters) {
        mtp_row = buf.d_df2_final_norm + D1 * kHiddenSize;
        if (shape.count != 1 || !buf.mtp ||
            !buf.mtp->emit_root(buf.d_draft->slots, buf.d_draft->positions,
                                buf.d_draft->tokens, mtp_row, shape.mtp_pending)) return cudaErrorInvalidValue;
    }
    const int K = shape.top_k;
    for (int group = 0; group < 2; ++group) {
        const int start = group ? shape.compact * D1 : 0;
        const int rows = (group ? shape.count - shape.compact : shape.compact) * D1;
        if (rows == 0) continue;
        kernels::launch_lm_head_topk_logprobs(
            weights.lm_head, buf.d_df2_final_norm + start * kHiddenSize,
            buf.d_df2_top_ids + start * K, buf.d_df2_top_lps + start * K,
            rows, K, gemm_cache, gemm_ws, stream, group == 0,
            weights.draft_vocab.enabled() ? &buf.d_draft->context[group ? shape.compact : 0][0] : nullptr, D1,
            shape.keep, mtp_row, shape.mtp_quarters);
    }
    kernels::launch_linear(
        df.sel_hidden_proj, buf.d_df2_final_norm, buf.d_df2_sel_h,
        D1 * shape.count, gemm_cache, gemm_ws, stream);

    kernels::launch_df_candidate_select(
        buf.d_draft->tokens, buf.d_df2_top_ids, buf.d_df2_top_lps, buf.d_df2_sel_h,
        df.pred_codebook, df.succ_codebook, D1, K, kDfRank,
        buf.d_df2_draft_ids, buf.d_df2_conf, buf.d_df2_pairs, stream, shape.count, shape.mtp_quarters);
    return pdl.status();
}

} // namespace sf
