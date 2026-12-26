#pragma once
// ============================================================================
// src/engine/gumbel_sampler.cuh — Exact Coupled Philox4x32-10 Gumbel-Max,
//   Tree-Ancestor-Aware Penalties, Top-K / Top-P / Min-P, & Logprobs GPU Sampler
//
// Mathematical Guarantees:
//   - 0.0000 TVD (zero distribution drift) for ANY `temperature`, `top_k`,
//     `top_p`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`.
//   - 100% bit-for-bit trajectory identity between `spec=0` (single-token decode)
//     and arbitrary multi-branch `spec=tree` for any fixed `(seed, SamplingParams)`!
//   - Exact CPU reference twin `cpu_sample_token_exact()` for unit verification.
// ============================================================================

#include "sf_config.h"
#include "sf_engine.hpp"
#include "tree_planner.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace sf {

inline constexpr int kMaxTopLogprobsOut = 20;

struct alignas(16) DeviceRowSampleParams {
    uint64_t seed          = 0;
    int64_t  draw_pos      = 0;     // Sequence position of this row (`base_pos + depth[m]`)
    uint64_t tree_anc_mask = 1ULL;  // Intra-tree ancestor bitmask (relative to `slot_row0`, incl. self!)
    float    temperature   = 0.0f;  // <= 0 => exact greedy argmax
    float    top_p         = 1.0f;
    float    min_p         = 0.0f;
    int32_t  top_k         = 0;
    float    rep_penalty   = 1.0f;
    float    freq_penalty  = 0.0f;
    float    pres_penalty  = 0.0f;
    int32_t  hist_offset   = 0;     // Start index in `d_penalty_hist`
    int32_t  hist_len      = 0;     // Number of committed tokens in `d_penalty_hist` prior to `slot_row0`
    int32_t  slot_row0     = 0;     // Start row of this slot's tree in `d_batch_tokens`
    int32_t  want_logprobs = -1;    // -1 = off, 0..20 = output chosen logprob + top-K logprobs
    uint8_t  active        = 1;     // 0 = padded inactive row
    uint8_t  pad[7]        = {};
};

struct alignas(16) DeviceRowLogprobOut {
    float   chosen_logprob                = 0.0f;
    int32_t num_top                       = 0;
    int32_t top_ids[kMaxTopLogprobsOut]   = {};
    float   top_lps[kMaxTopLogprobsOut]   = {};
};

// Launch tree-aware penalty pre-pass (if `any_penalties`) + exact Coupled Philox4x32-10 Gumbel-Max
// sampling across `M` rows of `d_logits [M, vocab_size]`.
// Note: If `any_penalties == true`, `d_logits` is updated in-place at the <=192 penalized token IDs.
void launch_coupled_gumbel_sample(
    float* d_logits,                           // [M, vocab_size] FP32
    int M,
    int vocab_size,
    const DeviceRowSampleParams* d_row_params, // [M]
    const int32_t* d_batch_tokens,             // [M] input tokens of current verify pass (for tree-ancestor penalties)
    const int32_t* d_penalty_hist,             // flat recent history buffer (optional, nullptr if no history)
    bool any_penalties,
    bool any_logprobs,
    int32_t* d_out_tokens,                     // [M] output sampled token IDs
    DeviceRowLogprobOut* d_out_logprobs,       // optional [M] (nullptr when !any_logprobs)
    cudaStream_t stream
);

// Exact FP64 CPU reference implementation (0-ULP twin of `launch_coupled_gumbel_sample`)
int32_t cpu_sample_token_exact(
    const float* raw_logits,
    int vocab_size,
    const DeviceRowSampleParams& p,
    const int32_t* batch_tokens,
    const int32_t* penalty_hist,
    DeviceRowLogprobOut* out_lp = nullptr
);

} // namespace sf
