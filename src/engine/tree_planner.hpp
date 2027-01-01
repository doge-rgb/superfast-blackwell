#pragma once
// Tree planning is advisory. Only matching target picks advance a branch.
// All plans are topologically sorted so the cost model can prune by prefix.

#include "sf_config.h"
#include "sf_engine.hpp"
#include "suffix_automaton.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#ifdef __CUDACC__
#define SF_HD __host__ __device__ __forceinline__
#else
#define SF_HD inline
#endif

namespace sf {

// ============================================================================
// Canonical Static CUDA-Graph Buckets (M = 1..128)
// ============================================================================

inline constexpr int kMaxSpecTreeNodes = kMaxTreeNodes;
static_assert(kMaxSpecTreeNodes == 64);

SF_HD constexpr uint64_t prefix_mask64(int n) noexcept {
    return n >= 64 ? ~0ULL : n <= 0 ? 0ULL : (1ULL << n) - 1ULL;
}
inline constexpr int kMaxBatchDecodeM  = 128;

inline constexpr std::array<int, 17> kCanonicalGraphBuckets = {
    1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128
};

SF_HD constexpr int next_graph_bucket(int M) noexcept {
    if (M <= 0) return 1;
    if (M <= 1) return 1;
    if (M <= 2) return 2;
    if (M <= 3) return 3;
    if (M <= 4) return 4;
    if (M <= 5) return 5;
    if (M <= 6) return 6;
    if (M <= 8) return 8;
    if (M <= 10) return 10;
    if (M <= 12) return 12;
    if (M <= 16) return 16;
    if (M <= 20) return 20;
    if (M <= 24) return 24;
    if (M <= 32) return 32;
    if (M <= 48) return 48;
    if (M <= 64) return 64;
    if (M <= 96) return 96;
    if (M <= 128) return 128;
    return 0; // > 128 falls back to chunked prefill path
}

// ============================================================================
// Host + Device Bit-Identical Philox4x32-10 Coupled Gumbel-Max RNG
// ============================================================================

struct Philox4x32 {
    static constexpr uint32_t kMul0   = 0xD2511F53u;
    static constexpr uint32_t kMul1   = 0xCD9E8D57u;
    static constexpr uint32_t kWeyl0  = 0x9E3779B9u;
    static constexpr uint32_t kWeyl1  = 0xBB67AE85u;
    static constexpr uint32_t kDomain = 0x53464257u; // "SFBW"

    // Exact 52-bit integer in [0, 2^52 - 1]
    SF_HD static uint64_t bits52(uint64_t seed, uint64_t seq_pos, uint32_t token_id) noexcept {
        uint32_t k0 = static_cast<uint32_t>(seed);
        uint32_t k1 = static_cast<uint32_t>(seed >> 32);
        uint32_t c0 = token_id;
        uint32_t c1 = static_cast<uint32_t>(seq_pos);
        uint32_t c2 = static_cast<uint32_t>(seq_pos >> 32);
        uint32_t c3 = kDomain;
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (int r = 0; r < 10; ++r) {
            const uint64_t p0  = static_cast<uint64_t>(kMul0) * c0;
            const uint64_t p1  = static_cast<uint64_t>(kMul1) * c2;
            const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
            const uint32_t lo0 = static_cast<uint32_t>(p0);
            const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
            const uint32_t lo1 = static_cast<uint32_t>(p1);
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            k0 += kWeyl0;
            k1 += kWeyl1;
        }
        return ((static_cast<uint64_t>(c0) << 20) ^ (c1 & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
    }

    // Strictly open (0, 1) IEEE-754 binary32 uniform in [2^-24, 1 - 2^-24]:
    //   bits23 in [0, 2^23 - 1] => (bits23 + 0.5f) has at most 24 significand bits (exact in binary32!),
    //   so u is strictly inside (0, 1) with ZERO FP64 instructions on sm_121a!
    SF_HD static float uniform_open_f32(uint64_t seed, uint64_t seq_pos, uint32_t token_id) noexcept {
        const uint32_t b23 = static_cast<uint32_t>(bits52(seed, seq_pos, token_id) & 0x7FFFFFULL);
        constexpr float kInv2p23 = 1.0f / 8388608.0f; // 2^-23
        return (static_cast<float>(b23) + 0.5f) * kInv2p23;
    }

    // Exact FP32 Gumbel(0, 1) = -logf(-logf(u)) using native Blackwell SFU (zero FP64 emulation!)
    SF_HD static float gumbel_f32(uint64_t seed, uint64_t seq_pos, uint32_t token_id) noexcept {
        const float u = uniform_open_f32(seed, seq_pos, token_id);
#ifdef __CUDA_ARCH__
        return -logf(-logf(u));
#else
        return -std::log(-std::log(u));
#endif
    }
};

// ============================================================================
// DFlash2 Bilinear-Lattice Proposal Output (up to 15 positions x 32 candidates)
// ============================================================================

struct DFlash2Lattice {
    static constexpr int kMaxPositions = 15; // Short (7), two short (14), or long (15)
    static constexpr int kMaxTopK      = kDfMaxTopK;

    int     num_positions = 0;  // Typically 7 (block=8 -> D1=7), or 14 for 2-block chain
    int     policy        = 0;
    int     top_k         = 16; // Candidates per position
    // Unary candidate token IDs & log-scores from DFlash2 head_topk
    int32_t cand_id[kMaxPositions][kMaxTopK]{};
    float   cand_lp[kMaxPositions][kMaxTopK]{};
    // Bilinear candidate_selector transition dots: pairs[p][k_prev][k_curr]
    // For p == 0, k_prev == 0 corresponds to `anchor_token`.
    bool    has_pairs = false;
    // The GPU selector emits the joint score so its greedy walk and the
    // CPU planner can rank exactly the same values, including rounding.
    bool    pairs_include_unary = false;
    float score(int pos, int prev, int k) const noexcept {
        if (!has_pairs || prev < 0 || prev >= top_k) return cand_lp[pos][k];
        const float v = pairs[pos][prev][k];
        return pairs_include_unary ? v : cand_lp[pos][k] + v;
    }
    float   pairs[kMaxPositions][kMaxTopK][kMaxTopK]{};
    // Optional pre-walked 1D primary path (when candidate_path ran on GPU without full pair readback)
    bool    has_primary_path = false;
    int32_t primary_ids[kMaxPositions]{};
    float   primary_conf[kMaxPositions]{};
};

// ============================================================================
// Verified Speculative Tree Layout (1 <= num_nodes <= bucket_m <= 64)
// ============================================================================

struct SpecTreePlan {
    int         num_nodes    = 1;  // Live tree nodes (1 = root only, up to 64)
    int         bucket_m     = 1;  // Padded static CUDA-Graph bucket M >= num_nodes
    int         max_depth    = 0;  // Maximum depth of any node in the tree (root = 0)
    int         primary_depth = 0; // Length of primary highest-prob chain (for draft_offered telemetry)
    double      expected_tokens = 1.0;

    // Topological tree arrays (sized for kMaxSpecTreeNodes = 64; padded rows [num_nodes..bucket_m-1] are inactive)
    int32_t     tokens[kMaxSpecTreeNodes]{};        // Input token ID at node m (tokens[0] = anchor)
    int32_t     positions[kMaxSpecTreeNodes]{};     // Sequence position at node m (positions[0] = base_pos; -1 on padded rows)
    int32_t     parent_row[kMaxSpecTreeNodes]{};    // Parent node index in [0, m-1], or -1 for root/padding
    int32_t     depth[kMaxSpecTreeNodes]{};         // Tree depth (0 at root)
    uint64_t    tree_anc_mask[kMaxSpecTreeNodes]{}; // Bit j is 1 iff node j is ancestor of m (incl. m itself; matches VerifyTreeMeta::d_tree_mask)
    uint8_t     active_row[kMaxSpecTreeNodes]{};    // 1 for m < num_nodes, 0 for padded rows
    TokenSource source[kMaxSpecTreeNodes]{};        // Target (root), DFlash, or Suffix
    float       reach_prob[kMaxSpecTreeNodes]{};    // Estimated P(node m is visited)
};

// Scalar decoding includes at most 192 prior tokens plus the current
// input. Topological order puts older ancestors in lower bits, even on
// a fork. Trim those before drawing from the same window on a deep row.
struct PenaltyWindow {
    uint64_t ancestors;
    int prior;
};

inline PenaltyWindow penalty_window(uint64_t path, int path_length, int available, int last_n) noexcept {
    const int window = std::clamp(last_n, 0, 193);
    if (!window) return {0, 0};
    while (path_length > window) {
        path &= path - 1;
        --path_length;
    }
    return {path, std::min(available, window - path_length)};
}

// Result of exact tree verification after target model produces `target_picks[0..num_nodes-1]`
struct TreeVerifyOutcome {
    int         num_accepted_tokens = 1; // Always >= 1 (at least root's target_pick[0]!)
    int32_t     emitted_tokens[kMaxSpecTreeNodes]{};
    TokenSource emitted_sources[kMaxSpecTreeNodes]{};
    int32_t     accepted_rows[kMaxSpecTreeNodes]{}; // Tree row indices [0, c1, c2, ...] whose KV/GDN/PLE states commit!
};

// ============================================================================
// Live GPU Bucket Cost Tracker (Online Renewal-Rate Optimization)
// ============================================================================

struct AdaptiveBucketCosts {
    // Independent rows choose 8 of 256 experts. Spine and fork overlap
    // factors are priors. Normalize sparse batches before updating the EMA.
    static double expected_experts(int live, int forks) noexcept {
        const double trials = 1.0 + 0.65 * (live - 1 - forks) + 0.90 * forks;
        return 256.0 * (1.0 - std::pow(1.0 - 8.0 / 256.0, trials));
    }
    static bool r10_cost_enabled() noexcept {
#ifdef __CUDA_ARCH__
        return false;
#else
        static const bool on = [] {
            const char* v = std::getenv("SF_R10_COST");
            return v && *v == '1';
        }();
        return on;
#endif
    }
    static double prior_ms(int bucket, int live, int forks) noexcept {
        if (r10_cost_enabled()) {
            return 13.6 + (bucket > 1 ? 1.0 : 0.0)
                        + 0.18 * (expected_experts(live, forks) - 8.0)
                        + 0.12 * (bucket - 1) + 0.70 * ((bucket - 1) / 8);
        }
        return 13.8 + 0.21 * (expected_experts(live, forks) - 8.0)
                    + 0.06 * (bucket - 1) + 1.25 * ((bucket - 1) / 8);
    }
    double draft_df2_ms = 2.5;
    int obs_draft = 0;
    double scale = 1.0;
    double relative[kMaxSpecTreeNodes + 1]{};

    double prefix_ms(int bucket, int live, int forks) const noexcept {
        const double local = relative[bucket];
        return prior_ms(bucket, live, forks) * (local ? 0.65 * local + 0.35 * scale : scale);
    }
    double verify_cost_ms(int bucket) const noexcept {
        return prefix_ms(bucket, bucket, 0);
    }
    // Keep the original whole-tile policy for sampled and fixed layouts.
    double legacy_ms(int bucket) const noexcept {
        constexpr double prior[] = {16.50, 20.50, 25.00, 28.25, 30.50, 36.50, 40.00, 46.00, 46.00};
        if (bucket > 32) return (46.0 + 0.9 * (bucket - 32)) * scale;
        return prior[bucket <= 1 ? 0 : (bucket + 3) / 4] * scale;
    }
    void observe_verify_ms(int bucket, double ms, int live, int forks) noexcept {
        if (bucket < 1 || bucket > kMaxSpecTreeNodes || live < 1 || live > bucket ||
            forks < 0 || forks >= live || !(ms > 0.1 && ms < 250.0)) return;
        const double ratio = std::clamp(ms / prior_ms(bucket, live, forks),
                                        0.7 * scale, 1.3 * scale);
        double& local = relative[bucket];
        if (!local) local = scale;
        local += 0.20 * (ratio - local);
        scale += 0.05 * (ratio - scale);
    }

    void observe_draft_ms(double ms) noexcept {
        if (ms > 0.02 && ms < 50.0) {
            draft_df2_ms = (obs_draft++ == 0) ? ms : (0.80 * draft_df2_ms + 0.20 * ms);
        }
    }
};

// ============================================================================
// Hybrid Multi-Branch Speculative Tree Planner
// ============================================================================

class TreePlanner {
public:
    // Require one matched block before skipping a full greedy draft.
    static constexpr int suffix_skip_threshold(int budget, int max_chain, float temperature) noexcept {
        const bool adaptive = budget > kDfBlockSize && max_chain >= kDfBlockSize - 1;
        return adaptive && temperature <= 0.0f ? kDfBlockSize : 6;
    }

    // Build target-only M=1 plan (`spec=0` or `max_new_tokens == 1`)
    static SpecTreePlan build_single_token(int32_t anchor_token, int32_t base_pos) noexcept {
        SpecTreePlan plan{};
        plan.num_nodes        = 1;
        plan.bucket_m         = 1;
        plan.max_depth        = 0;
        plan.primary_depth    = 0;
        plan.expected_tokens  = 1.0;
        plan.tokens[0]        = anchor_token;
        plan.positions[0]     = base_pos;
        plan.parent_row[0]    = -1;
        plan.depth[0]         = 0;
        plan.tree_anc_mask[0] = 1ULL;
        plan.active_row[0]    = 1u;
        plan.source[0]        = TokenSource::Target;
        plan.reach_prob[0]    = 1.0f;
        return plan;
    }

    // Append only to a linear proposal. A fresh target row is always needed,
    // including when the token came from a previous (possibly rejected) row.
    static bool extend_chain(SpecTreePlan& plan, int32_t token) noexcept {
        const int m = plan.num_nodes;
        if (m < 1 || m >= kMaxSpecTreeNodes || m != plan.max_depth + 1 ||
            static_cast<uint32_t>(token) >= kVocabSize) return false;
        plan.tokens[m] = token;
        plan.positions[m] = plan.positions[0] + m;
        plan.parent_row[m] = m - 1;
        plan.depth[m] = m;
        plan.tree_anc_mask[m] = prefix_mask64(m + 1);
        plan.active_row[m] = 1u;
        plan.source[m] = TokenSource::Suffix;
        plan.reach_prob[m] = plan.reach_prob[m - 1] * 0.96f;
        plan.expected_tokens += plan.reach_prob[m];
        plan.primary_depth = plan.max_depth = m;
        plan.bucket_m = next_graph_bucket(++plan.num_nodes);
        for (int i = plan.num_nodes; i < plan.bucket_m; ++i) {
            plan.positions[i] = plan.parent_row[i] = -1;
            plan.tree_anc_mask[i] = 1ULL << i;
        }
        return true;
    }

    static SpecTreePlan build_copy_chain(int32_t anchor, int32_t pos,
                                         const std::vector<int32_t>& tokens) noexcept {
        auto plan = build_single_token(anchor, pos);
        for (int32_t t : tokens)
            if (!extend_chain(plan, t)) return build_single_token(anchor, pos);
        return plan;
    }

    // Build optimal hybrid multi-branch speculative tree combining:
    //   - DFlash2 bilinear lattice (or 1D primary path + top-k candidates)
    //   - SuffixAutomaton direct multi-branch proposals
    //   - SuffixAutomaton `propose_after` lookahead tail grafting past DFlash2's horizon
    //   - Coupled Philox4x32 Gumbel-Max score alignment when `sampling.temperature > 0`
    //   - Predicted accepted tokens per millisecond for each prefix
    static SpecTreePlan build_hybrid_tree(
        int32_t anchor_token,
        int32_t base_pos,
        int32_t max_budget_m,
        int32_t remaining_gen_tokens,
        const SamplingParams& sampling,
        const DFlash2Lattice* df2,
        SuffixAutomaton* suffix,
        const AdaptiveBucketCosts& costs = AdaptiveBucketCosts{},
        bool has_neural_draft = true,
        float neural_alpha = 1.0f,
        float acceptance = -1.0f,
        int suffix_budget = 0
    ) noexcept {
        // If caller only needs 1 token or disabled speculation, run M=1 directly!
        if (max_budget_m <= 1 || remaining_gen_tokens <= 1) {
            return build_single_token(anchor_token, base_pos);
        }

        int budget = std::clamp<int>(max_budget_m, 2, kMaxSpecTreeNodes);
        const int max_depth_allowed = std::min<int>(kMaxSpecTreeNodes - 1, remaining_gen_tokens - 1);

        SpecTreePlan plan = build_single_token(anchor_token, base_pos);

        const bool full_block = df2 && df2->num_positions >= kDfBlockSize - 1 &&
                                budget >= kDfBlockSize && max_depth_allowed >= kDfBlockSize - 1;
        // Only calibrate full greedy joint-score lattices. The fixed-width
        // chain, sampled proposals and suffix-only paths retain their policy.
        const bool calibrated = full_block && budget > kDfBlockSize &&
                                df2->has_pairs && df2->pairs_include_unary &&
                                sampling.temperature <= 0.0f;
        const bool conditioned = calibrated && df2->policy != 0;
        // Fixed-capacity stack frontier (zero heap allocation!)
        struct FrontierCand {
            int         parent_node = 0;
            int32_t     token_id    = -1;
            int         depth       = 1;
            float       reach_prob  = 0.0f;
            TokenSource source      = TokenSource::DFlash;
            // Origin metadata for expanding children once popped into the tree:
            bool        spine = false;
            int8_t      df_pos      = -1; // 0..num_positions-1
            int8_t      df_k        = -1; // 0..top_k-1
            int8_t      sfx_br      = -1; // root or graft index
            int8_t      sfx_idx     = -1; // token index inside suffix_branches[sfx_br]
        };

        std::array<FrontierCand, 256> frontier{};
        int frontier_n = 0;

        auto push_frontier = [&](const FrontierCand& c) noexcept {
            if (c.token_id < 0 || c.depth > max_depth_allowed || (!c.spine && c.reach_prob < 0.002f)) return;
            // Deduplicate if `(parent_node, token_id)` is already in the frontier: keep max reach_prob
            // and prefer DFlash lattice metadata if present (or merge suffix continuation).
            for (int i = 0; i < frontier_n; ++i) {
                if (frontier[i].parent_node == c.parent_node && frontier[i].token_id == c.token_id) {
                    // Two predictors may agree now and diverge at the next position.
                    // Retain both continuations and count the hit only once.
                    auto& prev = frontier[i];
                    const float hi = std::max(prev.reach_prob, c.reach_prob);
                    const float lo = std::min(prev.reach_prob, c.reach_prob);
                    if (c.reach_prob > prev.reach_prob) prev.source = c.source;
                    if (c.df_pos >= 0) {
                        prev.spine |= c.spine;
                        prev.df_pos = c.df_pos;
                        prev.df_k = c.df_k;
                    }
                    if (c.sfx_br >= 0 && (prev.sfx_br < 0 || c.reach_prob > prev.reach_prob)) {
                        prev.sfx_br = c.sfx_br;
                        prev.sfx_idx = c.sfx_idx;
                    }
                    prev.reach_prob = std::min(0.99f, hi + 0.35f * lo);
                    return;
                }
            }
            if (frontier_n < static_cast<int>(frontier.size())) {
                frontier[frontier_n++] = c;
            } else {
                // Replace minimum entry if better
                int min_i = 0;
                for (int i = 1; i < frontier_n; ++i) {
                    if (frontier[i].reach_prob < frontier[min_i].reach_prob) min_i = i;
                }
                if (c.reach_prob > frontier[min_i].reach_prob) frontier[min_i] = c;
            }
        };

        // 1. Query O(1) Suffix Automaton branches (two root continuations plus one graft per neural node)
        std::array<SuffixBranchProposal, 2 + kMaxSpecTreeNodes> sfx_branches{};
        int n_sfx = 0;
        if (suffix != nullptr) {
            const bool df2_present = (df2 != nullptr && df2->num_positions > 0);
            int32_t df2_root_top0 = -1;
            if (df2_present) {
                if (df2->has_primary_path && df2->primary_ids[0] >= 0) {
                    df2_root_top0 = df2->primary_ids[0];
                } else if (df2->top_k > 0) {
                    float best_lp = -std::numeric_limits<float>::infinity();
                    for (int k = 0; k < std::min(df2->top_k, DFlash2Lattice::kMaxTopK); ++k) {
                        const float s = df2->score(0, 0, k);
                        if (df2->cand_id[0][k] >= 0 && s > best_lp) {
                            best_lp = s;
                            df2_root_top0 = df2->cand_id[0][k];
                        }
                    }
                }
            }

            // Suffix point-mass proposals have highest match rate at temp <= 0.4, and scaled down at high temp
            n_sfx = suffix->propose_branches(
                std::min(max_depth_allowed, SuffixBranchProposal::kMaxTokens), 2, sfx_branches.data());
            if (sampling.temperature > 0.0f) {
                const float temp_discount = 1.0f / (1.0f + 0.55f * sampling.temperature);
                for (int b = 0; b < n_sfx; ++b) {
                    sfx_branches[b].step_prob *= temp_discount;
                }
            }
            for (int b = 0; b < n_sfx; ++b) {
                if (sfx_branches[b].length <= 0) continue;
                float root_p = sfx_branches[b].step_prob;
                if (df2_present) {
                    const bool agrees_with_df2 = (sfx_branches[b].tokens[0] == df2_root_top0);
                    if (!agrees_with_df2) {
                        // Suppress noisy short trigram collisions (e.g. from 12K+ prompts) that disagree with
                        // the 0.4B DFlash2 neural drafter; only allow high-specificity Order-6/12 root forks!
                        if (b > 0 || sfx_branches[b].match_len < 6) continue;
                        root_p *= 0.45f;
                        sfx_branches[b].step_prob *= 0.85f;
                    }
                }
                FrontierCand fc{};
                fc.parent_node = 0;
                fc.token_id    = sfx_branches[b].tokens[0];
                fc.depth       = 1;
                fc.reach_prob  = root_p;
                fc.source      = TokenSource::Suffix;
                fc.sfx_br      = static_cast<int8_t>(b);
                fc.sfx_idx     = 0;
                push_frontier(fc);
            }
        }

        // Helper to expand DFlash2 candidates at lattice position `p` given parent tree node `parent_node`
        // and predecessor candidate index `k_prev` (0 at p == 0).
        const bool stochastic = std::isfinite(sampling.temperature) && sampling.temperature > 0.0f;
        const float inv_temp  = stochastic ? (1.0f / std::max(sampling.temperature, 1e-4f)) : 1.0f;

        // The selector normalizes over only the retained tokens. Preserve the head's
        // estimate of how much probability lies outside that shortlist.
        float shortlist_mass[DFlash2Lattice::kMaxPositions]{};
        auto expand_dflash2_children = [&](int parent_node, float parent_reach, int p, int k_prev, bool on_chain) noexcept {
            if (!df2 || p < 0 || p >= df2->num_positions) return;
            const int K = std::min(df2->top_k, DFlash2Lattice::kMaxTopK);
            if (K <= 0) return;

            // Fast path when only 1D primary_ids/primary_conf was provided without top-K lattice
            if (K == 1 && df2->has_primary_path) {
                FrontierCand fc{};
                fc.parent_node = parent_node;
                fc.token_id    = df2->primary_ids[p];
                fc.depth       = p + 1;
                fc.reach_prob  = parent_reach * std::clamp(df2->primary_conf[p], 0.01f, 0.99f);
                fc.source      = TokenSource::DFlash;
                fc.df_pos      = static_cast<int8_t>(p);
                fc.spine       = full_block && on_chain;
                fc.df_k        = 0;
                push_frontier(fc);
                return;
            }

            float raw_scores[DFlash2Lattice::kMaxTopK];
            float max_s = -std::numeric_limits<float>::infinity();
            int valid_cnt = 0;
            for (int k = 0; k < K; ++k) {
                const int32_t cid = df2->cand_id[p][k];
                if (cid < 0 || !std::isfinite(df2->cand_lp[p][k])) {
                    raw_scores[k] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const float s = df2->score(p, k_prev, k);
                if (s > max_s) max_s = s;
                raw_scores[k] = s;
                ++valid_cnt;
            }
            if (valid_cnt == 0 || !std::isfinite(max_s)) return;

            // Softmax conditional probabilities over DFlash2's top-K candidates
            float probs[DFlash2Lattice::kMaxTopK]{};
            float sum_e = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (std::isfinite(raw_scores[k])) {
                    probs[k] = std::exp(raw_scores[k] - max_s);
                    sum_e += probs[k];
                }
            }
            const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            for (int k = 0; k < K; ++k) probs[k] *= inv_sum;

            // When `temperature > 0`, couple DFlash2's candidate ranking with the EXACT Philox4x32
            // Gumbel noise `g_v(seed, base_pos + p, cand_id)` that the target model will use at depth `p`!
            int gumbel_winner = -1;
            int gumbel_runner = -1;
            if (stochastic) {
                const uint64_t draw_pos = static_cast<uint64_t>(base_pos + p);
                const int eff_topk = (sampling.top_k > 0 && sampling.top_k < K) ? sampling.top_k : K;
                float best_g = -std::numeric_limits<float>::infinity();
                float sec_g  = -std::numeric_limits<float>::infinity();
                float cum_p  = 0.0f;
                for (int k = 0; k < eff_topk; ++k) {
                    const int32_t cid = df2->cand_id[p][k];
                    if (cid < 0 || !std::isfinite(raw_scores[k])) continue;
                    if (k > 0 && sampling.min_p > 0.0f && probs[k] < sampling.min_p * probs[0]) continue;
                    if (k > 0 && sampling.top_p < 1.0f && cum_p >= sampling.top_p) break;
                    cum_p += probs[k];
                    const float gs = raw_scores[k] * inv_temp +
                                     0.90f * Philox4x32::gumbel_f32(sampling.seed, draw_pos, static_cast<uint32_t>(cid));
                    if (gs > best_g) {
                        sec_g = best_g; gumbel_runner = gumbel_winner;
                        best_g = gs;    gumbel_winner = k;
                    } else if (gs > sec_g) {
                        sec_g = gs;     gumbel_runner = k;
                    }
                }
            }

            // Give uncertain rows several alternatives. The shared frontier
            // allocates the same total node budget across all parents.
            int choices[DFlash2Lattice::kMaxTopK]{gumbel_winner, gumbel_runner};
            int count = 2;
            float mass = 1.0f;
            if (!stochastic) {
                if (shortlist_mass[p] == 0.0f) {
                    float total = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        if (df2->cand_id[p][k] >= 0 && std::isfinite(df2->cand_lp[p][k])) {
                            total += std::exp(df2->cand_lp[p][k]);
                        }
                    }
                    shortlist_mass[p] = std::clamp(total, 1.0e-5f, 1.0f);
                }
                mass = shortlist_mass[p];
                for (int k = 0; k < K; ++k) choices[k] = k;
                count = std::min(K, 8);
                std::partial_sort(choices, choices + count, choices + K, [&](int a, int b) {
                    return probs[a] != probs[b] ? probs[a] > probs[b] : a < b;
                });
            }
            for (int pass = 0; pass < count; ++pass) {
                const int k = choices[pass];
                if (k < 0) continue;
                const int32_t cid = df2->cand_id[p][k];
                if (cid < 0 || probs[k] <= 0.0f) continue;
                const bool is_primary = pass == 0;
                if (!is_primary) {
                    if (stochastic && (p > 4 || probs[k] < 0.16f)) continue;
                    // Keep only plausible early forks. A fork's continuation
                    // always reads its own predecessor column of the lattice.
                    if (conditioned && (pass > (p < 2 ? 3 : 1) || probs[k] < 0.04f)) break;
                    const float dom_cut = conditioned ? (p < 2 ? 0.91f : 0.84f) : calibrated ? ((p == 0) ? 0.975f : (p <= 2 ? 0.94f : 0.86f)) : 0.84f;
                    const float min_alt = calibrated ? ((p == 0) ? 0.010f : (p <= 2 ? 0.018f : 0.030f)) : 0.03f;
                    if (!stochastic && (p >= kDfBlockSize - 1 || probs[choices[0]] >= dom_cut || probs[k] < min_alt)) break;
                }
                float q = mass * probs[k];
                // Later rows condition on speculative predecessors. Account
                // for residual uncertainty beyond the top-k selector, scaled
                // online by observed vs predicted DFlash2 acceptance.
                if (calibrated) {
                    // Unary coverage is marginal over predecessors. A strong
                    // conditioned winner can have low marginal probability,
                    // especially late in a block with several viable paths.
                    if (p > 0) {
                        if (is_primary && on_chain && probs[k] >= 0.70f)
                            q = std::sqrt(mass) * probs[k];
                        q *= 0.94f;
                    }
                    // The first row is conditioned on a verified anchor.
                    // Calibrate its proposal score separately from rows
                    // conditioned on speculative tokens. These scores rank
                    // prefixes only and never affect target logits or costs.
                    const float anchor_gain = conditioned ? 1.24f : 1.60f;
                    const float continuation_gain = conditioned ? (df2->policy == 1 ? 1.14f : 0.98f) : 1.04f;
                    q = std::clamp(q * neural_alpha * (p == 0 ? anchor_gain : continuation_gain),
                                   0.0f, 0.985f);
                }
                if (stochastic) {
                    q = is_primary ? std::min(0.94f, 0.52f + 0.44f * probs[k])
                                   : std::min(0.45f, 0.20f + 0.34f * probs[k]);
                }
                FrontierCand fc{};
                fc.parent_node = parent_node;
                fc.token_id    = cid;
                fc.depth       = p + 1;
                fc.reach_prob  = parent_reach * q;
                fc.source      = TokenSource::DFlash;
                fc.df_pos      = static_cast<int8_t>(p);
                fc.spine       = full_block && is_primary && on_chain;
                fc.df_k        = static_cast<int8_t>(k);
                push_frontier(fc);
            }
        };

        if (df2 != nullptr && df2->num_positions > 0) {
            expand_dflash2_children(/*parent_node=*/0, /*parent_reach=*/1.0f, /*p=*/0, /*k_prev=*/0, true);
        }

        // Fixed-width chain mode keeps all seven proposals. Adaptive budgets
        // may spend a late, unlikely row on a much stronger early alternative.
        constexpr int two_horizons = 2 * (kDfBlockSize - 1);
        // Distinguish single-pass 16-width DFlash2 (15 positions, prunable!) from
        // two-block 14-position DFlash2 (forced 2-block join).
        const int horizon = full_block ? df2->num_positions : 0;
        static const bool r10_long_prune = [] {
            const char* v = std::getenv("SF_R10_LONG");
            return !(v && *v == '0');
        }();
        static const bool r10_neural_tree = [] {
            const char* v = std::getenv("SF_R10_NEURAL_TREE");
            return !(v && *v == '0');
        }();
        const bool allow_neural_tree = r10_neural_tree && conditioned;
        const bool single_long = r10_long_prune && horizon == kDfMaxBlockSize - 1 &&
                                 budget > kDfBlockSize && max_depth_allowed >= kDfBlockSize;
        const bool extended = !single_long && horizon >= two_horizons && budget > horizon &&
                              max_depth_allowed >= horizon;
        const bool pin_chain = full_block && (budget == kDfBlockSize || extended);

        // Early alternatives can exhaust all twelve slots before a weak
        // seventh proposal leaves the frontier. Reserve the spine only
        // for a history match, then score all its prefixes as usual.
        // A trigram can recur in prose even when the first proposal
        // is wrong. Do not displace early alternatives on weak slots.
        const bool reliable_slot = acceptance >= 0.60f;
        bool prefer_spine = pin_chain;
        if (calibrated && !extended && suffix && df2->has_primary_path &&
            suffix_budget > kDfBlockSize && max_depth_allowed >= kDfBlockSize + 3) {
            int32_t probe[4];
            int len = 0;
            bool unanimous = false;
            const int count = suffix->propose_after(df2->primary_ids, kDfBlockSize - 1, 4,
                                                     probe, &len, nullptr, &unanimous, true);
            prefer_spine = reliable_slot && count == 4 && (len >= 5 || unanimous);
        }

        // A dominant root with a high-confidence continuation can retain
        // its full spine. The cost model still chooses the terminal depth.
        if (conditioned && df2->has_primary_path && df2->primary_conf[0] >= 0.91f &&
            df2->primary_conf[1] >= 0.82f) prefer_spine = true;

        // 2. Best-first expansion up to the node budget
        while (plan.num_nodes < budget && frontier_n > 0) {
            int best_i = 0;
            for (int i = 1; i < frontier_n; ++i) {
                // Keep the conditioned chain ahead of divergent branches.
                if (prefer_spine && frontier[i].spine != frontier[best_i].spine) {
                    if (frontier[i].spine) best_i = i;
                    continue;
                }
                if (frontier[i].reach_prob > frontier[best_i].reach_prob ||
                    (frontier[i].reach_prob == frontier[best_i].reach_prob &&
                     frontier[i].depth < frontier[best_i].depth)) {
                    best_i = i;
                }
            }
            // Reserve rows above eight for a contiguous copy extension (or single-pass
            // 16-width neural spine continuation) first; only expand neural forks above 8
            // when conditioned multi-branch neural trees are enabled and no copy exists.
            if (calibrated && !extended && plan.num_nodes >= kDfBlockSize) {
                int cand = -1;
                for (int i = 0; i < frontier_n; ++i) {
                    const bool is_copy = frontier[i].parent_node == plan.num_nodes - 1 &&
                                         frontier[i].depth == plan.num_nodes && frontier[i].sfx_br >= 0;
                    const bool is_long_spine = single_long && frontier[i].spine &&
                                               frontier[i].df_pos >= kDfBlockSize - 1;
                    if ((is_copy || is_long_spine) &&
                        (cand < 0 || frontier[i].reach_prob > frontier[cand].reach_prob))
                        cand = i;
                }
                if (cand >= 0) best_i = cand;
                else if (!allow_neural_tree) break;
            }
            const FrontierCand pick = frontier[best_i];
            frontier[best_i] = frontier[--frontier_n];

            // Ensure reach_prob monotonicity (`reach_prob[child] <= reach_prob[parent]`)
            const int m = plan.num_nodes++;
            const int par = pick.parent_node;
            plan.tokens[m]        = pick.token_id;
            plan.positions[m]     = base_pos + pick.depth;
            plan.parent_row[m]    = par;
            plan.depth[m]         = pick.depth;
            plan.tree_anc_mask[m] = plan.tree_anc_mask[par] | (1ULL << static_cast<uint32_t>(m));
            plan.active_row[m]    = 1u;
            plan.source[m]        = pick.source;
            plan.reach_prob[m]    = std::min(pick.reach_prob, plan.reach_prob[par]);
            plan.max_depth        = std::max(plan.max_depth, pick.depth);

            if (pick.depth >= max_depth_allowed) continue;

            float suffix_reach = plan.reach_prob[m];

            // Expand children of node `m`
            if (pick.df_pos >= 0 && df2 != nullptr) {
                const int next_p = static_cast<int>(pick.df_pos) + 1;
                // The second lattice is conditional on the first block's
                // greedy path. A fork can still continue via suffix lookup.
                const bool block_boundary = next_p == (horizon == kDfMaxBlockSize - 1 ?
                                                       kDfMaxBlockSize - 1 : kDfBlockSize - 1);
                if (next_p < df2->num_positions && (!block_boundary || pick.spine)) {
                    expand_dflash2_children(m, plan.reach_prob[m], next_p, block_boundary ? 0 : pick.df_k, pick.spine);
                    // Discount a competing suffix only when a neural
                    // continuation is available on this path.
                    if (calibrated) suffix_reach *= 0.20f;
                }
                // Look up a continuation on each plausible path, including
                // forks and partial matches that begin inside a neural block.
                // A merged edge already carries the matching suffix.
                const bool boundary = block_boundary && pick.spine;
                const bool at_tail = calibrated && boundary && !extended;
                const int tail_budget = at_tail && plan.num_nodes == kDfBlockSize
                    ? std::clamp(suffix_budget, budget, kMaxSpecTreeNodes) : budget;
                if (suffix && (boundary || (pick.sfx_br < 0 && plan.reach_prob[m] >= 0.05f)) &&
                    plan.num_nodes < tail_budget) {
                    int32_t chain_extra[kMaxSpecTreeNodes];
                    int chain_len = 0;
                    int cur = m;
                    while (cur >= 0 && chain_len < kMaxSpecTreeNodes) {
                        chain_extra[chain_len++] = plan.tokens[cur];
                        cur = plan.parent_row[cur];
                    }
                    std::reverse(chain_extra, chain_extra + chain_len);
                    int32_t tail_toks[SuffixBranchProposal::kMaxTokens];
                    int match_len = 0;
                    float sfx_p = 0.0f;
                    const int max_tail = std::min<int>({
                        SuffixBranchProposal::kMaxTokens,
                        max_depth_allowed - pick.depth,
                        tail_budget - plan.num_nodes
                    });
                    // Note: suffix->hist_ contains tokens PRIOR to `anchor_token` (or up to `anchor_token`).
                    // Check whether `suffix->data()[suffix->size()-1] == anchor_token` so we never duplicate `anchor_token`!
                    const bool anchor_already_in_sfx =
                        (suffix->size() > 0 && suffix->data()[suffix->size() - 1] == anchor_token);
                    const int32_t* extra_ptr = anchor_already_in_sfx ? (chain_extra + 1) : chain_extra;
                    const size_t   extra_cnt = anchor_already_in_sfx
                                                   ? static_cast<size_t>(std::max(0, chain_len - 1))
                                                   : static_cast<size_t>(chain_len);
                    bool unique_short = false;
                    int n_tail = suffix->propose_after(extra_ptr, extra_cnt, max_tail, tail_toks,
                                                       &match_len, &sfx_p, &unique_short, at_tail);
                    if (match_len == 3) {
                        if (!at_tail || !unique_short || n_tail < 4) continue;
                        n_tail = std::min(n_tail, 12);
                        sfx_p = std::max(sfx_p, 0.84f);
                    }
                    const bool trusted = reliable_slot && at_tail && n_tail >= 4 && (unique_short || match_len >= 5);
                    if (trusted) {
                        // A matched tail supplies independent evidence for
                        // the prefix. Bound the posterior by recent acceptance
                        // and keep the probability monotone along the path.
                        const float floor = std::clamp(0.08f + 0.58f * acceptance, 0.08f, 0.58f);
                        for (int r = m; r > 0 && plan.reach_prob[r] < floor; r = plan.parent_row[r])
                            plan.reach_prob[r] = floor;
                        suffix_reach = plan.reach_prob[m];
                        budget = std::max(budget, plan.num_nodes + n_tail);
                    }
                    if (n_tail > 0 && (match_len >= 5 || (calibrated && unique_short))) {
                        if (calibrated && (unique_short || match_len >= 6))
                            suffix_reach = std::max(suffix_reach, 0.65f * plan.reach_prob[m]);
                        if (stochastic) sfx_p /= (1.0f + 0.55f * sampling.temperature);
                        if (n_sfx < static_cast<int>(sfx_branches.size())) {
                            SuffixBranchProposal& gb = sfx_branches[n_sfx];
                            gb = SuffixBranchProposal{};
                            gb.length = n_tail;
                            gb.match_len = match_len;
                            gb.step_prob = sfx_p;
                            std::memcpy(gb.tokens, tail_toks, static_cast<size_t>(n_tail) * sizeof(int32_t));
                            FrontierCand fc{};
                            fc.parent_node = m;
                            fc.token_id    = gb.tokens[0];
                            fc.depth       = pick.depth + 1;
                            fc.reach_prob  = suffix_reach * sfx_p;
                            fc.source      = TokenSource::Suffix;
                            fc.sfx_br      = static_cast<int8_t>(n_sfx);
                            fc.sfx_idx     = 0;
                            ++n_sfx;
                            push_frontier(fc);
                        }
                    }
                }
            }

            if (pick.sfx_br >= 0 && pick.sfx_br < n_sfx) {
                const auto& br = sfx_branches[pick.sfx_br];
                const int next_idx = static_cast<int>(pick.sfx_idx) + 1;
                if (next_idx < br.length) {
                    FrontierCand fc{};
                    fc.parent_node = m;
                    fc.token_id    = br.tokens[next_idx];
                    fc.depth       = pick.depth + 1;
                    fc.reach_prob  = suffix_reach * br.step_prob;
                    fc.source      = TokenSource::Suffix;
                    fc.sfx_br      = pick.sfx_br;
                    fc.sfx_idx     = static_cast<int8_t>(next_idx);
                    push_frontier(fc);
                }
            }
        }

        if (plan.num_nodes <= 1) {
            return build_single_token(anchor_token, base_pos);
        }

        // Compare expected output per millisecond for topological prefixes.
        // The original whole-bucket policy also counts off-chain nodes.
        double cum_ev[kMaxSpecTreeNodes + 1]{};
        int cum_forks[kMaxSpecTreeNodes + 1]{};
        int spine_tip = 0;
        for (int i = 0; i < plan.num_nodes; ++i) {
            cum_ev[i + 1] = cum_ev[i] + static_cast<double>(plan.reach_prob[i]);
            if (i != 0) {
                const bool on_spine = plan.parent_row[i] == spine_tip;
                if (on_spine) spine_tip = i;
                cum_forks[i + 1] = cum_forks[i] + (on_spine ? 0 : 1);
            }
        }

        const int blocks = (df2 && df2->num_positions == two_horizons) ? 2 : 1;
        const double draft_ms = has_neural_draft ? blocks * costs.draft_df2_ms : 0.01;
        int best_nodes  = plan.num_nodes;
        int best_bucket = next_graph_bucket(plan.num_nodes);
        double best_tps = -1.0;

        for (int n_take = 2; n_take <= plan.num_nodes; ++n_take) {
            const int b = next_graph_bucket(calibrated ? n_take : std::max(4, n_take));
            if (b > next_graph_bucket(budget)) break;
            if (!calibrated && n_take != plan.num_nodes && (b % 4 != 0 || n_take != b)) continue;
            if (pin_chain && b < kDfBlockSize) continue;
            if (extended && n_take < horizon + 1) continue;
            // Limit weak neural proposals, but never truncate copy-only
            // plans or the forced path of a second block.
            if (calibrated && !extended && acceptance >= 0.f && acceptance < 0.45f &&
                n_take > 6 && !pin_chain && cum_ev[6] < 3.5) continue;
            const double ev_toks = cum_ev[n_take];
            double v_cost = calibrated ? costs.prefix_ms(b, n_take, cum_forks[n_take])
                                       : costs.legacy_ms(b);
            // Never subsidize neural forks beyond 8 rows unless conditioned multi-branch
            // trees are enabled. Extra rows beyond 8 otherwise require a suffix continuation
            // or a single-pass width=16 neural spine continuation.
            if (calibrated && !extended && !allow_neural_tree && n_take > kDfBlockSize) {
                const bool ok_suffix = !cum_forks[n_take] && plan.source[n_take - 1] == TokenSource::Suffix;
                const bool ok_long_spine = single_long && plan.depth[n_take - 1] >= kDfBlockSize;
                if (!ok_suffix && !ok_long_spine) continue;
            }
            if (!calibrated && b > 8) {
                const double base8      = costs.legacy_ms(8);
                const double raw_delta  = std::max(0.0, v_cost - base8);
                const double per_node   = raw_delta / static_cast<double>(b - 8);
                const int    n_forks    = cum_forks[n_take];
                const int    n_spine_ex = std::max(0, (n_take - n_forks) - 8);
                const int    n_pad      = std::max(0, b - n_take);
                // Retain the original relative costs for chain extensions,
                // alternative branches and inactive rows in other modes.
                const double coh_w      = has_neural_draft ? 0.55 : 0.45;
                const double fork_w     = 1.15;
                v_cost = base8 + per_node * (coh_w * n_spine_ex + fork_w * n_forks + 0.20 * n_pad);
            }
            const double step_ms = draft_ms + v_cost;
            const double tps     = ev_toks / std::max(step_ms, 0.1);
            if (tps > best_tps) {
                best_tps    = tps;
                best_nodes  = n_take;
                best_bucket = b;
            }
        }

        plan.num_nodes       = best_nodes;
        plan.bucket_m        = best_bucket;
        plan.expected_tokens = cum_ev[best_nodes];

        // Recompute exact max_depth & primary_depth on pruned tree
        int max_d = 0;
        int prim_cur = 0;
        int prim_d   = 0;
        for (int m = 1; m < plan.num_nodes; ++m) {
            max_d = std::max(max_d, plan.depth[m]);
            if (plan.parent_row[m] == prim_cur) {
                prim_cur = m;
                prim_d   = plan.depth[m];
            }
        }
        plan.max_depth     = max_d;
        plan.primary_depth = prim_d;

        // Zero-isolate padded rows [num_nodes .. bucket_m - 1] for static CUDA-Graph safety (#14 contract:
        // d_pos[m] = -1, d_token_ids[m] = 0, d_active_row[m] = 0 so padded rows never mutate KV/GDN/PLE state!)
        for (int m = plan.num_nodes; m < plan.bucket_m; ++m) {
            plan.tokens[m]        = 0;
            plan.positions[m]     = -1;
            plan.parent_row[m]    = -1;
            plan.depth[m]         = 0;
            plan.tree_anc_mask[m] = (1ULL << static_cast<uint32_t>(m));
            plan.active_row[m]    = 0u;
            plan.source[m]        = TokenSource::Target;
            plan.reach_prob[m]    = 0.0f;
        }
        order_for_replay(plan);
        return plan;
    }

    // A leaf can reuse its parent's register state without updating it.
    // Visit those siblings before descending into a child that writes state.
    // Finish each subtree before restoring the checkpoint for the next fork.
    static void order_for_replay(SpecTreePlan& plan) noexcept {
        const int n = plan.num_nodes;
        if (plan.max_depth <= 1 || n == plan.max_depth + 1) return;

        bool internal[kMaxSpecTreeNodes]{};
        for (int i = 1; i < n; ++i) internal[plan.parent_row[i]] = true;
        const SpecTreePlan old = plan;
        int stack[kMaxSpecTreeNodes]{};
        int index[kMaxSpecTreeNodes]{};
        int sp = 1;
        int next = 0;
        while (sp) {
            const int i = stack[--sp];
            const int m = index[i] = next++;
            if (i != 0) {
                const int par = index[old.parent_row[i]];
                plan.parent_row[m] = par;
                plan.tree_anc_mask[m] = plan.tree_anc_mask[par] | (1ULL << m);
                plan.tokens[m] = old.tokens[i];
                plan.positions[m] = old.positions[i];
                plan.depth[m] = old.depth[i];
                plan.source[m] = old.source[i];
                plan.reach_prob[m] = old.reach_prob[i];
            }
            if (!internal[i]) continue;
            for (int pass = 1; pass >= 0; --pass) {
                for (int child = n - 1; child > i; --child) {
                    if (old.parent_row[child] == i && internal[child] == pass) stack[sp++] = child;
                }
            }
        }
    }

    // Exact Lossless Multi-Branch Tree Acceptance Walk!
    // Given `target_picks[0..plan.num_nodes-1]` sampled by the target model (either greedy argmax
    // at `temp <= 0` or Coupled Philox4x32 Gumbel-Max at `temp > 0`), walks from root `0` down the
    // unique matching child path, returning all accepted tokens + bonus token and their row indices!
    static TreeVerifyOutcome verify_tree_picks(
        const SpecTreePlan& plan,
        const int32_t* target_picks
    ) noexcept {
        TreeVerifyOutcome out{};
        if (!target_picks || plan.num_nodes <= 0) return out;

        int curr = 0;
        int k    = 0;
        while (k < kMaxSpecTreeNodes) {
            const int32_t picked = target_picks[curr];
            out.accepted_rows[k]   = curr;
            out.emitted_tokens[k]  = picked;
            // Notice: root's pick is checked against children below; if a child matches `picked`,
            // we credit that child's source (`DFlash` or `Suffix`) to `emitted_sources[k]` so
            // telemetry accurately counts which drafter proposed the accepted token!
            out.emitted_sources[k] = TokenSource::Target;

            int matched_child = -1;
            for (int c = curr + 1; c < plan.num_nodes; ++c) {
                if (plan.active_row[c] != 0u && plan.parent_row[c] == curr && plan.tokens[c] == picked) {
                    matched_child = c;
                    break;
                }
            }
            if (matched_child >= 0) {
                out.emitted_sources[k] = plan.source[matched_child];
                ++k;
                curr = matched_child;
            } else {
                ++k;
                break;
            }
        }
        out.num_accepted_tokens = k;
        return out;
    }
};

} // namespace sf
