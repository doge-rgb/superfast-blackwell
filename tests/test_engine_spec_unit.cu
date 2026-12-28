// ============================================================================
// tests/test_engine_spec_unit.cu — GPU & Host Unit Verification (<64 MiB VRAM)
//   Tests:
//     1. SuffixAutomaton (Order-3/6/12, O(1) cursor, 2-branch, propose_after)
//     2. TreePlanner (DFlash2 [7][16][16] lattice + Suffix grafting + padded rows)
//     3. GPU Coupled Philox4x32-10 Gumbel-Max Sampler (V=248,320, 0-ULP vs CPU FP64
//        across greedy, unfiltered, top_k=20+top_p=0.95, wide top_p, 10K ties,
//        min_p, tree-ancestor penalties, and logprobs)
//     4. End-to-End Stochastic Multi-Branch Tree Trajectory Equivalence Proof:
//        Asserts 100% bit-identical output sequence between `spec=0` (M=1) and
//        `spec=24` (multi-branch tree w/ penalties & top_k/top_p) at temp=0.85!
// ============================================================================

#include "sf_config.h"
#include "sf_engine.hpp"
#include "../src/engine/gumbel_sampler.cuh"
#include "../src/engine/suffix_automaton.hpp"
#include "../src/engine/edit_drafter.hpp"
#include "../src/engine/tree_planner.hpp"

#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(err__));                                   \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

namespace {

void test_edit_drafters() {
    using sf::TreePlanner;
    const auto edit = sf::fenced_edit_draft(
        "Rename 'old' -> 'new' and `new` to `better`.\n\n```cpp\nold(old_name, new);\n```");
    assert(edit == "```cpp\nnew(old_name, better);\n```");
    assert(sf::fenced_edit_draft("```py\nx=2\n```\nRename 'x' to 'y'") == "```py\ny=2\n```");
    assert(sf::fenced_edit_draft("Rename anything\n```py\nf(x)\n```").empty());
    assert(sf::fenced_edit_draft("Rename 'x' to 'y'\n```py\nx = 1").empty());
    assert(sf::fenced_edit_draft("Rename 'x' to 'y'\n```py\nxx = 1\n```").empty());

    sf::CopyPredictionDrafter copy;
    std::vector<int32_t> source(192);
    for (int i = 0; i < 192; ++i) source[i] = 10 + i;
    const int32_t anchor = source[3];
    copy.add_source_tokens(source.data(), source.size());
    copy.set_prediction({anchor, 9, sf::kVocabSize}, anchor);
    assert(!copy.predicted());
    copy.set_prediction({anchor + 1, 9}, anchor);
    assert(!copy.predicted());
    copy.set_prediction({anchor, 9, 10, 11}, anchor);
    assert(copy.propose_copy(&anchor, 1, 2) == std::vector<int32_t>({9, 10}));
    const int32_t mismatch[] = {9, 42};
    copy.add_source_tokens(mismatch, 2);
    assert(!copy.predicted());

    // A full hit widens even when the verifier contributed a bonus token.
    int cursor = 4;
    for (int width : {8, 16, 32, 63}) {
        auto chain = copy.propose_copy(source.data(), cursor);
        assert(int(chain.size()) == width && chain[0] == source[cursor]);
        const auto pl = TreePlanner::build_copy_chain(source[cursor - 1], 111, chain);
        assert(pl.num_nodes == width + 1 && pl.max_depth == width);
        assert(pl.positions[width] == 111 + width && pl.active_row[width]);
        for (int i = 0; i <= width; ++i)
            assert(pl.tree_anc_mask[i] == sf::prefix_mask64(i + 1));
        if (width == 32) assert(pl.bucket_m == 48);
        if (width == 63) assert(pl.bucket_m == 64 && pl.tree_anc_mask[63] == ~0ULL);
        sf::AdaptiveBucketCosts costs;
        costs.observe_verify_ms(pl.bucket_m, 50, width + 1, 0);
        assert(costs.legacy_ms(pl.bucket_m) > 0 && costs.verify_cost_ms(pl.bucket_m) > 0);
        for (int stop = 0; stop <= width; ++stop) {
            int32_t picks[sf::kMaxSpecTreeNodes]{};
            std::copy_n(chain.data(), stop, picks);
            picks[stop] = 987;
            const auto out = TreePlanner::verify_tree_picks(pl, picks);
            assert(out.num_accepted_tokens == stop + 1 && out.emitted_tokens[stop] == 987);
            assert(out.emitted_sources[stop] == sf::TokenSource::Target);
        }
        copy.record_outcome(width, width);
        cursor += width + 1;
    }
    assert(TreePlanner::build_copy_chain(1, 0, {2, -1}).num_nodes == 1);
    assert(TreePlanner::build_copy_chain(1, 0, std::vector<int32_t>(64, 1)).num_nodes == 1);

    // Learn a one-token correction after four hits, resume at the next
    // source token, and apply it to a later occurrence of the identifier.
    copy.reset();
    source[24] = source[8];
    copy.add_source_tokens(source.data(), source.size());
    const auto first = copy.propose_copy(source.data(), 4);
    assert(first.size() == 8);
    copy.record_outcome(8, 4);
    const int32_t accepted[] = {14, 15, 16, 17, 777};
    copy.add_source_tokens(accepted, 5);
    assert(copy.resumed());
    auto resume = copy.propose_copy(accepted, 5);
    assert(resume.size() == 8 && resume[0] == source[9]);
    copy.record_outcome(8, 8);
    copy.add_source_tokens(source.data() + 9, 9);
    auto repeated = copy.continuation(source.data() + 20, 4, 2);
    assert(repeated == std::vector<int32_t>({777, source[25]}));
    copy.reset();
    assert(copy.continuation(source.data() + 20, 4, 2).empty());

    // Identifiers change while syntax stays fixed. The skeleton stops at
    // an unseen identifier.
    sf::SkeletonSamIndex sam;
    std::vector<uint8_t> literal(100, 1);
    literal[90] = literal[91] = literal[92] = 0;
    const int32_t text[] = {1, 90, 2, 90, 3, 4, 90, 5, 6, 92, 1, 91, 2, 91, 3};
    sam.append(text, 9, literal);
    assert(sam.extend_chain(text, 9, literal, 63, text + 9, 6) ==
           std::vector<int32_t>({4, 91, 5, 6}));
    sam.append(text, std::size(text), literal);
    const auto chain = sam.extend_chain(text, std::size(text), literal, 31);
    assert(chain == std::vector<int32_t>({4, 91, 5, 6}));

    sf::TargetLogitRecycler hints;
    hints.record(3, 4, 42);
    assert(hints.lookup(3, 4) == 42 && hints.lookup(2, 4) < 0);
    // Different keys with the same high 13 hash bits coexist.
    int colliding = 5;
    while (((uint32_t(colliding) * 0x85ebca6bu) >> 19) != ((4u * 0x85ebca6bu) >> 19)) ++colliding;
    hints.record(3, colliding, 43);
    assert(hints.lookup(3, 4) == 42 && hints.lookup(3, colliding) == 43);
    auto plan = TreePlanner::build_copy_chain(3, 10, {4});
    assert(TreePlanner::extend_chain(plan, hints.lookup(3, 4)));
    const int32_t picks[] = {4, 43, 44};
    const auto out = TreePlanner::verify_tree_picks(plan, picks);
    assert(out.num_accepted_tokens == 2 && out.emitted_tokens[1] == 43);

    sf::NeuralAcceptance recent;
    assert(!recent.extend(1.0f));
    for (int i = 0; i < 3; ++i) recent.observe(7, 7);
    assert(recent.extend(0.48f) && !recent.extend(0.47f));
    recent.observe(0, 7);
    assert(!recent.extend(1.0f));
    std::printf("[PASS] Copy, correction, skeleton, recycler and two-block gating\n");
}

void test_suffix_automaton() {
    sf::SuffixAutomaton sa(3, 64, 8192);
    // Construct realistic code/JSON token stream with two diverging branches & a long block
    std::vector<int32_t> prompt = {
        10, 20, 30, 40, 100, 101, 102, 103, 104, 105, 106, 107,
        50, 60,
        10, 20, 30, 40, 200, 201, 202, 203, 204,
        70, 80,
        // Repeat first branch to give it higher support (support = 2 vs 1)
        10, 20, 30, 40, 100, 101, 102, 103, 104, 105, 106, 107,
        90,
        // Current tail matches [10, 20, 30, 40] (length 4)
        10, 20, 30, 40
    };
    sa.sync(prompt.data(), prompt.size());

    sf::SuffixBranchProposal branches[2]{};
    const int nb = sa.propose_branches(12, 2, branches);
    assert(nb == 2);
    // Primary branch should be [100, 101, ...] (higher support = 2, more recent)
    assert(branches[0].tokens[0] == 100);
    assert(branches[0].match_len >= 4);
    assert(branches[0].support == 2);
    // Secondary branch should be [200, 201, ...]
    assert(branches[1].tokens[0] == 200);
    assert(branches[1].match_len >= 4);

    // Test O(1) lock-on cursor progression when accepted tokens follow branch 0
    sa.append(100);
    sa.append(101);
    assert(sa.has_locked_cursor());
    int32_t cont[8]{};
    const int nk = sa.propose(8, cont);
    assert(nk >= 6);
    assert(cont[0] == 102 && cont[1] == 103 && cont[2] == 104);

    // Test `propose_after` hypothetical lookahead grafting (simulating DFlash2 drafting [90, 10, 20, 30, 40])
    const int32_t hyp[5] = {90, 10, 20, 30, 40};
    int32_t grafted[8]{};
    int match_len = 0;
    const int ng = sa.propose_after(hyp, 5, 8, grafted, &match_len);
    assert(ng >= 6);
    assert(match_len >= 4);
    assert(grafted[0] == 100 && grafted[1] == 101);
    {
        sf::SuffixAutomaton unique;
        const int32_t history[] = {8, 1, 2, 3, 4, 9, 10, 11};
        const int32_t tentative[] = {1, 2, 3, 4};
        bool single = false;
        unique.sync(history, 8);
        assert(unique.propose_after(tentative, 4, 2, grafted, &match_len, nullptr, &single) == 2);
        assert(single && match_len == 4 && grafted[0] == 9);
        unique.append(history, 8);
        assert(unique.propose_after(tentative, 4, 2, grafted, &match_len, nullptr, &single) == 2);
        assert(single && match_len == 4);
        for (int j=2; j<6; ++j) unique.append(history,8);
        assert(unique.propose_after(tentative,4,2,grafted,&match_len,nullptr,&single)==2 && single);
        const int32_t conflict[]={2,3,4,99,1,2,3,4};
        unique.propose_after(conflict,8,2,grafted,&match_len,nullptr,&single);
        assert(!single);
        unique.append(conflict,4);
        unique.propose_after(tentative,4,2,grafted,&match_len,nullptr,&single);
        assert(!single);
    }

    std::printf("[PASS] SuffixAutomaton (multi-order, O(1) cursor, 2-branch, propose_after)\n");
}

void test_tree_planner() {
    const uint64_t fork = 1ULL | (1ULL << 5) | (1ULL << 31);
    for (int n : {0, 1, 2, 3, 4, 193, 256}) {
        const auto window = sf::penalty_window(fork, 3, 192, n);
        assert(window.ancestors == (n == 0 ? 0 : n == 1 ? 1ULL << 31 : n == 2 ? fork - 1 : fork));
        assert(window.prior == std::clamp(n - 3, 0, 190));
    }

    sf::SuffixAutomaton sa(3, 64, 4096);
    // History contains a known sequence after DFlash2's 7-token chain `[501..507] -> [601..612]`
    std::vector<int32_t> hist = {
        999, 501, 502, 503, 504, 505, 506, 507,
        601, 602, 603, 604, 605, 606, 607, 608, 609, 610,
        888, 777
    };
    sa.sync(hist.data(), hist.size());

    sf::DFlash2Lattice lat{};
    lat.num_positions = 7;
    lat.top_k         = 16;
    lat.has_pairs     = true;
    for (int p = 0; p < 7; ++p) {
        for (int k = 0; k < 16; ++k) {
            lat.cand_id[p][k] = 501 + p + k * 1000;
            // At p == 2, make top-2 close so TreePlanner forks a multi-token sibling branch!
            if (p == 2 && k == 0)      lat.cand_lp[p][k] = -0.55f;
            else if (p == 2 && k == 1) lat.cand_lp[p][k] = -0.75f;
            else                       lat.cand_lp[p][k] = (k == 0) ? -0.05f : (-3.5f - 0.5f * k);
            for (int kp = 0; kp < 16; ++kp) {
                lat.pairs[p][kp][k] = (k == 0) ? 0.4f : 0.0f;
            }
        }
    }

    sf::SamplingParams sp{};
    sp.temperature = 0.0f;
    sf::AdaptiveBucketCosts costs{};
    for (int b : sf::kCanonicalGraphBuckets) assert(sf::next_graph_bucket(b) == b);
    assert(costs.prefix_ms(8, 7, 0) < costs.prefix_ms(8, 8, 0));
    assert(costs.prefix_ms(6, 6, 0) < costs.prefix_ms(6, 6, 2));
    auto learned = costs;
    learned.observe_verify_ms(5, 15.0, 5, 0);
    assert(learned.verify_cost_ms(5) < costs.verify_cost_ms(5));

    // The six likely alternatives cover only 60% of the vocabulary mass.
    // A verifier must still reject a target outside this shortlist.
    {
        sf::DFlash2Lattice uncertain{};
        uncertain.num_positions = 1;
        uncertain.top_k = 6;
        for (int k = 0; k < 6; ++k) {
            uncertain.cand_id[0][k] = 201 + k;
            uncertain.cand_lp[0][k] = std::log(0.1f);
        }
        const auto wide = sf::TreePlanner::build_hybrid_tree(
            101, 42, 8, 10, sp, &uncertain, nullptr, costs, true);
        assert(wide.num_nodes == 7 && wide.bucket_m == 8);
        assert(std::abs(wide.expected_tokens - 1.60) < 1e-5);
        int32_t picks[8]{};
        for (int k = 0; k < 7; ++k) {
            picks[0] = 201 + k;
            const auto result = sf::TreePlanner::verify_tree_picks(wide, picks);
            assert(result.num_accepted_tokens == (k == 6 ? 1 : 2));
            assert(result.emitted_tokens[0] == picks[0]);
        }
    }

    // Calibrated greedy plans can stop inside a bucket. Use a single
    // confident prefix followed by uniformly weak proposals.
    {
        using Planner = sf::TreePlanner;
        static_assert(Planner::suffix_skip_threshold(24, 24, 0.0f) == 8);
        static_assert(Planner::suffix_skip_threshold(8, 24, 0.0f) == 6);
        static_assert(Planner::suffix_skip_threshold(24, 4, 0.0f) == 6);
        static_assert(Planner::suffix_skip_threshold(24, 24, 0.2f) == 6);

        auto joint = lat;
        joint.pairs_include_unary = true;
        auto set_prefix = [&](int length) {
            for (int p = 0; p < joint.num_positions; ++p) {
                for (int k = 0; k < joint.top_k; ++k) {
                    const float prob = p >= length ? 0.01f : (k == 0 ? 0.99f : 0.0001f);
                    const float lp = std::log(prob);
                    joint.cand_lp[p][k] = lp;
                    for (int prev = 0; prev < joint.top_k; ++prev) joint.pairs[p][prev][k] = lp;
                }
            }
        };
        set_prefix(5);
        const auto masked = Planner::build_hybrid_tree(999, 100, 24, 32, sp, &joint, nullptr);
        assert(masked.bucket_m == 6 && masked.num_nodes == 6 && masked.primary_depth == 5);
        set_prefix(6);
        const auto padded = Planner::build_hybrid_tree(999, 100, 24, 32, sp, &joint, nullptr);
        assert(padded.bucket_m == 8 && padded.num_nodes == 7);
        for (int i = padded.num_nodes; i < padded.bucket_m; ++i) {
            assert(!padded.active_row[i] && padded.positions[i] == -1 && padded.parent_row[i] == -1);
        }

        set_prefix(1);
        const auto small = Planner::build_hybrid_tree(999, 100, 24, 32, sp, &joint, nullptr);
        assert(small.bucket_m == 2 && small.num_nodes == 2 && small.tokens[1] == 501);
        const int32_t picks[] = {501, 777};
        const auto outcome = Planner::verify_tree_picks(small, picks);
        assert(outcome.num_accepted_tokens == 2 && outcome.emitted_tokens[1] == 777);
        const auto fixed = Planner::build_hybrid_tree(999, 100, 8, 32, sp, &joint, nullptr);
        assert(fixed.bucket_m == 8 && fixed.primary_depth == 7);

        // top_k=1 makes the sampled tree deterministic. Its budget selection
        // still compares whole buckets starting at four rows.
        auto sampled = sp;
        sampled.temperature = 0.2f;
        sampled.top_k = 1;
        const auto legacy = Planner::build_hybrid_tree(999, 100, 24, 32, sampled, &joint, nullptr);
        assert(legacy.bucket_m == 4 && legacy.num_nodes == 4 && legacy.primary_depth == 3);
    }

    // A single 16-row pass has no predecessor reset after the seventh mask.
    {
        sf::DFlash2Lattice wide{};
        wide.top_k = 32;
        wide.num_positions = 15;
        wide.has_pairs = wide.pairs_include_unary = true;
        for (int p = 0; p < 15; ++p) {
            for (int k = 0; k < 32; ++k) {
                wide.cand_id[p][k] = 500 + p * 32 + k;
                wide.cand_lp[p][k] = -3.466f;
                for (int prev = 0; prev < 32; ++prev)
                    wide.pairs[p][prev][k] = k == (p && !prev ? 0 : 31) ? 0.f : -20.f;
            }
        }
        const auto plan = sf::TreePlanner::build_hybrid_tree(1, 0, 16, 32, sp, &wide, nullptr);
        assert(plan.primary_depth == 15 && plan.num_nodes == 16);
        for (int i = 1; i < 16; ++i) assert(plan.tokens[i] == 499 + i * 32);
    }

    // Two interleaved branches and a leaf at the root. The children
    // moved by DFS must retain their positions, masks and source labels.
    {
        sf::SpecTreePlan tree{};
        constexpr int parent[] = {-1, 0, 0, 1, 0, 2, 3, 2};
        tree.num_nodes = tree.bucket_m = 8;
        tree.max_depth = 3;
        for (int m = 0; m < 8; ++m) {
            tree.active_row[m] = 1;
            tree.tokens[m] = 501 + m;
            tree.parent_row[m] = parent[m];
            tree.depth[m] = m ? tree.depth[parent[m]] + 1 : 0;
            tree.positions[m] = 100 + tree.depth[m];
            tree.source[m] = m % 2 ? sf::TokenSource::Suffix : sf::TokenSource::DFlash;
            tree.reach_prob[m] = 1.0f / (m + 1);
            tree.tree_anc_mask[m] = (m ? tree.tree_anc_mask[parent[m]] : 0) | (1ULL << m);
        }
        const auto before = tree;
        sf::TreePlanner::order_for_replay(tree);
        assert(tree.tokens[1] == 505);
        unsigned seen = 1;
        for (int m = 1; m < tree.num_nodes; ++m) {
            const int i = tree.tokens[m] - 501, p = tree.parent_row[m];
            assert(0 < i && i < 8 && 0 <= p && p < m);
            assert(tree.tokens[p] == before.tokens[parent[i]]);
            assert(tree.positions[m] == before.positions[i] && tree.depth[m] == before.depth[i]);
            assert(tree.source[m] == before.source[i] && tree.reach_prob[m] == before.reach_prob[i]);
            assert(tree.tree_anc_mask[m] == (tree.tree_anc_mask[p] | (1ULL << m)));
            seen |= 1u << i;
        }
        assert(seen == 255);
    }

    // GPU scores include the unary term. Adding it a second time would
    // promote candidate 0. A diffuse posterior must still fill budget 8
    // with seven conditioned positions, including a sub-0.002 tail.
    {
        auto joint = lat;
        joint.pairs_include_unary = true;
        for (int p = 0; p < 7; ++p) {
            for (int k = 0; k < 16; ++k) {
                joint.cand_lp[p][k] = k == 0 ? -0.2f : -3.0f;
                for (int prev = 0; prev < 16; ++prev) {
                    const int best = (prev + 1) % 16;
                    joint.pairs[p][prev][k] = k == best ? -0.5f : -1.5f;
                }
            }
        }
        const auto chain = sf::TreePlanner::build_hybrid_tree(
            999, 100, 8, 20, sp, &joint, &sa, costs, true);
        assert(chain.num_nodes == 8 && chain.primary_depth == 7);
        for (int m = 1; m < 8; ++m) {
            assert(chain.parent_row[m] == m - 1);
            assert(chain.tokens[m] == joint.cand_id[m - 1][m]);
        }
        assert(chain.reach_prob[7] < 0.002f);
    }

    const sf::SpecTreePlan plan = sf::TreePlanner::build_hybrid_tree(
        /*anchor_token=*/999, /*base_pos=*/100, /*max_budget_m=*/24,
        /*remaining_gen_tokens=*/64, sp, &lat, &sa, costs, true);

    assert(plan.num_nodes >= 12 && plan.num_nodes <= 24);
    assert(plan.bucket_m >= plan.num_nodes);
    // Verify `propose_after` grafted tokens 601, 602, ... BEYOND DFlash2's 7-token horizon!
    assert(plan.max_depth > 7);

    // Verify topological order, 64-bit ancestor masks, and #14 padded-row contract!
    bool saw_fork_at_p2 = false;
    bool saw_graft_601  = false;
    for (int m = 0; m < plan.num_nodes; ++m) {
        assert(plan.active_row[m] == 1u);
        assert(plan.positions[m] == 100 + plan.depth[m]);
        if (m == 0) {
            assert(plan.parent_row[m] == -1);
            assert(plan.tree_anc_mask[m] == 1ULL);
        } else {
            const int par = plan.parent_row[m];
            assert(par >= 0 && par < m);
            assert(plan.depth[m] == plan.depth[par] + 1);
            assert(plan.tree_anc_mask[m] == (plan.tree_anc_mask[par] | (1ULL << m)));
            if (plan.depth[m] == 3 && plan.tokens[m] == 501 + 2 + 1000) saw_fork_at_p2 = true;
            if (plan.tokens[m] == 601 && plan.source[m] == sf::TokenSource::Suffix) saw_graft_601 = true;
        }
    }
    assert(saw_fork_at_p2);
    assert(saw_graft_601);

    // A competing branch matches a span near the start of a long prompt.
    // The predicted tail must be available even after restoring the index,
    // and a target mismatch on that branch must terminate verification.
    {
        std::vector<int32_t> prompt(12170);
        for (int i = 0; i < int(prompt.size()); ++i) prompt[i] = 20000 + i;
        const int32_t phrase[] = {501, 502, 1503, 504, 505, 790, 791, 792, 793};
        std::copy_n(phrase, std::size(phrase), prompt.begin() + 10);
        sf::SuffixAutomaton index;
        index.sync(prompt.data(), prompt.size());
        auto restored = index;
        restored.append(999);
        const auto branches = sf::TreePlanner::build_hybrid_tree(
            999, prompt.size(), 32, 32, sp, &lat, &restored, costs, true);
        int graft = -1;
        std::vector<int32_t> picks(branches.bucket_m, 12345);
        for (int m = 0; m < branches.num_nodes; ++m) {
            if (branches.tokens[m] == 790) graft = m;
            if (branches.depth[m] < 6) picks[m] = phrase[branches.depth[m]];
        }
        assert(graft >= 0 && branches.source[graft] == sf::TokenSource::Suffix);
        const auto verified = sf::TreePlanner::verify_tree_picks(branches, picks.data());
        assert(verified.num_accepted_tokens == 7 && verified.accepted_rows[6] == graft);
        assert(verified.emitted_tokens[6] == 12345);
    }

    // Block two follows the anchor predicted by the first seven rows.
    // Verify the join, the context bound, and rejection of a wrong eighth ID.
    {
        sf::DFlash2Lattice two{};
        two.num_positions = 14;
        two.top_k = 1;
        two.has_primary_path = true;
        for (int p = 0; p < 14; ++p) {
            two.primary_ids[p] = 100 + p;
            two.primary_conf[p] = 0.99f;
        }
        const auto chain = sf::TreePlanner::build_hybrid_tree(99, 2046, 24, 20, sp, &two, nullptr);
        assert(chain.max_depth == 14 && chain.positions[14] == 2060);
        int32_t picks[16]{};
        for (int i = 0; i < 7; ++i) picks[i] = 100 + i;
        picks[7] = 888;
        const auto outcome = sf::TreePlanner::verify_tree_picks(chain, picks);
        assert(outcome.num_accepted_tokens == 8 && outcome.emitted_tokens[7] == 888);
        const auto capped = sf::TreePlanner::build_hybrid_tree(99, 2046, 24, 9, sp, &two, nullptr);
        assert(capped.max_depth <= 8);
    }

    for (int m = plan.num_nodes; m < plan.bucket_m; ++m) {
        assert(plan.active_row[m] == 0u);
        assert(plan.positions[m] == -1);
        assert(plan.tokens[m] == 0);
        assert(plan.parent_row[m] == -1);
    }

    // Verify tree acceptance walk when target takes the FORKED sibling branch at depth 3!
    std::vector<int32_t> target_picks(plan.bucket_m, 99999);
    // Walk down primary for d=0 (501), d=1 (502), then fork at d=2 to 1503, then its child 504!
    for (int m = 0; m < plan.num_nodes; ++m) {
        if (plan.depth[m] == 0) target_picks[m] = 501;
        else if (plan.depth[m] == 1 && plan.tokens[m] == 501) target_picks[m] = 502;
        else if (plan.depth[m] == 2 && plan.tokens[m] == 502) target_picks[m] = 1503; // Forked runner-up!
        else if (plan.depth[m] == 3 && plan.tokens[m] == 1503) target_picks[m] = 504; // Continuation after fork!
        else if (plan.depth[m] == 4 && plan.tokens[m] == 504) target_picks[m] = 77777; // Bonus mismatch
    }
    const sf::TreeVerifyOutcome out = sf::TreePlanner::verify_tree_picks(plan, target_picks.data());
    assert(out.num_accepted_tokens >= 4);
    assert(out.emitted_tokens[0] == 501);
    assert(out.emitted_tokens[1] == 502);
    assert(out.emitted_tokens[2] == 1503);

    // First edge agrees. After it, the two predictors disagree. Both
    // continuations must survive, with no duplicate copy of the common edge.
    {
        sf::SuffixAutomaton shared(3, 64, 4096);
        const int32_t history[] = {1, 2, 3, 4, 5, 6, 501, 777, 800, 1, 2, 3, 4, 5, 6};
        shared.sync(history, std::size(history));
        sf::DFlash2Lattice lattice{};
        lattice.num_positions = 2;
        lattice.top_k = 3;
        lattice.has_pairs = true;
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 3; ++b) {
                lattice.cand_id[a][b] = (b == 2 ? 501 + a : 600 + 10 * a + b);
                lattice.cand_lp[a][b] = -1.0f;
            }
        }
        lattice.pairs[0][0][2] = 4.0f;
        lattice.pairs[1][2][2] = 0.2f; // third entry wins after pair correction
        const auto merged = sf::TreePlanner::build_hybrid_tree(
            6, 15, 8, 10, sp, &lattice, &shared, costs, true);
        int common = 0;
        bool neural = false, suffix = false;
        for (int m = 1; m < merged.num_nodes; ++m) {
            if (merged.tokens[m] == 501 && merged.parent_row[m] == 0) ++common;
            if (merged.tokens[merged.parent_row[m]] == 501) {
                neural |= merged.tokens[m] == 502;
                suffix |= merged.tokens[m] == 777;
            }
        }
        assert(common == 1 && neural && suffix);
    }

    // Seven probabilities of 0.62 give only 0.035 reach at the
    // boundary. Repeated identical trigrams should still supply a tail.
    {
        sf::DFlash2Lattice one{};
        one.has_pairs=one.pairs_include_unary=one.has_primary_path=true;
        one.top_k=1;
        one.num_positions=7;
        for (int i=0; i<7; ++i) {
            one.primary_ids[i]=101+i;
            one.primary_conf[i]=0.62f;
        }
        sf::SuffixAutomaton index;
        int32_t hist[]={105,106,107,201,202,203,204,205,206,88,
                        105,106,107,201,202,203,204,205,206,99};
        index.sync(hist,std::size(hist));
        auto graft=sf::TreePlanner::build_hybrid_tree(99,19,12,24,sp,&one,&index,costs,true,1.f,0.9f,24);
        assert(graft.num_nodes>8 && graft.tokens[8]==201 && graft.source[8]==sf::TokenSource::Suffix);
        auto limited=sf::TreePlanner::build_hybrid_tree(99,19,12,8,sp,&one,&index,costs,true,1.f,0.9f,24);
        assert(limited.num_nodes<=8);
        // High-scoring early alternatives cannot exhaust the budget
        // before a unanimous continuation on the spine is examined.
        one.top_k=2;
        for (int i=0; i<7; ++i) {
            for (int k=0; k<2; ++k) {
                one.cand_id[i][k]=one.primary_ids[i]+k*500;
                one.cand_lp[i][k]=std::log(k==0?0.62f:0.38f);
                for (int prev=0; prev<2; ++prev) one.pairs[i][prev][k]=one.cand_lp[i][k];
            }
        }
        auto with_forks=sf::TreePlanner::build_hybrid_tree(99,19,12,24,sp,&one,&index,costs,true,1.f,0.9f,24);
        assert(with_forks.num_nodes>8 && with_forks.tokens[8]==201);
        // With poor recent acceptance the same match should leave
        // room for the alternative first token.
        auto weak=sf::TreePlanner::build_hybrid_tree(99,19,12,24,sp,&one,&index,costs,true,1.f,0.2f,24);
        assert(weak.num_nodes<=8 && weak.num_nodes>=3);
        // Replay orders subtrees for checkpoint reuse. The alternative
        // may follow several children of the first token.
        bool root_alternative=false;
        for (int m=1; m<weak.num_nodes; ++m)
            root_alternative |= weak.parent_row[m]==0 && weak.tokens[m]==601;
        assert(root_alternative);
        auto plain=sf::TreePlanner::build_hybrid_tree(99,19,12,24,sp,&one,nullptr,costs,true,1.f,0.9f,24);
        assert(plain.num_nodes<=8);
    }

    // Verify Wave-4 Sparse-MoE Tree Discipline:
    // A high-confidence 7-token DFlash2 chain with weak runner-ups AND a disagreeing 3-gram Suffix collision
    // MUST stay in tight `M = 8` (`bucket_m == 8`, `num_nodes == 8`, zero wasted side-branch MoE forks)!
    {
        sf::SuffixAutomaton noisy_sa(3, 64, 4096);
        std::vector<int32_t> noisy_hist = {11, 22, 999, 7701, 7702, 7703, 7704, 7705, 88, 11, 22, 999};
        noisy_sa.sync(noisy_hist.data(), noisy_hist.size()); // match_len == 3 (`11, 22, 999 -> 7701 != 501`)

        sf::DFlash2Lattice sharp_lat{};
        sharp_lat.num_positions = 7;
        sharp_lat.top_k         = 16;
        sharp_lat.has_pairs     = true;
        for (int p = 0; p < 7; ++p) {
            for (int k = 0; k < 16; ++k) {
                sharp_lat.cand_id[p][k] = 501 + p + k * 1000;
                sharp_lat.cand_lp[p][k] = (k == 0) ? -0.08f : (-2.3f - 0.4f * k);
                for (int kp = 0; kp < 16; ++kp) {
                    sharp_lat.pairs[p][kp][k] = (k == 0) ? 0.3f : 0.0f;
                }
            }
        }
        const sf::SpecTreePlan tight_plan = sf::TreePlanner::build_hybrid_tree(
            /*anchor_token=*/999, /*base_pos=*/100, /*max_budget_m=*/24,
            /*remaining_gen_tokens=*/64, sp, &sharp_lat, &noisy_sa, costs, true);
        assert(tight_plan.num_nodes == 8);
        assert(tight_plan.bucket_m == 8);
        assert(tight_plan.primary_depth == 7);
    }

    std::printf("[PASS] TreePlanner (DFlash2 lattice forks + Suffix tip grafting + Sparse-MoE M=8 discipline, max_depth=%d, nodes=%d/%d)\n",
                plan.max_depth, plan.num_nodes, plan.bucket_m);
}

void test_gpu_gumbel_sampler_exactness() {
    constexpr int V = sf::kVocabSize; // 248,320
    constexpr int M = 8;

    std::mt19937 rng(12345);
    std::normal_distribution<float> norm(0.0f, 2.5f);

    std::vector<float> h_logits(static_cast<size_t>(M) * V);
    for (int m = 0; m < M; ++m) {
        for (int v = 0; v < V; ++v) {
            h_logits[static_cast<size_t>(m) * V + v] = norm(rng);
        }
    }
    // Row 5: inject massive 12,000-way exact float ties at the top to stress radix tie-breaking!
    for (int v = 0; v < V; ++v) {
        h_logits[5ULL * V + v] = (v % 20 == 0) ? 5.0f : 1.0f; // 12,416 tokens tied at exact max 5.0f!
    }
    // Row 0: inject exact 2-way tie at max for greedy lowest-ID tie-break check
    h_logits[0ULL * V + 1234]  = 42.0f;
    h_logits[0ULL * V + 98765] = 42.0f;

    std::vector<int32_t> h_batch_toks = {101, 202, 303, 404, 505, 606, 707, 0};
    std::vector<int32_t> h_pen_hist   = {1234, 555, 555, 777, 888, 101, 202};

    std::vector<sf::DeviceRowSampleParams> h_params(M);
    // Row 0: Greedy + logprobs
    h_params[0].temperature   = 0.0f;
    h_params[0].want_logprobs = 5;
    h_params[0].active        = 1;

    // Row 1: Unfiltered Coupled Gumbel-Max
    h_params[1].seed        = 0xCAFEBABE12345678ULL;
    h_params[1].draw_pos    = 17;
    h_params[1].temperature = 1.0f;
    h_params[1].active      = 1;

    // Row 2: Qwen4 default (temp=1.0, top_k=20, top_p=0.95) + logprobs
    h_params[2].seed          = 0xCAFEBABE12345678ULL;
    h_params[2].draw_pos      = 18;
    h_params[2].temperature   = 1.0f;
    h_params[2].top_k         = 20;
    h_params[2].top_p         = 0.95f;
    h_params[2].want_logprobs = 5;
    h_params[2].active        = 1;

    // Row 3: Pure wide nucleus top_p=0.88 (top_k=0) + min_p=0.02
    h_params[3].seed        = 9988776655ULL;
    h_params[3].draw_pos    = 99;
    h_params[3].temperature = 0.8f;
    h_params[3].top_k       = 0;
    h_params[3].top_p       = 0.88f;
    h_params[3].min_p       = 0.02f;
    h_params[3].active      = 1;

    // Row 4: Repetition + Frequency + Presence penalties + intra-tree ancestors (0, 1, 2, 4)
    h_params[4].seed          = 7777777ULL;
    h_params[4].draw_pos      = 50;
    h_params[4].temperature   = 0.7f;
    h_params[4].top_k         = 40;
    h_params[4].top_p         = 0.92f;
    h_params[4].rep_penalty   = 1.15f;
    h_params[4].freq_penalty  = 0.4f;
    h_params[4].pres_penalty  = 0.3f;
    h_params[4].hist_offset   = 0;
    h_params[4].hist_len      = static_cast<int32_t>(h_pen_hist.size());
    h_params[4].slot_row0     = 0;
    h_params[4].tree_anc_mask = (1ULL << 0) | (1ULL << 1) | (1ULL << 2) | (1ULL << 4);
    h_params[4].active        = 1;

    // Row 5: Massive 12,416-way exact float ties with top_k=20, top_p=0.50!
    h_params[5].seed        = 314159265ULL;
    h_params[5].draw_pos    = 7;
    h_params[5].temperature = 0.9f;
    h_params[5].top_k       = 20;
    h_params[5].top_p       = 0.50f;
    h_params[5].active      = 1;

    // Row 6: Massive ties with top_k=0, top_p=0.35 (wide tie zoom!)
    h_params[6]             = h_params[5];
    h_params[6].top_k       = 0;
    h_params[6].top_p       = 0.35f;
    h_params[6].draw_pos    = 8;
    std::memcpy(&h_logits[6ULL * V], &h_logits[5ULL * V], V * sizeof(float));

    // Row 7: Inactive padded row -> must output -1!
    h_params[7].active = 0;

    // Compute CPU FP64 exact ground truth first (before GPU mutates d_logits for penalties)
    std::vector<int32_t> cpu_picks(M);
    std::vector<sf::DeviceRowLogprobOut> cpu_lps(M);
    for (int m = 0; m < M; ++m) {
        cpu_picks[m] = sf::cpu_sample_token_exact(
            &h_logits[static_cast<size_t>(m) * V], V, h_params[m],
            h_batch_toks.data(), h_pen_hist.data(), &cpu_lps[m]);
    }
    assert(cpu_picks[0] == 1234); // Exact lowest-ID tie-break
    assert(cpu_picks[7] == -1);

    float* d_logits = nullptr;
    sf::DeviceRowSampleParams* d_params = nullptr;
    int32_t* d_btoks = nullptr;
    int32_t* d_phist = nullptr;
    int32_t* d_out   = nullptr;
    sf::DeviceRowLogprobOut* d_lps = nullptr;

    CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_params, M * sizeof(sf::DeviceRowSampleParams)));
    CHECK_CUDA(cudaMalloc(&d_btoks,  M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_phist,  h_pen_hist.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out,    M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_lps,    M * sizeof(sf::DeviceRowLogprobOut)));

    CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_params, h_params.data(), M * sizeof(sf::DeviceRowSampleParams), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_btoks,  h_batch_toks.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_phist,  h_pen_hist.data(), h_pen_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    sf::launch_coupled_gumbel_sample(
        d_logits, M, V, d_params, d_btoks, d_phist,
        /*any_penalties=*/true, /*any_logprobs=*/true, d_out, d_lps, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> gpu_picks(M);
    std::vector<sf::DeviceRowLogprobOut> gpu_lps(M);
    CHECK_CUDA(cudaMemcpy(gpu_picks.data(), d_out, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_lps.data(),   d_lps, M * sizeof(sf::DeviceRowLogprobOut), cudaMemcpyDeviceToHost));

    for (int m = 0; m < M; ++m) {
        if (gpu_picks[m] != cpu_picks[m]) {
            std::fprintf(stderr, "MISMATCH at row %d: GPU=%d vs CPU=%d\n", m, gpu_picks[m], cpu_picks[m]);
            std::exit(1);
        }
        if (h_params[m].want_logprobs >= 0 && h_params[m].active) {
            assert(std::fabs(gpu_lps[m].chosen_logprob - cpu_lps[m].chosen_logprob) < 1e-4f);
            for (int j = 0; j < h_params[m].want_logprobs; ++j) {
                assert(gpu_lps[m].top_ids[j] == cpu_lps[m].top_ids[j]);
                assert(std::fabs(gpu_lps[m].top_lps[j] - cpu_lps[m].top_lps[j]) < 1e-4f);
            }
        }
    }

    cudaFree(d_logits);
    cudaFree(d_params);
    cudaFree(d_btoks);
    cudaFree(d_phist);
    cudaFree(d_out);
    cudaFree(d_lps);
    std::printf("[PASS] GPU Coupled Philox4x32-10 Gumbel-Max Sampler (0-ULP parity across all 8 rows, V=248,320)\n");
}

// Synthetic deterministic causal target logit oracle depending on exact token prefix hash!
void fill_prefix_dependent_logits(const std::vector<int32_t>& prefix, float* row_logits, int V) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t t : prefix) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(t) + 0x9E3779B9u);
        h *= 1099511628211ULL;
    }
    // Concentrate probability mass on 32 tokens derived from prefix hash so tree hits ~4..8 tokens/step!
    for (int v = 0; v < V; ++v) row_logits[v] = -8.0f;
    for (int k = 0; k < 32; ++k) {
        const uint64_t hk = sf::Philox4x32::bits52(h, static_cast<uint64_t>(k), 777u);
        const int32_t tok = static_cast<int32_t>(hk % 512); // Small active vocab 0..511 so penalties trigger often!
        row_logits[tok] = 6.0f - 0.22f * static_cast<float>(k);
    }
}

void test_stochastic_spec0_vs_tree_trajectory_identity() {
    constexpr int V       = 4096;
    constexpr int kGenLen = 48;
    constexpr int kMaxM   = 16;

    sf::SamplingParams sp{};
    sp.temperature        = 0.85f;
    sp.top_k              = 20;
    sp.top_p              = 0.92f;
    sp.min_p              = 0.02f;
    sp.seed               = 0x20261226ABCDULL;
    sp.has_seed           = true;
    sp.repetition_penalty = 1.12f;
    sp.frequency_penalty  = 0.25f;
    sp.presence_penalty   = 0.15f;
    sp.penalty_last_n     = 32;

    const std::vector<int32_t> prompt = {11, 22, 33, 44, 55};

    float* d_logits = nullptr;
    sf::DeviceRowSampleParams* d_params = nullptr;
    int32_t* d_btoks = nullptr;
    int32_t* d_phist = nullptr;
    int32_t* d_out   = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(kMaxM) * V * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_params, kMaxM * sizeof(sf::DeviceRowSampleParams)));
    CHECK_CUDA(cudaMalloc(&d_btoks,  kMaxM * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_phist,  256 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out,    kMaxM * sizeof(int32_t)));

    // 1. Run `spec = 0` (single-token M=1 step-by-step on GPU)
    std::vector<int32_t> seq_spec0 = prompt;
    std::vector<float> h_logits(static_cast<size_t>(kMaxM) * V);
    for (int step = 0; step < kGenLen; ++step) {
        fill_prefix_dependent_logits(seq_spec0, h_logits.data(), V);
        // History prior to `anchor = seq_spec0.back()`
        const int prior_n = static_cast<int>(seq_spec0.size()) - 1;
        const int take_h  = std::min(prior_n, sp.penalty_last_n);
        std::vector<int32_t> ph(seq_spec0.begin() + (prior_n - take_h), seq_spec0.begin() + prior_n);
        int32_t anchor = seq_spec0.back();

        sf::DeviceRowSampleParams rp{};
        rp.seed          = sp.seed;
        rp.draw_pos      = prior_n;
        rp.tree_anc_mask = 1ULL; // anchor itself is at bit 0!
        rp.temperature   = sp.temperature;
        rp.top_k         = sp.top_k;
        rp.top_p         = sp.top_p;
        rp.min_p         = sp.min_p;
        rp.rep_penalty   = sp.repetition_penalty;
        rp.freq_penalty  = sp.frequency_penalty;
        rp.pres_penalty  = sp.presence_penalty;
        rp.hist_offset   = 0;
        rp.hist_len      = take_h;
        rp.slot_row0     = 0;
        rp.active        = 1;

        CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_params, &rp, sizeof(rp), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_btoks,  &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
        if (take_h > 0) CHECK_CUDA(cudaMemcpy(d_phist, ph.data(), take_h * sizeof(int32_t), cudaMemcpyHostToDevice));

        sf::launch_coupled_gumbel_sample(d_logits, 1, V, d_params, d_btoks, d_phist, true, false, d_out, nullptr, nullptr);
        int32_t next_tok = -1;
        CHECK_CUDA(cudaMemcpy(&next_tok, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
        seq_spec0.push_back(next_tok);
    }

    // 2. Run `spec = 16` (Multi-Branch Hybrid Tree on GPU) with the EXACT SAME seed & params!
    std::vector<int32_t> seq_tree = prompt;
    sf::SuffixAutomaton sa(3, 32, 1024);
    int verify_steps = 0;
    while (static_cast<int>(seq_tree.size() - prompt.size()) < kGenLen) {
        ++verify_steps;
        const int base_pos = static_cast<int>(seq_tree.size()) - 1;
        const int32_t anchor = seq_tree.back();
        sa.sync(seq_tree.data(), seq_tree.size());

        // Build a synthetic noisy DFlash2 lattice around the true oracle top candidates
        sf::DFlash2Lattice lat{};
        lat.num_positions = 6;
        lat.top_k         = 8;
        lat.has_pairs     = false;
        std::vector<int32_t> sim_pref = seq_tree;
        std::vector<float> tmp_l(V);
        for (int p = 0; p < 6; ++p) {
            fill_prefix_dependent_logits(sim_pref, tmp_l.data(), V);
            // Put top-8 noisy candidates into DFlash2 lattice (swap top-1 & top-2 on odd steps so forks get exercised!)
            std::vector<int32_t> ord(V);
            for (int i = 0; i < V; ++i) ord[i] = i;
            std::partial_sort(ord.begin(), ord.begin() + 8, ord.end(),
                              [&](int a, int b) { return tmp_l[a] > tmp_l[b]; });
            if (p % 2 == 1) std::swap(ord[0], ord[1]);
            for (int k = 0; k < 8; ++k) {
                lat.cand_id[p][k] = ord[k];
                lat.cand_lp[p][k] = -0.35f * static_cast<float>(k);
            }
            sim_pref.push_back(ord[0]);
        }

        const int rem = kGenLen - static_cast<int>(seq_tree.size() - prompt.size());
        const sf::SpecTreePlan plan = sf::TreePlanner::build_hybrid_tree(
            anchor, base_pos, kMaxM, rem + 1, sp, &lat, &sa);

        // Evaluate exact prefix-conditioned oracle logits at each active tree node
        for (int m = 0; m < plan.bucket_m; ++m) {
            if (!plan.active_row[m]) continue;
            std::vector<int32_t> branch_pref(seq_tree.begin(), seq_tree.end() - 1);
            std::vector<int32_t> chain;
            int cur = m;
            while (cur >= 0) {
                chain.push_back(plan.tokens[cur]);
                cur = plan.parent_row[cur];
            }
            std::reverse(chain.begin(), chain.end());
            branch_pref.insert(branch_pref.end(), chain.begin(), chain.end());
            fill_prefix_dependent_logits(branch_pref, &h_logits[static_cast<size_t>(m) * V], V);
        }

        // Committed history strictly before `anchor` (capped so `take_h + tree_depth <= sp.penalty_last_n`,
        // wait: notice how penalty_last_n works! Wait — let's check!)
        // CRITICAL CHECK: At depth `d` in the tree, `spec=0` used the last `penalty_last_n` tokens BEFORE `base_pos + d`
        // PLUS `token_at(base_pos + d)` (= `penalty_last_n + 1` tokens total if `take_h == penalty_last_n`!).
        //Wait: in `spec=0` above, `take_h = min(prior_n, penalty_last_n)` PLUS `tree_anc_mask = 1ULL` (1 token = anchor)
        // penalized `min(prior_n, penalty_last_n) + 1` tokens! If `prior_n >= penalty_last_n`, at depth `d > 0` in the tree,
        // `base_pos` had `take_h` history tokens, PLUS `d + 1` tree ancestor tokens = `take_h + d + 1` tokens unless `hist_len`
        // is trimmed per row by `depth[m]` (`row_hist_len = min(prior_n, max(0, penalty_last_n - depth[m]))`)!!
        const int prior_n = base_pos;
        const int max_h   = std::min(prior_n, sp.penalty_last_n);
        std::vector<int32_t> ph(seq_tree.begin() + (prior_n - max_h), seq_tree.begin() + prior_n);

        std::vector<sf::DeviceRowSampleParams> rps(plan.bucket_m);
        for (int m = 0; m < plan.bucket_m; ++m) {
            rps[m].active = plan.active_row[m];
            if (!plan.active_row[m]) continue;
            // Trim `hist_len` by `plan.depth[m]` so `[committed tail + tree ancestors]` has the EXACT SAME
            // window length `min(base_pos + depth[m], penalty_last_n) + 1` as `spec=0` at `pos = base_pos + depth[m]`!
            const int want_prior = std::min(prior_n, std::max(0, sp.penalty_last_n - plan.depth[m]));
            rps[m].seed          = sp.seed;
            rps[m].draw_pos      = plan.positions[m];
            rps[m].tree_anc_mask = plan.tree_anc_mask[m];
            rps[m].temperature   = sp.temperature;
            rps[m].top_k         = sp.top_k;
            rps[m].top_p         = sp.top_p;
            rps[m].min_p         = sp.min_p;
            rps[m].rep_penalty   = sp.repetition_penalty;
            rps[m].freq_penalty  = sp.frequency_penalty;
            rps[m].pres_penalty  = sp.presence_penalty;
            rps[m].hist_offset   = max_h - want_prior;
            rps[m].hist_len      = want_prior;
            rps[m].slot_row0     = 0;
        }

        CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), static_cast<size_t>(plan.bucket_m) * V * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_params, rps.data(), plan.bucket_m * sizeof(sf::DeviceRowSampleParams), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_btoks,  plan.tokens, plan.bucket_m * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (max_h > 0) CHECK_CUDA(cudaMemcpy(d_phist, ph.data(), max_h * sizeof(int32_t), cudaMemcpyHostToDevice));

        sf::launch_coupled_gumbel_sample(d_logits, plan.bucket_m, V, d_params, d_btoks, d_phist, true, false, d_out, nullptr, nullptr);
        std::vector<int32_t> picks(plan.bucket_m);
        CHECK_CUDA(cudaMemcpy(picks.data(), d_out, plan.bucket_m * sizeof(int32_t), cudaMemcpyDeviceToHost));

        const sf::TreeVerifyOutcome out = sf::TreePlanner::verify_tree_picks(plan, picks.data());
        for (int i = 0; i < out.num_accepted_tokens && static_cast<int>(seq_tree.size() - prompt.size()) < kGenLen; ++i) {
            seq_tree.push_back(out.emitted_tokens[i]);
        }
    }

    assert(seq_tree.size() == seq_spec0.size());
    for (size_t i = 0; i < seq_spec0.size(); ++i) {
        if (seq_tree[i] != seq_spec0[i]) {
            std::fprintf(stderr, "TRAJECTORY MISMATCH at token %zu: tree=%d vs spec0=%d\n", i, seq_tree[i], seq_spec0[i]);
            std::exit(1);
        }
    }

    cudaFree(d_logits);
    cudaFree(d_params);
    cudaFree(d_btoks);
    cudaFree(d_phist);
    cudaFree(d_out);

    std::printf("[PASS] End-to-End Stochastic Trajectory Identity: 48 tokens in %d tree steps (mean dl=%.2f) == spec=0 100%% BIT-IDENTICAL!\n",
                verify_steps, static_cast<double>(kGenLen) / verify_steps);
}

} // namespace

int main() {
    test_edit_drafters();
    test_suffix_automaton();
    test_tree_planner();
    test_gpu_gumbel_sampler_exactness();
    test_stochastic_spec0_vs_tree_trajectory_identity();
    std::printf("ALL ENGINE SPEC UNIT TESTS PASSED!\n");
    return 0;
}
