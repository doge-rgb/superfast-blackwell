#pragma once
// ============================================================================
// src/engine/suffix_automaton.hpp — O(1) Grace-ARM64 Multi-Order Incremental
//   Suffix Drafter + Hypothetical Lookahead Grafting + Session Pattern Cache
//
// Highlights:
//   - Sub-microsecond O(1) incremental indexing across 3 suffix orders:
//       * Order-12 (long exact block/code/tool-call quotes)
//       * Order-6  (medium phrase/identifier/JSON-key matches)
//       * Order-3  (trigram 6-way recency slots with backward longest-match scan)
//   - Lock-on O(1) continuation cursor (`cursor_next_`) advancing without hash
//     lookups while generation follows a matched span (handles periodic output).
//   - Multi-branch suffix proposals (`propose_branches`): emits up to 2 distinct
//     high-precision continuation branches for multi-branch tree verification.
//   - Read-only lookahead (`propose_after`): grafts zero-cost suffix continuations
//     onto the tip of DFlash2's 7-token primary chain inside the same verify pass!
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifndef __CUDACC__
#include <mutex>
#endif
#include <string>
#include <unordered_map>
#include <vector>

namespace sf {

struct SuffixBranchProposal {
    static constexpr int kMaxTokens = 63;
    int32_t tokens[kMaxTokens]{};
    int     length       = 0;    // Number of proposed tokens (1..kMaxTokens)
    int     match_len    = 0;    // Matched context suffix length (>= min_match)
    int     support      = 1;    // Empirical occurrences of this continuation
    int     total_hits   = 1;    // Empirical occurrences of this suffix context
    float   step_prob    = 0.0f; // Calibrated per-token continuation probability
};

class SuffixAutomaton {
public:
    static constexpr int    kWays       = 6;
    static constexpr int    kOrderShort = 3;
    static constexpr int    kOrderMid   = 6;
    static constexpr int    kOrderLong  = 12;
    static constexpr size_t kInitCap    = 4096; // Power of 2
    // A 1M prompt can outgrow the bounded per-slot index. Limit search
    // cost even when every entry is occupied. Matches are advisory.
    static constexpr size_t kMaxProbes  = 32;

    explicit SuffixAutomaton(int min_match = 3, int max_match = 64, size_t max_tokens = 131072)
        : min_match_(std::max(3, min_match)),
          max_match_(std::max(min_match_, max_match)) {
        max_cap_ = kInitCap;
        while (max_cap_ < max_tokens * 2) max_cap_ <<= 1;
        const size_t cap = std::min(max_cap_, kInitCap);
        for (int t = 0; t < 3; ++t) tables_[t].assign(cap, Slot{});
        mask_ = cap - 1;
    }

    void reset() noexcept {
        hist_.clear();
        for (const uint32_t tag : dirty_) {
            const uint32_t tbl = tag >> 30;
            const uint32_t idx = tag & 0x3FFFFFFFu;
            if (tbl < 3 && idx <= mask_) tables_[tbl][idx] = Slot{};
        }
        dirty_.clear();
        used_[0] = used_[1] = used_[2] = 0;
        cursor_next_ = 0;
        last_match_  = 0;
    }

    size_t size() const noexcept { return hist_.size(); }
    const int32_t* data() const noexcept { return hist_.data(); }
    int last_match_len() const noexcept { return last_match_; }
    bool has_locked_cursor() const noexcept { return cursor_next_ != 0; }

    bool is_prefix_of(const int32_t* tokens, size_t n) const noexcept {
        const size_t h = hist_.size();
        return h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
    }

    void sync(const int32_t* tokens, size_t n) {
        const bool ext = is_prefix_of(tokens, n);
        if (!ext) reset();
        const size_t h = hist_.size();
        if (n > h) append(tokens + h, n - h);
    }

    void append(int32_t tok) { append(&tok, 1); }

    void append(const int32_t* tokens, size_t n) {
        if (!tokens || n == 0) return;
        // Single-token appends must retain geometric growth even after a
        // long prompt or an exact-capacity copy from the session cache.
        if (n > hist_.capacity() - hist_.size())
            hist_.reserve(std::max(hist_.size() + n, 2 * hist_.capacity()));
        for (size_t i = 0; i < n; ++i) {
            const int32_t tok = tokens[i];
            if (cursor_next_ != 0) {
                if (cursor_next_ < hist_.size() && hist_[cursor_next_] == tok) {
                    ++cursor_next_;
                } else {
                    cursor_next_ = 0;
                }
            }
            hist_.push_back(tok);
            const size_t end = hist_.size() - 1;
            if (end + 1 < static_cast<size_t>(kOrderShort)) continue;

            const size_t max_used = std::max({used_[0], used_[1], used_[2]});
            if (max_used * 2 >= mask_ + 1 && (mask_ + 1) < max_cap_) {
                grow();
            }
            push_slot(find_slot(0, short_key_at(end), true), end);
            if (end + 1 >= static_cast<size_t>(kOrderMid)) {
                push_slot(find_slot(1, order_key_at(end, kOrderMid), true), end);
            }
            if (end + 1 >= static_cast<size_t>(kOrderLong)) {
                push_slot(find_slot(2, order_key_at(end, kOrderLong), true), end);
            }
        }
    }

    // Calibrated per-token acceptance probability using match length & empirical support.
    static float calibrated_step_prob(int match_len, int support, int total_hits, bool locked) noexcept {
        const float emp = (static_cast<float>(support) + 0.6f) / (static_cast<float>(std::max(total_hits, support)) + 1.2f);
        float len_prior = 0.68f;
        if (match_len >= 12)      len_prior = 0.95f;
        else if (match_len >= 8)  len_prior = 0.91f;
        else if (match_len >= 5)  len_prior = 0.85f;
        else if (match_len >= 4)  len_prior = 0.78f;
        else                      len_prior = 0.66f;
        float p = 0.55f * len_prior + 0.45f * emp + (locked ? 0.03f : 0.0f);
        return std::clamp(p, 0.25f, 0.97f);
    }

    // Propose up to `max_branches` (1..2) distinct suffix continuation branches from current tail.
    int propose_branches(int max_k, int max_branches, SuffixBranchProposal* out) noexcept {
        last_match_ = 0;
        const size_t n = hist_.size();
        if (n < 4 || max_k <= 0 || max_branches <= 0 || !out) return 0;
        const int cap_k = std::min(max_k, SuffixBranchProposal::kMaxTokens);
        const size_t cur = n - 1;
        int n_out = 0;

        // 1. Fast O(1) lock-on cursor check
        if (cursor_next_ != 0 && cursor_next_ <= cur) {
            int len = 0;
            while (len < max_match_ && cursor_next_ > static_cast<size_t>(len) &&
                   hist_[cursor_next_ - 1 - static_cast<size_t>(len)] == hist_[cur - static_cast<size_t>(len)]) {
                ++len;
            }
            if (len >= min_match_) {
                last_match_ = len;
                SuffixBranchProposal& b = out[n_out++];
                b = SuffixBranchProposal{};
                b.match_len  = len;
                b.support    = 2;
                b.total_hits = 2;
                for (size_t q = cursor_next_; q <= cur && b.length < cap_k; ++q) {
                    b.tokens[b.length++] = hist_[q];
                }
                b.step_prob = calibrated_step_prob(len, b.support, b.total_hits, /*locked=*/true);
                if (max_branches == 1) return n_out;
            } else {
                cursor_next_ = 0;
            }
        }

        // 2. Gather candidate match ends across Order-12, Order-6, and Order-3 slots
        const Slot* slots[3] = {
            (n >= static_cast<size_t>(kOrderLong)) ? find_slot_ro(2, order_key_at(cur, kOrderLong)) : nullptr,
            (n >= static_cast<size_t>(kOrderMid))  ? find_slot_ro(1, order_key_at(cur, kOrderMid))  : nullptr,
            find_slot_ro(0, short_key_at(cur)),
        };

        struct Cand {
            size_t  end_pos   = 0;
            int     match_len = 0;
            int32_t next_tok  = -1;
            int     support   = 1;
        };
        std::array<Cand, 18> cands{};
        int n_cands = 0;
        int total_context_hits = 0;

        for (const Slot* s : slots) {
            if (!s) continue;
            for (int w = 0; w < s->n; ++w) {
                const size_t p = s->pos[w];
                if (p >= cur) continue;
                // Deduplicate identical end positions across orders
                bool seen_pos = false;
                for (int c = 0; c < n_cands; ++c) {
                    if (cands[c].end_pos == p) { seen_pos = true; break; }
                }
                if (seen_pos) continue;

                int len = 0;
                while (len < max_match_ && static_cast<size_t>(len) <= p &&
                       hist_[p - static_cast<size_t>(len)] == hist_[cur - static_cast<size_t>(len)]) {
                    ++len;
                }
                if (len < min_match_) continue;
                ++total_context_hits;
                const int32_t nt = hist_[p + 1];

                // Merge with an existing candidate sharing the same first continuation token if shorter,
                // or boost its support count!
                int merged = -1;
                for (int c = 0; c < n_cands; ++c) {
                    if (cands[c].next_tok == nt) {
                        merged = c;
                        break;
                    }
                }
                if (merged >= 0) {
                    cands[merged].support += 1;
                    if (len > cands[merged].match_len) {
                        cands[merged].match_len = len;
                        cands[merged].end_pos   = p;
                    }
                } else if (n_cands < static_cast<int>(cands.size())) {
                    cands[n_cands++] = Cand{p, len, nt, 1};
                }
            }
        }

        if (n_cands == 0) {
            if (n_out == 0) cursor_next_ = 0;
            return n_out;
        }

        // Sort distinct-first-token candidates by (match_len * 2 + support, end_pos recency)
        std::sort(cands.begin(), cands.begin() + n_cands, [](const Cand& a, const Cand& b) {
            if (a.match_len != b.match_len) return a.match_len > b.match_len;
            if (a.support != b.support) return a.support > b.support;
            return a.end_pos > b.end_pos;
        });

        for (int c = 0; c < n_cands && n_out < max_branches; ++c) {
            if (n_out > 0 && out[0].length > 0 && out[0].tokens[0] == cands[c].next_tok) {
                out[0].support    = std::max(out[0].support, cands[c].support);
                out[0].total_hits = std::max(out[0].total_hits, total_context_hits);
                out[0].step_prob  = calibrated_step_prob(out[0].match_len, out[0].support, out[0].total_hits, true);
                continue;
            }
            // Secondary branch requires stricter match_len >= 4 to avoid noisy trigrams
            if (n_out > 0 && cands[c].match_len < std::max(4, min_match_)) continue;

            SuffixBranchProposal& b = out[n_out++];
            b = SuffixBranchProposal{};
            b.match_len  = cands[c].match_len;
            b.support    = cands[c].support;
            b.total_hits = std::max(total_context_hits, cands[c].support);
            for (size_t q = cands[c].end_pos + 1; q <= cur && b.length < cap_k; ++q) {
                b.tokens[b.length++] = hist_[q];
            }
            b.step_prob = calibrated_step_prob(b.match_len, b.support, b.total_hits, /*locked=*/false);
            if (n_out == 1) {
                last_match_  = b.match_len;
                cursor_next_ = cands[c].end_pos + 1;
            }
        }
        return n_out;
    }

    // Convenience single-chain proposal compatible with linear callers
    int propose(int max_k, int32_t* out_tokens, float* out_step_prob = nullptr) noexcept {
        SuffixBranchProposal br{};
        if (propose_branches(max_k, 1, &br) <= 0 || br.length <= 0) return 0;
        const int k = std::min(max_k, br.length);
        std::memcpy(out_tokens, br.tokens, static_cast<size_t>(k) * sizeof(int32_t));
        if (out_step_prob) *out_step_prob = br.step_prob;
        return k;
    }

    // Read-only lookahead proposal after hypothetical tokens `extra[0..extra_n-1]`
    // (used to graft zero-cost suffix tails onto DFlash2's 7-token primary chain!).
    int propose_after(
        const int32_t* extra,
        size_t extra_n,
        int max_k,
        int32_t* out_tokens,
        int* out_match_len = nullptr,
        float* out_step_prob = nullptr,
        bool* unique_short = nullptr, bool allow_three = false
    ) const noexcept {
        if (unique_short) *unique_short = false;
        if (out_match_len) *out_match_len = 0;
        if (out_step_prob) *out_step_prob = 0.0f;
        const size_t base_n = hist_.size();
        const size_t tot    = base_n + extra_n;
        if (tot < 4 || max_k <= 0 || !out_tokens || (extra_n > 0 && !extra)) return 0;

        const size_t cur = tot - 1;
        const auto at = [&](size_t idx) noexcept -> int32_t {
            return (idx < base_n) ? hist_[idx] : extra[idx - base_n];
        };

        // 1. Check if locked cursor survived through `extra`
        if (cursor_next_ != 0) {
            size_t pos = cursor_next_;
            bool live = true;
            for (size_t i = 0; i < extra_n; ++i) {
                if (pos < base_n + i && at(pos) == extra[i]) ++pos;
                else { live = false; break; }
            }
            if (live && pos <= cur) {
                int len = 0;
                while (len < max_match_ && pos > static_cast<size_t>(len) &&
                       at(pos - 1 - static_cast<size_t>(len)) == at(cur - static_cast<size_t>(len))) {
                    ++len;
                }
                if (len >= min_match_ && (len > 4 || !unique_short)) {
                    if (out_match_len) *out_match_len = len;
                    if (out_step_prob) *out_step_prob = calibrated_step_prob(len, 2, 2, true);
                    int k = 0;
                    for (size_t q = pos; q <= cur && k < max_k; ++q) out_tokens[k++] = at(q);
                    return k;
                }
            }
        }

        // 2. Hash lookup at hypothetical tail `cur`
        const uint64_t k_short = mix3(at(cur - 2), at(cur - 1), at(cur));
        const Slot* slots[3] = {
            (tot >= static_cast<size_t>(kOrderLong)) ? find_slot_ro(2, mix_order_at(at, cur, kOrderLong)) : nullptr,
            (tot >= static_cast<size_t>(kOrderMid))  ? find_slot_ro(1, mix_order_at(at, cur, kOrderMid))  : nullptr,
            find_slot_ro(0, k_short),
        };

        size_t best_end = 0;
        int best_len    = 0;
        int support     = 1;
        int total_hits  = 0;

        // Also scan inside `extra` itself in case DFlash2 started a short periodic pattern
        for (size_t p = cur; p > base_n; ) {
            --p;
            int len = 0;
            while (len < max_match_ && static_cast<size_t>(len) <= p &&
                   at(p - static_cast<size_t>(len)) == at(cur - static_cast<size_t>(len))) {
                ++len;
            }
            if (len > best_len) { best_len = len; best_end = p; }
        }

        for (const Slot* s : slots) {
            if (!s) continue;
            for (int w = 0; w < s->n; ++w) {
                const size_t p = s->pos[w];
                if (p >= cur) continue;
                int len = 0;
                while (len < max_match_ && static_cast<size_t>(len) <= p &&
                       at(p - static_cast<size_t>(len)) == at(cur - static_cast<size_t>(len))) {
                    ++len;
                }
                if (len >= min_match_) {
                    ++total_hits;
                    if (len > best_len) {
                        best_len = len;
                        best_end = p;
                        support  = 1;
                    } else if (best_len > 0 && at(p + 1) == at(best_end + 1)) {
                        ++support;
                    }
                }
            }
        }

        if (best_len < std::max(allow_three ? 3 : 4, min_match_)) return 0;
        // Vote only once per observed trigram. The same occurrence can
        // also be in the order-6 and order-12 tables. Count after choosing
        // the longest match so a late, longer hit cannot reset the vote.
        if (unique_short && best_len <= 4 && slots[2]) {
            support = total_hits = 0;
            const auto vote = [&](size_t p) {
                if (p >= cur || p < 2 || at(p) != at(cur) || at(p-1) != at(cur-1) ||
                    at(p-2) != at(cur-2)) return;
                ++total_hits;
                support += at(p+1) == at(best_end+1);
            };
            for (int i = 0; i < slots[2]->n; ++i) vote(slots[2]->pos[i]);
            const int observed = total_hits;
            for (size_t p = base_n; p < cur; ++p) vote(p);
            *unique_short = observed > 0 && support == total_hits;
        }
        if (out_match_len) *out_match_len = best_len;
        if (out_step_prob) *out_step_prob = calibrated_step_prob(best_len, support, std::max(total_hits, support), false);

        int k = 0;
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) {
            out_tokens[k++] = at(q);
        }
        return k;
    }

private:
    struct Slot {
        uint64_t key        = 0;
        uint32_t pos[kWays] = {};
        uint8_t  n          = 0;
    };

    static inline uint64_t mix64(uint64_t x) noexcept {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        return x ^ (x >> 33);
    }

    static inline uint64_t mix3(int32_t a, int32_t b, int32_t c) noexcept {
        const uint64_t ua = static_cast<uint32_t>(a);
        const uint64_t ub = static_cast<uint32_t>(b);
        const uint64_t uc = static_cast<uint32_t>(c);
        return mix64(ua * 0x9E3779B97F4A7C15ULL ^ mix64(ub + 0x632BE59BD9B4E019ULL) ^ (uc << 1)) | 1ULL;
    }

    template <class Accessor>
    static inline uint64_t mix_order_at(Accessor&& at, size_t end, int order) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < order; ++i) {
            h = mix64(h ^ static_cast<uint32_t>(at(end - static_cast<size_t>(i)))) + static_cast<uint64_t>(i);
        }
        return h | 1ULL;
    }

    uint64_t short_key_at(size_t end) const noexcept {
        return mix3(hist_[end - 2], hist_[end - 1], hist_[end]);
    }

    uint64_t order_key_at(size_t end, int order) const noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < order; ++i) {
            h = mix64(h ^ static_cast<uint32_t>(hist_[end - static_cast<size_t>(i)])) + static_cast<uint64_t>(i);
        }
        return h | 1ULL;
    }

    Slot* find_slot(int tbl, uint64_t key, bool insert) {
        auto& table = tables_[tbl];
        for (size_t i = key & mask_, probes = 0; probes < kMaxProbes; i = (i + 1) & mask_, ++probes) {
            Slot& s = table[i];
            if (s.key == key) return &s;
            if (s.key == 0) {
                if (!insert) return nullptr;
                s.key = key;
                dirty_.push_back((static_cast<uint32_t>(tbl) << 30) | static_cast<uint32_t>(i));
                ++used_[tbl];
                return &s;
            }
        }
        // Eviction preserves the probe chain and lets new tokens enter
        // a saturated table. The home slot is already on the dirty list.
        if (!insert) return nullptr;
        Slot& victim = table[key & mask_];
        victim = Slot{};
        victim.key = key;
        return &victim;
    }

    const Slot* find_slot_ro(int tbl, uint64_t key) const noexcept {
        const auto& table = tables_[tbl];
        for (size_t i = key & mask_, probes = 0; probes < kMaxProbes; i = (i + 1) & mask_, ++probes) {
            const Slot& s = table[i];
            if (s.key == key) return &s;
            if (s.key == 0) return nullptr;
        }
        return nullptr;
    }

    static void push_slot(Slot* s, size_t end) noexcept {
        if (!s) return;
        for (int w = kWays - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = static_cast<uint32_t>(end);
        if (s->n < kWays) ++s->n;
    }

    void grow() {
        const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
        if (cap == mask_ + 1) return;
        std::vector<Slot> old[3] = {std::move(tables_[0]), std::move(tables_[1]), std::move(tables_[2])};
        for (int t = 0; t < 3; ++t) tables_[t].assign(cap, Slot{});
        mask_ = cap - 1;
        std::vector<uint32_t> was = std::move(dirty_);
        dirty_.clear();
        used_[0] = used_[1] = used_[2] = 0;
        for (const uint32_t tag : was) {
            const uint32_t tbl = tag >> 30;
            const uint32_t idx = tag & 0x3FFFFFFFu;
            const Slot& s = old[tbl][idx];
            if (Slot* dst = find_slot(static_cast<int>(tbl), s.key, true)) {
                *dst = s;
            }
        }
    }

    int min_match_   = 3;
    int max_match_   = 64;
    size_t max_cap_  = kInitCap;
    size_t mask_     = kInitCap - 1;
    size_t used_[3]  = {};
    size_t cursor_next_ = 0;
    int    last_match_  = 0;

    std::vector<int32_t>  hist_;
    std::vector<Slot>     tables_[3];
    std::vector<uint32_t> dirty_;
};

#ifndef __CUDACC__
// Thread-safe LRU cache of SuffixAutomaton states keyed by session_id or prompt prefix
// so multi-turn conversations reuse pre-indexed O(1) suffix tables immediately!
class SessionSuffixPool {
public:
    explicit SessionSuffixPool(size_t max_entries = 32) : max_entries_(std::max<size_t>(1, max_entries)) {}

    void checkout_or_sync(const std::string& session_id, const int32_t* prompt, size_t n, SuffixAutomaton& dst) {
        std::lock_guard<std::mutex> lock(mu_);
        // Try exact session match or longest prefix match in LRU pool
        int best_idx = -1;
        size_t best_prefix = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (!session_id.empty() && entries_[i].session_id == session_id &&
                entries_[i].automaton.is_prefix_of(prompt, n)) {
                best_idx = static_cast<int>(i);
                best_prefix = entries_[i].automaton.size();
                break;
            }
            if (entries_[i].automaton.size() > best_prefix &&
                entries_[i].automaton.is_prefix_of(prompt, n)) {
                best_idx = static_cast<int>(i);
                best_prefix = entries_[i].automaton.size();
            }
        }
        if (best_idx >= 0 && best_prefix >= 16) {
            entries_[best_idx].last_tick = ++tick_;
            dst = entries_[best_idx].automaton;
            dst.sync(prompt, n);
            return;
        }
        dst.sync(prompt, n);
    }

    void checkin(const std::string& session_id, const SuffixAutomaton& src) {
        if (src.size() < 16) return;
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& e : entries_) {
            if ((!session_id.empty() && e.session_id == session_id) ||
                (e.automaton.size() <= src.size() && e.automaton.is_prefix_of(src.data(), src.size()))) {
                e.session_id = session_id;
                e.automaton  = src;
                e.last_tick  = ++tick_;
                return;
            }
        }
        if (entries_.size() < max_entries_) {
            entries_.push_back(Entry{session_id, src, ++tick_});
            return;
        }
        size_t lru = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].last_tick < entries_[lru].last_tick) lru = i;
        }
        entries_[lru] = Entry{session_id, src, ++tick_};
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu_);
        entries_.clear();
    }

private:
    struct Entry {
        std::string     session_id;
        SuffixAutomaton automaton;
        uint64_t        last_tick = 0;
    };
    size_t             max_entries_ = 32;
    uint64_t           tick_        = 0;
    std::mutex         mu_;
    std::vector<Entry> entries_;
};
#endif

} // namespace sf
