#pragma once

// Proposal-only copy and identifier matching, adapted from superfast's
// sf_spec.hpp. No history update or position advance can bypass the verifier.
#include "sf_config.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sf {

class CopyPredictionDrafter {
public:
    static constexpr int    kGram          = 4;
    static constexpr int32_t kMaxCopyWidth = 63; // anchor + 63 drafts
    static constexpr size_t kMaxOccPerGram = 8;

    void reset() {
        source_.clear();
        prediction_.clear();
        predicted_at_ = 0;
        index_.clear();
        edits_.clear();
        pending_ = {};
        consecutive_misses_ = last_match_ = 0;
        current_width_ = 8;
        proposal_len_ = 0;
        resume_at_size_ = 0;
    }

    void add_source_tokens(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        // Prediction hints are untrusted. Reject an invalid span as a unit
        // so that neither a copy nor a read-only continuation can return it.
        const size_t old_sz = source_.size();
        if (n > size_t(std::numeric_limits<int32_t>::max()) - old_sz ||
            std::any_of(toks, toks + n, [](int32_t t) { return t < 0 || t >= kVocabSize; })) {
            prediction_.clear();
            pending_ = {};
            proposal_len_ = 0;
            resume_at_size_ = 0;
            return;
        }
        if (!prediction_.empty()) {
            if (n >= prediction_.size() - predicted_at_ ||
                !std::equal(toks, toks + n, prediction_.data() + predicted_at_))
                prediction_.clear();
            else
                predicted_at_ += n;
        }
        source_.insert(source_.end(), toks, toks + n);
        for (auto& p : pending_) if (p.accepted) observe_correction(p);
        if (source_.size() < static_cast<size_t>(kGram)) return;
        const size_t start = (old_sz >= static_cast<size_t>(kGram - 1)) ? (old_sz - (kGram - 1)) : 0u;
        for (size_t i = start; i + static_cast<size_t>(kGram) <= source_.size(); ++i) {
            auto& occ = index_[gram_hash(source_.data() + i)];
            occ.pos[occ.next++ % kMaxOccPerGram] = static_cast<int32_t>(i);
        }
    }

    // Keep this prediction separate from history. A single mismatch,
    // including a correction after a full hit, cancels its continuation.
    void set_prediction(std::vector<int32_t> ids, int32_t first) {
        prediction_.clear();
        if (ids.size() <= 1 || ids.front() != first ||
            std::any_of(ids.begin(), ids.end(), [](int32_t t) { return t < 0 || t >= kVocabSize; })) return;
        prediction_ = std::move(ids);
        predicted_at_ = 1;
    }

    // A read-only query cannot replace the current proposal or train edits.
    std::vector<int32_t> continuation(const int32_t* tail, size_t tail_len, int32_t max_len,
                                      int min_match = kGram) const {
        if (max_len <= 0) return {};
        return splice(match(tail, tail_len, std::max(min_match, kGram)),
                      std::min(max_len, kMaxCopyWidth), nullptr);
    }

    std::vector<int32_t> propose_copy(const int32_t* tail, size_t tail_len, int32_t max_len = -1) {
        proposal_len_ = 0;
        last_match_ = 0;
        if (!tail || !tail_len || !max_len) return {};
        if (!prediction_.empty()) {
            const size_t limit = max_len > 0 ? std::min(max_len, kMaxCopyWidth) : kMaxCopyWidth;
            return {prediction_.begin() + predicted_at_,
                    prediction_.begin() + std::min(predicted_at_ + limit, prediction_.size())};
        }
        int32_t cap = (max_len > 0) ? std::min(max_len, current_width_) : current_width_;
        int32_t pos;
        if (resume_at_size_ && resume_at_size_ == source_.size()) {
            // Probe past a single-token correction after a long verified run.
            pos = resume_pos_;
            cap = std::min(cap, 8);
        } else {
            const int need = kGram << std::min(consecutive_misses_, 3);
            pos = match(tail, tail_len, need, &last_match_);
        }
        auto out = splice(pos, cap, offsets_.data());
        proposal_len_ = static_cast<int32_t>(out.size());
        proposal_end_ = source_.size();
        std::copy(out.begin(), out.end(), proposal_.begin());
        return out;
    }

    void record_outcome(int32_t proposed, int32_t accepted) noexcept {
        // An explicitly positioned prediction has no offset in source_.
        // Only a normal copy proposal participates in adaptive edit learning.
        if (proposed <= 0 || !prediction_.empty()) return;
        resume_at_size_ = 0;
        // The scheduler can truncate the proposal to fit its tree. A
        // mismatch inside an inserted replacement has no raw source offset.
        const bool valid = proposed <= proposal_len_ && accepted >= 0 &&
                           accepted < proposed && source_.size() == proposal_end_;
        const int32_t mismatch = valid ? offsets_[accepted] : -1;
        proposal_len_ = 0;
        if (proposed >= 4 && accepted >= 2 && mismatch >= 0) {
            for (auto& p : pending_) {
                if (p.accepted) continue;
                p.old = static_cast<size_t>(mismatch);
                p.before = source_.size();
                p.accepted = accepted;
                std::copy_n(proposal_.begin(), accepted, p.prefix.begin());
                break;
            }
        }
        if (accepted >= proposed) {
            consecutive_misses_ = 0;
            current_width_ = std::min(current_width_ * 2, kMaxCopyWidth);
        } else if (accepted >= kGram && mismatch >= 0) {
            consecutive_misses_ = 0;
            resume_pos_ = mismatch + 1;
            if (static_cast<size_t>(resume_pos_) + 8u <= source_.size())
                resume_at_size_ = source_.size() + accepted + 1;
        } else {
            consecutive_misses_ = std::min(consecutive_misses_ + 1, 4);
            current_width_ = 8;
        }
    }

    bool predicted() const noexcept { return !prediction_.empty(); }
    bool resumed() const noexcept { return resume_at_size_ && resume_at_size_ == source_.size(); }
    int32_t last_match() const noexcept { return last_match_; }
    int32_t current_width() const noexcept { return current_width_; }

private:
    struct Pending {
        size_t old = 0, before = 0;
        int32_t accepted = 0;
        std::array<int32_t, kMaxCopyWidth> prefix{};
    };
    struct Edit {
        size_t old, replacement;
        size_t removed, inserted;
    };

    void observe_correction(Pending& p) {
        // record_outcome precedes appending the accepted prefix and the
        // target correction. Use only actual emissions to realign the two
        // sides, and keep all source reads before the original proposal end.
        const size_t actual = p.before + p.accepted;
        if (source_.size() < actual + 4) return;
        const int32_t* s = source_.data();
        if (!std::equal(s + p.before, s + actual, p.prefix.begin()) || s[actual] == s[p.old]) {
            p.accepted = 0;
            return;
        }
        for (size_t added = 1; added <= 3; ++added) {
            if (actual + added + 3 > source_.size()) return;
            for (size_t removed = 1; removed <= 3 && p.old + removed + 3 <= p.before; ++removed) {
                if (!std::equal(s + actual + added, s + actual + added + 3, s + p.old + removed))
                    continue;
                // The source is append-only. Indices remain valid across
                // reallocations, and resetting the slot discards every edit.
                const Edit edit{p.old, actual, removed, added};
                edits_[edit_key(s[p.old - 1], s[p.old])] = edit;
                // Identifiers recur after different operators. Also try the
                // latest spelling when the exact left context is unseen.
                edits_[edit_key(-1, s[p.old])] = edit;
                consecutive_misses_ = 0; // realignment restores the four-token match threshold
                p.accepted = 0;
                return;
            }
        }
        p.accepted = 0;
    }

    int32_t match(const int32_t* tail, size_t tail_len, int need, int* length = nullptr) const {
        if (!tail || tail_len < size_t(need) || source_.size() <= kGram) return -1;
        const auto it = index_.find(gram_hash(tail + tail_len - kGram));
        if (it == index_.end()) return -1;
        int32_t best = -1;
        int best_len = need;
        const int max_check = static_cast<int>(std::min<size_t>(tail_len, 64));
        const auto& occ = it->second;
        const size_t start = occ.next - std::min(occ.next, kMaxOccPerGram);
        for (size_t i = start; i < occ.next; ++i) {
            const int32_t pos = occ.pos[i % kMaxOccPerGram];
            const int32_t end = pos + kGram;
            if (static_cast<size_t>(end) >= source_.size()) continue;
            int matched = 0;
            while (matched < max_check && matched < end &&
                   source_[end - 1 - matched] == tail[tail_len - 1 - matched]) ++matched;
            if (matched >= best_len) {
                best_len = matched;
                best = end;
                if (length) *length = matched;
            }
        }
        return best;
    }

    static uint64_t edit_key(int32_t prev, int32_t token) noexcept {
        return (uint64_t(uint32_t(prev)) << 32) | uint32_t(token);
    }

    std::vector<int32_t> splice(int32_t start, int32_t cap, int32_t* offsets) const {
        if (start < 0) return {};
        std::vector<int32_t> out;
        out.reserve(cap);
        const int32_t* s = source_.data();
        for (size_t i = start; i < source_.size() && out.size() < size_t(cap);) {
            auto it = edits_.find(edit_key(s[i - 1], s[i]));
            if (it == edits_.end()) it = edits_.find(edit_key(-1, s[i]));
            if (it != edits_.end()) {
                const auto& e = it->second;
                if (i + e.removed <= source_.size() && std::equal(s + i, s + i + e.removed, s + e.old)) {
                    for (size_t j = 0; j < e.inserted && out.size() < size_t(cap); ++j) {
                        if (offsets) offsets[out.size()] = -1;
                        out.push_back(s[e.replacement + j]);
                    }
                    i += e.removed;
                    continue;
                }
            }
            if (offsets) offsets[out.size()] = static_cast<int32_t>(i);
            out.push_back(s[i++]);
        }
        return out;
    }

    static uint64_t gram_hash(const int32_t* p) noexcept {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int i = 0; i < kGram; ++i) {
            h ^= static_cast<uint32_t>(p[i]);
            h *= 0x100000001B3ULL;
        }
        return h;
    }

    std::vector<int32_t> source_, prediction_;
    size_t predicted_at_ = 0;
    struct Occurrences {
        int32_t pos[kMaxOccPerGram]{};
        size_t next = 0;
    };
    std::unordered_map<uint64_t, Occurrences> index_;
    int32_t last_match_ = 0;
    int     consecutive_misses_ = 0;
    int32_t current_width_      = 8;
    // At most two prior corrections can still need suffix tokens when a
    // new eligible mismatch arrives (each such step emits at least three).
    std::array<Pending, 3> pending_{};
    std::unordered_map<uint64_t, Edit> edits_;
    std::array<int32_t, kMaxCopyWidth> offsets_{}, proposal_{};
    int32_t proposal_len_ = 0;
    size_t proposal_end_ = 0;
    int32_t resume_pos_ = -1;
    size_t  resume_at_size_     = 0;
};

// Explicit quoted substitutions and a fenced source block supply a
// possible continuation. Replace whole names simultaneously.
inline std::string fenced_edit_draft(std::string_view prompt) {
    size_t start = 0;
    if (prompt.substr(0, 3) != "```") {
        start = prompt.find("\n```");
        if (start == prompt.npos) return {};
        ++start;
    }
    const size_t end = prompt.find("\n```", start + 3);
    if (end == prompt.npos) return {};
    const auto source = prompt.substr(start, end + 4 - start); // retain both fences
    const auto ident = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
    };
    std::unordered_map<std::string_view, std::string_view> edits;
    // Instructions may precede or follow the source. Ignore quoted
    // pairs inside the code itself.
    for (size_t i = 0; i < prompt.size();) {
        if (i == start) {
            i = end + 4;
            continue;
        }
        const char quote = prompt[i++];
        if (quote != '`' && quote != '"' && quote != '\'') continue;
        const auto name = [&]() -> std::string_view {
            const size_t a = i;
            while (i < prompt.size() && ident(prompt[i])) ++i;
            if (a == i || i == prompt.size() || prompt[i] != quote) return {};
            const auto word = prompt.substr(a, i - a);
            ++i;
            return word;
        };
        const auto from = name();
        if (from.empty()) continue;
        const auto link = prompt.substr(i);
        if (link.substr(0, 4) == " to " || link.substr(0, 4) == " -> " || link.substr(0, 4) == " => ") i += 4;
        else if (link.substr(0, 6) == " with ") i += 6;
        else continue;
        if (i == prompt.size() || prompt[i] != quote) continue;
        ++i;
        const auto to = name();
        if (to.empty() || to.size() > 128 || edits.size() == 32 || !edits.emplace(from, to).second) return {};
    }
    if (edits.empty()) return {};
    std::string out(source.substr(0, source.find('\n') + 1));
    for (size_t i = out.size(); i < source.size();) {
        if (!ident(source[i])) {
            out += source[i++];
            continue;
        }
        const size_t begin = i;
        while (i < source.size() && ident(source[i])) ++i;
        const auto word = source.substr(begin, i - begin);
        const auto it = edits.find(word);
        out += it == edits.end() ? word : it->second;
        if (out.size() > 2 * source.size()) return {};
    }
    if (out == source) return {};
    return out;
}

// Baker's previous-occurrence encoding treats identifiers as variables and
// syntax as literals. The caller owns the append-only, target-verified history.
class SkeletonSamIndex {
public:
    void append(const int32_t* history, size_t n, const std::vector<uint8_t>& literals) {
        for (size_t w : windows_) {
            if (n < w + 4) continue;
            // Leave a continuation of at least four tokens in every entry.
            size_t start = size_ >= w + 4 ? size_ - w - 3 : 0;
            for (size_t i = start; i + w + 4 <= n; ++i)
                index_[hash(history + i, w, literals)] = i;
        }
        size_ = n;
    }

    std::vector<int32_t> extend_chain(const int32_t* history, size_t n,
                                      const std::vector<uint8_t>& literals, int cap,
                                      const int32_t* extra = nullptr, size_t count = 0) const {
        if (cap < 4 || size_ != n || n < 9) return {};
        // Match a hypothetical continuation without adding it to verified history.
        std::array<int32_t, 12> tip{};
        size_t use = std::min(count, tip.size());
        size_t old_count = std::min(n, tip.size() - use);
        std::copy_n(history + n - old_count, old_count, tip.end() - use - old_count);
        if (use) std::copy_n(extra + count - use, use, tip.end() - use);
        int syntax = 0;
        for (size_t i = 6; i < 12; ++i) syntax += literal(tip[i], literals);
        if (syntax < 2) return {};
        for (size_t w : windows_) {
            if (n < w + 4) continue;
            const int32_t* tail = tip.data() + tip.size() - w;
            const auto it = index_.find(hash(tail, w, literals));
            if (it == index_.end() || it->second + w + 4 > n) continue;
            const int32_t* old = history + it->second;
            bool valid = true, renamed = false;
            for (size_t i = 0; i < w && valid; ++i) {
                if (literal(old[i], literals) || literal(tail[i], literals)) {
                    valid = old[i] == tail[i];
                } else {
                    renamed |= old[i] != tail[i];
                    for (size_t j = 0; j < i; ++j)
                        if ((old[i] == old[j]) != (tail[i] == tail[j])) valid = false;
                }
            }
            // Exact matches already use the faster copy / suffix indices.
            if (!valid || !renamed) continue;
            std::vector<int32_t> out;
            for (size_t i = it->second + w; i < n && int(out.size()) < cap; ++i) {
                int32_t token = history[i];
                if (!literal(token, literals)) {
                    const auto* p = std::find(old, old + w, token);
                    if (p == old + w) break;
                    token = tail[p - old];
                }
                out.push_back(token);
            }
            if (out.size() >= 4) return out;
        }
        return {};
    }

private:
    static bool literal(int32_t id, const std::vector<uint8_t>& literals) noexcept {
        return static_cast<size_t>(id) >= literals.size() || literals[id] != 0;
    }

    static uint64_t hash(const int32_t* win, size_t w, const std::vector<uint8_t>& literals) noexcept {
        uint64_t key = 0xcbf29ce484222325ULL ^ w;
        for (size_t i = 0; i < w; ++i) {
            uint64_t symbol = 0;
            if (literal(win[i], literals)) {
                symbol = (1ULL << 32) | static_cast<uint32_t>(win[i]);
            } else {
                for (size_t j = i; j > 0; --j) {
                    if (win[j - 1] == win[i]) { symbol = i + 1 - j; break; }
                }
            }
            key = (key ^ symbol) * 0x100000001b3ULL;
        }
        return key;
    }

    static constexpr size_t windows_[3] = {12, 8, 5};
    size_t size_ = 0;
    std::unordered_map<uint64_t, size_t> index_;
};

// A two-way set-associative table for one request. Keep winners from rejected paths as
// well as the accepted path. A collision evicts a hint and never aliases it.
class TargetLogitRecycler {
    struct Hint { int32_t prev = -1, token = -1, next = -1; };
    struct Hint3 { int32_t prev2 = -1, prev1 = -1, token = -1, next = -1; };
    std::array<std::array<Hint, 2>, 8192> hints_{};
    std::array<std::array<Hint3, 2>, 8192> hints3_{};

    static size_t slot(int32_t prev, int32_t token) noexcept {
        const uint32_t h = uint32_t(prev) * 0x9e3779b9u ^ uint32_t(token) * 0x85ebca6bu;
        return h >> 19;
    }

    static size_t slot3(int32_t prev2, int32_t prev1, int32_t token) noexcept {
        const uint32_t h = uint32_t(prev2) * 0x27d4eb2du ^ uint32_t(prev1) * 0x9e3779b9u ^
                           uint32_t(token) * 0x85ebca6bu;
        return h >> 19;
    }

public:
    void record(int32_t prev, int32_t token, int32_t next) noexcept {
        if (static_cast<uint32_t>(next) >= kVocabSize) return;
        auto& ways = hints_[slot(prev, token)];
        if (ways[0].prev != prev || ways[0].token != token) ways[1] = ways[0];
        ways[0] = {prev, token, next};
    }

    void record3(int32_t prev2, int32_t prev1, int32_t token, int32_t next) noexcept {
        if (prev2 < 0 || prev1 < 0 || static_cast<uint32_t>(next) >= kVocabSize) return;
        auto& ways = hints3_[slot3(prev2, prev1, token)];
        if (ways[0].prev2 != prev2 || ways[0].prev1 != prev1 || ways[0].token != token) ways[1] = ways[0];
        ways[0] = {prev2, prev1, token, next};
    }

    int32_t lookup(int32_t prev, int32_t token) const noexcept {
        for (const Hint& h : hints_[slot(prev, token)])
            if (h.prev == prev && h.token == token) return h.next;
        return -1;
    }

    int32_t lookup3(int32_t prev2, int32_t prev1, int32_t token) const noexcept {
        if (prev2 < 0 || prev1 < 0) return -1;
        for (const Hint3& h : hints3_[slot3(prev2, prev1, token)])
            if (h.prev2 == prev2 && h.prev1 == prev1 && h.token == token) return h.next;
        return -1;
    }
};

// Count only offered first-block positions. Copy and suffix-only passes do
// not bias this moving estimate of recent neural acceptance.
struct NeuralAcceptance {
    float rate = 0.0f;
    float obs_accepted = 0.0f;
    float obs_predicted = 0.0f;
    int   obs_count = 0;

    void observe(int accepted, int offered, float predicted_draft_ev = -1.0f) noexcept {
        if (offered < 4) return;
        const float acc_clamped = float(std::min(accepted, offered));
        const float fraction = acc_clamped / float(offered);
        rate = 0.65f * rate + 0.35f * fraction;
        ++obs_count;
        if (predicted_draft_ev > 0.05f) {
            obs_accepted = 0.85f * obs_accepted + acc_clamped;
            obs_predicted = 0.85f * obs_predicted + predicted_draft_ev;
        }
    }

    float calibration_alpha() const noexcept {
        return std::clamp((obs_accepted + 6.0f) / (obs_predicted + 6.5f), 0.72f, 1.45f);
    }

    bool extend(float reach) const noexcept { return reach >= 0.48f && rate >= 0.60f; }
};

} // namespace sf
