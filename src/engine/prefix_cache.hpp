#pragma once
// ============================================================================
// src/engine/prefix_cache.hpp — Exact Lossless Hybrid Prefix Checkpoint Cache
//   (QSA COW Paged KV + Block-4 Indexer + 30-Layer GDN Recurrent/Conv State +
//    Layer-1 PLE 9-Row Conv History + 5-Layer DFlash2 KV Ring + Last Head Hidden)
// ============================================================================

#include "sf_config.h"
#include "sf_mtp.cuh"
#include "sf_kernels.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifndef __CUDACC__
#include <mutex>
#endif
#include <string>
#include <vector>

#ifndef __CUDACC__
namespace sf {

struct PrefixMatchResult {
    int32_t target_argmax  = -1;    // Full-vocabulary target result from this exact checkpoint
    bool    hit            = false;
    int     cache_slot     = -1;
    int32_t matched_len    = 0;     // Number of prompt tokens restored (`1 <= matched_len <= prompt_len`)
    bool    has_head_mixed = false; // True when `matched_len == prompt_len` and `d_head_mixed_out` was restored!
    bool    deferred_copy  = false; // True when full-hit GPU slot state copy was deferred until after Token #1 TTFT!
};

class PrefixCheckpointCache {
public:
    PrefixCheckpointCache() = default;

    void init(int cache_slot_begin, int num_cache_slots, NativeMtp* mtp = nullptr) {
        mtp_ = mtp;
        std::lock_guard<std::mutex> lock(mu_);
        slot_begin_ = cache_slot_begin;
        num_slots_  = std::max(0, num_cache_slots);
        entries_.assign(static_cast<size_t>(num_slots_), Entry{});
        for (int i = 0; i < num_slots_; ++i) {
            entries_[static_cast<size_t>(i)].cache_slot = slot_begin_ + i;
        }
        tick_             = 0;
        total_hit_tokens_ = 0;
    }

    bool enabled() const noexcept { return num_slots_ > 0; }

    bool has_exact(const std::vector<int32_t>& prompt) const {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& entry : entries_) {
            if (entry.valid && entry.has_head_mixed && entry.tokens == prompt) return true;
        }
        return false;
    }

    void clear(kernels::AttnStatePool* attn_pool = nullptr, cudaStream_t stream = nullptr) {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& e : entries_) {
            if (e.valid && attn_pool != nullptr) {
                kernels::attn_slot_reset(attn_pool, e.cache_slot, stream);
            }
            e.valid          = false;
            if (mtp_) mtp_->clear_checkpoint(e.cache_slot);
            e.has_head_mixed = false;
            e.session_id.clear();
            e.tokens.clear();
            e.head_mixed.clear();
            e.prefix_hash    = 0;
        }
    }

    int live_checkpoints() const {
        std::lock_guard<std::mutex> lock(mu_);
        int cnt = 0;
        for (const auto& e : entries_) {
            if (e.valid && !e.tokens.empty()) ++cnt;
        }
        return cnt;
    }

    uint64_t total_hit_tokens() const {
        std::lock_guard<std::mutex> lock(mu_);
        return total_hit_tokens_;
    }

    // Find the longest exact prefix checkpoint `0 .. L-1`:
    //   - Allows `L == prompt_len` ONLY when `e.has_head_mixed == true` (instant <1.5 ms warm TTFT!)
    //   - Otherwise requires `1 <= L <= prompt_len - 1` so remaining uncached prompt tokens produce logits.
    PrefixMatchResult match_and_restore(
        const std::string& session_id,
        const int32_t* prompt_tokens,
        int32_t prompt_len,
        int dst_active_slot,
        kernels::AttnStatePool* attn_pool,
        float* d_ple_hist_all,   // [total_slots, kHcDim * kPleHistoryRows]
        float* d_head_mixed_out, // [kHiddenSize] (populated when matched_len == prompt_len)
        cudaStream_t stream,
        bool allow_defer_exact_argmax = false
    ) {
        PrefixMatchResult res{};
        if (num_slots_ <= 0 || !prompt_tokens || prompt_len <= 1 || !attn_pool) {
            return res;
        }

        int best_idx     = -1;
        int32_t best_len = 0;

        std::lock_guard<std::mutex> lock(mu_);
        for (int i = 0; i < num_slots_; ++i) {
            const Entry& e = entries_[static_cast<size_t>(i)];
            if (!e.valid || e.tokens.empty()) continue;
            const int32_t elen = static_cast<int32_t>(e.tokens.size());
            if (elen > prompt_len) continue;
            if (elen == prompt_len && (!e.has_head_mixed || d_head_mixed_out == nullptr)) continue;
            if (elen < best_len) continue;
            if (elen == best_len && best_idx >= 0) {
                if (session_id.empty() || e.session_id != session_id) continue;
            }
            if (e.tokens[0] != prompt_tokens[0] ||
                e.tokens[static_cast<size_t>(elen - 1)] != prompt_tokens[elen - 1] ||
                e.tokens[static_cast<size_t>(elen >> 1)] != prompt_tokens[elen >> 1]) {
                continue;
            }
            if (std::memcmp(e.tokens.data(), prompt_tokens, static_cast<size_t>(elen) * sizeof(int32_t)) == 0) {
                best_idx = i;
                best_len = elen;
            }
        }

        if (best_idx < 0 || best_len <= 0) {
            return res;
        }

        Entry& hit = entries_[static_cast<size_t>(best_idx)];
        hit.last_tick = ++tick_;

        // Fast path for exact deterministic full-prompt cache hits: emit verified `target_argmax` first
        // so streaming Token #1 TTFT avoids waiting behind 63 MiB of GDN/DFlash2/PLE state D2D copies!
        if (allow_defer_exact_argmax && best_len == prompt_len &&
            hit.has_head_mixed && hit.target_argmax >= 0) {
            total_hit_tokens_ += static_cast<uint64_t>(best_len);
            res.hit            = true;
            res.cache_slot     = hit.cache_slot;
            res.matched_len    = best_len;
            res.has_head_mixed = true;
            res.target_argmax  = hit.target_argmax;
            res.deferred_copy  = true;
            return res;
        }

        if (mtp_ && !mtp_->restore_checkpoint(dst_active_slot, hit.cache_slot, best_len)) return res;
        if (!kernels::attn_slot_copy_prefix(attn_pool, dst_active_slot, hit.cache_slot, best_len, stream)) {
            return res;
        }

        if (d_ple_hist_all != nullptr) {
            constexpr size_t kPleSlotFloats = static_cast<size_t>(kHcDim) * static_cast<size_t>(kPleHistoryRows);
            const float* src_ple = d_ple_hist_all + static_cast<size_t>(hit.cache_slot) * kPleSlotFloats;
            float*       dst_ple = d_ple_hist_all + static_cast<size_t>(dst_active_slot) * kPleSlotFloats;
            if (cudaMemcpyAsync(dst_ple, src_ple, kPleSlotFloats * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return res;
            }
        }

        bool restored_head = false;
        if (best_len == prompt_len && hit.has_head_mixed && d_head_mixed_out != nullptr &&
            hit.head_mixed.size() == static_cast<size_t>(kHiddenSize)) {
            if (cudaMemcpyAsync(d_head_mixed_out, hit.head_mixed.data(),
                                static_cast<size_t>(kHiddenSize) * sizeof(float),
                                cudaMemcpyHostToDevice, stream) == cudaSuccess) {
                restored_head = true;
            }
        }

        if (best_len == prompt_len && !restored_head) return res;
        total_hit_tokens_ += static_cast<uint64_t>(best_len);
        res.hit            = true;
        res.cache_slot     = hit.cache_slot;
        res.matched_len    = best_len;
        res.has_head_mixed = restored_head;
        if (restored_head) res.target_argmax = hit.target_argmax;
        return res;
    }

    bool complete_deferred_restore(
        int cache_slot,
        int32_t matched_len,
        int dst_active_slot,
        kernels::AttnStatePool* attn_pool,
        float* d_ple_hist_all,
        cudaStream_t stream
    ) {
        if (!attn_pool || cache_slot < slot_begin_ || cache_slot >= slot_begin_ + num_slots_ || matched_len <= 0) {
            return false;
        }
        if (mtp_ && !mtp_->restore_checkpoint(dst_active_slot, cache_slot, matched_len)) return false;
        if (!kernels::attn_slot_copy_prefix(attn_pool, dst_active_slot, cache_slot, matched_len, stream)) {
            return false;
        }
        if (d_ple_hist_all != nullptr) {
            constexpr size_t kPleSlotFloats = static_cast<size_t>(kHcDim) * static_cast<size_t>(kPleHistoryRows);
            const float* src_ple = d_ple_hist_all + static_cast<size_t>(cache_slot) * kPleSlotFloats;
            float*       dst_ple = d_ple_hist_all + static_cast<size_t>(dst_active_slot) * kPleSlotFloats;
            if (cudaMemcpyAsync(dst_ple, src_ple, kPleSlotFloats * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }

    // Read-only O(1) peek of longest strict prefix checkpoint length `< prompt_len` (0 if none)
    int32_t peek_strict_prefix_len(const int32_t* prompt_tokens, int32_t prompt_len) const {
        if (num_slots_ <= 0 || !prompt_tokens || prompt_len <= 1) return 0;
        std::lock_guard<std::mutex> lock(mu_);
        int32_t best_len = 0;
        for (const auto& e : entries_) {
            if (!e.valid || e.tokens.empty()) continue;
            const int32_t elen = static_cast<int32_t>(e.tokens.size());
            if (elen >= prompt_len || elen <= best_len) continue;
            if (e.tokens[0] != prompt_tokens[0] ||
                e.tokens[static_cast<size_t>(elen - 1)] != prompt_tokens[elen - 1] ||
                e.tokens[static_cast<size_t>(elen >> 1)] != prompt_tokens[elen >> 1]) {
                continue;
            }
            if (std::memcmp(e.tokens.data(), prompt_tokens, static_cast<size_t>(elen) * sizeof(int32_t)) == 0) {
                best_len = elen;
            }
        }
        return best_len;
    }

    // Save an exact prefix checkpoint from `src_active_slot` (at exact committed length `ckpt_len`),
    // optionally recording `d_head_mixed_src [2048]` (`8 KiB`) when `ckpt_len == prompt_len`!
    bool save_checkpoint(
        const std::string& session_id,
        const int32_t* seq_tokens,
        int32_t ckpt_len,
        int src_active_slot,
        kernels::AttnStatePool* attn_pool,
        float* d_ple_hist_all,
        const float* d_head_mixed_src, // optional [kHiddenSize] on device (nullptr if mid-prompt cut)
        cudaStream_t stream,
        int32_t target_argmax = -1
    ) {
        if (num_slots_ <= 0 || !seq_tokens || ckpt_len < 8 || !attn_pool) return false;

        const uint64_t h = hash_prefix(seq_tokens, ckpt_len);
        std::lock_guard<std::mutex> lock(mu_);

        int target_idx = -1;
        for (int i = 0; i < num_slots_; ++i) {
            auto& e = entries_[static_cast<size_t>(i)];
            if (!e.valid) {
                if (target_idx < 0) target_idx = i;
                continue;
            }
            if (e.prefix_hash != h || static_cast<int32_t>(e.tokens.size()) != ckpt_len ||
                std::memcmp(e.tokens.data(), seq_tokens, static_cast<size_t>(ckpt_len) * sizeof(int32_t))) continue;
            if (d_head_mixed_src && (!e.has_head_mixed || (target_argmax >= 0 && e.target_argmax < 0))) {
                // Replace the whole snapshot. A headless decode checkpoint
                // may have used a different reduction order than prefill.
                target_idx = i;
                break;
            }
            e.last_tick = ++tick_;
            if (!session_id.empty()) e.session_id = session_id;
            return true;
        }
        if (target_idx < 0 && !session_id.empty()) {
            int same_sess_cnt = 0;
            int oldest_same   = -1;
            for (int i = 0; i < num_slots_; ++i) {
                const auto& e = entries_[static_cast<size_t>(i)];
                if (e.session_id == session_id) {
                    ++same_sess_cnt;
                    if (oldest_same < 0 || e.last_tick < entries_[static_cast<size_t>(oldest_same)].last_tick) {
                        oldest_same = i;
                    }
                }
            }
            if (same_sess_cnt >= 2 && oldest_same >= 0) {
                target_idx = oldest_same;
            }
        }
        if (target_idx < 0) {
            target_idx = 0;
            for (int i = 1; i < num_slots_; ++i) {
                if (entries_[static_cast<size_t>(i)].last_tick < entries_[static_cast<size_t>(target_idx)].last_tick) {
                    target_idx = i;
                }
            }
        }

        Entry& dst = entries_[static_cast<size_t>(target_idx)];
        if (!kernels::attn_slot_copy_prefix(attn_pool, dst.cache_slot, src_active_slot, ckpt_len, stream)) {
            return false;
        }
        dst.valid = false;
        if (mtp_ && !mtp_->save_checkpoint(dst.cache_slot, src_active_slot, ckpt_len)) return false;
        dst.target_argmax = -1;
        if (d_ple_hist_all != nullptr) {
            constexpr size_t kPleSlotFloats = static_cast<size_t>(kHcDim) * static_cast<size_t>(kPleHistoryRows);
            const float* src_ple = d_ple_hist_all + static_cast<size_t>(src_active_slot) * kPleSlotFloats;
            float*       dst_ple = d_ple_hist_all + static_cast<size_t>(dst.cache_slot) * kPleSlotFloats;
            if (cudaMemcpyAsync(dst_ple, src_ple, kPleSlotFloats * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        }

        dst.has_head_mixed = false;
        dst.head_mixed.clear();
        if (d_head_mixed_src != nullptr) {
            dst.head_mixed.resize(kHiddenSize);
            if (cudaMemcpyAsync(dst.head_mixed.data(), d_head_mixed_src,
                                kHiddenSize * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                cudaStreamSynchronize(stream) == cudaSuccess) {
                dst.has_head_mixed = true;
                dst.target_argmax = target_argmax;
            } else {
                dst.head_mixed.clear();
            }
        }

        dst.valid       = true;
        dst.session_id  = session_id;
        dst.prefix_hash = h;
        dst.tokens.assign(seq_tokens, seq_tokens + ckpt_len);
        dst.last_tick   = ++tick_;
        return true;
    }

    // Evict the LRU checkpoint slot to reclaim physical KV pages under heavy memory pressure
    bool evict_lru(kernels::AttnStatePool* attn_pool, cudaStream_t stream) {
        std::lock_guard<std::mutex> lock(mu_);
        int lru = -1;
        for (int i = 0; i < num_slots_; ++i) {
            if (!entries_[static_cast<size_t>(i)].valid) continue;
            if (lru < 0 || entries_[static_cast<size_t>(i)].last_tick < entries_[static_cast<size_t>(lru)].last_tick) {
                lru = i;
            }
        }
        if (lru < 0) return false;
        Entry& e = entries_[static_cast<size_t>(lru)];
        if (attn_pool != nullptr) {
            kernels::attn_slot_reset(attn_pool, e.cache_slot, stream);
        }
        e.valid          = false;
        if (mtp_) mtp_->clear_checkpoint(e.cache_slot);
        e.has_head_mixed = false;
        e.tokens.clear();
        e.head_mixed.clear();
        return true;
    }

    // Skip the assistant generation header. A checkpoint there already
    // contains the current question, even when the template has a long footer.
    static int32_t find_system_or_turn_cut(const int32_t* tokens, int32_t start, int32_t end) noexcept {
        bool last_turn = true;
        for (int32_t i = end - 1; i >= start + 62; --i) {
            if (tokens[i] != kTokImEnd) continue;
            int32_t cut = i + 1;
            if (cut < end && tokens[cut] != kTokImStart) ++cut;
            const bool footer = last_turn && cut + 3 < end && tokens[cut] == kTokImStart &&
                                tokens[cut + 3] == kTokThinkStart;
            last_turn = false;
            if (!footer && cut >= start + 64 && end - cut >= 8) return cut;
        }
        return -1;
    }

    static int32_t checkpoint_cut(const int32_t* tokens, int32_t start, int32_t end) noexcept {
        const int32_t tc = find_system_or_turn_cut(tokens, start, end);
        if (tc >= start + 64 && (end < 768 || end - tc <= 256)) return tc;
        if (end < 768) return -1;
        const int32_t body = (end - 96) & ~(kKvPageSize - 1);
        return body >= start + 128 ? body : -1;
    }

private:
    struct Entry {
        int32_t              target_argmax  = -1;
        int                  cache_slot     = -1;
        bool                 valid          = false;
        bool                 has_head_mixed = false;
        uint64_t             last_tick      = 0;
        uint64_t             prefix_hash    = 0;
        std::string          session_id;
        std::vector<int32_t> tokens;
        std::vector<float>   head_mixed;
    };

    static uint64_t hash_prefix(const int32_t* toks, int32_t n) noexcept {
        uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(n);
        for (int32_t i = 0; i < n; ++i) {
            h ^= static_cast<uint32_t>(toks[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    NativeMtp*         mtp_ = nullptr;
    int                slot_begin_       = 0;
    int                num_slots_        = 0;
    uint64_t           tick_             = 0;
    uint64_t           total_hit_tokens_ = 0;
    mutable std::mutex mu_;
    std::vector<Entry> entries_;
};

} // namespace sf
#endif
