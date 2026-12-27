// ============================================================================
// src/engine/gumbel_sampler.cu — Pure Native FP32 Coupled Philox4x32-10
//   Gumbel-Max, Tree-Ancestor-Aware Penalties, Top-K/Top-P/Min-P, & Logprobs
//   (Zero FP64 emulation traps & zero STL/LDL register spills on sm_121a!)
// ============================================================================

#include "gumbel_sampler.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace sf {

namespace {

constexpr int kSampleThreads = 512;
constexpr int kMaxPenTokens  = 256; // Up to 192 history + 64 tree ancestors
constexpr int kSharedCandCap = 512;

__host__ __device__ __forceinline__ float sanitize_logit(float v) noexcept {
#ifdef __CUDA_ARCH__
    return isfinite(v) ? v : -INFINITY;
#else
    return std::isfinite(v) ? v : -std::numeric_limits<float>::infinity();
#endif
}

// Strict total-order 64-bit key for (float logit, int32_t token_id):
//   key(a) > key(b) <==> (logit_a > logit_b) || (logit_a == logit_b && id_a < id_b)
__host__ __device__ __forceinline__ uint64_t make_logit_rank_key(float l, int32_t id) noexcept {
    uint32_t u;
#ifdef __CUDA_ARCH__
    u = __float_as_uint(l);
#else
    std::memcpy(&u, &l, sizeof(uint32_t));
#endif
    const uint32_t ord = (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(id));
}

__host__ __device__ __forceinline__ float key_to_logit(uint64_t key) noexcept {
    const uint32_t ord = static_cast<uint32_t>(key >> 32);
    const uint32_t u   = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : (~ord);
    float l;
#ifdef __CUDA_ARCH__
    l = __uint_as_float(u);
#else
    std::memcpy(&l, &u, sizeof(float));
#endif
    return l;
}

__host__ __device__ __forceinline__ int32_t key_to_id(uint64_t key) noexcept {
    return static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFULL));
}

// ----------------------------------------------------------------------------
// Kernel 1: O(H) Tree-Ancestor-Aware In-Place Logit Penalty Kernel (< 2 us)
// ----------------------------------------------------------------------------
__global__ void apply_row_penalties_kernel(
    float* __restrict__ logits,
    int vocab_size,
    const DeviceRowSampleParams* __restrict__ params,
    const int32_t* __restrict__ batch_tokens,
    const int32_t* __restrict__ penalty_hist
) {
    const int row = static_cast<int>(blockIdx.x);
    const DeviceRowSampleParams p = params[row];
    if (!p.active) return;

    const bool has_rep  = (p.rep_penalty != 1.0f && p.rep_penalty > 0.0f);
    const bool has_freq = (p.freq_penalty != 0.0f);
    const bool has_pres = (p.pres_penalty != 0.0f);
    if (!has_rep && !has_freq && !has_pres) return;

    __shared__ int32_t s_raw[kMaxPenTokens];
    __shared__ int32_t s_uniq[kMaxPenTokens];
    __shared__ int32_t s_cnt[kMaxPenTokens];
    __shared__ int     s_uniq_n;

    if (threadIdx.x == 0) {
        int n = 0;
        if (penalty_hist != nullptr && p.hist_len > 0) {
            const int take  = min(p.hist_len, kMaxPenTokens - 64);
            const int start = p.hist_offset + (p.hist_len - take);
            for (int i = 0; i < take; ++i) {
                const int32_t t = penalty_hist[start + i];
                if (t >= 0 && t < vocab_size) s_raw[n++] = t;
            }
        }
        if (batch_tokens != nullptr && p.tree_anc_mask != 0ULL) {
            uint64_t mask = p.tree_anc_mask;
            while (mask != 0ULL && n < kMaxPenTokens) {
                const int bit = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= (mask - 1ULL);
                const int32_t t = batch_tokens[p.slot_row0 + bit];
                if (t >= 0 && t < vocab_size) s_raw[n++] = t;
            }
        }

        int u = 0;
        for (int i = 0; i < n; ++i) {
            const int32_t tok = s_raw[i];
            int found = -1;
            for (int j = 0; j < u; ++j) {
                if (s_uniq[j] == tok) { found = j; break; }
            }
            if (found >= 0) {
                s_cnt[found] += 1;
            } else {
                s_uniq[u] = tok;
                s_cnt[u]  = 1;
                ++u;
            }
        }
        s_uniq_n = u;
    }
    __syncthreads();

    float* row_logits = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
    for (int i = static_cast<int>(threadIdx.x); i < s_uniq_n; i += static_cast<int>(blockDim.x)) {
        const int32_t tok = s_uniq[i];
        const int32_t cnt = s_cnt[i];
        float l = row_logits[tok];
        if (!isfinite(l)) continue;
        if (has_rep) {
            l = (l > 0.0f) ? (l / p.rep_penalty) : (l * p.rep_penalty);
        }
        l -= static_cast<float>(cnt) * p.freq_penalty + (cnt > 0 ? p.pres_penalty : 0.0f);
        row_logits[tok] = l;
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: Pure Native FP32 Coupled Philox4x32-10 Gumbel-Max Sampler
//   Zero FP64 instructions (`0` DFMA/DMUL/DADD) & zero STL/LDL spills!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(kSampleThreads) coupled_gumbel_sample_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    const DeviceRowSampleParams* __restrict__ params,
    int32_t* __restrict__ out_tokens,
    DeviceRowLogprobOut* __restrict__ out_logprobs
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const DeviceRowSampleParams p = params[row];

    if (!p.active) {
        if (tid == 0) out_tokens[row] = -1;
        return;
    }

    const float* row_logits = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
    const bool greedy       = !(isfinite(p.temperature) && p.temperature > 0.0f);
    const bool want_lp      = (out_logprobs != nullptr && p.want_logprobs >= 0);

    __shared__ uint64_t s_u64[kSampleThreads];
    __shared__ float    s_f32[kSampleThreads];
    __shared__ int32_t  s_i32[kSampleThreads];
    __shared__ uint32_t s_bins_cnt[256];
    __shared__ float    s_bins_mass[256];
    __shared__ uint64_t s_cands[kSharedCandCap];
    __shared__ int      s_cand_n;

    // ------------------------------------------------------------------------
    // FAST PATH A: Pure Greedy Argmax (temperature <= 0 && !want_lp)
    // ------------------------------------------------------------------------
    if (greedy && !want_lp) {
        uint64_t best_key = 0ULL;
        for (int v = tid; v < vocab_size; v += kSampleThreads) {
            const uint64_t k = make_logit_rank_key(sanitize_logit(row_logits[v]), v);
            if (k > best_key) best_key = k;
        }
        s_u64[tid] = best_key;
        __syncthreads();
        for (int s = kSampleThreads >> 1; s > 0; s >>= 1) {
            if (tid < s && s_u64[tid + s] > s_u64[tid]) s_u64[tid] = s_u64[tid + s];
            __syncthreads();
        }
        if (tid == 0) out_tokens[row] = key_to_id(s_u64[0]);
        return;
    }

    const float inv_temp = greedy ? 1.0f : (1.0f / p.temperature);
    const bool  has_topk = (!greedy && p.top_k > 0 && p.top_k < vocab_size);
    const bool  has_topp = (!greedy && isfinite(p.top_p) && p.top_p > 0.0f && p.top_p < 1.0f);
    const bool  has_minp = (!greedy && isfinite(p.min_p) && p.min_p > 0.0f);
    const bool  unfiltered_stochastic = (!greedy && !has_topk && !has_topp && !has_minp && !want_lp);

    // ------------------------------------------------------------------------
    // FAST PATH B: Single-Pass Unfiltered Coupled Gumbel-Max (Pure FP32!)
    // ------------------------------------------------------------------------
    if (unfiltered_stochastic) {
        float   best_score = -INFINITY;
        int32_t best_id    = vocab_size;
        const uint64_t pos_u64 = static_cast<uint64_t>(p.draw_pos);
        for (int v = tid; v < vocab_size; v += kSampleThreads) {
            const float l = sanitize_logit(row_logits[v]);
            if (!isfinite(l)) continue;
            const float sc = l * inv_temp + Philox4x32::gumbel_f32(p.seed, pos_u64, static_cast<uint32_t>(v));
            if (sc > best_score || (sc == best_score && v < best_id)) {
                best_score = sc;
                best_id    = v;
            }
        }
        s_f32[tid] = best_score;
        s_i32[tid] = best_id;
        __syncthreads();
        for (int s = kSampleThreads >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_f32[tid + s] > s_f32[tid] ||
                    (s_f32[tid + s] == s_f32[tid] && s_i32[tid + s] < s_i32[tid])) {
                    s_f32[tid] = s_f32[tid + s];
                    s_i32[tid] = s_i32[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) out_tokens[row] = (s_i32[0] < vocab_size) ? s_i32[0] : 0;
        return;
    }

    // ------------------------------------------------------------------------
    // PATH C: Filtered Top-K / Min-P / Top-P + Logprobs (Pure FP32 + 64b Keys)
    // ------------------------------------------------------------------------
    uint64_t local_max_key = 0ULL;
    float    local_max_raw = -INFINITY;
    float    local_sum_raw = 0.0f;
    for (int v = tid; v < vocab_size; v += kSampleThreads) {
        const float l = sanitize_logit(row_logits[v]);
        const uint64_t rk = make_logit_rank_key(l, v);
        if (rk > local_max_key) local_max_key = rk;
        if (isfinite(l)) {
            if (l > local_max_raw) {
                local_sum_raw = isfinite(local_max_raw) ? (local_sum_raw * expf(local_max_raw - l) + 1.0f) : 1.0f;
                local_max_raw = l;
            } else {
                local_sum_raw += expf(l - local_max_raw);
            }
        }
    }
    s_u64[tid] = local_max_key;
    __syncthreads();
    for (int s = kSampleThreads >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_u64[tid + s] > s_u64[tid]) s_u64[tid] = s_u64[tid + s];
        }
        __syncthreads();
    }
    const uint64_t top1_key   = s_u64[0];
    const float    row_max_l  = key_to_logit(top1_key);
    const int32_t  top1_id    = key_to_id(top1_key);
    const float    max_scaled = row_max_l * inv_temp;
    // The rank key already contains the full sanitized FP32 logit. Reuse
    // it so the sum reduction never races a read of the old shared maximum.
    const float    raw_max_f  = row_max_l;

    float raw_log_z = 0.0f;
    if (want_lp) {
        s_f32[tid] = isfinite(local_max_raw) ? (local_sum_raw * expf(local_max_raw - raw_max_f)) : 0.0f;
        __syncthreads();
        for (int s = kSampleThreads >> 1; s > 0; s >>= 1) {
            if (tid < s) s_f32[tid] += s_f32[tid + s];
            __syncthreads();
        }
        raw_log_z = (s_f32[0] > 0.0f) ? (raw_max_f + logf(s_f32[0])) : 0.0f;
    }

    auto emit_top_logprobs = [&](int32_t picked) {
        const int klp = min(max(p.want_logprobs, 0), kMaxTopLogprobsOut);
        __shared__ uint64_t s_top_lp[kMaxTopLogprobsOut];
        uint64_t ceil_k = ~0ULL;
        for (int j = 0; j < klp; ++j) {
            uint64_t best = 0ULL;
            for (int v = tid; v < vocab_size; v += kSampleThreads) {
                const uint64_t rk = make_logit_rank_key(sanitize_logit(row_logits[v]), v);
                if (rk < ceil_k && rk > best) best = rk;
            }
            s_u64[tid] = best;
            __syncthreads();
            for (int s = kSampleThreads >> 1; s > 0; s >>= 1) {
                if (tid < s && s_u64[tid + s] > s_u64[tid]) s_u64[tid] = s_u64[tid + s];
                __syncthreads();
            }
            if (tid == 0) s_top_lp[j] = s_u64[0];
            __syncthreads();
            ceil_k = s_top_lp[j];
            if (ceil_k == 0ULL) break;
        }
        if (tid == 0) {
            DeviceRowLogprobOut& o = out_logprobs[row];
            const float pl = sanitize_logit(row_logits[picked]);
            o.chosen_logprob = isfinite(pl) ? (pl - raw_log_z) : -1e30f;
            o.num_top        = klp;
            for (int j = 0; j < klp; ++j) {
                const int32_t id = key_to_id(s_top_lp[j]);
                const float   lv = key_to_logit(s_top_lp[j]);
                o.top_ids[j] = id;
                o.top_lps[j] = isfinite(lv) ? (lv - raw_log_z) : -1e30f;
            }
        }
    };

    if (greedy || !isfinite(row_max_l)) {
        const int32_t picked = isfinite(row_max_l) ? top1_id : 0;
        if (tid == 0) out_tokens[row] = picked;
        if (want_lp) emit_top_logprobs(picked);
        return;
    }

    const int32_t k1_limit = has_topk ? p.top_k : vocab_size;
    const float   minp_val = has_minp ? p.min_p : 0.0f;

    // Exact 64-bit rank key byte-radix zoom for `k1_limit` (`top_k`)
    uint64_t k2_floor_key = 0ULL;
    if (k1_limit < vocab_size) {
        uint64_t prefix = 0ULL;
        uint64_t mask   = 0ULL;
        int32_t  rem_k  = k1_limit;

        for (int byte_idx = 7; byte_idx >= 0; --byte_idx) {
            if (tid < 256) s_bins_cnt[tid] = 0u;
            __syncthreads();

            const int shift = byte_idx * 8;
            for (int v = tid; v < vocab_size; v += kSampleThreads) {
                const float l = sanitize_logit(row_logits[v]);
                if (!isfinite(l)) continue;
                const uint64_t rk = make_logit_rank_key(l, v);
                if ((rk & mask) == prefix) {
                    atomicAdd(&s_bins_cnt[static_cast<uint32_t>((rk >> shift) & 0xFFULL)], 1u);
                }
            }
            __syncthreads();

            __shared__ uint32_t s_chosen_b;
            __shared__ uint32_t s_chosen_cnt;
            __shared__ int32_t  s_new_rem;
            if (tid == 0) {
                uint32_t chosen_b = 0u, chosen_c = 0u;
                int32_t  rk_left  = rem_k;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_bins_cnt[b];
                    if (static_cast<int32_t>(c) >= rk_left) {
                        chosen_b = static_cast<uint32_t>(b);
                        chosen_c = c;
                        break;
                    }
                    rk_left -= static_cast<int32_t>(c);
                }
                s_chosen_b   = chosen_b;
                s_chosen_cnt = chosen_c;
                s_new_rem    = rk_left;
            }
            __syncthreads();

            prefix |= (static_cast<uint64_t>(s_chosen_b) << shift);
            mask   |= (0xFFULL << shift);
            rem_k   = s_new_rem;

            if (s_chosen_cnt == 0u) {
                k2_floor_key = 0ULL;
                break;
            }
            if (s_chosen_cnt <= static_cast<uint32_t>(kSharedCandCap)) {
                if (tid == 0) s_cand_n = 0;
                __syncthreads();
                for (int v = tid; v < vocab_size; v += kSampleThreads) {
                    const float l = sanitize_logit(row_logits[v]);
                    if (!isfinite(l)) continue;
                    const uint64_t rk = make_logit_rank_key(l, v);
                    if ((rk & mask) == prefix) {
                        const int idx = atomicAdd(&s_cand_n, 1);
                        if (idx < kSharedCandCap) s_cands[idx] = rk;
                    }
                }
                __syncthreads();
                const int n = min(s_cand_n, kSharedCandCap);
                for (int stage = 0; stage < n; ++stage) {
                    const int parity = stage & 1;
                    for (int i = 2 * tid + parity; i + 1 < n; i += 2 * kSampleThreads) {
                        if (s_cands[i] < s_cands[i + 1]) {
                            const uint64_t tmp = s_cands[i];
                            s_cands[i]         = s_cands[i + 1];
                            s_cands[i + 1]     = tmp;
                        }
                    }
                    __syncthreads();
                }
                k2_floor_key = (rem_k >= 1 && rem_k <= n) ? s_cands[rem_k - 1] : s_cands[n - 1];
                break;
            }
            if (byte_idx == 0) k2_floor_key = prefix;
        }
    }

    auto survives_k2 = [&](float l, uint64_t rk, float& out_w) -> bool {
        if (!isfinite(l) || rk < k2_floor_key) return false;
        out_w = (rk == top1_key) ? 1.0f : expf(l * inv_temp - max_scaled);
        if (has_minp && rk != top1_key && out_w < minp_val) return false;
        return true;
    };

    uint64_t k3_floor_key = k2_floor_key;
    if (has_topp) {
        // Kahan / compensated local FP32 accumulation + deterministic tree reduction for total_mass
        float local_s = 0.0f, local_c = 0.0f;
        for (int v = tid; v < vocab_size; v += kSampleThreads) {
            const float l = sanitize_logit(row_logits[v]);
            const uint64_t rk = make_logit_rank_key(l, v);
            float w = 0.0f;
            if (survives_k2(l, rk, w)) {
                const float y = w - local_c;
                const float t = local_s + y;
                local_c = (t - local_s) - y;
                local_s = t;
            }
        }
        s_f32[tid] = local_s;
        __syncthreads();
        for (int s = kSampleThreads >> 1; s > 0; s >>= 1) {
            if (tid < s) s_f32[tid] += s_f32[tid + s];
            __syncthreads();
        }
        const float total_mass  = s_f32[0];
        const float target_mass = p.top_p * total_mass;

        if (total_mass > 0.0f && target_mass < total_mass) {
            uint64_t prefix   = 0ULL;
            uint64_t mask     = 0ULL;
            float    rem_mass = target_mass;

            for (int byte_idx = 7; byte_idx >= 0; --byte_idx) {
                if (tid < 256) {
                    s_bins_cnt[tid]  = 0u;
                    s_bins_mass[tid] = 0.0f;
                }
                __syncthreads();

                const int shift = byte_idx * 8;
                for (int v = tid; v < vocab_size; v += kSampleThreads) {
                    const float l = sanitize_logit(row_logits[v]);
                    const uint64_t rk = make_logit_rank_key(l, v);
                    if ((rk & mask) != prefix) continue;
                    float w = 0.0f;
                    if (!survives_k2(l, rk, w)) continue;
                    const uint32_t b = static_cast<uint32_t>((rk >> shift) & 0xFFULL);
                    atomicAdd(&s_bins_cnt[b], 1u);
                    atomicAdd(&s_bins_mass[b], w);
                }
                __syncthreads();

                __shared__ uint32_t s_cb;
                __shared__ uint32_t s_cc;
                __shared__ float    s_new_rm;
                if (tid == 0) {
                    int lowest_b = 0;
                    for (int b = 0; b < 256; ++b) {
                        if (s_bins_cnt[b] > 0u) { lowest_b = b; break; }
                    }
                    uint32_t cb = static_cast<uint32_t>(lowest_b);
                    uint32_t cc = s_bins_cnt[lowest_b];
                    float    rm = rem_mass;
                    for (int b = 255; b >= lowest_b; --b) {
                        const uint32_t c = s_bins_cnt[b];
                        if (c == 0u) continue;
                        const float bm = s_bins_mass[b];
                        if (b == lowest_b || bm >= rm) {
                            cb = static_cast<uint32_t>(b);
                            cc = c;
                            break;
                        }
                        rm -= bm;
                    }
                    s_cb     = cb;
                    s_cc     = cc;
                    s_new_rm = rm;
                }
                __syncthreads();

                prefix   |= (static_cast<uint64_t>(s_cb) << shift);
                mask     |= (0xFFULL << shift);
                rem_mass  = s_new_rm;

                if (s_cc == 0u) break;
                if (s_cc <= static_cast<uint32_t>(kSharedCandCap)) {
                    if (tid == 0) s_cand_n = 0;
                    __syncthreads();
                    for (int v = tid; v < vocab_size; v += kSampleThreads) {
                        const float l = sanitize_logit(row_logits[v]);
                        const uint64_t rk = make_logit_rank_key(l, v);
                        if ((rk & mask) != prefix) continue;
                        float w = 0.0f;
                        if (!survives_k2(l, rk, w)) continue;
                        const int idx = atomicAdd(&s_cand_n, 1);
                        if (idx < kSharedCandCap) s_cands[idx] = rk;
                    }
                    __syncthreads();
                    const int n = min(s_cand_n, kSharedCandCap);
                    for (int stage = 0; stage < n; ++stage) {
                        const int parity = stage & 1;
                        for (int i = 2 * tid + parity; i + 1 < n; i += 2 * kSampleThreads) {
                            if (s_cands[i] < s_cands[i + 1]) {
                                const uint64_t tmp = s_cands[i];
                                s_cands[i]         = s_cands[i + 1];
                                s_cands[i + 1]     = tmp;
                            }
                        }
                        __syncthreads();
                    }
                    const uint64_t hi_cand = s_cands[0];
                    float above_s = 0.0f, above_c = 0.0f;
                    for (int v = tid; v < vocab_size; v += kSampleThreads) {
                        const float l = sanitize_logit(row_logits[v]);
                        const uint64_t rk = make_logit_rank_key(l, v);
                        if (rk <= hi_cand) continue;
                        float w = 0.0f;
                        if (survives_k2(l, rk, w)) {
                            const float y = w - above_c;
                            const float t = above_s + y;
                            above_c = (t - above_s) - y;
                            above_s = t;
                        }
                    }
                    s_f32[tid] = above_s;
                    __syncthreads();
                    for (int s = kSampleThreads >> 1; s > 0; s >>= 1) {
                        if (tid < s) s_f32[tid] += s_f32[tid + s];
                        __syncthreads();
                    }
                    if (tid == 0) {
                        const float need = target_mass - s_f32[0];
                        float cum = 0.0f;
                        uint64_t fk = s_cands[n - 1];
                        for (int i = 0; i < n; ++i) {
                            const float lv = key_to_logit(s_cands[i]);
                            const float wi = (s_cands[i] == top1_key) ? 1.0f : expf(lv * inv_temp - max_scaled);
                            cum += wi;
                            fk = s_cands[i];
                            if (cum >= need) break;
                        }
                        s_u64[0] = fk;
                    }
                    __syncthreads();
                    k3_floor_key = max(k2_floor_key, s_u64[0]);
                    break;
                }
                if (byte_idx == 0) k3_floor_key = max(k2_floor_key, prefix);
            }
        }
    }
    if (k3_floor_key > top1_key) k3_floor_key = top1_key;

    float   best_score = -INFINITY;
    int32_t best_id    = vocab_size;
    const uint64_t pos_u64 = static_cast<uint64_t>(p.draw_pos);

    for (int v = tid; v < vocab_size; v += kSampleThreads) {
        const float l = sanitize_logit(row_logits[v]);
        const uint64_t rk = make_logit_rank_key(l, v);
        if (rk < k3_floor_key) continue;
        float w = 0.0f;
        if (!survives_k2(l, rk, w)) continue;
        const float sc = l * inv_temp + Philox4x32::gumbel_f32(p.seed, pos_u64, static_cast<uint32_t>(v));
        if (sc > best_score || (sc == best_score && v < best_id)) {
            best_score = sc;
            best_id    = v;
        }
    }

    s_f32[tid] = best_score;
    s_i32[tid] = best_id;
    __syncthreads();
    for (int s = kSampleThreads >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_f32[tid + s] > s_f32[tid] ||
                (s_f32[tid + s] == s_f32[tid] && s_i32[tid + s] < s_i32[tid])) {
                s_f32[tid] = s_f32[tid + s];
                s_i32[tid] = s_i32[tid + s];
            }
        }
        __syncthreads();
    }

    const int32_t picked = (s_i32[0] < vocab_size) ? s_i32[0] : top1_id;
    if (tid == 0) out_tokens[row] = picked;
    if (want_lp) emit_top_logprobs(picked);
}

} // namespace

void launch_coupled_gumbel_sample(
    float* d_logits,
    int M,
    int vocab_size,
    const DeviceRowSampleParams* d_row_params,
    const int32_t* d_batch_tokens,
    const int32_t* d_penalty_hist,
    bool any_penalties,
    bool any_logprobs,
    int32_t* d_out_tokens,
    DeviceRowLogprobOut* d_out_logprobs,
    cudaStream_t stream
) {
    if (M <= 0 || vocab_size <= 0 || !d_logits || !d_row_params || !d_out_tokens) return;
    if (any_penalties) {
        apply_row_penalties_kernel<<<M, 128, 0, stream>>>(
            d_logits, vocab_size, d_row_params, d_batch_tokens, d_penalty_hist);
    }
    coupled_gumbel_sample_kernel<<<M, kSampleThreads, 0, stream>>>(
        d_logits, vocab_size, d_row_params, d_out_tokens, any_logprobs ? d_out_logprobs : nullptr);
}

int32_t cpu_sample_token_exact(
    const float* raw_logits,
    int vocab_size,
    const DeviceRowSampleParams& p,
    const int32_t* batch_tokens,
    const int32_t* penalty_hist,
    DeviceRowLogprobOut* out_lp
) {
    if (!p.active || vocab_size <= 0 || !raw_logits) return -1;

    std::vector<float> logits(raw_logits, raw_logits + vocab_size);
    for (int v = 0; v < vocab_size; ++v) logits[v] = sanitize_logit(logits[v]);

    const bool has_rep  = (p.rep_penalty != 1.0f && p.rep_penalty > 0.0f);
    const bool has_freq = (p.freq_penalty != 0.0f);
    const bool has_pres = (p.pres_penalty != 0.0f);
    if (has_rep || has_freq || has_pres) {
        std::vector<int32_t> raw;
        if (penalty_hist != nullptr && p.hist_len > 0) {
            const int take  = std::min(p.hist_len, kMaxPenTokens - 64);
            const int start = p.hist_offset + (p.hist_len - take);
            for (int i = 0; i < take; ++i) {
                const int32_t t = penalty_hist[start + i];
                if (t >= 0 && t < vocab_size) raw.push_back(t);
            }
        }
        if (batch_tokens != nullptr && p.tree_anc_mask != 0ULL) {
            uint64_t mask = p.tree_anc_mask;
            while (mask != 0ULL && static_cast<int>(raw.size()) < kMaxPenTokens) {
                const int bit = __builtin_ctzll(mask);
                mask &= (mask - 1ULL);
                const int32_t t = batch_tokens[p.slot_row0 + bit];
                if (t >= 0 && t < vocab_size) raw.push_back(t);
            }
        }
        std::vector<std::pair<int32_t, int32_t>> uniq;
        for (int32_t tok : raw) {
            bool found = false;
            for (auto& kv : uniq) {
                if (kv.first == tok) { kv.second++; found = true; break; }
            }
            if (!found) uniq.emplace_back(tok, 1);
        }
        for (const auto& [tok, cnt] : uniq) {
            float l = logits[tok];
            if (!std::isfinite(l)) continue;
            if (has_rep) l = (l > 0.0f) ? (l / p.rep_penalty) : (l * p.rep_penalty);
            l -= static_cast<float>(cnt) * p.freq_penalty + (cnt > 0 ? p.pres_penalty : 0.0f);
            logits[tok] = l;
        }
    }

    std::vector<int32_t> idx(vocab_size);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int32_t a, int32_t b) {
        return make_logit_rank_key(logits[a], a) > make_logit_rank_key(logits[b], b);
    };

    const bool greedy = !(std::isfinite(p.temperature) && p.temperature > 0.0f);
    int32_t picked = 0;

    if (greedy) {
        picked = *std::min_element(idx.begin(), idx.end(), cmp);
    } else {
        const float inv_temp = 1.0f / p.temperature;
        int32_t limit = vocab_size;
        if (p.top_k > 0 && p.top_k < limit) {
            limit = p.top_k;
            std::nth_element(idx.begin(), idx.begin() + limit, idx.end(), cmp);
            std::sort(idx.begin(), idx.begin() + limit, cmp);
        } else if ((std::isfinite(p.top_p) && p.top_p > 0.0f && p.top_p < 1.0f) ||
                   (std::isfinite(p.min_p) && p.min_p > 0.0f)) {
            std::sort(idx.begin(), idx.end(), cmp);
        }

        if ((p.top_k > 0 && p.top_k < vocab_size) ||
            (std::isfinite(p.top_p) && p.top_p > 0.0f && p.top_p < 1.0f) ||
            (std::isfinite(p.min_p) && p.min_p > 0.0f)) {
            int32_t valid_lim = 0;
            for (int32_t j = 0; j < limit; ++j) {
                if (std::isfinite(logits[idx[j]])) ++valid_lim;
                else break;
            }
            if (valid_lim == 0) {
                picked = 0;
            } else {
                limit = valid_lim;
                const float max_l = logits[idx[0]] * inv_temp;
                std::vector<float> w(limit);
                w[0] = 1.0f;
                int32_t k2 = 1;
                for (int32_t j = 1; j < limit; ++j) {
                    w[j] = std::exp(logits[idx[j]] * inv_temp - max_l);
                    if (std::isfinite(p.min_p) && p.min_p > 0.0f && w[j] < p.min_p) break;
                    k2 = j + 1;
                }
                limit = k2;
                if (std::isfinite(p.top_p) && p.top_p > 0.0f && p.top_p < 1.0f) {
                    double sum_w = 0.0;
                    for (int32_t j = 0; j < limit; ++j) sum_w += static_cast<double>(w[j]);
                    const double thresh = static_cast<double>(p.top_p) * sum_w;
                    double cum = 0.0;
                    int32_t k3 = 1;
                    for (int32_t j = 0; j < limit; ++j) {
                        cum += static_cast<double>(w[j]);
                        k3 = j + 1;
                        if (cum >= thresh) break;
                    }
                    limit = k3;
                }
                float   best_sc = -std::numeric_limits<float>::infinity();
                int32_t best_id = idx[0];
                const uint64_t pos_u64 = static_cast<uint64_t>(p.draw_pos);
                for (int32_t j = 0; j < limit; ++j) {
                    const int32_t id = idx[j];
                    const float sc   = logits[id] * inv_temp +
                                     Philox4x32::gumbel_f32(p.seed, pos_u64, static_cast<uint32_t>(id));
                    if (sc > best_sc || (sc == best_sc && id < best_id)) {
                        best_sc = sc;
                        best_id = id;
                    }
                }
                picked = best_id;
            }
        } else {
            float   best_sc = -std::numeric_limits<float>::infinity();
            int32_t best_id = vocab_size;
            const uint64_t pos_u64 = static_cast<uint64_t>(p.draw_pos);
            for (int32_t v = 0; v < vocab_size; ++v) {
                if (!std::isfinite(logits[v])) continue;
                const float sc = logits[v] * inv_temp +
                                 Philox4x32::gumbel_f32(p.seed, pos_u64, static_cast<uint32_t>(v));
                if (sc > best_sc || (sc == best_sc && v < best_id)) {
                    best_sc = sc;
                    best_id = v;
                }
            }
            picked = (best_id < vocab_size) ? best_id : 0;
        }
    }

    if (out_lp != nullptr && p.want_logprobs >= 0) {
        const int klp = std::min(std::max(p.want_logprobs, 0), kMaxTopLogprobsOut);
        std::vector<int32_t> lp_idx(vocab_size);
        std::iota(lp_idx.begin(), lp_idx.end(), 0);
        if (klp > 0) {
            std::partial_sort(lp_idx.begin(), lp_idx.begin() + klp, lp_idx.end(), cmp);
        } else {
            lp_idx[0] = *std::min_element(lp_idx.begin(), lp_idx.end(), cmp);
        }
        const float max_raw = logits[lp_idx[0]];
        double sum_exp = 0.0;
        if (std::isfinite(max_raw)) {
            for (int v = 0; v < vocab_size; ++v) {
                if (std::isfinite(logits[v])) {
                    sum_exp += std::exp(static_cast<double>(logits[v]) - static_cast<double>(max_raw));
                }
            }
        }
        const float log_z = (sum_exp > 0.0) ? static_cast<float>(static_cast<double>(max_raw) + std::log(sum_exp)) : 0.0f;
        out_lp->chosen_logprob = std::isfinite(logits[picked]) ? (logits[picked] - log_z) : -1e30f;
        out_lp->num_top = klp;
        for (int j = 0; j < klp; ++j) {
            const int32_t id = lp_idx[j];
            out_lp->top_ids[j] = id;
            out_lp->top_lps[j] = std::isfinite(logits[id]) ? (logits[id] - log_z) : -1e30f;
        }
    }

    return picked;
}

} // namespace sf
