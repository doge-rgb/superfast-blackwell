// ============================================================================
// src/engine/engine.cpp — Superfast-Blackwell Master Inference Runtime,
//   Full-Model CUDA Graph Manager, Hybrid Speculative Tree Orchestrator,
//   Prefix Checkpoint Cache, and Continuous Multi-Stream Batching Scheduler
// ============================================================================

#include "sf_engine.hpp"
#include "../vision/tower.hpp"

#include "engine_kernels.cuh"
#include "sf_mtp.cuh"
#include "edit_drafter.hpp"
#include "../frontend/draft_hints.hpp"
#include "gumbel_sampler.cuh"
#include "prefix_cache.hpp"
#include "suffix_automaton.hpp"
#include "tree_planner.hpp"

#include "sf_gpu.hpp"
#ifdef SF_DIRECT
#include "sf_pdl.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <random>
#include <span>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sf {



namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point a, Clock::time_point b) noexcept {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Canonical decode/tree buckets supported by `EngineGpuBuffers` (M = 1..64)
constexpr auto kEngineCaptureBuckets = std::span{kCanonicalGraphBuckets}.first(
    std::upper_bound(kCanonicalGraphBuckets.begin(), kCanonicalGraphBuckets.end(), kMaxTreeNodes)
        - kCanonicalGraphBuckets.begin());
constexpr int kCaptureCount = kEngineCaptureBuckets.size();
static_assert(kEngineCaptureBuckets.back() == kMaxTreeNodes);

inline int bucket_index(int M) noexcept {
    for (size_t i = 0; i < kEngineCaptureBuckets.size(); ++i) {
        if (kEngineCaptureBuckets[i] == M) return static_cast<int>(i);
    }
    return -1;
}

inline int clamp_decode_bucket(int M) noexcept {
    for (int b : kEngineCaptureBuckets) {
        if (M <= b) return b;
    }
    return 64;
}

inline kernels::KvPrecision parse_kv_precision(const std::string& s) noexcept {
    if (s == "nvfp4") return kernels::KvPrecision::NVFP4;
    if (s == "fp8" || s == "e4m3" || s == "mxfp8") return kernels::KvPrecision::FP8;
    if (s == "bf16" || s == "fp16" || s == "f16")  return kernels::KvPrecision::BF16;
    return kernels::KvPrecision::INT8;
}

inline bool request_needs_full_logits(const SamplingParams& sp) noexcept {
    if (std::isfinite(sp.temperature) && sp.temperature > 0.0f) return true;
    if (sp.logprobs >= 0 || sp.transform) return true;
    if (sp.penalty_last_n > 0 &&
        ((sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) ||
         sp.frequency_penalty != 0.0f ||
         sp.presence_penalty != 0.0f)) {
        return true;
    }
    return false;
}

inline bool request_has_penalties(const SamplingParams& sp) noexcept {
    return sp.penalty_last_n > 0 &&
           ((sp.repetition_penalty != 1.0f && sp.repetition_penalty > 0.0f) ||
            sp.frequency_penalty != 0.0f ||
            sp.presence_penalty != 0.0f);
}

inline bool is_stop_token_id(int32_t tok, const GenerateRequest& req) noexcept {
    if (req.ignore_eos) return false;
    if (!req.stop_token_ids.empty()) {
        for (int32_t s : req.stop_token_ids) {
            if (s == tok) return true;
        }
        return false;
    }
    return (tok == kTokImEnd || tok == kTokEndOfText);
}

} // namespace

// ============================================================================
// Engine::Impl
// ============================================================================

struct Engine::Impl {
    enum class SlotPhase : uint8_t {
        Idle     = 0,
        Decoding = 1,
    };

    struct PendingJob {
        uint64_t                            request_id = 0;
        Clock::time_point                   submit_tp{};
        GenerateRequest                     req;
        std::function<void(GenerateResult)> on_done;
    };

    struct EditState {
        CopyPredictionDrafter copy;
        SkeletonSamIndex sam;
        TargetLogitRecycler recycler;
        size_t start = 0;
        size_t indexed = 0;
    };

    struct ActiveSlot {
        int                                 slot_id        = 0;
        SlotPhase                           phase          = SlotPhase::Idle;
        uint64_t                            request_id     = 0;
        GenerateRequest                     req;
        DraftContext                        draft_context;
        std::function<void(GenerateResult)> on_done;
        GenerateResult                      res;

        Clock::time_point                   submit_tp{};
        Clock::time_point                   admit_tp{};
        Clock::time_point                   first_tok_tp{};
        bool                                has_first_tok  = false;
        bool                                cancelled      = false;

        std::vector<int32_t>                seq_tokens;      // Committed tokens [0 .. committed_len - 1]
        int32_t                             committed_len          = 0;
        int32_t                             pending_anchor         = 0; // Token sitting at `committed_len` (already emitted!)
        int32_t                             decode_accepted_tokens = 0; // Sum of `num_accepted_tokens` across `decode_steps`
        uint64_t                            effective_seed         = 0;

        SuffixAutomaton                     suffix{3, 64, 131072};
        bool                                suffix_ready = false;
        std::unique_ptr<EditState>           edits;
        NeuralAcceptance                    neural;
        bool                                try_long = false;
        SpecTreePlan                        step_plan{};
        int                                 batch_row0     = 0;
    };

    EngineConfig                        cfg_{};
    std::atomic<bool>                   loaded_{false};
    std::atomic<bool>                   stop_sched_{false};

    // Pack, device weights, workspaces, & KV/GDN pool
    BasaltPack                          pack_;
    ModelWeights                        weights_;
    NativeMtp                           mtp_;
    std::shared_ptr<const std::vector<uint8_t>> default_sam_literals_;
    int tree_policy_ = 0;
    int steering_ = 0, single_k_ = 16, single_keep_ = 4, long_mode_ = 0;

    DraftShape draft_shape(int count, int width, int compact, bool steer) const {
        return {count, width, compact, count == 1 ? single_k_ : kDfTopK,
                count == 1 ? single_keep_ : 4, steer ? steering_ : 0};
    }
    int                                 mtp_depth_ = 2;
    kernels::GemmWeightCache*           gemm_cache_     = nullptr;
    void*                               gemm_ws_        = nullptr;
    size_t                              gemm_ws_bytes_  = 0;
    kernels::AttnStatePool*             attn_pool_      = nullptr;
    EngineGpuBuffers                    gpu_buf_{};
    size_t                              eng_ws_bytes_   = 0;
    cudaStream_t                        stream_         = nullptr;

    int                                 active_slots_   = 1;
    int                                 cache_slots_    = 0;
    int                                 total_slots_    = 1;
    int                                 prefill_chunk_  = 4096;

    // Sampler GPU/pinned buffers (up to kMaxTreeNodes = 64 rows, penalty history 256/row)
    DeviceRowSampleParams*              d_sample_params_ = nullptr;
    DeviceRowSampleParams*              h_sample_params_ = nullptr;
    DeviceRowLogprobOut*                d_sample_lps_    = nullptr;
    DeviceRowLogprobOut*                h_sample_lps_    = nullptr;
    int32_t*                            d_penalty_hist_  = nullptr;
    int32_t*                            h_penalty_hist_  = nullptr;
    static constexpr int                kMaxPenHistFlat  = kMaxTreeNodes * 256;

    // Bank zero stays bound to the prefill workspace. Decode rotates four
    // independent sets of mapped inputs and lazily caches their graphs.
#ifdef SF_DIRECT
    static constexpr int kBanks = 5;
    struct alignas(128) Control {
        DecodeStepMetaBlob meta;
        DraftBatchInput draft;
        int32_t past[kMaxBatchRunning + 32];
        int32_t accepted[kMaxTreeNodes];
        kernels::CommitSlice slices[kMaxBatchRunning];
        DeviceRowSampleParams params[kMaxTreeNodes];
        int32_t penalties[kMaxPenHistFlat];
    };
    Control *controls_ = nullptr, *device_controls_ = nullptr;
    uint64_t retired_[4]{};
    unsigned step_ = 0;
    std::unordered_map<unsigned, cudaGraphExec_t> commits_;
    std::unordered_map<unsigned, cudaGraphExec_t> commits_prereq_;
    std::unordered_map<unsigned, cudaGraphExec_t> commits_async_;
    struct Binding {
        Impl& engine;
        EngineGpuBuffers saved;
        Binding(Impl& e, unsigned index) : engine(e), saved(e.gpu_buf_) {
            e.bank_ = 1 + index;
            auto& b = e.gpu_buf_;
            auto& h = e.controls_[index];
            auto& d = e.device_controls_[index];
            b.h_meta_pinned = &h.meta;
            b.d_meta = &d.meta;
            b.h_draft = &h.draft;
            b.d_draft = &d.draft;
            b.h_past_pinned = h.past;
            b.d_past_lens = d.past;
            b.h_accepted_pin = h.accepted;
            b.d_accepted_idx = d.accepted;
        }
        ~Binding() {
            engine.gpu_buf_ = saved;
            engine.bank_ = 0;
        }
    };
#else
    static constexpr int kBanks = 1;
#endif
    unsigned bank_ = 0;
    cudaGraphExec_t                     target_graphs_[kBanks * kCaptureCount][8]{};
    bool                                target_graph_tried_[kBanks * kCaptureCount][8]{};
    std::vector<cudaGraphExec_t>        df2_graphs_;
    std::vector<uint8_t>                df2_graph_tried_;
    std::unordered_map<uint64_t, cudaGraphExec_t> df2_fused_graphs_;
    std::atomic<int32_t>                captured_target_cnt_{0};
    std::atomic<int32_t>                captured_df2_cnt_{0};

    // Speculative planners, prefix cache, & multi-turn suffix pool
    PrefixCheckpointCache               prefix_cache_;
    SessionSuffixPool                   suffix_pool_{48};
    AdaptiveBucketCosts                 bucket_costs_{};

    // Scheduler queue & active slots
    mutable std::mutex                  gpu_step_mu_;
    mutable std::mutex                  queue_mu_;
    std::condition_variable             queue_cv_;
    std::deque<PendingJob>              pending_queue_;
    std::unordered_set<uint64_t>        cancelled_ids_;
    std::vector<ActiveSlot>             slots_;
    std::thread                         sched_thread_;
    std::atomic<uint64_t>               next_req_id_{1};

    // Live Telemetry & History
    double                              load_time_ms_         = 0.0;
    double                              kv_pool_gib_          = 0.0;
    std::atomic<int32_t>                in_flight_{0};
    std::atomic<int32_t>                preparing_reqs_{0};
    std::atomic<int32_t>                active_decode_cnt_{0};
    std::atomic<int64_t>                kv_capacity_tokens_{0};
    std::atomic<int64_t>                kv_used_tokens_{0};
    std::atomic<uint64_t>               total_requests_{0};
    std::atomic<uint64_t>               total_prompt_toks_{0};
    std::atomic<uint64_t>               total_gen_toks_{0};
    std::atomic<uint64_t>               total_decode_steps_{0};
    std::atomic<uint64_t>               total_decode_accepted_toks_{0};
    std::atomic<uint64_t>               total_draft_offered_{0};
    std::atomic<uint64_t>               total_draft_accepted_{0};
    std::atomic<double>                 live_decode_tps_{0.0};
    std::atomic<double>                 peak_decode_tps_{0.0};
    std::atomic<double>                 last_prefill_tps_{0.0};

    mutable std::mutex                  telemetry_mu_;
    std::deque<double>                  history_tok_s_;
    std::deque<RequestMonitorEntry>     recent_requests_;
    std::deque<DecodeTrace>             decode_trace_;
    Clock::time_point                   last_tps_tick_{};
    uint64_t                            last_tick_gen_toks_ = 0;

    ~Impl() { shutdown(); }

    // ------------------------------------------------------------------------
    // Initialization & Teardown
    // ------------------------------------------------------------------------
    bool load(const EngineConfig& cfg, std::string* err_out) {
        shutdown();
        const auto t_load0 = Clock::now();
        cfg_ = cfg;
        cfg_.spec_max_chain = std::clamp(cfg_.spec_max_chain, 1, kMaxSpecTreeNodes - 1);
        cfg_.max_context = std::clamp<int>(cfg_.max_context, 1, 1048576);
        if (cfg_.kv_pool_tokens <= 0) cfg_.kv_pool_tokens = cfg_.max_context;

        auto fail = [&](const std::string& msg) -> bool {
            if (err_out) *err_out = msg;
            if (cfg_.verbose) std::fprintf(stderr, "[superfast] Engine::load failed: %s\n", msg.c_str());
            shutdown();
            return false;
        };

        cudaError_t rc = cudaSetDevice(cfg_.device_id);
        if (rc != cudaSuccess) {
            return fail(std::string("cudaSetDevice failed: ") + cudaGetErrorString(rc));
        }

        int hi_prio = 0, lo_prio = 0;
        cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
        rc = cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, hi_prio);
        if (rc != cudaSuccess) {
            return fail(std::string("cudaStreamCreateWithPriority failed: ") + cudaGetErrorString(rc));
        }


        // 1. Zero-copy / UMA load of `.basalt` pack & bind all 40L + DFlash2 device weight views
        std::string perr;
        PackOpenOptions popts{};
        popts.map_to_gpu       = true;
        popts.prefault_weights = false;
        popts.include_vision   = false;
        if (cfg_.mtp_window < 0) return fail("mtp_window must be non-negative");
        if (const char* v = std::getenv("SF_HYBRID_MTP")) cfg_.hybrid_mtp = !std::strcmp(v, "1");
        const auto setting = [](const char* name, int fallback) {
            const char* value = std::getenv(name);
            return value ? std::atoi(value) : fallback;
        };
        tree_policy_ = std::clamp(setting("SF_TREE_POLICY", 2), 0, 2);
        steering_ = cfg_.drafter == DrafterMode::Hybrid && cfg_.spec_tree_budget > 1
            ? std::clamp(setting("SF_MTP_QUARTERS", cfg_.hybrid_mtp ? 3 : 0), 0, 4) : 0;
        cfg_.hybrid_mtp = steering_ != 0;
        single_k_ = setting("SF_DF_K", 32) == 32 ? 32 : 16;
        single_keep_ = setting("SF_DF_KEEP", 8) == 8 ? 8 : 4;
        long_mode_ = std::clamp(setting("SF_DF_LONG", 0), 0, 2);
        popts.include_mtp = cfg_.drafter == DrafterMode::Mtp ||
            (cfg_.drafter == DrafterMode::Hybrid && cfg_.hybrid_mtp);
        // Parse the tokenizer once for native callers, overlapping the slab upload.
        std::future<std::shared_ptr<const std::vector<uint8_t>>> literals;
        if (cfg_.drafter == DrafterMode::Hybrid || cfg_.drafter == DrafterMode::Suffix) {
            literals = std::async(std::launch::async, [path = cfg_.model_path] {
                Tokenizer tok;
                std::string why;
                return tok.load_from_pack(path, why) ? build_sam_literals(tok) : nullptr;
            });
        }
        if (!pack_.open(cfg_.model_path, perr, popts)) {
            return fail("BasaltPack::open failed: " + perr);
        }
        if (!weights_.bind(pack_, perr)) {
            return fail("ModelWeights::bind failed: " + perr);
        }

        default_sam_literals_ = literals.valid() ? literals.get() : nullptr;
        if (cfg_.hybrid_mtp && (!pack_.find_section("mtp/experts") || !pack_.find_section("mtp/dense"))) {
            cfg_.hybrid_mtp = false;
            steering_ = 0;
        }
        if (cfg_.hybrid_mtp || cfg_.drafter == DrafterMode::Mtp) {
            const int window = cfg_.hybrid_mtp ? std::min(4096, cfg_.max_context)
                : cfg_.mtp_window ? std::min(cfg_.mtp_window, cfg_.max_context) : cfg_.max_context;
            if (!mtp_.init(pack_, weights_, window, stream_, perr))
                return fail("Native MTP initialization failed: " + perr);
            if (cfg_.drafter == DrafterMode::Mtp) weights_.dflash2.loaded = false;
            mtp_depth_ = 2;
            if (const char* d = std::getenv("SF_MTP_DEPTH"))
                mtp_depth_ = std::clamp(std::atoi(d), 1, NativeMtp::kMaxDepth);
        }

        // 2. Initialize GEMM / MoE workspace & optional Tensor Core repacked weight cache
        prefill_chunk_ = std::clamp<int>(cfg_.prefill_chunk_size, 256, 4096);
        if (!kernels::gemm_init_workspace(weights_, prefill_chunk_, &gemm_cache_, &gemm_ws_, &gemm_ws_bytes_, stream_,
                                          !cfg_.scalar_order)) {
            return fail("gemm_init_workspace failed");
        }

        if (mtp_.enabled()) mtp_.attach(gemm_cache_, gemm_ws_);

        // 3. Size active slots + dedicated prefix-cache checkpoint slots within unified memory headroom
        active_slots_ = std::clamp<int>(cfg_.max_running, 1, kMaxBatchRunning);
        cache_slots_  = cfg_.enable_prefix_cache ? 32 : 0;
        // Keep total slots comfortable inside unified RAM alongside 33.1 GiB model
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            // On an integrated GPU, cudaMemGetInfo may omit Linux's
            // reclaimable file cache, including the already uploaded pack.
            // Use the host estimate only when CPU and GPU share physical RAM.
            int integrated = 0;
            if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, cfg_.device_id) == cudaSuccess &&
                integrated) {
                if (auto* mem = std::fopen("/proc/meminfo", "r")) {
                    char line[256];
                    size_t kib = 0;
                    while (std::fgets(line, sizeof(line), mem)) {
                        if (std::sscanf(line, "MemAvailable: %zu kB", &kib) == 1) {
                            free_b = std::min(total_b, kib * 1024);
                            break;
                        }
                    }
                    std::fclose(mem);
                }
            }
            const size_t reserve_b = static_cast<size_t>(std::max<int32_t>(cfg_.vram_reserve_mib, 4096)) << 20;
            // Budget the page pool, COW headroom and activation scratch before
            // sizing optional snapshots. Preserve the requested concurrency.
            const size_t token_bytes = parse_kv_precision(cfg_.kv_dtype) == kernels::KvPrecision::BF16
                                     ? 22 * 1024 : (cfg_.kv_dtype == "nvfp4" ? 7 : 12) * 1024;
            const size_t pages_b = (size_t(std::max(cfg_.kv_pool_tokens, 65536)) +
                                    (257 + 2 * (active_slots_ + cache_slots_)) * kKvPageSize) * token_bytes;
            const size_t fixed_b = reserve_b + pages_b + (3ULL << 30);
            const size_t usable_b = free_b > fixed_b ? free_b - fixed_b : 0;
            // Each slot's fixed GDN+DFlash2+PLE footprint is ~66 MiB
            const int max_affordable_slots = static_cast<int>(usable_b / (72ULL << 20));
            if (active_slots_ + cache_slots_ > max_affordable_slots) {
                cache_slots_ = std::max(0, std::min(cache_slots_, max_affordable_slots - active_slots_));
                if (active_slots_ > max_affordable_slots)
                    return fail("insufficient memory for requested KV pool, active slots and reserve (" +
                                std::to_string(free_b >> 20) + " MiB available, " +
                                std::to_string((fixed_b >> 20) + 72 * active_slots_) + " MiB required)");
            }
        }
        total_slots_ = active_slots_ + cache_slots_;

        kernels::AttnPoolConfig acfg{};
        acfg.max_slots      = total_slots_;
        acfg.max_context    = std::clamp<int>(cfg_.max_context, 4096, 1048576);
        acfg.kv_pool_tokens = cfg_.kv_pool_tokens;
        acfg.max_tree_nodes = kMaxTreeNodes;
        acfg.vision = cfg_.vision_dynamic;
        acfg.kv_precision   = parse_kv_precision(cfg_.kv_dtype);
        if (!kernels::attn_pool_create(acfg, &attn_pool_, perr)) {
            return fail("attn_pool_create failed: " + perr);
        }

        kv_pool_gib_ = static_cast<double>(kernels::attn_pool_allocated_bytes(attn_pool_)) / (1ULL << 30);
        kv_capacity_tokens_.store(kernels::attn_pool_capacity_tokens(attn_pool_),
                                  std::memory_order_relaxed);

        // 4. Allocate Engine activation, DFlash2, & Coupled Gumbel-Max sampler workspaces
        char ebuf[256]{};
        if (!alloc_engine_gpu_buffers(prefill_chunk_, total_slots_, gpu_buf_, &eng_ws_bytes_, ebuf, sizeof(ebuf))) {
            return fail(ebuf);
        }
        gpu_buf_.mtp = mtp_.enabled() ? &mtp_ : nullptr;
        gpu_buf_.mtp_residuals = mtp_.enabled();
        if (!alloc_sampler_buffers()) {
            return fail("alloc_sampler_buffers failed");
        }


#ifdef SF_DIRECT
        void* alias = nullptr;
        if (total_slots_ > kMaxBatchRunning + 32 ||
            cudaHostAlloc(&controls_, sizeof(Control)*4, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&alias, controls_, 0) != cudaSuccess)
            return fail("mapped decode input allocation failed");
        device_controls_ = static_cast<Control*>(alias);
        for (unsigned i=0; i<4; ++i) std::construct_at(controls_ + i);
        step_ = 0;
        std::fill_n(retired_, 4, 0);
#endif
        // 5. Initialize Prefix Cache & Active Slot Table
        prefix_cache_.init(active_slots_, cache_slots_, gpu_buf_.mtp);
        slots_.resize(static_cast<size_t>(active_slots_));
        for (int i = 0; i < active_slots_; ++i) {
            slots_[static_cast<size_t>(i)].slot_id = i;
        }
        df2_graphs_.assign(kBanks*DraftShape::capacity, nullptr);
        df2_graph_tried_.assign(kBanks*DraftShape::capacity, 0u);

        bucket_costs_ = {};
        // 6. Warmup & Pre-Capture Full-Model CUDA Graphs (40-layer Target + 5-layer DFlash2)
        if (cfg_.enable_cuda_graphs && cfg_.warmup_graphs) {
            warmup_cuda_graphs();
        }

        load_time_ms_ = elapsed_ms(t_load0, Clock::now());
        last_tps_tick_ = Clock::now();
        last_tick_gen_toks_ = 0;

        stop_sched_.store(false, std::memory_order_release);
        loaded_.store(true, std::memory_order_release);
        sched_thread_ = std::thread([this] { scheduler_loop(); });

        if (cfg_.verbose) {
            std::fprintf(stderr,
                "[superfast] Loaded %s in %.2f s (pack=%.2f GiB, kv+state=%.2f GiB, ws=%.2f GiB, "
                "slots=%d+%d cache, graphs=%d target + %d df2)\n",
                cfg_.model_alias.c_str(),
                load_time_ms_ / 1000.0,
                static_cast<double>(pack_.file_bytes()) / (1024.0 * 1024.0 * 1024.0),
                kv_pool_gib_,
                static_cast<double>(gemm_ws_bytes_ + eng_ws_bytes_) / (1024.0 * 1024.0 * 1024.0),
                active_slots_, cache_slots_,
                captured_target_cnt_.load(), captured_df2_cnt_.load());
        }
        return true;
    }

    void shutdown() {
        stop_sched_.store(true, std::memory_order_release);
        queue_cv_.notify_all();
        if (sched_thread_.joinable()) {
            sched_thread_.join();
        }
        loaded_.store(false, std::memory_order_release);

        if (stream_) (void)cudaStreamSynchronize(stream_);

        for (int b = 0; b < kBanks * kCaptureCount; ++b) {
            for (int f = 0; f < 8; ++f) {
                if (target_graphs_[b][f] != nullptr) {
                    cudaGraphExecDestroy(target_graphs_[b][f]);
                    target_graphs_[b][f] = nullptr;
                }
                target_graph_tried_[b][f] = false;
            }
        }
        for (cudaGraphExec_t& g : df2_graphs_) {
            if (g != nullptr) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
        df2_graphs_.clear();
        df2_graph_tried_.clear();
        for (auto& [key, g] : df2_fused_graphs_) {
            if (g != nullptr) cudaGraphExecDestroy(g);
        }
        df2_fused_graphs_.clear();
        captured_target_cnt_.store(0);
        captured_df2_cnt_.store(0);

#ifdef SF_DIRECT
        for (auto& [key, graph] : commits_) cudaGraphExecDestroy(graph);
        commits_.clear();
        for (auto& [key, graph] : commits_prereq_) cudaGraphExecDestroy(graph);
        commits_prereq_.clear();
        for (auto& [key, graph] : commits_async_) cudaGraphExecDestroy(graph);
        commits_async_.clear();
        if (controls_) cudaFreeHost(controls_);
        controls_ = device_controls_ = nullptr;
#endif
        mtp_.shutdown();
        free_sampler_buffers();
        free_engine_gpu_buffers(gpu_buf_);

        if (attn_pool_) {
            kernels::attn_pool_destroy(attn_pool_);
            attn_pool_ = nullptr;
        }
        if (gemm_cache_ || gemm_ws_) {
            kernels::gemm_free_workspace(gemm_cache_, gemm_ws_);
            gemm_cache_    = nullptr;
            gemm_ws_       = nullptr;
            gemm_ws_bytes_ = 0;
        }
        weights_.release();
        pack_.close();

        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        slots_.clear();
        pending_queue_.clear();
        cancelled_ids_.clear();
    }

    bool alloc_sampler_buffers() {
        const size_t pb = static_cast<size_t>(kMaxTreeNodes) * sizeof(DeviceRowSampleParams);
        const size_t lb = static_cast<size_t>(kMaxTreeNodes) * sizeof(DeviceRowLogprobOut);
        const size_t hb = static_cast<size_t>(kMaxPenHistFlat) * sizeof(int32_t);
        bool ok =
            cudaMalloc(reinterpret_cast<void**>(&d_sample_params_), pb) == cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&h_sample_params_), pb, cudaHostAllocDefault) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&d_sample_lps_), lb) == cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&h_sample_lps_), lb, cudaHostAllocDefault) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&d_penalty_hist_), hb) == cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&h_penalty_hist_), hb, cudaHostAllocDefault) == cudaSuccess;
        if (!ok) {
            (void)cudaGetLastError();
            free_sampler_buffers();
            return false;
        }
        eng_ws_bytes_ += pb + lb + hb;
        return true;
    }

    void free_sampler_buffers() {
        if (d_sample_params_) { cudaFree(d_sample_params_); d_sample_params_ = nullptr; }
        if (h_sample_params_) { cudaFreeHost(h_sample_params_); h_sample_params_ = nullptr; }
        if (d_sample_lps_)    { cudaFree(d_sample_lps_); d_sample_lps_ = nullptr; }
        if (h_sample_lps_)    { cudaFreeHost(h_sample_lps_); h_sample_lps_ = nullptr; }
        if (d_penalty_hist_)  { cudaFree(d_penalty_hist_); d_penalty_hist_ = nullptr; }
        if (h_penalty_hist_)  { cudaFreeHost(h_penalty_hist_); h_penalty_hist_ = nullptr; }
    }

    // ------------------------------------------------------------------------
    // Static CUDA Graph Capture & Replay
    // ------------------------------------------------------------------------
    void prepare_dummy_decode_meta(int M) {
        DecodeStepMetaBlob& hm = *gpu_buf_.h_meta_pinned;
        hm = DecodeStepMetaBlob{};
        for (int m = 0; m < M; ++m) {
            hm.token_ids[m]  = 0;
            hm.slots[m]      = 0;
            hm.positions[m]  = -1; // Safe padded no-op row: zero state mutation during dummy warmup!
            hm.parent_idx[m] = -1;
            hm.tree_mask[m]  = (m < 64) ? (1ULL << m) : 0ULL;
            hm.prev2_ids[2 * m]     = -1;
            hm.prev2_ids[2 * m + 1] = -1;
            hm.active_row[m] = 0u;
        }
        cudaMemcpyAsync(gpu_buf_.d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, stream_);
    }

    cudaGraphExec_t get_or_capture_target_graph(int M, bool full_logits, bool roots = false, bool all_dense = false) {
        if (!cfg_.enable_cuda_graphs) return nullptr;
        const int bucket = bucket_index(M);
        if (bucket < 0) return nullptr;
        const int bidx = kCaptureCount * bank_ + bucket;
        const int fidx = (full_logits ? 1 : 0) | (roots ? 2 : 0) | (all_dense ? 4 : 0);
        if (target_graphs_[bidx][fidx] != nullptr) return target_graphs_[bidx][fidx];
        if (target_graph_tried_[bidx][fidx]) return nullptr;
        target_graph_tried_[bidx][fidx] = true;

        cudaStreamSynchronize(stream_);
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        const cudaError_t emitted = emit_target_decode_forward(
            weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_,
            M, full_logits, weights_.dflash2.loaded, stream_, roots, cfg_.scalar_order, /*capture=*/true, all_dense);
        const cudaError_t ce = cudaStreamEndCapture(stream_, &graph);
        if (emitted != cudaSuccess || ce != cudaSuccess || graph == nullptr) {
            if (graph) cudaGraphDestroy(graph);
            (void)cudaGetLastError();
            return nullptr;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        cudaGraphDestroy(graph);
        if (ie != cudaSuccess || exec == nullptr) {
            if (exec) cudaGraphExecDestroy(exec);
            (void)cudaGetLastError();
            return nullptr;
        }
        (void)cudaGraphUpload(exec, stream_);
        cudaStreamSynchronize(stream_);
        target_graphs_[bidx][fidx] = exec;
        captured_target_cnt_.fetch_add(1, std::memory_order_relaxed);
        return exec;
    }

    cudaGraphExec_t get_or_capture_df2_graph(DraftShape shape) {
        const size_t idx = bank_*DraftShape::capacity + shape.index();
        if (!cfg_.enable_cuda_graphs || !weights_.dflash2.loaded ||
            idx >= df2_graphs_.size()) {
            return nullptr;
        }
        const bool fused_mtp = (shape.mtp_pending > 0);
        const uint64_t fkey = (uint64_t(idx) << 8) | uint64_t(shape.mtp_pending & 0xFF);
        if (fused_mtp) {
            auto it = df2_fused_graphs_.find(fkey);
            if (it != df2_fused_graphs_.end()) return it->second;
            df2_fused_graphs_.emplace(fkey, nullptr);
        } else {
            if (df2_graphs_[idx] != nullptr) {
                return df2_graphs_[idx];
            }
            if (df2_graph_tried_[idx] != 0u) {
                return nullptr;
            }
            df2_graph_tried_[idx] = 1u;
        }

        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        const cudaError_t emitted = emit_dflash2_draft_forward(
            weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_, shape, stream_, /*capture=*/true);
        const cudaError_t ce = cudaStreamEndCapture(stream_, &graph);
        if (emitted != cudaSuccess || ce != cudaSuccess || graph == nullptr) {
            if (graph) cudaGraphDestroy(graph);
            (void)cudaGetLastError();
            return nullptr;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        cudaGraphDestroy(graph);
        if (ie != cudaSuccess || exec == nullptr) {
            if (exec) cudaGraphExecDestroy(exec);
            (void)cudaGetLastError();
            return nullptr;
        }
        (void)cudaGraphUpload(exec, stream_);
        if (fused_mtp) df2_fused_graphs_[fkey] = exec;
        else           df2_graphs_[idx] = exec;
        captured_df2_cnt_.fetch_add(1, std::memory_order_relaxed);
        return exec;
    }

    void warmup_cuda_graphs() {
        // 1. Run eager dry-run passes first so any kernel-level `cudaFuncSetAttribute`
        //    (e.g. dynamic shared memory opt-in) happens outside stream capture!
        prepare_dummy_decode_meta(24);
        emit_target_decode_forward(weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_, 1,  false, weights_.dflash2.loaded, stream_, false, cfg_.scalar_order);
        emit_target_decode_forward(weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_, 16, true,  weights_.dflash2.loaded, stream_, false, cfg_.scalar_order);
        if (weights_.dflash2.loaded) {
            gpu_buf_.h_draft->tokens[0] = kTokImStart;
            cudaMemcpyAsync(gpu_buf_.d_draft, gpu_buf_.h_draft, sizeof(DraftBatchInput),
                            cudaMemcpyHostToDevice, stream_);
            emit_dflash2_draft_forward(weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_,
                                       {1, kDfBlockSize, weights_.draft_vocab.enabled() ? 1 : 0}, stream_);
        }
        kernels::attn_slot_reset(attn_pool_, 0, stream_);
        zero_slot_ple_history(gpu_buf_, 0, stream_);
        cudaStreamSynchronize(stream_);

        // Direct decode rotates through four control banks. Each tape binds
        // its own control addresses. Bank zero is used by prompt tails.
#ifdef SF_DIRECT
        for (int index = 0; index < kBanks - 1; ++index) {
            Binding binding(*this, index);
            for (int b : {4, 5, 6, 8, 48, 64}) (void)get_or_capture_target_graph(b, false, false, true);
            if (weights_.dflash2.loaded) (void)get_or_capture_df2_graph(draft_shape(1, kDfBlockSize, 1, true));
        }
#else
        for (int b : {1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64}) {
            (void)get_or_capture_target_graph(b, /*full_logits=*/false, false, true);
        }
        for (int b : {1, 16, 24}) {
            (void)get_or_capture_target_graph(b, /*full_logits=*/true, false, true);
        }
        for (int b : {2, 4, 8, 16, 32, 64}) {
            if (active_slots_ >= b || b <= 8) (void)get_or_capture_target_graph(b, false, true, true);
        }
        if (weights_.dflash2.loaded) {
            (void)get_or_capture_df2_graph(draft_shape(1, kDfBlockSize, 0, true));
            (void)get_or_capture_df2_graph(draft_shape(1, kDfBlockSize, 1, true));
        }
#endif
        cudaStreamSynchronize(stream_);
    }

    void run_target_forward_bucket(int M_bucket, bool full_logits, bool roots = false, bool all_dense = false) {
        if (cudaGraphExec_t g = get_or_capture_target_graph(M_bucket, full_logits, roots, all_dense)) {
            if (cudaGraphLaunch(g, stream_) == cudaSuccess) return;
            (void)cudaGetLastError();
        }
        emit_target_decode_forward(
            weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_,
            M_bucket, full_logits, weights_.dflash2.loaded, stream_, roots, cfg_.scalar_order, /*capture=*/false, all_dense);
    }

    // On ATS the GPU would otherwise block on Linux faults for hundreds of
    // scattered PLE pages during layer 1. Touch just the two ends of each
    // 72-byte row on Grace. No embedding values travel through a staging buffer.
    void prime_ple(const int32_t* ids, const int32_t* prev, int rows) const {
        const auto* t = pack_.find_gguf_tensor("per_layer_token_embd.weight");
        if (!t || !t->host_ptr || weights_.ple.table_iq4nl != t->host_ptr) return;
        const volatile uint8_t* table = t->host_ptr;
        for (int i = 0; i < rows; ++i) {
            const int c0 = unsigned(ids[i]) < kVocabSize ? ids[i] : 0;
            int c1 = prev[2*i+1], c2 = prev[2*i];
            if (unsigned(c1) >= kVocabSize) c1 = kPleEosTokenId;
            if (c1 == kPleEosTokenId || unsigned(c2) >= kVocabSize) c2 = kPleEosTokenId;
            uint64_t mix = c0 * kPleMultipliers[0] ^ c1 * kPleMultipliers[1];
            for (int h = 0; h < kPleHeads; ++h) {
                if (h == kPleHeadsPerNgram) mix ^= c2 * kPleMultipliers[2];
                const uint64_t row = kPleHeadOffsets[h] + mix % kPleHeadVocabSizes[h];
                (void)table[row * kPleRowBytes];
                (void)table[(row + 1) * kPleRowBytes - 1];
            }
        }
    }

    bool run_df2_batch(DraftShape shape) {
        const auto start = Clock::now();
        const auto graph = get_or_capture_df2_graph(shape);
#ifdef SF_DIRECT
        auto rc = cudaSuccess;
#else
        const auto bytes = offsetof(DraftBatchInput, context)
                         + (weights_.draft_vocab.enabled() ? shape.count : 0) * sizeof(gpu_buf_.h_draft->context[0]);
        auto rc = cudaMemcpyAsync(gpu_buf_.d_draft, gpu_buf_.h_draft, bytes,
                                  cudaMemcpyHostToDevice, stream_);
#endif
#ifdef SF_DIRECT
        if (rc == cudaSuccess && (!graph || gpu::launch_draft(graph) != cudaSuccess)) {
#else
        if (rc == cudaSuccess && (!graph || cudaGraphLaunch(graph, stream_) != cudaSuccess)) {
#endif
            (void)cudaGetLastError();
            rc = emit_dflash2_draft_forward(weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_, shape, stream_);
        }
        // One fence protects both the pinned inputs and every mapped output.
        if (cudaStreamSynchronize(stream_) != cudaSuccess || rc != cudaSuccess) return false;
        if (shape.count == 1) bucket_costs_.observe_draft_ms(elapsed_ms(start, Clock::now()));
        return true;
    }

    // ------------------------------------------------------------------------
    // Token Sampling & Streaming Delivery Helpers
    // ------------------------------------------------------------------------
    // Only opted-in requests transfer logits. The kernel still performs the
    // final greedy or seeded draw, including its ordinary penalty/filter rules.
    std::vector<float> transform_buffer_;
    std::vector<int32_t> transform_history_;
    void transform_row(const ActiveSlot& st, float* logits, DeviceRowSampleParams& rp,
                       const SpecTreePlan* plan = nullptr, int row = 0) {
        const auto& transform = st.req.sampling.transform;
        if (!transform) return;
        rp.active = 0;
        try {
            transform_buffer_.resize(kVocabSize);
            const size_t bytes = kVocabSize * sizeof(float);
            if (cudaMemcpyAsync(transform_buffer_.data(), logits, bytes, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                cudaStreamSynchronize(stream_) != cudaSuccess) return;
            const auto* history=&st.res.output_tokens;
            if (plan && row) {
                // Row zero is the pending anchor, already present in output_tokens.
                auto& tokens = transform_history_;
                tokens.assign(history->begin(), history->end());
                for (int i=1; i<=row; ++i)
                    if (plan->tree_anc_mask[row] & (1ULL << i)) tokens.push_back(plan->tokens[i]);
                history = &tokens;
            }
            if (!transform(transform_buffer_, st.req.prompt_tokens, *history, rp.temperature, rp.seed))
                return; // A syntactically unreachable child is never verified.
            if (cudaMemcpyAsync(logits, transform_buffer_.data(), bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                cudaStreamSynchronize(stream_) != cudaSuccess) return;
            rp.active = 1;
        } catch (const std::exception&) {
            // An exhausted request-local grammar budget must not kill the scheduler.
        }
    }

    int32_t sample_single_row_from_head(
        ActiveSlot& st,
        int32_t draw_pos,
        int32_t current_input_tok,
        bool logits_already_computed,
        DeviceRowLogprobOut* out_lp
    ) {
        const SamplingParams& sp = st.req.sampling;
        const bool need_logits   = request_needs_full_logits(sp);
        if (!need_logits) {
            if (!logits_already_computed) {
                cudaStreamSynchronize(stream_);
            }
            return gpu_buf_.h_out_tokens[0];
        }

        const bool has_pen = request_has_penalties(sp);
        int take_h = 0;
        if (has_pen && !st.seq_tokens.empty()) {
            // `seq_tokens` has length `draw_pos`; +1 for `current_input_tok` = exact `penalty_last_n` window!
            const int prior_n = std::min<int>(draw_pos, static_cast<int>(st.seq_tokens.size()));
            take_h = std::min(prior_n, std::min(std::max(0, sp.penalty_last_n - 1), 192));
            for (int i = 0; i < take_h; ++i) {
                h_penalty_hist_[i] = st.seq_tokens[static_cast<size_t>(prior_n - take_h + i)];
            }
            cudaMemcpyAsync(d_penalty_hist_, h_penalty_hist_,
                            static_cast<size_t>(take_h) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);
        }

        gpu_buf_.h_meta_pinned->token_ids[0] = current_input_tok;
        cudaMemcpyAsync(gpu_buf_.d_meta->token_ids, &gpu_buf_.h_meta_pinned->token_ids[0],
                        sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        DeviceRowSampleParams& rp = h_sample_params_[0];
        rp               = DeviceRowSampleParams{};
        rp.seed          = st.effective_seed;
        rp.draw_pos      = draw_pos;
        rp.tree_anc_mask = 1ULL; // Includes `current_input_tok` at bit 0!
        rp.temperature   = sp.temperature;
        rp.top_p         = sp.top_p;
        rp.min_p         = sp.min_p;
        rp.top_k         = sp.top_k;
        rp.rep_penalty   = sp.repetition_penalty;
        rp.freq_penalty  = sp.frequency_penalty;
        rp.pres_penalty  = sp.presence_penalty;
        rp.hist_offset   = 0;
        rp.hist_len      = take_h;
        rp.slot_row0     = 0;
        rp.want_logprobs = sp.logprobs;
        rp.active        = 1u;

        transform_row(st, gpu_buf_.d_logits, rp);
        cudaMemcpyAsync(d_sample_params_, &rp, sizeof(rp), cudaMemcpyHostToDevice, stream_);
        const bool want_lp = (sp.logprobs >= 0);
        launch_coupled_gumbel_sample(
            gpu_buf_.d_logits, 1, kVocabSize, d_sample_params_,
            gpu_buf_.d_meta->token_ids, d_penalty_hist_,
            has_pen, want_lp, gpu_buf_.d_out_tokens,
            want_lp ? d_sample_lps_ : nullptr, stream_);
        if (want_lp && out_lp != nullptr) {
            cudaMemcpyAsync(h_sample_lps_, d_sample_lps_, sizeof(DeviceRowLogprobOut),
                            cudaMemcpyDeviceToHost, stream_);
        }
        cudaStreamSynchronize(stream_);
        if (want_lp && out_lp != nullptr) *out_lp = h_sample_lps_[0];
        return gpu_buf_.h_out_tokens[0];
    }

    // Emit one verified token to `st.res` & callbacks. Returns `false` if generation for `st` is now done!
    bool deliver_emitted_token(
        ActiveSlot& st,
        int32_t tok,
        TokenSource src,
        const DeviceRowLogprobOut* lp
    ) {
        const auto now = Clock::now();
        if (!st.has_first_tok) {
            st.has_first_tok = true;
            st.first_tok_tp  = now;
            st.res.ttft_ms   = elapsed_ms(st.submit_tp, now);
        }

        if (tok < 0 || tok >= kVocabSize) {
            st.res.ok = false;
            st.res.finish_reason = "error";
            st.res.error_message = "No legal token for the requested constraints";
            return false;
        }
        if (tok == kTokThinkEnd) st.req.thinking = false;
        const bool is_stop = is_stop_token_id(tok, st.req);
        if (is_stop && !st.req.emit_stop_token) {
            st.res.finish_reason = "stop";
            return false;
        }

        const int32_t out_idx = st.res.generated_tokens++;
        const int32_t seq_pos = st.res.prompt_tokens + out_idx;
        st.res.output_tokens.push_back(tok);
        total_gen_toks_.fetch_add(1, std::memory_order_relaxed);

        if (src == TokenSource::DFlash) {
            st.res.draft_accepted++;
            st.res.dflash2_accepted++;
            total_draft_accepted_.fetch_add(1, std::memory_order_relaxed);
        } else if (src == TokenSource::Mtp) {
            st.res.draft_accepted++;
            st.res.mtp_accepted++;
            total_draft_accepted_.fetch_add(1, std::memory_order_relaxed);
        } else if (src == TokenSource::Suffix) {
            st.res.draft_accepted++;
            st.res.suffix_accepted++;
            total_draft_accepted_.fetch_add(1, std::memory_order_relaxed);
        }

        TokenEvent ev{};
        ev.token_id       = tok;
        ev.seq_pos        = seq_pos;
        ev.output_index   = out_idx;
        ev.is_first_token = (out_idx == 0);
        ev.is_stop_token  = is_stop;
        ev.source         = src;
        ev.cached_prefix_tokens = st.res.cached_prefix_tokens;

        if (st.req.sampling.logprobs >= 0 && lp != nullptr) {
            ev.logprob = lp->chosen_logprob;
            st.res.output_logprobs.push_back(lp->chosen_logprob);
            if (st.req.sampling.logprobs > 0) {
                const int klp = std::min<int>(lp->num_top, kMaxTopLogprobsOut);
                ev.top_logprobs.reserve(static_cast<size_t>(klp));
                for (int j = 0; j < klp; ++j) {
                    ev.top_logprobs.push_back(TokenLogprob{lp->top_ids[j], lp->top_lps[j]});
                }
                st.res.output_top_logprobs.push_back(ev.top_logprobs);
            }
        }

        bool keep_going = true;
        if (st.req.stream_cb) {
            if (!st.req.stream_cb(ev)) keep_going = false;
        }
        if (keep_going && st.req.on_token) {
            if (!st.req.on_token(tok)) keep_going = false;
        }
        if (!keep_going || is_request_cancelled(st.request_id)) {
            st.cancelled         = true;
            st.res.finish_reason = "cancelled";
            return false;
        }
        if (is_stop) {
            st.res.finish_reason = "stop";
            return false;
        }
        if (st.res.generated_tokens >= st.req.max_new_tokens) {
            st.res.finish_reason = "length";
            return false;
        }
        return true;
    }

    bool is_request_cancelled(uint64_t req_id) {
        std::lock_guard<std::mutex> lock(queue_mu_);
        return cancelled_ids_.count(req_id) > 0;
    }

    // ------------------------------------------------------------------------
    // Step 1: Slot Admission & 3-Tier Prefix-Cached / Chunked Prefill
    // ------------------------------------------------------------------------
    // Reserve before running any layer. The prefix owns read-only full pages,
    // while this slot needs an exclusive tail and space for every future commit.
    bool reserve_request_pages(ActiveSlot& st, int prefix_len) {
        const int64_t end = int64_t(st.res.prompt_tokens) + std::max(0, st.req.max_new_tokens);
        if (end > cfg_.max_context) {
            st.res.error_message = "prompt plus generation exceeds max_context";
        } else {
            const int stop = static_cast<int>(std::min<int64_t>(
                cfg_.max_context, end + kMaxTreeNodes + kKvPageSize));
            auto reserve = [&] {
                return kernels::attn_ensure_writable_pages(
                    attn_pool_, st.slot_id, prefix_len, stop, stream_);
            };
            if (reserve()) return true;
            while (prefix_cache_.evict_lru(attn_pool_, stream_)) {
                if (reserve()) return true;
            }
            st.res.error_message = "insufficient KV pages for requested prompt and generation";
        }
        st.res.ok = false;
        st.res.finish_reason = "error";
        retire_slot(st);
        return false;
    }

    void admit_and_prefill_slot(ActiveSlot& st, PendingJob&& job) {
        const auto t_admit = Clock::now();
        st.phase          = SlotPhase::Decoding;
        st.request_id     = job.request_id;
        st.req            = std::move(job.req);
        st.on_done        = std::move(job.on_done);
        st.submit_tp      = job.submit_tp;
        st.admit_tp       = t_admit;
        st.has_first_tok          = false;
        st.cancelled              = false;
        st.committed_len          = 0;
        st.pending_anchor         = 0;
        st.decode_accepted_tokens = 0;
        st.seq_tokens.clear();

        st.res              = GenerateResult{};
        st.res.ok           = true;
        st.res.request_id   = st.request_id;
        st.res.queue_wait_ms= elapsed_ms(st.submit_tp, t_admit);

        const auto& prompt = st.req.prompt_tokens;
        const int32_t N_p  = static_cast<int32_t>(prompt.size());
        st.res.prompt_tokens = N_p;
        if (st.req.on_prefill) st.req.on_prefill(st.slot_id, 0);

        if (N_p <= 0) {
            st.res.ok            = false;
            st.res.finish_reason = "error";
            st.res.error_message = "prompt_tokens must not be empty";
            retire_slot(st);
            return;
        }
        if (N_p >= cfg_.max_context) {
            st.res.ok            = false;
            st.res.finish_reason = "error";
            st.res.error_message = "prompt_tokens exceeds max_context";
            retire_slot(st);
            return;
        }

        if (mtp_.enabled() && !mtp_.begin_slot(st.slot_id,
            N_p + std::clamp(st.req.max_new_tokens, 0, cfg_.max_context - N_p), st.res.error_message)) {
            st.res.ok = false;
            st.res.finish_reason = "error";
            retire_slot(st);
            return;
        }
        // Deterministic Philox seed setup
        if (st.req.sampling.has_seed) {
            st.effective_seed = st.req.sampling.seed;
        } else {
            st.effective_seed = 0x9E3779B97F4A7C15ULL ^ (st.request_id * 0xBF58476D1CE4E5B9ULL);
        }

        total_requests_.fetch_add(1, std::memory_order_relaxed);
        total_prompt_toks_.fetch_add(static_cast<uint64_t>(N_p), std::memory_order_relaxed);

        const auto t_pf0 = Clock::now();
        const bool need_logits = request_needs_full_logits(st.req.sampling);

        // Check PrefixCheckpointCache first (avoids 63 MiB redundant memset on cache hits!)
        PrefixMatchResult pmatch{};
        // A prefix from another batch may have used a different reduction
        // order. Report probabilities from a reproducible cold forward pass.
        if (st.req.images.empty() && st.req.sampling.logprobs < 0 && cfg_.enable_prefix_cache && prefix_cache_.enabled()) {
            const bool can_defer_full = !need_logits &&
                (int64_t(N_p) + std::max(0, st.req.max_new_tokens) <= cfg_.max_context);
            pmatch = prefix_cache_.match_and_restore(
                st.req.session_id,
                prompt.data(),
                N_p,
                st.slot_id,
                attn_pool_,
                gpu_buf_.d_ple_hist,
                gpu_buf_.d_head_mixed,
                stream_,
                can_defer_full);
        }

        // Ultra-low-latency Tier-1 deterministic full-prompt cache hit:
        // Deliver verified `target_argmax` immediately (<1.5 ms TTFT even at 127.5K tokens!)
        // and restore the 63 MiB GPU GDN/DFlash2/PLE state right after Token #1 is streamed!
        if (pmatch.hit && pmatch.deferred_copy && pmatch.matched_len == N_p &&
            pmatch.has_head_mixed && !need_logits && pmatch.target_argmax >= 0) {
            st.committed_len            = N_p;
            st.res.cached_prefix_tokens = N_p;
            st.res.prefilled_tokens     = 0;
            const int32_t fast_first    = pmatch.target_argmax;
            DeviceRowLogprobOut fast_lp{};
            const auto t_pf1 = Clock::now();
            st.res.prefill_ms = elapsed_ms(t_pf0, t_pf1);
            if (st.res.prefill_ms > 0.0) {
                st.res.prefill_tok_per_s = static_cast<double>(N_p) / (st.res.prefill_ms / 1000.0);
                last_prefill_tps_.store(st.res.prefill_tok_per_s, std::memory_order_relaxed);
            }
            bool keep_going = false;
            if (st.req.max_new_tokens > 0) {
                keep_going = deliver_emitted_token(st, fast_first, TokenSource::Target, &fast_lp);
            } else {
                st.res.finish_reason = "length";
            }
            if (st.req.max_new_tokens <= 0 || !keep_going) {
                retire_slot(st);
                return;
            }
            if (!prefix_cache_.complete_deferred_restore(
                    pmatch.cache_slot, N_p, st.slot_id, attn_pool_, gpu_buf_.d_ple_hist, stream_)) {
                st.res.ok            = false;
                st.res.finish_reason = "error";
                st.res.error_message = "failed restoring deferred prefix checkpoint";
                retire_slot(st);
                return;
            }
            if (!reserve_request_pages(st, N_p)) return;
            st.seq_tokens.assign(prompt.begin(), prompt.end());
            st.pending_anchor = fast_first;
            return;
        }

        int32_t L_0 = 0;
        if (pmatch.hit && pmatch.matched_len > 0) {
            L_0                         = pmatch.matched_len;
            st.committed_len            = L_0;
            st.res.cached_prefix_tokens = L_0;
            st.seq_tokens.assign(prompt.begin(), prompt.begin() + L_0);
        } else {
            // Reset GPU slot state cleanly on cold start
            kernels::attn_slot_reset(attn_pool_, st.slot_id, stream_);
            zero_slot_ple_history(gpu_buf_, st.slot_id, stream_);
        }
        if (!reserve_request_pages(st, L_0)) return;
        st.res.prefilled_tokens = N_p - L_0;
        std::vector<vision::Span> image_rows;
        if (!st.req.images.empty()) {
            int32_t grids[kernels::kMaxImages * 4] = {};
            bool valid = cfg_.vision_dynamic && st.req.images.size() <= kernels::kMaxImages;
            int end = 0;
            for (size_t i=0; valid && i<st.req.images.size(); ++i) {
                auto& f = st.req.images[i];
                if (f.w<=0 || f.h<=0 || f.w>131072 || f.h>131072 || f.start<end) {valid=false;break;}
                const int nx=f.w/32, ny=f.h/32;
                auto* g=grids+i*4;
                g[0]=f.start; g[1]=nx*ny; g[2]=nx; g[3]=ny;
                if (f.start>N_p-g[1]) {valid=false;break;}
                end=f.start+g[1];
            }
            if (!valid || !kernels::attn_image_grids(attn_pool_, st.slot_id, grids, stream_) ||
                !vision::encode(pack_, st.req.images, stream_, image_rows, st.res.error_message)) {
                st.res.ok=false; st.res.finish_reason="error";
                if(st.res.error_message.empty()) st.res.error_message="invalid image ranges";
                retire_slot(st); return;
            }
            for(auto& f:st.req.images) std::vector<float>().swap(f.patches);
        }

        int32_t first_tok = 0;
        DeviceRowLogprobOut first_lp{};
        const float* save_head_mixed_ptr = nullptr;

        // --------------------------------------------------------------------
        // TIER 1: 100% Full-Prompt Cache Hit (`L_0 == N_p && has_head_mixed`)
        //   Restore the target argmax or run the head on the saved hidden state.
        // --------------------------------------------------------------------
        if (L_0 == N_p && pmatch.has_head_mixed) {
            // Only a deterministic, unpenalized sample may reuse an exact
            // full-vocabulary target result. All drafts still require verification.
            if (!need_logits && pmatch.target_argmax >= 0) {
                first_tok = pmatch.target_argmax;
            } else {
                if (need_logits) {
                    kernels::launch_lm_head_logits(
                        weights_.lm_head, gpu_buf_.d_head_mixed, gpu_buf_.d_logits,
                        /*M=*/1, gemm_cache_, gemm_ws_, stream_);
                } else {
                    kernels::launch_lm_head_argmax(
                        weights_.lm_head, gpu_buf_.d_head_mixed, gpu_buf_.d_out_tokens,
                        /*M=*/1, gemm_cache_, gemm_ws_, stream_);
                }
                first_tok = sample_single_row_from_head(
                    st, /*draw_pos=*/N_p - 1, prompt[static_cast<size_t>(N_p - 1)],
                    /*logits_already_computed=*/false, &first_lp);
            }
            st.committed_len = N_p;
            st.seq_tokens.assign(prompt.begin(), prompt.end());
        }
        // --------------------------------------------------------------------
        // TIER 2a: 1-Token Uncached Prompt Delta (`N_p - L_0 == 1`)
        //   Runs the single token in the captured `M = 1` Target Decode CUDA Graph!
        //   (For `N_p - L_0 >= 2`, e.g. Tier-2 shared-document tail `[mid_cut .. N_p)`,
        //    falling through to `emit_target_prefill_chunk` evaluates `lm_head` on ONLY `M = 1`
        //    row instead of `M = 20..32` rows AND matches cold chunked prefill 0-ULP!)
        // --------------------------------------------------------------------
        else if (N_p - L_0 == 1 && !mtp_.enabled()) {
            const int rem      = N_p - L_0;
            const int M_bucket = clamp_decode_bucket(rem);
            DecodeStepMetaBlob& hm = *gpu_buf_.h_meta_pinned;
            for (int r = 0; r < rem; ++r) {
                const int32_t pos = L_0 + r;
                hm.token_ids[r]        = prompt[static_cast<size_t>(pos)];
                hm.slots[r]            = st.slot_id;
                hm.positions[r]        = pos;
                hm.parent_idx[r]       = (r == 0) ? -1 : (r - 1);
                hm.tree_mask[r]        = prefix_mask64(r + 1);
                hm.prev2_ids[2 * r]    = (pos >= 2) ? prompt[static_cast<size_t>(pos - 2)] : -1;
                hm.prev2_ids[2 * r + 1]= (pos >= 1) ? prompt[static_cast<size_t>(pos - 1)] : -1;
                hm.active_row[r]       = 1u;
            }
            for (int r = rem; r < M_bucket; ++r) {
                hm.token_ids[r]        = 0;
                hm.slots[r]            = st.slot_id;
                hm.positions[r]        = -1;
                hm.parent_idx[r]       = -1;
                hm.tree_mask[r]        = (1ULL << r);
                hm.prev2_ids[2 * r]    = -1;
                hm.prev2_ids[2 * r + 1]= -1;
                hm.active_row[r]       = 0u;
            }
            gpu_buf_.h_past_pinned[st.slot_id] = L_0;
            cudaMemcpyAsync(gpu_buf_.d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(gpu_buf_.d_past_lens + st.slot_id, &gpu_buf_.h_past_pinned[st.slot_id],
                            sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

            const bool tail_all_dense = (L_0 + rem - 1) < kQsaIdxSelectionCap;
            run_target_forward_bucket(M_bucket, need_logits, false, tail_all_dense);

            // Commit all `rem` prompt rows `[0 .. rem - 1]` into GDN, QSA, PLE, and DFlash2!
            kernels::launch_attn_commit_accepted(
                attn_pool_, st.slot_id, L_0, gpu_buf_.d_iota, nullptr, rem, stream_, fuse_gdn_root(M_bucket));
            kernels::launch_ple_commit(
                gpu_buf_.d_ple_hist, st.slot_id, gpu_buf_.d_ple_norm_out,
                gpu_buf_.d_iota, nullptr, rem, stream_);
            if (weights_.dflash2.loaded) {
                emit_dflash2_commit_taps(
                    weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_,
                    st.slot_id, L_0, rem, gpu_buf_.d_df2_taps, stream_);
            }

            // Sample first output token from row `rem - 1`
            if (!need_logits) {
                cudaStreamSynchronize(stream_);
                first_tok = gpu_buf_.h_out_tokens[rem - 1];
            } else {
                // Move row `rem - 1` logits to row 0 or point sampler directly at `d_logits + (rem - 1) * kVocabSize`
                float* row_logits = gpu_buf_.d_logits + static_cast<size_t>(rem - 1) * kVocabSize;
                const bool has_pen = request_has_penalties(st.req.sampling);
                int take_h = 0;
                if (has_pen && N_p - 1 > 0) {
                    take_h = std::min<int>(N_p - 1, std::min<int>(std::max<int>(0, st.req.sampling.penalty_last_n - 1), 192));
                    for (int i = 0; i < take_h; ++i) {
                        h_penalty_hist_[i] = prompt[static_cast<size_t>((N_p - 1) - take_h + i)];
                    }
                    cudaMemcpyAsync(d_penalty_hist_, h_penalty_hist_,
                                    static_cast<size_t>(take_h) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_);
                }
                DeviceRowSampleParams& rp = h_sample_params_[0];
                rp               = DeviceRowSampleParams{};
                rp.seed          = st.effective_seed;
                rp.draw_pos      = N_p - 1;
                rp.tree_anc_mask = (1ULL << (rem - 1)); // Only `prompt[N_p - 1]` (prior tokens are in `d_penalty_hist_`)!
                rp.temperature   = st.req.sampling.temperature;
                rp.top_p         = st.req.sampling.top_p;
                rp.min_p         = st.req.sampling.min_p;
                rp.top_k         = st.req.sampling.top_k;
                rp.rep_penalty   = st.req.sampling.repetition_penalty;
                rp.freq_penalty  = st.req.sampling.frequency_penalty;
                rp.pres_penalty  = st.req.sampling.presence_penalty;
                rp.hist_offset   = 0;
                rp.hist_len      = take_h;
                rp.slot_row0     = 0;
                rp.want_logprobs = st.req.sampling.logprobs;
                rp.active        = 1u;
                transform_row(st, row_logits, rp);
                cudaMemcpyAsync(d_sample_params_, &rp, sizeof(rp), cudaMemcpyHostToDevice, stream_);
                const bool want_lp = (st.req.sampling.logprobs >= 0);
                launch_coupled_gumbel_sample(
                    row_logits, 1, kVocabSize, d_sample_params_,
                    gpu_buf_.d_meta->token_ids, d_penalty_hist_,
                    has_pen, want_lp, gpu_buf_.d_out_tokens,
                    want_lp ? d_sample_lps_ : nullptr, stream_);
                if (want_lp) {
                    cudaMemcpyAsync(h_sample_lps_, d_sample_lps_, sizeof(DeviceRowLogprobOut),
                                    cudaMemcpyDeviceToHost, stream_);
                }
                cudaStreamSynchronize(stream_);
                if (want_lp) first_lp = h_sample_lps_[0];
                first_tok = gpu_buf_.h_out_tokens[0];
            }

            st.committed_len = N_p;
            st.seq_tokens.assign(prompt.begin(), prompt.end());
            save_head_mixed_ptr = gpu_buf_.d_head_mixed + static_cast<size_t>(rem - 1) * kHiddenSize;
        }
        // --------------------------------------------------------------------
        // TIER 3: High-TFLOPS Chunked Tensor Core Prefill (`N_p - L_0 >= 2`)
        //   Evaluates `lm_head` ONLY on the 1 final row (`M = 1`), zero wasted pass!
        // Short prompts need only a full-head checkpoint. A shared document
        // also gets a page-aligned snapshot before the trailing question.
        // --------------------------------------------------------------------
        else {
            const bool cache_on = st.req.images.empty() && cfg_.enable_prefix_cache && prefix_cache_.enabled();
            int root_cut = -1;
            if (cache_on && cfg_.prompt_cache_root>0 && L_0==0 && N_p>cfg_.prompt_cache_root) {
                auto it=std::find(prompt.begin(),prompt.end(),kTokImEnd);
                if(it!=prompt.end()) {
                    int cut=int(it-prompt.begin())+1;
                    if(cut<N_p && prompt[cut]!=kTokImStart) ++cut;
                    if(cut>=cfg_.prompt_cache_root && cut<N_p) root_cut=cut;
                }
            }
            const int32_t mid_cut = cache_on
                ? PrefixCheckpointCache::checkpoint_cut(prompt.data(), L_0, N_p) : -1;
            // Preserve the page-aligned fallback for longer edits. Also
            // capture the start of a short question where the tokenizer
            // found a paragraph boundary, even if that page is partial.
            const int32_t doc = st.req.document_end;
            const int32_t question_cut = cache_on && N_p >= 2048 && doc >= N_p - 80 &&
                doc <= N_p - 12 && doc > L_0 && doc > mid_cut &&
                (mid_cut >= 0 || L_0 == ((N_p - 96) & ~(kKvPageSize - 1))) ? doc : -1;
            // Keep one earlier natural chunk boundary for longer edits. Avoid
            // a second split, and populate the full draft ring for both cuts.
            int32_t chunk_cut = -1;
            if (mid_cut > 0 && N_p >= 8192 && prefix_cache_.live_checkpoints() + 3 < cache_slots_) {
                const int32_t last = L_0 + ((mid_cut - L_0 - 1) / prefill_chunk_) * prefill_chunk_;
                if (last > L_0 && N_p - last >= 256) chunk_cut = last;
            }
            int32_t first_end = chunk_cut > 0 ? chunk_cut : mid_cut > 0 ? mid_cut : N_p;
            if(root_cut>0) first_end=std::min(first_end,root_cut);
            const int32_t df2_win_start = std::max<int32_t>(0, first_end - kDfWindow);

            std::vector<int32_t> chunk_prev2;
            int32_t cur_pos = L_0;
            while (cur_pos < N_p) {
                if (st.req.on_prefill) st.req.on_prefill(st.slot_id, cur_pos);
                int32_t next_end = std::min<int32_t>(N_p, cur_pos + prefill_chunk_);
                if (chunk_cut > cur_pos && chunk_cut < next_end) next_end = chunk_cut;
                if (root_cut > cur_pos && root_cut < next_end) next_end = root_cut;
                if (mid_cut > cur_pos && mid_cut < next_end) {
                    next_end = mid_cut;
                }
                if (question_cut > cur_pos && question_cut < next_end) next_end = question_cut;
                const int chunk_len = next_end - cur_pos;
                const bool is_final = (next_end == N_p);
                const int tap_tail  = (next_end > df2_win_start)
                                          ? (next_end - std::max<int32_t>(cur_pos, df2_win_start))
                                          : 0;

                chunk_prev2.resize(static_cast<size_t>(chunk_len) * 2);
                for (int r = 0; r < chunk_len; ++r) {
                    const int32_t p = cur_pos + r;
                    chunk_prev2[static_cast<size_t>(2 * r)]     = (p >= 2) ? prompt[static_cast<size_t>(p - 2)] : -1;
                    chunk_prev2[static_cast<size_t>(2 * r + 1)] = (p >= 1) ? prompt[static_cast<size_t>(p - 1)] : -1;
                }

                cudaMemcpyAsync(gpu_buf_.d_prefill_toks, prompt.data() + cur_pos,
                                static_cast<size_t>(chunk_len) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(gpu_buf_.d_prefill_prev2, chunk_prev2.data(),
                                chunk_prev2.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_);

                int mtp_end = N_p;
                if (mtp_.enabled()) {
                    for (int cut : {root_cut, mid_cut, chunk_cut, question_cut})
                        if (cut > cur_pos) mtp_end = std::min(mtp_end, cut);
                    gpu_buf_.mtp_first_row = std::clamp(mtp_.prefill_start(mtp_end) - cur_pos, 0, chunk_len);
                    gpu_buf_.mtp_residuals = gpu_buf_.mtp_first_row < chunk_len;
                }
                prime_ple(prompt.data() + cur_pos, chunk_prev2.data(), chunk_len);
                emit_target_prefill_chunk(
                    weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_,
                    st.slot_id, cur_pos, chunk_len,
                    /*eval_last_token_head=*/is_final,
                    /*full_logits=*/need_logits,
                    tap_tail, stream_, image_rows);

                if (mtp_.enabled() && gpu_buf_.mtp_residuals &&
                    !mtp_.prefill(st.slot_id, gpu_buf_.d_R, prompt.data() + cur_pos, cur_pos,
                                  chunk_len, mtp_end, gpu_buf_.d_prefill_toks)) {
                    st.res.ok = false;
                    st.res.error_message = "MTP prompt KV initialization failed";
                    st.res.finish_reason = "error";
                    retire_slot(st);
                    return;
                }
                cur_pos = next_end;

                if (cur_pos == root_cut || cur_pos == mid_cut || cur_pos == chunk_cut || cur_pos == question_cut) {
                    prefix_cache_.save_checkpoint(
                        st.req.session_id, prompt.data(), cur_pos, st.slot_id,
                        attn_pool_, gpu_buf_.d_ple_hist, /*d_head_mixed_src=*/nullptr, stream_);
                }
            }

            st.committed_len = N_p;
            st.seq_tokens.assign(prompt.begin(), prompt.end());

            first_tok = sample_single_row_from_head(
                st, /*draw_pos=*/N_p - 1, prompt[static_cast<size_t>(N_p - 1)],
                /*logits_already_computed=*/false, &first_lp);
            save_head_mixed_ptr = gpu_buf_.d_head_mixed;
        }

        const auto t_pf1 = Clock::now();
        st.res.prefill_ms = elapsed_ms(t_pf0, t_pf1);
        if (st.res.prefill_ms > 0.0) {
            st.res.prefill_tok_per_s = static_cast<double>(N_p) / (st.res.prefill_ms / 1000.0);
            last_prefill_tps_.store(st.res.prefill_tok_per_s, std::memory_order_relaxed);
        }

        // Stream first generated token (`y_1`) IMMEDIATELY (recording exact TTFT before async/D2H checkpoint save)!
        bool keep_going = false;
        if (st.req.max_new_tokens > 0) {
            keep_going = deliver_emitted_token(st, first_tok, TokenSource::Target, &first_lp);
        } else {
            st.res.finish_reason = "length";
        }

        // Save full-prompt Tier-1 checkpoint (`committed_len == N_p`, `d_head_mixed` intact)
        if (st.req.images.empty() && save_head_mixed_ptr != nullptr && cfg_.enable_prefix_cache && prefix_cache_.enabled() && N_p >= 8) {
            prefix_cache_.save_checkpoint(
                st.req.session_id, prompt.data(), N_p, st.slot_id,
                attn_pool_, gpu_buf_.d_ple_hist, save_head_mixed_ptr, stream_, need_logits ? -1 : first_tok);
        }

        if (st.req.max_new_tokens <= 0 || !keep_going) {
            retire_slot(st);
            return;
        }
        st.pending_anchor = first_tok;
    }

    // ------------------------------------------------------------------------
    // Step 1b: Fused Multi-Slot Batched Prefill (`C = 2..64` Concurrent Arrivals)
    //   Sweeps all 40 layers' dense & 18.12 GiB MoE weights ONCE across all arriving
    //   short/medium requests instead of `C` serial 40-layer prefill sweeps!
    // ------------------------------------------------------------------------
    void admit_and_prefill_batch(std::vector<ActiveSlot*>& free_slots, std::vector<PendingJob>& jobs) {
        const size_t n = jobs.size();
        if (n == 0) return;
        if (n == 1) {
            admit_and_prefill_slot(*free_slots[0], std::move(jobs[0]));
            return;
        }

        struct BatchCand {
            ActiveSlot* st       = nullptr;
            int32_t     N_p      = 0;
            int32_t     L_0      = 0;
            int32_t     rem      = 0;
            bool        need_log = false;
            Clock::time_point t_pf0{};
        };

        struct DeferredRestoreItem {
            ActiveSlot* st         = nullptr;
            int         cache_slot = -1;
            int32_t     np         = 0;
        };
        std::vector<DeferredRestoreItem> deferred_restores;
        deferred_restores.reserve(n);

        std::vector<BatchCand> cands;
        cands.reserve(n);

        for (size_t i = 0; i < n; ++i) {
            const int32_t np = static_cast<int32_t>(jobs[i].req.prompt_tokens.size());
            // Score requests use the same projection shape as single-slot prefill.
            if (!jobs[i].req.images.empty() || cfg_.drafter == DrafterMode::Mtp || np <= 0 || np >= cfg_.max_context || np > prefill_chunk_ || jobs[i].req.sampling.transform || jobs[i].req.sampling.logprobs >= 0) {
                admit_and_prefill_slot(*free_slots[i], std::move(jobs[i]));
                continue;
            }

            ActiveSlot& st = *free_slots[i];
            const auto t_admit = Clock::now();
            st.phase                  = SlotPhase::Decoding;
            st.request_id             = jobs[i].request_id;
            st.req                    = std::move(jobs[i].req);
            st.on_done                = std::move(jobs[i].on_done);
            st.submit_tp              = jobs[i].submit_tp;
            st.admit_tp               = t_admit;
            st.has_first_tok          = false;
            st.cancelled              = false;
            st.committed_len          = 0;
            st.pending_anchor         = 0;
            st.decode_accepted_tokens = 0;
            st.seq_tokens.clear();

            st.res               = GenerateResult{};
            st.res.ok            = true;
            st.res.request_id    = st.request_id;
            st.res.queue_wait_ms = elapsed_ms(st.submit_tp, t_admit);
            st.res.prompt_tokens = np;
            if (mtp_.enabled() && !mtp_.begin_slot(st.slot_id,
                    np + std::clamp(st.req.max_new_tokens, 0, cfg_.max_context - np), st.res.error_message)) {
                st.res.ok = false;
                st.res.finish_reason = "error";
                retire_slot(st);
                continue;
            }

            if (st.req.sampling.has_seed) {
                st.effective_seed = st.req.sampling.seed;
            } else {
                st.effective_seed = 0x9E3779B97F4A7C15ULL ^ (st.request_id * 0xBF58476D1CE4E5B9ULL);
            }

            total_requests_.fetch_add(1, std::memory_order_relaxed);
            total_prompt_toks_.fetch_add(static_cast<uint64_t>(np), std::memory_order_relaxed);

            const auto t_pf0 = Clock::now();
            const bool need_log = request_needs_full_logits(st.req.sampling);

            PrefixMatchResult pmatch{};
            if (cfg_.enable_prefix_cache && prefix_cache_.enabled()) {
                const bool can_defer_full = !need_log &&
                    (int64_t(np) + std::max(0, st.req.max_new_tokens) <= cfg_.max_context);
                pmatch = prefix_cache_.match_and_restore(
                    st.req.session_id, st.req.prompt_tokens.data(), np,
                    st.slot_id, attn_pool_, gpu_buf_.d_ple_hist, gpu_buf_.d_head_mixed, stream_,
                    can_defer_full);
            }

            if (pmatch.hit && pmatch.deferred_copy && pmatch.matched_len == np &&
                pmatch.has_head_mixed && !need_log && pmatch.target_argmax >= 0) {
                st.committed_len            = np;
                st.res.cached_prefix_tokens = np;
                st.res.prefilled_tokens     = 0;
                const int32_t fast_first    = pmatch.target_argmax;
                DeviceRowLogprobOut fast_lp{};
                st.res.prefill_ms = elapsed_ms(t_pf0, Clock::now());
                if (st.res.prefill_ms > 0.0) {
                    st.res.prefill_tok_per_s = static_cast<double>(np) / (st.res.prefill_ms / 1000.0);
                }
                if (st.req.max_new_tokens <= 0) {
                    st.res.finish_reason = "length";
                    retire_slot(st);
                } else if (!deliver_emitted_token(st, fast_first, TokenSource::Target, &fast_lp)) {
                    retire_slot(st);
                } else {
                    st.pending_anchor = fast_first;
                    deferred_restores.push_back(DeferredRestoreItem{&st, pmatch.cache_slot, np});
                }
                continue;
            }

            int32_t L_0 = 0;
            if (pmatch.hit && pmatch.matched_len > 0) {
                L_0                         = pmatch.matched_len;
                st.committed_len            = L_0;
                st.res.cached_prefix_tokens = L_0;
                st.seq_tokens.assign(st.req.prompt_tokens.begin(), st.req.prompt_tokens.begin() + L_0);
            } else {
                kernels::attn_slot_reset(attn_pool_, st.slot_id, stream_);
                zero_slot_ple_history(gpu_buf_, st.slot_id, stream_);
            }
            if (!reserve_request_pages(st, L_0)) continue;
            st.res.prefilled_tokens = np - L_0;

            // Instant Tier-1 full-prompt cache hit (<1.5 ms, zero 40-layer sweep!)
            if (L_0 == np && pmatch.has_head_mixed) {
                DeviceRowLogprobOut first_lp{};
                if (need_log) {
                    kernels::launch_lm_head_logits(
                        weights_.lm_head, gpu_buf_.d_head_mixed, gpu_buf_.d_logits,
                        /*M=*/1, gemm_cache_, gemm_ws_, stream_);
                } else {
                    kernels::launch_lm_head_argmax(
                        weights_.lm_head, gpu_buf_.d_head_mixed, gpu_buf_.d_out_tokens,
                        /*M=*/1, gemm_cache_, gemm_ws_, stream_);
                }
                const int32_t first_tok = sample_single_row_from_head(
                    st, np - 1, st.req.prompt_tokens[static_cast<size_t>(np - 1)], false, &first_lp);
                st.committed_len = np;
                st.seq_tokens    = st.req.prompt_tokens;
                st.res.prefill_ms = elapsed_ms(t_pf0, Clock::now());
                if (st.res.prefill_ms > 0.0) {
                    st.res.prefill_tok_per_s = static_cast<double>(np) / (st.res.prefill_ms / 1000.0);
                }
                if (st.req.max_new_tokens <= 0) {
                    st.res.finish_reason = "length";
                    retire_slot(st);
                } else if (!deliver_emitted_token(st, first_tok, TokenSource::Target, &first_lp)) {
                    retire_slot(st);
                } else {
                    st.pending_anchor = first_tok;
                }
                continue;
            }

            cands.push_back(BatchCand{&st, np, L_0, np - L_0, need_log, t_pf0});
        }

        // Complete deferred GPU slot restores after all cached first tokens have been streamed!
        for (const auto& dr : deferred_restores) {
            ActiveSlot& st = *dr.st;
            if (!prefix_cache_.complete_deferred_restore(
                    dr.cache_slot, dr.np, st.slot_id, attn_pool_, gpu_buf_.d_ple_hist, stream_)) {
                st.res.ok            = false;
                st.res.finish_reason = "error";
                st.res.error_message = "failed restoring deferred prefix checkpoint";
                retire_slot(st);
                continue;
            }
            if (!reserve_request_pages(st, dr.np)) continue;
            st.seq_tokens = st.req.prompt_tokens;
        }

        // Neighboring prompts with compatible arithmetic can share HC
        // projections. BatchCand carries the original slot and completion.
        std::stable_sort(cands.begin(), cands.end(),
            [](const BatchCand& a, const BatchCand& b) { return a.rem < b.rem; });

        // Pack `cands` into fused `<= prefill_chunk_` (`4096`-row, `<= 64`-slot) 40-layer sweeps!
        std::vector<int32_t> h_toks;
        std::vector<int32_t> h_prev2;
        std::vector<int32_t> h_slots;
        std::vector<int32_t> h_parent;

        size_t cur = 0;
        while (cur < cands.size()) {
            const auto t_sub0 = Clock::now();
            BatchedPrefillSlice slices[kMaxTreeNodes]{};
            int sub_B = 0;
            int sub_rows = 0;
            bool sub_any_logits   = false;
            bool sub_any_pen      = false;
            bool sub_any_logprobs = false;

            h_toks.clear();
            h_prev2.clear();
            h_slots.clear();
            h_parent.clear();

            while (cur < cands.size() && sub_B < kMaxTreeNodes) {
                const BatchCand& bc = cands[cur];
                if (sub_B > 0 && (sub_rows + bc.rem > prefill_chunk_ ||
                    (bc.rem <= kNativeDenseRows) != (slices[0].len <= kNativeDenseRows))) break;

                const auto& prompt = bc.st->req.prompt_tokens;
                const int32_t df2_win_start = std::max<int32_t>(0, bc.N_p - kDfWindow);
                const int32_t tap_beg = std::max<int32_t>(bc.L_0, df2_win_start);

                slices[sub_B].slot    = bc.st->slot_id;
                slices[sub_B].pos0    = bc.L_0;
                slices[sub_B].row_off = sub_rows;
                slices[sub_B].len     = bc.rem;
                slices[sub_B].tap_off = tap_beg - bc.L_0;
                slices[sub_B].tap_len = std::max<int32_t>(0, bc.N_p - tap_beg);

                for (int r = 0; r < bc.rem; ++r) {
                    const int g = sub_rows + r;
                    const int32_t p = bc.L_0 + r;
                    h_toks.push_back(prompt[static_cast<size_t>(p)]);
                    h_prev2.push_back((p >= 2) ? prompt[static_cast<size_t>(p - 2)] : -1);
                    h_prev2.push_back((p >= 1) ? prompt[static_cast<size_t>(p - 1)] : -1);
                    h_slots.push_back(bc.st->slot_id);
                    h_parent.push_back((r == 0) ? -1 : (g - 1));
                }

                gpu_buf_.h_accepted_pin[sub_B] = sub_rows + bc.rem - 1;
                if (bc.need_log) sub_any_logits = true;
                if (request_has_penalties(bc.st->req.sampling)) sub_any_pen = true;
                if (bc.st->req.sampling.logprobs >= 0) sub_any_logprobs = true;

                sub_rows += bc.rem;
                ++sub_B;
                ++cur;
            }

            cudaMemcpyAsync(gpu_buf_.d_prefill_toks, h_toks.data(),
                            h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(gpu_buf_.d_prefill_prev2, h_prev2.data(),
                            h_prev2.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(gpu_buf_.d_prefill_slots, h_slots.data(),
                            h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(gpu_buf_.d_prefill_parent, h_parent.data(),
                            h_parent.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(gpu_buf_.d_accepted_idx, gpu_buf_.h_accepted_pin,
                            static_cast<size_t>(sub_B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

            prime_ple(h_toks.data(), h_prev2.data(), sub_rows);
            emit_target_batched_prefill(
                weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_,
                slices, sub_B, sub_rows,
                /*any_greedy=*/!sub_any_logits,
                /*any_full_logits=*/sub_any_logits,
                stream_);

            if (sub_any_logits) {
                int pen_cursor = 0;
                DecodeStepMetaBlob& hm = *gpu_buf_.h_meta_pinned;
                for (int b = 0; b < sub_B; ++b) {
                    const BatchCand& bc      = cands[cur - static_cast<size_t>(sub_B - b)];
                    const auto& prompt       = bc.st->req.prompt_tokens;
                    const SamplingParams& sp = bc.st->req.sampling;
                    const bool slot_pen      = request_has_penalties(sp);

                    hm.token_ids[b] = prompt[static_cast<size_t>(bc.N_p - 1)];

                    int slot_hist_off = pen_cursor;
                    int take_h        = 0;
                    if (slot_pen && bc.N_p - 1 > 0) {
                        take_h = std::min<int>(bc.N_p - 1, std::min<int>(std::max<int>(0, sp.penalty_last_n - 1), 192));
                        if (pen_cursor + take_h <= kMaxPenHistFlat) {
                            for (int h = 0; h < take_h; ++h) {
                                h_penalty_hist_[pen_cursor + h] = prompt[static_cast<size_t>((bc.N_p - 1) - take_h + h)];
                            }
                            pen_cursor += take_h;
                        } else {
                            take_h = 0;
                        }
                    }

                    DeviceRowSampleParams& rp = h_sample_params_[b];
                    rp               = DeviceRowSampleParams{};
                    rp.seed          = bc.st->effective_seed;
                    rp.draw_pos      = bc.N_p - 1;
                    rp.tree_anc_mask = slot_pen ? 1ULL : 0ULL;
                    rp.temperature   = sp.temperature;
                    rp.top_p         = sp.top_p;
                    rp.min_p         = sp.min_p;
                    rp.top_k         = sp.top_k;
                    rp.rep_penalty   = sp.repetition_penalty;
                    rp.freq_penalty  = sp.frequency_penalty;
                    rp.pres_penalty  = sp.presence_penalty;
                    rp.hist_offset   = slot_hist_off;
                    rp.hist_len      = take_h;
                    rp.slot_row0     = b;
                    rp.want_logprobs = sp.logprobs;
                    rp.active        = 1u;
                }

                cudaMemcpyAsync(gpu_buf_.d_meta->token_ids, gpu_buf_.h_meta_pinned->token_ids,
                                static_cast<size_t>(sub_B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_sample_params_, h_sample_params_,
                                static_cast<size_t>(sub_B) * sizeof(DeviceRowSampleParams), cudaMemcpyHostToDevice, stream_);
                if (sub_any_pen && pen_cursor > 0) {
                    cudaMemcpyAsync(d_penalty_hist_, h_penalty_hist_,
                                    static_cast<size_t>(pen_cursor) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                }
                launch_coupled_gumbel_sample(
                    gpu_buf_.d_logits, sub_B, kVocabSize,
                    d_sample_params_, gpu_buf_.d_meta->token_ids, d_penalty_hist_,
                    sub_any_pen, sub_any_logprobs, gpu_buf_.d_out_tokens,
                    sub_any_logprobs ? d_sample_lps_ : nullptr, stream_);
                if (sub_any_logprobs) {
                    cudaMemcpyAsync(h_sample_lps_, d_sample_lps_,
                                    static_cast<size_t>(sub_B) * sizeof(DeviceRowLogprobOut),
                                    cudaMemcpyDeviceToHost, stream_);
                }
            }

            cudaStreamSynchronize(stream_);
            const auto t_sub1 = Clock::now();
            const double batch_pf_ms = elapsed_ms(t_sub0, t_sub1);
            if (batch_pf_ms > 0.0) {
                last_prefill_tps_.store(static_cast<double>(sub_rows) / (batch_pf_ms / 1000.0),
                                        std::memory_order_relaxed);
            }

            // Deliver first token across ALL `sub_B` concurrent streams immediately!
            bool keep_slot[kMaxTreeNodes]{};
            int32_t picked_first[kMaxTreeNodes]{};
            for (int b = 0; b < sub_B; ++b) {
                BatchCand& bc  = cands[cur - static_cast<size_t>(sub_B - b)];
                ActiveSlot& st = *bc.st;
                st.committed_len     = bc.N_p;
                st.seq_tokens        = st.req.prompt_tokens;
                st.res.prefill_ms    = elapsed_ms(bc.t_pf0, t_sub1);
                if (st.res.prefill_ms > 0.0) {
                    st.res.prefill_tok_per_s = static_cast<double>(bc.N_p) / (st.res.prefill_ms / 1000.0);
                }

                const int32_t first_tok = gpu_buf_.h_out_tokens[b];
                picked_first[b] = first_tok;
                const DeviceRowLogprobOut* lp_ptr =
                    (sub_any_logprobs && st.req.sampling.logprobs >= 0) ? &h_sample_lps_[b] : nullptr;

                if (st.req.max_new_tokens <= 0) {
                    st.res.finish_reason = "length";
                    keep_slot[b] = false;
                } else {
                    keep_slot[b] = deliver_emitted_token(st, first_tok, TokenSource::Target, lp_ptr);
                }
            }

            // Save full-prompt Tier-1 checkpoints after TTFT delivery and before slot retirement!
            for (int b = 0; b < sub_B; ++b) {
                BatchCand& bc  = cands[cur - static_cast<size_t>(sub_B - b)];
                ActiveSlot& st = *bc.st;
                // Batched prefill has materialized the full FFN residual for
                // every row. Fill the MTP ring after first-token delivery.
                const auto off = slices[b].row_off;
                if (mtp_.enabled() && !mtp_.prefill(st.slot_id, gpu_buf_.d_R + size_t(off) * kHcDim,
                        h_toks.data() + off, bc.L_0, bc.rem, bc.N_p, gpu_buf_.d_prefill_toks + off)) {
                    st.res.ok = false;
                    st.res.finish_reason = "error";
                    st.res.error_message = "Batched MTP prompt KV initialization failed";
                    retire_slot(st);
                    continue;
                }
                if (cfg_.enable_prefix_cache && prefix_cache_.enabled() && bc.N_p >= 8) {
                    prefix_cache_.save_checkpoint(
                        st.req.session_id, st.req.prompt_tokens.data(), bc.N_p, st.slot_id,
                        attn_pool_, gpu_buf_.d_ple_hist,
                        gpu_buf_.d_head_mixed + static_cast<size_t>(b) * kHiddenSize,
                        stream_, bc.need_log ? -1 : picked_first[b]);
                }
                if (!keep_slot[b]) {
                    retire_slot(st);
                } else {
                    st.pending_anchor = picked_first[b];
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 2: Extract a target-conditioned draft and optional continuation.
    // ------------------------------------------------------------------------
    static bool draft_covered(int32_t id) {
        return id >= 0 && (id < kDraftCommonRows || (id >= kDraftTailStart && id < kVocabSize));
    }

    bool compact_draft(const ActiveSlot& st) const {
        static const bool force_full = std::getenv("SF_DFLASH_FULL_HEAD") != nullptr;
        const auto first = st.seq_tokens.end() - std::min<size_t>(31, st.seq_tokens.size());
        const auto& vocab = weights_.draft_vocab;
        if (vocab.enabled()) {
            if (vocab.extended.empty()) return true;
            // Pay for the second tier only while it is in active use.
            // SF_ADAPTIVE_VOCAB=0 reproduces the always-wide R5 head.
            static const bool adaptive = [] {
                const char* mode = std::getenv("SF_ADAPTIVE_VOCAB");
                return !mode || std::atoi(mode) != 0;
            }();
            if (!adaptive) return false;
            int hits = vocab.in_second_tier(st.pending_anchor);
            for (auto it = first; it != st.seq_tokens.end(); ++it)
                if (vocab.in_second_tier(*it) && ++hits >= 2) return false;
            return true;
        }
        return !force_full && draft_covered(st.pending_anchor) &&
               std::all_of(first, st.seq_tokens.end(), draft_covered);
    }

    void read_draft(DFlash2Lattice& lat, int start, int rows, int k, int offset = 0) const {
        static_assert(kDfMaxBlockSize - 1 <= DFlash2Lattice::kMaxPositions);
        lat.top_k = k;
        lat.has_pairs = lat.pairs_include_unary = lat.has_primary_path = true;
        lat.num_positions = offset + rows;
        std::copy_n(gpu_buf_.h_df2_draft_ids + start, rows, lat.primary_ids + offset);
        std::copy_n(gpu_buf_.h_df2_conf + start, rows, lat.primary_conf + offset);
        for (int j = 0; j < rows; ++j) {
            const int row = start + j;
            std::copy_n(gpu_buf_.h_df2_top_ids + row*k, k, lat.cand_id[offset+j]);
            std::copy_n(gpu_buf_.h_df2_top_lps + row*k, k, lat.cand_lp[offset+j]);
            for (int prev = 0; prev < k; ++prev)
                std::copy_n(gpu_buf_.h_df2_pairs + (row*k+prev)*k, k, lat.pairs[offset+j][prev]);
        }
    }

    void maybe_extend_draft(const ActiveSlot& st, int budget, int remaining, DFlash2Lattice& lat) {
        constexpr int horizon = kDfBlockSize - 1;
        if (!cfg_.allow_two_block_df || budget < 2 * horizon + 1 || remaining <= 2 * horizon ||
            cfg_.spec_max_chain < 2 * horizon || st.req.sampling.temperature > 0) return;

        // The ring reserves 64 extra positions beyond the visible window. The
        // second pass reads speculative K/V from the first and replaces its last
        // mask with the predicted anchor. Only target-verified taps are committed.
        float reach = 1.0f;
        for (int p = 0; p < horizon; ++p) reach *= lat.primary_conf[p];
        if (st.neural.extend(reach)) {
            // extend_neural_plan can fill these positions without another
            // graph replay if the first block continues a verified span.
            if (st.edits && st.edits->copy.continuation(lat.primary_ids, horizon, 8, 6).size() >= 7)
                return;
            auto& in = *gpu_buf_.h_draft;
            in.tokens[0] = lat.primary_ids[horizon - 1];
            in.positions[0] = st.committed_len + horizon;
            const bool compact = compact_draft(st) &&
                (weights_.draft_vocab.enabled() || std::all_of(lat.primary_ids, lat.primary_ids + horizon, draft_covered));
            if (run_df2_batch(draft_shape(1, kDfBlockSize, compact, false)))
                read_draft(lat, 0, horizon, single_k_, horizon);
        }
    }

    // Index verified history lazily, after TTFT. Restrict the more expensive
    // structural index to the recent tail, even for a 1M-token document.
    bool propose_edit(ActiveSlot& st, int cap, int& copy_offered) {
        const size_t n = st.suffix.size();
        const int32_t* tokens = st.suffix.data();
        if (cap <= 0 || !n) return false;
        if (!st.edits || n - st.edits->start > 32768) {
            st.edits = std::make_unique<EditState>();
            st.edits->start = st.edits->indexed = n - std::min<size_t>(n, 8192);
        }
        auto& edit = *st.edits;
        auto& copy = edit.copy;
        copy.add_source_tokens(tokens + edit.indexed, n - edit.indexed);
        edit.indexed = n;
        if (st.res.generated_tokens == 1 && !st.req.prediction_tokens.empty())
            copy.set_prediction(std::move(st.req.prediction_tokens), st.pending_anchor);
        auto chain = copy.propose_copy(tokens, n, cap);
        // A four-token suffix is useful again after a successful copy.
        // A fresh incidental match needs greater support before skipping
        // the neural block, especially in tables and ordinary prose.
        const bool locked = copy.predicted() || copy.resumed() ||
                            copy.last_match() >= (copy.current_width() > 8 ? 4 : 8);
        const bool from_copy = locked && chain.size() >= size_t(std::min(4, cap));
        if (!from_copy) {
            if (!st.req.sam_literals || cap < 8) return false;
            const auto& literals = *st.req.sam_literals;
            const auto* recent = tokens + edit.start;
            const size_t length = n - edit.start;
            edit.sam.append(recent, length, literals);
            chain = edit.sam.extend_chain(recent, length, literals, cap);
            if (chain.size() < 8) return false;
        }
        st.step_plan = TreePlanner::build_copy_chain(st.pending_anchor, st.committed_len, chain);
        if (from_copy) copy_offered = st.step_plan.primary_depth;
        return st.step_plan.num_nodes > 1;
    }

    // A confident neural block may end inside a known edited span. Probe
    // its continuation without training on any hypothetical token.
    static void extend_neural_plan(ActiveSlot& st, int cap) {
        auto& pl = st.step_plan;
        const int n = pl.num_nodes;
        if (!st.edits || n < 4 || n != pl.max_depth + 1 || n > cap) return;
        if ((n == kDfBlockSize || n == kDfMaxBlockSize) && pl.reach_prob[n - 1] >= 0.28f && cap >= n + 3) {
            const int room = cap + 1 - n;
            auto tail = st.edits->copy.continuation(pl.tokens + 1, n - 1, room, 6);
            if (tail.size() < 4 && st.req.sam_literals && st.suffix.size() > st.edits->start) {
                const int32_t* recent = st.suffix.data() + st.edits->start;
                const size_t len = st.suffix.size() - st.edits->start;
                const auto& literals = *st.req.sam_literals;
                st.edits->sam.append(recent, len, literals);
                tail = st.edits->sam.extend_chain(recent, len, literals, room, pl.tokens + 1, n - 1);
            }
            if (tail.size() >= 4) {
                for (int32_t tok : tail) TreePlanner::extend_chain(pl, tok);
                return;
            }
        }
        const auto& recycler = st.edits->recycler;
        static const bool r10_rec3 = [] {
            const char* v = std::getenv("SF_R10_RECYCLER3");
            return !(v && *v == '0');
        }();
        if (r10_rec3 && n >= 4 && pl.reach_prob[n - 1] >= 0.35f) {
            int32_t next3 = recycler.lookup3(pl.tokens[n - 3], pl.tokens[n - 2], pl.tokens[n - 1]);
            if (next3 >= 0 && next3 != pl.tokens[n - 1]) {
                for (int j = n; j <= std::min(cap, n + 3); ++j) {
                    int32_t nxt = recycler.lookup3(pl.tokens[j - 3], pl.tokens[j - 2], pl.tokens[j - 1]);
                    if (nxt < 0 || nxt == pl.tokens[j - 1] || !TreePlanner::extend_chain(pl, nxt)) break;
                }
                if (pl.num_nodes > n) return;
            }
        }
        if (n == pl.bucket_m && (pl.reach_prob[n - 1] < 0.30f ||
            recycler.lookup(pl.tokens[n - 4], pl.tokens[n - 3]) != pl.tokens[n - 2])) return;
        if (recycler.lookup(pl.tokens[n - 3], pl.tokens[n - 2]) != pl.tokens[n - 1]) return;
        for (int j = n; j <= std::min(cap, n + 3); ++j) {
            int32_t next = recycler.lookup(pl.tokens[j - 2], pl.tokens[j - 1]);
            if (next < 0 || next == pl.tokens[j-1] || !TreePlanner::extend_chain(pl, next)) break;
        }
    }

    // ------------------------------------------------------------------------
    // Step 3: Multi-Stream Continuous-Batching & Speculative Tree Decode Step
    // ------------------------------------------------------------------------
    void run_decode_batch_step(std::span<ActiveSlot*> batch) {
        const int C = static_cast<int>(batch.size());
        if (C <= 0) return;
        // Opt-in validation only. The additional completion boundary disambiguates
        // commit work from the following draft on both backends.
        static const bool profile = std::getenv("SF_STEP_TRACE") != nullptr;
        const auto mark = [&] { return profile ? Clock::now() : Clock::time_point{}; };
        const auto step_start = Clock::now();

#ifdef SF_DIRECT
        const unsigned slot = step_++ % 4;
        if (gpu::wait_ticket(retired_[slot]) != cudaSuccess) {
            for (auto* st : batch) {
                st->res.ok = false;
                st->res.error_message = "Decode control retirement failed";
                st->res.finish_reason = "error";
                retire_slot(*st);
            }
            return;
        }
        Binding binding(*this, slot);
        auto* h_sample_params_ = controls_[slot].params;
        auto* d_sample_params_ = device_controls_[slot].params;
        auto* h_penalty_hist_ = controls_[slot].penalties;
        auto* d_penalty_hist_ = device_controls_[slot].penalties;
#endif
        // Parity tests can select a drafter per request without a model reload.
        // The _tc suffix pads the reference path to at least eight rows.
        int force_min_bucket = 1;
        auto parse_req_spec_tag = [&](const std::string& sid, DrafterMode& io_mode, int& io_budget) -> bool {
            if (sid.rfind("__spec:", 0) != 0) return false;
            const std::string rest = sid.substr(7);
            const size_t colon = rest.find(':');
            std::string mstr = (colon == std::string::npos) ? rest : rest.substr(0, colon);
            if (colon != std::string::npos) {
                io_budget = std::max(1, std::atoi(rest.substr(colon + 1).c_str()));
            }
            if (mstr.size() > 3 && mstr.substr(mstr.size() - 3) == "_tc") {
                force_min_bucket = std::max(force_min_bucket, 8);
                mstr.resize(mstr.size() - 3);
            }
            if (mstr == "none" || io_budget <= 1) { io_mode = DrafterMode::None; io_budget = 1; }
            else if (mstr == "df2" || mstr == "dflash2") io_mode = DrafterMode::DFlash2;
            else if (mstr == "sfx" || mstr == "suffix")  io_mode = DrafterMode::Suffix;
            else if (mstr == "hyb" || mstr == "hybrid")  io_mode = DrafterMode::Hybrid;
            return true;
        };

        // Bound the sum of the per-slot budgets by the 64-bit ancestry mask.
        // Larger batches keep the independent-root attention fast path.
        DrafterMode eff_drafter = cfg_.drafter;
        int eff_budget          = cfg_.spec_tree_budget;
        const bool scoring = C == 1 && batch[0]->req.sampling.logprobs >= 0;
        if (scoring) {
            eff_budget = 1;
        } else if (C == 1) {
            (void)parse_req_spec_tag(batch[0]->req.session_id, eff_drafter, eff_budget);
        }
        static const int draft_limit = [] {
            const char* value = std::getenv("SF_DFLASH_BATCH_LIMIT");
            return value ? std::clamp(std::atoi(value), 1, kMaxDraftSlots) : 4;
        }();
        static const int c2_budget = [] {
            const char* value = std::getenv("SF_DFLASH_C2_BUDGET");
            return value ? std::clamp(std::atoi(value), 2, 16) : 4;
        }();
        const bool spec_enabled = (eff_drafter != DrafterMode::None && eff_budget > 1);
        int per_slot_budget = 1;
        if (spec_enabled) {
            if (C == 1)             per_slot_budget = std::clamp<int>(eff_budget, 2, kMaxSpecTreeNodes);
            else if (C <= draft_limit)
                per_slot_budget = std::min<int>({eff_budget, (C <= 2) ? c2_budget : 4, kMaxTreeNodes / C});
            else if (C <= 8)
                per_slot_budget = std::min<int>({eff_budget, 8, kMaxTreeNodes / C});
            else                    per_slot_budget = 1;
        }

        const bool save_checkpoints = cfg_.enable_prefix_cache && prefix_cache_.enabled();
        bool needs_df2_history[kMaxTreeNodes]{};
        int copy_offered[kMaxTreeNodes]{};
        int neural_offered[kMaxTreeNodes]{};
        const bool use_suffix =
            (eff_drafter == DrafterMode::Hybrid || eff_drafter == DrafterMode::Suffix) &&
            (per_slot_budget > 1);

        // 1. Build per-slot speculative tree plans & pack into global batch `[0 .. total_rows - 1]`
        int total_rows = 0;
        bool batch_needs_logits   = false;
        bool batch_any_penalties  = false;
        bool batch_any_logprobs   = false;

        DecodeStepMetaBlob& hm = *gpu_buf_.h_meta_pinned;
        struct Proposal {
            int budget = 0;
            int draft_index = -1;
            bool suffix = false;
            bool neural = false;
            bool compact = false;
            int mtp_depth = 0;
            bool steer = false;
        } proposals[kMaxTreeNodes]{};
        DraftShape shape{0, std::min(kDfBlockSize, per_slot_budget), 0};

        for (int i = 0; i < C; ++i) {
            ActiveSlot& st = *batch[static_cast<size_t>(i)];
            const int rem_gen = st.req.max_new_tokens - st.res.generated_tokens;

            DrafterMode slot_mode = eff_drafter;
            // A slot can resume neural drafting when the rest of its batch
            // retires. Determine that eligibility before the batch row cap.
            int slot_b = std::max(1, eff_budget);
            if (!scoring) (void)parse_req_spec_tag(st.req.session_id, slot_mode, slot_b);
            needs_df2_history[i] = slot_b > 1 &&
                (slot_mode == DrafterMode::Hybrid || slot_mode == DrafterMode::DFlash2);
            slot_b = std::min({slot_b, per_slot_budget, rem_gen});
            const bool slot_df2 = C <= draft_limit && weights_.dflash2.loaded && needs_df2_history[i];
            bool slot_sfx = use_suffix &&
                (slot_mode == DrafterMode::Hybrid || slot_mode == DrafterMode::Suffix);

            // Never delay first-token delivery for indexing. If a large
            // batch shrinks, initialize from all tokens verified so far.
            if (slot_sfx && slot_b > 1 && !st.suffix_ready) {
                // Bound the advisory index independently of the full target context.
                const size_t history = std::min<size_t>(st.seq_tokens.size(), 131072);
                suffix_pool_.checkout_or_sync(st.req.session_id,
                    st.seq_tokens.data() + (st.seq_tokens.size() - history), history, st.suffix);
                st.suffix.append(st.pending_anchor);
                st.suffix_ready = true;
            }

            if (C == 1 && spec_enabled) {
                if (!st.req.sam_literals) st.req.sam_literals = default_sam_literals_;
                if (!st.edits) {
                    st.edits = std::make_unique<EditState>();
                    const size_t n = st.suffix.size();
                    st.edits->start = st.edits->indexed = n - std::min<size_t>(n, 8192);
                }
            }
            // In multi-stream batches (C >= 2), only expand Suffix tokens on high-certainty Order-6/12 matches
            // so general prose stays in compact M = C Tensor Core buckets without wasted MoE DRAM traffic!
            if (C >= 2 && slot_sfx && slot_b > 1 && st.req.prediction_tokens.empty() &&
                !(st.edits && st.edits->copy.predicted())) {
                SuffixBranchProposal peek_c{};
                if (st.suffix.propose_branches(slot_b, 1, &peek_c) <= 0 || peek_c.match_len < 6) {
                    slot_sfx = false;
                }
            }

            const int cap = std::min(slot_b - 1, std::clamp(cfg_.spec_max_chain, 1, kMaxSpecTreeNodes - 1));
            // A long verified edit can use the chain limit without also
            // increasing the neural search budget or multi-slot row quota.
            const int copy_cap = C == 1 && slot_mode == DrafterMode::Hybrid && slot_b > kDfBlockSize
                ? std::min({cfg_.spec_max_chain, kMaxSpecTreeNodes - 1, rem_gen - 1,
                            cfg_.max_context - st.committed_len - 4})
                : cap;
            if (slot_mode == DrafterMode::Mtp && mtp_.enabled()) {
                st.step_plan = TreePlanner::build_single_token(st.pending_anchor, st.committed_len);
                proposals[i].mtp_depth = std::max(0, std::min({
                    mtp_depth_, cap, cfg_.max_context - st.committed_len - 2}));
            } else if (slot_b <= 1 || (!slot_df2 && !slot_sfx) || rem_gen <= 0 ||
                st.committed_len + slot_b + 2 >= cfg_.max_context) {
                st.step_plan = TreePlanner::build_single_token(st.pending_anchor, st.committed_len);
            } else if (slot_sfx && (C == 1 || !st.req.prediction_tokens.empty() || st.edits) &&
                       st.req.sampling.temperature <= 0.25f && propose_edit(st, copy_cap, copy_offered[i])) {
                // The same target forward and exact walk below verify every
                // copy, substitution and skeleton proposal.
            } else {
                // A long match can supply the proposals without a draft pass.
                bool skip_df2_for_sfx_lockon = false;
                if (slot_df2 && slot_sfx &&
                    (!std::isfinite(st.req.sampling.temperature) || st.req.sampling.temperature <= 0.25f)) {
                    SuffixBranchProposal peek{};
                    const int min_match = TreePlanner::suffix_skip_threshold(
                        slot_b, cfg_.spec_max_chain, st.req.sampling.temperature);
                    if (st.suffix.propose_branches(16, 1, &peek) > 0 &&
                        peek.match_len >= min_match && peek.length >= 8) {
                        skip_df2_for_sfx_lockon = true;
                    }
                }

                auto& plan = proposals[i];
                plan.budget = skip_df2_for_sfx_lockon ? std::max(slot_b, std::min(24, copy_cap + 1)) : slot_b;
                plan.suffix = slot_sfx;
                plan.neural = slot_df2 && !skip_df2_for_sfx_lockon;
                if (plan.neural) {
                    if (C == 1 && slot_mode == DrafterMode::Hybrid) {
                        plan.steer = steering_ && shape.width == kDfBlockSize;
                        static const int r10_long = [] {
                            const char* v = std::getenv("SF_R10_LONG");
                            return v ? std::atoi(v) : 0;
                        }();
                        const bool eff_long = long_mode_
                            ? (long_mode_ == 2 || st.try_long)
                            : (r10_long >= 2 || (r10_long >= 1 && st.try_long));
                        if (eff_long && rem_gen >= kDfMaxBlockSize &&
                            slot_b > kDfBlockSize && cfg_.spec_max_chain >= kDfMaxBlockSize - 1 &&
                            cfg_.max_context - st.committed_len >= kDfMaxBlockSize + 3 &&
                            st.req.sampling.temperature <= 0.f) {
                            shape.width = kDfMaxBlockSize;
                            plan.budget = std::max(plan.budget, shape.width);
                        }
                    }
                    plan.compact = compact_draft(st);
                    shape.compact += plan.compact;
                    ++shape.count;
                }
            }
        }

        const auto draft_start = mark();
        if (shape.count) {
            shape = draft_shape(shape.count, shape.width, shape.compact, C == 1 && proposals[0].steer);
            if (shape.mtp_quarters) {
                const int pend = mtp_.pending_for(batch[0]->slot_id);
                if (mtp_.has_pending() && pend == 0) (void)mtp_.flush_pending();
                shape.mtp_pending = pend;
            }
            // Cluster by vocabulary coverage without reordering the verifier.
            // Each slot's convolution starts at a fresh anchor.
            auto& in = *gpu_buf_.h_draft;
            int common = 0, full = shape.compact;
            std::fill_n(in.tokens, shape.width * shape.count, kDfMaskTokenId);
            for (int i = 0; i < C; ++i) {
                auto& plan = proposals[i];
                if (!plan.neural) continue;
                auto& st = *batch[i];
                const int j = plan.draft_index = plan.compact ? common++ : full++;
                in.tokens[j * shape.width] = st.pending_anchor;
                in.positions[j] = st.committed_len;
                in.slots[j] = st.slot_id;
                const auto& vocab = weights_.draft_vocab;
                if (vocab.enabled()) {
                    st.draft_context.fill(vocab, st.seq_tokens, st.pending_anchor, in.context[j]);
                    if (!plan.compact) {
                        // Keep the underlying ring intact for later tier changes.
                        for (auto& id : in.context[j])
                            if (vocab.in_second_tier(id)) id = -1;
                    }
                }
            }
            // Never feed the planner a previous batch's mapped output.
            if (!run_df2_batch(shape)) {
                for (int i = 0; i < C; ++i) proposals[i].neural = proposals[i].steer = false;
            } else {
                if (shape.mtp_pending > 0) mtp_.clear_pending();
                if (shape.mtp_quarters) ++batch[0]->res.mtp_proposed;
            }
        }

        if (mtp_.enabled()) {
            for (int i = 0; i < C; ++i) {
                auto& plan = proposals[i];
                if (plan.mtp_depth <= 0) continue;
                auto& st = *batch[i];
                int32_t context[kDraftContextRows];
                std::fill_n(context, kDraftContextRows, -1);
                const auto& vocab = weights_.draft_vocab;
                if (vocab.enabled()) {
                    st.draft_context.fill(vocab, st.seq_tokens, st.pending_anchor, context);
                    for (auto& id : context) if (vocab.in_second_tier(id)) id = -1;
                }
                NativeMtp::Prediction pred;
                if (!mtp_.propose(st.slot_id, st.committed_len, st.pending_anchor, plan.mtp_depth,
                                  context, pred)) {
                    for (auto* seq : batch) {
                        seq->res.ok = false;
                        seq->res.error_message = "Native MTP proposal failed";
                        seq->res.finish_reason = "error";
                        retire_slot(*seq);
                    }
                    return;
                }
                st.res.mtp_proposed += plan.mtp_depth;
                auto& tree = st.step_plan;
                for (int j = 0; j < plan.mtp_depth; ++j) {
                    if (!TreePlanner::extend_chain(tree, pred.tokens[j])) break;
                    tree.source[j + 1] = TokenSource::Mtp;
                }
            }
        }

        const auto draft_end = mark();
        for (int i = 0; i < C; ++i) {
            auto& st = *batch[i];
            const auto& plan = proposals[i];
            const int slot_b = plan.budget;
            if (slot_b > 1) {
                const int rem_gen = st.req.max_new_tokens - st.res.generated_tokens;
                const int cap = std::min(slot_b - 1, std::clamp(cfg_.spec_max_chain, 1, kMaxSpecTreeNodes - 1));
                DFlash2Lattice lat{};
                if (plan.neural) {
                    read_draft(lat, plan.draft_index * (shape.width - 1), shape.width - 1, shape.top_k);
                    if (C == 1) lat.policy = tree_policy_;
                    if (C == 1 && shape.width == kDfBlockSize) maybe_extend_draft(st, slot_b, rem_gen, lat);
                }
                SamplingParams proposal = st.req.sampling;
                proposal.seed = st.effective_seed;
                st.step_plan = TreePlanner::build_hybrid_tree(
                    st.pending_anchor,
                    st.committed_len,
                    std::min(slot_b, kMaxTreeNodes - total_rows - (C - 1 - i)),
                    std::min(rem_gen, 1 + std::clamp(cfg_.spec_max_chain, 1, kMaxSpecTreeNodes - 1)),
                    proposal,
                    plan.neural ? &lat : nullptr,
                    plan.suffix ? &st.suffix : nullptr,
                    bucket_costs_,
                    plan.neural,
                    st.neural.calibration_alpha(),
                    C == 1 && st.neural.obs_predicted > 0 ? st.neural.rate : -1.f,
                    C == 1 && slot_b > kDfBlockSize
                        ? std::min({cfg_.spec_max_chain + 1, rem_gen, cfg_.max_context - st.committed_len - 3})
                        : 0);
                if (plan.neural) {
                    neural_offered[i] = std::min(st.step_plan.primary_depth, kDfBlockSize - 1);
                    extend_neural_plan(st, C == 1 && slot_b > kDfBlockSize
                        ? std::min({cfg_.spec_max_chain, rem_gen - 1, kMaxSpecTreeNodes - 1,
                                    cfg_.max_context - st.committed_len - 4}) : cap);
                }
            }

            st.batch_row0 = total_rows;
            gpu_buf_.h_past_pinned[st.slot_id] = st.committed_len;

            const SpecTreePlan& pl = st.step_plan;
            for (int m = 0; m < pl.num_nodes; ++m) {
                const int g = st.batch_row0 + m;
                hm.token_ids[g]  = pl.tokens[m];
                hm.slots[g]      = st.slot_id;
                hm.positions[g]  = pl.positions[m];
                hm.parent_idx[g] = (pl.parent_row[m] >= 0) ? (st.batch_row0 + pl.parent_row[m]) : -1;
                hm.tree_mask[g]  = (pl.tree_anc_mask[m] << static_cast<uint32_t>(st.batch_row0));
                hm.active_row[g] = 1u;

                // Exact Layer-1 PLE `prev2_ids` (`[2*g] = t-2`, `[2*g+1] = t-1`) along tree ancestors!
                int32_t prev1 = -1;
                int32_t prev2 = -1;
                if (pl.parent_row[m] >= 0) {
                    const int p1 = pl.parent_row[m];
                    prev1 = pl.tokens[p1];
                    if (pl.parent_row[p1] >= 0) {
                        prev2 = pl.tokens[pl.parent_row[p1]];
                    } else if (st.committed_len >= 1) {
                        prev2 = st.seq_tokens[static_cast<size_t>(st.committed_len - 1)];
                    }
                } else {
                    if (st.committed_len >= 1) prev1 = st.seq_tokens[static_cast<size_t>(st.committed_len - 1)];
                    if (st.committed_len >= 2) prev2 = st.seq_tokens[static_cast<size_t>(st.committed_len - 2)];
                }
                hm.prev2_ids[2 * g]     = prev2;
                hm.prev2_ids[2 * g + 1] = prev1;
            }

            total_rows += pl.num_nodes;
            if (request_needs_full_logits(st.req.sampling)) batch_needs_logits  = true;
            if (request_has_penalties(st.req.sampling))     batch_any_penalties = true;
            if (st.req.sampling.logprobs >= 0)              batch_any_logprobs  = true;

            st.res.decode_steps++;
            st.res.draft_depth_offered       += pl.primary_depth;
            st.res.draft_tree_nodes_verified += std::max(0, pl.num_nodes - 1);
            total_decode_steps_.fetch_add(1, std::memory_order_relaxed);
            total_draft_offered_.fetch_add(static_cast<uint64_t>(pl.primary_depth), std::memory_order_relaxed);
        }

        const int M_bucket = clamp_decode_bucket(std::max(total_rows, force_min_bucket));
        for (int g = total_rows; g < M_bucket; ++g) {
            hm.token_ids[g]        = 0;
            hm.slots[g]            = batch[0]->slot_id;
            hm.positions[g]        = -1;
            hm.parent_idx[g]       = -1;
            hm.tree_mask[g]        = (g < 64) ? (1ULL << g) : 0ULL;
            hm.prev2_ids[2 * g]    = -1;
            hm.prev2_ids[2 * g + 1]= -1;
            hm.active_row[g]       = 0u;
        }

        // 2. Upload step metadata & launch 40-Layer Target CUDA Graph!
        const auto t_v0 = Clock::now();
#ifndef SF_DIRECT
        cudaMemcpyAsync(gpu_buf_.d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(gpu_buf_.d_past_lens, gpu_buf_.h_past_pinned,
                        static_cast<size_t>(total_slots_) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);

#endif
        prime_ple(hm.token_ids, hm.prev2_ids, total_rows);
        // Every live slot contributes at least one row. Equality excludes
        // every speculative child, independently of the padded graph bucket.
        const bool independent_roots = C >= 2 && C == total_rows;
        const bool replay_root = !fuse_gdn_root(M_bucket, independent_roots);
        bool all_dense = true;
        for (int g = 0; g < total_rows; ++g) {
            if (hm.positions[g] >= kQsaIdxSelectionCap) {
                all_dense = false;
                break;
            }
        }
        const auto target_start = mark();
        run_target_forward_bucket(M_bucket, batch_needs_logits, independent_roots, all_dense);

        // 3. If any slot uses stochastic sampling, penalties, or logprobs, run GPU Coupled Gumbel-Max!
        if (batch_needs_logits) {
            int pen_cursor = 0;
            for (int i = 0; i < C; ++i) {
                const ActiveSlot& st   = *batch[static_cast<size_t>(i)];
                const SpecTreePlan& pl = st.step_plan;
                const SamplingParams& sp = st.req.sampling;
                const bool slot_pen    = request_has_penalties(sp);

                int slot_hist_off = pen_cursor;
                int slot_max_h    = 0;
                if (slot_pen && st.committed_len > 0) {
                    slot_max_h = std::min<int>(st.committed_len, std::min<int>(sp.penalty_last_n, 192));
                    if (pen_cursor + slot_max_h <= kMaxPenHistFlat) {
                        for (int h = 0; h < slot_max_h; ++h) {
                            h_penalty_hist_[pen_cursor + h] =
                                st.seq_tokens[static_cast<size_t>(st.committed_len - slot_max_h + h)];
                        }
                        pen_cursor += slot_max_h;
                    } else {
                        slot_max_h = 0;
                    }
                }

                for (int m = 0; m < pl.num_nodes; ++m) {
                    const int g = st.batch_row0 + m;
                    DeviceRowSampleParams& rp = h_sample_params_[g];
                    rp               = DeviceRowSampleParams{};
                    rp.seed          = st.effective_seed;
                    rp.draw_pos      = pl.positions[m];
                    const auto window = penalty_window(pl.tree_anc_mask[m], pl.depth[m] + 1,
                                                       slot_max_h, slot_pen ? sp.penalty_last_n : 0);
                    rp.tree_anc_mask = window.ancestors;
                    rp.temperature   = sp.temperature;
                    rp.top_p         = sp.top_p;
                    rp.min_p         = sp.min_p;
                    rp.top_k         = sp.top_k;
                    rp.rep_penalty   = sp.repetition_penalty;
                    rp.freq_penalty  = sp.frequency_penalty;
                    rp.pres_penalty  = sp.presence_penalty;
                    rp.hist_offset   = slot_hist_off + (slot_max_h - window.prior);
                    rp.hist_len      = window.prior;
                    rp.slot_row0     = st.batch_row0;
                    rp.want_logprobs = sp.logprobs;
                    rp.active        = 1u;
                    if (sp.transform)
                        transform_row(st, gpu_buf_.d_logits + size_t(g)*kVocabSize, rp, &pl, m);
                }
            }
            for (int g = total_rows; g < M_bucket; ++g) {
                h_sample_params_[g]        = DeviceRowSampleParams{};
                h_sample_params_[g].active = 0u;
            }

#ifndef SF_DIRECT
            cudaMemcpyAsync(d_sample_params_, h_sample_params_,
                            static_cast<size_t>(M_bucket) * sizeof(DeviceRowSampleParams),
                            cudaMemcpyHostToDevice, stream_);
            if (batch_any_penalties && pen_cursor > 0) {
                cudaMemcpyAsync(d_penalty_hist_, h_penalty_hist_,
                                static_cast<size_t>(pen_cursor) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_);
            }

#endif
            launch_coupled_gumbel_sample(
                gpu_buf_.d_logits, M_bucket, kVocabSize,
                d_sample_params_, gpu_buf_.d_meta->token_ids, d_penalty_hist_,
                batch_any_penalties, batch_any_logprobs,
                gpu_buf_.d_out_tokens,
                batch_any_logprobs ? d_sample_lps_ : nullptr,
                stream_);
            if (batch_any_logprobs) {
                cudaMemcpyAsync(h_sample_lps_, d_sample_lps_,
                                static_cast<size_t>(total_rows) * sizeof(DeviceRowLogprobOut),
                                cudaMemcpyDeviceToHost, stream_);
            }
        }

        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            for (auto* st : batch) {
                st->res.ok = false;
                st->res.error_message = "Target GPU submission failed";
                st->res.finish_reason = "error";
                retire_slot(*st);
            }
            return;
        }
        const auto target_end = mark();
        if (C == 1 && !batch_needs_logits) {
            bucket_costs_.observe_verify_ms(M_bucket, elapsed_ms(t_v0, Clock::now()),
                                             total_rows, total_rows - 1 - batch[0]->step_plan.primary_depth);
        }

        // 4. Verify each slot's tree, coalesce all accepted-row commits, and deliver tokens!
        struct SlotCommitInfo {
            ActiveSlot* st         = nullptr;
            int         keep_off   = 0;
            int         n_keep     = 0;
            int         pre_len    = 0;
            bool        slot_alive = true;
            bool        commit_df2 = false;
        };

        SlotCommitInfo cinfo[kMaxTreeNodes]{};
        int total_keep = 0;

        for (int i = 0; i < C; ++i) {
            ActiveSlot& st         = *batch[static_cast<size_t>(i)];
            const SpecTreePlan& pl = st.step_plan;
            TreeVerifyOutcome out = TreePlanner::verify_tree_picks(
                pl, gpu_buf_.h_out_tokens + st.batch_row0);
            if (proposals[i].steer && out.num_accepted_tokens > 1 &&
                out.emitted_sources[0] == TokenSource::DFlash) ++st.res.mtp_accepted;
            if (proposals[i].neural) {
                int hits = 0;
                while (hits + 1 < out.num_accepted_tokens && out.emitted_sources[hits] == TokenSource::DFlash)
                    ++hits;
                st.try_long = hits >= kDfBlockSize - 1;
                if (profile && C == 1)
                    std::fprintf(stderr, "[sf-df] width=%d k=%d keep=%d steer=%d offered=%d hits=%d\n",
                        shape.width, shape.top_k, shape.keep, shape.mtp_quarters, pl.primary_depth, hits);
            }
            if (st.edits) {
                // Learn substitutions only from a verified prefix and the
                // subsequent correction. Rejected rows supply hints only.
                st.edits->copy.record_outcome(copy_offered[i], out.num_accepted_tokens - 1);
                for (int m = 0; m < pl.num_nodes; ++m) {
                    const int g = st.batch_row0 + m;
                    st.edits->recycler.record(hm.prev2_ids[2 * g + 1], pl.tokens[m],
                                              gpu_buf_.h_out_tokens[g]);
                    st.edits->recycler.record3(hm.prev2_ids[2 * g], hm.prev2_ids[2 * g + 1],
                                               pl.tokens[m], gpu_buf_.h_out_tokens[g]);
                }
            }
            if (neural_offered[i]) {
                const int offered = neural_offered[i];
                const int count = std::min(offered, out.num_accepted_tokens - 1);
                const int hits = std::count(out.emitted_sources, out.emitted_sources + count, TokenSource::DFlash);
                float pred_df_ev = 0.0f;
                for (int m = 1; m < pl.num_nodes; ++m) {
                    if (pl.source[m] == TokenSource::DFlash && pl.depth[m] <= offered) {
                        pred_df_ev += pl.reach_prob[m];
                    }
                }
                st.neural.observe(hits, offered, pred_df_ev);
            }
            const int keep_off = total_keep;
            int n_keep = 0;
            bool slot_alive = true;
            for (int k = 0; k < out.num_accepted_tokens; ++k) {
                const int global_row = st.batch_row0 + out.accepted_rows[k];
                gpu_buf_.h_accepted_pin[total_keep++] = global_row;
                ++n_keep;

                const DeviceRowLogprobOut* lp_ptr =
                    (batch_any_logprobs && st.req.sampling.logprobs >= 0) ? &h_sample_lps_[global_row] : nullptr;
                int32_t forced = -1;
                if (st.req.guard) forced = st.req.guard(st.res.output_tokens, st.req.max_new_tokens);
                if (st.req.thinking && st.req.answer_now &&
                    st.req.answer_now->load(std::memory_order_relaxed)) forced = kTokThinkEnd;
                if (forced >= 0 && forced != out.emitted_tokens[k]) {
                    out.emitted_tokens[k] = forced;
                    out.emitted_sources[k] = TokenSource::Target;
                    out.num_accepted_tokens = k + 1; // Descendants belong to the old path.
                    lp_ptr = nullptr;
                }
                if (!deliver_emitted_token(st, out.emitted_tokens[k], out.emitted_sources[k], lp_ptr)) {
                    slot_alive = false;
                    break;
                }
            }

            st.decode_accepted_tokens += n_keep;
            total_decode_accepted_toks_.fetch_add(
                static_cast<uint64_t>(n_keep), std::memory_order_relaxed);

            const int pre_len = st.committed_len;
            if (mtp_.enabled() && n_keep &&
#ifdef SF_DIRECT
                !cfg_.hybrid_mtp &&
#endif
                !mtp_.commit(st.slot_id, pre_len, st.pending_anchor, gpu_buf_.d_R,
                             gpu_buf_.h_accepted_pin + keep_off, out.emitted_tokens, n_keep)) {
                st.res.ok = false;
                st.res.finish_reason = "error";
                st.res.error_message = "MTP accepted-path commit failed";
                slot_alive = false;
            }

            if (n_keep > 0) {
                // Advance committed `seq_tokens`: row 0 committed `pending_anchor`, rows `1..n_keep-1`
                // committed `emitted_tokens[0..n_keep-2]`, and `emitted_tokens[n_keep-1]` is new `pending_anchor`!
                st.seq_tokens.push_back(st.pending_anchor);
                for (int k = 0; k + 1 < n_keep; ++k) {
                    st.seq_tokens.push_back(out.emitted_tokens[k]);
                }
                st.committed_len += n_keep;
                st.pending_anchor = out.emitted_tokens[n_keep - 1];
#ifndef SF_DIRECT
                if (st.suffix_ready) st.suffix.append(out.emitted_tokens, n_keep);
#endif
            }

            cinfo[i].st         = &st;
            cinfo[i].keep_off   = keep_off;
            cinfo[i].n_keep     = n_keep;
            cinfo[i].pre_len    = pre_len;
            cinfo[i].slot_alive = slot_alive;
            // Checkpoints are shared by token prefix, even across requests
            // that select different drafters.
            cinfo[i].commit_df2 = n_keep > 0 && weights_.dflash2.loaded &&
                                  (save_checkpoints || (slot_alive && needs_df2_history[i]));
        }

        const auto commit_start = mark();
        if (total_keep > 0) {
#ifdef SF_DIRECT
            bool multi = false;
            int draft_count = 0;
            Df2CommitSlice parts[kMaxTreeNodes]{};
            for (int i = 0; i < C; ++i) {
                const auto& ci = cinfo[i];
                controls_[slot].slices[i] = {ci.st->slot_id, ci.pre_len, ci.keep_off, ci.n_keep};
                multi |= ci.n_keep > 1;
                if (ci.commit_df2) {
                    auto& part = parts[draft_count++];
                    part.slot = ci.st->slot_id;
                    part.pos0 = ci.pre_len;
                    part.row_off = ci.keep_off;
                    part.n_rows = ci.n_keep;
                }
            }
            const bool tape_mtp = cfg_.hybrid_mtp;
            const bool root_appended = tape_mtp && proposals[0].steer;
            static const bool enable_mtp_fuse = [] {
                const char* v = std::getenv("SF_DISABLE_MTP_FUSE");
                return !(v && *v == '1');
            }();
            const int mtp_rows = total_keep - int(root_appended);
            const bool defer_mtp = enable_mtp_fuse && tape_mtp && C == 1 && cinfo[0].slot_alive &&
                                   mtp_rows > 0 && mtp_rows <= 15;
            if (tape_mtp && mtp_.has_pending()) (void)mtp_.flush_pending();
            bool recorded = true;
            auto emit_async = [&] {
                kernels::launch_commit_batch(attn_pool_, gpu_buf_.d_ple_hist, gpu_buf_.d_ple_norm_out,
                    gpu_buf_.d_accepted_idx, device_controls_[slot].slices, C, independent_roots, multi, stream_, replay_root);
            };
            auto emit_prereq = [&] {
                if (tape_mtp) {
                    recorded = mtp_.emit_commit(device_controls_[slot].slices, gpu_buf_.d_R,
                        gpu_buf_.d_accepted_idx, gpu_buf_.d_meta->token_ids, total_keep, root_appended, defer_mtp);
                }
                if (draft_count) {
                    launch_gather_df2_commit_taps(gpu_buf_.d_df2_taps, gpu_buf_.d_accepted_idx,
                        gpu_buf_.d_df2_commit_taps, total_keep, stream_);
                    emit_dflash2_batched_commit_taps(weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_,
                        parts, draft_count, total_keep, gpu_buf_.d_df2_commit_taps, stream_, draft_count == C);
                }
            };
            auto emit = [&] {
                emit_async();
                emit_prereq();
            };
            // Commit scheduling mode: 1=merge (serial Commit -> Draft via DEPENDENT_QMD0, default),
            // 2=fork (DEPENDENT_QMD0/1 Commit_Async || Draft), 0=split (separate PCAS).
            static const int commit_mode = [] {
                if (const char* v = std::getenv("SF_DIRECT_COMMIT_MODE")) {
                    if (std::strcmp(v, "split") == 0 || std::strcmp(v, "0") == 0) return 0;
                    if (std::strcmp(v, "merge") == 0 || std::strcmp(v, "1") == 0) return 1;
                    if (std::strcmp(v, "fork")  == 0 || std::strcmp(v, "2") == 0) return 2;
                }
                if (const char* v = std::getenv("SF_DIRECT_MERGE_COMMIT")) {
                    return std::strcmp(v, "1") == 0 ? 1 : 0;
                }
                return 1;
            }();
            auto capture_pdl = [&](std::unordered_map<unsigned, cudaGraphExec_t>& cache, unsigned key, auto&& fn, bool use_pdl) -> cudaGraphExec_t {
                auto [it, insert] = cache.try_emplace(key, nullptr);
                if (insert && cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                    kernels::PdlScope pdl(use_pdl);
                    fn();
                    const bool pdl_ok = (pdl.status() == cudaSuccess);
                    cudaGraph_t graph = nullptr;
                    if (cudaStreamEndCapture(stream_, &graph) == cudaSuccess && graph) {
                        if (recorded && pdl_ok) cudaGraphInstantiateWithFlags(&it->second, graph, 0);
                        cudaGraphDestroy(graph);
                    }
                    if (!it->second) (void)cudaGetLastError();
                }
                return it->second;
            };
            const bool can_fork = (commit_mode == 2) && cfg_.enable_cuda_graphs &&
                                  C == 1 && draft_count == 1 && cinfo[0].slot_alive && !profile;
            cudaError_t submitted = cudaSuccess;
            if (can_fork) {
                const unsigned akey = slot | (unsigned(C) << 2) | (unsigned(independent_roots) << 16) |
                    (unsigned(multi) << 17) | (unsigned(replay_root) << 20);
                const unsigned pkey = slot | (unsigned(C) << 2) | (unsigned(total_keep) << 9) |
                    (unsigned(bool(draft_count)) << 18) | (unsigned(root_appended) << 19) |
                    (unsigned(defer_mtp) << 21);
                cudaGraphExec_t async_tape  = capture_pdl(commits_async_,  akey, emit_async, true);
                cudaGraphExec_t prereq_tape = capture_pdl(commits_prereq_, pkey, emit_prereq, true);
                if (async_tape && prereq_tape) {
                    submitted = gpu::launch_commit_fork(prereq_tape, async_tape, &retired_[slot]);
                } else {
                    emit();
                    submitted = recorded ? gpu::kick(&retired_[slot]) : cudaErrorInvalidValue;
                }
            } else {
                cudaGraphExec_t tape = nullptr;
                if (cfg_.enable_cuda_graphs && (!draft_count || draft_count == C)) {
                    unsigned key = slot | (unsigned(C) << 2) | (unsigned(total_keep) << 9) |
                        (unsigned(independent_roots) << 16) | (unsigned(multi) << 17) |
                        (unsigned(bool(draft_count)) << 18) | (unsigned(root_appended) << 19) |
                        (unsigned(replay_root) << 20) | (unsigned(defer_mtp) << 21);
                    tape = capture_pdl(commits_, key, emit, C == 1);
                }
                if (tape) {
                    submitted = gpu::launch_commit(tape, commit_mode == 1 && C == 1 && draft_count && cinfo[0].slot_alive, &retired_[slot]);
                } else {
                    emit();
                    submitted = recorded ? gpu::kick(&retired_[slot]) : cudaErrorInvalidValue;
                }
            }
            if (submitted == cudaSuccess && tape_mtp) {
                for (int i = 0; i < C; ++i)
                    mtp_.mark_committed(cinfo[i].st->slot_id, cinfo[i].st->committed_len);
                if (defer_mtp) mtp_.set_pending(cinfo[0].st->slot_id, mtp_rows);
            }
            if (submitted != cudaSuccess) {
                for (int i=0; i<C; ++i) {
                    auto& st = *cinfo[i].st;
                    st.res.ok = false;
                    st.res.error_message = "GPU state commit failed";
                    st.res.finish_reason = "error";
                    cinfo[i].slot_alive = false;
                }
            }
#else
            // Single coalesced H2D upload of all accepted row indices across all `C` slots!
            cudaMemcpyAsync(gpu_buf_.d_accepted_idx, gpu_buf_.h_accepted_pin,
                            static_cast<size_t>(total_keep) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);

            Df2CommitSlice df_slices[kMaxTreeNodes]{};
            int n_df_slices = 0;

            for (int i = 0; i < C; ++i) {
                const SlotCommitInfo& ci = cinfo[i];
                if (ci.n_keep <= 0) continue;
                const int32_t* slot_d_acc = gpu_buf_.d_accepted_idx + ci.keep_off;

                kernels::launch_attn_commit_accepted(
                    attn_pool_, ci.st->slot_id, ci.pre_len,
                    slot_d_acc, nullptr, ci.n_keep, stream_, !replay_root, independent_roots);
                kernels::launch_ple_commit(
                    gpu_buf_.d_ple_hist, ci.st->slot_id, gpu_buf_.d_ple_norm_out,
                    slot_d_acc, nullptr, ci.n_keep, stream_);

                if (ci.commit_df2) {
                    df_slices[n_df_slices].slot    = ci.st->slot_id;
                    df_slices[n_df_slices].pos0    = ci.pre_len;
                    df_slices[n_df_slices].row_off = ci.keep_off;
                    df_slices[n_df_slices].n_rows  = ci.n_keep;
                    ++n_df_slices;
                }
            }

            // Single fused DFlash2 tap gather + `fc` + `hidden_norm` + 5x `(k_proj, v_proj)` across ALL `C` slots
            // (eliminates 31 redundant 13-kernel DFlash2 weight reads per step at `C = 32`!)
            if (n_df_slices > 0) {
                launch_gather_df2_commit_taps(
                    gpu_buf_.d_df2_taps, gpu_buf_.d_accepted_idx,
                    gpu_buf_.d_df2_commit_taps, total_keep, stream_);
                if (n_df_slices == 1 && df_slices[0].row_off == 0 && df_slices[0].n_rows == total_keep) {
                    emit_dflash2_commit_taps(
                        weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_,
                        df_slices[0].slot, df_slices[0].pos0, df_slices[0].n_rows,
                        gpu_buf_.d_df2_commit_taps, stream_);
                } else {
                    emit_dflash2_batched_commit_taps(
                        weights_, gemm_cache_, gemm_ws_, attn_pool_, gpu_buf_,
                        df_slices, n_df_slices, total_keep,
                        gpu_buf_.d_df2_commit_taps, stream_, n_df_slices == C);
                }
            }
#endif
        }

#ifdef SF_DIRECT
        // Token callbacks can stop a request and determine n_keep. Only
        // update suffix indices after the exact commit has been submitted.
        for (int i=0; i<C; ++i) {
            const auto& ci = cinfo[i];
            auto& st = *ci.st;
            if (!st.suffix_ready || !ci.n_keep) continue;
            if (ci.n_keep > 1)
                st.suffix.append(st.seq_tokens.data() + ci.pre_len + 1, ci.n_keep-1);
            st.suffix.append(&st.pending_anchor, 1);
        }
#endif

        {
            const auto submitted = Clock::now();
            std::lock_guard lock(telemetry_mu_);
            if (decode_trace_.size() == 256) decode_trace_.pop_front();
            decode_trace_.push_back({
                std::chrono::duration_cast<std::chrono::microseconds>(submitted.time_since_epoch()).count(),
                C, in_flight_.load(std::memory_order_relaxed), total_rows, M_bucket, total_keep,
                elapsed_ms(step_start, submitted)});
        }
        if (profile) {
            cudaStreamSynchronize(stream_);
            const auto stop = Clock::now();
            std::fprintf(stderr, "[sf-step] %d %d %d %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
                         C, M_bucket, total_keep, elapsed_ms(step_start, draft_start),
                         elapsed_ms(draft_start, draft_end), elapsed_ms(draft_end, t_v0),
                         elapsed_ms(t_v0, target_start), elapsed_ms(target_start, target_end),
                         elapsed_ms(target_end, commit_start), elapsed_ms(commit_start, stop));
        }
        // Commits and subsequent work share the stream. Overlap planning
        // until retirement or prefill reuses the pinned accepted-row buffer.
        // The verify fence always precedes the next decode write to this buffer.
        for (int i = 0; i < C; ++i) {
            if (!cinfo[i].slot_alive) {
                cudaStreamSynchronize(stream_);
                break;
            }
        }
        for (int i = 0; i < C; ++i) {
            if (!cinfo[i].slot_alive) {
                retire_slot(*cinfo[i].st);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Slot Retirement, Multi-Turn Prefix Checkin, & Telemetry Updates
    // ------------------------------------------------------------------------
    void retire_slot(ActiveSlot& st) {
        const auto now = Clock::now();
        st.res.total_ms = elapsed_ms(st.submit_tp, now);
        if (st.has_first_tok) {
            st.res.decode_ms = elapsed_ms(st.first_tok_tp, now);
            if (st.res.decode_ms > 0.05 && st.res.generated_tokens > 1) {
                st.res.decode_tok_per_s =
                    static_cast<double>(st.res.generated_tokens - 1) / (st.res.decode_ms / 1000.0);
            } else if (st.res.total_ms > 0.05 && st.res.generated_tokens >= 1) {
                st.res.decode_tok_per_s =
                    static_cast<double>(st.res.generated_tokens) / (st.res.total_ms / 1000.0);
            }
        }
        if (st.res.decode_steps > 0) {
            st.res.mean_accepted_len =
                static_cast<double>(st.decode_accepted_tokens) / static_cast<double>(st.res.decode_steps);
        }
        if (st.res.draft_depth_offered > 0) {
            st.res.acceptance_rate =
                static_cast<double>(st.res.draft_accepted) / static_cast<double>(st.res.draft_depth_offered);
        }

        // This explicitly enabled parity diagnostic exposes generated token IDs.
        // Never enable it for end-user traffic.
        static const bool trace_ids = std::getenv("SF_TRACE_TOKEN_IDS") != nullptr;
        if (trace_ids) {
            uint64_t key = 14695981039346656037ULL;
            for (int id : st.req.prompt_tokens) key = (key ^ unsigned(id)) * 1099511628211ULL;
            std::string line = "[sf-ids] " + std::to_string(key);
            for (int id : st.res.output_tokens) line += " " + std::to_string(id);
            std::fprintf(stderr, "%s\n", line.c_str());
        }

        // Save completed conversation history into `SessionSuffixPool` & `PrefixCheckpointCache`
        if (st.res.ok && !st.seq_tokens.empty()) {
            if (st.suffix_ready && st.suffix.size() <= 131072)
                suffix_pool_.checkin(st.req.session_id, st.suffix);

            if (st.req.images.empty() && cfg_.enable_prefix_cache && prefix_cache_.enabled() &&
                st.committed_len >= 16 && st.committed_len > st.res.prompt_tokens) {
                prefix_cache_.save_checkpoint(
                    st.req.session_id, st.seq_tokens.data(), st.committed_len,
                    st.slot_id, attn_pool_, gpu_buf_.d_ple_hist,
                    /*d_head_mixed_src=*/nullptr, stream_);
            }
        }

        if (mtp_.enabled()) mtp_.end_slot(st.slot_id);
        // Release slot's physical KV pages beyond floor
        kernels::attn_slot_reset(attn_pool_, st.slot_id, stream_);

        // Record monitor entry for `/api/monitor`
        {
            std::lock_guard<std::mutex> tlock(telemetry_mu_);
            RequestMonitorEntry me{};
            me.request_id           = st.request_id;
            me.prompt_tokens        = st.res.prompt_tokens;
            me.cached_tokens        = st.res.cached_prefix_tokens;
            me.predicted_tokens     = st.res.generated_tokens;
            me.prompt_per_second    = st.res.prefill_tok_per_s;
            me.predicted_per_second = st.res.decode_tok_per_s;
            me.draft_n              = st.res.draft_depth_offered;
            me.draft_n_accepted     = st.res.draft_accepted;
            me.mean_accepted_len    = st.res.mean_accepted_len;
            me.finish_reason        = st.res.finish_reason;
            recent_requests_.push_back(std::move(me));
            if (recent_requests_.size() > 32) recent_requests_.pop_front();
        }

        if (st.res.decode_tok_per_s > 0.0) {
            live_decode_tps_.store(st.res.decode_tok_per_s, std::memory_order_relaxed);
            double prev_peak = peak_decode_tps_.load(std::memory_order_relaxed);
            while (st.res.decode_tok_per_s > prev_peak &&
                   !peak_decode_tps_.compare_exchange_weak(prev_peak, st.res.decode_tok_per_s)) {}
        }

        {
            std::lock_guard<std::mutex> qlock(queue_mu_);
            cancelled_ids_.erase(st.request_id);
        }

        auto cb    = std::move(st.on_done);
        auto final = std::move(st.res);
        st.phase   = SlotPhase::Idle;
        st.suffix_ready = false;
        st.edits.reset();
        st.neural = {};
        st.try_long = false;
        st.draft_context.reset();
        st.seq_tokens.clear();
        st.committed_len = 0;

        in_flight_.fetch_sub(1, std::memory_order_release);
        if (cb) cb(std::move(final));
    }

    void tick_live_throughput() {
        const auto now = Clock::now();
        const double dt_s = elapsed_ms(last_tps_tick_, now) / 1000.0;
        if (dt_s < 0.50) return;

        const uint64_t cur_gen = total_gen_toks_.load(std::memory_order_relaxed);
        const uint64_t delta   = (cur_gen >= last_tick_gen_toks_) ? (cur_gen - last_tick_gen_toks_) : 0;
        const double tps       = static_cast<double>(delta) / dt_s;
        last_tps_tick_         = now;
        last_tick_gen_toks_    = cur_gen;

        if (tps > 0.0) {
            live_decode_tps_.store(tps, std::memory_order_relaxed);
            double prev_peak = peak_decode_tps_.load(std::memory_order_relaxed);
            while (tps > prev_peak && !peak_decode_tps_.compare_exchange_weak(prev_peak, tps)) {}
        } else if (in_flight_.load(std::memory_order_relaxed) == 0) {
            live_decode_tps_.store(0.0, std::memory_order_relaxed);
        }

        std::lock_guard<std::mutex> tlock(telemetry_mu_);
        history_tok_s_.push_back(tps);
        if (history_tok_s_.size() > 60) history_tok_s_.pop_front();
    }

    // ------------------------------------------------------------------------
    // Background Continuous-Batching Scheduler Loop
    // ------------------------------------------------------------------------
    void scheduler_loop() {
        cudaSetDevice(cfg_.device_id);
        std::vector<ActiveSlot*> active_batch;
        active_batch.reserve(static_cast<size_t>(active_slots_));

        while (!stop_sched_.load(std::memory_order_acquire)) {
            // 1. Count currently active decoding slots
            active_batch.clear();
            int64_t used_kv = 0;
            for (auto& s : slots_) {
                if (s.phase == SlotPhase::Decoding) {
                    active_batch.push_back(&s);
                    used_kv += s.committed_len;
                }
            }
            active_decode_cnt_.store(static_cast<int32_t>(active_batch.size()), std::memory_order_relaxed);
            kv_used_tokens_.store(used_kv, std::memory_order_relaxed);

            // 2. If completely idle, block on condition variable (waking every 500 ms for metrics history)
            if (active_batch.empty()) {
                std::unique_lock<std::mutex> lock(queue_mu_);
                queue_cv_.wait_for(lock, std::chrono::milliseconds(500), [&] {
                    return stop_sched_.load(std::memory_order_relaxed) || !pending_queue_.empty();
                });
                if (stop_sched_.load(std::memory_order_acquire)) break;
                // Adaptive HTTP burst coalescing:
                // - True single-stream cached repeats (`preparing_reqs_ == 0` and exact cache hit >= 512 tokens)
                //   fire immediately with 0 us sleep!
                // - Concurrent HTTP bursts (`preparing_reqs_ > 0` while sibling workers parse JSON / run BPE,
                //   or new sockets arriving within a brief 2x 180 us window) coalesce deterministically into ONE batch!
                if (!pending_queue_.empty() && active_slots_ > 1 &&
                    pending_queue_.size() < static_cast<size_t>(active_slots_)) {
                    const bool skip_single_cached =
                        pending_queue_.size() == 1 &&
                        preparing_reqs_.load(std::memory_order_acquire) == 0 &&
                        in_flight_.load(std::memory_order_relaxed) <= 1 &&
                        pending_queue_.front().req.prompt_tokens.size() >= 512 &&
                        prefix_cache_.has_exact(pending_queue_.front().req.prompt_tokens);
                    if (!skip_single_cached) {
                        int idle_checks = 0;
                        for (int spin = 0; spin < 40; ++spin) {
                            const size_t prev_q = pending_queue_.size();
                            if (prev_q >= static_cast<size_t>(active_slots_)) break;
                            const int32_t prep = preparing_reqs_.load(std::memory_order_acquire);
                            if (prep <= 0 && idle_checks >= 2) break;
                            lock.unlock();
                            std::this_thread::sleep_for(std::chrono::microseconds(150));
                            lock.lock();
                            if (stop_sched_.load(std::memory_order_relaxed)) break;
                            if (pending_queue_.size() > prev_q ||
                                preparing_reqs_.load(std::memory_order_acquire) > 0) {
                                idle_checks = 0;
                            } else {
                                ++idle_checks;
                            }
                        }
                    }
                }
            }

            // 3. Admit all pending requests into free slots & run fused batched Prefill + Token #1
            {
                std::vector<ActiveSlot*> free_slots;
                std::vector<PendingJob>  admit_jobs;
                for (auto& s : slots_) {
                    if (s.phase == SlotPhase::Idle) free_slots.push_back(&s);
                }
                if (!free_slots.empty()) {
                    std::lock_guard<std::mutex> lock(queue_mu_);
                    while (!pending_queue_.empty() && admit_jobs.size() < free_slots.size()) {
                        PendingJob job = std::move(pending_queue_.front());
                        pending_queue_.pop_front();
                        if (cancelled_ids_.erase(job.request_id) > 0) {
                            in_flight_.fetch_sub(1, std::memory_order_release);
                            if (job.on_done) {
                                GenerateResult cr{};
                                cr.ok            = false;
                                cr.request_id    = job.request_id;
                                cr.finish_reason = "cancelled";
                                job.on_done(std::move(cr));
                            }
                            continue;
                        }
                        admit_jobs.push_back(std::move(job));
                    }
                }
                if (!admit_jobs.empty()) {
                    free_slots.resize(admit_jobs.size());
                    std::lock_guard<std::mutex> glock(gpu_step_mu_);
                    cudaStreamSynchronize(stream_);
                    admit_and_prefill_batch(free_slots, admit_jobs);
                }
            }

            // 4. Rebuild active decode batch & execute one fused Continuous-Batch / Speculative-Tree step!
            {
                std::lock_guard<std::mutex> glock(gpu_step_mu_);
                active_batch.clear();
                used_kv = 0;
                for (auto& s : slots_) {
                    if (s.phase == SlotPhase::Decoding) {
                        if (is_request_cancelled(s.request_id)) {
                            s.cancelled         = true;
                            s.res.finish_reason = "cancelled";
                            retire_slot(s);
                            continue;
                        }
                        active_batch.push_back(&s);
                        used_kv += s.committed_len;
                    }
                }
                active_decode_cnt_.store(static_cast<int32_t>(active_batch.size()), std::memory_order_relaxed);
                kv_used_tokens_.store(used_kv, std::memory_order_relaxed);

                // A tree can agree on the token yet round its raw logprob
                // differently. Isolate explicit score requests at M=1 while
                // leaving the rest of the batch eligible for speculation.
                size_t ordinary = 0;
                for (auto* slot : active_batch) {
                    if (slot->req.sampling.logprobs >= 0) {
                        run_decode_batch_step({&slot, 1});
                    } else {
                        active_batch[ordinary++] = slot;
                    }
                }
                if (ordinary) run_decode_batch_step({active_batch.data(), ordinary});
            }
            tick_live_throughput();
        }
    }
};

// ============================================================================
// Public sf::Engine Forwarding Methods
// ============================================================================

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

bool Engine::load(const EngineConfig& cfg, std::string* err_out) {
    return impl_->load(cfg, err_out);
}

void Engine::shutdown() {
    if (impl_) impl_->shutdown();
}

bool Engine::is_loaded() const noexcept {
    return impl_ && impl_->loaded_.load(std::memory_order_acquire);
}

const EngineConfig& Engine::config() const noexcept {
    return impl_->cfg_;
}

uint64_t Engine::submit(GenerateRequest req, std::function<void(GenerateResult)> on_done) {
    if (!is_loaded()) {
        if (req.release_preparing_on_submit && impl_) {
            impl_->preparing_reqs_.fetch_sub(1, std::memory_order_release);
        }
        GenerateResult r{};
        r.ok            = false;
        r.finish_reason = "error";
        r.error_message = "Engine is not loaded";
        if (on_done) on_done(std::move(r));
        return 0;
    }
    const bool release_prep = req.release_preparing_on_submit;
    req.release_preparing_on_submit = false;
    const uint64_t id = (req.request_id != 0)
                            ? req.request_id
                            : impl_->next_req_id_.fetch_add(1, std::memory_order_relaxed);
    req.request_id = id;
    impl_->in_flight_.fetch_add(1, std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lock(impl_->queue_mu_);
        impl_->pending_queue_.push_back(Impl::PendingJob{id, Clock::now(), std::move(req), std::move(on_done)});
        if (release_prep) {
            impl_->preparing_reqs_.fetch_sub(1, std::memory_order_release);
        }
    }
    impl_->queue_cv_.notify_one();
    return id;
}

void Engine::note_preparing_request(int delta) noexcept {
    if (!impl_ || delta == 0) return;
    impl_->preparing_reqs_.fetch_add(delta, std::memory_order_acq_rel);
}

void Engine::cancel(uint64_t request_id) {
    if (!impl_ || request_id == 0) return;
    std::lock_guard<std::mutex> lock(impl_->queue_mu_);
    impl_->cancelled_ids_.insert(request_id);
    impl_->queue_cv_.notify_one();
}

GenerateResult Engine::generate(const GenerateRequest& req) {
    std::promise<GenerateResult> prom;
    std::future<GenerateResult>  fut = prom.get_future();
    submit(req, [&prom](GenerateResult r) { prom.set_value(std::move(r)); });
    return fut.get();
}

std::vector<GenerateResult> Engine::generate_batch(const std::vector<GenerateRequest>& reqs) {
    const size_t n = reqs.size();
    std::vector<GenerateResult> results(n);
    if (n == 0) return results;
    if (!is_loaded()) {
        for (auto& r : results) {
            r.ok            = false;
            r.finish_reason = "error";
            r.error_message = "Engine is not loaded";
        }
        return results;
    }

    std::mutex              done_mu;
    std::condition_variable done_cv;
    size_t                  done_cnt = 0;

    // Enqueue ALL `n` requests atomically under one queue lock so the scheduler batches them in lockstep!
    impl_->in_flight_.fetch_add(static_cast<int32_t>(n), std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lock(impl_->queue_mu_);
        const auto now = Clock::now();
        for (size_t i = 0; i < n; ++i) {
            GenerateRequest r = reqs[i];
            const uint64_t id = (r.request_id != 0)
                                    ? r.request_id
                                    : impl_->next_req_id_.fetch_add(1, std::memory_order_relaxed);
            r.request_id = id;
            impl_->pending_queue_.push_back(Impl::PendingJob{
                id,
                now,
                std::move(r),
                [&, i](GenerateResult res) {
                    std::lock_guard<std::mutex> dlock(done_mu);
                    results[i] = std::move(res);
                    if (++done_cnt == n) done_cv.notify_one();
                }});
        }
    }
    impl_->queue_cv_.notify_one();

    std::unique_lock<std::mutex> dlock(done_mu);
    done_cv.wait(dlock, [&] { return done_cnt == n; });
    return results;
}

void Engine::clear_prefix_cache() {
    if (!impl_) return;
    std::lock_guard<std::mutex> glock(impl_->gpu_step_mu_);
    impl_->prefix_cache_.clear(impl_->attn_pool_, impl_->stream_);
    if (impl_->stream_) (void)cudaStreamSynchronize(impl_->stream_);
    impl_->suffix_pool_.clear();
}

EngineStats Engine::stats() const {
    EngineStats s{};
    if (!impl_) return s;
    s.loaded                  = impl_->loaded_.load(std::memory_order_acquire);
    s.model_alias             = impl_->cfg_.model_alias;
    s.architecture            = "qwen4exp";
    s.vocab_size              = kVocabSize;
    s.max_context             = impl_->cfg_.max_context;
    s.max_running             = impl_->active_slots_;
    s.load_time_ms            = impl_->load_time_ms_;
    s.model_mapped_gib        = static_cast<double>(impl_->pack_.file_bytes()) / (1024.0 * 1024.0 * 1024.0);
    s.gpu_workspace_gib       = static_cast<double>(impl_->gemm_ws_bytes_ + impl_->eng_ws_bytes_) / (1024.0 * 1024.0 * 1024.0);
    s.kv_pool_gib             = impl_->kv_pool_gib_;

    s.in_flight_requests      = impl_->in_flight_.load(std::memory_order_relaxed);
    s.active_decode_slots     = impl_->active_decode_cnt_.load(std::memory_order_relaxed);
    s.captured_target_graphs  = impl_->captured_target_cnt_.load(std::memory_order_relaxed);
    s.captured_dflash2_graphs = impl_->captured_df2_cnt_.load(std::memory_order_relaxed);

    s.kv_capacity_tokens      = impl_->kv_capacity_tokens_.load(std::memory_order_relaxed);
    s.kv_used_tokens          = impl_->kv_used_tokens_.load(std::memory_order_relaxed);
    s.kv_pages_total          = static_cast<int32_t>(s.kv_capacity_tokens / kKvPageSize);
    s.kv_pages_used           = static_cast<int32_t>((s.kv_used_tokens + kKvPageSize - 1) / kKvPageSize);
    s.prefix_cache_blocks     = impl_->prefix_cache_.live_checkpoints();
    s.prefix_cache_hits_tokens= impl_->prefix_cache_.total_hit_tokens();

    s.total_requests          = impl_->total_requests_.load(std::memory_order_relaxed);
    s.total_prompt_tokens     = impl_->total_prompt_toks_.load(std::memory_order_relaxed);
    s.total_generated_tokens  = impl_->total_gen_toks_.load(std::memory_order_relaxed);
    s.total_decode_steps      = impl_->total_decode_steps_.load(std::memory_order_relaxed);
    s.total_draft_offered     = impl_->total_draft_offered_.load(std::memory_order_relaxed);
    s.total_draft_accepted    = impl_->total_draft_accepted_.load(std::memory_order_relaxed);

    s.live_decode_tok_s       = impl_->live_decode_tps_.load(std::memory_order_relaxed);
    s.peak_decode_tok_s       = impl_->peak_decode_tps_.load(std::memory_order_relaxed);
    s.last_prefill_tok_s      = impl_->last_prefill_tps_.load(std::memory_order_relaxed);
    if (s.total_decode_steps > 0) {
        s.mean_accepted_len =
            static_cast<double>(impl_->total_decode_accepted_toks_.load(std::memory_order_relaxed)) /
            static_cast<double>(s.total_decode_steps);
    }

    {
        std::lock_guard<std::mutex> tlock(impl_->telemetry_mu_);
        s.history_tok_s.assign(impl_->history_tok_s_.begin(), impl_->history_tok_s_.end());
        s.recent_requests.assign(impl_->recent_requests_.begin(), impl_->recent_requests_.end());
        s.decode_trace.assign(impl_->decode_trace_.begin(), impl_->decode_trace_.end());
    }
    return s;
}

const void* Engine::raw_pack() const noexcept {
    return (impl_ && impl_->pack_.is_open()) ? static_cast<const void*>(&impl_->pack_) : nullptr;
}

} // namespace sf
