#pragma once
// ============================================================================
// include/sf_engine.hpp — Superfast-Blackwell Inference & Speculative Engine API
//
// Pure C++20 public interface (zero CUDA headers required by frontend TUs):
//   - 100% GPU-Resident Unified Memory + Full CUDA-Graph Target & DFlash2 Passes
//   - Hybrid Speculative Tree Decoding (DFlash2 Bilinear-Lattice Multi-Branch Tree
//     + O(1) Grace-CPU Dual-Order Suffix Automaton + Coupled Philox Gumbel-Max)
//   - Block/Radix Prefix Cache (KV + GDN Recurrent State + PLE History Snapshots)
//   - Continuous Multi-Stream Batching Scheduler (C = 1..64 concurrent requests)
// ============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sf {

// Speculative decoding strategy
enum class DrafterMode : uint8_t {
    None    = 0, // Target-only M=1 greedy/sampled decode (--spec 0 / --drafter none)
    DFlash2 = 1, // DFlash2 neural multi-branch lattice tree only (--drafter dflash2)
    Suffix  = 2, // O(1) Suffix Automaton / N-gram drafter only (--drafter suffix)
    Hybrid  = 3, // Default: DFlash2 Multi-Branch Tree + O(1) Suffix Automaton grafting
    Mtp     = 4, // Native single-layer MTP with its own rolling KV history
};

inline DrafterMode parse_drafter_mode(const std::string& s, int32_t spec_width = 12) noexcept {
    if (spec_width <= 0 || s == "none" || s == "off" || s == "0") return DrafterMode::None;
    if (s == "dflash2" || s == "df2") return DrafterMode::DFlash2;
    if (s == "suffix" || s == "ngram") return DrafterMode::Suffix;
    if (s == "mtp") return DrafterMode::Mtp;
    return DrafterMode::Hybrid;
}

// Engine initialization & runtime configuration
struct EngineConfig {
    bool vision_dynamic = false;
    int32_t prompt_cache_root = 2048; // Minimum first-turn length, zero disables the extra checkpoint.
    std::string model_path;
    std::string model_alias        = "qwen4-35b-a3b";

    int32_t     max_context        = 1048576; // Max logical sequence length (up to 1M)
    int32_t     max_running        = 32;      // Concurrent active slots (C = 1..64)
    int32_t     kv_pool_tokens     = 0;       // Shared physical tokens (0 = max_context)
    int32_t     page_size          = 64;      // KV page / prefix-cache block granularity (tokens)
    std::string kv_dtype           = "int8";  // "int8" (default), "fp8", "nvfp4", or "bf16"

    DrafterMode drafter            = DrafterMode::Hybrid;
    int32_t     mtp_window         = 32768;   // Last N cells, zero means the entire context
    bool        hybrid_mtp         = true;    // Steer the first DFlash2 row with the native MTP head
    int32_t     spec_tree_budget   = 12;      // Neural tree budget, 0 disables all speculation
    int32_t     spec_max_chain     = 63;      // Max speculative tree depth (DFlash2 + Suffix / 2-block chain)
    bool        scalar_order       = false;    // Preserve the original M=1 reductions across decode widths
    bool        allow_two_block_df = false;    // Optional 2-block DFlash2 chaining on high-confidence chains

    bool        enable_cuda_graphs = true;    // Capture full 40-layer target & 5-layer DFlash2 CUDA graphs
    bool        warmup_graphs      = true;    // Pre-capture canonical M={1,8,16,24,32,64} graphs on load
    bool        enable_prefix_cache = true;   // Cache KV pages + GDN/PLE state snapshots at block boundaries
    int32_t     prefill_chunk_size = 4096;    // Chunk size for Tensor Core prefill
    int32_t     vram_reserve_mib   = 16384;   // Unified memory headroom left for OS / desktop
    int32_t     device_id          = 0;
    bool        verbose            = true;
};

// Per-request sampling parameters (0-distribution-drift Coupled Philox4x32-10 Gumbel-Max)
struct SamplingParams {
    float    temperature        = 0.0f;  // <= 0.0f => exact greedy argmax
    float    top_p              = 1.0f;  // (0, 1]; 1.0f disables nucleus filtering
    int32_t  top_k              = 0;     // <= 0 disables top-k filtering (Qwen4 chat default: 20 when temp>0)
    float    min_p              = 0.0f;  // [0, 1]; 0.0f disables min-p filtering
    uint64_t seed               = 0;     // Deterministic Philox4x32-10 base seed
    bool     has_seed           = false; // If false and temperature > 0, engine assigns a per-request seed

    float    repetition_penalty = 1.0f;  // 1.0f = disabled
    float    frequency_penalty  = 0.0f;  // 0.0f = disabled
    float    presence_penalty   = 0.0f;  // 0.0f = disabled
    int32_t  penalty_last_n     = 64;    // Window for repetition/frequency/presence penalties

    // Optional host transform before GPU sampling. History excludes the prompt
    // and includes exactly the proposed ancestors on the current tree path.
    using Transform = std::function<bool(std::vector<float>&, const std::vector<int32_t>&,
                                         const std::vector<int32_t>&, float&, uint64_t)>;
    Transform transform;
    int32_t  logprobs           = -1;    // -1 = disabled; 0..20 = return chosen logprob + top-K logprobs
};

struct TokenLogprob {
    int32_t token_id = -1;
    float   logprob  = 0.0f;
};

// Source of an emitted token for telemetry & debugging
enum class TokenSource : uint8_t {
    Target = 0, // Root / bonus token directly from target model
    DFlash = 1, // Accepted from DFlash2 neural multi-branch tree
    Suffix = 2, // Accepted from O(1) Grace-CPU Suffix Automaton branch
    Mtp    = 3, // Accepted from the native MTP layer
};

// Streaming token event delivered in exact generation order.
// Note: A single speculative verify pass may emit 1..25+ tokens back-to-back!
// Return `false` from StreamCallback to cancel the request immediately.
struct TokenEvent {
    int32_t                   token_id       = -1;
    int32_t                   seq_pos        = 0;     // 0-based position in full sequence (prompt + output)
    int32_t                   output_index   = 0;     // 0-based index among generated tokens
    bool                      is_first_token = false; // True on first generated token (for exact TTFT)
    bool                      is_stop_token  = false; // True if token matched stop_token_ids / EOS
    TokenSource               source         = TokenSource::Target;
    float                     logprob        = 0.0f;  // Valid when sampling.logprobs >= 0
    std::vector<TokenLogprob> top_logprobs;           // Populated when sampling.logprobs > 0
    int32_t                   cached_prefix_tokens = 0; // Known at prefill completion, before streaming
};

using StreamCallback = std::function<bool(const TokenEvent&)>;
using SimpleTokenCallback = std::function<bool(int32_t token_id)>;

// Single generation request submitted to sf::Engine
struct VisionFrame { int w=0, h=0, start=-1; std::vector<float> patches; };

struct GenerateRequest {
    std::vector<VisionFrame> images;
    uint64_t              request_id      = 0;     // Optional caller ID (0 = auto-assigned)
    std::string           session_id;              // Optional conversation/session affinity ID
    std::vector<int32_t>  prompt_tokens;           // Tokenized prompt IDs (must be non-empty)
    int32_t               max_new_tokens  = 512;   // Maximum tokens to generate
    std::vector<int32_t>  stop_token_ids;          // e.g. {248046 (<|im_end|>), 248044 (<|endoftext|>)}
    bool                  ignore_eos      = false; // Benchmark mode: generate exact max_new_tokens
    bool                  emit_stop_token = false; // Whether to include matched stop token in output_tokens
    SamplingParams        sampling{};
    bool                  thinking = false;
    std::shared_ptr<std::atomic<bool>> answer_now;
    // Reports the actual scheduler slot and prompt progress to the HTTP layer.
    std::function<void(int,int)> on_prefill;
    // Optional live thought guard. Negative keeps the sampled token.
    std::function<int32_t(const std::vector<int32_t>&, int32_t)> guard;
    StreamCallback        stream_cb       = nullptr; // Full TokenEvent callback (if set)
    SimpleTokenCallback   on_token        = nullptr; // Lightweight bool(int32_t token_id) callback (if set)

    // Optional token boundary between a document and a short last paragraph.
    // Checkpoints still require an exact token-by-token match on reuse.
    int32_t document_end = -1;

    // Optional proposal metadata only. Neither enters the prompt or target KV.
    std::vector<int32_t> prediction_tokens;
    std::shared_ptr<const std::vector<uint8_t>> sam_literals;
    bool release_preparing_on_submit = false;
};

// Detailed per-request result & performance telemetry
struct GenerateResult {
    bool                      ok                        = false;
    uint64_t                  request_id                = 0;
    std::string               finish_reason             = "length"; // "stop", "length", "cancelled", "error"
    std::string               error_message;

    std::vector<int32_t>      output_tokens;
    std::vector<float>        output_logprobs;                      // Populated if sampling.logprobs >= 0
    std::vector<std::vector<TokenLogprob>> output_top_logprobs;     // Populated if sampling.logprobs > 0

    int32_t                   prompt_tokens             = 0;
    int32_t                   cached_prefix_tokens      = 0;        // Tokens skipped via Radix/Block Prefix Cache
    int32_t                   prefilled_tokens          = 0;        // Uncached prompt tokens computed
    int32_t                   generated_tokens          = 0;

    // Speculative decoding telemetry
    int32_t                   decode_steps              = 0;        // Number of target verify passes
    int64_t                   draft_depth_offered       = 0;        // Sum of primary branch depths offered (draft_n)
    int64_t                   draft_tree_nodes_verified = 0;        // Total speculative tree nodes verified (excl. root)
    int64_t                   draft_accepted            = 0;        // Total drafted tokens accepted (draft_n_accepted)
    int64_t                   dflash2_accepted          = 0;        // Accepted tokens from DFlash2 branches
    int64_t                   mtp_proposed              = 0;        // MTP forward rows, including duplicate hybrid picks
    int64_t                   mtp_accepted              = 0;        // Accepted MTP proposals, including jointly steered DFlash2 roots
    int64_t                   suffix_accepted           = 0;        // Accepted tokens from Suffix Automaton branches

    // High-resolution wall-clock timings (milliseconds)
    double                    queue_wait_ms             = 0.0;
    double                    prefill_ms                = 0.0;      // Prompt prefill + first verify step
    double                    ttft_ms                   = 0.0;      // Submit -> first token emitted
    double                    decode_ms                 = 0.0;      // First token -> final token (generation phase)
    double                    total_ms                  = 0.0;      // Submit -> completion

    // Derived speed & efficiency metrics
    double                    prefill_tok_per_s         = 0.0;      // prompt_tokens / (prefill_ms / 1000)
    double                    decode_tok_per_s          = 0.0;      // (generated_tokens - 1) / (decode_ms / 1000)
    double                    mean_accepted_len         = 1.0;      // dl = generated_tokens / decode_steps
    double                    acceptance_rate           = 0.0;      // acc = draft_accepted / draft_depth_offered
};

// Recent request summary for `/api/monitor`
struct RequestMonitorEntry {
    uint64_t    request_id           = 0;
    int32_t     prompt_tokens        = 0;
    int32_t     cached_tokens        = 0;
    int32_t     predicted_tokens     = 0;
    double      prompt_per_second    = 0.0;
    double      predicted_per_second = 0.0;
    int64_t     draft_n              = 0;
    int64_t     draft_n_accepted     = 0;
    double      mean_accepted_len    = 1.0;
    std::string finish_reason;
};

struct DecodeTrace {
    int64_t monotonic_us;
    int running, outstanding, rows, bucket, committed;
    double elapsed_ms; // host interval through asynchronous commit submission
};

// Live engine telemetry for `/health`, `/`, `/metrics`, `/api/monitor`, and CLI benchmarks
struct EngineStats {
    std::vector<DecodeTrace>          decode_trace;
    bool        loaded                    = false;
    std::string model_alias;
    std::string architecture              = "qwen4exp";
    int32_t     vocab_size                = 248320;
    int32_t     max_context               = 1048576;
    int32_t     max_running               = 32;

    double      load_time_ms              = 0.0;
    double      model_mapped_gib          = 0.0;
    double      gpu_workspace_gib         = 0.0;
    double      kv_pool_gib               = 0.0;

    int32_t     in_flight_requests        = 0;
    int32_t     active_decode_slots       = 0;
    int32_t     captured_target_graphs    = 0;
    int32_t     captured_dflash2_graphs   = 0;

    int32_t     kv_pages_total            = 0;
    int32_t     kv_pages_used             = 0;
    int64_t     kv_capacity_tokens        = 0;
    int64_t     kv_used_tokens            = 0;
    int32_t     prefix_cache_blocks       = 0;
    uint64_t    prefix_cache_hits_tokens  = 0;

    uint64_t    total_requests            = 0;
    uint64_t    total_prompt_tokens       = 0;
    uint64_t    total_generated_tokens    = 0;
    uint64_t    total_decode_steps        = 0;
    uint64_t    total_draft_offered       = 0;
    uint64_t    total_draft_accepted      = 0;

    double      live_decode_tok_s         = 0.0;
    double      peak_decode_tok_s         = 0.0;
    double      last_prefill_tok_s        = 0.0;
    double      mean_accepted_len         = 1.0;

    std::vector<double>              history_tok_s;   // Last <=60 1s throughput samples for /metrics
    std::vector<RequestMonitorEntry> recent_requests; // Last <=32 completed requests for /api/monitor
};

// Thread-safe Inference & Continuous-Batching Speculative Engine
class Engine {
public:
    Engine();
    ~Engine();

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    // Zero-copy mmap + UMA registration + workspace/KV allocation + CUDA Graph warmup.
    // Returns false and populates `err_out` on failure.
    bool load(const EngineConfig& cfg, std::string* err_out = nullptr);

    // Gracefully stop background scheduler thread and release GPU resources.
    void shutdown();

    bool is_loaded() const noexcept;
    const EngineConfig& config() const noexcept;

    // Thread-safe synchronous generation.
    // Multiple HTTP worker threads or benchmark threads may call `generate()` concurrently;
    // the internal continuous-batching scheduler automatically coalesces concurrent active
    // requests across C=1..max_running slots into wide Blackwell Tensor Core passes!
    GenerateResult generate(const GenerateRequest& req);

    // Direct multi-request batch execution helper (submits all requests simultaneously
    // so C=reqs.size() enter the continuous batching scheduler on the very same tick).
    std::vector<GenerateResult> generate_batch(const std::vector<GenerateRequest>& reqs);

    // Non-blocking async submission returning request_id handle (can be cancelled via `cancel()`).
    uint64_t submit(GenerateRequest req, std::function<void(GenerateResult)> on_done);
    void cancel(uint64_t request_id);
    void note_preparing_request(int delta) noexcept;

    // Clear Radix/Block Prefix Cache (useful between cold vs warm TTFT benchmarks).
    void clear_prefix_cache();

    // Lock-free / low-overhead telemetry snapshot.
    EngineStats stats() const;

    // Pointer to underlying memory-mapped pack (valid after `load()`, for sharing tokenizer sections
    // without re-opening the 33.1 GiB `.basalt` file if desired). Returns `const sf::BasaltPack*` as `const void*`.
    const void* raw_pack() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sf
