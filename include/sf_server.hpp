#pragma once
// ============================================================================
// include/sf_server.hpp — Zero-Dependency Non-Blocking C++20 OpenAI HTTP Server
//
//
// Endpoints supported:
//   - GET  /health, /api/health
//   - GET  /, /v1/status, /props
//   - GET  /metrics                         (server telemetry)
//   - GET  /api/monitor, /api/monitor?id=X  (request monitoring)
//   - POST /api/monitor/clear
//   - GET  /v1/models, /models, /v1/models/{id}
//   - POST /v1/chat/completions             (SSE stream & JSON, Qwen4 tools & reasoning)
//   - POST /v1/completions                  (SSE stream & JSON, FIM suffix, raw BPE)
//   - POST /v1/responses                    (OpenAI Responses API for Codex TUI)
//   - POST /tokenize, /detokenize, /apply-template
//   - POST /v1/cache/clear
// ============================================================================

#include "sf_engine.hpp"
#include "sf_tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sf {

// A registry entry owns immutable model-specific policy. Listeners and
// authentication stay shared when the single resident engine changes.
struct ServerModel {
    EngineConfig engine;
    std::string default_sampling_json = "{}";
    std::string default_reasoning_effort;
    bool fit_max_tokens = true;
    int default_max_tokens = 4096;
    int video_max_tokens = 0;
    int64_t min_free_vram_mib = 0;
    double idle_sleep = 0, idle_unload = 0;
};

struct ServerConfig {
    bool lazy = false, debug = false;
    double idle_sleep = 0, idle_unload = 0;
    int max_loaded_models = 1, model_cache_mib = 0;
    std::string engine_provider = "direct", vision_provider = "builtin";
    bool pool_spread = false;
    std::string gpu_mode = "single";
    double gpu_share = 1;
    std::vector<ServerModel> models;
    std::string host                     = "127.0.0.1";
    int         port                     = 8000;   // 0 = bind ephemeral OS port
    std::string model_alias              = "qwen4-35b-a3b";
    std::string api_key;                           // Optional Bearer token (empty = open)
    int web_port = 0;                             // 0 shares the primary listener
    std::string web_host = "127.0.0.1";
    std::vector<std::string> session_headers, allowed_hosts;
    bool request_lines = false;
    int max_queue = -1;
    double queue_timeout = 0;
    int health_loading = 200;
    std::string cors_origin;
    std::string totals_file;
    bool totals_reset = false;
    double cost_in = 0, cost_out = 0, cost_cache_write = -1, cost_cache_hit = -1;
    double stall_seconds = 60;
    int64_t min_free_vram_mib = 0;
    std::string default_sampling_json = "{}";
    bool vision_dynamic = false, image_remote_only = false;
    int video_max_tokens = 0;
    std::vector<std::string> image_url_hosts, image_dirs;

    // Optional server-wide default reasoning effort ("", "none", "low", "medium", "high", "xhigh").
    // Empty uses client request parameter (falling back to SF_REASONING_FILE on /v1/responses,
    // then Qwen4 native default "high").
    std::string default_reasoning_effort;
    bool        read_codex_reasoning_file = true;

    // Automatically clamp max_tokens to (max_context - prompt_tokens) instead of HTTP 400
    bool        fit_max_tokens           = true;
    int32_t     default_max_tokens       = 4096;

    // Networking & worker pool tuning
    int         worker_threads           = 64;     // Concurrent request workers (feeds C=1..64 batching)
    int         listen_backlog           = 256;
    size_t      max_body_bytes           = 64ull * 1024ull * 1024ull; // 64 MiB
    int         keepalive_timeout_ms     = 60000;  // 60s HTTP/1.1 idle keep-alive
    int         socket_io_timeout_ms     = 300000; // 300s read/write timeout
    bool        log_requests             = true;
};

// Pluggable backend hooks (automatically populated from `sf::Engine*`, or supplied
// directly by unit tests for 0-GPU in-memory HTTP/SSE verification).
struct ServerBackend {
    std::function<GenerateResult(const GenerateRequest&)> generate;
    std::function<EngineStats()>                          stats;
    std::function<void()>                                 clear_prefix_cache;
    std::function<void(int)>                              note_preparing;
    int32_t                                               max_context = 1048576;
    int32_t                                               max_running = 32;
    std::function<void()>                                 unload;
    std::function<bool(int,std::string&)>                  reload;
    int                                                   reserve_mib = 0;
    // Invoked only after all borrowers finish. Reload the engine and the
    // tokenizer in place, preserving the addresses passed to HttpServer.
    std::function<bool(size_t,int,std::string&)> load_model;
};

class HttpServer {
public:
    // Bind before loading weights. Until publish(), the public health and
    // documentation routes are available and inference receives HTTP 503.
    explicit HttpServer(const ServerConfig& cfg);
    bool publish(const Tokenizer& tokenizer, ServerBackend backend);
    template <typename EngineT>
    bool publish(const Tokenizer& tokenizer, EngineT* engine) {
        if (!engine || !engine->is_loaded()) return false;
        return publish(tokenizer, make_engine_backend(engine));
    }
    HttpServer(const ServerConfig& cfg, const Tokenizer* tokenizer, ServerBackend backend);

    template <typename EngineT = Engine>
    HttpServer(const ServerConfig& cfg, const Tokenizer* tokenizer, EngineT* engine)
        : HttpServer(cfg, tokenizer, make_engine_backend(engine)) {}

    ~HttpServer();

    HttpServer(const HttpServer&)            = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Bind listening socket, launch epoll accept loop, 1 Hz metrics sampler,
    // and worker thread pool. Returns immediately once listening.
    bool start(std::string* err_out = nullptr);

    // Block caller thread until `stop()` is invoked (e.g. from SIGINT/SIGTERM handler).
    void wait();

    // Convenience helper: `start()` + `wait()`.
    bool run(std::string* err_out = nullptr);

    // Signal server shutdown, close active/idle sockets, and join all threads.
    // Safe to call multiple times from any thread.
    void stop();

    bool is_running() const noexcept;
    int  bound_port() const noexcept;
    const ServerConfig& config() const noexcept;

    template <typename EngineT>
    static ServerBackend make_engine_backend(EngineT* engine, const EngineConfig* initial_config=nullptr) {
        ServerBackend b{};
        if (engine) {
            b.generate = [engine](const GenerateRequest& req) { return engine->generate(req); };
            b.stats = [engine]() { return engine->stats(); };
            b.clear_prefix_cache = [engine]() { engine->clear_prefix_cache(); };
            b.note_preparing = [engine](int d) { engine->note_preparing_request(d); };
            b.unload = [engine] { engine->shutdown(); };
            if (initial_config || engine->is_loaded()) {
                const auto initial=initial_config ? *initial_config : engine->config();
                b.max_context = initial.max_context;
                b.max_running = initial.max_running;
                b.reserve_mib = initial.vram_reserve_mib;
                b.reload = [engine, initial](int mib, std::string& error) {
                    auto cfg = initial;
                    cfg.vram_reserve_mib = mib;
                    return engine->load(cfg, &error);
                };
            }
        }
        return b;
    }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sf
