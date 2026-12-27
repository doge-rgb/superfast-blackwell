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

namespace sf {

struct ServerConfig {
    std::string host                     = "127.0.0.1";
    int         port                     = 8000;   // 0 = bind ephemeral OS port
    std::string model_alias              = "qwen4-35b-a3b";
    std::string api_key;                           // Optional Bearer token (empty = open)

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
};

class HttpServer {
public:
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

private:
    template <typename EngineT>
    static ServerBackend make_engine_backend(EngineT* engine) {
        ServerBackend b{};
        if (engine) {
            b.generate = [engine](const GenerateRequest& req) { return engine->generate(req); };
            b.stats = [engine]() { return engine->stats(); };
            b.clear_prefix_cache = [engine]() { engine->clear_prefix_cache(); };
            b.note_preparing = [engine](int d) { engine->note_preparing_request(d); };
            if (engine->is_loaded()) {
                b.max_context = engine->config().max_context;
                b.max_running = engine->config().max_running;
            }
        }
        return b;
    }

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sf
