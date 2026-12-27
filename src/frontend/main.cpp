// ============================================================================
// src/frontend/main.cpp — `bin/superfast` Standalone OpenAI-Compatible HTTP Server
//
// ============================================================================

#include "sf_engine.hpp"
#include "sf_pack.hpp"
#include "sf_paths.hpp"
#include "sf_server.hpp"
#include "sf_tokenizer.hpp"

#include <signal.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>

namespace {

volatile sig_atomic_t g_quit_signal = 0;

void on_quit_signal(int sig) noexcept {
    g_quit_signal = sig;
}

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Superfast-Blackwell — Bare-Metal Qwen4-35B-A3B Anthropic and OpenAI HTTP Server\n"
        "\n"
        "Usage:\n"
        "  %s [serve] [--model <path.basalt>] [options]\n"
        "\n"
        "Server & Network Options:\n"
        "  --model, -m <path>          Path to .basalt model pack (default: SF_MODEL or relative models directory)\n"
        "  --alias <name>              Served model ID (default: qwen4-35b-a3b)\n"
        "  --host <ip>                 Bind address (default: 127.0.0.1)\n"
        "  --port, -p <port>           Bind TCP port (default: 8000)\n"
        "  --threads <n>               HTTP worker threads for concurrent C=1..64 (default: 64)\n"
        "  --api-key <token>           Optional Bearer token or x-api-key\n"
        "  --reasoning-effort <mode>   Server default effort: none|low|medium|high|xhigh\n"
        "  --default-max-tokens <n>    Default max_tokens when omitted by client (default: 4096)\n"
        "  --fit-max-tokens            Clamp max_tokens to remaining context window (default: on)\n"
        "  --no-fit-max-tokens         Return HTTP 400 when prompt + max_tokens > max_context\n"
        "  --quiet, -q                 Suppress per-request telemetry logs\n"
        "\n"
        "Engine & Blackwell sm_121a Options:\n"
        "  --max-context, -c <tokens>  Max sequence length (default: 1048576)\n"
        "  --max-running <slots>       Max concurrent active batch slots (default: 32)\n"
        "  --kv <int8|fp8|bf16>        KV cache quantization dtype (default: int8)\n"
        "  --kv-pool-tokens <tokens>   Physical KV pool capacity in tokens (default: max-context)\n"
        "  --page-size <tokens>        KV page / prefix-cache block size (default: 64)\n"
        "  --drafter <mode>            Speculative drafter: hybrid|dflash2|suffix|mtp|none (default: hybrid)\n"
        "  --spec <nodes>              Speculative verify tree M-budget (0=off, default: 24)\n"
        "  --spec-chain <depth>        Max speculative chain depth (default: 24)\n"
        "  --scalar-order              Use the original single-row FP32 decode reductions\n"
        "  --two-block-df              Try a second block on confident greedy drafts (default)\n"
        "  --no-two-block-df           Disable 2-block DFlash2 chaining\n"
        "  --prefill-chunk <tokens>    Chunk size for Tensor Core prefill (default: 4096)\n"
        "  --vram-reserve-mib <mib>    Unified memory reserve for OS/desktop (default: 16384)\n"
        "  --no-cuda-graphs            Disable CUDA Graph capture\n"
        "  --no-warmup                 Skip startup CUDA Graph pre-warmup\n"
        "  --no-prefix-cache           Disable Radix/Block KV+GDN+PLE prefix cache\n"
        "  --device <id>               CUDA device index (default: 0)\n"
        "  --help, -h                  Show this help message\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    sf::EngineConfig ecfg{};
    sf::ServerConfig scfg{};
    std::string drafter_str = "hybrid";
    bool quiet = false;

    auto require_arg = [&](int& idx, const char* flag) -> const char* {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "Error: %s requires an argument\n", flag);
            std::exit(2);
        }
        return argv[++idx];
    };

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (i == 1 && arg == "serve") {
            continue; // Drop-in compatibility with `basalt serve <path> ...`
        }
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model" || arg == "-m") {
            ecfg.model_path = require_arg(i, argv[i]);
        } else if (arg == "--alias") {
            ecfg.model_alias = require_arg(i, "--alias");
            scfg.model_alias = ecfg.model_alias;
        } else if (arg == "--host") {
            scfg.host = require_arg(i, "--host");
        } else if (arg == "--port" || arg == "-p") {
            scfg.port = std::atoi(require_arg(i, argv[i]));
        } else if (arg == "--threads") {
            scfg.worker_threads = std::max(4, std::atoi(require_arg(i, "--threads")));
        } else if (arg == "--api-key") {
            scfg.api_key = require_arg(i, "--api-key");
        } else if (arg == "--reasoning-effort") {
            scfg.default_reasoning_effort = require_arg(i, "--reasoning-effort");
        } else if (arg == "--no-codex-reasoning-file") {
            scfg.read_codex_reasoning_file = false;
        } else if (arg == "--default-max-tokens") {
            scfg.default_max_tokens = std::max(1, std::atoi(require_arg(i, "--default-max-tokens")));
        } else if (arg == "--fit-max-tokens") {
            scfg.fit_max_tokens = true;
        } else if (arg == "--no-fit-max-tokens") {
            scfg.fit_max_tokens = false;
        } else if (arg == "--max-context" || arg == "-c") {
            ecfg.max_context = std::max(512, std::atoi(require_arg(i, argv[i])));
        } else if (arg == "--max-running") {
            ecfg.max_running = std::clamp(std::atoi(require_arg(i, "--max-running")), 1, 64);
        } else if (arg == "--kv") {
            ecfg.kv_dtype = require_arg(i, "--kv");
        } else if (arg == "--kv-pool-tokens") {
            ecfg.kv_pool_tokens = std::max(0, std::atoi(require_arg(i, "--kv-pool-tokens")));
        } else if (arg == "--page-size") {
            ecfg.page_size = std::max(16, std::atoi(require_arg(i, "--page-size")));
        } else if (arg == "--drafter") {
            drafter_str = require_arg(i, "--drafter");
        } else if (arg == "--spec") {
            ecfg.spec_tree_budget = std::max(0, std::atoi(require_arg(i, "--spec")));
        } else if (arg == "--spec-chain") {
            ecfg.spec_max_chain = std::max(1, std::atoi(require_arg(i, "--spec-chain")));
        } else if (arg == "--scalar-order") {
            ecfg.scalar_order = true;
        } else if (arg == "--two-block-df") {
            ecfg.allow_two_block_df = true;
        } else if (arg == "--no-two-block-df") {
            ecfg.allow_two_block_df = false;
        } else if (arg == "--prefill-chunk") {
            ecfg.prefill_chunk_size = std::max(256, std::atoi(require_arg(i, "--prefill-chunk")));
        } else if (arg == "--vram-reserve-mib") {
            ecfg.vram_reserve_mib = std::max(0, std::atoi(require_arg(i, "--vram-reserve-mib")));
        } else if (arg == "--device") {
            ecfg.device_id = std::max(0, std::atoi(require_arg(i, "--device")));
        } else if (arg == "--no-cuda-graphs") {
            ecfg.enable_cuda_graphs = false;
        } else if (arg == "--no-warmup") {
            ecfg.warmup_graphs = false;
        } else if (arg == "--no-prefix-cache") {
            ecfg.enable_prefix_cache = false;
        } else if (arg == "--quiet" || arg == "-q") {
            quiet = true;
        } else if (arg == "--ple-io" || arg == "--totals-file") {
            // Ignored Basalt CLI compatibility flags with argument
            (void)require_arg(i, argv[i]);
        } else if (arg == "--image-remote-only") {
            // Ignored Basalt CLI compatibility boolean flag
        } else if (!arg.empty() && arg[0] != '-' && ecfg.model_path.empty()) {
            ecfg.model_path = std::string(arg);
        } else {
            std::fprintf(stderr, "Error: unknown argument '%.*s'\n",
                         static_cast<int>(arg.size()), arg.data());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (ecfg.model_path.empty()) {
        ecfg.model_path = sf::default_model_path();
        if (::access(ecfg.model_path.c_str(), R_OK) != 0) {
            std::fprintf(stderr, "Error: specify a readable pack via --model or SF_MODEL\n\n");
            print_usage(argv[0]);
            return 2;
        }
    }

    ecfg.drafter = sf::parse_drafter_mode(drafter_str, ecfg.spec_tree_budget);
    ecfg.verbose = !quiet;
    scfg.model_alias = ecfg.model_alias;
    scfg.log_requests = !quiet;

    ::signal(SIGINT, on_quit_signal);
    ::signal(SIGTERM, on_quit_signal);
    ::signal(SIGPIPE, SIG_IGN);

    const auto t0 = std::chrono::steady_clock::now();
    std::fprintf(stderr,
                 "[superfast] Loading model '%s' (alias=%s, ctx=%d, kv=%s, drafter=%s, spec=%d, max_running=%d)...\n",
                 ecfg.model_path.c_str(),
                 ecfg.model_alias.c_str(),
                 ecfg.max_context,
                 ecfg.kv_dtype.c_str(),
                 drafter_str.c_str(),
                 ecfg.spec_tree_budget,
                 ecfg.max_running);

    sf::Engine engine;
    std::string err;
    if (!engine.load(ecfg, &err)) {
        std::fprintf(stderr, "[superfast] Engine load failed: %s\n", err.c_str());
        return 1;
    }

    sf::Tokenizer tokenizer;
    bool tok_ok = false;
    if (const void* raw = engine.raw_pack(); raw != nullptr) {
        const auto* pack = static_cast<const sf::BasaltPack*>(raw);
        std::string_view vocab_sv = pack->section_string("tokenizer/vocab.json");
        std::string_view merges_sv = pack->section_string("tokenizer/merges.txt");
        std::string_view ttype_sv = pack->section_string("tokenizer/token_type.json");
        std::string_view tjson_sv = pack->section_string("tokenizer/tokenizer.json");
        if (!vocab_sv.empty() && !merges_sv.empty() && !ttype_sv.empty()) {
            tok_ok = tokenizer.load_from_memory(vocab_sv, merges_sv, ttype_sv, tjson_sv, err);
        }
    }
    if (!tok_ok) {
        err.clear();
        tok_ok = tokenizer.load_from_pack(ecfg.model_path, err);
    }
    if (!tok_ok) {
        std::fprintf(stderr, "[superfast] Tokenizer load failed: %s\n", err.c_str());
        engine.shutdown();
        return 1;
    }

    sf::HttpServer server(scfg, &tokenizer, &engine);
    if (!server.start(&err)) {
        std::fprintf(stderr, "[superfast] HTTP server failed to start: %s\n", err.c_str());
        engine.shutdown();
        return 1;
    }

    const double startup_s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
    const sf::EngineStats st = engine.stats();
    std::fprintf(stderr,
                 "[superfast] Ready in %.3f s — listening on http://%s:%d "
                 "(vocab=%zu, merges=%zu, mapped=%.2f GiB, workspace=%.2f GiB, kv=%.2f GiB)\n",
                 startup_s,
                 scfg.host.c_str(),
                 server.bound_port(),
                 tokenizer.vocab_size(),
                 tokenizer.num_merges(),
                 st.model_mapped_gib,
                 st.gpu_workspace_gib,
                 st.kv_pool_gib);
    std::fflush(stderr);

    while (!g_quit_signal && server.is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    std::fprintf(stderr, "\n[superfast] Shutting down cleanly...\n");
    server.stop();
    engine.shutdown();
    return 0;
}
