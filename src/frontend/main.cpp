// ============================================================================
// src/frontend/main.cpp — `bin/superfast` Standalone OpenAI-Compatible HTTP Server
//
// ============================================================================

#include "sf_engine.hpp"
#include "sf_pack.hpp"
#include "sf_paths.hpp"
#include "sf_server.hpp"
#include "sf_tokenizer.hpp"
#include "options.hpp"
#include "mock_engine.hpp"
#include <spawn.h>
#include <sys/wait.h>
#include "sampling.hpp"

#include <signal.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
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
        "  doctor [--config FILE | MODEL.basalt] [--models-dir DIR] [--json]\n"
        "  config check FILE [--json] | serve --config FILE [overrides]\n"
        "  --gpu-plan | --tokens LIST | --tokens-file PATH [--max-new N] [--stop-eos]\n"
        "  --api-key-file FILE         Read the first line as the API key\n"
        "  --web-host HOST --web-port N  Separate console listener\n"
        "  --media-cache               Reuse recent vision embeddings\n"
        "  --lazy --idle-sleep S --idle-unload S   Load on demand, release when idle\n"
        "  --max-loaded-models N --model-cache-mib N   N1X supports one resident model\n"
        "  --mock-engine --script TEXT|PATH   Replay replies without a GPU\n"
        "  --tokenizer PATH           Use a Basalt, GGUF or directory tokenizer\n"
        "  --debug --open             Verbose logs, open console in a graphical session\n"
        "  --gpu-mode single --gpu-share N --pool-spread   Single-device compatibility\n"
        "  --engine-bin builtin --vision-exe builtin   In-process Direct providers\n"
        "  --list-flags                List every CLI, sampling and server option\n"
        "  --vision off|dynamic        Enable on-demand image processing\n"
        "  --mtp-window N              Maximum MTP history, zero for full history\n"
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
        "  --kv <int8|fp8|bf16|fp16|nvfp4>        KV cache quantization dtype (default: int8)\n"
        "  --kv-pool-tokens <tokens>   Physical KV pool capacity in tokens (default: max-context)\n"
        "  --page-size <tokens>        KV page / prefix-cache block size (default: 64)\n"
        "  --drafter <mode>            Speculative drafter: hybrid|dflash2|suffix|mtp|none (default: hybrid)\n"
        "  --spec <nodes>              Neural tree budget (0=off, default: 12)\n"
        "  --spec-chain <depth>        Max chain depth including edits (default: 63)\n"
        "  --scalar-order              Use the original single-row FP32 decode reductions\n"
        "  --two-block-df              Try a second block on confident greedy drafts\n"
        "  --no-two-block-df           Use one DFlash2 block (default)\n"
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
    using namespace sf::cli;
    Options opts;
    auto& ecfg=opts.e;
    auto& scfg=opts.s;
    auto& drafter_str=opts.drafter;
    bool machine=false;
    for(int i=1;i<argc;i++) {
        std::string_view a(argv[i]);
        if(a=="--version") { puts("superfast-blackwell 0.5 Direct-Blackwell sm_121a"); return 0; }
        if(a=="--help"||a=="-h") {print_usage(argv[0]);return 0;}
        if(a=="--list-flags") {
            for(auto* set:{&switches,&fields,&sampler}) for(auto& key:*set) printf("--%s\n",key.c_str());
            puts("--version\n--help\n--list-flags");return 0;
        }
        machine |= a=="--json";
    }
    try {
        opts.parse(argc,argv);
        if(opts.check) {
            J r=J::object(); r.set("ok",true);r.set("file",opts.config);r.set("errors",J::array());
            puts(machine?r.dump().c_str():"OK");return 0;
        }
        if(opts.doctor||opts.plan) return diagnostics(opts);
        if(opts.media_cache) setenv("SF_MEDIA_CACHE","1",1);
        if(opts.ple_io=="direct" || opts.ple_io=="mmap") setenv("SF_PLE_ON_HOST","1",1);
        if(opts.ple_io=="ram" || opts.ple_io=="pread") unsetenv("SF_PLE_ON_HOST");
        if(!opts.draft_vocab.empty()) {
            if(opts.draft_vocab=="none") setenv("SF_DFLASH_FULL_HEAD","1",1);
            else {
                if(access(opts.draft_vocab.c_str(),R_OK)!=0) throw std::runtime_error("draft vocabulary unreadable");
                setenv("SF_DRAFT_VOCAB_FILE",opts.draft_vocab.c_str(),1);
            }
        }
    } catch(const std::exception& ex) {
        if(machine) {
            J r=J::object(), errors=J::array(), err=J::object();
            err.set("path",nullptr);err.set("message",ex.what());errors.push_back(err);
            r.set("ok",false);r.set("file",opts.config);r.set("errors",errors);
            puts(r.dump().c_str());
        } else fprintf(stderr,"Error: %s\n",ex.what());
        return opts.check||opts.doctor?1:2;
    }

    ::signal(SIGINT, on_quit_signal);
    ::signal(SIGTERM, on_quit_signal);
    ::signal(SIGPIPE, SIG_IGN);

    const auto t0 = std::chrono::steady_clock::now();
    std::fprintf(stderr,
                 "[superfast] Model configuration (alias=%s, ctx=%d, kv=%s, drafter=%s, spec=%d, max_running=%d)...\n",
                 ecfg.model_alias.c_str(),
                 ecfg.max_context,
                 ecfg.kv_dtype.c_str(),
                 drafter_str.c_str(),
                 ecfg.spec_tree_budget,
                 ecfg.max_running);

    sf::Engine engine;
    sf::Tokenizer tokenizer;
    sf::ServerBackend backend;
    std::string err;
    try {
        if(opts.mock) {
            if(!tokenizer.load_external(opts.tokenizer,err)) throw std::runtime_error(err);
            backend=sf::make_mock_backend(tokenizer,ecfg,opts.scripts,scfg.models);
        } else {
            backend=sf::HttpServer::make_engine_backend(&engine,&ecfg);
            // Only the lifecycle owner calls this, once all borrowers of the
            // previous tokenizer and engine have returned.
            backend.load_model=[&](size_t index,int reserve,std::string& error) {
                const auto& model=scfg.models.at(index);
                auto cfg=model.engine;
                if(reserve>=0) cfg.vram_reserve_mib=reserve;
                error.clear();
                if(model.min_free_vram_mib>mem()) {
                    error="insufficient free unified memory";
                    return false;
                }
                try {
                    sf::Tokenizer next;
                    if(engine.load(cfg,&error)) {
                        bool ok=false;
                        if(!opts.tokenizer.empty()) {
                            ok=next.load_external(opts.tokenizer,error);
                            if(ok && (next.vocab_size()!=sf::kQwen4VocabSize ||
                                      next.token_id("<|im_end|>")!=sf::kImEndId)) {
                                error="tokenizer is incompatible with Qwen4";
                                ok=false;
                            }
                        } else {
                            if(auto* p=static_cast<const sf::BasaltPack*>(engine.raw_pack()))
                                ok=next.load_from_memory(p->section_string("tokenizer/vocab.json"),
                                     p->section_string("tokenizer/merges.txt"),
                                     p->section_string("tokenizer/token_type.json"),
                                     p->section_string("tokenizer/tokenizer.json"),error);
                            if(!ok) {
                                error.clear();
                                ok=next.load_from_pack(cfg.model_path,error);
                            }
                        }
                        if(ok) {
                            tokenizer=std::move(next);
                            return true;
                        }
                    }
                } catch(const std::exception& ex) { error=ex.what(); }
                engine.shutdown();
                return false;
            };
        }
    } catch(const std::exception& ex) {
        std::fprintf(stderr,"[superfast] Initialization failed: %s\n",ex.what());
        return 1;
    }
    // Stop and join HTTP workers before destroying their borrowed objects.
    std::optional<sf::HttpServer> server;
    const bool lazy=scfg.lazy && opts.req.prompt_tokens.empty();
    if(opts.req.prompt_tokens.empty()) {
        if(lazy) server.emplace(scfg,&tokenizer,std::move(backend));
        else server.emplace(scfg);
        if(!server->start(&err)) {
            std::fprintf(stderr,"[superfast] HTTP server failed to start: %s\n",err.c_str());
            return 1;
        }
    }
    if(g_quit_signal) return 0;
    if(!lazy && !opts.mock && !backend.load_model(0,ecfg.vram_reserve_mib,err)) {
        std::fprintf(stderr,"[superfast] Engine load failed: %s\n",err.c_str());
        return 1;
    }

    if (g_quit_signal) return 0;
    if(!opts.req.prompt_tokens.empty()) {
        sf::sampling::Guard guard;
        auto settings=sf::sampling::options(opts.sampling,"{}");
        opts.req.sampling=sf::sampling::parse_sampling_params(settings,false);
        if(!sf::sampling::configure(opts.req.sampling,guard,settings,nullptr,tokenizer,opts.req.max_new_tokens,err)) {
            fprintf(stderr,"Invalid sampling options: %s\n",err.c_str());
            return 2;
        }
        auto res=engine.generate(opts.req);
        if(!res.ok) {fprintf(stderr,"%s\n",res.error_message.c_str());return 1;}
        J r=J::object(), ids=J::array();
        for(auto id:res.output_tokens) ids.push_back(id);
        r.set("tokens",ids);r.set("finish_reason",res.finish_reason);
        r.set("prompt_tokens",res.prompt_tokens);r.set("completion_tokens",res.generated_tokens);
        puts(r.dump().c_str());
        return 0;
    }
    // Snapshot before publication. A successful publication also enables
    // /unload and /sleep, so no unsynchronized engine reads are allowed later.
    const auto st=lazy?sf::EngineStats{}:backend.stats();
    const auto vocab=lazy?0:tokenizer.vocab_size();
    const auto merges=lazy?0:tokenizer.num_merges();
    if (!lazy && !server->publish(tokenizer, std::move(backend))) {
        std::fprintf(stderr, "[superfast] Failed to publish loaded model\n");
        return 1;
    }

    const double startup_s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
    std::fprintf(stderr,
                 "[superfast] Ready in %.3f s — listening on http://%s:%d "
                 "(vocab=%zu, merges=%zu, mapped=%.2f GiB, workspace=%.2f GiB, kv=%.2f GiB)\n",
                 startup_s,
                 scfg.host.c_str(),
                 server->bound_port(),
                 vocab,merges,
                 st.model_mapped_gib,
                 st.gpu_workspace_gib,
                 st.kv_pool_gib);
    std::fflush(stderr);

    if(opts.open_browser && ((getenv("DISPLAY") && *getenv("DISPLAY")) ||
                             (getenv("WAYLAND_DISPLAY") && *getenv("WAYLAND_DISPLAY")))) {
        auto host=scfg.web_port?scfg.web_host:scfg.host;
        if(host.empty() || host=="0.0.0.0" || host=="::") host="127.0.0.1";
        if(host.find(':')!=host.npos) host="["+host+"]";
        auto url="http://"+host+":"+std::to_string(scfg.web_port?scfg.web_port:server->bound_port())+"/";
        char program[]="xdg-open";
        char* arguments[]={program,url.data(),nullptr};
        pid_t pid;
        if(!posix_spawnp(&pid,program,nullptr,nullptr,arguments,environ))
            std::thread([pid]{ while(waitpid(pid,nullptr,0)<0 && errno==EINTR) {} }).detach();
    }

    while (!g_quit_signal && server->is_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    std::fprintf(stderr, "\n[superfast] Shutting down cleanly...\n");
    server->stop();
    engine.shutdown();
    return 0;
}
