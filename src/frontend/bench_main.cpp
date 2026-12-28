// ============================================================================
// src/frontend/bench_main.cpp — `bin/superfast-bench` Bare-Metal & HTTP Benchmark
//
// Modes:
//   1. Bare-Metal In-Process Mode (default):
//      Directly loads `sf::Engine` + `sf::Tokenizer` in-process (zero HTTP/JSON
//      serialization overhead) and benchmarks:
//        (a) Cold load time & UMA/RSS memory footprint
//        (b) Cold vs Radix-Prefix-Cached prefill throughput & TTFT (512..32K)
//        (c) Single-stream decode across 5 categories (`short_chat`, `long_code`,
//            `structured_json_sql`, `reasoning`, `long_ctx_12k_decode`) with
//            DFlash2/Suffix speculative acceptance (`acc%`, `dl`)
//        (d) Multi-stream continuous batching (`C = 1..64`) via `generate_batch()`
//   2. HTTP Server Client Mode (`--http http://127.0.0.1:8000`):
//      Benchmarks any live OpenAI-compatible HTTP server over POSIX TCP SSE.
//
// Emits both human-readable tables (`load_time: ... s`, `<name>: ... tok/s`)
// AND a final single-line JSON report parsed by `bench/bench_compare.py`.
// ============================================================================

#include "sf_engine.hpp"
#include "draft_hints.hpp"
#include "sf_pack.hpp"
#include "sf_paths.hpp"
#include "sf_tokenizer.hpp"
#include "json.hpp"

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double read_process_rss_gib() noexcept {
    FILE* fp = std::fopen("/proc/self/statm", "r");
    if (!fp) return 0.0;
    unsigned long size_pages = 0, rss_pages = 0;
    int matched = std::fscanf(fp, "%lu %lu", &size_pages, &rss_pages);
    std::fclose(fp);
    if (matched != 2) return 0.0;
    long page_bytes = ::sysconf(_SC_PAGESIZE);
    if (page_bytes <= 0) page_bytes = 4096;
    return static_cast<double>(rss_pages) * static_cast<double>(page_bytes) / (1024.0 * 1024.0 * 1024.0);
}

std::vector<int32_t> parse_csv_ints(std::string_view csv) {
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < csv.size()) {
        size_t comma = csv.find(',', pos);
        std::string part(comma == std::string_view::npos ? csv.substr(pos) : csv.substr(pos, comma - pos));
        int v = std::atoi(part.c_str());
        if (v > 0) out.push_back(v);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return out;
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    size_t idx = std::min(sorted.size() - 1, static_cast<size_t>(p * static_cast<double>(sorted.size())));
    return sorted[idx];
}

// Build a synthetic technical document targeting approximately `target_tokens` tokens
std::string build_synthetic_doc(int32_t target_tokens,
                                std::string_view nonce_tag,
                                std::string_view tail_question) {
    static constexpr std::string_view kParagraphs[] = {
        "Grace-Blackwell unified LPDDR5X memory connects 20 ARMv9 cores and 48 Blackwell SMs over a coherent 256-bit bus without PCIe staging.",
        "Block-scaled NVFP4 matrix multiplication uses 16-element E4M3 micro-scales paired with tensor-wide FP32 factors on fifth-generation Tensor Cores.",
        "Hybrid sequence layers interleave 30 Gated DeltaNet linear-recurrence blocks with 10 grouped-query full softmax attention blocks across 40 layers.",
        "Speculative tree verification evaluates a multi-branch DFlash2 and suffix-automaton token tree in one target forward pass with zero distribution drift.",
        "Radix prefix caching snapshots paged INT8 KV blocks together with recurrent Gated DeltaNet states and per-layer embedding history at 64-token boundaries.",
        "Continuous multi-stream batching coalesces concurrent decode slots so routed expert weights are fetched once from memory and reused across active streams.",
    };
    const size_t target_chars = static_cast<size_t>(std::max<int32_t>(64, target_tokens)) * 42 / 10;
    std::string out;
    out.reserve(target_chars + 256);
    out.append("[Nonce: ");
    out.append(nonce_tag);
    out.append("]\n");
    size_t idx = 0;
    while (out.size() + tail_question.size() + 32 < target_chars) {
        out.append("Section ");
        out.append(std::to_string(idx + 1));
        out.append(": ");
        out.append(kParagraphs[idx % 6]);
        out.push_back('\n');
        ++idx;
    }
    out.push_back('\n');
    out.append(tail_question);
    return out;
}

struct DecodeFixture {
    std::string category;
    std::string reasoning_effort;
    int32_t     max_tokens;
    std::string prompt;
};

std::vector<DecodeFixture> build_decode_fixtures(double scale) {
    auto scaled = [&](int32_t n) -> int32_t {
        return std::max<int32_t>(16, static_cast<int32_t>(std::lround(n * scale)));
    };
    const int32_t long_doc_toks = 12288;
    std::string long_doc = build_synthetic_doc(
        long_doc_toks,
        "longctx_12k_fixture",
        "Write a detailed 6-section engineering synthesis covering memory hierarchy, block-scaled Tensor Core "
        "tiling, hybrid Gated DeltaNet state rollback, speculative tree verification, radix prefix caching, "
        "and multi-stream batch scheduling.");

    return {
        {
            "short_chat",
            "none",
            scaled(256),
            "Explain in clear, concise bullet points why unified LPDDR5X memory on Grace-Blackwell eliminates "
            "PCIe expert-offload bottlenecks for Mixture-of-Experts language models.",
        },
        {
            "long_code",
            "none",
            scaled(768),
            "Write a complete, self-contained, production-quality C++20 header implementing: "
            "(1) a cache-line-aligned lock-free SPSC ring buffer with acquire/release atomics, "
            "(2) an 8-bit LSD radix sort for uint64_t keys, and (3) a thorough `run_self_tests()` "
            "routine exercising edge cases.",
        },
        {
            "structured_json_sql",
            "none",
            scaled(640),
            "Output a strict JSON object with keys `schema_ddl` (list of PostgreSQL CREATE TABLE statements "
            "for `clusters`, `gpu_nodes`, `inference_jobs`, and `token_metrics`), `analytical_queries` "
            "(list of 4 objects `{name, sql, complexity}` using window functions, percentiles, and CTEs), "
            "and `index_recommendations` (list of `{table, columns, rationale}`). Output ONLY valid JSON.",
        },
        {
            "reasoning",
            "high",
            scaled(768),
            "Prove step-by-step how many integers in {1, 2, ..., 10000} are divisible by neither 2, 3, 5, nor 7, "
            "and verify your inclusion-exclusion count using Euler's totient theorem on blocks of size 210 plus "
            "the remainder tail.",
        },
        {
            "long_ctx_12k_decode",
            "none",
            scaled(512),
            std::move(long_doc),
        },
#ifdef SF_PROFILE
        {
            "long_ctx_32k_decode",
            "none",
            scaled(512),
            build_synthetic_doc(32768, "longctx_32k_fixture", "Summarize the engineering tradeoffs."),
        },
#endif
    };
}

std::vector<int32_t> encode_chat_prompt(const sf::Tokenizer& tok,
                                        std::string_view user_text,
                                        std::string_view effort) {
    sf::ChatMessage m{};
    m.role = "user";
    m.content = std::string(user_text);

    sf::ChatFormatOptions opts{};
    opts.add_generation_prompt = true;
    opts.reasoning_effort = std::string(effort);

    sf::FormattedPrompt fp;
    std::string err;
    if (!sf::Qwen4ChatFormatter::format({m}, {}, opts, fp, err)) return {};
    std::vector<int32_t> ids;
    if (!sf::Qwen4ChatFormatter::encode_formatted(tok, fp, ids, err)) return {};
    return ids;
}

// ============================================================================
// Minimal POSIX TCP HTTP/1.1 SSE Client (for `--http http://host:port` mode)
// ============================================================================

struct HttpStreamMetrics {
    bool   ok                = false;
    int    prompt_tokens     = 0;
    int    cached_tokens     = 0;
    int    completion_tokens = 0;
    double ttft_ms           = 0.0;
    double decode_ms         = 0.0;
    double total_ms          = 0.0;
    double prefill_tok_s     = 0.0;
    double decode_tok_s      = 0.0;
    double acc_rate          = 0.0;
    double mean_accepted_len = 1.0;
    double t_first_s         = 0.0;
    double t_last_s          = 0.0;
    std::string error;
};

bool parse_http_url(const std::string& url, std::string& host, int& port, std::string& base_path) {
    std::string s = url;
    if (s.rfind("http://", 0) == 0) s.erase(0, 7);
    size_t slash = s.find('/');
    std::string hostport = (slash == std::string::npos) ? s : s.substr(0, slash);
    base_path = (slash == std::string::npos) ? "" : s.substr(slash);
    while (!base_path.empty() && base_path.back() == '/') base_path.pop_back();
    if (base_path.size() >= 3 && base_path.substr(base_path.size() - 3) == "/v1") {
        base_path.resize(base_path.size() - 3);
    }
    size_t colon = hostport.find(':');
    if (colon == std::string::npos) {
        host = hostport.empty() ? "127.0.0.1" : hostport;
        port = 8000;
    } else {
        host = hostport.substr(0, colon);
        port = std::atoi(hostport.substr(colon + 1).c_str());
    }
    return port > 0 && port < 65536;
}

int connect_tcp(const std::string& host, int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (::getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) {
            ::close(fd);
            return -1;
        }
        addr.sin_addr = reinterpret_cast<struct sockaddr_in*>(res->ai_addr)->sin_addr;
        ::freeaddrinfo(res);
    }
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

HttpStreamMetrics http_stream_chat(const std::string& host,
                                   int port,
                                   const std::string& base_path,
                                   const std::string& model,
                                   const std::string& user_prompt,
                                   int32_t max_tokens,
                                   const std::string& effort,
                                   Clock::time_point epoch_zero) {
    HttpStreamMetrics m{};
    sf::json::Value msg = sf::json::Value::object();
    msg.set("role", "user");
    msg.set("content", user_prompt);
    sf::json::Value msgs = sf::json::Value::array();
    msgs.push_back(std::move(msg));

    sf::json::Value so = sf::json::Value::object();
    so.set("include_usage", true);

    sf::json::Value payload = sf::json::Value::object();
    payload.set("model", model);
    payload.set("messages", std::move(msgs));
    payload.set("max_tokens", static_cast<int64_t>(max_tokens));
    payload.set("temperature", 0.0);
    payload.set("stream", true);
    payload.set("stream_options", std::move(so));
    if (!effort.empty()) payload.set("reasoning_effort", effort);

    const std::string body = payload.dump(false);
    std::string req = "POST " + base_path + "/v1/chat/completions HTTP/1.1\r\n"
                      "Host: " + host + ":" + std::to_string(port) + "\r\n"
                      "Content-Type: application/json\r\n"
                      "Accept: text/event-stream\r\n"
                      "Connection: close\r\n"
                      "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
    req += body;

    const auto t_start = Clock::now();
    int fd = connect_tcp(host, port);
    if (fd < 0) {
        m.error = "connect() failed";
        return m;
    }

    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            ::close(fd);
            m.error = "send() failed";
            return m;
        }
        sent += static_cast<size_t>(n);
    }

    bool headers_parsed = false;
    bool has_first = false;
    auto t_first = t_start;
    auto t_last = t_start;
    int sse_events = 0;
    std::string buf;
    char tmp[16384];

    while (true) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        buf.append(tmp, static_cast<size_t>(n));

        if (!headers_parsed) {
            size_t hend = buf.find("\r\n\r\n");
            if (hend == std::string::npos) continue;
            std::string_view status_line(buf.data(), buf.find("\r\n"));
            if (status_line.find(" 200 ") == std::string_view::npos) {
                m.error = "HTTP error: " + std::string(status_line);
                ::close(fd);
                return m;
            }
            buf.erase(0, hend + 4);
            headers_parsed = true;
        }

        size_t nl = 0;
        while ((nl = buf.find('\n')) != std::string::npos) {
            std::string line = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("data:", 0) != 0) continue;
            std::string_view dsv(line.data() + 5, line.size() - 5);
            while (!dsv.empty() && dsv.front() == ' ') dsv.remove_prefix(1);
            if (dsv == "[DONE]") continue;

            sf::json::Value chunk;
            if (!sf::json::parse(dsv, chunk) || !chunk.is_object()) continue;
            const auto now = Clock::now();

            const auto& choices = chunk.get("choices");
            if (choices.is_array() && !choices.empty()) {
                const auto& delta = choices[0].get("delta");
                const bool has_tok = (!delta.get("content").as_string().empty()) ||
                                     (!delta.get("reasoning_content").as_string().empty()) ||
                                     (!delta.get("tool_calls").empty());
                if (has_tok) {
                    if (!has_first) {
                        has_first = true;
                        t_first = now;
                    }
                    t_last = now;
                    ++sse_events;
                }
            }
            const auto& usage = chunk.get("usage");
            if (usage.is_object()) {
                m.prompt_tokens = static_cast<int>(usage.get("prompt_tokens").as_int(m.prompt_tokens));
                m.completion_tokens = static_cast<int>(usage.get("completion_tokens").as_int(m.completion_tokens));
                if (usage.get("prompt_tokens_details").is_object()) {
                    m.cached_tokens = static_cast<int>(
                        usage.get("prompt_tokens_details").get("cached_tokens").as_int(m.cached_tokens));
                }
            }
            const auto& timings = chunk.get("timings");
            if (timings.is_object()) {
                m.acc_rate = timings.get("acceptance_rate").as_double(m.acc_rate);
                m.mean_accepted_len = timings.get("mean_accepted_len").as_double(m.mean_accepted_len);
            }
        }
    }
    ::close(fd);
    const auto t_end = Clock::now();

    if (!headers_parsed) {
        m.error = "Empty HTTP response";
        return m;
    }
    if (!has_first) {
        t_first = t_end;
        t_last = t_end;
    }
    if (m.completion_tokens <= 0) m.completion_tokens = sse_events;

    m.ok = true;
    m.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
    m.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    m.decode_ms = std::max(0.0, std::chrono::duration<double, std::milli>(t_last - t_first).count());
    m.prefill_tok_s = (m.ttft_ms > 0.01) ? (static_cast<double>(m.prompt_tokens) * 1000.0 / m.ttft_ms) : 0.0;
    m.decode_tok_s = (m.completion_tokens > 1 && m.decode_ms > 0.01)
                         ? (static_cast<double>(m.completion_tokens - 1) * 1000.0 / m.decode_ms)
                         : ((m.total_ms > 0.01) ? (static_cast<double>(m.completion_tokens) * 1000.0 / m.total_ms) : 0.0);
    m.t_first_s = std::chrono::duration<double>(t_first - epoch_zero).count();
    m.t_last_s = std::chrono::duration<double>(t_last - epoch_zero).count();
    return m;
}

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Superfast-Blackwell — Bare-Metal In-Process & HTTP Benchmark Runner\n"
        "\n"
        "Usage:\n"
        "  %s [--model <path.basalt>] [options]\n"
        "  %s --http http://127.0.0.1:8000 [options]\n"
        "\n"
        "Options:\n"
        "  --model, -m <path>          Path to .basalt model pack (default: SF_MODEL or relative models directory)\n"
        "  --http <url>                Benchmark a live HTTP server instead of loading in-process\n"
        "  --alias <name>              Model alias for HTTP mode (default: qwen4-35b-a3b)\n"
        "  --suites <csv>              all or subset of prefill,decode,concurrent (default: all)\n"
        "  --check-parity              Compare local greedy decode to unpadded one-row generation\n"
        "  --prefill-lengths <csv>     Prefill token lengths (default: 512,4096,16384,32768)\n"
        "  --concurrencies <csv>       Multi-stream C levels (default: 1,4,8,16,32,64)\n"
        "  --concurrent-tokens <n>     Tokens generated per stream in concurrent suite (default: 256)\n"
        "  --decode-scale <factor>     Scale max_tokens of single-stream fixtures (default: 1.0)\n"
        "  --drafter <mode>            hybrid|dflash2|suffix|mtp|none (default: hybrid)\n"
        "  --mtp-window <N>            Native MTP history (default 32768, 0 = entire context)\n"
        "  --hybrid-mtp                Steer hybrid root scores with native MTP (default)\n"
        "  --spec <nodes>              Neural tree budget (0=off, default: 12)\n"
        "  --scalar-order              Use the original single-row FP32 decode reductions\n"
        "  --two-block-df              Try a second block on confident greedy drafts\n"
        "  --no-two-block-df           Use one DFlash2 block (default)\n"
        "  --spec-chain <depth>        Max chain depth including edits (default: 63)\n"
        "  --max-running <slots>       Engine max_running slots (default: 64)\n"
        "  --kv <int8|fp8|bf16|fp16|nvfp4>        KV cache dtype (default: int8)\n"
        "  --kv-pool-tokens <tokens>   KV pool capacity in tokens (default: max-context)\n"
        "  --max-context <tokens>      Max sequence length (default: 1048576)\n"
        "  --json-out <file>           Save structured JSON report to file\n"
        "  --help, -h                  Show this help message\n",
        prog,
        prog);
}

} // namespace

int main(int argc, char** argv) {
    sf::EngineConfig ecfg{};
    ecfg.max_running = 64; // Allow C=1..64 bare-metal scaling out of the box!
    std::string drafter_str = "hybrid";
    std::string http_url;
    std::string suites_csv = "all";
    std::string prefill_csv = "512,4096,16384,32768";
    std::string conc_csv = "1,4,8,16,32,64";
    std::string json_out_path;
    int32_t concurrent_tokens = 256;
    double decode_scale = 1.0;
    bool check_parity = false;
    bool parity_ok = true;

    auto require_arg = [&](int& idx, const char* flag) -> const char* {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "Error: %s requires an argument\n", flag);
            std::exit(2);
        }
        return argv[++idx];
    };

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model" || arg == "-m") {
            ecfg.model_path = require_arg(i, argv[i]);
        } else if (arg == "--http") {
            http_url = require_arg(i, "--http");
        } else if (arg == "--alias") {
            ecfg.model_alias = require_arg(i, "--alias");
        } else if (arg == "--check-parity") {
            check_parity = true;
        } else if (arg == "--suites") {
            suites_csv = require_arg(i, "--suites");
        } else if (arg == "--prefill-lengths") {
            prefill_csv = require_arg(i, "--prefill-lengths");
        } else if (arg == "--concurrencies") {
            conc_csv = require_arg(i, "--concurrencies");
        } else if (arg == "--concurrent-tokens") {
            concurrent_tokens = std::max(8, std::atoi(require_arg(i, "--concurrent-tokens")));
        } else if (arg == "--decode-scale") {
            decode_scale = std::max(0.02, std::atof(require_arg(i, "--decode-scale")));
        } else if (arg == "--drafter") {
            drafter_str = require_arg(i, "--drafter");
        } else if (arg == "--spec") {
            ecfg.spec_tree_budget = std::max(0, std::atoi(require_arg(i, "--spec")));
        } else if (arg == "--scalar-order") {
            ecfg.scalar_order = true;
        } else if (arg == "--two-block-df") {
            ecfg.allow_two_block_df = true;
        } else if (arg == "--no-two-block-df") {
            ecfg.allow_two_block_df = false;
        } else if (arg == "--spec-chain") {
            ecfg.spec_max_chain = std::max(1, std::atoi(require_arg(i, "--spec-chain")));
        } else if (arg == "--max-running") {
            ecfg.max_running = std::clamp(std::atoi(require_arg(i, "--max-running")), 1, 64);
        } else if (arg == "--mtp-window") {
            const std::string_view v(require_arg(i, "--mtp-window"));
            const auto parsed = std::from_chars(v.data(), v.data() + v.size(), ecfg.mtp_window);
            if (parsed.ec != std::errc{} || parsed.ptr != v.data() + v.size() ||
                ecfg.mtp_window < 0 || ecfg.mtp_window > 1048576) {
                std::fprintf(stderr, "Expected --mtp-window between 0 and 1048576\n");
                return 1;
            }
        } else if (arg == "--hybrid-mtp") {
            ecfg.hybrid_mtp = true;
        } else if (arg == "--kv") {
            ecfg.kv_dtype = require_arg(i, "--kv");
        } else if (arg == "--kv-pool-tokens") {
            ecfg.kv_pool_tokens = std::max(0, std::atoi(require_arg(i, "--kv-pool-tokens")));
        } else if (arg == "--max-context" || arg == "-c") {
            ecfg.max_context = std::max(1024, std::atoi(require_arg(i, argv[i])));
        } else if (arg == "--no-cuda-graphs") {
            ecfg.enable_cuda_graphs = false;
        } else if (arg == "--no-warmup") {
            ecfg.warmup_graphs = false;
        } else if (arg == "--no-prefix-cache") {
            ecfg.enable_prefix_cache = false;
        } else if (arg == "--json-out") {
            json_out_path = require_arg(i, "--json-out");
        } else if (!arg.empty() && arg[0] != '-' && ecfg.model_path.empty()) {
            ecfg.model_path = std::string(arg);
        } else {
            std::fprintf(stderr, "Error: unknown argument '%.*s'\n",
                         static_cast<int>(arg.size()), arg.data());
            print_usage(argv[0]);
            return 2;
        }
    }

    const bool run_all = (suites_csv == "all");
    const bool want_prefill = run_all || (suites_csv.find("prefill") != std::string::npos);
    const bool want_decode = run_all || (suites_csv.find("decode") != std::string::npos);
    const bool want_conc = run_all || (suites_csv.find("concurrent") != std::string::npos);

    if (check_parity && (!want_decode || !http_url.empty())) {
        std::fprintf(stderr, "--check-parity requires the in-process decode suite\n");
        return 2;
    }
    const std::vector<int32_t> prefill_lengths = parse_csv_ints(prefill_csv);
    const std::vector<int32_t> concurrencies = parse_csv_ints(conc_csv);
    const std::vector<DecodeFixture> fixtures = build_decode_fixtures(decode_scale);

    sf::json::Value report = sf::json::Value::object();

    // ========================================================================
    // MODE 2: HTTP Server Client Benchmark (`--http http://host:port`)
    // ========================================================================
    if (!http_url.empty()) {
        std::string host, base_path;
        int port = 8000;
        if (!parse_http_url(http_url, host, port, base_path)) {
            std::fprintf(stderr, "Error: invalid --http URL '%s'\n", http_url.c_str());
            return 2;
        }
        report.set("mode", "http");
        report.set("target", http_url);
        report.set("model", ecfg.model_alias);
        const auto epoch0 = Clock::now();

        std::printf("=== Superfast-Blackwell HTTP Benchmark (%s) ===\n", http_url.c_str());

        if (want_prefill && !prefill_lengths.empty()) {
            sf::json::Value pre_arr = sf::json::Value::array();
            for (int32_t tlen : prefill_lengths) {
                std::string cold_doc = build_synthetic_doc(
                    tlen, "http_cold_" + std::to_string(tlen) + "_" + std::to_string(Clock::now().time_since_epoch().count()),
                    "Reply with ONLY READY.");
                auto rc = http_stream_chat(host, port, base_path, ecfg.model_alias, cold_doc, 1, "none", epoch0);
                std::printf("prefill_%d_cold: %.1f tok/s (ttft=%.2f ms, prompt=%d)\n",
                            tlen, rc.prefill_tok_s, rc.ttft_ms, rc.prompt_tokens);

                sf::json::Value row_c = sf::json::Value::object();
                row_c.set("target_tokens", static_cast<int64_t>(tlen));
                row_c.set("cache_mode", "cold");
                row_c.set("ok", rc.ok);
                row_c.set("prompt_tokens", static_cast<int64_t>(rc.prompt_tokens));
                row_c.set("cached_tokens", static_cast<int64_t>(rc.cached_tokens));
                row_c.set("ttft_ms", std::round(rc.ttft_ms * 100.0) / 100.0);
                row_c.set("prefill_tok_s", std::round(rc.prefill_tok_s * 10.0) / 10.0);
                pre_arr.push_back(std::move(row_c));

                std::string shared_nonce = "http_shared_" + std::to_string(tlen) + "_" +
                                           std::to_string(Clock::now().time_since_epoch().count());
                std::string warm1 = build_synthetic_doc(tlen, shared_nonce, "Reply with ONLY 1.");
                std::string warm2 = build_synthetic_doc(tlen, shared_nonce, "Reply with ONLY 2.");
                (void)http_stream_chat(host, port, base_path, ecfg.model_alias, warm1, 1, "none", epoch0);
                auto rw = http_stream_chat(host, port, base_path, ecfg.model_alias, warm2, 1, "none", epoch0);
                std::printf("prefill_%d_cached: %.1f tok/s (ttft=%.2f ms, cached=%d/%d)\n",
                            tlen, rw.prefill_tok_s, rw.ttft_ms, rw.cached_tokens, rw.prompt_tokens);

                sf::json::Value row_w = sf::json::Value::object();
                row_w.set("target_tokens", static_cast<int64_t>(tlen));
                row_w.set("cache_mode", "prefix_cached");
                row_w.set("ok", rw.ok);
                row_w.set("prompt_tokens", static_cast<int64_t>(rw.prompt_tokens));
                row_w.set("cached_tokens", static_cast<int64_t>(rw.cached_tokens));
                row_w.set("ttft_ms", std::round(rw.ttft_ms * 100.0) / 100.0);
                row_w.set("effective_prefill_tok_s", std::round(rw.prefill_tok_s * 10.0) / 10.0);
                pre_arr.push_back(std::move(row_w));
            }
            report.set("prefill", std::move(pre_arr));
        }

        if (want_decode) {
            sf::json::Value dec_arr = sf::json::Value::array();
            for (const auto& fx : fixtures) {
                auto r = http_stream_chat(host, port, base_path, ecfg.model_alias, fx.prompt,
                                          fx.max_tokens, fx.reasoning_effort, epoch0);
                std::printf("decode_%s: %.2f tok/s (ttft=%.2f ms, gen=%d, acc=%.1f%%, dl=%.2f)\n",
                            fx.category.c_str(), r.decode_tok_s, r.ttft_ms, r.completion_tokens,
                            r.acc_rate * 100.0, r.mean_accepted_len);

                sf::json::Value row = sf::json::Value::object();
                row.set("category", fx.category);
                row.set("reasoning_effort", fx.reasoning_effort);
                row.set("ok", r.ok);
                row.set("prompt_tokens", static_cast<int64_t>(r.prompt_tokens));
                row.set("completion_tokens", static_cast<int64_t>(r.completion_tokens));
                row.set("ttft_ms", std::round(r.ttft_ms * 100.0) / 100.0);
                row.set("decode_tok_s", std::round(r.decode_tok_s * 100.0) / 100.0);
                row.set("acceptance_rate", std::round(r.acc_rate * 10000.0) / 10000.0);
                row.set("mean_accepted_len", std::round(r.mean_accepted_len * 1000.0) / 1000.0);
                dec_arr.push_back(std::move(row));
            }
            report.set("single_stream_decode", std::move(dec_arr));
        }

        if (want_conc && !concurrencies.empty()) {
            static constexpr const char* kTopics[] = {
                "Write a C++20 coroutine task scheduler overview with code snippets.",
                "Explain Blackwell NVFP4 block scaling and warp-level matrix register layouts.",
                "Design a distributed Raft consensus log compaction state machine in detail.",
                "Implement a vectorized ARM64 NEON UTF-8 validator and explain each step.",
                "Derive online softmax rescaling in FlashAttention-2 and Split-KV decoding.",
                "Write PostgreSQL query optimization rules for partitioned time-series tables.",
                "Explain Linux io_uring submission/completion rings and registered file buffers.",
                "Implement a deterministic Philox4x32-10 counter-based PRNG in C++.",
            };
            sf::json::Value conc_arr = sf::json::Value::array();
            double c1_tps = 0.0;

            for (int32_t c : concurrencies) {
                std::vector<HttpStreamMetrics> results(static_cast<size_t>(c));
                std::barrier sync_bar(c);
                std::vector<std::thread> threads;
                threads.reserve(static_cast<size_t>(c));

                const auto t_c0 = Clock::now();
                for (int32_t idx = 0; idx < c; ++idx) {
                    threads.emplace_back([&, idx]() {
                        std::string p = "[Stream " + std::to_string(idx + 1) + "/" + std::to_string(c) + "] " +
                                        kTopics[idx % 8];
                        sync_bar.arrive_and_wait();
                        results[static_cast<size_t>(idx)] =
                            http_stream_chat(host, port, base_path, ecfg.model_alias, p, concurrent_tokens, "none", epoch0);
                    });
                }
                for (auto& th : threads) th.join();
                const double wall_s = std::max(1e-6, std::chrono::duration<double>(Clock::now() - t_c0).count());

                int ok_n = 0, total_toks = 0;
                double min_first = 1e30, max_last = 0.0;
                int pure_toks = 0;
                std::vector<double> ttfts;
                for (const auto& r : results) {
                    if (!r.ok) continue;
                    ++ok_n;
                    total_toks += r.completion_tokens;
                    pure_toks += std::max(0, r.completion_tokens - 1);
                    min_first = std::min(min_first, r.t_first_s);
                    max_last = std::max(max_last, r.t_last_s);
                    ttfts.push_back(r.ttft_ms);
                }
                std::sort(ttfts.begin(), ttfts.end());
                const double agg_e2e = static_cast<double>(total_toks) / wall_s;
                const double pure_win = std::max(1e-6, max_last - min_first);
                const double agg_dec = (ok_n > 0 && max_last > min_first) ? (static_cast<double>(pure_toks) / pure_win) : agg_e2e;
                if (c == 1 || c1_tps <= 0.0) c1_tps = agg_e2e;

                std::printf("concurrent_C%d: %.2f tok/s (pure_decode=%.2f tok/s, ok=%d/%d, ttft_p50=%.1f ms)\n",
                            c, agg_e2e, agg_dec, ok_n, c, percentile_sorted(ttfts, 0.50));

                sf::json::Value row = sf::json::Value::object();
                row.set("concurrency", static_cast<int64_t>(c));
                row.set("ok_streams", static_cast<int64_t>(ok_n));
                row.set("total_completion_tokens", static_cast<int64_t>(total_toks));
                row.set("wall_time_s", std::round(wall_s * 1000.0) / 1000.0);
                row.set("aggregate_e2e_tok_s", std::round(agg_e2e * 100.0) / 100.0);
                row.set("aggregate_pure_decode_tok_s", std::round(agg_dec * 100.0) / 100.0);
                row.set("ttft_p50_ms", std::round(percentile_sorted(ttfts, 0.50) * 100.0) / 100.0);
                row.set("ttft_p95_ms", std::round(percentile_sorted(ttfts, 0.95) * 100.0) / 100.0);
                row.set("scaling_vs_c1", c1_tps > 0.0 ? std::round((agg_e2e / c1_tps) * 100.0) / 100.0 : 1.0);
                conc_arr.push_back(std::move(row));
            }
            report.set("concurrent_decode", std::move(conc_arr));
        }

        const std::string line_json = report.dump(false);
        if (!json_out_path.empty()) {
            std::ofstream ofs(json_out_path);
            ofs << line_json << "\n";
        }
        std::printf("%s\n", line_json.c_str());
        return 0;
    }

    // ========================================================================
    // MODE 1: Bare-Metal In-Process Engine Benchmark
    // ========================================================================
    if (ecfg.model_path.empty()) {
        ecfg.model_path = sf::default_model_path();
        if (::access(ecfg.model_path.c_str(), R_OK) != 0) {
            std::fprintf(stderr, "Error: specify a readable pack via --model or SF_MODEL, or use --http <url>\n\n");
            print_usage(argv[0]);
            return 2;
        }
    }
    ecfg.drafter = sf::parse_drafter_mode(drafter_str, ecfg.spec_tree_budget);
#ifdef SF_PROFILE
    ecfg.enable_cuda_graphs = false;
#endif

    const std::string pack_name = std::filesystem::path(ecfg.model_path).filename().string();
    std::printf("=== Superfast-Blackwell Bare-Metal In-Process Benchmark ===\n");
    std::printf("model: %s | kv=%s | drafter=%s | spec=%d | max_running=%d\n",
                pack_name.c_str(), ecfg.kv_dtype.c_str(), drafter_str.c_str(),
                ecfg.spec_tree_budget, ecfg.max_running);
    std::fflush(stdout);

    const auto t_load0 = Clock::now();
    sf::Engine engine;
    std::string err;
    if (!engine.load(ecfg, &err)) {
        std::fprintf(stderr, "[superfast-bench] Engine load failed: %s\n", err.c_str());
        return 1;
    }
    const auto t_eng_done = Clock::now();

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
        std::fprintf(stderr, "[superfast-bench] Tokenizer load failed: %s\n", err.c_str());
        engine.shutdown();
        return 1;
    }
    const auto t_load_done = Clock::now();

    const double engine_load_ms = std::chrono::duration<double, std::milli>(t_eng_done - t_load0).count();
    const double tok_load_ms = std::chrono::duration<double, std::milli>(t_load_done - t_eng_done).count();
    const double cold_load_s = std::chrono::duration<double>(t_load_done - t_load0).count();
    const sf::EngineStats st0 = engine.stats();

    std::printf("load_time: %.3f s (engine=%.1f ms, tokenizer=%.1f ms, mapped=%.2f GiB, workspace=%.2f GiB, kv=%.2f GiB, rss=%.2f GiB)\n",
                cold_load_s, engine_load_ms, tok_load_ms,
                st0.model_mapped_gib, st0.gpu_workspace_gib, st0.kv_pool_gib, read_process_rss_gib());
    std::fflush(stdout);

    report.set("mode", "bare_metal_in_process");
    report.set("model_path", pack_name);
    report.set("drafter", drafter_str);
    report.set("mtp_window", static_cast<int64_t>(ecfg.mtp_window));
    report.set("hybrid_mtp", engine.config().hybrid_mtp);
    report.set("allow_two_block_df", ecfg.allow_two_block_df);
    report.set("scalar_order", ecfg.scalar_order);
    report.set("spec_tree_budget", static_cast<int64_t>(ecfg.spec_tree_budget));
    report.set("kv_dtype", ecfg.kv_dtype);

    sf::json::Value load_obj = sf::json::Value::object();
    load_obj.set("cold_load_time_s", std::round(cold_load_s * 1000.0) / 1000.0);
    load_obj.set("engine_load_ms", std::round(engine_load_ms * 10.0) / 10.0);
    load_obj.set("tokenizer_load_ms", std::round(tok_load_ms * 10.0) / 10.0);
    load_obj.set("model_mapped_gib", std::round(st0.model_mapped_gib * 100.0) / 100.0);
    load_obj.set("gpu_workspace_gib", std::round(st0.gpu_workspace_gib * 100.0) / 100.0);
    load_obj.set("kv_pool_gib", std::round(st0.kv_pool_gib * 100.0) / 100.0);
    load_obj.set("peak_rss_gib", std::round(read_process_rss_gib() * 100.0) / 100.0);
    report.set("load_and_memory", std::move(load_obj));

    // ------------------------------------------------------------------------
    // Suite (b): Cold vs Prefix-Cached Prefill Throughput & TTFT
    // ------------------------------------------------------------------------
    if (want_prefill && !prefill_lengths.empty()) {
        sf::json::Value pre_arr = sf::json::Value::array();
        for (int32_t target_len : prefill_lengths) {
            if (target_len >= ecfg.max_context - 16) continue;

            std::string doc = build_synthetic_doc(target_len + 128, "bm_prefill_" + std::to_string(target_len),
                                                  "Summarize the core insight in one word.");
            std::vector<int32_t> base_ids = encode_chat_prompt(tokenizer, doc, "none");
            if (static_cast<int32_t>(base_ids.size()) > target_len && target_len > 16) {
                // Keep exact chat header & closing assistant `<think></think>` tokens while trimming middle body
                std::vector<int32_t> tail(base_ids.end() - 8, base_ids.end());
                base_ids.resize(static_cast<size_t>(target_len - 8));
                base_ids.insert(base_ids.end(), tail.begin(), tail.end());
            }

            engine.clear_prefix_cache();

            sf::GenerateRequest req_cold{};
            req_cold.prompt_tokens = base_ids;
            req_cold.max_new_tokens = 1;
            req_cold.stop_token_ids = {sf::kImEndId, sf::kEndOfTextId};
            req_cold.sampling.temperature = 0.0f;

            sf::GenerateResult res_cold = engine.generate(req_cold);
            const double cold_ms = std::max(0.001, res_cold.ttft_ms > 0.0 ? res_cold.ttft_ms : res_cold.total_ms);
            const double cold_tps = (res_cold.prefill_tok_per_s > 0.0)
                                        ? res_cold.prefill_tok_per_s
                                        : (static_cast<double>(res_cold.prompt_tokens) * 1000.0 / cold_ms);

            std::printf("prefill_%d_cold: %.1f tok/s (ttft=%.2f ms, prompt=%d)\n",
                        target_len, cold_tps, cold_ms, res_cold.prompt_tokens);
            std::fflush(stdout);

            sf::json::Value rc = sf::json::Value::object();
            rc.set("target_tokens", static_cast<int64_t>(target_len));
            rc.set("cache_mode", "cold");
            rc.set("ok", res_cold.ok);
            rc.set("prompt_tokens", static_cast<int64_t>(res_cold.prompt_tokens));
            rc.set("cached_tokens", static_cast<int64_t>(res_cold.cached_prefix_tokens));
            rc.set("ttft_ms", std::round(cold_ms * 100.0) / 100.0);
            rc.set("prefill_tok_s", std::round(cold_tps * 10.0) / 10.0);
            pre_arr.push_back(std::move(rc));

            // Prefix-cached query: keep identical prefix up to last 6 tokens, alter 1 user token before closing tags
            sf::GenerateRequest req_warm = req_cold;
            if (req_warm.prompt_tokens.size() > 10) {
                size_t flip_pos = req_warm.prompt_tokens.size() - 7;
                req_warm.prompt_tokens[flip_pos] = (req_warm.prompt_tokens[flip_pos] == 17) ? 18 : 17;
            }
            sf::GenerateResult res_warm = engine.generate(req_warm);
            const double warm_ms = std::max(0.001, res_warm.ttft_ms > 0.0 ? res_warm.ttft_ms : res_warm.total_ms);
            const double warm_eff_tps = static_cast<double>(res_warm.prompt_tokens) * 1000.0 / warm_ms;

            std::printf("prefill_%d_cached: %.1f tok/s (ttft=%.2f ms, cached=%d/%d)\n",
                        target_len, warm_eff_tps, warm_ms, res_warm.cached_prefix_tokens, res_warm.prompt_tokens);
            std::fflush(stdout);

            sf::json::Value rw = sf::json::Value::object();
            rw.set("target_tokens", static_cast<int64_t>(target_len));
            rw.set("cache_mode", "prefix_cached");
            rw.set("ok", res_warm.ok);
            rw.set("prompt_tokens", static_cast<int64_t>(res_warm.prompt_tokens));
            rw.set("cached_tokens", static_cast<int64_t>(res_warm.cached_prefix_tokens));
            rw.set("ttft_ms", std::round(warm_ms * 100.0) / 100.0);
            rw.set("effective_prefill_tok_s", std::round(warm_eff_tps * 10.0) / 10.0);
            pre_arr.push_back(std::move(rw));
        }
        report.set("prefill", std::move(pre_arr));
    }

    // ------------------------------------------------------------------------
    // Suite (c): Single-Stream Decode Across 5 Fixture Categories
    // ------------------------------------------------------------------------
    if (want_decode) {
        sf::json::Value dec_arr = sf::json::Value::array();
        const auto literals = sf::build_sam_literals(tokenizer);
        for (const auto& fx : fixtures) {
            engine.clear_prefix_cache();
            std::vector<int32_t> prompt_ids = encode_chat_prompt(tokenizer, fx.prompt, fx.reasoning_effort);

            sf::GenerateRequest greq{};
            greq.prompt_tokens = std::move(prompt_ids);
            greq.sam_literals = literals;
            greq.prediction_tokens = sf::edit_prediction(tokenizer, fx.prompt);
            greq.max_new_tokens = fx.max_tokens;
            greq.stop_token_ids = {sf::kImEndId, sf::kEndOfTextId};
            greq.sampling.temperature = 0.0f;

#ifdef SF_PROFILE
            std::fprintf(stderr, "FIXTURE\t%s\t%zu\n", fx.category.c_str(), greq.prompt_tokens.size());
#endif
            sf::GenerateResult res = engine.generate(greq);
            const double dec_tps = (res.decode_tok_per_s > 0.0)
                                       ? res.decode_tok_per_s
                                       : ((res.generated_tokens > 1 && res.decode_ms > 0.01)
                                              ? (static_cast<double>(res.generated_tokens - 1) * 1000.0 / res.decode_ms)
                                              : 0.0);

            std::printf("decode_%s: %.2f tok/s (ttft=%.2f ms, prompt=%d, gen=%d, steps=%d, acc=%.1f%%, dl=%.2f, df2=%lld, sfx=%lld)\n",
                        fx.category.c_str(),
                        dec_tps,
                        res.ttft_ms,
                        res.prompt_tokens,
                        res.generated_tokens,
                        res.decode_steps,
                        res.acceptance_rate * 100.0,
                        res.mean_accepted_len,
                        static_cast<long long>(res.dflash2_accepted),
                        static_cast<long long>(res.suffix_accepted));
            std::fflush(stdout);

            sf::json::Value row = sf::json::Value::object();
            row.set("category", fx.category);
            row.set("reasoning_effort", fx.reasoning_effort);
            row.set("ok", res.ok);
            row.set("prompt_tokens", static_cast<int64_t>(res.prompt_tokens));
            row.set("completion_tokens", static_cast<int64_t>(res.generated_tokens));
            row.set("decode_steps", static_cast<int64_t>(res.decode_steps));
            row.set("ms_per_step", res.decode_steps ? res.decode_ms / res.decode_steps : 0.0);
            row.set("tokens_per_step", res.decode_steps ? double(res.generated_tokens - 1) / res.decode_steps : 0.0);
            row.set("draft_nodes", static_cast<int64_t>(res.draft_tree_nodes_verified));
            row.set("primary_nodes", static_cast<int64_t>(res.draft_depth_offered));
            row.set("side_nodes", static_cast<int64_t>(res.draft_tree_nodes_verified - res.draft_depth_offered));
            row.set("ttft_ms", std::round(res.ttft_ms * 100.0) / 100.0);
            row.set("decode_ms", std::round(res.decode_ms * 100.0) / 100.0);
            row.set("decode_tok_s", std::round(dec_tps * 100.0) / 100.0);
            row.set("acceptance_rate", std::round(res.acceptance_rate * 10000.0) / 10000.0);
            row.set("mean_accepted_len", std::round(res.mean_accepted_len * 1000.0) / 1000.0);
            row.set("dflash2_accepted", static_cast<int64_t>(res.dflash2_accepted));
            row.set("mtp_proposed", static_cast<int64_t>(res.mtp_proposed));
            row.set("mtp_accepted", static_cast<int64_t>(res.mtp_accepted));
            row.set("suffix_accepted", static_cast<int64_t>(res.suffix_accepted));
            row.set("finish_reason", res.finish_reason);
            if (check_parity) {
                // Avoid reusing a checkpoint from the candidate run.
                engine.clear_prefix_cache();
                greq.session_id = "__spec:none:1";
                const sf::GenerateResult ref = engine.generate(greq);
                const auto& a = res.output_tokens;
                const auto& b = ref.output_tokens;
                size_t n = 0;
                while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
                const bool same = res.ok && ref.ok && !a.empty() && n == a.size() &&
                    n == b.size() && ref.finish_reason == res.finish_reason &&
                    ref.draft_tree_nodes_verified == 0;
                parity_ok &= same;
                row.set("matches_one_row", same);
                row.set("matching_prefix_tokens", static_cast<int64_t>(n));
                row.set("reference_tokens", static_cast<int64_t>(b.size()));
                std::printf("parity_%s: %s (prefix=%zu, candidate=%zu, reference=%zu)\n",
                            fx.category.c_str(), same ? "PASS" : "FAIL", n, a.size(), b.size());
                std::fflush(stdout);
            }
            dec_arr.push_back(std::move(row));
        }
        report.set("single_stream_decode", std::move(dec_arr));
    }

    // ------------------------------------------------------------------------
    // Suite (d): Multi-Stream Concurrent Throughput (`C = 1..64`)
    // ------------------------------------------------------------------------
    if (want_conc && !concurrencies.empty()) {
        static constexpr const char* kTopics[] = {
            "Write a C++20 coroutine task scheduler overview with code snippets.",
            "Explain Blackwell NVFP4 block scaling and warp-level matrix register layouts.",
            "Design a distributed Raft consensus log compaction state machine in detail.",
            "Implement a vectorized ARM64 NEON UTF-8 validator and explain each step.",
            "Derive online softmax rescaling in FlashAttention-2 and Split-KV decoding.",
            "Write PostgreSQL query optimization rules for partitioned time-series tables.",
            "Explain Linux io_uring submission/completion rings and registered file buffers.",
            "Implement a deterministic Philox4x32-10 counter-based PRNG in C++.",
        };

        sf::json::Value conc_arr = sf::json::Value::array();
        double c1_agg_tps = 0.0;

        for (int32_t c : concurrencies) {
            engine.clear_prefix_cache();

            std::vector<sf::GenerateRequest> batch;
            batch.reserve(static_cast<size_t>(c));
            for (int32_t idx = 0; idx < c; ++idx) {
                std::string p = "[Req " + std::to_string(idx + 1) + "/" + std::to_string(c) + "] " +
                                kTopics[idx % 8];
                sf::GenerateRequest r{};
                r.prompt_tokens = encode_chat_prompt(tokenizer, p, "none");
                r.max_new_tokens = concurrent_tokens;
                r.stop_token_ids = {sf::kImEndId, sf::kEndOfTextId};
                r.sampling.temperature = 0.0f;
                batch.push_back(std::move(r));
            }

#ifdef SF_PROFILE
            std::fprintf(stderr, "FIXTURE\tC%d\t0\n", c);
#endif
            const auto t_b0 = Clock::now();
            std::vector<sf::GenerateResult> res_list = engine.generate_batch(batch);
            const double wall_s = std::max(1e-6, std::chrono::duration<double>(Clock::now() - t_b0).count());

            int ok_n = 0;
            int64_t total_gen = 0;
            double sum_stream_tps = 0.0;
            std::vector<double> ttfts;
            double max_decode_ms = 0.0;

            for (const auto& r : res_list) {
                if (!r.ok) continue;
                ++ok_n;
                total_gen += r.generated_tokens;
                sum_stream_tps += r.decode_tok_per_s;
                ttfts.push_back(r.ttft_ms);
                max_decode_ms = std::max(max_decode_ms, r.decode_ms);
            }
            std::sort(ttfts.begin(), ttfts.end());

            const double agg_e2e_tps = static_cast<double>(total_gen) / wall_s;
            const double agg_pure_tps = (max_decode_ms > 0.1 && total_gen > ok_n)
                                            ? (static_cast<double>(total_gen - ok_n) * 1000.0 / max_decode_ms)
                                            : agg_e2e_tps;
            const double mean_stream_tps = (ok_n > 0) ? (sum_stream_tps / static_cast<double>(ok_n)) : 0.0;
            if (c == 1 || c1_agg_tps <= 0.0) c1_agg_tps = agg_e2e_tps;

            std::printf("concurrent_C%d: %.2f tok/s (pure_decode=%.2f tok/s, per_stream=%.2f tok/s, ok=%d/%d, ttft_p50=%.2f ms, scale=%.2fx)\n",
                        c,
                        agg_e2e_tps,
                        agg_pure_tps,
                        mean_stream_tps,
                        ok_n,
                        c,
                        percentile_sorted(ttfts, 0.50),
                        c1_agg_tps > 0.0 ? (agg_e2e_tps / c1_agg_tps) : 1.0);
            std::fflush(stdout);

            sf::json::Value row = sf::json::Value::object();
            row.set("concurrency", static_cast<int64_t>(c));
            row.set("ok_streams", static_cast<int64_t>(ok_n));
            row.set("failed_streams", static_cast<int64_t>(c - ok_n));
            row.set("total_completion_tokens", total_gen);
            row.set("wall_time_s", std::round(wall_s * 1000.0) / 1000.0);
            row.set("aggregate_e2e_tok_s", std::round(agg_e2e_tps * 100.0) / 100.0);
            row.set("aggregate_pure_decode_tok_s", std::round(agg_pure_tps * 100.0) / 100.0);
            row.set("mean_per_stream_decode_tok_s", std::round(mean_stream_tps * 100.0) / 100.0);
            row.set("ttft_p50_ms", std::round(percentile_sorted(ttfts, 0.50) * 100.0) / 100.0);
            row.set("ttft_p95_ms", std::round(percentile_sorted(ttfts, 0.95) * 100.0) / 100.0);
            row.set("scaling_vs_c1", c1_agg_tps > 0.0 ? std::round((agg_e2e_tps / c1_agg_tps) * 100.0) / 100.0 : 1.0);
            conc_arr.push_back(std::move(row));
        }
        report.set("concurrent_decode", std::move(conc_arr));
    }

    if (check_parity) report.set("parity_ok", parity_ok);

    // Update peak RSS after running all suites
    report.find_mut("load_and_memory")->set("peak_rss_gib", std::round(read_process_rss_gib() * 100.0) / 100.0);

    engine.shutdown();

    const std::string final_json = report.dump(false);
    if (!json_out_path.empty()) {
        std::ofstream ofs(json_out_path);
        ofs << final_json << "\n";
    }
    std::printf("%s\n", final_json.c_str());
    return parity_ok ? 0 : 1;
}
