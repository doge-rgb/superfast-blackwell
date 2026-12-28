// ============================================================================
// src/frontend/server.cpp — Zero-Dependency Non-Blocking C++20 HTTP/1.1 & SSE Server
//
//
// Design:
//   - Non-blocking POSIX TCP + Linux `epoll` (`EPOLLONESHOT`) + `eventfd` wakeup
//   - Pre-spawned worker thread pool (`C = 1..64` concurrent requests feeding
//     `sf::Engine::generate()`'s continuous batching scheduler simultaneously)
//   - `TCP_NODELAY` + `MSG_NOSIGNAL` + automatic `Expect: 100-continue` handling
//   - Smart SSE framing: atomic `Transfer-Encoding: chunked` on HTTP/1.1 keep-alive
//     connections, and zero-framing raw SSE on `Connection: close` clients
//   - Full OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`
//     (Codex TUI `wire_api = "responses"`), `/v1/models`, `/health`, `/`,
//   - Anthropic `/v1/messages`, `/v1/messages/count_tokens`,
//     `/metrics`, `/api/monitor`, `/tokenize`, `/detokenize`, `/apply-template`
// ============================================================================

#include "sf_server.hpp"
#include "http_telemetry.hpp"
#include "web_console.hpp"
#include "documents.hpp"
#include "draft_hints.hpp"
#include "sampling.hpp"
#include "json.hpp"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/epoll.h>
#include <sys/random.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sf {

namespace {

using Clock = std::chrono::steady_clock;

int64_t steady_ms() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               Clock::now().time_since_epoch())
        .count();
}

double wall_epoch_s() noexcept {
    return std::chrono::duration<double>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

int64_t wall_epoch_int() noexcept {
    return static_cast<int64_t>(std::time(nullptr));
}

inline char ascii_tolower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) out[i] = ascii_tolower(sv[i]);
    return out;
}

std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

bool iequals_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_tolower(a[i]) != ascii_tolower(b[i])) return false;
    }
    return true;
}

bool icontains_token(std::string_view header_val, std::string_view token) noexcept {
    size_t pos = 0;
    while (pos < header_val.size()) {
        size_t comma = header_val.find(',', pos);
        std::string_view part = (comma == std::string_view::npos)
                                    ? header_val.substr(pos)
                                    : header_val.substr(pos, comma - pos);
        if (iequals_ascii(trim_ascii(part), token)) return true;
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return false;
}

std::string url_decode(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '+' ) {
            out.push_back(' ');
        } else if (sv[i] == '%' && i + 2 < sv.size()) {
            int hi = hex_val(sv[i + 1]);
            int lo = hex_val(sv[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
            out.push_back(sv[i]);
        } else {
            out.push_back(sv[i]);
        }
    }
    return out;
}

std::string query_param(std::string_view query, std::string_view key) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string_view pair = (amp == std::string_view::npos)
                                    ? query.substr(pos)
                                    : query.substr(pos, amp - pos);
        size_t eq = pair.find('=');
        std::string_view k = (eq == std::string_view::npos) ? pair : pair.substr(0, eq);
        if (k == key) {
            return (eq == std::string_view::npos) ? std::string{} : url_decode(pair.substr(eq + 1));
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return {};
}

// Fast /proc & /sys readers for zero-subprocess `/metrics` & `/` telemetry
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

void read_system_mem_mib(int64_t& used_mib, int64_t& total_mib) noexcept {
    used_mib = 0;
    total_mib = 0;
    FILE* fp = std::fopen("/proc/meminfo", "r");
    if (!fp) return;
    char line[128];
    long long mem_total_kb = 0, mem_avail_kb = 0;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "MemTotal:", 9) == 0) {
            std::sscanf(line + 9, "%lld", &mem_total_kb);
        } else if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            std::sscanf(line + 13, "%lld", &mem_avail_kb);
        }
        if (mem_total_kb > 0 && mem_avail_kb > 0) break;
    }
    std::fclose(fp);
    if (mem_total_kb > 0) {
        total_mib = static_cast<int64_t>(mem_total_kb / 1024);
        used_mib = static_cast<int64_t>(std::max<long long>(0, mem_total_kb - mem_avail_kb) / 1024);
    }
}

int read_soc_temp_c() noexcept {
    FILE* fp = std::fopen("/sys/class/thermal/thermal_zone0/temp", "r");
    if (!fp) return 0;
    long raw = 0;
    int matched = std::fscanf(fp, "%ld", &raw);
    std::fclose(fp);
    if (matched != 1 || raw <= 0) return 0;
    return static_cast<int>(raw >= 1000 ? (raw / 1000) : raw);
}

std::string read_codex_reasoning_mode() {
    const char* path = std::getenv("SF_REASONING_FILE");
    if (!path || !*path) return {};
    std::ifstream ifs(path);
    if (!ifs.is_open()) return {};
    std::string line;
    std::getline(ifs, line);
    std::string mode = to_lower_ascii(trim_ascii(line));
    if (mode == "none" || mode == "off" || mode == "minimal" ||
        mode == "low" || mode == "medium" || mode == "high" || mode == "xhigh") {
        return mode;
    }
    return {};
}

const char* http_status_reason(int code) noexcept {
    switch (code) {
        case 100: return "Continue";
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 409: return "Conflict";
        case 415: return "Unsupported Media Type";
        case 501: return "Not Implemented";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "OK";
    }
}

// Scoped to a single dispatch on a worker, never read by the GPU scheduler.
thread_local std::string response_headers;
struct HttpRequest {
    std::string method;
    std::string raw_target;
    std::string path;
    std::string query;
    std::string version; // "HTTP/1.1" or "HTTP/1.0"
    std::vector<std::pair<std::string, std::string>> headers; // lower-cased key -> trimmed value
    std::string body;

    std::string_view header(std::string_view lower_key) const noexcept {
        for (const auto& kv : headers) {
            if (kv.first == lower_key) return kv.second;
        }
        return {};
    }

    bool wants_keep_alive() const noexcept {
        std::string_view conn = header("connection");
        if (icontains_token(conn, "close")) return false;
        if (version == "HTTP/1.0") return icontains_token(conn, "keep-alive");
        return true;
    }
};

bool send_all(int fd, const char* data, size_t len, int timeout_ms) noexcept {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            int pr;
            do {
                pr = ::poll(&pfd, 1, timeout_ms);
            } while (pr < 0 && errno == EINTR);
            if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
                return false;
            }
            continue;
        }
        return false;
    }
    return true;
}

inline bool send_str(int fd, std::string_view sv, int timeout_ms) noexcept {
    return send_all(fd, sv.data(), sv.size(), timeout_ms);
}

bool peer_closed_read(int fd) noexcept {
    char c = 0;
    ssize_t n = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true; // Clean FIN from client
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}

// SSE Writer supporting both HTTP/1.1 Transfer-Encoding: chunked (for keep-alive)
// and unframed Connection: close (for raw line readers).
class SseStreamWriter {
public:
    SseStreamWriter(int fd, bool chunked, int timeout_ms, bool allow_peek_disconnect)
        : fd_(fd),
          chunked_(chunked),
          timeout_ms_(timeout_ms),
          allow_peek_(allow_peek_disconnect) {}

    ~SseStreamWriter() { drain(); }

    bool begin_headers() noexcept {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n";
        hdr += response_headers;
        if (chunked_) {
            hdr += "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";
        } else {
            hdr += "Connection: close\r\n\r\n";
        }
        ok_ = send_str(fd_, hdr, timeout_ms_);
        if (ok_) {
            try {
                writer_ = std::thread([this] { write_loop(); });
            } catch (const std::system_error&) {
                ok_ = false;
            }
        }
        return ok_;
    }

    bool write_data(std::string_view json_payload) noexcept {
        if (!ok_) return false;
        frame_.clear();
        const size_t body_len = 6 + json_payload.size() + 2; // "data: " + payload + "\n\n"
        if (chunked_) {
            char hex[24];
            int hlen = std::snprintf(hex, sizeof(hex), "%zx\r\n", body_len);
            frame_.reserve(static_cast<size_t>(hlen) + body_len + 2);
            frame_.append(hex, static_cast<size_t>(hlen));
            frame_.append("data: ", 6);
            frame_.append(json_payload);
            frame_.append("\n\n\r\n", 4);
        } else {
            frame_.reserve(body_len);
            frame_.append("data: ", 6);
            frame_.append(json_payload);
            frame_.append("\n\n", 2);
        }
        return enqueue();
    }

    bool write_typed_event(std::string_view event_type, std::string_view json_payload) noexcept {
        if (!ok_) return false;
        frame_.clear();
        // "event: " + event_type + "\ndata: " + json_payload + "\n\n"
        const size_t body_len = 7 + event_type.size() + 7 + json_payload.size() + 2;
        if (chunked_) {
            char hex[24];
            int hlen = std::snprintf(hex, sizeof(hex), "%zx\r\n", body_len);
            frame_.reserve(static_cast<size_t>(hlen) + body_len + 2);
            frame_.append(hex, static_cast<size_t>(hlen));
            frame_.append("event: ", 7);
            frame_.append(event_type);
            frame_.append("\ndata: ", 7);
            frame_.append(json_payload);
            frame_.append("\n\n\r\n", 4);
        } else {
            frame_.reserve(body_len);
            frame_.append("event: ", 7);
            frame_.append(event_type);
            frame_.append("\ndata: ", 7);
            frame_.append(json_payload);
            frame_.append("\n\n", 2);
        }
        return enqueue();
    }

    bool finish(bool send_done_marker = true) noexcept {
        if (!ok_) return false;
        if (send_done_marker) {
            if (!write_data("[DONE]")) return false;
        }
        drain();
        if (ok_ && chunked_) {
            ok_ = send_str(fd_, "0\r\n\r\n", timeout_ms_);
        }
        return ok_;
    }

    bool ok() const noexcept { return ok_; }

private:
    int         fd_;
    bool        chunked_;
    int         timeout_ms_;
    bool        allow_peek_;
    // A request has one producer at a time. The writer owns all socket I/O
    // between headers and the terminating chunk. Keep stop/tool parsing on
    // the scheduler so its immediate cancellation semantics are unchanged.
    std::atomic<bool> ok_{true};
    std::thread writer_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::string pending_;
    bool closing_ = false;

    bool enqueue() {
        {
            std::lock_guard lock(mutex_);
            // Drop a stalled stream instead of stalling every active slot.
            if (closing_ || pending_.size() + frame_.size() > (4u << 20)) {
                ok_ = false;
                return false;
            }
            pending_.append(frame_);
        }
        cv_.notify_one();
        return ok_;
    }

    void write_loop() {
        std::string sending;
        unsigned batches = 0;
        for (;;) {
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return closing_ || !pending_.empty(); });
                if (pending_.empty()) return;
                pending_.swap(sending);
            }
            if ((allow_peek_ && (++batches % 8 == 0) && peer_closed_read(fd_)) ||
                !send_str(fd_, sending, timeout_ms_)) {
                ok_ = false;
                return;
            }
            sending.clear();
        }
    }

    void drain() {
        if (!writer_.joinable()) return;
        {
            std::lock_guard lock(mutex_);
            closing_ = true;
        }
        cv_.notify_one();
        writer_.join();
    }

    std::string frame_;
};

// Both Messages encodings consume the same sequence of Qwen events. Keep
// pending whitespace until it is clear whether a visible text block follows.
// Emit a tool block only once its complete typed object is available.
class AnthropicMessage {
    using Value = json::Value;
    static constexpr std::string_view signature = "sf-qwen4-sig-v1";
    SseStreamWriter* stream_;
    std::string id_, model_;
    int prompt_;
    bool omit_thinking_;
    bool started_ = false;
    int index_ = 0;
    Value blocks_ = Value::array();
    std::string channel_, body_, whitespace_;

    bool send(std::string_view type, Value event = Value::object()) {
        if (!stream_) return true;
        event.set("type", type);
        return stream_->write_typed_event(type, event.dump(false));
    }

    Value message(int cached, int generated) const {
        auto usage = Value::object();
        usage.set("input_tokens", prompt_ - cached);
        usage.set("cache_creation_input_tokens", 0);
        usage.set("cache_read_input_tokens", cached);
        usage.set("output_tokens", generated);
        auto msg = Value::object();
        msg.set("id", id_);
        msg.set("model", model_);
        msg.set("role", "assistant");
        msg.set("type", "message");
        msg.set("content", Value::array());
        msg.set("stop_reason", nullptr);
        msg.set("stop_sequence", nullptr);
        msg.set("usage", std::move(usage));
        return msg;
    }

    bool block_event(std::string_view type, std::string_view field = {}, Value value = nullptr) {
        if (!stream_) return true;
        auto event = Value::object();
        event.set("index", index_);
        if (!field.empty()) event.set(field, std::move(value));
        return send(type, std::move(event));
    }

    bool delta(std::string_view type, std::string_view field, std::string_view text) {
        auto d = Value::object();
        d.set("type", type);
        d.set(field, text);
        return block_event("content_block_delta", "delta", std::move(d));
    }

    bool close() {
        if (channel_.empty()) return true;
        auto block = Value::object();
        block.set("type", channel_);
        if (channel_ == "thinking") {
            if (stream_ && !delta("signature_delta", "signature", signature)) return false;
            block.set("signature", signature);
        }
        if (!stream_) {
            block.set(channel_, std::move(body_));
            blocks_.push_back(std::move(block));
            body_.clear();
        }
        channel_.clear();
        if (!block_event("content_block_stop")) return false;
        ++index_;
        return true;
    }

    bool tool(const ParsedToolCall& call) {
        whitespace_.clear();
        if (!close()) return false;
        Value args;
        if (!json::parse(call.arguments_json, args) || !args.is_object()) return false;
        auto block = Value::object();
        block.set("type", "tool_use");
        block.set("name", call.name);
        block.set("id", "toolu_" + id_.substr(4) + "_" + std::to_string(index_));
        if (stream_) {
            block.set("input", Value::object());
            if (!block_event("content_block_start", "content_block", std::move(block)) ||
                !delta("input_json_delta", "partial_json", call.arguments_json) ||
                !block_event("content_block_stop")) return false;
        } else {
            block.set("input", std::move(args));
            blocks_.push_back(std::move(block));
        }
        ++index_;
        return true;
    }

public:
    AnthropicMessage(SseStreamWriter* s, std::string id, std::string model, int prompt, bool omit_thinking)
        : stream_(s), id_(std::move(id)), model_(std::move(model)), prompt_(prompt),
          omit_thinking_(omit_thinking) {}

    bool begin(int cached) {
        if (!stream_ || started_) return true;
        started_ = true;
        auto event = Value::object();
        event.set("message", message(cached, 0));
        return send("message_start", std::move(event)) && send("ping");
    }

    bool process(const StreamEvent& ev) {
        if (ev.kind == StreamEventKind::ToolCall) return tool(ev.call);
        if (ev.kind != StreamEventKind::Reasoning && ev.kind != StreamEventKind::Content) return true;
        if (ev.text.empty()) return true;
        const bool thinking = ev.kind == StreamEventKind::Reasoning;
        const std::string_view next = thinking ? "thinking" : "text";
        if (channel_ != next) {
            if (!close()) return false;
            if (!thinking && trim_ascii(ev.text).empty()) {
                whitespace_ += ev.text;
                return true;
            }
            channel_ = next;
            if (stream_) {
                auto block = Value::object();
                block.set("type", next);
                block.set(next, "");
                if (!block_event("content_block_start", "content_block", std::move(block))) return false;
            }
        }
        if (!whitespace_.empty()) {
            if (!thinking) {
                if (stream_ && !delta("text_delta", "text", whitespace_)) return false;
                if (!stream_) body_ += whitespace_;
            }
            whitespace_.clear();
        }
        // Preserve the signed block boundary for clients that omit its text.
        if (thinking && omit_thinking_) return true;
        if (!stream_) {
            body_ += ev.text;
            return true;
        }
        return delta(thinking ? "thinking_delta" : "text_delta", next, ev.text);
    }

    bool finish(const GenerateResult& res, std::string_view reason, std::string_view stop,
                Value& complete) {
        if (!begin(res.cached_prefix_tokens) || !close()) return false;
        Value ending = stream_ ? Value::object() : message(res.cached_prefix_tokens, res.generated_tokens);
        ending.set("stop_reason", reason);
        ending.set("stop_sequence", stop.empty() ? Value(nullptr) : Value(stop));
        if (!stream_) {
            ending.set("content", std::move(blocks_));
            complete = std::move(ending);
            return true;
        }
        auto usage = Value::object();
        usage.set("output_tokens", res.generated_tokens);
        auto event = Value::object();
        event.set("delta", std::move(ending));
        event.set("usage", std::move(usage));
        return send("message_delta", std::move(event)) && send("message_stop") && stream_->finish(false);
    }
};

json::Value anthropic_error(std::string_view message, std::string_view type) {
    auto error = json::Value::object();
    error.set("type", type);
    error.set("message", message);
    auto event = json::Value::object();
    event.set("type", "error");
    event.set("error", std::move(error));
    return event;
}

void send_http_response(int fd,
                        int status_code,
                        std::string_view content_type,
                        std::string_view body,
                        bool keep_alive,
                        int timeout_ms) noexcept {
    char head[4096];
    int n = std::snprintf(
        head,
        sizeof(head),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %.*s\r\n"
        "Content-Length: %zu\r\n"
        "%s%s"
        "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, OpenAI-Beta, X-Api-Key, X-Request-Id, X-Client-Request-Id, X-Session-Conversations, X-Session-Id, X-OpenCode-Session-Id, Anthropic-Version, Anthropic-Beta\r\n"
        "Connection: %s\r\n\r\n",
        status_code,
        http_status_reason(status_code),
        static_cast<int>(content_type.size()),
        content_type.data(),
        body.size(), response_headers.c_str(), (status_code==503 || status_code==429)?"Retry-After: 1\r\n":"",
        keep_alive ? "keep-alive" : "close");
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(head)) return;
    if (body.size() <= 16384) {
        std::string combined;
        combined.reserve(static_cast<size_t>(n) + body.size());
        combined.append(head, static_cast<size_t>(n));
        combined.append(body);
        send_str(fd, combined, timeout_ms);
    } else {
        if (send_all(fd, head, static_cast<size_t>(n), timeout_ms)) {
            send_str(fd, body, timeout_ms);
        }
    }
}

void send_json(int fd, int status_code, const json::Value& val, bool keep_alive, int timeout_ms) noexcept {
    std::string dumped = val.dump(false);
    send_http_response(fd, status_code, "application/json; charset=utf-8", dumped, keep_alive, timeout_ms);
}

void send_openai_error(int fd,
                       int status_code,
                       std::string_view message,
                       std::string_view err_type,
                       bool keep_alive,
                       int timeout_ms) noexcept {
    json::Value err = json::Value::object();
    err.set("message", message);
    err.set("type", err_type);
    err.set("param", nullptr);
    err.set("code", nullptr);
    json::Value root = json::Value::object();
    root.set("error", std::move(err));
    send_json(fd, status_code, root, keep_alive, timeout_ms);
}

using sampling::parse_sampling_params;

std::vector<std::string> parse_stop_strings(const json::Value& req) {
    std::vector<std::string> stops;
    const json::Value* s = req.find("stop");
    if (!s || s->is_null()) return stops;
    if (s->is_string() && !s->as_string().empty()) {
        stops.push_back(s->as_string());
    } else if (s->is_array()) {
        for (const auto& item : s->as_array()) {
            if (item.is_string() && !item.as_string().empty()) {
                stops.push_back(item.as_string());
            }
        }
    }
    return stops;
}

json::Value build_timings_json(const GenerateResult& res) {
    const int32_t uncached = (res.prefilled_tokens > 0 || res.cached_prefix_tokens > 0)
                                 ? std::max<int32_t>(0, res.prompt_tokens - res.cached_prefix_tokens)
                                 : res.prompt_tokens;
    const double prompt_ms = std::max(0.001, res.prefill_ms > 0.0 ? res.prefill_ms : res.ttft_ms);
    const double decode_ms = std::max(0.0, res.decode_ms);
    const double pp_s = (res.prefill_tok_per_s > 0.0)
                            ? res.prefill_tok_per_s
                            : (uncached > 0 ? (static_cast<double>(uncached) * 1000.0 / prompt_ms) : 0.0);
    const double read_s = (res.prompt_tokens > 0)
                              ? (static_cast<double>(res.prompt_tokens) * 1000.0 / prompt_ms)
                              : 0.0;
    const double tg_s = (res.decode_tok_per_s > 0.0)
                            ? res.decode_tok_per_s
                            : ((res.generated_tokens > 1 && decode_ms > 0.01)
                                   ? (static_cast<double>(res.generated_tokens - 1) * 1000.0 / decode_ms)
                                   : (res.total_ms > 0.01 ? static_cast<double>(res.generated_tokens) * 1000.0 / res.total_ms : 0.0));

    json::Value t = json::Value::object();
    t.set("prompt_n", static_cast<int64_t>(uncached));
    t.set("cache_n", static_cast<int64_t>(res.cached_prefix_tokens));
    t.set("prompt_ms", std::round(prompt_ms * 100.0) / 100.0);
    t.set("prompt_per_second", std::round(pp_s * 100.0) / 100.0);
    t.set("read_per_second", std::round(read_s * 100.0) / 100.0);
    t.set("predicted_n", static_cast<int64_t>(res.generated_tokens));
    t.set("predicted_ms", std::round(decode_ms * 100.0) / 100.0);
    t.set("predicted_per_second", std::round(tg_s * 100.0) / 100.0);
    t.set("ttft_ms", std::round(res.ttft_ms * 100.0) / 100.0);
    t.set("total_ms", std::round(res.total_ms * 100.0) / 100.0);
    t.set("decode_steps", static_cast<int64_t>(res.decode_steps));
    t.set("draft_n", static_cast<int64_t>(res.draft_depth_offered));
    t.set("draft_n_accepted", static_cast<int64_t>(res.draft_accepted));
    t.set("dflash2_accepted", static_cast<int64_t>(res.dflash2_accepted));
    t.set("mtp_accepted", static_cast<int64_t>(res.mtp_accepted));
    t.set("mtp_proposed", static_cast<int64_t>(res.mtp_proposed));
    t.set("suffix_accepted", static_cast<int64_t>(res.suffix_accepted));
    t.set("mean_accepted_len", std::round(res.mean_accepted_len * 1000.0) / 1000.0);
    t.set("acceptance_rate", std::round(res.acceptance_rate * 10000.0) / 10000.0);
    return t;
}

json::Value build_chat_usage_json(int32_t prompt_tokens,
                                  int32_t cached_tokens,
                                  int32_t completion_tokens,
                                  int32_t reasoning_tokens) {
    json::Value u = json::Value::object();
    u.set("prompt_tokens", static_cast<int64_t>(prompt_tokens));
    u.set("completion_tokens", static_cast<int64_t>(completion_tokens));
    u.set("total_tokens", static_cast<int64_t>(prompt_tokens + completion_tokens));
    u.set("cached_tokens", static_cast<int64_t>(cached_tokens));

    json::Value ptd = json::Value::object();
    ptd.set("cached_tokens", static_cast<int64_t>(cached_tokens));
    u.set("prompt_tokens_details", std::move(ptd));

    json::Value ctd = json::Value::object();
    ctd.set("reasoning_tokens", static_cast<int64_t>(reasoning_tokens));
    u.set("completion_tokens_details", std::move(ctd));
    return u;
}

json::Value build_token_logprob_json(const Tokenizer& tok,
                                     int32_t token_id,
                                     float logprob,
                                     const std::vector<TokenLogprob>& top) {
    std::string_view raw = tok.token_bytes(token_id);
    std::string utf8 = tok.decode(&token_id, 1, false);
    json::Value bytes_arr = json::Value::array();
    for (unsigned char b : raw) bytes_arr.push_back(static_cast<int64_t>(b));

    json::Value item = json::Value::object();
    item.set("token", utf8);
    item.set("logprob", static_cast<double>(logprob));
    item.set("bytes", std::move(bytes_arr));

    json::Value top_arr = json::Value::array();
    for (const auto& cand : top) {
        std::string_view craw = tok.token_bytes(cand.token_id);
        std::string cutf8 = tok.decode(&cand.token_id, 1, false);
        json::Value cbytes = json::Value::array();
        for (unsigned char b : craw) cbytes.push_back(static_cast<int64_t>(b));
        json::Value cobj = json::Value::object();
        cobj.set("token", cutf8);
        cobj.set("logprob", static_cast<double>(cand.logprob));
        cobj.set("bytes", std::move(cbytes));
        top_arr.push_back(std::move(cobj));
    }
    item.set("top_logprobs", std::move(top_arr));
    return item;
}

// Merge two consecutive GenerateResults (used ONLY when thinking budget wrap-up triggers pass 2)
GenerateResult merge_two_pass_results(const GenerateResult& r1, const GenerateResult& r2) {
    GenerateResult m = r2;
    m.ok = r1.ok && r2.ok;
    m.prompt_tokens = r1.prompt_tokens;
    m.cached_prefix_tokens = r1.cached_prefix_tokens;
    m.prefilled_tokens = r1.prefilled_tokens;
    m.generated_tokens = r1.generated_tokens + r2.generated_tokens;

    m.output_tokens = r1.output_tokens;
    m.output_tokens.insert(m.output_tokens.end(), r2.output_tokens.begin(), r2.output_tokens.end());

    m.decode_steps = r1.decode_steps + r2.decode_steps;
    m.draft_depth_offered = r1.draft_depth_offered + r2.draft_depth_offered;
    m.draft_tree_nodes_verified = r1.draft_tree_nodes_verified + r2.draft_tree_nodes_verified;
    m.draft_accepted = r1.draft_accepted + r2.draft_accepted;
    m.dflash2_accepted = r1.dflash2_accepted + r2.dflash2_accepted;
    m.mtp_accepted = r1.mtp_accepted + r2.mtp_accepted;
    m.mtp_proposed = r1.mtp_proposed + r2.mtp_proposed;
    m.suffix_accepted = r1.suffix_accepted + r2.suffix_accepted;

    m.queue_wait_ms = r1.queue_wait_ms;
    m.prefill_ms = r1.prefill_ms;
    m.ttft_ms = r1.ttft_ms;
    m.decode_ms = r1.decode_ms + r2.total_ms;
    m.total_ms = r1.total_ms + r2.total_ms;
    m.prefill_tok_per_s = r1.prefill_tok_per_s;
    if (m.generated_tokens > 1 && m.decode_ms > 0.01) {
        m.decode_tok_per_s = static_cast<double>(m.generated_tokens - 1) * 1000.0 / m.decode_ms;
    }
    m.mean_accepted_len = (m.decode_steps > 0)
                              ? (static_cast<double>(m.generated_tokens) / static_cast<double>(m.decode_steps))
                              : 1.0;
    m.acceptance_rate = (m.draft_depth_offered > 0)
                            ? (static_cast<double>(m.draft_accepted) / static_cast<double>(m.draft_depth_offered))
                            : 0.0;
    return m;
}

// Responses API -> Chat Completions translator state
// Conversations use serialized chat turns, with no references to the engine's
// prefix cache. Keep each snapshot immutable so simultaneous continuations can
// branch without holding the lock while parsing or generating.
class ResponseHistory {
    using Snapshot = std::shared_ptr<const std::string>;
    struct Entry {
        std::string id;
        Snapshot data;
    };
    std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<std::string, std::list<Entry>::iterator> by_id_;
    size_t bytes_ = 0;
    static constexpr size_t max_entries = 256;
    static constexpr size_t max_bytes = 128u << 20;

public:
    void clear() {
        std::lock_guard lock(mu_);
        by_id_.clear();
        lru_.clear();
        bytes_=0;
    }

    Snapshot lookup(const std::string& id) {
        std::lock_guard lock(mu_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return {};
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->data;
    }

    void insert(const std::string& id, const json::Value& turns) {
        auto data = std::make_shared<const std::string>(turns.dump(false));
        if (data->size() > max_bytes) return;
        std::lock_guard lock(mu_);
        while (lru_.size() >= max_entries || bytes_ + data->size() > max_bytes) {
            bytes_ -= lru_.back().data->size();
            by_id_.erase(lru_.back().id);
            lru_.pop_back();
        }
        bytes_ += data->size();
        lru_.push_front({id, std::move(data)});
        by_id_.emplace(id, lru_.begin());
    }
};

// A continuation ID can expose conversation state. Keep it independent from
// the sequential request identifiers visible to the status line.
std::string new_response_id() {
    uint8_t bytes[16];
    size_t pos = 0;
    while (pos < sizeof(bytes)) {
        ssize_t n = ::getrandom(bytes + pos, sizeof(bytes) - pos, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return {};
        pos += static_cast<size_t>(n);
    }
    constexpr char hex[] = "0123456789abcdef";
    std::string id = "resp_";
    for (auto b : bytes) {
        id += hex[b >> 4];
        id += hex[b & 15];
    }
    return id;
}

struct ResponsesTranslation {
    json::Value                       chat_req = json::Value::object();
    std::unordered_set<std::string>   custom_tool_names;
    std::unordered_map<std::string, std::string> namespaces;
    bool search = false;

    void set_wire_name(json::Value& item, const std::string& flat) const {
        auto it = namespaces.find(flat);
        if (it == namespaces.end()) item.set("name", flat);
        else {
            item.set("namespace", it->second);
            item.set("name", flat.substr(it->second.size() + 1));
        }
    }
    std::string                       reasoning_summary_mode = "none"; // "auto", "concise", "detailed", "none"
    std::string                       effective_effort;
};

std::string extract_responses_content_text(const json::Value& content) {
    if (content.is_string()) return content.as_string();
    if (content.is_object()) return extract_responses_content_text(json::Value::Array{content});
    if (!content.is_array()) return {};
    std::string joined;
    for (const auto& part : content.as_array()) {
        if (part.is_string()) {
            joined += part.as_string();
            continue;
        }
        if (!part.is_object()) continue;
        std::string ptype = part.get("type").as_string();
        if (ptype == "input_text" || ptype == "output_text" || ptype == "text" || ptype == "summary_text" || ptype == "reasoning_text") {
            joined += part.get("text").as_string();
        }
    }
    return joined;
}

bool translate_responses_request(const json::Value& req,
                                 const ServerConfig& cfg,
                                 ResponsesTranslation& out,
                                 std::string& err) {
    json::Value messages = json::Value::array();

    if (const json::Value* inst = req.find("instructions"); inst && inst->is_string() && !inst->as_string().empty()) {
        json::Value sys = json::Value::object();
        sys.set("role", "system");
        sys.set("content", inst->as_string());
        messages.push_back(std::move(sys));
    }

    // Pending assistant turn accumulator for interleaved reasoning + function_call + message items
    bool has_pending_asst = false;
    std::string pending_reasoning;
    std::string pending_content;
    json::Value pending_tool_calls = json::Value::array();

    auto flush_pending_asst = [&]() {
        if (!has_pending_asst) return;
        json::Value msg = json::Value::object();
        msg.set("role", "assistant");
        if (pending_content.empty() && !pending_tool_calls.empty()) {
            msg.set("content", nullptr);
        } else {
            msg.set("content", pending_content);
        }
        if (!pending_reasoning.empty()) {
            msg.set("reasoning_content", pending_reasoning);
        }
        if (!pending_tool_calls.empty()) {
            msg.set("tool_calls", std::move(pending_tool_calls));
            pending_tool_calls = json::Value::array();
        }
        messages.push_back(std::move(msg));
        has_pending_asst = false;
        pending_reasoning.clear();
        pending_content.clear();
    };

    const json::Value* inp = req.find("input");
    if (!inp || inp->is_null()) {
        if (const json::Value* m = req.find("messages"); m && m->is_array()) {
            for (const auto& message : m->as_array()) messages.push_back(message);
        }
    } else if (inp->is_string()) {
        json::Value u = json::Value::object();
        u.set("role", "user");
        u.set("content", inp->as_string());
        messages.push_back(std::move(u));
    } else if (inp->is_array()) {
        bool compact=false, conversation=false;
        for (const auto& item : inp->as_array()) {
            const auto& type=item.get("type").as_string();
            if (type=="compaction" || type=="context_compaction") {
                flush_pending_asst();
                compact=true;
                auto msg=json::Value::object();
                msg.set("role","user");
                msg.set("content","[Compacted context unavailable]");
                messages.push_back(std::move(msg));
                continue;
            }
            if (item.is_string() || item.contains("role") || type=="message" ||
                type=="function_call_output" || type=="custom_tool_call_output") conversation=true;
            if (item.is_string()) {
                flush_pending_asst();
                json::Value u = json::Value::object();
                u.set("role", "user");
                u.set("content", item.as_string());
                messages.push_back(std::move(u));
                continue;
            }
            if (!item.is_object()) continue;
            std::string itype = item.get("type").as_string();

            if (itype == "reasoning") {
                std::string rtext = extract_responses_content_text(item.get("content"));
                if (rtext.empty()) rtext = extract_responses_content_text(item.get("summary"));
                if (!rtext.empty()) {
                    has_pending_asst = true;
                    if (!pending_reasoning.empty()) pending_reasoning.push_back('\n');
                    pending_reasoning += rtext;
                }
            } else if (itype == "function_call" || itype == "custom_tool_call" || itype == "tool_search_call") {
                has_pending_asst = true;
                std::string call_id = item.get("call_id").as_string();
                if (call_id.empty()) call_id = item.get("id").as_string_or("call_0");
                std::string fn_name = itype == "tool_search_call" ? "tool_search" : item.get("name").as_string();
                const auto& ns = item.get("namespace").as_string();
                if (!ns.empty()) fn_name = ns + "." + fn_name;
                std::string args_str;
                if (itype == "custom_tool_call") {
                    json::Value wrapped = json::Value::object();
                    wrapped.set("input", item.get("input").as_string());
                    args_str = wrapped.dump(false);
                } else {
                    const json::Value& av = item.get("arguments");
                    args_str = av.is_string() ? av.as_string() : (av.is_object() ? av.dump(false) : "{}");
                }
                json::Value fn = json::Value::object();
                fn.set("name", fn_name);
                fn.set("arguments", args_str);
                json::Value tc = json::Value::object();
                tc.set("id", call_id);
                tc.set("type", "function");
                tc.set("function", std::move(fn));
                pending_tool_calls.push_back(std::move(tc));
            } else if (itype == "function_call_output" || itype == "custom_tool_call_output" ||
                       itype == "tool_search_output") {
                flush_pending_asst();
                std::string call_id = item.get("call_id").as_string();
                const json::Value& out_v = item.get("output");
                std::string out_text;
                if (itype == "tool_search_output") out_text = item.get("tools").dump(false);
                else if (out_v.is_string()) out_text = out_v.as_string();
                else if (out_v.is_array()) out_text = extract_responses_content_text(out_v);
                else if (!out_v.is_null()) out_text = out_v.dump(false);

                json::Value tm = json::Value::object();
                tm.set("role", "tool");
                if (!call_id.empty()) tm.set("tool_call_id", call_id);
                tm.set("content", out_text);
                messages.push_back(std::move(tm));
            } else if (itype == "message" || item.contains("role")) {
                std::string role = item.get("role").as_string_or("user");
                std::string text = extract_responses_content_text(item.get("content"));
                if (role == "assistant") {
                    has_pending_asst = true;
                    if (!pending_content.empty() && !text.empty()) pending_content.push_back('\n');
                    pending_content += text;
                } else {
                    flush_pending_asst();
                    json::Value m = json::Value::object();
                    m.set("role", role);
                    m.set("content", text);
                    messages.push_back(std::move(m));
                }
            }
        }
        flush_pending_asst();
        if (compact && !conversation) {
            err="A compaction snapshot alone cannot be replayed";
            return false;
        }
    }

    if (messages.empty()) {
        err = "Responses API request requires non-empty 'input' or 'instructions'";
        return false;
    }

    out.chat_req.set("messages", std::move(messages));
    if (const auto* parallel = req.find("parallel_tool_calls")) {
        out.chat_req.set("parallel_tool_calls", *parallel);
    }

    // The model accepts one flat function list. Keep namespaces separate
    // on the wire so clients can dispatch tools with identical local names.
    auto tools = json::Value::array();
    std::unordered_set<std::string> offered;
    auto add_tool = [&](const json::Value& entry, const std::string& ns, const std::string& description) {
        const auto kind = entry.get("type").as_string_or("function");
        const bool search = kind == "tool_search" && entry.get("execution").as_string_or("client") == "client";
        if (!search && kind != "custom" && kind != "function") return;
        const auto& t = entry.get("function").is_object() ? entry.get("function") : entry;
        const std::string name = search ? "tool_search" : t.get("name").as_string();
        if (name.empty()) return;
        const std::string flat = ns.empty() ? name : ns + "." + name;
        if (!offered.insert(flat).second) return;
        if (!ns.empty()) out.namespaces.emplace(flat, ns);
        if (search) out.search = true;

        std::string desc = description;
        if (!desc.empty()) desc += "\n\n";
        desc += t.get("description").as_string();
        auto params = t.contains("parameters") ? t.get("parameters") : t.get("inputSchema");
        if (kind == "custom") {
            out.custom_tool_names.insert(flat);
            const auto& fmt = t.get("format");
            if (fmt.get("type").as_string() == "grammar" && !fmt.get("definition").as_string().empty()) {
                desc += "\n\nUse this " + fmt.get("syntax").as_string() + " grammar for input.\n";
                desc += fmt.get("definition").as_string();
            }
            auto input = json::Value::object();
            input.set("type", "string");
            input.set("description", "Raw text input for this custom tool.");
            auto props = json::Value::object();
            props.set("input", std::move(input));
            auto required = json::Value::array();
            required.push_back("input");
            params = json::Value::object();
            params.set("type", "object");
            params.set("properties", std::move(props));
            params.set("required", std::move(required));
        } else if (!params.is_object()) {
            auto props = json::Value::object();
            if (search) {
                auto query = json::Value::object();
                query.set("type", "string");
                props.set("query", std::move(query));
                if (desc.empty()) desc = "Find deferred tools by keyword.";
            }
            params = json::Value::object();
            params.set("type", "object");
            params.set("properties", std::move(props));
        }
        auto fn = json::Value::object();
        fn.set("name", flat);
        if (!desc.empty() || t.contains("description")) fn.set("description", std::move(desc));
        fn.set("parameters", std::move(params));
        if (t.contains("strict")) fn.set("strict", t.get("strict"));
        auto wrap = json::Value::object();
        wrap.set("type", "function");
        wrap.set("function", std::move(fn));
        tools.push_back(std::move(wrap));
    };

    auto declare = [&](const json::Value& entries) {
        for (const auto& entry : entries.as_array()) {
            if (entry.get("type").as_string() == "namespace") {
                for (const auto& member : entry.get("tools").as_array()) {
                    add_tool(member, entry.get("name").as_string(), entry.get("description").as_string());
                }
            } else {
                add_tool(entry, {}, {});
            }
        }
    };
    declare(req.get("tools"));
    for (const auto& item : req.get("input").as_array()) {
        if (item.get("type").as_string() == "tool_search_output") declare(item.get("tools"));
    }
    if (!tools.empty()) out.chat_req.set("tools", std::move(tools));

    const auto& choice = req.get("tool_choice");
    if (choice.is_string() || choice.contains("function")) {
        out.chat_req.set("tool_choice", choice);
    } else if (choice.is_object()) {
        const auto& ns = choice.get("namespace").as_string();
        auto name = choice.get("name").as_string();
        if (choice.get("type").as_string() == "tool_search") name = "tool_search";
        if (!name.empty()) {
            auto forced = json::Value::object();
            forced.set("type", "function");
            forced.set("name", ns.empty() ? name : ns + "." + name);
            out.chat_req.set("tool_choice", std::move(forced));
        }
    }

    // Reasoning effort resolution: request.reasoning.effort -> request.reasoning_effort -> SF_REASONING_FILE -> server default
    std::string effort;
    if (const json::Value* r = req.find("reasoning"); r && r->is_object()) {
        if (const json::Value* eff = r->find("effort"); eff && eff->is_string()) {
            effort = eff->as_string();
        }
        if (const json::Value* sum = r->find("summary"); sum && !sum->is_null()) {
            const auto& mode=sum->as_string();
            if (mode!="auto" && mode!="concise" && mode!="detailed" && mode!="none") {
                err="reasoning.summary must be auto, concise, detailed or none";
                return false;
            }
            out.reasoning_summary_mode = mode;
        }
    }
    if (effort.empty()) {
        if (const json::Value* eff = req.find("reasoning_effort"); eff && eff->is_string()) {
            effort = eff->as_string();
        }
    }
    if (effort.empty() && cfg.read_codex_reasoning_file) {
        effort = read_codex_reasoning_mode();
    }
    if (effort.empty() && !cfg.default_reasoning_effort.empty()) {
        effort = cfg.default_reasoning_effort;
    }
    if (!effort.empty()) {
        out.chat_req.set("reasoning_effort", effort);
    }
    out.effective_effort = effort;

    return true;
}

} // namespace

// ============================================================================
// Monitor Record & Server Implementation
// ============================================================================

struct Live {
    enum Phase {Queued, Prompt, Thinking, Answering, Raw};
    static const char* name(Phase phase) {
        constexpr const char* names[]={"queued","prompt","thinking","answering","raw"};
        return names[phase];
    }
    std::string id, key, session, client, preview;
    std::atomic<Phase> phase{Queued};
    std::atomic<int> tokens{0};
    std::atomic<int> slot{-1}, prefilled{0};
    std::atomic<int64_t> heartbeat{0};
    std::atomic<bool> stalled{false};
    bool pinned=false;
    std::shared_ptr<std::atomic<bool>> signal=std::make_shared<std::atomic<bool>>(false);
};
thread_local std::shared_ptr<Live> tls_live;

struct MonitorRecord {
    std::shared_ptr<Live> live;
    std::string                id;
    std::string                model;
    std::string                path;
    std::string                method = "POST";
    bool                       stream = false;
    std::string                state  = "generating"; // "generating", "completed", "error"
    double                     started_at = 0.0;
    double                     finished_at = 0.0;
    bool                       has_finished = false;
    double                     first_token_s = 0.0;
    bool                       has_first_token = false;
    std::string                finish_reason;
    std::string                reasoning_effort;
    int32_t                    prompt_tokens = 0;
    int32_t                    cached_tokens = 0;
    int32_t                    completion_tokens = 0;
    int32_t                    reasoning_tokens = 0;
    json::Value                timings;
    std::string                reasoning_text;
    std::string                output_text;
    std::vector<ParsedToolCall> tool_calls;
};

static constexpr uint64_t kEpollTagWake   = 1;
static constexpr uint64_t kEpollTagListen = 2;
static constexpr uint64_t kEpollTagWeb = 3;

struct ConnState {
    bool web=false;
    uint64_t               id = 0;
    int                    fd = -1;
    std::string            buf;
    std::atomic<int64_t>   last_active_ms{0};
    std::atomic<bool>      in_worker{false};
    std::atomic<bool>      closed{false};
};

struct HttpServer::Impl {
    ServerConfig                  cfg;
    const Tokenizer*              tokenizer = nullptr;
    ServerBackend                 backend;
    std::shared_ptr<const std::vector<uint8_t>> sam_literals;

    int                           web_fd = -1;
    int                           listen_fd = -1;
    int                           epoll_fd  = -1;
    int                           wake_fd   = -1;
    std::atomic<int>              actual_port{0};
    std::atomic<bool>             running{false};
    std::atomic<bool>             stopping{false};
    std::atomic<bool>             starting{false};
    int64_t                       start_steady_ms = 0;
    int64_t                       start_epoch_s   = 0;

    std::thread                   accept_thread;
    std::thread                   metrics_thread;
    std::vector<std::thread>      workers;

    std::atomic<uint64_t>         next_conn_id{4};
    std::mutex                    conn_mu;
    std::unordered_map<uint64_t, std::shared_ptr<ConnState>> conns;

    std::mutex                    work_mu;
    std::condition_variable       work_cv;
    std::deque<std::shared_ptr<ConnState>> work_queue;

    std::mutex                    wait_mu;
    std::condition_variable       wait_cv;

    // Live server-level counters & rolling 1 Hz throughput history
    std::atomic<uint64_t>         req_seq{0};
    std::atomic<int32_t>          in_flight{0};
    std::atomic<uint64_t>         live_token_ticks{0};

    mutable std::mutex            hist_mu;
    std::deque<double>            history_tok_s;
    double                        live_tok_s = 0.0;
    double                        peak_tok_s = 0.0;

    mutable std::mutex            mon_mu;
    std::deque<std::shared_ptr<MonitorRecord>> monitor_ring;
    static constexpr size_t       kMonitorCapacity = 100;
    // Exact repeats should not re-run BPE on every HTTP worker. Equal text
    // can tokenize differently if markup was supplied as literal user text.
    // Match segment boundaries and literal spans as well as the bytes.
    struct Encoding {
        std::string text;
        std::vector<TextSpan> spans;
        std::vector<size_t> cuts;
        std::vector<int32_t> ids;
    };
    struct PreparedChatBody {
        bool anthropic = false;
        std::string default_effort;
        std::string raw_body;
        json::Value req;
        FormattedPrompt formatted;
        std::vector<int32_t> prompt_ids;
        int32_t doc_end = -1;
        std::vector<int32_t> pred_tokens;
        bool omit_thinking = false;
    };
    std::mutex encoding_mu;
    std::list<Encoding> encodings;
    std::list<std::shared_ptr<const PreparedChatBody>> prepared_bodies;

    bool encode_chat(const FormattedPrompt& prompt, std::vector<int32_t>& ids, std::string& err) {
        if (!media.empty()) {
            // Only normalized image parts may introduce vision special IDs.
            // Reject extra markers instead of silently moving image rows.
            constexpr std::string_view marker = "[SF_VISION_5]";
            const int start = tokenizer->token_id("<|vision_start|>");
            const int pad = tokenizer->token_id("<|image_pad|>");
            const int end = tokenizer->token_id("<|vision_end|>");
            if (start<0 || pad<0 || end<0 || media.size()>16) {
                err="Vision requires a compatible tokenizer and at most 16 images";
                return false;
            }
            size_t index=0;
            ids.clear();
            for (const auto& seg:prompt.segments) {
                std::string_view rest=seg.text;
                while(!rest.empty()) {
                    auto pos=rest.find(marker);
                    if(pos!=0) {
                        std::vector<int32_t> tokens;
                        if(!tokenizer->encode(rest.substr(0,pos),seg.allow_special,tokens,err)) return false;
                        ids.insert(ids.end(),tokens.begin(),tokens.end());
                    }
                    if(pos==rest.npos) break;
                    if(index>=media.size()) {err="Ambiguous image marker";return false;}
                    auto& f=media[index++];
                    ids.push_back(start);
                    f.start=int(ids.size());
                    ids.insert(ids.end(),(f.w/32)*(f.h/32),pad);
                    ids.push_back(end);
                    rest.remove_prefix(pos+marker.size());
                }
            }
            if(index!=media.size()) {err="Image marker missing";return false;}
            return true;
        }
        if (prompt.text.size() < 4096 || prompt.text.size() > (4u << 20))
            return Qwen4ChatFormatter::encode_formatted(*tokenizer, prompt, ids, err);
        {
            std::lock_guard lock(encoding_mu);
            for (auto it = encodings.begin(); it != encodings.end(); ++it) {
                if (it->cuts != prompt.cuts || it->text != prompt.text ||
                    !std::equal(it->spans.begin(), it->spans.end(),
                                prompt.plain_spans.begin(), prompt.plain_spans.end(),
                                [](TextSpan a, TextSpan b) { return a.begin == b.begin && a.end == b.end; }))
                    continue;
                ids = it->ids;
                encodings.splice(encodings.begin(), encodings, it);
                return true;
            }
        }
        if (!Qwen4ChatFormatter::encode_formatted(*tokenizer, prompt, ids, err)) return false;
        if (ids.size() <= 1048576 && prompt.cuts.size() + prompt.plain_spans.size() <= 65536) {
            std::lock_guard lock(encoding_mu);
            if (encodings.size() == 4) encodings.pop_back();
            encodings.push_front({prompt.text, prompt.plain_spans, prompt.cuts, ids});
        }
        return true;
    }

    ResponseHistory               response_history;

    Impl(const ServerConfig& c, const Tokenizer* tok, ServerBackend b)
        : cfg(c), tokenizer(tok), backend(std::move(b)), telemetry(cfg), reserve_mib(backend.reserve_mib) {
        if (cfg.worker_threads < 4) cfg.worker_threads = 4;
        init_models();
        if (tok && tok->loaded()) sam_literals = build_sam_literals(*tok);
    }

    void notify_wake() noexcept {
        if (wake_fd >= 0) {
            uint64_t one = 1;
            ssize_t r = ::write(wake_fd, &one, sizeof(one));
            (void)r;
        }
    }

    void close_conn(const std::shared_ptr<ConnState>& cs) noexcept {
        if (!cs) return;
        int fd_to_close = -1;
        {
            std::lock_guard<std::mutex> lk(conn_mu);
            if (cs->closed.exchange(true, std::memory_order_acq_rel)) return;
            conns.erase(cs->id);
            fd_to_close = cs->fd;
            if (fd_to_close >= 0 && epoll_fd >= 0) {
                ::epoll_ctl(epoll_fd, EPOLL_CTL_DEL, fd_to_close, nullptr);
            }
        }
        if (fd_to_close >= 0) {
            ::shutdown(fd_to_close, SHUT_RDWR);
            ::close(fd_to_close);
        }
    }

    bool rearm_conn(const std::shared_ptr<ConnState>& cs) noexcept {
        if (!cs) return false;
        std::lock_guard<std::mutex> lk(conn_mu);
        if (cs->closed.load(std::memory_order_acquire) || cs->fd < 0 || stopping.load() || epoll_fd < 0) {
            return false;
        }
        cs->last_active_ms.store(steady_ms(), std::memory_order_relaxed);
        struct epoll_event ev{};
        ev.events = EPOLLIN | EPOLLRDHUP | EPOLLONESHOT;
        ev.data.u64 = cs->id;
        if (::epoll_ctl(epoll_fd, EPOLL_CTL_MOD, cs->fd, &ev) != 0) {
            return false;
        }
        cs->in_worker.store(false, std::memory_order_release);
        return true;
    }

    std::shared_ptr<MonitorRecord> begin_monitor(std::string_view path,
                                                 bool stream,
                                                 std::string_view effort,
                                                 int32_t prompt_toks) {
        auto rec = std::make_shared<MonitorRecord>();
        rec->live=tls_live;
        rec->id = tls_live ? tls_live->key : "req_" + std::to_string(++req_seq);
        if(tls_live && (effort=="none" || effort=="off")) tls_live->phase=Live::Answering;
        rec->model = profile().model_alias;
        rec->path = std::string(path);
        rec->stream = stream;
        rec->state = "generating";
        rec->started_at = wall_epoch_s();
        rec->reasoning_effort = std::string(effort);
        rec->prompt_tokens = prompt_toks;

        std::lock_guard<std::mutex> lk(mon_mu);
        if (monitor_ring.size() >= kMonitorCapacity) {
            monitor_ring.pop_front();
        }
        monitor_ring.push_back(rec);
        return rec;
    }

    void update_monitor_event(const std::shared_ptr<MonitorRecord>& rec,
                              const StreamEvent& ev,
                              double elapsed_first_s) {
        if (!rec) return;
        std::lock_guard<std::mutex> lk(mon_mu);
        if (rec->live && rec->live->phase!=Live::Raw)
            rec->live->phase=(ev.kind==StreamEventKind::Reasoning?Live::Thinking:Live::Answering);
        if (!rec->has_first_token && elapsed_first_s > 0.0) {
            rec->first_token_s = elapsed_first_s;
            rec->has_first_token = true;
        }
        if (ev.kind == StreamEventKind::Reasoning) {
            rec->reasoning_text += ev.text;
        } else if (ev.kind == StreamEventKind::Content) {
            rec->output_text += ev.text;
        } else if (ev.kind == StreamEventKind::ToolCall) {
            rec->tool_calls.push_back(ev.call);
        }
    }

    void finish_monitor(const std::shared_ptr<MonitorRecord>& rec,
                        const GenerateResult& res,
                        std::string_view finish_reason,
                        bool ok, size_t reasoning_tokens = 0) {
        if (!rec) return;
        std::unique_lock<std::mutex> lk(mon_mu);
        rec->state = ok ? "completed" : "error";
        rec->finished_at = wall_epoch_s();
        rec->has_finished = true;
        if (!rec->has_first_token && res.ttft_ms > 0.0) {
            rec->first_token_s = res.ttft_ms / 1000.0;
            rec->has_first_token = true;
        }
        rec->finish_reason = std::string(finish_reason);
        rec->prompt_tokens = res.prompt_tokens;
        rec->cached_tokens = res.cached_prefix_tokens;
        rec->completion_tokens = res.generated_tokens;
        rec->reasoning_tokens = static_cast<int32_t>(reasoning_tokens);
        // Keep only timings. Full logprob arrays scale with the output length.
        rec->timings = build_timings_json(res);
        lk.unlock();   // Do not hold the stream callback lock across a totals-file update.
        log(rec->id+" "+rec->finish_reason+" "+std::to_string(res.generated_tokens)+" tokens");
        telemetry.finish(res,finish_reason,(rec->finished_at-rec->started_at)*1000,rec->first_token_s*1000);
        if (cfg.request_lines) {
            std::printf("[server] request prompt %d cached %d output %d prompt_read %.0f ms total %.0f ms prefill %.1f tok/s decode %.1f tok/s\n",
                res.prompt_tokens,res.cached_prefix_tokens,res.generated_tokens,res.prefill_ms,res.prefill_ms+res.decode_ms,
                res.prefill_ms>0?1000.0*res.prefilled_tokens/res.prefill_ms:0.,
                res.decode_ms>0?1000.0*res.generated_tokens/res.decode_ms:0.);
            std::fflush(stdout);
        }
    }

    json::Value serialize_monitor_record(const MonitorRecord& r, bool full_detail) const {
        json::Value item = json::Value::object();
        item.set("id", r.id);
        item.set("model", r.model);
        item.set("path", r.path);
        item.set("method", r.method);
        item.set("stream", r.stream);
        item.set("state", r.state);
        item.set("started_at", r.started_at);
        if (r.has_finished) item.set("finished_at", r.finished_at);
        else item.set("finished_at", nullptr);
        if (r.has_first_token) item.set("first_token_s", std::round(r.first_token_s * 10000.0) / 10000.0);
        else item.set("first_token_s", nullptr);
        if (!r.finish_reason.empty()) item.set("finish_reason", r.finish_reason);
        else item.set("finish_reason", nullptr);
        item.set("reasoning_effort", r.reasoning_effort);
        item.set("reasoning_chars", static_cast<int64_t>(r.reasoning_text.size()));
        item.set("output_chars", static_cast<int64_t>(r.output_text.size()));
        item.set("tool_call_count", static_cast<int64_t>(r.tool_calls.size()));

        json::Value u = json::Value::object();
        u.set("prompt_tokens", static_cast<int64_t>(r.prompt_tokens));
        u.set("completion_tokens", static_cast<int64_t>(r.completion_tokens));
        u.set("total_tokens", static_cast<int64_t>(r.prompt_tokens + r.completion_tokens));
        u.set("cached_tokens", static_cast<int64_t>(r.cached_tokens));
        u.set("input_tokens", r.prompt_tokens);
        u.set("output_tokens", r.completion_tokens);
        auto input_details = json::Value::object();
        input_details.set("cached_tokens", r.cached_tokens);
        u.set("input_tokens_details", std::move(input_details));
        auto output_details = json::Value::object();
        output_details.set("reasoning_tokens", r.reasoning_tokens);
        u.set("output_tokens_details", std::move(output_details));
        item.set("usage", std::move(u));

        item.set("timings", r.timings);

        if (full_detail) {
            if (r.live) item.set("request_preview",r.live->preview);
            item.set("reasoning", r.reasoning_text);
            item.set("output", r.output_text);
            json::Value tcs = json::Value::array();
            for (const auto& tc : r.tool_calls) {
                json::Value t = json::Value::object();
                t.set("id", tc.id);
                t.set("name", tc.name);
                t.set("arguments", tc.arguments_json);
                tcs.push_back(std::move(t));
            }
            item.set("tool_calls", std::move(tcs));
        }
        return item;
    }

    // Read a single HTTP/1.1 request (headers + Content-Length or chunked body)
    bool read_http_request(const std::shared_ptr<ConnState>& cs, HttpRequest& out, int& err_status) {
        err_status = 0;
        const int timeout_ms = cfg.socket_io_timeout_ms;

        auto recv_more = [&](int wait_ms) -> bool {
            struct pollfd pfd{};
            pfd.fd = cs->fd;
            pfd.events = POLLIN;
            int pr;
            do {
                pr = ::poll(&pfd, 1, wait_ms);
            } while (pr < 0 && errno == EINTR && !stopping.load());
            if (pr <= 0 || stopping.load()) return false;

            char tmp[131072];
            bool got_any = false;
            while (true) {
                ssize_t n = ::recv(cs->fd, tmp, sizeof(tmp), 0);
                if (n > 0) {
                    cs->buf.append(tmp, static_cast<size_t>(n));
                    got_any = true;
                    if (static_cast<size_t>(n) < sizeof(tmp)) return true;
                    // Drain any additional bytes already buffered in the non-blocking socket without re-polling!
                    struct pollfd quick{};
                    quick.fd = cs->fd;
                    quick.events = POLLIN;
                    if (::poll(&quick, 1, 0) <= 0 || !(quick.revents & POLLIN)) return true;
                    continue;
                }
                if (n == 0) return got_any;
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) return got_any;
                return got_any;
            }
        };

        // 1. Read until end of HTTP headers (\r\n\r\n or \n\n)
        size_t hdr_end = std::string::npos;
        size_t delim_len = 4;
        while (!stopping.load()) {
            hdr_end = cs->buf.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                delim_len = 4;
                break;
            }
            hdr_end = cs->buf.find("\n\n");
            if (hdr_end != std::string::npos) {
                delim_len = 2;
                break;
            }
            if (cs->buf.size() > 65536) {
                err_status = 413;
                return false;
            }
            if (!recv_more(15000)) return false;
        }
        if (hdr_end == std::string::npos) return false;

        // 2. Parse request line + headers
        std::string_view head_view(cs->buf.data(), hdr_end);
        size_t line_end = head_view.find('\n');
        std::string_view req_line = trim_ascii(line_end == std::string_view::npos
                                                   ? head_view
                                                   : head_view.substr(0, line_end));
        size_t sp1 = req_line.find(' ');
        size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
        if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
            err_status = 400;
            return false;
        }

        out = HttpRequest{};
        out.method = std::string(req_line.substr(0, sp1));
        out.raw_target = std::string(trim_ascii(req_line.substr(sp1 + 1, sp2 - sp1 - 1)));
        out.version = std::string(trim_ascii(req_line.substr(sp2 + 1)));

        size_t qpos = out.raw_target.find('?');
        if (qpos == std::string::npos) {
            out.path = out.raw_target;
        } else {
            out.path = out.raw_target.substr(0, qpos);
            out.query = out.raw_target.substr(qpos + 1);
        }
        if (out.path.size() > 1 && out.path.back() == '/') {
            out.path.pop_back();
        }

        size_t pos = (line_end == std::string_view::npos) ? head_view.size() : (line_end + 1);
        while (pos < head_view.size()) {
            size_t next_nl = head_view.find('\n', pos);
            std::string_view hline = trim_ascii(next_nl == std::string_view::npos
                                                    ? head_view.substr(pos)
                                                    : head_view.substr(pos, next_nl - pos));
            pos = (next_nl == std::string_view::npos) ? head_view.size() : (next_nl + 1);
            if (hline.empty()) continue;
            size_t colon = hline.find(':');
            if (colon == std::string_view::npos) continue;
            std::string k = to_lower_ascii(trim_ascii(hline.substr(0, colon)));
            std::string v = std::string(trim_ascii(hline.substr(colon + 1)));
            out.headers.emplace_back(std::move(k), std::move(v));
        }

        // Honor `Expect: 100-continue` immediately so large 16K-100K prompts never stall 1000ms
        std::string_view expect = out.header("expect");
        if (!expect.empty() && iequals_ascii(expect, "100-continue")) {
            if (!send_str(cs->fd, "HTTP/1.1 100 Continue\r\n\r\n", timeout_ms)) return false;
        }

        const size_t body_start = hdr_end + delim_len;
        std::string_view te = out.header("transfer-encoding");
        const bool is_chunked = icontains_token(te, "chunked");

        if (is_chunked) {
            cs->buf.erase(0, body_start);
            std::string decoded;
            while (!stopping.load()) {
                size_t crlf = cs->buf.find("\r\n");
                if (crlf == std::string::npos) {
                    if (!recv_more(timeout_ms)) return false;
                    continue;
                }
                std::string size_str = std::string(trim_ascii(std::string_view(cs->buf.data(), crlf)));
                size_t semi = size_str.find(';');
                if (semi != std::string::npos) size_str.resize(semi);
                char* endp = nullptr;
                unsigned long long chunk_len = std::strtoull(size_str.c_str(), &endp, 16);
                if (endp == size_str.c_str()) {
                    err_status = 400;
                    return false;
                }
                if (chunk_len > cfg.max_body_bytes - decoded.size()) {
                    err_status = 413;
                    return false;
                }
                const size_t needed = crlf + 2 + static_cast<size_t>(chunk_len) + 2;
                while (cs->buf.size() < needed) {
                    if (!recv_more(timeout_ms)) return false;
                }
                if (chunk_len > 0) {
                    decoded.append(cs->buf.data() + crlf + 2, static_cast<size_t>(chunk_len));
                }
                cs->buf.erase(0, needed);
                if (chunk_len == 0) break;
            }
            out.body = std::move(decoded);
            return true;
        }

        // Content-Length body
        size_t content_len = 0;
        std::string_view cl_sv = out.header("content-length");
        if (!cl_sv.empty()) {
            char* endp = nullptr;
            std::string cl_s(cl_sv);
            unsigned long long parsed = std::strtoull(cl_s.c_str(), &endp, 10);
            if (endp == cl_s.c_str() || *endp != '\0') {
                err_status = 400;
                return false;
            }
            if (parsed > cfg.max_body_bytes) {
                err_status = 413;
                return false;
            }
            content_len = static_cast<size_t>(parsed);
        }

        const size_t total_needed = body_start + content_len;
        if (total_needed > cs->buf.capacity()) {
            cs->buf.reserve(total_needed);
        }
        while (cs->buf.size() < total_needed) {
            if (!recv_more(timeout_ms)) return false;
        }
        if (content_len > 0 && cs->buf.size() == total_needed) {
            cs->buf.erase(0, body_start);
            out.body = std::move(cs->buf);
            cs->buf.clear();
        } else {
            if (content_len > 0) {
                out.body.assign(cs->buf.data() + body_start, content_len);
            }
            cs->buf.erase(0, total_needed);
        }
        return true;
    }

    bool check_auth(const HttpRequest& req) const {
        if (cfg.api_key.empty()) return true;
        std::string_view auth = req.header("authorization");
        if (auth.size() > 7 && iequals_ascii(auth.substr(0, 7), "Bearer ")) {
            if (trim_ascii(auth.substr(7)) == cfg.api_key) return true;
        }
        if (req.header("x-api-key") == cfg.api_key) return true;
        return false;
    }

    EngineStats current_engine_stats(bool* loading_snapshot=nullptr, bool* paused_snapshot=nullptr,
                                     bool* asleep_snapshot=nullptr,int* reserve_snapshot=nullptr) const {
        std::lock_guard lock(gate);
        if(loading_snapshot) *loading_snapshot=changing.load();
        if(paused_snapshot) *paused_snapshot=paused.load();
        if(asleep_snapshot) *asleep_snapshot=sleeping;
        if(reserve_snapshot) *reserve_snapshot=reserve_mib;
        EngineStats st{};
        const bool ready=!starting && !unloaded && !changing;
        if (ready && backend.stats) st=backend.stats();
        else st.loaded=ready;
        if (!ready || !backend.stats || cfg.engine_provider=="mock") {
            st.max_context = backend.max_context;
            st.max_running = backend.max_running;
        }
        st.model_alias=profile().model_alias;
        if(st.loaded && tokenizer) st.vocab_size=tokenizer->vocab_size();
        return st;
    }

    void handle_health(int fd, bool keep_alive) {
        if (starting.load(std::memory_order_acquire)) {
            auto info=api::object({{"status","loading"},{"loaded",false},{"loading",true},
                                   {"service","superfast"},{"model",cfg.model_alias}});
            return send_json(fd,cfg.health_loading,info,keep_alive,cfg.socket_io_timeout_ms);
        }
        bool loading=false, held=false, asleep=false;
        EngineStats st = current_engine_stats(&loading,&held,&asleep);
        json::Value obj = json::Value::object();
        obj.set("status", loading?"loading":(held?"paused":(st.loaded?"ok":(asleep?"asleep":"unloaded"))));
        obj.set("paused",held);
        obj.set("is_sleeping",asleep);
        obj.set("loading",loading);
        obj.set("service", "superfast");
        obj.set("loaded", st.loaded);
        obj.set("model", st.model_alias);
        obj.set("architecture", st.architecture);
        obj.set("vocab_size", static_cast<int64_t>(st.vocab_size));
        obj.set("max_context", static_cast<int64_t>(st.max_context));
        obj.set("kv_capacity_tokens", st.kv_capacity_tokens);
        obj.set("kv_pages_total", static_cast<int64_t>(st.kv_pages_total));
        obj.set("max_running", static_cast<int64_t>(st.max_running));
        obj.set("in_flight", static_cast<int64_t>(in_flight.load(std::memory_order_relaxed)));
        send_json(fd, loading || (!st.loaded && !held) ? cfg.health_loading : 200, obj, keep_alive, cfg.socket_io_timeout_ms);
    }

    json::Value root_status() {
        bool loading=false, held=false, asleep=false;
        int reserve=0;
        EngineStats st = current_engine_stats(&loading,&held,&asleep,&reserve);
        const double uptime_s = static_cast<double>(steady_ms() - start_steady_ms) / 1000.0;

        double cur_live = 0.0, cur_peak = 0.0;
        {
            std::lock_guard<std::mutex> lk(hist_mu);
            cur_live = std::max(live_tok_s, st.live_decode_tok_s);
            cur_peak = std::max(peak_tok_s, st.peak_decode_tok_s);
        }

        json::Value mem = json::Value::object();
        mem.set("model_mapped_gib", std::round(st.model_mapped_gib * 100.0) / 100.0);
        mem.set("gpu_workspace_gib", std::round(st.gpu_workspace_gib * 100.0) / 100.0);
        mem.set("kv_pool_gib", std::round(st.kv_pool_gib * 100.0) / 100.0);
        mem.set("process_rss_gib", std::round(read_process_rss_gib() * 100.0) / 100.0);

        json::Value kv = json::Value::object();
        kv.set("capacity_tokens", static_cast<int64_t>(st.kv_capacity_tokens));
        kv.set("used_tokens", static_cast<int64_t>(st.kv_used_tokens));
        kv.set("pages_total", static_cast<int64_t>(st.kv_pages_total));
        kv.set("pages_used", static_cast<int64_t>(st.kv_pages_used));
        kv.set("prefix_cache_blocks", static_cast<int64_t>(st.prefix_cache_blocks));
        kv.set("prefix_cache_hits_tokens", static_cast<uint64_t>(st.prefix_cache_hits_tokens));

        const double acc_rate = (st.total_draft_offered > 0)
                                    ? static_cast<double>(st.total_draft_accepted) / static_cast<double>(st.total_draft_offered)
                                    : 0.0;
        json::Value spec = json::Value::object();
        spec.set("captured_target_graphs", static_cast<int64_t>(st.captured_target_graphs));
        spec.set("captured_dflash2_graphs", static_cast<int64_t>(st.captured_dflash2_graphs));
        spec.set("mean_accepted_len", std::round(st.mean_accepted_len * 1000.0) / 1000.0);
        spec.set("acceptance_rate", std::round(acc_rate * 10000.0) / 10000.0);
        spec.set("total_draft_offered", static_cast<uint64_t>(st.total_draft_offered));
        spec.set("total_draft_accepted", static_cast<uint64_t>(st.total_draft_accepted));

        json::Value tp = json::Value::object();
        tp.set("live_decode_tok_s", std::round(cur_live * 100.0) / 100.0);
        tp.set("peak_decode_tok_s", std::round(cur_peak * 100.0) / 100.0);
        tp.set("last_prefill_tok_s", std::round(st.last_prefill_tok_s * 100.0) / 100.0);

        json::Value root = json::Value::object();
        root.set("server", "superfast-blackwell");
        root.set("loaded", st.loaded);
        root.set("model", st.model_alias);
        root.set("architecture", st.architecture);
        root.set("vocab_size", static_cast<int64_t>(st.vocab_size));
        root.set("max_context", static_cast<int64_t>(st.max_context));
        root.set("max_running", static_cast<int64_t>(st.max_running));
        root.set("load_time_ms", std::round(st.load_time_ms * 100.0) / 100.0);
        root.set("uptime_s", std::round(uptime_s * 100.0) / 100.0);
        root.set("in_flight_requests", static_cast<int64_t>(in_flight.load(std::memory_order_relaxed)));
        root.set("active_decode_slots", static_cast<int64_t>(st.active_decode_slots));
        root.set("memory", std::move(mem));
        root.set("kv_cache", std::move(kv));
        root.set("speculative", std::move(spec));
        root.set("throughput", std::move(tp));
        auto lifetime=telemetry.totals();
        lifetime.set("decode_steps",st.total_decode_steps);
        lifetime.set("generated_tokens",lifetime.get("written"));
        root.set("totals",lifetime);
        root.set("busy",in_flight.load()>0);
        root.set("paused",held);
        root.set("loading",loading);
        root.set("status",loading?"loading":(held?"paused":(st.loaded?"ok":(asleep?"asleep":"unloaded"))));
        auto models=J::array();
        for(size_t i=0;i<model_count();++i) {
            const auto& alias=policy(i).model_alias;
            models.push_back(api::object({{"id",alias},{"loaded",st.loaded && st.model_alias==alias}}));
        }
        root.set("models",std::move(models));
        root.set("runtime",provider_info());
        root.set("is_sleeping",asleep);
        root.set("vram_reserve_mib",reserve);
        return root;
    }

    void handle_metrics(int fd, bool keep_alive) {
        EngineStats st = current_engine_stats();
        json::Value tok_arr = json::Value::array();
        double cur_live = 0.0, cur_peak = 0.0;
        {
            std::lock_guard<std::mutex> lk(hist_mu);
            cur_live = std::max(live_tok_s, st.live_decode_tok_s);
            cur_peak = std::max(peak_tok_s, st.peak_decode_tok_s);
            if (!st.history_tok_s.empty()) {
                for (double v : st.history_tok_s) tok_arr.push_back(std::round(v * 10.0) / 10.0);
            } else {
                for (double v : history_tok_s) tok_arr.push_back(std::round(v * 10.0) / 10.0);
            }
        }
        if (tok_arr.empty()) tok_arr.push_back(0.0);

        int64_t mem_used_mib = 0, mem_total_mib = 0;
        read_system_mem_mib(mem_used_mib, mem_total_mib);
        const int temp_c = read_soc_temp_c();
        const int act = in_flight.load(std::memory_order_relaxed);

        json::Value gpu0 = json::Value::object();
        gpu0.set("index", 0);
        gpu0.set("name", "NVIDIA GB10 / RTX Spark N1X");
        gpu0.set("util", nullptr); // No utilization sensor in the driver-only build.
        gpu0.set("temp", static_cast<int64_t>(temp_c));
        gpu0.set("power", nullptr);
        gpu0.set("mem_used_mib", mem_used_mib);
        gpu0.set("mem_total_mib", mem_total_mib);

        json::Value gpus = json::Value::array();
        gpus.push_back(std::move(gpu0));
        json::Value hw = json::Value::object();
        hw.set("gpus", std::move(gpus));

        json::Value hist = json::Value::object();
        hist.set("tok_s", std::move(tok_arr));

        json::Value live = json::Value::object();
        live.set("in_flight", static_cast<int64_t>(act));
        live.set("state", changing?"loading":(unloaded?"unloaded":(paused?"paused":(st.active_decode_slots?"generating":act?"reading":"idle"))));
        int queued=std::max(0,act-st.max_running);
        if(cfg.max_queue>0 || cfg.queue_timeout>0 || model_count()>1 || cfg.lazy) {
            std::lock_guard lock(gate);
            queued+=int(waiting.size()+transfers.size());
        }
        live.set("queued",queued);
        live.set("slots",api::object({{"total",st.max_running},{"active",st.active_decode_slots},{"queue_depth",queued}}));
        live.set("kv",api::object({{"used_tokens",st.kv_used_tokens},{"capacity_tokens",st.kv_capacity_tokens}}));
        live.set("tok_s", std::round(cur_live * 100.0) / 100.0);
        live.set("peak_tok_s", std::round(cur_peak * 100.0) / 100.0);

        json::Value eng = json::Value::object();
        eng.set("model", st.model_alias);
        eng.set("loaded", st.loaded);
        eng.set("max_context", static_cast<int64_t>(st.max_context));
        eng.set("kv_capacity_tokens", st.kv_capacity_tokens);
        eng.set("kv_pages_total", static_cast<int64_t>(st.kv_pages_total));
        eng.set("max_running", static_cast<int64_t>(st.max_running));
        eng.set("mean_accepted_len", std::round(st.mean_accepted_len * 1000.0) / 1000.0);

        json::Value root = json::Value::object();
        root.set("kv_capacity_tokens", st.kv_capacity_tokens);
        root.set("kv_pages_total", static_cast<int64_t>(st.kv_pages_total));
        root.set("history", std::move(hist));
        root.set("hardware", std::move(hw));
        root.set("live", std::move(live));
        root.set("engine", std::move(eng));
        root.set("totals",telemetry.totals());
        root.set("peaks",telemetry.peaks(st,act));
        root.set("draft_tokens",st.total_draft_offered);
        root.set("draft_tokens_accepted",st.total_draft_accepted);
        root.set("kv_used_tokens",st.kv_used_tokens);

        send_json(fd, 200, root, keep_alive, cfg.socket_io_timeout_ms);
    }

    void handle_monitor(int fd, const HttpRequest& req, bool keep_alive) {
        if (req.method == "POST" && req.path == "/api/monitor/clear") {
            {
                std::lock_guard<std::mutex> lk(mon_mu);
                monitor_ring.clear();
            }
            json::Value ok = json::Value::object();
            ok.set("ok", true);
            send_json(fd, 200, ok, keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        std::string wanted_id = query_param(req.query, "id");
        if (!wanted_id.empty()) {
            json::Value found;
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(mon_mu);
                for (const auto& rec : monitor_ring) {
                    if (rec->id == wanted_id) {
                        found = serialize_monitor_record(*rec, /*full_detail=*/true);
                        ok = true;
                        break;
                    }
                }
            }
            if (!ok) {
                send_openai_error(fd, 404, "Monitor request id not found", "not_found_error", keep_alive, cfg.socket_io_timeout_ms);
                return;
            }
            send_json(fd, 200, found, keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        json::Value arr = json::Value::array();
        {
            std::lock_guard<std::mutex> lk(mon_mu);
            for (const auto& rec : monitor_ring) {
                arr.push_back(serialize_monitor_record(*rec, /*full_detail=*/false));
            }
        }
        json::Value root = json::Value::object();
        root.set("in_flight", static_cast<int64_t>(in_flight.load(std::memory_order_relaxed)));
        root.set("capacity", static_cast<int64_t>(kMonitorCapacity));
        root.set("requests", std::move(arr));
        send_json(fd, 200, root, keep_alive, cfg.socket_io_timeout_ms);
    }

    void handle_models(int fd, const HttpRequest& req, bool keep_alive) {
        EngineStats st = current_engine_stats();
        auto make_model_card = [&](size_t index) {
            const auto& id=policy(index).model_alias;
            const auto ctx=cfg.models.empty()?st.max_context:cfg.models[index].engine.max_context;
            json::Value caps = json::Value::object();
            caps.set("reasoning", true);
            caps.set("tools", true);
            caps.set("streaming", true);
            caps.set("prefix_caching", true);

            json::Value m = json::Value::object();
            m.set("id", id);
            m.set("name", id);
            m.set("object", "model");
            m.set("created", start_epoch_s);
            m.set("owned_by", "superfast-blackwell");
            m.set("root", id);
            m.set("parent", nullptr);
            m.set("loaded",st.loaded && st.model_alias==id);
            m.set("context_window", static_cast<int64_t>(ctx));
            m.set("max_model_len", static_cast<int64_t>(ctx));
            m.set("capabilities", std::move(caps));
            m.set("reasoning",api::object({{"supported_efforts",api::list({"none","low","medium","high","xhigh"})}}));
            return m;
        };

        if (req.path.rfind("/v1/models/", 0) == 0 && req.path.size() > 11) {
            std::string req_id = url_decode(std::string_view(req.path).substr(11));
            auto index=index_of(req_id);
            if(index==model_count())
                return send_openai_error(fd,404,"Model not found","not_found_error",keep_alive,cfg.socket_io_timeout_ms);
            send_json(fd, 200, make_model_card(index), keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        json::Value data = json::Value::array();
        for(size_t i=0;i<model_count();++i) data.push_back(make_model_card(i));

        json::Value root = json::Value::object();
        root.set("object", "list");
        root.set("data", data);
        root.set("models", std::move(data));
        send_json(fd, 200, root, keep_alive, cfg.socket_io_timeout_ms);
    }

    void handle_tokenize(int fd, const HttpRequest& req, bool keep_alive) {
        if (!tokenizer || !tokenizer->loaded()) {
            send_openai_error(fd, 503, "Tokenizer not loaded", "server_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        json::Value body;
        std::string perr;
        if (!json::parse(req.body, body, &perr) || !body.is_object()) {
            send_openai_error(fd, 400, "Invalid JSON body: " + perr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        std::string content = body.get("content").is_string()
                                  ? body.get("content").as_string()
                                  : (req.path=="/api/extra/tokencount"?body.get("prompt").as_string():body.get("text").as_string());
        bool add_special = body.get("add_special").as_bool(body.get("parse_special").as_bool(false));
        std::vector<int32_t> ids;
        std::string terr;
        if (!tokenizer->encode(content, add_special, ids, terr)) {
            send_openai_error(fd, 400, terr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        json::Value arr = json::Value::array();
        arr.as_array_mut().reserve(ids.size());
        for (int32_t id : ids) arr.push_back(static_cast<int64_t>(id));
        json::Value res = json::Value::object();
        res.set("tokens", std::move(arr));
        res.set("count", static_cast<int64_t>(ids.size()));
        if(req.path=="/api/extra/tokencount") {
            res.set("value",uint64_t(ids.size()));
            res.set("ids",res.get("tokens"));
        }
        send_json(fd, 200, res, keep_alive, cfg.socket_io_timeout_ms);
    }

    void handle_detokenize(int fd, const HttpRequest& req, bool keep_alive) {
        if (!tokenizer || !tokenizer->loaded()) {
            send_openai_error(fd, 503, "Tokenizer not loaded", "server_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        json::Value body;
        std::string perr;
        if (!json::parse(req.body, body, &perr) || !body.is_object() || !body.get("tokens").is_array()) {
            send_openai_error(fd, 400, "Expected JSON object with 'tokens' array", "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        std::vector<int32_t> ids;
        const auto& tarr = body.get("tokens").as_array();
        ids.reserve(tarr.size());
        for (const auto& v : tarr) ids.push_back(static_cast<int32_t>(v.as_int(0)));
        bool skip_special = body.get("skip_special").as_bool(false);
        json::Value res = json::Value::object();
        res.set("content", tokenizer->decode(ids, skip_special));
        send_json(fd, 200, res, keep_alive, cfg.socket_io_timeout_ms);
    }

    void handle_apply_template(int fd, const HttpRequest& req, bool keep_alive) {
        if (!tokenizer || !tokenizer->loaded()) {
            send_openai_error(fd, 503, "Tokenizer not loaded", "server_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        FormattedPrompt fp;
        std::string ferr;
        if (!Qwen4ChatFormatter::format_request_json(req.body, /*add_generation_prompt=*/true, fp, ferr)) {
            send_openai_error(fd, 400, ferr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        std::vector<int32_t> ids;
        if (!Qwen4ChatFormatter::encode_formatted(*tokenizer, fp, ids, ferr)) {
            send_openai_error(fd, 400, ferr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        json::Value arr = json::Value::array();
        arr.as_array_mut().reserve(ids.size());
        for (int32_t id : ids) arr.push_back(static_cast<int64_t>(id));

        json::Value res = json::Value::object();
        res.set("prompt", fp.text);
        res.set("tokens", std::move(arr));
        res.set("count", static_cast<int64_t>(ids.size()));
        if(req.path=="/api/extra/tokencount") {
            res.set("value",uint64_t(ids.size()));
            res.set("ids",res.get("tokens"));
        }
        res.set("effective_effort", fp.effective_effort);
        res.set("thinking_enabled", fp.thinking_enabled);
        send_json(fd, 200, res, keep_alive, cfg.socket_io_timeout_ms);
    }

    bool resolve_max_new_tokens(const json::Value& req,
                                int32_t prompt_tokens,
                                int32_t& out_max_new,
                                std::string& err_msg) const {
        const int32_t max_ctx = std::max<int32_t>(1024, current_engine_stats().max_context);
        if (prompt_tokens >= max_ctx) {
            err_msg = "Prompt length (" + std::to_string(prompt_tokens) +
                      " tokens) exceeds model max_context (" + std::to_string(max_ctx) + ")";
            return false;
        }
        int64_t requested = profile().default_max_tokens;
        if (const json::Value* v = req.find("max_completion_tokens"); v && v->is_number()) {
            requested = v->as_int(requested);
        } else if (const json::Value* v2 = req.find("max_output_tokens"); v2 && v2->is_number()) {
            requested = v2->as_int(requested);
        } else if (const json::Value* v3 = req.find("max_tokens"); v3 && v3->is_number()) {
            requested = v3->as_int(requested);
        }
        if (requested <= 0) requested = 1;

        const int32_t avail = max_ctx - prompt_tokens;
        if (requested > avail) {
            if (profile().fit_max_tokens) {
                requested = avail;
            } else {
                err_msg = "prompt_tokens (" + std::to_string(prompt_tokens) + ") + max_tokens (" +
                          std::to_string(requested) + ") exceeds max_context (" + std::to_string(max_ctx) + ")";
                return false;
            }
        }
        out_max_new = static_cast<int32_t>(requested);
        return true;
    }

    // Shared prompt, inference and parser for Chat Completions and Messages.
    GenerateResult run_generation(GenerateRequest& request) {
        if(tls_live) {
            if(tls_live->pinned) request.session_id=tls_live->session;
            request.on_prefill=[live=tls_live](int slot,int done){
                live->slot=slot;
                live->prefilled=done;
                live->heartbeat=steady_ms();
            };
        }
        if(tls_live && tls_live->phase!=Live::Raw) {
            tls_live->phase=request.thinking?Live::Prompt:Live::Answering;
            if(request.thinking) request.answer_now=tls_live->signal;
        }
        if (tls_live && request.stream_cb) {
            auto cb=std::move(request.stream_cb);
            request.stream_cb=[live=tls_live,cb=std::move(cb),prompt=int(request.prompt_tokens.size())](const TokenEvent& token) {
                if(live->stalled) return false;
                live->heartbeat=steady_ms();
                if(token.is_first_token) live->prefilled=prompt;
                ++live->tokens;
                return cb(token);
            };
        }
        auto result=backend.generate(request);
        if(cfg.debug) debug("model="+profile().model_alias+" prompt_tokens="+std::to_string(result.prompt_tokens)
                            +" generated="+std::to_string(result.generated_tokens)+" ms="+std::to_string(result.total_ms)
                            +" finish="+result.finish_reason);
        if(tls_live) {
            tls_live->slot=-1;
            tls_live->heartbeat=0;
            if(tls_live->stalled) {
                result.ok=false;
                result.finish_reason="error";
                result.error_message="No generation progress within the configured stall limit";
            }
        }
        return result;
    }

    void handle_chat_completions(const std::shared_ptr<ConnState>& cs,
                                 const HttpRequest& http_req,
                                 bool& keep_alive) {
        const int fd = cs->fd;
        const bool count = http_req.path == "/v1/messages/count_tokens";
        const bool anthropic = count || http_req.path == "/v1/messages";
        auto fail = [&](int status, std::string_view message) {
            if (anthropic) {
                const char* kind = status == 400 ? "invalid_request_error" : "api_error";
                send_json(fd, status, anthropic_error(message, kind), keep_alive, cfg.socket_io_timeout_ms);
            } else {
                send_openai_error(fd, status, message, status == 400 ? "invalid_request_error" : "server_error",
                                  keep_alive, cfg.socket_io_timeout_ms);
            }
        };
        if (!tokenizer || !tokenizer->loaded() || (!count && !backend.generate)) {
            fail(503, "Engine or tokenizer not loaded");
            return;
        }

        struct PreparingGuard {
            const std::function<void(int)>* fn = nullptr;
            bool active = false;
            ~PreparingGuard() {
                if (active && fn && *fn) (*fn)(-1);
            }
        } prep_guard{&backend.note_preparing, !count && static_cast<bool>(backend.note_preparing)};
        if (prep_guard.active) backend.note_preparing(1);

        json::Value req_storage;
        FormattedPrompt fmt_storage;
        std::vector<int32_t> prompt_ids;
        int32_t cached_doc_end = -2;
        std::vector<int32_t> cached_pred_tokens;
        bool has_cached_aux = false;
        bool omit_thinking = false;
        std::shared_ptr<const PreparedChatBody> hit_prepared;

        if (media.empty() && http_req.body.size() >= 4096 && http_req.body.size() <= (4u << 20)) {
            std::lock_guard lock(encoding_mu);
            for (auto it = prepared_bodies.begin(); it != prepared_bodies.end(); ++it) {
                const auto& entry = *it;
                if (entry->anthropic == anthropic &&
                    entry->default_effort == profile().default_reasoning_effort &&
                    entry->raw_body.size() == http_req.body.size() &&
                    entry->raw_body == http_req.body) {
                    hit_prepared = entry;
                    prompt_ids = entry->prompt_ids;
                    cached_doc_end = entry->doc_end;
                    cached_pred_tokens = entry->pred_tokens;
                    has_cached_aux = true;
                    omit_thinking = entry->omit_thinking;
                    prepared_bodies.splice(prepared_bodies.begin(), prepared_bodies, it);
                    break;
                }
            }
        }

        if (!hit_prepared) {
            std::string perr;
            if (!json::parse(http_req.body, req_storage, &perr) || !req_storage.is_object()) {
                fail(400, "Invalid JSON body: " + perr);
                return;
            }
            omit_thinking = anthropic && req_storage.get("thinking").get("display").as_string() == "omitted";
            if (anthropic) {
                json::Value chat;
                if (!Qwen4ChatFormatter::anthropic_to_chat(req_storage, chat, perr)) {
                    fail(400, perr);
                    return;
                }
                for (auto key : {"grammar","grammar_schema","output_format","output_config","logit_bias","thinking_temperature",
                                 "dry_multiplier","dry_base","dry_allowed_length","dry_penalty_last_n","dry_sequence_breakers",
                                 "tfs","typical","top_a","xtc_threshold","xtc_probability","dynatemp_min","dynatemp_max",
                                 "dynatemp_range","dynatemp_exponent","smoothing_factor","smoothing_curve",
                                 "reasoning_budget_tokens","thinking_loop_tokens","thinking_max_codeblocks","answer_room",
                                 "reasoning_wrap_up","force_call_on_reopen"})
                    if (auto* value=req_storage.find(key)) chat.set(key,*value);
                req_storage = std::move(chat);
            }

            const bool hinted=sampling::hint(req_storage,req_storage);
            std::string format_source = (anthropic || hinted) ? req_storage.dump(true) : http_req.body;
            if (!profile().default_reasoning_effort.empty() &&
                !req_storage.contains("reasoning_effort") &&
                !req_storage.contains("enable_thinking") &&
                !req_storage.contains("thinking") &&
                !(req_storage.contains("chat_template_kwargs") && req_storage.get("chat_template_kwargs").contains("enable_thinking"))) {
                json::Value patched = req_storage;
                patched.set("reasoning_effort", profile().default_reasoning_effort);
                format_source = patched.dump(true);
            }

            const bool add_gen_prompt = req_storage.get("add_generation_prompt").as_bool(true);
            std::string ferr;
            if (!Qwen4ChatFormatter::format_request_json(format_source, add_gen_prompt, fmt_storage, ferr)) {
                fail(400, ferr);
                return;
            }

            if (!encode_chat(fmt_storage, prompt_ids, ferr) || prompt_ids.empty()) {
                fail(400, ferr.empty() ? "Encoded prompt is empty" : ferr);
                return;
            }

            if (!count) {
                cached_doc_end = document_boundary(*tokenizer, prompt_ids);
                cached_pred_tokens = edit_prediction(*tokenizer, fmt_storage.text);
                has_cached_aux = true;
            }

            if (media.empty() && !count && http_req.body.size() >= 4096 && http_req.body.size() <= (4u << 20) &&
                prompt_ids.size() <= 1048576) {
                auto entry = std::make_shared<PreparedChatBody>(PreparedChatBody{
                    anthropic, profile().default_reasoning_effort, http_req.body,
                    std::move(req_storage), std::move(fmt_storage), prompt_ids,
                    cached_doc_end, cached_pred_tokens, omit_thinking});
                hit_prepared = entry;
                std::lock_guard lock(encoding_mu);
                if (prepared_bodies.size() >= 4) prepared_bodies.pop_back();
                prepared_bodies.push_front(std::move(entry));
            }
        }

        const json::Value& req = hit_prepared ? hit_prepared->req : req_storage;
        const FormattedPrompt& formatted = hit_prepared ? hit_prepared->formatted : fmt_storage;

        if (count) {
            auto result = json::Value::object();
            result.set("input_tokens", static_cast<int64_t>(prompt_ids.size()));
            send_json(fd, 200, result, keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        int32_t max_new_tokens = 0;
        std::string merr;
        if (!resolve_max_new_tokens(req, static_cast<int32_t>(prompt_ids.size()), max_new_tokens, merr)) {
            if (anthropic) {
                auto ctx=current_engine_stats().max_context;
                if (int(prompt_ids.size())>=ctx)
                    merr="prompt is too long: "+std::to_string(prompt_ids.size())+" tokens > "+std::to_string(ctx-1)+" maximum; "+merr;
                else merr="input length and `max_tokens` exceed context limit: "+merr;
            }
            fail(400, merr);
            return;
        }

        const bool stream = req.get("stream").as_bool(false);
        const bool include_usage = req.get("stream_options").is_object() &&
                                   req.get("stream_options").get("include_usage").as_bool(false);
        const bool ignore_eos = req.get("ignore_eos").as_bool(false);
        const auto options=sampling::options(req,profile().default_sampling_json);
        auto sampling=parse_sampling_params(options,true);
        sf::sampling::Guard guard_thought;
        if (!sf::sampling::configure(sampling,guard_thought,options,&formatted,*tokenizer,max_new_tokens,merr)) {
            fail(400, merr);
            return;
        }
        const bool want_logprobs = sampling.logprobs >= 0;
        std::vector<std::string> stop_strings = parse_stop_strings(req);

        // Thinking budget computation (only applies when thinking is open!)
        int32_t thinking_budget = 0;
        if (formatted.thinking_enabled) {
            bool has_exp_budget = false;
            int32_t exp_budget = -1;
            if (const json::Value* tb = req.find("thinking_budget"); tb && tb->is_number()) {
                has_exp_budget = true;
                exp_budget = static_cast<int32_t>(tb->as_int(-1));
            } else if (const json::Value* th = req.find("thinking"); th && th->is_object()) {
                if (const json::Value* bt = th->find("budget_tokens"); bt && bt->is_number()) {
                    has_exp_budget = true;
                    exp_budget = static_cast<int32_t>(bt->as_int(-1));
                }
            }
            // Explicit guards close thoughts in-place. Preserve legacy two-pass requests.
            if (!options.contains("reasoning_budget_tokens") &&
                (!options.contains("answer_room") || options.get("answer_room").as_string()=="auto"))
                thinking_budget = Qwen4ChatFormatter::compute_thinking_budget(max_new_tokens, exp_budget, has_exp_budget);
        }

        const std::string model_name = req.get("model").is_string() && !req.get("model").as_string().empty()
                                           ? req.get("model").as_string()
                                           : profile().model_alias;
        auto mon = begin_monitor(http_req.path, stream, formatted.effective_effort,
                                 static_cast<int32_t>(prompt_ids.size()));
        const std::string cmpl_id = "chatcmpl-" + mon->id;
        const int64_t created_ts = wall_epoch_int();
        const auto t_req_start = Clock::now();

        in_flight.fetch_add(1, std::memory_order_relaxed);
        struct InFlightGuard {
            std::atomic<int32_t>& ctr;
            ~InFlightGuard() { ctr.fetch_sub(1, std::memory_order_relaxed); }
        } guard{in_flight};

        Qwen4StreamParser parser(formatted.thinking_enabled, formatted.tools_json, stream && !anthropic,
                                 stop_strings, formatted.parallel_tool_calls);
        auto seeded_events = parser.push_text_with_control_tags(formatted.forced_tool_open);

        std::unique_ptr<SseStreamWriter> sse;
        if (stream) {
            // Use chunked Transfer-Encoding when client wants keep-alive; raw SSE when client requested Connection: close
            sse = std::make_unique<SseStreamWriter>(fd, /*chunked=*/keep_alive, cfg.socket_io_timeout_ms, cs->buf.empty());
            if (!sse->begin_headers()) {
                keep_alive = false;
                finish_monitor(mon, GenerateResult{}, "error", false);
                return;
            }
        }

        std::optional<AnthropicMessage> message;
        if (anthropic) {
            message.emplace(sse.get(), "msg_" + mon->id, model_name,
                            static_cast<int>(prompt_ids.size()), omit_thinking);
        }
        bool sent_role = false;
        std::string full_reasoning;
        std::string full_content;
        std::vector<ParsedToolCall> full_tool_calls;
        json::Value logprobs_list = json::Value::array();
        bool client_aborted = false;

        auto emit_chat_sse_delta = [&](json::Value delta_obj, const TokenEvent* lp_ev) -> bool {
            if (!sent_role) {
                delta_obj.set("role", "assistant");
                sent_role = true;
            }
            json::Value choice = json::Value::object();
            choice.set("index", 0);
            choice.set("delta", std::move(delta_obj));
            if (want_logprobs && lp_ev) {
                json::Value lpc = json::Value::array();
                lpc.push_back(build_token_logprob_json(*tokenizer, lp_ev->token_id, lp_ev->logprob, lp_ev->top_logprobs));
                json::Value lp_wrap = json::Value::object();
                lp_wrap.set("content", std::move(lpc));
                choice.set("logprobs", std::move(lp_wrap));
            } else {
                choice.set("logprobs", nullptr);
            }
            choice.set("finish_reason", nullptr);

            json::Value choices = json::Value::array();
            choices.push_back(std::move(choice));

            json::Value chunk = json::Value::object();
            chunk.set("id", cmpl_id);
            chunk.set("object", "chat.completion.chunk");
            chunk.set("created", created_ts);
            chunk.set("model", model_name);
            chunk.set("choices", std::move(choices));

            return sse->write_data(chunk.dump(false));
        };

        auto process_parser_events = [&](const std::vector<StreamEvent>& evs, const TokenEvent* lp_ev) -> bool {
            const double elapsed_s = std::chrono::duration<double>(Clock::now() - t_req_start).count();
            for (const auto& ev : evs) {
                update_monitor_event(mon, ev, elapsed_s);
                if (message) {
                    if (!message->process(ev)) return false;
                    if (ev.kind == StreamEventKind::ToolCall) full_tool_calls.push_back(ev.call);
                    continue;
                }
                switch (ev.kind) {
                    case StreamEventKind::Reasoning:
                        full_reasoning += ev.text;
                        if (stream && !ev.text.empty()) {
                            json::Value d = json::Value::object();
                            d.set("reasoning_content", ev.text);
                            if (!emit_chat_sse_delta(std::move(d), lp_ev)) return false;
                        }
                        break;
                    case StreamEventKind::Content:
                        full_content += ev.text;
                        if (stream && !ev.text.empty()) {
                            json::Value d = json::Value::object();
                            d.set("content", ev.text);
                            if (!emit_chat_sse_delta(std::move(d), lp_ev)) return false;
                        }
                        break;
                    case StreamEventKind::ToolStart:
                        if (stream) {
                            json::Value fn = json::Value::object();
                            fn.set("name", ev.call.name);
                            fn.set("arguments", "");
                            json::Value tc = json::Value::object();
                            tc.set("index", static_cast<int64_t>(ev.tool_index));
                            tc.set("id", ev.call.id);
                            tc.set("type", "function");
                            tc.set("function", std::move(fn));
                            json::Value tcs = json::Value::array();
                            tcs.push_back(std::move(tc));
                            json::Value d = json::Value::object();
                            d.set("tool_calls", std::move(tcs));
                            if (!emit_chat_sse_delta(std::move(d), lp_ev)) return false;
                        }
                        break;
                    case StreamEventKind::ToolArgs:
                        if (stream && !ev.text.empty()) {
                            json::Value fn = json::Value::object();
                            fn.set("arguments", ev.text);
                            json::Value tc = json::Value::object();
                            tc.set("index", static_cast<int64_t>(ev.tool_index));
                            tc.set("function", std::move(fn));
                            json::Value tcs = json::Value::array();
                            tcs.push_back(std::move(tc));
                            json::Value d = json::Value::object();
                            d.set("tool_calls", std::move(tcs));
                            if (!emit_chat_sse_delta(std::move(d), lp_ev)) return false;
                        }
                        break;
                    case StreamEventKind::ToolCall:
                        full_tool_calls.push_back(ev.call);
                        break;
                }
            }
            return true;
        };

        if (!seeded_events.empty()) {
            if (!process_parser_events(seeded_events, nullptr)) {
                keep_alive = false;
                finish_monitor(mon, GenerateResult{}, "error", false);
                return;
            }
        }

        auto should_stop = [&] {
            return parser.stop_matched() || (!formatted.parallel_tool_calls && !full_tool_calls.empty());
        };
        bool hit_thinking_budget = false;
        std::vector<int32_t> pass1_tokens;

        GenerateRequest greq{};
        greq.images = std::move(media);
        greq.session_id = req.get("user").as_string();
        greq.document_end = has_cached_aux ? cached_doc_end : document_boundary(*tokenizer, prompt_ids);
        greq.sam_literals = sam_literals;
        greq.prediction_tokens = has_cached_aux ? std::move(cached_pred_tokens)
                                                : edit_prediction(*tokenizer, formatted.text);
        if (thinking_budget > 0 && thinking_budget < max_new_tokens) {
            greq.prompt_tokens = prompt_ids;
        } else {
            greq.prompt_tokens = std::move(prompt_ids);
        }
        greq.max_new_tokens = max_new_tokens;
        if (!ignore_eos) {
            greq.stop_token_ids = {kImEndId, kEndOfTextId};
        }
        greq.ignore_eos = ignore_eos;
        greq.emit_stop_token = false;
        greq.sampling = sampling;
        greq.thinking = formatted.thinking_enabled;
        greq.guard = std::move(guard_thought);

        greq.stream_cb = [&](const TokenEvent& tev) -> bool {
            live_token_ticks.fetch_add(1, std::memory_order_relaxed);
            if (message && !message->begin(tev.cached_prefix_tokens)) {
                client_aborted = true;
                return false;
            }
            if (!tev.is_stop_token) {
                pass1_tokens.push_back(tev.token_id);
                if (!stream && want_logprobs) {
                    logprobs_list.push_back(
                        build_token_logprob_json(*tokenizer, tev.token_id, tev.logprob, tev.top_logprobs));
                }
                auto evs = parser.push_token(*tokenizer, tev.token_id);
                if (!evs.empty() && !process_parser_events(evs, &tev)) {
                    client_aborted = true;
                    return false;
                }
            }
            if (should_stop()) {
                return false;
            }
            if (thinking_budget > 0 && thinking_budget < max_new_tokens &&
                parser.in_reasoning() && static_cast<int32_t>(pass1_tokens.size()) >= thinking_budget) {
                hit_thinking_budget = true;
                return false;
            }
            return true;
        };

        if (prep_guard.active) {
            greq.release_preparing_on_submit = true;
            prep_guard.active = false;
        }
        GenerateResult res = run_generation(greq);

        // If model was still inside <think> when thinking_budget hit, close `\n</think>\n\n`
        // and run pass 2 (prefix-cached!) for the remaining answer budget.
        if (!client_aborted && hit_thinking_budget && !parser.stop_matched()) {
            const int32_t rem_tokens = max_new_tokens - static_cast<int32_t>(pass1_tokens.size());
            if (rem_tokens > 4) {
                auto wrap_evs = parser.push_text_with_control_tags("\n</think>\n\n");
                if (!process_parser_events(wrap_evs, nullptr)) {
                    client_aborted = true;
                } else {
                    std::vector<int32_t> close_ids;
                    std::string cerr;
                    tokenizer->encode("\n</think>\n\n", /*parse_special=*/true, close_ids, cerr);

                    GenerateRequest greq2 = greq;
                    greq2.thinking=false;
                    greq2.answer_now.reset();
                    greq2.guard={};
                    auto second=formatted;
                    second.thinking_enabled=false;
                    if (!sf::sampling::configure(greq2.sampling,greq2.guard,options,&second,*tokenizer,rem_tokens,merr)) {
                        fail(400,merr);
                        return;
                    }
                    greq2.prompt_tokens.reserve(prompt_ids.size() + pass1_tokens.size() + close_ids.size());
                    greq2.prompt_tokens = prompt_ids;
                    greq2.prompt_tokens.insert(greq2.prompt_tokens.end(), pass1_tokens.begin(), pass1_tokens.end());
                    greq2.prompt_tokens.insert(greq2.prompt_tokens.end(), close_ids.begin(), close_ids.end());
                    greq2.max_new_tokens = std::min<int32_t>(rem_tokens,
                        current_engine_stats().max_context - static_cast<int32_t>(greq2.prompt_tokens.size()));
                    greq2.stream_cb = [&](const TokenEvent& tev) -> bool {
                        live_token_ticks.fetch_add(1, std::memory_order_relaxed);
                        if (!tev.is_stop_token) {
                            if (!stream && want_logprobs) {
                                logprobs_list.push_back(
                                    build_token_logprob_json(*tokenizer, tev.token_id, tev.logprob, tev.top_logprobs));
                            }
                            auto evs = parser.push_token(*tokenizer, tev.token_id);
                            if (!evs.empty() && !process_parser_events(evs, &tev)) {
                                client_aborted = true;
                                return false;
                            }
                        }
                        return !should_stop();
                    };
                    GenerateResult res2 = backend.generate(greq2);
                    res = merge_two_pass_results(res, res2);
                }
            }
        }

        if (client_aborted) {
            keep_alive = false;
            finish_monitor(mon, res, "cancelled", false);
            return;
        }

        if (!res.ok && res.generated_tokens == 0) {
            finish_monitor(mon, res, "error", false);
            const auto error = res.error_message.empty() ? "Engine generation failed" : res.error_message;
            if (!stream) {
                fail(500, error);
            } else if (anthropic) {
                if (!sse->write_typed_event("error", anthropic_error(error, "api_error").dump(false)) ||
                    !sse->finish(false)) keep_alive = false;
            } else {
                keep_alive = false;
            }
            return;
        }

        const bool hit_length = !should_stop() &&
                                (res.finish_reason == "length" || res.generated_tokens >= max_new_tokens);
        if (message && !message->begin(res.cached_prefix_tokens)) {
            keep_alive = false;
            finish_monitor(mon, res, "cancelled", false);
            return;
        }
        auto tail_evs = parser.finish(/*capped=*/hit_length);
        if (!tail_evs.empty() && !process_parser_events(tail_evs, nullptr)) {
            keep_alive = false;
            finish_monitor(mon, res, "cancelled", false);
            return;
        }

        std::string finish_reason = "stop";
        if (!full_tool_calls.empty() && !hit_length) {
            finish_reason = "tool_calls";
        } else if (parser.stop_matched()) {
            finish_reason = "stop";
        } else if (hit_length) {
            finish_reason = "length";
        } else if (!res.finish_reason.empty() && res.finish_reason != "cancelled") {
            finish_reason = res.finish_reason;
        }

        const std::string stop = parser.matched_stop();
        if (anthropic) {
            finish_reason = !stop.empty() ? "stop_sequence" : hit_length ? "max_tokens" :
                            !full_tool_calls.empty() ? "tool_use" : "end_turn";
        }

        finish_monitor(mon, res, finish_reason, true, parser.reasoning_tokens());

        if (cfg.log_requests) {
            std::fprintf(stderr,
                         "[superfast] %s %s pp=%d (cached=%d) tg=%d ttft=%.1fms "
                         "dec=%.1f tok/s acc=%.1f%% dl=%.2f finish=%s\n",
                         mon->id.c_str(), http_req.path.c_str(),
                         res.prompt_tokens,
                         res.cached_prefix_tokens,
                         res.generated_tokens,
                         res.ttft_ms,
                         res.decode_tok_per_s,
                         res.acceptance_rate * 100.0,
                         res.mean_accepted_len,
                         finish_reason.c_str());
        }

        if (message) {
            json::Value body;
            if (!message->finish(res, finish_reason, stop, body)) keep_alive = false;
            else if (!stream) send_json(fd, 200, body, keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        json::Value usage_obj = build_chat_usage_json(
            res.prompt_tokens,
            res.cached_prefix_tokens,
            res.generated_tokens,
            static_cast<int32_t>(parser.reasoning_tokens()));
        json::Value timings_obj = build_timings_json(res);

        if (stream) {
            if (!sent_role) {
                json::Value d = json::Value::object();
                d.set("role", "assistant");
                d.set("content", "");
                sent_role = true;
                if (!emit_chat_sse_delta(std::move(d), nullptr)) {
                    keep_alive = false;
                    return;
                }
            }
            json::Value fin_choice = json::Value::object();
            fin_choice.set("index", 0);
            fin_choice.set("delta", json::Value::object());
            fin_choice.set("logprobs", nullptr);
            fin_choice.set("finish_reason", finish_reason);
            json::Value fin_choices = json::Value::array();
            fin_choices.push_back(std::move(fin_choice));

            json::Value fin_chunk = json::Value::object();
            fin_chunk.set("id", cmpl_id);
            fin_chunk.set("object", "chat.completion.chunk");
            fin_chunk.set("created", created_ts);
            fin_chunk.set("model", model_name);
            fin_chunk.set("choices", std::move(fin_choices));
            if (!include_usage) {
                fin_chunk.set("timings", timings_obj);
            }
            if (!sse->write_data(fin_chunk.dump(false))) {
                keep_alive = false;
                return;
            }

            if (include_usage) {
                json::Value u_chunk = json::Value::object();
                u_chunk.set("id", cmpl_id);
                u_chunk.set("object", "chat.completion.chunk");
                u_chunk.set("created", created_ts);
                u_chunk.set("model", model_name);
                u_chunk.set("choices", json::Value::array());
                u_chunk.set("usage", std::move(usage_obj));
                u_chunk.set("timings", std::move(timings_obj));
                if (!sse->write_data(u_chunk.dump(false))) {
                    keep_alive = false;
                    return;
                }
            }

            if (!sse->finish(true)) {
                keep_alive = false;
            }
            return;
        }

        // Non-streaming JSON response
        json::Value msg = json::Value::object();
        msg.set("role", "assistant");
        if (full_content.empty() && !full_tool_calls.empty()) {
            msg.set("content", nullptr);
        } else {
            msg.set("content", full_content);
        }
        if (!full_reasoning.empty()) {
            msg.set("reasoning_content", full_reasoning);
        }
        if (!full_tool_calls.empty()) {
            json::Value tcs = json::Value::array();
            for (const auto& tc : full_tool_calls) {
                json::Value fn = json::Value::object();
                fn.set("name", tc.name);
                fn.set("arguments", tc.arguments_json);
                json::Value item = json::Value::object();
                item.set("id", tc.id);
                item.set("type", "function");
                item.set("function", std::move(fn));
                tcs.push_back(std::move(item));
            }
            msg.set("tool_calls", std::move(tcs));
        }

        json::Value choice0 = json::Value::object();
        choice0.set("index", 0);
        choice0.set("message", std::move(msg));
        if (want_logprobs) {
            json::Value lpw = json::Value::object();
            lpw.set("content", std::move(logprobs_list));
            choice0.set("logprobs", std::move(lpw));
        } else {
            choice0.set("logprobs", nullptr);
        }
        choice0.set("finish_reason", finish_reason);

        json::Value choices = json::Value::array();
        choices.push_back(std::move(choice0));

        json::Value resp = json::Value::object();
        resp.set("id", cmpl_id);
        resp.set("object", "chat.completion");
        resp.set("created", created_ts);
        resp.set("model", model_name);
        resp.set("choices", std::move(choices));
        resp.set("usage", std::move(usage_obj));
        resp.set("timings", std::move(timings_obj));

        send_json(fd, 200, resp, keep_alive, cfg.socket_io_timeout_ms);
    }

    // Raw text / FIM completion (`/v1/completions`)
    void handle_raw_completions(const std::shared_ptr<ConnState>& cs,
                                const HttpRequest& http_req,
                                bool& keep_alive) {
        const int fd = cs->fd;
        if (!tokenizer || !tokenizer->loaded() || !backend.generate) {
            send_openai_error(fd, 503, "Engine or tokenizer not loaded", "server_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        json::Value req;
        std::string perr;
        if (!json::parse(http_req.body, req, &perr) || !req.is_object()) {
            send_openai_error(fd, 400, "Invalid JSON body: " + perr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        const bool kobold=http_req.path.starts_with("/api/");
        if(kobold) {
            req.set("stream",http_req.path.ends_with("/stream"));
            for(auto [a,b]:{std::pair{"max_length","max_tokens"},{"stop_sequence","stop"},
                            {"rep_pen","repetition_penalty"},{"rep_pen_range","penalty_last_n"},{"sampler_seed","seed"}})
                if(auto* v=req.find(a)) req.set(b,*v);
        }
        std::string prompt_str;
        std::vector<int32_t> prompt_ids;
        const json::Value* pv = req.find("prompt");
        if (!pv || pv->is_null()) {
            send_openai_error(fd, 400, "Missing required 'prompt' field", "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        if (pv->is_string()) {
            prompt_str = pv->as_string();
        } else if (pv->is_array() && !pv->empty()) {
            if ((*pv)[0].is_string()) {
                prompt_str = (*pv)[0].as_string();
            } else if ((*pv)[0].is_number()) {
                for (const auto& t : pv->as_array()) {
                    prompt_ids.push_back(static_cast<int32_t>(t.as_int(0)));
                }
            }
        }

        // Optional FIM `suffix` support
        const std::string suffix_str = req.get("suffix").is_string() ? req.get("suffix").as_string() : std::string{};
        if (prompt_ids.empty()) {
            std::string terr;
            if (!suffix_str.empty()) {
                std::vector<int32_t> pre_ids, suf_ids;
                if (!tokenizer->encode(prompt_str, false, pre_ids, terr) ||
                    !tokenizer->encode(suffix_str, false, suf_ids, terr)) {
                    send_openai_error(fd, 400, terr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
                    return;
                }
                prompt_ids.reserve(3 + pre_ids.size() + suf_ids.size());
                prompt_ids.push_back(kFimPrefixId);
                prompt_ids.insert(prompt_ids.end(), pre_ids.begin(), pre_ids.end());
                prompt_ids.push_back(kFimSuffixId);
                prompt_ids.insert(prompt_ids.end(), suf_ids.begin(), suf_ids.end());
                prompt_ids.push_back(kFimMiddleId);
            } else {
                if (!tokenizer->encode(prompt_str, false, prompt_ids, terr)) {
                    send_openai_error(fd, 400, terr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
                    return;
                }
            }
        }
        if (prompt_ids.empty()) {
            prompt_ids.push_back(kEndOfTextId);
        }

        int32_t max_new_tokens = 0;
        std::string merr;
        if (!resolve_max_new_tokens(req, static_cast<int32_t>(prompt_ids.size()), max_new_tokens, merr)) {
            send_openai_error(fd, 400, merr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        const bool stream = req.get("stream").as_bool(false);
        const bool echo = req.get("echo").as_bool(false);
        const bool include_usage = req.get("stream_options").is_object() &&
                                   req.get("stream_options").get("include_usage").as_bool(false);
        const bool ignore_eos = req.get("ignore_eos").as_bool(false);
        const auto options=sampling::options(req,profile().default_sampling_json);
        auto sampling=parse_sampling_params(options,false);
        sf::sampling::Guard guard_thought;
        if (!sf::sampling::configure(sampling,guard_thought,options,nullptr,*tokenizer,max_new_tokens,merr)) {
            send_openai_error(fd, 400, merr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        StopStringMatcher stop_matcher(parse_stop_strings(req));
        Utf8StreamDecoder utf8;

        const std::string model_name = req.get("model").is_string() && !req.get("model").as_string().empty()
                                           ? req.get("model").as_string()
                                           : profile().model_alias;
        auto mon = begin_monitor("/v1/completions", stream, "raw", static_cast<int32_t>(prompt_ids.size()));
        const std::string cmpl_id = "cmpl-" + mon->id;
        const int64_t created_ts = wall_epoch_int();
        const auto t_req_start = Clock::now();

        in_flight.fetch_add(1, std::memory_order_relaxed);
        struct InFlightGuard {
            std::atomic<int32_t>& ctr;
            ~InFlightGuard() { ctr.fetch_sub(1, std::memory_order_relaxed); }
        } guard{in_flight};

        std::unique_ptr<SseStreamWriter> sse;
        if (stream) {
            sse = std::make_unique<SseStreamWriter>(fd, /*chunked=*/keep_alive, cfg.socket_io_timeout_ms, cs->buf.empty());
            if (!sse->begin_headers()) {
                keep_alive = false;
                finish_monitor(mon, GenerateResult{}, "error", false);
                return;
            }
        }

        std::string full_text = echo ? (prompt_str.empty() ? tokenizer->decode(prompt_ids, false) : prompt_str) : std::string{};
        bool client_aborted = false;

        auto emit_raw_sse = [&](std::string_view delta_text, const char* finish_rsn) -> bool {
            if(kobold) return finish_rsn || sse->write_typed_event("message",api::object({{"token",delta_text}}).dump());
            json::Value c0 = json::Value::object();
            c0.set("text", delta_text);
            c0.set("index", 0);
            c0.set("logprobs", nullptr);
            if (finish_rsn) c0.set("finish_reason", finish_rsn);
            else c0.set("finish_reason", nullptr);
            json::Value choices = json::Value::array();
            choices.push_back(std::move(c0));

            json::Value chunk = json::Value::object();
            chunk.set("id", cmpl_id);
            chunk.set("object", "text_completion");
            chunk.set("created", created_ts);
            chunk.set("model", model_name);
            chunk.set("choices", std::move(choices));
            return sse->write_data(chunk.dump(false));
        };

        if (stream && echo && !full_text.empty()) {
            if (!emit_raw_sse(full_text, nullptr)) {
                keep_alive = false;
                finish_monitor(mon, GenerateResult{}, "cancelled", false);
                return;
            }
        }

        GenerateRequest greq{};
        greq.prompt_tokens = prompt_ids;
        greq.document_end = document_boundary(*tokenizer, prompt_ids);
        greq.sam_literals = sam_literals;
        greq.prediction_tokens = edit_prediction(*tokenizer, prompt_str);
        greq.max_new_tokens = max_new_tokens;
        if (!ignore_eos) greq.stop_token_ids = {kEndOfTextId, kImEndId};
        greq.ignore_eos = ignore_eos;
        greq.sampling = sampling;
        greq.guard = std::move(guard_thought);
        greq.stream_cb = [&](const TokenEvent& tev) -> bool {
            live_token_ticks.fetch_add(1, std::memory_order_relaxed);
            if (!tev.is_stop_token) {
                std::string piece = utf8.push_bytes(tokenizer->token_bytes(tev.token_id));
                if (stop_matcher.active() && !piece.empty()) {
                    piece = stop_matcher.push(piece);
                }
                if (!piece.empty()) {
                    full_text += piece;
                    StreamEvent sev{StreamEventKind::Content, piece, {}, 0};
                    update_monitor_event(mon, sev, std::chrono::duration<double>(Clock::now() - t_req_start).count());
                    if (stream && !emit_raw_sse(piece, nullptr)) {
                        client_aborted = true;
                        return false;
                    }
                }
            }
            return !stop_matcher.matched();
        };

        GenerateResult res = run_generation(greq);
        if (client_aborted) {
            keep_alive = false;
            finish_monitor(mon, res, "cancelled", false);
            return;
        }

        std::string tail = utf8.flush();
        if (stop_matcher.active()) {
            if (!tail.empty() && !stop_matcher.matched()) tail = stop_matcher.push(tail);
            if (!stop_matcher.matched()) tail += stop_matcher.flush();
        }
        if (!tail.empty()) {
            full_text += tail;
            if (stream && !emit_raw_sse(tail, nullptr)) {
                keep_alive = false;
                finish_monitor(mon, res, "cancelled", false);
                return;
            }
        }

        std::string finish_reason = stop_matcher.matched()
                                        ? "stop"
                                        : ((res.finish_reason == "length" || res.generated_tokens >= max_new_tokens) ? "length" : "stop");

        finish_monitor(mon, res, finish_reason, res.ok);

        json::Value usage_obj = build_chat_usage_json(res.prompt_tokens, res.cached_prefix_tokens, res.generated_tokens, 0);
        json::Value timings_obj = build_timings_json(res);

        if(kobold) {
            if(stream) {
                if(!sse->finish(false)) keep_alive=false;
            } else send_json(fd,200,api::object({{"results",api::list({api::object({{"text",full_text}})})}}),keep_alive,cfg.socket_io_timeout_ms);
            return;
        }
        if (stream) {
            if (!emit_raw_sse("", finish_reason.c_str())) {
                keep_alive = false;
                return;
            }
            if (include_usage) {
                json::Value u_chunk = json::Value::object();
                u_chunk.set("id", cmpl_id);
                u_chunk.set("object", "text_completion");
                u_chunk.set("created", created_ts);
                u_chunk.set("model", model_name);
                u_chunk.set("choices", json::Value::array());
                u_chunk.set("usage", std::move(usage_obj));
                u_chunk.set("timings", std::move(timings_obj));
                if (!sse->write_data(u_chunk.dump(false))) {
                    keep_alive = false;
                    return;
                }
            }
            if (!sse->finish(true)) keep_alive = false;
            return;
        }

        json::Value c0 = json::Value::object();
        c0.set("text", full_text);
        c0.set("index", 0);
        c0.set("logprobs", nullptr);
        c0.set("finish_reason", finish_reason);
        json::Value choices = json::Value::array();
        choices.push_back(std::move(c0));

        json::Value resp = json::Value::object();
        resp.set("id", cmpl_id);
        resp.set("object", "text_completion");
        resp.set("created", created_ts);
        resp.set("model", model_name);
        resp.set("choices", std::move(choices));
        resp.set("usage", std::move(usage_obj));
        resp.set("timings", std::move(timings_obj));
        send_json(fd, 200, resp, keep_alive, cfg.socket_io_timeout_ms);
    }

    // OpenAI Responses API (`/v1/responses`) for Codex TUI (`wire_api = "responses"`)
    void handle_responses_api(const std::shared_ptr<ConnState>& cs,
                              const HttpRequest& http_req,
                              bool& keep_alive) {
        const int fd = cs->fd;
        if (!tokenizer || !tokenizer->loaded() || !backend.generate) {
            send_openai_error(fd, 503, "Engine or tokenizer not loaded", "server_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        json::Value req;
        std::string perr;
        if (!json::parse(http_req.body, req, &perr) || !req.is_object()) {
            send_openai_error(fd, 400, "Invalid JSON body: " + perr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        ResponsesTranslation tr;
        std::string terr;
        if (!translate_responses_request(req, profile(), tr, terr)) {
            send_openai_error(fd, 400, terr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        // Responses instructions belong only to the current turn. Replay
        // previous chat history between those instructions and the new input.
        const auto& previous = req.get("previous_response_id");
        const bool store = req.get("store").as_bool(true);
        const bool instructions = !req.get("instructions").as_string().empty();
        auto& turns = *tr.chat_req.find_mut("messages");
        if (!previous.is_null()) {
            if (previous.as_string().empty()) {
                send_openai_error(fd, 400, "Expected a previous_response_id string", "invalid_request_error",
                                  keep_alive, cfg.socket_io_timeout_ms);
                return;
            }
            auto snapshot = response_history.lookup(previous.as_string());
            if (!snapshot) {
                send_openai_error(fd, 404, "Unknown or expired previous_response_id", "not_found_error",
                                  keep_alive, cfg.socket_io_timeout_ms);
                return;
            }
            json::Value history;
            if (!json::parse(*snapshot, history) || !history.is_array()) {
                send_openai_error(fd, 500, "Failed to restore response history", "server_error",
                                  keep_alive, cfg.socket_io_timeout_ms);
                return;
            }
            auto& dest = turns.as_array_mut();
            auto& prior = history.as_array_mut();
            dest.insert(dest.begin() + static_cast<int>(instructions),
                        std::make_move_iterator(prior.begin()), std::make_move_iterator(prior.end()));
        }

        const std::string resp_id = tls_live?tls_live->id:new_response_id();
        if (resp_id.empty()) {
            send_openai_error(fd, 500, "Unable to create a response ID", "server_error",
                              keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        FormattedPrompt formatted;
        std::string ferr;
        auto formatted_chat=tr.chat_req;
        sampling::hint(formatted_chat,req);
        if (!Qwen4ChatFormatter::format_request_json(formatted_chat.dump(true), /*add_generation_prompt=*/true, formatted, ferr)) {
            send_openai_error(fd, 400, ferr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        std::vector<int32_t> prompt_ids;
        if (!encode_chat(formatted, prompt_ids, ferr) || prompt_ids.empty()) {
            send_openai_error(fd, 400, ferr.empty() ? "Encoded prompt is empty" : ferr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        int32_t max_new_tokens = 0;
        std::string merr;
        if (!resolve_max_new_tokens(req, static_cast<int32_t>(prompt_ids.size()), max_new_tokens, merr)) {
            send_openai_error(fd, 400, merr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }

        const bool stream = req.get("stream").as_bool(false);
        const auto options=sampling::options(req,profile().default_sampling_json);
        auto sampling=parse_sampling_params(options,true);
        sf::sampling::Guard guard_thought;
        if (!sf::sampling::configure(sampling,guard_thought,options,&formatted,*tokenizer,max_new_tokens,merr)) {
            send_openai_error(fd, 400, merr, "invalid_request_error", keep_alive, cfg.socket_io_timeout_ms);
            return;
        }
        const std::string model_name = req.get("model").is_string() && !req.get("model").as_string().empty()
                                           ? req.get("model").as_string()
                                           : profile().model_alias;
        auto mon = begin_monitor("/v1/responses", stream, formatted.effective_effort,
                                 static_cast<int32_t>(prompt_ids.size()));
        const int64_t created_ts = wall_epoch_int();
        const auto t_req_start = Clock::now();

        in_flight.fetch_add(1, std::memory_order_relaxed);
        struct InFlightGuard {
            std::atomic<int32_t>& ctr;
            ~InFlightGuard() { ctr.fetch_sub(1, std::memory_order_relaxed); }
        } guard{in_flight};

        // Note: For custom tools (like apply_patch) we stream complete tool calls or unescape arguments cleanly;
        // if custom tools are offered, let Qwen4StreamParser emit complete ToolCall so custom JSON `{"input":...}` unwraps cleanly!
        const bool incremental_fn_args = stream && tr.custom_tool_names.empty() && !tr.search;
        Qwen4StreamParser parser(formatted.thinking_enabled, formatted.tools_json, incremental_fn_args,
                                 parse_stop_strings(req), formatted.parallel_tool_calls);

        std::unique_ptr<SseStreamWriter> sse;
        int64_t seq_no = 0;

        auto emit_resp_event = [&](std::string_view ev_type, json::Value payload) -> bool {
            payload.set("type", ev_type);
            payload.set("sequence_number", seq_no++);
            return sse->write_typed_event(ev_type, payload.dump(false));
        };

        auto make_response_shell = [&](std::string_view status,
                                       const json::Value& output_arr,
                                       const json::Value* usage_ptr,
                                       std::string_view incomplete_reason) {
            json::Value r = json::Value::object();
            r.set("id", resp_id);
            r.set("object", "response");
            r.set("created_at", created_ts);
            r.set("status", status);
            r.set("error", nullptr);
            if (!incomplete_reason.empty()) {
                json::Value inc = json::Value::object();
                inc.set("reason", incomplete_reason);
                r.set("incomplete_details", std::move(inc));
            } else {
                r.set("incomplete_details", nullptr);
            }
            r.set("model", model_name);
            r.set("previous_response_id", previous);
            r.set("store", store);
            r.set("parallel_tool_calls", formatted.parallel_tool_calls);
            r.set("output", output_arr);
            if (usage_ptr) r.set("usage", *usage_ptr);
            else r.set("usage", nullptr);
            return r;
        };

        if (stream) {
            sse = std::make_unique<SseStreamWriter>(fd, /*chunked=*/keep_alive, cfg.socket_io_timeout_ms, cs->buf.empty());
            if (!sse->begin_headers()) {
                keep_alive = false;
                finish_monitor(mon, GenerateResult{}, "error", false);
                return;
            }
            json::Value empty_out = json::Value::array();
            json::Value created_ev = json::Value::object();
            created_ev.set("response", make_response_shell("in_progress", empty_out, nullptr, {}));
            if (!emit_resp_event("response.created", std::move(created_ev))) {
                keep_alive = false;
                return;
            }
            json::Value prog_ev = json::Value::object();
            prog_ev.set("response", make_response_shell("in_progress", empty_out, nullptr, {}));
            if (!emit_resp_event("response.in_progress", std::move(prog_ev))) {
                keep_alive = false;
                return;
            }
        }

        const bool emit_reasoning_summary = (tr.reasoning_summary_mode != "none");
        int64_t next_output_index = 0;
        bool reasoning_item_open = false;
        int64_t reasoning_out_idx = -1;
        const std::string rs_id = "rs_" + mon->id;
        std::string full_reasoning;

        bool msg_item_open = false;
        int64_t msg_out_idx = -1;
        const std::string msg_id = "msg_" + mon->id;
        std::string full_content;

        struct StreamedFnState {
            int64_t     out_idx = -1;
            std::string item_id;
            std::string call_id;
            std::string name;
            std::string args;
            bool        closed = false;
        };
        std::unordered_map<size_t, StreamedFnState> fn_states;
        std::vector<ParsedToolCall> completed_calls;
        json::Value final_output_items = json::Value::array();

        auto close_reasoning_item = [&]() -> bool {
            if (!reasoning_item_open) return true;
            reasoning_item_open = false;

            json::Value sum_arr = json::Value::array();
            if (emit_reasoning_summary && !full_reasoning.empty()) {
                json::Value sp = json::Value::object();
                sp.set("type", "summary_text");
                sp.set("text", full_reasoning);
                sum_arr.push_back(std::move(sp));
            }
            json::Value rs_item = json::Value::object();
            rs_item.set("id", rs_id);
            rs_item.set("type", "reasoning");
            rs_item.set("status", "completed");
            rs_item.set("summary", sum_arr);
            if (!emit_reasoning_summary) {
                auto part=json::Value::object(), content=json::Value::array();
                part.set("type","reasoning_text");
                part.set("text",full_reasoning);
                content.push_back(std::move(part));
                rs_item.set("content",std::move(content));
            }

            if (stream) {
                if (emit_reasoning_summary) {
                    json::Value td = json::Value::object();
                    td.set("item_id", rs_id);
                    td.set("output_index", reasoning_out_idx);
                    td.set("summary_index", 0);
                    td.set("text", full_reasoning);
                    if (!emit_resp_event("response.reasoning_summary_text.done", std::move(td))) return false;

                    json::Value pd = json::Value::object();
                    pd.set("item_id", rs_id);
                    pd.set("output_index", reasoning_out_idx);
                    pd.set("summary_index", 0);
                    json::Value part = json::Value::object();
                    part.set("type", "summary_text");
                    part.set("text", full_reasoning);
                    pd.set("part", std::move(part));
                    if (!emit_resp_event("response.reasoning_summary_part.done", std::move(pd))) return false;
                } else {
                    auto done=json::Value::object();
                    done.set("item_id",rs_id);
                    done.set("output_index",reasoning_out_idx);
                    done.set("content_index",0);
                    done.set("text",full_reasoning);
                    if (!emit_resp_event("response.reasoning_text.done",std::move(done))) return false;
                }
                json::Value od = json::Value::object();
                od.set("output_index", reasoning_out_idx);
                od.set("item", rs_item);
                if (!emit_resp_event("response.output_item.done", std::move(od))) return false;
            }
            final_output_items.push_back(std::move(rs_item));
            return true;
        };

        auto close_msg_item = [&]() -> bool {
            if (!msg_item_open) return true;
            msg_item_open = false;

            json::Value part = json::Value::object();
            part.set("type", "output_text");
            part.set("text", full_content);
            part.set("annotations", json::Value::array());

            json::Value content_arr = json::Value::array();
            content_arr.push_back(part);

            json::Value m_item = json::Value::object();
            m_item.set("id", msg_id);
            m_item.set("type", "message");
            m_item.set("status", "completed");
            m_item.set("role", "assistant");
            m_item.set("content", std::move(content_arr));

            if (stream) {
                json::Value td = json::Value::object();
                td.set("item_id", msg_id);
                td.set("output_index", msg_out_idx);
                td.set("content_index", 0);
                td.set("text", full_content);
                if (!emit_resp_event("response.output_text.done", std::move(td))) return false;

                json::Value pd = json::Value::object();
                pd.set("item_id", msg_id);
                pd.set("output_index", msg_out_idx);
                pd.set("content_index", 0);
                pd.set("part", std::move(part));
                if (!emit_resp_event("response.content_part.done", std::move(pd))) return false;

                json::Value od = json::Value::object();
                od.set("output_index", msg_out_idx);
                od.set("item", m_item);
                if (!emit_resp_event("response.output_item.done", std::move(od))) return false;
            }
            final_output_items.push_back(std::move(m_item));
            return true;
        };

        auto process_resp_events = [&](const std::vector<StreamEvent>& evs) -> bool {
            const double elapsed_s = std::chrono::duration<double>(Clock::now() - t_req_start).count();
            for (const auto& ev : evs) {
                update_monitor_event(mon, ev, elapsed_s);
                switch (ev.kind) {
                    case StreamEventKind::Reasoning: {
                        if (ev.text.empty()) break;
                        if (!reasoning_item_open) {
                            reasoning_item_open = true;
                            reasoning_out_idx = next_output_index++;
                            if (stream) {
                                json::Value item = json::Value::object();
                                item.set("id", rs_id);
                                item.set("type", "reasoning");
                                item.set("status", "in_progress");
                                item.set("summary", json::Value::array());
                                json::Value oa = json::Value::object();
                                oa.set("output_index", reasoning_out_idx);
                                oa.set("item", std::move(item));
                                if (!emit_resp_event("response.output_item.added", std::move(oa))) return false;

                                if (emit_reasoning_summary) {
                                    json::Value sp = json::Value::object();
                                    sp.set("type", "summary_text");
                                    sp.set("text", "");
                                    json::Value pa = json::Value::object();
                                    pa.set("item_id", rs_id);
                                    pa.set("output_index", reasoning_out_idx);
                                    pa.set("summary_index", 0);
                                    pa.set("part", std::move(sp));
                                    if (!emit_resp_event("response.reasoning_summary_part.added", std::move(pa))) return false;
                                }
                            }
                        }
                        full_reasoning += ev.text;
                        if (stream) {
                            json::Value d = json::Value::object();
                            d.set("item_id", rs_id);
                            d.set("output_index", reasoning_out_idx);
                            d.set(emit_reasoning_summary?"summary_index":"content_index", 0);
                            d.set("delta", ev.text);
                            if (!emit_resp_event(emit_reasoning_summary?"response.reasoning_summary_text.delta":
                                                "response.reasoning_text.delta", std::move(d))) return false;
                        }
                        break;
                    }
                    case StreamEventKind::Content: {
                        if (ev.text.empty()) break;
                        if (!close_reasoning_item()) return false;
                        if (!msg_item_open) {
                            msg_item_open = true;
                            msg_out_idx = next_output_index++;
                            if (stream) {
                                json::Value item = json::Value::object();
                                item.set("id", msg_id);
                                item.set("type", "message");
                                item.set("status", "in_progress");
                                item.set("role", "assistant");
                                item.set("content", json::Value::array());
                                json::Value oa = json::Value::object();
                                oa.set("output_index", msg_out_idx);
                                oa.set("item", std::move(item));
                                if (!emit_resp_event("response.output_item.added", std::move(oa))) return false;

                                json::Value part = json::Value::object();
                                part.set("type", "output_text");
                                part.set("text", "");
                                part.set("annotations", json::Value::array());
                                json::Value pa = json::Value::object();
                                pa.set("item_id", msg_id);
                                pa.set("output_index", msg_out_idx);
                                pa.set("content_index", 0);
                                pa.set("part", std::move(part));
                                if (!emit_resp_event("response.content_part.added", std::move(pa))) return false;
                            }
                        }
                        full_content += ev.text;
                        if (stream) {
                            json::Value d = json::Value::object();
                            d.set("item_id", msg_id);
                            d.set("output_index", msg_out_idx);
                            d.set("content_index", 0);
                            d.set("delta", ev.text);
                            if (!emit_resp_event("response.output_text.delta", std::move(d))) return false;
                        }
                        break;
                    }
                    case StreamEventKind::ToolStart: {
                        if (!close_reasoning_item() || !close_msg_item()) return false;
                        StreamedFnState st{};
                        st.out_idx = next_output_index++;
                        st.item_id = "fc_" + ev.call.id;
                        st.call_id = ev.call.id;
                        st.name = ev.call.name;
                        fn_states[ev.tool_index] = st;
                        if (stream) {
                            json::Value item = json::Value::object();
                            item.set("id", st.item_id);
                            item.set("type", "function_call");
                            item.set("status", "in_progress");
                            item.set("call_id", st.call_id);
                            tr.set_wire_name(item, st.name);
                            item.set("arguments", "");
                            json::Value oa = json::Value::object();
                            oa.set("output_index", st.out_idx);
                            oa.set("item", std::move(item));
                            if (!emit_resp_event("response.output_item.added", std::move(oa))) return false;
                        }
                        break;
                    }
                    case StreamEventKind::ToolArgs: {
                        auto it = fn_states.find(ev.tool_index);
                        if (it != fn_states.end() && !ev.text.empty()) {
                            it->second.args += ev.text;
                            if (stream) {
                                json::Value d = json::Value::object();
                                d.set("item_id", it->second.item_id);
                                d.set("output_index", it->second.out_idx);
                                d.set("delta", ev.text);
                                if (!emit_resp_event("response.function_call_arguments.delta", std::move(d))) return false;
                            }
                        }
                        break;
                    }
                    case StreamEventKind::ToolCall: {
                        if (!close_reasoning_item() || !close_msg_item()) return false;
                        completed_calls.push_back(ev.call);
                        const bool is_custom = tr.custom_tool_names.count(ev.call.name) > 0;

                        if (tr.search && ev.call.name == "tool_search") {
                            json::Value arguments;
                            if (!json::parse(ev.call.arguments_json, arguments) || !arguments.is_object()) return false;
                            const int64_t index = next_output_index++;
                            auto item = json::Value::object();
                            item.set("type", "tool_search_call");
                            item.set("id", "tsc_" + ev.call.id);
                            item.set("call_id", ev.call.id);
                            item.set("execution", "client");
                            item.set("status", "in_progress");
                            item.set("arguments", json::Value::object());
                            if (stream) {
                                auto added = json::Value::object();
                                added.set("output_index", index);
                                added.set("item", item);
                                if (!emit_resp_event("response.output_item.added", std::move(added))) return false;
                            }
                            item.set("arguments", std::move(arguments));
                            item.set("status", "completed");
                            if (stream) {
                                auto done = json::Value::object();
                                done.set("output_index", index);
                                done.set("item", item);
                                if (!emit_resp_event("response.output_item.done", std::move(done))) return false;
                            }
                            final_output_items.push_back(std::move(item));
                        } else if (is_custom) {
                            std::string raw_input = ev.call.arguments_json;
                            json::Value parsed_args;
                            if (json::parse(ev.call.arguments_json, parsed_args) && parsed_args.is_object() &&
                                parsed_args.get("input").is_string()) {
                                raw_input = parsed_args.get("input").as_string();
                            }
                            const int64_t out_idx = next_output_index++;
                            const std::string item_id = "ctc_" + ev.call.id;
                            json::Value citem = json::Value::object();
                            citem.set("id", item_id);
                            citem.set("type", "custom_tool_call");
                            citem.set("status", "completed");
                            citem.set("call_id", ev.call.id);
                            tr.set_wire_name(citem, ev.call.name);
                            citem.set("input", raw_input);

                            if (stream) {
                                json::Value added_item = citem;
                                added_item.set("status", "in_progress");
                                added_item.set("input", "");
                                json::Value oa = json::Value::object();
                                oa.set("output_index", out_idx);
                                oa.set("item", std::move(added_item));
                                if (!emit_resp_event("response.output_item.added", std::move(oa))) return false;

                                if (!raw_input.empty()) {
                                    json::Value d = json::Value::object();
                                    d.set("item_id", item_id);
                                    d.set("output_index", out_idx);
                                    d.set("delta", raw_input);
                                    if (!emit_resp_event("response.custom_tool_call_input.delta", std::move(d))) return false;
                                }
                                json::Value dn = json::Value::object();
                                dn.set("item_id", item_id);
                                dn.set("output_index", out_idx);
                                dn.set("input", raw_input);
                                if (!emit_resp_event("response.custom_tool_call_input.done", std::move(dn))) return false;

                                json::Value od = json::Value::object();
                                od.set("output_index", out_idx);
                                od.set("item", citem);
                                if (!emit_resp_event("response.output_item.done", std::move(od))) return false;
                            }
                            final_output_items.push_back(std::move(citem));
                        } else {
                            auto it = fn_states.find(ev.tool_index);
                            const bool already_added = (it != fn_states.end());
                            const int64_t out_idx = already_added ? it->second.out_idx : next_output_index++;
                            const std::string item_id = already_added ? it->second.item_id : ("fc_" + ev.call.id);
                            if (already_added) it->second.closed = true;

                            json::Value fitem = json::Value::object();
                            fitem.set("id", item_id);
                            fitem.set("type", "function_call");
                            fitem.set("status", "completed");
                            fitem.set("call_id", ev.call.id);
                            tr.set_wire_name(fitem, ev.call.name);
                            fitem.set("arguments", ev.call.arguments_json);

                            if (stream) {
                                if (!already_added) {
                                    json::Value added_item = fitem;
                                    added_item.set("status", "in_progress");
                                    added_item.set("arguments", "");
                                    json::Value oa = json::Value::object();
                                    oa.set("output_index", out_idx);
                                    oa.set("item", std::move(added_item));
                                    if (!emit_resp_event("response.output_item.added", std::move(oa))) return false;

                                    if (!ev.call.arguments_json.empty()) {
                                        json::Value d = json::Value::object();
                                        d.set("item_id", item_id);
                                        d.set("output_index", out_idx);
                                        d.set("delta", ev.call.arguments_json);
                                        if (!emit_resp_event("response.function_call_arguments.delta", std::move(d))) return false;
                                    }
                                }
                                json::Value dn = json::Value::object();
                                dn.set("item_id", item_id);
                                dn.set("output_index", out_idx);
                                dn.set("arguments", ev.call.arguments_json);
                                if (!emit_resp_event("response.function_call_arguments.done", std::move(dn))) return false;

                                json::Value od = json::Value::object();
                                od.set("output_index", out_idx);
                                od.set("item", fitem);
                                if (!emit_resp_event("response.output_item.done", std::move(od))) return false;
                            }
                            final_output_items.push_back(std::move(fitem));
                        }
                        break;
                    }
                }
            }
            return true;
        };

        if (!formatted.forced_tool_open.empty() &&
            !process_resp_events(parser.push_text_with_control_tags(formatted.forced_tool_open))) {
            keep_alive = false;
            finish_monitor(mon, GenerateResult{}, "cancelled", false);
            return;
        }
        auto should_stop = [&] {
            return parser.stop_matched() || (!formatted.parallel_tool_calls && !completed_calls.empty());
        };
        bool client_aborted = false;
        GenerateRequest greq{};
        greq.images = std::move(media);
        greq.prompt_tokens = prompt_ids;
        greq.document_end = document_boundary(*tokenizer, prompt_ids);
        greq.sam_literals = sam_literals;
        greq.prediction_tokens = edit_prediction(*tokenizer, formatted.text);
        greq.max_new_tokens = max_new_tokens;
        greq.stop_token_ids = {kImEndId, kEndOfTextId};
        greq.sampling = sampling;
        greq.thinking = formatted.thinking_enabled;
        greq.guard = std::move(guard_thought);
        greq.stream_cb = [&](const TokenEvent& tev) -> bool {
            live_token_ticks.fetch_add(1, std::memory_order_relaxed);
            if (!tev.is_stop_token) {
                auto evs = parser.push_token(*tokenizer, tev.token_id);
                if (!evs.empty() && !process_resp_events(evs)) {
                    client_aborted = true;
                    return false;
                }
            }
            return !should_stop();
        };

        GenerateResult res = run_generation(greq);
        if (client_aborted) {
            keep_alive = false;
            finish_monitor(mon, res, "cancelled", false);
            return;
        }

        if (!res.ok && res.generated_tokens == 0) {
            finish_monitor(mon, res, "error", false);
            const auto detail = res.error_message.empty() ? "Engine generation failed" : res.error_message;
            if (!stream) {
                send_openai_error(fd, 500, detail, "server_error", keep_alive, cfg.socket_io_timeout_ms);
            } else {
                auto shell = make_response_shell("failed", final_output_items, nullptr, {});
                auto error = json::Value::object();
                error.set("code", "server_error");
                error.set("message", detail);
                shell.set("error", std::move(error));
                auto failed = json::Value::object();
                failed.set("response", std::move(shell));
                if (!emit_resp_event("response.failed", std::move(failed)) || !sse->finish(false))
                    keep_alive = false;
            }
            return;
        }
        const bool hit_length = !should_stop() &&
                                (res.finish_reason == "length" || res.generated_tokens >= max_new_tokens);
        auto tail_evs = parser.finish(/*capped=*/hit_length);
        if (!tail_evs.empty() && !process_resp_events(tail_evs)) {
            keep_alive = false;
            finish_monitor(mon, res, "cancelled", false);
            return;
        }
        if (!close_reasoning_item() || !close_msg_item()) {
            keep_alive = false;
            finish_monitor(mon, res, "cancelled", false);
            return;
        }

        // Ensure at least an empty assistant message item exists if neither content nor tool call was emitted
        if (final_output_items.empty()) {
            msg_item_open = true;
            msg_out_idx = next_output_index++;
            if (stream) {
                json::Value item = json::Value::object();
                item.set("id", msg_id);
                item.set("type", "message");
                item.set("status", "in_progress");
                item.set("role", "assistant");
                item.set("content", json::Value::array());
                json::Value oa = json::Value::object();
                oa.set("output_index", msg_out_idx);
                oa.set("item", std::move(item));
                if (!emit_resp_event("response.output_item.added", std::move(oa))) {
                    keep_alive = false;
                    return;
                }
                json::Value part = json::Value::object();
                part.set("type", "output_text");
                part.set("text", "");
                part.set("annotations", json::Value::array());
                json::Value pa = json::Value::object();
                pa.set("item_id", msg_id);
                pa.set("output_index", msg_out_idx);
                pa.set("content_index", 0);
                pa.set("part", std::move(part));
                if (!emit_resp_event("response.content_part.added", std::move(pa))) {
                    keep_alive = false;
                    return;
                }
            }
            if (!close_msg_item()) {
                keep_alive = false;
                return;
            }
        }

        const std::string finish_reason = (!completed_calls.empty() && !hit_length)
                                              ? "tool_calls"
                                              : (hit_length ? "length" : "stop");

        finish_monitor(mon, res, finish_reason, res.ok, parser.reasoning_tokens());

        if (cfg.log_requests) {
            std::fprintf(stderr,
                         "[superfast] %s /v1/responses pp=%d (cached=%d) tg=%d ttft=%.1fms "
                         "dec=%.1f tok/s acc=%.1f%% dl=%.2f finish=%s\n",
                         mon->id.c_str(),
                         res.prompt_tokens,
                         res.cached_prefix_tokens,
                         res.generated_tokens,
                         res.ttft_ms,
                         res.decode_tok_per_s,
                         res.acceptance_rate * 100.0,
                         res.mean_accepted_len,
                         finish_reason.c_str());
        }

        json::Value itd = json::Value::object();
        itd.set("cached_tokens", static_cast<int64_t>(res.cached_prefix_tokens));
        json::Value otd = json::Value::object();
        otd.set("reasoning_tokens", static_cast<int64_t>(parser.reasoning_tokens()));
        json::Value resp_usage = json::Value::object();
        resp_usage.set("input_tokens", static_cast<int64_t>(res.prompt_tokens));
        resp_usage.set("input_tokens_details", std::move(itd));
        resp_usage.set("output_tokens", static_cast<int64_t>(res.generated_tokens));
        resp_usage.set("output_tokens_details", std::move(otd));
        resp_usage.set("total_tokens", static_cast<int64_t>(res.prompt_tokens + res.generated_tokens));

        const std::string status_str = hit_length ? "incomplete" : "completed";
        const std::string inc_reason = hit_length ? "max_output_tokens" : "";
        json::Value final_resp = make_response_shell(status_str, final_output_items, &resp_usage, inc_reason);
        final_resp.set("output_text", full_content);
        final_resp.set("timings", build_timings_json(res));

        // Make the continuation visible before sending response.completed.
        if (store && res.ok) {
            if (instructions) turns.as_array_mut().erase(turns.as_array_mut().begin());
            auto assistant = json::Value::object();
            assistant.set("role", "assistant");
            assistant.set("content", full_content);
            if (!full_reasoning.empty()) assistant.set("reasoning_content", full_reasoning);
            if (!completed_calls.empty()) {
                auto tools = json::Value::array();
                for (const auto& call : completed_calls) {
                    auto fn = json::Value::object();
                    fn.set("name", call.name);
                    fn.set("arguments", call.arguments_json);
                    auto tc = json::Value::object();
                    tc.set("id", call.id);
                    tc.set("type", "function");
                    tc.set("function", std::move(fn));
                    tools.push_back(std::move(tc));
                }
                assistant.set("tool_calls", std::move(tools));
            }
            turns.push_back(std::move(assistant));
            response_history.insert(resp_id, turns);
        }

        if (stream) {
            json::Value ev = json::Value::object();
            ev.set("response", std::move(final_resp));
            const std::string_view final_ev_name = hit_length ? "response.incomplete" : "response.completed";
            if (!emit_resp_event(final_ev_name, std::move(ev))) {
                keep_alive = false;
                return;
            }
            // Responses API SSE terminates after response.completed / response.incomplete without [DONE]
            if (!sse->finish(/*send_done_marker=*/false)) {
                keep_alive = false;
            }
            return;
        }

        send_json(fd, 200, final_resp, keep_alive, cfg.socket_io_timeout_ms);
    }

#include "http_ops.inc"

    void worker_loop() {
        while (true) {
            std::shared_ptr<ConnState> cs;
            {
                std::unique_lock<std::mutex> lk(work_mu);
                work_cv.wait(lk, [&] { return stopping.load() || !work_queue.empty(); });
                if (stopping.load() && work_queue.empty()) return;
                cs = std::move(work_queue.front());
                work_queue.pop_front();
            }
            if (!cs || cs->closed.load()) continue;

            while (!stopping.load() && !cs->closed.load()) {
                response_headers.clear();
                HttpRequest req;
                int err_status = 0;
                if (!read_http_request(cs, req, err_status)) {
                    if (err_status != 0 && !stopping.load()) {
                        send_openai_error(cs->fd, err_status, http_status_reason(err_status),
                                          "invalid_request_error", /*keep_alive=*/false, 2000);
                    }
                    close_conn(cs);
                    break;
                }

                bool keep_alive = req.wants_keep_alive() && !stopping.load();
                try {
                    dispatch_request(cs, req, keep_alive);
                } catch(const std::exception&) {
                    log("Request failed");
                    keep_alive=false;
                    send_openai_error(cs->fd,500,"Request failed","server_error",false,2000);
                }

                if (!keep_alive || stopping.load()) {
                    close_conn(cs);
                    break;
                }
                // If pipelined bytes remain in `cs->buf`, handle next request immediately;
                // otherwise return connection to epoll (`EPOLLONESHOT`) and free worker thread!
                if (cs->buf.empty()) {
                    if (!rearm_conn(cs)) {
                        close_conn(cs);
                    }
                    break;
                }
            }
        }
    }

    void accept_loop() {
        std::vector<struct epoll_event> events(256);
        int64_t last_sweep_ms = steady_ms();

        while (!stopping.load()) {
            int nfds = ::epoll_wait(epoll_fd, events.data(), static_cast<int>(events.size()), 1000);
            if (nfds < 0) {
                if (errno == EINTR) continue;
                break;
            }

            for (int i = 0; i < nfds; ++i) {
                const uint64_t etag = events[static_cast<size_t>(i)].data.u64;
                const uint32_t mask = events[static_cast<size_t>(i)].events;

                if (etag == kEpollTagWake) {
                    uint64_t val = 0;
                    ssize_t r = ::read(wake_fd, &val, sizeof(val));
                    (void)r;
                    continue;
                }

                if (etag == kEpollTagListen || etag==kEpollTagWeb) {
                    while (!stopping.load()) {
                        struct sockaddr_in caddr{};
                        socklen_t clen = sizeof(caddr);
                        int cfd = ::accept4(etag==kEpollTagWeb?web_fd:listen_fd, reinterpret_cast<struct sockaddr*>(&caddr),
                                            &clen, SOCK_NONBLOCK | SOCK_CLOEXEC);
                        if (cfd < 0) {
                            if (errno == EINTR || errno == ECONNABORTED) continue;
                            break;
                        }
                        int one = 1;
                        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                        ::setsockopt(cfd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));

                        auto cs = std::make_shared<ConnState>();
                        cs->id = next_conn_id.fetch_add(1, std::memory_order_relaxed);
                        cs->fd = cfd;
                        cs->web = etag==kEpollTagWeb;
                        cs->last_active_ms.store(steady_ms(), std::memory_order_relaxed);

                        bool added = false;
                        {
                            std::lock_guard<std::mutex> lk(conn_mu);
                            if (!stopping.load() && epoll_fd >= 0) {
                                conns[cs->id] = cs;
                                struct epoll_event cev{};
                                cev.events = EPOLLIN | EPOLLRDHUP | EPOLLONESHOT;
                                cev.data.u64 = cs->id;
                                if (::epoll_ctl(epoll_fd, EPOLL_CTL_ADD, cfd, &cev) == 0) {
                                    added = true;
                                } else {
                                    conns.erase(cs->id);
                                    cs->closed.store(true, std::memory_order_release);
                                }
                            }
                        }
                        if (!added) {
                            ::shutdown(cfd, SHUT_RDWR);
                            ::close(cfd);
                        }
                    }
                    continue;
                }

                std::shared_ptr<ConnState> cs;
                bool hangup_only = false;
                {
                    std::lock_guard<std::mutex> lk(conn_mu);
                    auto it = conns.find(etag);
                    if (it != conns.end() && !it->second->closed.load(std::memory_order_acquire)) {
                        cs = it->second;
                        if ((mask & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) && !(mask & EPOLLIN)) {
                            hangup_only = true;
                        } else {
                            cs->in_worker.store(true, std::memory_order_release);
                        }
                    }
                }
                if (!cs) continue;

                if (hangup_only) {
                    close_conn(cs);
                    continue;
                }

                {
                    std::lock_guard<std::mutex> lk(work_mu);
                    work_queue.push_back(std::move(cs));
                }
                work_cv.notify_one();
            }

            // Evict idle keep-alive sockets beyond `keepalive_timeout_ms`
            const int64_t now = steady_ms();
            if (now - last_sweep_ms >= 2000) {
                last_sweep_ms = now;
                std::vector<std::shared_ptr<ConnState>> stale;
                {
                    std::lock_guard<std::mutex> lk(conn_mu);
                    for (const auto& kv : conns) {
                        const auto& c = kv.second;
                        if (!c->in_worker.load(std::memory_order_acquire) &&
                            (now - c->last_active_ms.load(std::memory_order_relaxed) > cfg.keepalive_timeout_ms)) {
                            stale.push_back(c);
                        }
                    }
                }
                for (const auto& c : stale) close_conn(c);
            }
        }
    }

    void metrics_loop() {
        uint64_t prev_ticks = live_token_ticks.load(std::memory_order_relaxed);
        auto prev_t = Clock::now();
        while (!stopping.load()) {
            for (int i = 0; i < 10 && !stopping.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                idle_tick();
            }
            if (stopping.load()) break;
            if(cfg.stall_seconds>0) {
                auto now=steady_ms();
                std::lock_guard lock(live_mu);
                for(auto& r:requests) {
                    auto last=r->heartbeat.load();
                    if(last && now-last>cfg.stall_seconds*1000 && !r->stalled.exchange(true))
                        log(r->id+" stalled, cancelling at the next token");
                }
            }
            telemetry.peaks(current_engine_stats(),in_flight.load());
            auto now_t = Clock::now();
            const double dt = std::max(1e-3, std::chrono::duration<double>(now_t - prev_t).count());
            const uint64_t cur_ticks = live_token_ticks.load(std::memory_order_relaxed);
            const double rate = static_cast<double>(cur_ticks - prev_ticks) / dt;
            prev_ticks = cur_ticks;
            prev_t = now_t;

            std::lock_guard<std::mutex> lk(hist_mu);
            live_tok_s = rate;
            if (rate > peak_tok_s) peak_tok_s = rate;
            if (history_tok_s.size() >= 60) history_tok_s.pop_front();
            history_tok_s.push_back(rate);
        }
    }
};

// ============================================================================
// Public `sf::HttpServer` Methods
// ============================================================================

HttpServer::HttpServer(const ServerConfig& cfg)
    : HttpServer(cfg, nullptr, ServerBackend{}) {
    impl_->starting.store(true);
}

bool HttpServer::publish(const Tokenizer& tokenizer, ServerBackend backend) {
    if (!tokenizer.loaded() || !backend.generate) return false;
    auto literals=build_sam_literals(tokenizer);
    std::lock_guard lock(impl_->gate);
    if (!impl_->starting || impl_->stopping) return false;
    impl_->backend=std::move(backend);
    impl_->set_resident(0,impl_->backend.reserve_mib);
    impl_->unloaded=false;
    impl_->last_used=steady_ms();
    impl_->tokenizer=&tokenizer;
    impl_->sam_literals=std::move(literals);
    impl_->log("Model ready");
    // Lifecycle hooks keep the published addresses stable across reloads.
    impl_->starting.store(false,std::memory_order_release);
    return true;
}

HttpServer::HttpServer(const ServerConfig& cfg, const Tokenizer* tokenizer, ServerBackend backend)
    : impl_(std::make_unique<Impl>(cfg, tokenizer, std::move(backend))) {}

HttpServer::~HttpServer() {
    stop();
}

bool HttpServer::start(std::string* err_out) {
    if (impl_->running.load()) return true;
    for(size_t i=0;i<impl_->model_count();++i) {
        const auto& id=impl_->policy(i).model_alias;
        if(id.empty() || impl_->index_of(id)!=i) {
            if(err_out) *err_out="Model aliases must be nonempty and unique";
            return false;
        }
    }

    ::signal(SIGPIPE, SIG_IGN);
    impl_->stopping.store(false);
    impl_->start_steady_ms = steady_ms();
    impl_->start_epoch_s = wall_epoch_int();

    impl_->listen_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (impl_->listen_fd < 0) {
        if (err_out) *err_out = std::string("socket() failed: ") + std::strerror(errno);
        return false;
    }

    int one = 1;
    ::setsockopt(impl_->listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(impl_->cfg.port));
    if (impl_->cfg.host.empty() || impl_->cfg.host == "0.0.0.0" || impl_->cfg.host == "*") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, impl_->cfg.host.c_str(), &addr.sin_addr) != 1) {
        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (::getaddrinfo(impl_->cfg.host.c_str(), nullptr, &hints, &res) != 0 || !res) {
            if (err_out) *err_out = "Invalid bind host: " + impl_->cfg.host;
            ::close(impl_->listen_fd);
            impl_->listen_fd = -1;
            return false;
        }
        addr.sin_addr = reinterpret_cast<struct sockaddr_in*>(res->ai_addr)->sin_addr;
        ::freeaddrinfo(res);
    }

    if (::bind(impl_->listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (err_out) {
            *err_out = "bind(" + impl_->cfg.host + ":" + std::to_string(impl_->cfg.port) +
                       ") failed: " + std::strerror(errno);
        }
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
        return false;
    }

    if (::listen(impl_->listen_fd, impl_->cfg.listen_backlog) != 0) {
        if (err_out) *err_out = std::string("listen() failed: ") + std::strerror(errno);
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
        return false;
    }

    struct sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(impl_->listen_fd, reinterpret_cast<struct sockaddr*>(&bound), &blen) == 0) {
        impl_->actual_port.store(ntohs(bound.sin_port));
    } else {
        impl_->actual_port.store(impl_->cfg.port);
    }

    impl_->epoll_fd = ::epoll_create1(EPOLL_CLOEXEC);
    impl_->wake_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (impl_->epoll_fd < 0 || impl_->wake_fd < 0) {
        if (err_out) *err_out = "epoll_create1/eventfd failed";
        stop();
        return false;
    }

    struct epoll_event lev{};
    lev.events = EPOLLIN;
    lev.data.u64 = kEpollTagListen;
    ::epoll_ctl(impl_->epoll_fd, EPOLL_CTL_ADD, impl_->listen_fd, &lev);

    if(impl_->cfg.web_port>0) {
        impl_->web_fd=::socket(AF_INET,SOCK_STREAM|SOCK_NONBLOCK|SOCK_CLOEXEC,0);
        addr.sin_port=htons(static_cast<uint16_t>(impl_->cfg.web_port));
        const auto& name=impl_->cfg.web_host;
        if(name=="*" || name.empty()) addr.sin_addr.s_addr=htonl(INADDR_ANY);
        else if(::inet_pton(AF_INET,name.c_str(),&addr.sin_addr)!=1) {
            addrinfo hints{},*resolved=nullptr;
            hints.ai_family=AF_INET;
            hints.ai_socktype=SOCK_STREAM;
            if(::getaddrinfo(name.c_str(),nullptr,&hints,&resolved)!=0 || !resolved) {
                if(err_out) *err_out="Invalid web bind address";
                stop();
                return false;
            }
            addr.sin_addr=reinterpret_cast<sockaddr_in*>(resolved->ai_addr)->sin_addr;
            ::freeaddrinfo(resolved);
        }
        lev.data.u64=kEpollTagWeb;
        if(impl_->web_fd<0 ||
           ::setsockopt(impl_->web_fd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one))!=0 ||
           ::bind(impl_->web_fd,reinterpret_cast<struct sockaddr*>(&addr),sizeof(addr))!=0 ||
           ::listen(impl_->web_fd,impl_->cfg.listen_backlog)!=0 ||
           ::epoll_ctl(impl_->epoll_fd,EPOLL_CTL_ADD,impl_->web_fd,&lev)!=0) {
            if(err_out) *err_out=std::string("web port: ")+std::strerror(errno);
            stop();
            return false;
        }
    }

    struct epoll_event wev{};
    wev.events = EPOLLIN;
    wev.data.u64 = kEpollTagWake;
    ::epoll_ctl(impl_->epoll_fd, EPOLL_CTL_ADD, impl_->wake_fd, &wev);

    impl_->log("Listening on API port "+std::to_string(impl_->actual_port.load()));
    impl_->running.store(true);
    // Leave room for a dashboard, answer-now and lifecycle requests during a full batch.
    const int workers = impl_->cfg.worker_threads + 4;
    impl_->workers.reserve(static_cast<size_t>(workers));
    for (int i = 0; i < workers; ++i) {
        impl_->workers.emplace_back([this]() { impl_->worker_loop(); });
    }
    impl_->metrics_thread = std::thread([this]() { impl_->metrics_loop(); });
    impl_->accept_thread = std::thread([this]() { impl_->accept_loop(); });
    return true;
}

void HttpServer::wait() {
    std::unique_lock<std::mutex> lk(impl_->wait_mu);
    impl_->wait_cv.wait(lk, [this] { return !impl_->running.load() || impl_->stopping.load(); });
}

bool HttpServer::run(std::string* err_out) {
    if (!start(err_out)) return false;
    wait();
    return true;
}

void HttpServer::stop() {
    if (!impl_) return;
    bool was_stopping = impl_->stopping.exchange(true);
    if (was_stopping && !impl_->running.load()) return;

    impl_->notify_wake();
    {
        // Pair the stop notification with the queue's check-and-wait lock.
        std::lock_guard lock(impl_->gate);
        impl_->admit_cv.notify_all();
    }
    impl_->work_cv.notify_all();
    impl_->wait_cv.notify_all();

    if (impl_->accept_thread.joinable()) impl_->accept_thread.join();

    // Unblock any active sockets so worker threads exit cleanly
    std::vector<std::shared_ptr<ConnState>> active;
    {
        std::lock_guard<std::mutex> lk(impl_->conn_mu);
        for (const auto& kv : impl_->conns) {
            // Wake blocked I/O, keeping descriptor ownership with the worker
            // until it has joined the SSE writer.
            active.push_back(kv.second);
            if (kv.second->fd >= 0) ::shutdown(kv.second->fd, SHUT_RDWR);
        }
    }

    impl_->work_cv.notify_all();
    for (auto& w : impl_->workers) {
        if (w.joinable()) w.join();
    }
    impl_->workers.clear();
    for (const auto& cs : active) impl_->close_conn(cs);

    if (impl_->metrics_thread.joinable()) impl_->metrics_thread.join();

    if(impl_->web_fd>=0) {
        ::close(impl_->web_fd);
        impl_->web_fd=-1;
    }
    if (impl_->listen_fd >= 0) {
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
    }
    if (impl_->epoll_fd >= 0) {
        ::close(impl_->epoll_fd);
        impl_->epoll_fd = -1;
    }
    if (impl_->wake_fd >= 0) {
        ::close(impl_->wake_fd);
        impl_->wake_fd = -1;
    }
    impl_->running.store(false);
    impl_->wait_cv.notify_all();
}

bool HttpServer::is_running() const noexcept {
    return impl_ && impl_->running.load();
}

int HttpServer::bound_port() const noexcept {
    return impl_ ? impl_->actual_port.load() : 0;
}

const ServerConfig& HttpServer::config() const noexcept {
    return impl_->cfg;
}

} // namespace sf
