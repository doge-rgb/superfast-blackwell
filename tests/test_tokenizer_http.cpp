// ============================================================================
// tests/test_tokenizer_http.cpp — Zero-GPU End-to-End Test for `sf::HttpServer`
//
//
// Verifies:
//   1. /health, /, /metrics, /v1/models, /api/monitor, /tokenize, /detokenize,
//      /apply-template, /v1/cache/clear, OPTIONS CORS, Expect: 100-continue
//   2. /v1/chat/completions (JSON + SSE, Connection: close & HTTP/1.1 keep-alive
//      chunked reuse, reasoning_content vs content, Qwen4 <tool_call> streaming,
//      thinking_budget 2-pass auto-wrap-up, cross-token stop strings)
//   3. /v1/completions (raw BPE + FIM suffix, JSON + SSE)
//   4. /v1/responses (Codex TUI typed SSE events + custom `apply_patch` tool)
//   5. C=32 concurrent barrier-synced SSE streams + `bench/bench_compare.py`
//      live HTTP harness compatibility (0 bytes GPU RAM)
//   6. Anthropic Messages, OpenAI Chat and Responses tool loops, mixed C=32
//      streaming requests, exact token counting, history, choice and cache IDs
// ============================================================================

#include "sf_paths.hpp"
#include "sf_server.hpp"
#include "sf_tokenizer.hpp"
#include "../src/frontend/json.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;
std::mutex g_chk_mu;

void check_impl(bool cond, const char* expr, int line, const std::string& detail = {}) {
    std::lock_guard<std::mutex> lk(g_chk_mu);
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s%s%s\n",
                     line, expr, detail.empty() ? "" : " — ", detail.c_str());
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)
#define CHECK_MSG(cond, msg) check_impl((cond), #cond, __LINE__, (msg))

int open_local_socket(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

struct RawHttpResponse {
    int         status = 0;
    std::string headers;
    std::string body;
};

// Simple HTTP/1.1 client supporting both Content-Length and Transfer-Encoding: chunked
// on persistent keep-alive sockets or one-shot sockets.
bool send_and_read_http(int fd,
                        const std::string& method,
                        const std::string& target,
                        const std::string& body,
                        bool keep_alive,
                        std::string& leftover,
                        RawHttpResponse& out,
                        const std::string& extra_headers = {}) {
    std::string req = method + " " + target + " HTTP/1.1\r\n"
                      "Host: 127.0.0.1\r\n"
                      "Content-Type: application/json\r\n"
                      "Connection: " + std::string(keep_alive ? "keep-alive" : "close") + "\r\n" +
                      extra_headers +
                      "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    size_t sent = 0;
    while (sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }

    auto recv_more = [&]() -> bool {
        char buf[16384];
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        leftover.append(buf, static_cast<size_t>(n));
        return true;
    };

    // Skip optional 100 Continue interim response
    size_t hend = std::string::npos;
    while (true) {
        hend = leftover.find("\r\n\r\n");
        if (hend != std::string::npos) {
            if (leftover.rfind("HTTP/1.1 100", 0) == 0) {
                leftover.erase(0, hend + 4);
                continue;
            }
            break;
        }
        if (!recv_more()) return false;
    }

    out = RawHttpResponse{};
    out.headers = leftover.substr(0, hend);
    leftover.erase(0, hend + 4);

    size_t sp = out.headers.find(' ');
    if (sp != std::string::npos) {
        out.status = std::atoi(out.headers.c_str() + sp + 1);
    }

    // Check Transfer-Encoding: chunked vs Content-Length vs EOF
    bool is_chunked = (out.headers.find("Transfer-Encoding: chunked") != std::string::npos) ||
                      (out.headers.find("transfer-encoding: chunked") != std::string::npos);
    if (is_chunked) {
        while (true) {
            size_t crlf = leftover.find("\r\n");
            if (crlf == std::string::npos) {
                if (!recv_more()) return false;
                continue;
            }
            std::string hex = leftover.substr(0, crlf);
            unsigned long long clen = std::strtoull(hex.c_str(), nullptr, 16);
            size_t need = crlf + 2 + static_cast<size_t>(clen) + 2;
            while (leftover.size() < need) {
                if (!recv_more()) return false;
            }
            if (clen > 0) {
                out.body.append(leftover.data() + crlf + 2, static_cast<size_t>(clen));
            }
            leftover.erase(0, need);
            if (clen == 0) break;
        }
        return true;
    }

    size_t cl_pos = out.headers.find("Content-Length:");
    if (cl_pos == std::string::npos) cl_pos = out.headers.find("content-length:");
    if (cl_pos != std::string::npos) {
        size_t val_start = cl_pos + 15;
        while (val_start < out.headers.size() && out.headers[val_start] == ' ') ++val_start;
        size_t clen = static_cast<size_t>(std::strtoull(out.headers.c_str() + val_start, nullptr, 10));
        while (leftover.size() < clen) {
            if (!recv_more()) return false;
        }
        out.body = leftover.substr(0, clen);
        leftover.erase(0, clen);
        return true;
    }

    // Connection: close unframed body (read until EOF)
    while (recv_more()) {}
    out.body = std::move(leftover);
    leftover.clear();
    return true;
}

RawHttpResponse one_shot_http(int port,
                              const std::string& method,
                              const std::string& target,
                              const std::string& body = {},
                              const std::string& extra_headers = {}) {
    RawHttpResponse resp{};
    int fd = open_local_socket(port);
    if (fd < 0) return resp;
    std::string leftover;
    send_and_read_http(fd, method, target, body, /*keep_alive=*/false, leftover, resp, extra_headers);
    ::close(fd);
    return resp;
}


using sf::json::Value;
using Obj = Value::Object;
using Arr = Value::Array;

constexpr const char* kMessages = "/v1/messages";
constexpr const char* kChat = "/v1/chat/completions";
constexpr const char* kResponses = "/v1/responses";
constexpr const char* kClaudeModel = "claude-haiku-4-5-20251001";
constexpr const char* kClaudeHeaders =
    "x-api-key: fixture-key\r\nanthropic-version: 2023-06-01\r\n"
    "anthropic-beta: interleaved-thinking-2025-05-14,claude-code-20250219,token-counting-2024-11-01\r\n";
const std::string kCode =
    "\n\t#include <iostream>\n  std::cout << \"<tag>字🚀</tag>\\\\\";\n"
    "  print('<function=demo>', '</parameter>')\n</parameter>\n<other>keep</other>\n"
    "  print('</parameter></function>', '</parameter></function></tool_call>')\n\n";

Value parse_json(std::string_view text) {
    Value result;
    CHECK_MSG(sf::json::parse(text, result), std::string(text.substr(0, 512)));
    return result;
}

// Return only the unseeded portion. A forced call must already have its exact
// opening in the model input, and the parser must reconstruct the entire call.
std::string agent_output(const std::string& prompt) {
    if (prompt.find("AGENT_STOCK_OK") != std::string::npos) {
        CHECK(prompt.find("<function=inventory.lookup>\n<parameter=item>\n8\n</parameter>") != std::string::npos);
        return "Stock confirmed.";
    }
    if (prompt.find("AGENT_DISCOVER") != std::string::npos) {
        if (prompt.find("<function=tool_search>") == std::string::npos) {
            CHECK(prompt.find("tool_search") != std::string::npos);
            return "<tool_call>\n<function=tool_search>\n<parameter=query>\nstock\n</parameter>\n"
                   "</function>\n</tool_call>";
        }
        CHECK(prompt.ends_with("<tool_call>\n<function=inventory.lookup>\n"));
        return "<parameter=item>\n8\n</parameter>\n</function>\n</tool_call>";
    }
    if (prompt.find("AGENT_RECEIPT") != std::string::npos) {
        CHECK(prompt.find("<|im_start|>tool\n") != std::string::npos);
        CHECK(prompt.find("FIRST_INSTRUCTIONS_ONLY") == std::string::npos);
        if (prompt.find("PATCH_OK") != std::string::npos) {
            CHECK(prompt.find("CALL_APPLY_PATCH") != std::string::npos);
            CHECK(prompt.find("<function=apply_patch>\n<parameter=input>\n*** Begin Patch") != std::string::npos);
        } else {
            CHECK(prompt.find("AGENT_PAIR") != std::string::npos);
            CHECK(prompt.find("<function=Write>\n<parameter=count>\n42\n</parameter>") != std::string::npos);
            const auto ok = prompt.find("AGENT_RECEIPT"), error = prompt.find("AGENT_ERROR");
            CHECK(ok < error && error != std::string::npos);
        }
        return "Received both.";
    }
    if (prompt.find("AGENT_NONE") != std::string::npos) {
        CHECK(prompt.find("<tools>") == std::string::npos);
        return "Tools disabled.";
    }
    std::string xml = "<tool_call>\n<function=Write>\n"
                      "<parameter=count>\n42\n</parameter>\n"
                      "<parameter=factor>\n0.5\n</parameter>\n"
                      "<parameter=enabled>\ntrue\n</parameter>\n"
                      "<parameter=items>\n[1,\"two\",false]\n</parameter>\n"
                      "<parameter=nested>\n{\"value\":2}\n</parameter>\n"
                      "<parameter=content>\n" + kCode + "\n</parameter>\n</function>\n</tool_call>";
    const int extra = prompt.find("AGENT_TRIPLE") != std::string::npos ? 2 :
                      prompt.find("AGENT_PAIR") != std::string::npos ? 1 : 0;
    for (int i = 0; i < extra; ++i) {
        xml += "\n<tool_call>\n<function=Status>\n</function>\n</tool_call>";
    }
    const bool named = prompt.find("AGENT_NAME") != std::string::npos;
    const bool required = prompt.find("AGENT_REQUIRED") != std::string::npos;
    if (named || required) {
        const std::string seed = named ? "<tool_call>\n<function=Write>\n" : "<tool_call>\n";
        CHECK_MSG(prompt.ends_with("</think>" + seed) || prompt.ends_with("</think>\n" + seed),
                  prompt.substr(prompt.size() > 100 ? prompt.size() - 100 : 0));
        xml.erase(0, seed.size());
    } else {
        CHECK(prompt.ends_with("<think>") || prompt.ends_with("</think>"));
    }
    return xml;
}

Value request_for(std::string_view api, std::string_view marker, bool stream) {
    const bool anthropic = api == kMessages, responses = api == kResponses;
    const auto schema = parse_json(R"({"type":"object","properties":{
        "count":{"type":["integer","null"]},"factor":{"type":"number"},
        "enabled":{"type":"boolean"},"items":{"type":"array"},"nested":{"type":"object"},
        "content":{"type":"string"}}})");
    Value tools = Value::array();
    for (std::string name : {"Write", "Status"}) {
        Value fn = Obj{{"name", name}, {"description", "Agent fixture"}};
        fn.set(anthropic ? "input_schema" : "parameters",
               name == "Write" ? schema : Value(Obj{{"type","object"},{"properties",Obj{}}}));
        if (responses) fn.set("type", "function");
        if (api == kChat) fn = Obj{{"type", "function"}, {"function", fn}};
        tools.push_back(std::move(fn));
    }
    Value request = Obj{{"model", anthropic ? kClaudeModel : "qwen4-35b-a3b"},
                        {"stream", stream}, {"tools", tools}};
    request.set(responses ? "max_output_tokens" : "max_tokens", 1024);
    if (responses) {
        request.set("input", marker);
        request.set("reasoning", Obj{{"effort", "none"}});
    } else {
        request.set("messages", Arr{Obj{{"role","user"},{"content",marker}}});
        if (anthropic) {
            request.set("system", Arr{Obj{{"type","text"},{"text","Fixture system"},
                                          {"cache_control", Obj{{"type","ephemeral"}}}}});
            request.set("thinking", Obj{{"type", "disabled"}});
        } else request.set("reasoning_effort", "none");
    }
    if (marker == "AGENT_NAME") {
        if (api == kChat) request.set("tool_choice", Obj{{"type","function"},{"function",Obj{{"name","Write"}}}});
        else request.set("tool_choice", Obj{{"type",anthropic ? "tool" : "function"},{"name","Write"}});
    } else {
        const char* choice = marker == "AGENT_REQUIRED" ? (anthropic ? "any" : "required")
                             : marker == "AGENT_NONE" ? "none" : "auto";
        request.set("tool_choice", anthropic ? Value(Obj{{"type",choice}}) : Value(choice));
    }
    return request;
}

std::vector<Value> parse_sse(const RawHttpResponse& r, bool typed) {
    CHECK(r.headers.find("text/event-stream") != std::string::npos);
    std::vector<Value> events;
    std::string_view body = r.body;
    bool done = false;
    while (!body.empty()) {
        const auto end = body.find("\n\n");
        if (end == std::string_view::npos) { CHECK(false); break; }
        auto frame = body.substr(0, end);
        body.remove_prefix(end + 2);
        std::string_view type;
        if (typed) {
            const auto nl = frame.find('\n');
            if (!frame.starts_with("event: ") || nl == frame.npos) { CHECK(false); break; }
            type = frame.substr(7, nl - 7);
            frame.remove_prefix(nl + 1);
        }
        if (!frame.starts_with("data: ")) { CHECK(false); break; }
        frame.remove_prefix(6);
        if (frame == "[DONE]") { done = true; CHECK(body.empty()); break; }
        auto event = parse_json(frame);
        if (typed) CHECK(event.get("type").as_string() == type);
        events.push_back(std::move(event));
    }
    CHECK(done != typed && !events.empty());
    return events;
}

// Act like the SDK. Consume streaming deltas and reconstruct the exact object
// that an agent would return in its next request, including thinking signatures.
Value collect_messages(const std::vector<Value>& events) {
    if (events.size() < 4) { CHECK(false); return {}; }
    CHECK(events.front().get("type").as_string() == "message_start");
    CHECK(events[1].get("type").as_string() == "ping");
    CHECK(events[events.size()-2].get("type").as_string() == "message_delta");
    CHECK(events.back().get("type").as_string() == "message_stop");
    auto message = events.front().get("message");
    CHECK(message.get("content").is_array() && message.get("content").empty());
    CHECK(message.get("stop_reason").is_null() && message.get("stop_sequence").is_null());
    auto usage = message.get("usage");
    CHECK(usage.get("output_tokens").as_int(-1) == 0);
    Value blocks = Value::array(), block;
    std::string payload, signature;
    for (size_t i = 2; i + 2 < events.size(); ++i) {
        const auto& e = events[i];
        const auto& type = e.get("type").as_string();
        if (type == "ping") continue;
        CHECK(e.get("index").as_int(-1) == static_cast<int64_t>(blocks.size()));
        if (type == "content_block_start") {
            CHECK(block.is_null());
            block = e.get("content_block");
            payload.clear();
            signature.clear();
            if (block.get("type").as_string() == "tool_use") CHECK(block.get("input").dump() == "{}");
            continue;
        }
        CHECK(block.is_object());
        const auto kind = block.get("type").as_string();
        if (type == "content_block_delta") {
            const auto& d = e.get("delta");
            if (d.get("type").as_string() == "signature_delta") {
                CHECK(kind == "thinking");
                signature += d.get("signature").as_string();
            } else {
                const auto key = kind == "tool_use" ? "partial_json" : kind;
                CHECK(d.get("type").as_string() == (kind == "tool_use" ? "input_json_delta" : kind + "_delta"));
                CHECK(d.get(key).is_string() && signature.empty());
                payload += d.get(key).as_string();
            }
        } else {
            CHECK(type == "content_block_stop");
            if (kind == "tool_use") block.set("input", parse_json(payload));
            else {
                CHECK(kind == "thinking" || kind == "text");
                block.set(kind, payload);
                if (kind == "thinking") block.set("signature", signature);
            }
            blocks.push_back(std::move(block));
            block = {};
        }
    }
    CHECK(block.is_null());
    const auto& delta = events[events.size()-2];
    message.set("content", blocks);
    message.set("stop_reason", delta.get("delta").get("stop_reason"));
    message.set("stop_sequence", delta.get("delta").get("stop_sequence"));
    usage.set("output_tokens", delta.get("usage").get("output_tokens"));
    message.set("usage", usage);
    return message;
}

Value collect_chat(const std::vector<Value>& events) {
    Value calls = Value::array();
    std::string text, finish;
    for (const auto& e : events) {
        const auto& choice = e.get("choices")[0];
        const auto& delta = choice.get("delta");
        if (choice.get("finish_reason").is_string()) finish = choice.get("finish_reason").as_string();
        text += delta.get("content").as_string();
        for (const auto& part : delta.get("tool_calls").as_array()) {
            const auto index = size_t(part.get("index").as_int(-1));
            if (part.contains("id")) {
                CHECK(index == calls.size() && part.get("type").as_string() == "function");
                calls.push_back(part);
            } else {
                if (index >= calls.size()) { CHECK(false); continue; }
                auto& call = calls.as_array_mut()[index];
                auto* fn = call.find_mut("function");
                if (!fn) { CHECK(false); continue; }
                const auto args = fn->get("arguments").as_string() + part.get("function").get("arguments").as_string();
                fn->set("arguments", args);
            }
        }
    }
    return Obj{{"choices", Arr{Obj{{"finish_reason",finish},
                                   {"message", Obj{{"tool_calls",calls},{"content",text}}}}}}};
}

Value collect_responses(const std::vector<Value>& events) {
    if (events.empty()) return {};
    CHECK(events.front().get("type").as_string() == "response.created");
    CHECK(events.back().get("type").as_string() == "response.completed");
    const auto& response = events.back().get("response");
    CHECK(events.front().get("response").get("id").as_string() == response.get("id").as_string());
    std::vector<std::string> chunks(response.get("output").size());
    size_t finished = 0;
    int64_t seq = 0;
    for (const auto& e : events) {
        CHECK(e.get("sequence_number").as_int(-1) == seq++);
        const auto& type = e.get("type").as_string();
        if (!e.contains("output_index")) continue;
        const auto i = size_t(e.get("output_index").as_int(-1));
        if (i >= chunks.size()) { CHECK(false); continue; }
        const auto& item = response.get("output")[i];
        if (type == "response.function_call_arguments.delta" || type == "response.custom_tool_call_input.delta") {
            CHECK(e.get("item_id").as_string() == item.get("id").as_string());
            chunks[i] += e.get("delta").as_string();
        } else if (type == "response.output_item.done") {
            CHECK(item.dump() == e.get("item").dump());
            if (item.get("type").as_string() == "function_call")
                CHECK(chunks[i] == item.get("arguments").as_string());
            if (item.get("type").as_string() == "custom_tool_call")
                CHECK(chunks[i] == item.get("input").as_string());
            ++finished;
        }
    }
    CHECK(finished == chunks.size());
    return response;
}

Value post(int port, const char* api, const Value& req) {
    const auto r = one_shot_http(port, "POST", api, req.dump(),
                                 std::string_view(api) == kMessages ? kClaudeHeaders : "Authorization: Bearer fixture-key\r\n");
    CHECK_MSG(r.status == 200, api + std::string(" ") + r.body.substr(0, 300));
    if (r.status != 200) return {};
    if (!req.get("stream").as_bool()) return parse_json(r.body);
    const auto events = parse_sse(r, std::string_view(api) != kChat);
    if (std::string_view(api) == kMessages) return collect_messages(events);
    if (std::string_view(api) == kChat) return collect_chat(events);
    return collect_responses(events);
}


void check_agent_calls(std::string_view api, const Value& response, size_t count, bool thinking = false) {
    const auto& choice = response.get("choices")[0];
    if (api == kMessages) {
        CHECK(response.get("id").as_string().starts_with("msg_"));
        CHECK(response.get("type").as_string() == "message" && response.get("role").as_string() == "assistant");
        CHECK(response.get("model").as_string() == kClaudeModel);
        CHECK(response.get("stop_reason").as_string() == "tool_use");
        CHECK(response.get("stop_sequence").is_null());
        CHECK(response.get("usage").get("output_tokens").as_int() > 0);
    } else if (api == kChat) {
        CHECK(choice.get("finish_reason").as_string() == "tool_calls");
    } else {
        CHECK(response.get("id").as_string().starts_with("resp_"));
        CHECK(response.get("status").as_string() == "completed");
    }
    const auto& calls = api == kMessages ? response.get("content") :
                        api == kChat ? choice.get("message").get("tool_calls") : response.get("output");
    CHECK_MSG(calls.size() == count + thinking, calls.dump());
    if (thinking) {
        CHECK(calls[0].get("type").as_string() == "thinking");
        CHECK(calls[0].get("thinking").as_string() == "Synthetic plan");
        CHECK(calls[0].get("signature").as_string() == "sf-qwen4-sig-v1");
    }
    std::set<std::string> ids;
    for (size_t i = 0; i < count; ++i) {
        const auto& call = calls[i + thinking];
        const auto& id = call.get(api == kResponses ? "call_id" : "id").as_string();
        CHECK(!id.empty() && ids.insert(id).second);
        if (api == kMessages) CHECK(id.starts_with("toolu_"));
        CHECK(call.get("type").as_string() == (api == kMessages ? "tool_use" :
                                               api == kChat ? "function" : "function_call"));
        const auto& fn = api == kChat ? call.get("function") : call;
        CHECK(fn.get("name").as_string() == (i == 0 ? "Write" : "Status"));
        auto args = api == kMessages ? fn.get("input") : parse_json(fn.get("arguments").as_string());
        if (i != 0) { CHECK(args.dump() == "{}"); continue; }
        CHECK_MSG(args.is_object() && args.size() == 6, args.dump());
        CHECK(args.get("count").is_int() && args.get("count").as_int() == 42);
        CHECK(args.get("factor").as_double() == 0.5);
        CHECK(args.get("enabled").as_bool());
        CHECK(args.get("items").dump() == R"([1,"two",false])");
        CHECK(args.get("nested").dump() == R"({"value":2})");
        CHECK_MSG(args.get("content").as_string() == kCode, args.get("content").dump());
    }
}

void check_final_text(std::string_view api, const Value& response, std::string_view expected) {
    if (api == kMessages) {
        CHECK(response.get("stop_reason").as_string() == "end_turn");
        CHECK(response.get("content").size() == 1);
        CHECK(response.get("content")[0].get("type").as_string() == "text");
        CHECK(response.get("content")[0].get("text").as_string() == expected);
    } else if (api == kChat) {
        const auto& choice = response.get("choices")[0];
        CHECK(choice.get("finish_reason").as_string() == "stop");
        CHECK(choice.get("message").get("tool_calls").empty());
        CHECK(choice.get("message").get("content").as_string() == expected);
    } else {
        CHECK(response.get("output").size() == 1);
        CHECK(response.get("output")[0].get("content")[0].get("text").as_string() == expected);
    }
}

void check_agent_loop(int port, const char* api, bool stream, const sf::Tokenizer& tok) {
    const std::string_view route = api;
    auto req = request_for(api, "AGENT_PAIR", stream);
    int64_t counted = 0;
    if (route == kMessages) {
        req.set("thinking", Obj{{"type","enabled"},{"budget_tokens",128}});
        req.set("temperature", 0.5);
        req.set("top_p", 0.75);
        req.set("top_k", 11);
        auto count = one_shot_http(port, "POST", "/v1/messages/count_tokens", req.dump(), kClaudeHeaders);
        CHECK(count.status == 200);
        counted = parse_json(count.body).get("input_tokens").as_int();
        Value chat;
        sf::FormattedPrompt fp;
        std::vector<int32_t> prompt;
        std::string err;
        CHECK_MSG(sf::Qwen4ChatFormatter::anthropic_to_chat(req, chat, err) &&
                  sf::Qwen4ChatFormatter::format_request_json(chat.dump(), true, fp, err) &&
                  sf::Qwen4ChatFormatter::encode_formatted(tok, fp, prompt, err), err);
        CHECK(counted == int64_t(prompt.size()) && counted > 0);
    }
    const auto result = post(port, api, req);
    check_agent_calls(route, result, 2, route == kMessages);

    // Return the two results out of order. The mock verifies that the next
    // prompt restores their original order from the IDs and includes history.
    if (route == kMessages) {
        const auto& usage = result.get("usage");
        CHECK(usage.get("cache_creation_input_tokens").as_int(-1) == 0);
        CHECK(usage.get("input_tokens").as_int(-1) + usage.get("cache_read_input_tokens").as_int(-1) == counted);
        if (stream) CHECK(usage.get("cache_read_input_tokens").as_int() > 0);
        const auto& blocks = result.get("content");
        req.set("thinking", Obj{{"type","disabled"}});
        req.find_mut("messages")->push_back(Obj{{"role","assistant"},{"content",blocks}});
        Arr outputs;
        outputs.push_back(Obj{{"type","tool_result"},{"tool_use_id",blocks[2].get("id")},
                              {"is_error",true},{"content","AGENT_ERROR"}});
        outputs.push_back(Obj{{"type","tool_result"},{"tool_use_id",blocks[1].get("id")},
                              {"is_error",false},{"content",Arr{Obj{{"type","text"},{"text","AGENT_RECEIPT"}}}}});
        req.find_mut("messages")->push_back(Obj{{"role","user"},{"content",outputs}});
    } else if (route == kChat) {
        const auto& calls = result.get("choices")[0].get("message").get("tool_calls");
        req.find_mut("messages")->push_back(Obj{{"role","assistant"},{"content",nullptr},{"tool_calls",calls}});
        for (int i : {1, 0}) {
            req.find_mut("messages")->push_back(Obj{{"role","tool"},{"tool_call_id",calls[i].get("id")},
                                                     {"content",i == 0 ? "AGENT_RECEIPT" : "AGENT_ERROR"}});
        }
    } else {
        req.set("previous_response_id", result.get("id"));
        Value outputs = Value::array();
        for (int i : {1, 0}) {
            outputs.push_back(Obj{{"type","function_call_output"},{"call_id",result.get("output")[i].get("call_id")},
                                  {"output",i == 0 ? "AGENT_RECEIPT" : "AGENT_ERROR"}});
        }
        req.set("input", outputs);
    }
    check_final_text(route, post(port, api, req), "Received both.");
}

void check_custom_tool(int port, bool stream) {
    Value req = Obj{{"input","CALL_APPLY_PATCH"},{"instructions","FIRST_INSTRUCTIONS_ONLY"},
                    {"stream",stream},{"reasoning",Obj{{"effort","none"}}},
                    {"tools",Arr{Obj{{"type","custom"},{"name","apply_patch"},{"description","Patch files"}}}}};
    const auto result = post(port, kResponses, req);
    const auto& item = result.get("output")[0];
    CHECK(result.get("output").size() == 1 && item.get("type").as_string() == "custom_tool_call");
    CHECK(item.get("name").as_string() == "apply_patch" && !item.get("call_id").empty());
    CHECK(item.get("input").as_string() ==
          "*** Begin Patch\n*** Update File: foo.py\n@@\n-x = 1\n+x = 2\n*** End Patch");
    Value output = Obj{{"type","custom_tool_call_output"},{"call_id",item.get("call_id")},
                       {"output","AGENT_RECEIPT PATCH_OK"}};
    Value next = Obj{{"previous_response_id",result.get("id")},{"input",Arr{output}},
                     {"stream",stream},{"reasoning",Obj{{"effort","none"}}}};
    check_final_text(kResponses, post(port,kResponses,next), "Received both.");
    // A stateless client may resend the previous output item verbatim.
    Value replay = Obj{{"input",Arr{Obj{{"role","user"},{"content","CALL_APPLY_PATCH"}},item,output}},
                       {"stream",stream},{"reasoning",Obj{{"effort","none"}}},{"store",false}};
    const auto stateless = post(port, kResponses, replay);
    check_final_text(kResponses, stateless, "Received both.");
    next.set("previous_response_id", stateless.get("id"));
    CHECK(one_shot_http(port,"POST",kResponses,next.dump()).status == 404);
}

void check_tool_discovery(int port, bool stream) {
    auto req = parse_json(R"({
        "input":"AGENT_DISCOVER","reasoning":{"effort":"none"},
        "tools":[{"type":"tool_search","execution":"client","description":"Find inventory tools",
                  "parameters":{"type":"object","properties":{"query":{"type":"string"}}}}]
    })");
    req.set("stream", stream);
    const auto discovered = post(port, kResponses, req);
    const auto& search = discovered.get("output")[0];
    CHECK(search.get("type").as_string() == "tool_search_call" && !search.get("call_id").empty());
    CHECK(search.get("execution").as_string() == "client");
    CHECK(search.get("arguments").get("query").as_string() == "stock");

    auto tools = parse_json(R"([{"type":"namespace","name":"inventory","description":"Stock",
                   "tools":[{"type":"function","name":"lookup","description":"Lookup stock",
                             "parameters":{"type":"object","properties":{"item":{"type":"integer"}}}}]}])");
    req.set("previous_response_id", discovered.get("id"));
    req.set("input", Arr{Obj{{"type","tool_search_output"},{"call_id",search.get("call_id")},
                             {"execution","client"},{"tools",tools}}});
    // The function schema comes only from tool_search_output. A caller need
    // not repeat discovered tools in the top-level declaration.
    req.set("tool_choice", Obj{{"type","function"},{"namespace","inventory"},{"name","lookup"}});
    const auto lookup = post(port, kResponses, req);
    const auto& item = lookup.get("output")[0];
    CHECK(item.get("type").as_string() == "function_call" && !item.get("call_id").empty());
    CHECK(item.get("namespace").as_string() == "inventory" && item.get("name").as_string() == "lookup");
    CHECK(parse_json(item.get("arguments").as_string()).get("item").as_int() == 8);
    Value replay = Obj{{"stream",stream},{"store",false},{"reasoning",Obj{{"effort","none"}}},
                       {"input",Arr{Obj{{"role","user"},{"content","Order lookup"}},item,
                                    Obj{{"type","function_call_output"},{"call_id",item.get("call_id")},
                                        {"output","AGENT_STOCK_OK"}}}}};
    check_final_text(kResponses, post(port,kResponses,replay), "Stock confirmed.");
}

void check_response_eviction(int port) {
    Value req = Obj{{"input","17 + 25"},{"reasoning",Obj{{"effort","none"}}}};
    // Fill the 256-entry LRU, touch its oldest item without storing a new
    // response, then force eviction of the next oldest entry.
    const Value a = post(port,kResponses,req).get("id");
    const Value b = post(port,kResponses,req).get("id");
    CHECK(!a.empty() && !b.empty() && a.as_string() != b.as_string());
    for (int i = 2; i < 256; ++i) {
        if (one_shot_http(port, "POST", kResponses, req.dump()).status != 200) {
            CHECK(false);
            return;
        }
    }
    Value touch = Obj{{"input","continue"},{"previous_response_id",a},{"store",false}};
    CHECK(one_shot_http(port,"POST",kResponses,touch.dump()).status == 200);
    CHECK(one_shot_http(port,"POST",kResponses,req.dump()).status == 200);
    CHECK(one_shot_http(port,"POST",kResponses,touch.dump()).status == 200);
    touch.set("previous_response_id", b);
    CHECK(one_shot_http(port,"POST",kResponses,touch.dump()).status == 404);
}

// Claude Code 2.1.358 disables optional features after a refused first request.
// Exercise the full beta shape directly, with no retry or feature downgrade.
void check_claude_betas(int port) {
    auto req = parse_json(R"({
        "model":"qwen4-35b-a3b","max_tokens":128,
        "betas":["claude-code-20250219","interleaved-thinking-2025-05-14",
            "context-management-2025-06-27","mid-conversation-tool-changes-2026-07-01",
            "thinking-token-count-2026-05-13","effort-2025-11-24"],
        "messages":[
            {"role":"user","content":"first question"},
            {"role":"assistant","content":[{"type":"redacted_thinking","data":"unused"},
                {"type":"text","text":"first answer"}]},
            {"role":"system","content":[{"type":"text","text":"# Environment\nWorking dir: ."}]},
            {"role":"developer","content":{"type":"input_text","text":"new instructions"}},
            {"role":"user","content":{"type":"text","text":"second question"}}],
        "tools":[{"type":"web_search_20250305","name":"web_search"},
                 {"name":"LookupPage","inputSchema":{"type":"object"}}],
        "thinking":{"type":"adaptive","display":"summarized"},
        "context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},
        "output_config":{"effort":"high"},"container":"test","mcp_servers":[],"service_tier":"auto"
    })");
    std::string headers = "anthropic-version: 2023-06-01\r\nanthropic-beta: ";
    const auto& betas = req.get("betas");
    for (size_t i = 0; i < betas.size(); ++i) {
        if (i) headers += ",";
        headers += betas[i].as_string();
    }
    headers += "\r\n";
    for (bool stream : {false, true}) {
        const std::string stamp = stream ? "2.1.358.9f0; cc_entrypoint=sdk-cli; cch=abcde;"
                                         : "2.1.358.a1b; cc_entrypoint=sdk-cli; cch=12345;";
        req.set("system", Arr{Obj{{"type","text"},{"text","x-anthropic-billing-header: cc_version=" + stamp}}});
        req.set("stream", stream);
        const auto r = one_shot_http(port, "POST", "/v1/messages?beta=true", req.dump(), headers);
        CHECK_MSG(r.status == 200, r.body.substr(0, 300));
        if (r.status != 200) return;
        const auto msg = stream ? collect_messages(parse_sse(r, true)) : parse_json(r.body);
        CHECK(msg.get("content")[0].get("type").as_string() == "thinking");
        const auto count = one_shot_http(port, "POST", "/v1/messages/count_tokens?beta=true", req.dump(), headers);
        CHECK_MSG(count.status == 200, count.body);
        const auto total = parse_json(count.body).get("input_tokens").as_int();
        const auto& usage = msg.get("usage");
        const auto cached = usage.get("cache_read_input_tokens").as_int(-1);
        CHECK(usage.get("cache_creation_input_tokens").as_int(-1) == 0);
        CHECK(usage.get("output_tokens").as_int() > 0);
        CHECK(total > 0 && cached >= 0 && usage.get("input_tokens").as_int(-1) + cached == total);
        // Identical input apart from the volatile header. The mock caches whole 8-token blocks.
        if (stream) CHECK(cached == std::min(total - 1, total / 8 * 8));
    }
    req.set("thinking", Obj{{"type","enabled"},{"display","omitted"},{"budget_tokens",64}});
    req.set("context_management", parse_json(R"({"edits":[{"type":"clear_thinking_20251015",
        "keep":{"type":"thinking_turns","value":1}}]})"));
    req.set("tools", Arr{Obj{{"type","web_search_20250305"},{"name","web_search"}}});
    req.set("tool_choice", Obj{{"type","tool"},{"name","web_search"}});
    const auto omitted = one_shot_http(port, "POST", kMessages, req.dump(), headers);
    CHECK_MSG(omitted.status == 200, omitted.body.substr(0, 300));
    CHECK(omitted.body.find("Analyzing step") == std::string::npos);
}

void test_agent_protocols(int port, const sf::Tokenizer& tok) {
    check_claude_betas(port);
    auto log = one_shot_http(port, "POST", "/api/event_logging/batch", R"({"events":[]})", kClaudeHeaders);
    CHECK(log.status == 200 && parse_json(log.body).dump() == "{}");
    auto missing = one_shot_http(port, "POST", kResponses, R"({"previous_response_id":"resp_missing","input":"next"})");
    CHECK(missing.status == 404);
    for (bool stream : {false, true}) {
        for (const char* api : {kMessages, kChat, kResponses}) {
            check_agent_loop(port, api, stream, tok);
            check_agent_calls(api, post(port,api,request_for(api,"AGENT_TRIPLE",stream)), 3);
            for (const char* mode : {"AGENT_REQUIRED", "AGENT_NAME", "AGENT_SINGLE"}) {
                check_agent_calls(api, post(port,api,request_for(api,mode,stream)), 1);
            }
            check_final_text(api, post(port,api,request_for(api,"AGENT_NONE",stream)), "Tools disabled.");
            auto req = request_for(api, "AGENT_PAIR", stream);
            if (std::string_view(api) == kMessages)
                req.set("tool_choice", Obj{{"type","auto"},{"disable_parallel_tool_use",true}});
            else req.set("parallel_tool_calls", false);
            check_agent_calls(api, post(port,api,req), 1);
        }
        check_custom_tool(port, stream);
        check_tool_discovery(port, stream);

        Value req = Obj{{"model",kClaudeModel},{"stream",stream},{"thinking",Obj{{"type","disabled"}}},
                        {"max_tokens",32},{"stop_sequences",Arr{"STOP_HERE"}},
                        {"messages",Arr{Obj{{"role","user"},{"content","TRIGGER_STOP_SEQ"}}}}};
        auto stopped = post(port, kMessages, req);
        CHECK(stopped.get("stop_reason").as_string() == "stop_sequence");
        CHECK(stopped.get("stop_sequence").as_string() == "STOP_HERE");
        CHECK(stopped.get("content")[0].get("text").as_string() == "Alpha Beta ");
        req.set("max_tokens", 1);
        CHECK(post(port,kMessages,req).get("stop_reason").as_string() == "max_tokens");

        req.set("messages", Arr{Obj{{"role","user"},{"content","RUNAWAY_THINK"}}});
        req.set("thinking", Obj{{"type","enabled"},{"budget_tokens",6}});
        req.set("max_tokens", 48);
        const auto budget = post(port, kMessages, req);
        CHECK(budget.get("content")[0].get("type").as_string() == "thinking");
        CHECK(budget.get("content")[1].get("type").as_string() == "text");
    }

    // Concurrent requests interleave all wire formats and independently indexed
    // deltas. Reuse the same tokenizer, handlers and immutable test inputs.
    constexpr int clients = 32;
    std::barrier start(clients);
    std::vector<std::thread> threads;
    const char* apis[] = {kMessages, kChat, kResponses};
    for (int i = 0; i < clients; ++i) {
        threads.emplace_back([&, api = apis[i % 3]] {
            auto request = request_for(api, "AGENT_PAIR", true);
            start.arrive_and_wait();
            check_agent_calls(api, post(port,api,request), 2);
        });
    }
    for (auto& thread : threads) thread.join();
    check_response_eviction(port);
}

#include "round5_http.hpp"

} // namespace

#include "round5_constraints.hpp"

int main() {
    sf::Tokenizer tok;
    std::string err;
    const auto* pack_path = sf::default_model_path();
    if (!tok.load_from_pack(pack_path, err)) {
        std::fprintf(stderr, "Failed to load tokenizer from %s: %s\n", pack_path, err.c_str());
        return 1;
    }

    test_round5_constraints(tok);

    // Deterministic zero-GPU mock backend that tokenizes scripted responses using real Qwen4 token IDs!
    std::mutex prefix_mu;
    std::vector<std::vector<int32_t>> cached_prefixes;
    std::atomic<uint64_t> backend_calls{0};

    std::atomic<bool> mock_waiting=false;
    sf::ServerBackend backend{};
    backend.max_context = 1048576;
    backend.max_running = 32;
    backend.clear_prefix_cache = [&]() {
        std::lock_guard<std::mutex> lk(prefix_mu);
        cached_prefixes.clear();
    };
    backend.stats = [&]() {
        sf::EngineStats st{};
        st.loaded = true;
        st.model_alias = "qwen4-35b-a3b";
        st.max_context = 1048576;
        st.kv_pages_total = 16832;
        st.kv_capacity_tokens = st.kv_pages_total * 64;
        st.max_running = 32;
        st.load_time_ms = 618.4;
        st.model_mapped_gib = 20.81;
        st.gpu_workspace_gib = 0.75;
        st.kv_pool_gib = 2.50;
        st.captured_target_graphs = 6;
        st.captured_dflash2_graphs = 6;
        st.mean_accepted_len = 3.85;
        st.total_requests = backend_calls.load();
        return st;
    };
    backend.generate = [&](const sf::GenerateRequest& greq) -> sf::GenerateResult {
        ++backend_calls;
        sf::GenerateResult res{};
        res.ok = true;
        res.prompt_tokens = static_cast<int32_t>(greq.prompt_tokens.size());

        // Compute longest shared prefix match (aligned to 8-token mock blocks)
        int32_t best_match = 0;
        {
            std::lock_guard<std::mutex> lk(prefix_mu);
            for (const auto& prev : cached_prefixes) {
                size_t m = 0;
                const size_t lim = std::min(prev.size(), greq.prompt_tokens.size());
                while (m < lim && prev[m] == greq.prompt_tokens[m]) ++m;
                best_match = std::max(best_match, static_cast<int32_t>((m / 8) * 8));
            }
            if (cached_prefixes.size() > 64) cached_prefixes.erase(cached_prefixes.begin());
            cached_prefixes.push_back(greq.prompt_tokens);
        }
        res.cached_prefix_tokens = std::min(best_match, std::max<int32_t>(0, res.prompt_tokens - 1));
        res.prefilled_tokens = res.prompt_tokens - res.cached_prefix_tokens;

        const std::string prompt_text = tok.decode(greq.prompt_tokens, /*skip_special=*/false);
        const bool thinking_open =
            (prompt_text.size() >= 7 && prompt_text.substr(prompt_text.size() - 7) == "<think>");

        if(prompt_text.find("INTERVENTION_TEST")!=std::string::npos) {
            mock_waiting=true;
            CHECK(greq.answer_now!=nullptr);
            for(int i=0;i<500 && greq.answer_now && !greq.answer_now->load();++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            CHECK(greq.answer_now && greq.answer_now->load());
        }
        std::string reply_markup;
        const bool agent = prompt_text.find("AGENT_") != std::string::npos;
        if (agent) {
            if (thinking_open) {
                CHECK(greq.sampling.temperature == 0.5f && greq.sampling.top_p == 0.75f);
                CHECK(greq.sampling.top_k == 11);
            }
            reply_markup = agent_output(prompt_text);
        } else if (prompt_text.find("17 + 25") != std::string::npos) {
            reply_markup = "42";
        } else if (prompt_text.find("(347 * 29)") != std::string::npos) {
            reply_markup = "9676";
        } else if (prompt_text.find("longest_unique_sublen") != std::string::npos) {
            reply_markup =
                "def longest_unique_sublen(s: str) -> int:\n"
                "    seen = {}\n"
                "    left = best = 0\n"
                "    for i, c in enumerate(s):\n"
                "        if c in seen and seen[c] >= left:\n"
                "            left = seen[c] + 1\n"
                "        seen[c] = i\n"
                "        best = max(best, i - left + 1)\n"
                "    return best\n";
        } else if (prompt_text.find("Who sits in seat 2?") != std::string::npos) {
            reply_markup = "Bob";
        } else if (prompt_text.find("vault verification token for Node-17") != std::string::npos) {
            reply_markup = "BLACKWELL-SPARK-73941-OMEGA";
        } else if (prompt_text.find("CALL_WEATHER_TOOL") != std::string::npos) {
            reply_markup =
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n"
                "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        } else if (prompt_text.find("CALL_APPLY_PATCH") != std::string::npos) {
            reply_markup =
                "<tool_call>\n<function=apply_patch>\n<parameter=input>\n"
                "*** Begin Patch\n*** Update File: foo.py\n@@\n-x = 1\n+x = 2\n*** End Patch\n"
                "</parameter>\n</function>\n</tool_call>";
        } else if (prompt_text.find("RUNAWAY_THINK") != std::string::npos && thinking_open) {
            reply_markup =
                "Step 1 thinking deeply about numbers and invariants and still pondering forever without closing...";
        } else if (prompt_text.find("TRIGGER_STOP_SEQ") != std::string::npos) {
            reply_markup = "Alpha Beta STOP_HERE Gamma Delta";
        } else {
            reply_markup = "Unified LPDDR5X memory delivers high-bandwidth zero-copy Tensor Core execution.";
        }

        if (thinking_open && prompt_text.find("RUNAWAY_THINK") == std::string::npos) {
            reply_markup = (agent ? "Synthetic plan</think>\n\n" :
                                    "Analyzing step by step.\n</think>Final answer: ") + reply_markup;
        }

        std::vector<int32_t> out_ids;
        std::string terr;
        tok.encode(reply_markup, /*parse_special=*/true, out_ids, terr);
        out_ids.push_back(sf::kImEndId);

        res.prefill_ms = 1.5;
        res.ttft_ms = 1.5;
        bool cancelled = false;
        int32_t emitted = 0;

        for (size_t i = 0; i < out_ids.size() && emitted < greq.max_new_tokens; ++i) {
            const int32_t tid = out_ids[i];
            bool is_stop = false;
            if (!greq.ignore_eos) {
                for (int32_t s : greq.stop_token_ids) {
                    if (tid == s) {
                        is_stop = true;
                        break;
                    }
                }
            }
            if (is_stop && !greq.emit_stop_token) {
                if (greq.stream_cb) {
                    sf::TokenEvent ev{};
                    ev.cached_prefix_tokens = res.cached_prefix_tokens;
                    ev.token_id = tid;
                    ev.output_index = emitted;
                    ev.is_first_token = (emitted == 0);
                    ev.is_stop_token = true;
                    greq.stream_cb(ev);
                }
                res.finish_reason = "stop";
                break;
            }
            res.output_tokens.push_back(tid);
            ++emitted;
            if (greq.stream_cb) {
                sf::TokenEvent ev{};
                ev.cached_prefix_tokens = res.cached_prefix_tokens;
                ev.token_id = tid;
                ev.output_index = emitted - 1;
                ev.is_first_token = (emitted == 1);
                ev.is_stop_token = false;
                ev.source = (emitted % 3 == 0) ? sf::TokenSource::Suffix : sf::TokenSource::DFlash;
                if (!greq.stream_cb(ev)) {
                    cancelled = true;
                    res.finish_reason = "cancelled";
                    break;
                }
            }
            if (emitted >= greq.max_new_tokens) {
                res.finish_reason = "length";
                break;
            }
        }

        res.generated_tokens = emitted;
        res.decode_steps = std::max(1, (emitted + 2) / 3);
        res.draft_depth_offered = static_cast<int64_t>(res.decode_steps) * 4;
        res.draft_accepted = std::max<int64_t>(0, emitted - res.decode_steps);
        res.dflash2_accepted = res.draft_accepted;
        res.decode_ms = std::max(0.5, static_cast<double>(emitted) * 0.2);
        res.total_ms = res.ttft_ms + res.decode_ms;
        res.prefill_tok_per_s = static_cast<double>(res.prompt_tokens) * 1000.0 / res.prefill_ms;
        res.decode_tok_per_s = static_cast<double>(std::max(1, emitted - 1)) * 1000.0 / res.decode_ms;
        res.mean_accepted_len = static_cast<double>(std::max(1, emitted)) / static_cast<double>(res.decode_steps);
        res.acceptance_rate = (res.draft_depth_offered > 0)
                                  ? static_cast<double>(res.draft_accepted) / static_cast<double>(res.draft_depth_offered)
                                  : 0.0;
        if (!cancelled && res.finish_reason.empty()) res.finish_reason = "stop";
        return res;
    };

    sf::ServerConfig scfg{};
    scfg.host = "127.0.0.1";
    scfg.port = 0; // Ephemeral port
    scfg.model_alias = "qwen4-35b-a3b";
    scfg.worker_threads = 36;
    scfg.log_requests = false;
    scfg.read_codex_reasoning_file = false;

    sf::HttpServer srv(scfg, &tok, backend);
    CHECK_MSG(srv.start(&err), err);
    const int port = srv.bound_port();
    CHECK(port > 0);
    std::printf("=== Testing sf::HttpServer on 127.0.0.1:%d ===\n", port);

    // 1. Health, Root Status, Metrics, Models, CORS
    {
        auto h = one_shot_http(port, "GET", "/health");
        CHECK(h.status == 200);
        sf::json::Value hj;
        CHECK(sf::json::parse(h.body, hj));
        CHECK(hj.get("kv_pages_total").as_int() == 16832);
        CHECK(hj.get("kv_capacity_tokens").as_int() == 16832 * 64);
        CHECK(hj.get("loaded").as_bool() == true);
        CHECK(hj.get("model").as_string() == "qwen4-35b-a3b");

        auto root = one_shot_http(port, "GET", "/v1/status");
        CHECK(root.status == 200);
        sf::json::Value rj;
        CHECK(sf::json::parse(root.body, rj));
        CHECK(rj.get("server").as_string() == "superfast-blackwell");

        auto met = one_shot_http(port, "GET", "/metrics");
        CHECK(met.status == 200);
        sf::json::Value mj;
        CHECK(sf::json::parse(met.body, mj));
        CHECK(mj.get("kv_pages_total").as_int() == 16832);
        CHECK(mj.get("kv_capacity_tokens").as_int() == 16832 * 64);
        CHECK(mj.get("history").get("tok_s").is_array());
        CHECK(mj.get("hardware").get("gpus").is_array());

        auto mods = one_shot_http(port, "GET", "/v1/models");
        CHECK(mods.status == 200);
        sf::json::Value modj;
        CHECK(sf::json::parse(mods.body, modj));
        CHECK(modj.get("data")[0].get("id").as_string() == "qwen4-35b-a3b");

        auto opt = one_shot_http(port, "OPTIONS", "/v1/chat/completions");
        CHECK(opt.status == 204);
    }

    // 2. Tokenize / Detokenize / Apply-Template
    {
        auto tr = one_shot_http(port, "POST", "/tokenize", R"({"content":"Hello Qwen4 Blackwell!"})");
        CHECK(tr.status == 200);
        sf::json::Value tj;
        CHECK(sf::json::parse(tr.body, tj));
        CHECK(tj.get("count").as_int() > 0);

        sf::json::Value det_req = sf::json::Value::object();
        det_req.set("tokens", tj.get("tokens"));
        auto dr = one_shot_http(port, "POST", "/detokenize", det_req.dump());
        CHECK(dr.status == 200);
        sf::json::Value dj;
        CHECK(sf::json::parse(dr.body, dj));
        CHECK(dj.get("content").as_string() == "Hello Qwen4 Blackwell!");

        auto ar = one_shot_http(
            port, "POST", "/apply-template",
            R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none"})");
        CHECK(ar.status == 200);
        sf::json::Value aj;
        CHECK(sf::json::parse(ar.body, aj));
        CHECK(aj.get("effective_effort").as_string() == "off");
        CHECK(aj.get("thinking_enabled").as_bool() == false);
    }

    // 3. Chat Completions: Reasoning separation, Tool calls (JSON & SSE), Stop strings, Thinking budget wrap-up
    {
        // (a) Non-streaming with reasoning_effort="high"
        auto cr = one_shot_http(
            port, "POST", "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 17 + 25?"}],"reasoning_effort":"high","max_tokens":64})");
        CHECK(cr.status == 200);
        sf::json::Value cj;
        CHECK(sf::json::parse(cr.body, cj));
        const auto& msg = cj.get("choices")[0].get("message");
        CHECK(msg.get("reasoning_content").as_string().find("Analyzing step by step.") != std::string::npos);
        CHECK(msg.get("content").as_string().find("42") != std::string::npos);

        // (b) Streaming tool call (`CALL_WEATHER_TOOL`)
        auto tcr = one_shot_http(
            port, "POST", "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","stream":true,"reasoning_effort":"none","tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}],"messages":[{"role":"user","content":"CALL_WEATHER_TOOL"}]})");
        CHECK(tcr.status == 200);
        CHECK(tcr.body.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
        CHECK(tcr.body.find("\"name\":\"get_weather\"") != std::string::npos);
        CHECK(tcr.body.find("data: [DONE]") != std::string::npos);

        // (c) Stop sequence trimming (`TRIGGER_STOP_SEQ`)
        auto sr = one_shot_http(
            port, "POST", "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","reasoning_effort":"none","stop":["STOP_HERE"],"messages":[{"role":"user","content":"TRIGGER_STOP_SEQ"}]})");
        CHECK(sr.status == 200);
        sf::json::Value sj;
        CHECK(sf::json::parse(sr.body, sj));
        std::string scont = sj.get("choices")[0].get("message").get("content").as_string();
        CHECK(scont == "Alpha Beta ");

        // (d) Thinking budget 2-pass auto-wrap-up (`RUNAWAY_THINK` with `thinking_budget: 6`, `max_tokens: 48`)
        auto br = one_shot_http(
            port, "POST", "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","reasoning_effort":"high","thinking_budget":6,"max_tokens":48,"messages":[{"role":"user","content":"RUNAWAY_THINK"}]})");
        CHECK(br.status == 200);
        sf::json::Value bj;
        CHECK(sf::json::parse(br.body, bj));
        CHECK(!bj.get("choices")[0].get("message").get("reasoning_content").as_string().empty());
        CHECK(!bj.get("choices")[0].get("message").get("content").as_string().empty());
    }

    // 4. HTTP/1.1 Keep-Alive Reuse Across Chunked SSE + JSON + Expect: 100-continue on ONE TCP Socket
    {
        int kfd = open_local_socket(port);
        CHECK(kfd >= 0);
        std::string leftover;
        RawHttpResponse r1, r2, r3;

        CHECK(send_and_read_http(
            kfd, "POST", "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","stream":true,"reasoning_effort":"none","messages":[{"role":"user","content":"17 + 25"}]})",
            /*keep_alive=*/true, leftover, r1, "Expect: 100-continue\r\n"));
        CHECK(r1.status == 200);
        CHECK(r1.body.find("\"content\":\"4\"") != std::string::npos);
        CHECK(r1.body.find("\"content\":\"2\"") != std::string::npos);

        CHECK(send_and_read_http(
            kfd, "POST", "/v1/completions",
            R"({"model":"qwen4-35b-a3b","prompt":"def add(a, b):","suffix":"    return res","max_tokens":16})",
            /*keep_alive=*/true, leftover, r2));
        CHECK(r2.status == 200);

        CHECK(send_and_read_http(kfd, "GET", "/api/monitor", "", /*keep_alive=*/false, leftover, r3));
        CHECK(r3.status == 200);
        sf::json::Value monj;
        CHECK(sf::json::parse(r3.body, monj));
        CHECK(monj.get("requests").size() >= 5);
        std::string latest_id = monj.get("requests")[monj.get("requests").size() - 1].get("id").as_string();
        ::close(kfd);

        auto det = one_shot_http(port, "GET", "/api/monitor?id=" + latest_id);
        CHECK(det.status == 200);
        sf::json::Value detj;
        CHECK(sf::json::parse(det.body, detj));
        CHECK(detj.contains("output"));
    }

    {
        for (const auto& body : {
            R"({"input":"hi","reasoning":{"summary":"invalid"}})",
            R"({"input":[{"type":"context_compaction"}]})",
            R"({"input":"hi","logit_bias":{"248320":1}})",
            R"({"input":"hi","logit_bias":{"1":101}})",
            R"({"input":"hi","grammar":"root ::= unknown"})",
            R"({"input":"hi","xtc_probability":1.1})",
            R"({"input":"hi","text":{"format":{"type":"json_schema"}}})"}) {
            CHECK(one_shot_http(port,"POST","/v1/responses",body).status==400);
        }
        auto raw=one_shot_http(port,"POST","/v1/responses",
            R"({"stream":true,"reasoning":{"effort":"high"},"input":[{"type":"compaction"},{"type":"message","role":"user","content":"17 + 25"}]})");
        CHECK(raw.status==200);
        CHECK(raw.body.find("event: response.reasoning_text.delta")!=std::string::npos);
        CHECK(raw.body.find("response.reasoning_summary")==std::string::npos);
    }

    // 5. OpenAI Responses API (`/v1/responses`) for Codex TUI (Streaming SSE + Custom `apply_patch` Tool)
    {
        auto rr = one_shot_http(
            port, "POST", "/v1/responses",
            R"({"model":"qwen4-35b-a3b","stream":true,"reasoning":{"effort":"high","summary":"auto"},"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"17 + 25"}]}]})");
        CHECK(rr.status == 200);
        CHECK(rr.body.find("event: response.created") != std::string::npos);
        CHECK(rr.body.find("event: response.reasoning_summary_text.delta") != std::string::npos);
        CHECK(rr.body.find("event: response.output_text.delta") != std::string::npos);
        CHECK(rr.body.find("event: response.completed") != std::string::npos);

        // Custom tool `apply_patch` unwrapping
        auto pr = one_shot_http(
            port, "POST", "/v1/responses",
            R"({"model":"qwen4-35b-a3b","stream":false,"reasoning":{"effort":"none"},"tools":[{"type":"custom","name":"apply_patch","description":"Patch files"}],"input":"CALL_APPLY_PATCH"})");
        CHECK(pr.status == 200);
        sf::json::Value pj;
        CHECK(sf::json::parse(pr.body, pj));
        bool found_custom = false;
        for (const auto& item : pj.get("output").as_array()) {
            if (item.get("type").as_string() == "custom_tool_call" &&
                item.get("name").as_string() == "apply_patch" &&
                item.get("input").as_string().find("*** Begin Patch") != std::string::npos) {
                found_custom = true;
            }
        }
        CHECK_MSG(found_custom, pr.body);
    }

    // Exercise the benchmark HTTP client against the mock server.
    {
        std::string cmd =
            "python3 -B bench/bench_compare.py "
            "--mode http --url http://127.0.0.1:" + std::to_string(port) +
            " --model qwen4-35b-a3b --prefill-lengths 256,1024 --concurrencies 1,8,32 "
            "--concurrent-max-tokens 24 --decode-scale 0.05 --needle-tokens 512 >/dev/null";
        int rc = std::system(cmd.c_str());
        CHECK_MSG(rc == 0, "bench/bench_compare.py --mode http returned non-zero rc=" + std::to_string(rc));
    }

    test_agent_protocols(port, tok);
    test_console_api(port);
    test_live_interrupt(port,mock_waiting);
    srv.stop();
    CHECK(!srv.is_running());

    scfg.api_key = "fixture-key";
    scfg.worker_threads = 2;
    sf::HttpServer protected_server(scfg, &tok, backend);
    CHECK_MSG(protected_server.start(&err), err);
    const int key_port = protected_server.bound_port();
    const auto before_count = backend_calls.load();
    const auto count = [&](const std::string& headers) {
        return one_shot_http(key_port, "POST", "/v1/messages/count_tokens",
                             R"({"messages":[{"role":"user","content":"count"}]})", headers);
    };
    CHECK(count("").status == 401);
    CHECK(count("x-api-key: wrong\r\n").status == 401);
    CHECK(count("x-api-key: fixture-key\r\n").status == 200);
    CHECK(count("Authorization: Bearer fixture-key\r\n").status == 200);
    CHECK(backend_calls.load() == before_count);
    CHECK(one_shot_http(key_port,"GET","/v1/models").status==401);
    for(auto path:{"/docs","/redoc","/openapi.json","/health"}) CHECK(one_shot_http(key_port,"GET",path).status==200);
    protected_server.stop();
    test_split_and_persistence(tok,backend);
    test_startup_control(tok,backend);

    std::printf("\n=== HTTP SERVER INTEGRATION SUMMARY: %d / %d checks PASSED (%d failures) ===\n",
                g_checks - g_failures, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
