#pragma once
// CPU-only scripted backend. Reuse the production request formatter, token
// callbacks and stream parser so tests exercise exactly the HTTP wire protocol.
#include "sf_server.hpp"
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>

namespace sf {
namespace mock {

inline std::string render_reply(const json::Value& entry) {
    if (entry.is_string()) return entry.as_string();
    if (!entry.is_object()) throw std::runtime_error("--script expected a string or assistant message");
    std::string out;
    if (entry.get("reasoning_content").is_string())
        out = entry.get("reasoning_content").as_string() + "</think>\n\n";
    const auto& text = entry.get("text").is_string() ? entry.get("text") : entry.get("content");
    const auto& calls = entry.get("tool_calls");
    if (!text.is_string() && (!calls.is_array() || calls.as_array().empty()))
        throw std::runtime_error("--script missing text, content or tool_calls");
    if (text.is_string()) out += text.as_string();
    for (const auto& call : calls.as_array()) {
        const auto& fn = call.get("function").is_object() ? call.get("function") : call;
        const auto& name = fn.get("name").as_string();
        if (name.empty()) throw std::runtime_error("--script tool requires a name");
        json::Value args = fn.get("arguments");
        if (args.is_string()) {
            auto s = args.as_string();
            if (!json::parse(s, args)) throw std::runtime_error("--script invalid tool arguments");
        }
        if (!args.is_null() && !args.is_object()) throw std::runtime_error("--script expected argument object");
        out += "<tool_call>\n<function=" + name + ">\n";
        for (const auto& [k, v] : args.as_object()) {
            out += "<parameter=" + k + ">\n";
            out += v.is_string() ? v.as_string() : v.dump();
            out += "\n</parameter>\n";
        }
        out += "</function>\n</tool_call>";
    }
    return out;
}

inline std::vector<std::string> read_scripts(const std::vector<std::string>& scripts) {
    if (scripts.empty()) return {"Thinking about it.</think>\n\nHello from the mock engine."};
    std::vector<std::string> replies;
    for (const auto& arg : scripts) {
        // Bare literals follow Basalt's repeatable --script. @path requires a file.
        std::error_code ec;
        bool required = arg.starts_with('@');
        std::filesystem::path path = required ? arg.substr(1) : arg;
        if (!std::filesystem::is_regular_file(path, ec)) {
            if (required) throw std::runtime_error("--script file not found");
            replies.push_back(arg);
            continue;
        }
        auto size = std::filesystem::file_size(path, ec);
        if (ec || size > (16u << 20)) throw std::runtime_error("--script file exceeds 16 MiB or cannot be read");
        std::string data(size, '\0');
        std::ifstream f(path, std::ios::binary);
        if (!f.read(data.data(), size)) throw std::runtime_error("--script file read failed");
        if (path.extension() != ".json") {
            replies.push_back(std::move(data));
            continue;
        }
        json::Value root;
        std::string err;
        if (!json::parse(data, root, &err)) throw std::runtime_error("--script invalid JSON: " + err);
        const auto& list = root.get("responses").is_array() ? root.get("responses") : root;
        if (list.is_array()) {
            if (list.as_array().empty()) throw std::runtime_error("--script empty reply list");
            for (const auto& entry : list.as_array()) replies.push_back(render_reply(entry));
        } else {
            replies.push_back(render_reply(list));
        }
    }
    return replies;
}

struct State {
    std::mutex mutex;
    std::condition_variable available;
    std::vector<uint8_t> busy;
    uint64_t admitted = 0;
    std::vector<std::string> replies;
    EngineStats stats;

    void select(const EngineConfig& model) {
        stats.model_alias = model.model_alias;
        stats.max_context = model.max_context;
        stats.max_running = std::max(1, model.max_running);
        busy.assign(stats.max_running, 0);
        stats.loaded = true;
    }

    GenerateResult generate(const Tokenizer& tok, const GenerateRequest& req) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        auto elapsed = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
        GenerateResult res;
        res.prompt_tokens = res.prefilled_tokens = int32_t(req.prompt_tokens.size());
        std::unique_lock lock(mutex);
        if (!stats.loaded) {
            res.finish_reason = "error";
            res.error_message = "mock engine is unloaded";
            return res;
        }
        auto ticket = stats.total_requests++;
        auto index = std::min<size_t>(ticket, replies.size() - 1);
        res.request_id = req.request_id ? req.request_id : stats.total_requests;
        ++stats.in_flight_requests;
        available.wait(lock, [&] {
            return admitted == ticket && stats.active_decode_slots < stats.max_running;
        });
        ++admitted;
        ++stats.active_decode_slots;
        int slot = int(std::find(busy.begin(), busy.end(), 0) - busy.begin());
        busy[slot] = 1;
        lock.unlock();
        available.notify_all();
        struct Completion {
            State& state;
            GenerateResult& res;
            int slot;
            ~Completion() {
                std::lock_guard guard(state.mutex);
                auto& st = state.stats;
                state.busy[slot] = 0;
                --st.in_flight_requests;
                --st.active_decode_slots;
                st.total_prompt_tokens += res.prompt_tokens;
                st.total_generated_tokens += res.generated_tokens;
                st.total_decode_steps += res.decode_steps;
                state.available.notify_all();
            }
        } completion{*this, res, slot};

        res.queue_wait_ms = elapsed();
        if (req.on_prefill) req.on_prefill(slot, res.prompt_tokens);
        std::string text = replies[index];
        // A forced tool choice may have already primed the assistant prefix.
        if (text.starts_with("<tool_call>") && !req.prompt_tokens.empty()) {
            auto n = std::min(req.prompt_tokens.size(), text.size());
            auto tail = tok.decode(req.prompt_tokens.data() + req.prompt_tokens.size() - n, n);
            auto pos = tail.rfind("<tool_call>");
            if (pos != std::string::npos && text.starts_with(tail.substr(pos))) text.erase(0, tail.size() - pos);
        }
        if (req.thinking && text.find("</think>") == std::string::npos && !text.starts_with("<think>"))
            text.insert(0, "</think>");
        if (!req.thinking && text.find("</think>") != std::string::npos) {
            text.erase(0, text.find("</think>") + 8);
            if (text.starts_with("\n\n")) text.erase(0, 2);
        }
        std::vector<int32_t> ids;
        if (!tok.encode(text, true, ids, res.error_message)) {
            res.finish_reason = "error";
            return res;
        }
        res.ok = true;
        res.finish_reason = "stop"; // script exhaustion is an implicit end of turn
        res.ttft_ms = elapsed();
        res.prefill_ms = res.ttft_ms - res.queue_wait_ms;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (res.generated_tokens >= req.max_new_tokens) {
                res.finish_reason = "length";
                break;
            }
            int32_t id = ids[i];
            int32_t forced = req.guard ? req.guard(res.output_tokens, req.max_new_tokens) : -1;
            if (req.thinking && req.answer_now && req.answer_now->exchange(false)) forced = kThinkCloseId;
            if (forced == kThinkCloseId) {
                auto end = std::find(ids.begin() + i, ids.end(), kThinkCloseId);
                if (end != ids.end()) i = size_t(end - ids.begin());
            }
            if (forced >= 0) id = forced;
            TokenEvent event;
            event.is_stop_token = !req.ignore_eos && (Tokenizer::is_qwen4_stop_token(id) ||
                std::find(req.stop_token_ids.begin(), req.stop_token_ids.end(), id) != req.stop_token_ids.end());
            if (event.is_stop_token && !req.emit_stop_token) break;
            event.token_id = id;
            event.output_index = res.generated_tokens++;
            event.is_first_token = event.output_index == 0;
            event.seq_pos = res.prompt_tokens + event.output_index;
            res.output_tokens.push_back(id);
            if (req.sampling.logprobs >= 0) res.output_logprobs.push_back(0);
            if (req.sampling.logprobs > 0) {
                event.top_logprobs.push_back({id, 0});
                res.output_top_logprobs.push_back(event.top_logprobs);
            }
            if ((req.stream_cb && !req.stream_cb(event)) || (req.on_token && !req.on_token(id))) {
                res.finish_reason = "cancelled";
                break;
            }
            if (event.is_stop_token) break;
        }
        res.total_ms = elapsed();
        res.decode_ms = res.total_ms - res.ttft_ms;
        res.decode_steps = std::max(0, res.generated_tokens - 1);
        if (res.prefill_ms > 0) res.prefill_tok_per_s = 1000.0 * res.prompt_tokens / res.prefill_ms;
        if (res.decode_ms > 0) res.decode_tok_per_s = 1000.0 * res.decode_steps / res.decode_ms;
        return res;
    }
};

} // namespace mock

inline ServerBackend make_mock_backend(const Tokenizer& tok, const EngineConfig& cfg,
                                       const std::vector<std::string>& scripts,
                                       const std::vector<ServerModel>& registry = {}) {
    auto state = std::make_shared<mock::State>();
    state->replies = mock::read_scripts(scripts);
    state->select(cfg);
    auto& st = state->stats;
    st.architecture = "mock";
    st.vocab_size = int32_t(tok.vocab_size());
    ServerBackend backend;
    backend.max_context = st.max_context;
    backend.max_running = st.max_running;
    backend.reserve_mib = cfg.vram_reserve_mib;
    backend.generate = [state, &tok](const GenerateRequest& req) { return state->generate(tok, req); };
    backend.stats = [state] { std::lock_guard lock(state->mutex); return state->stats; };
    backend.clear_prefix_cache = [] {};
    backend.note_preparing = [](int) {};
    backend.unload = [state] { std::lock_guard lock(state->mutex); state->stats.loaded = false; };
    backend.reload = [state](int, std::string&) {
        std::lock_guard lock(state->mutex);
        state->stats.loaded = true;
        return true;
    };
    // Snapshot the registry. The HTTP server drains every borrower before a
    // switch. The script cursor remains global across sleep and model changes.
    backend.load_model = [state, registry, cfg](size_t index, int, std::string& err) {
        std::lock_guard lock(state->mutex);
        if (registry.empty() ? index != 0 : index >= registry.size()) {
            err = "unknown mock model";
            return false;
        }
        if (state->stats.in_flight_requests) {
            err = "mock engine is busy";
            return false;
        }
        state->select(registry.empty() ? cfg : registry[index].engine);
        return true;
    };
    return backend;
}

} // namespace sf
