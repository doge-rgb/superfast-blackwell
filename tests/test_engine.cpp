// ============================================================================
// tests/test_engine.cpp — End-to-End 35B-A3B Engine, CUDA-Graph Forward Pass,
//   Lossless Hybrid Speculative Tree Verification (Greedy + Coupled Gumbel-Max),
//   Multi-Tier Prefix Checkpoint Cache, and Continuous Multi-Stream Batching
//   Verification Suite (`sm_121a` Grace-Blackwell)
//
// ============================================================================

#include "sf_config.h"
#include "sf_engine.hpp"
#include "sf_pack.hpp"
#include "sf_paths.hpp"
#include "../src/engine/prefix_cache.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

// Exact Qwen4-35B-A3B ChatML + BPE prompt fixtures (`reasoning_effort = "none"`)
// 1. "What is 17 + 25? Reply with the exact integer only." (40 tokens)
static const int32_t kPromptMath[] = {
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
    3710, 369, 220, 16, 22, 478, 220, 17, 20, 30, 17308, 440, 279, 4581, 7308, 1132,
    13, 248046, 198, 248045, 74455, 198, 248068, 248069
};

// 2. "Write a concise Python function `fib(n)` using iteration and a 3-line docstring, then show `fib(10)`." (51 tokens)
static const int32_t kPromptCode[] = {
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
    7734, 264, 61446, 12654, 709, 1510, 72758, 1393, 44646, 1608, 18971, 321, 264, 220, 18, 8187,
    4479, 889, 11, 1179, 1420, 1510, 72758, 7, 16, 15, 8, 27653, 248046, 198, 248045, 74455,
    198, 248068, 248069
};

// 3. Unambiguous exact compact JSON object (84 tokens — exercises Order-12 Suffix + DFlash2!)
static const int32_t kPromptJson[] = {
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
    4935, 25835, 411, 4581, 16338, 4566, 1576, 440, 874, 48794, 66814, 25, 5046, 1077, 3147, 80,
    16451, 19, 4431, 2129, 3445, 3147, 3445, 62, 16, 17, 16, 64, 2129, 4431, 15089, 763,
    17, 20, 21, 1288, 2932, 13808, 15089, 763, 23, 1288, 42728, 763, 19, 15, 1288, 70,
    16884, 25257, 763, 18, 15, 1288, 80, 8808, 25257, 763, 16, 15, 92, 248046, 198, 248045,
    74455, 198, 248068, 248069
};

// 3b. C++20 Vec3 `float -> double` surgical refactor (120 tokens — exercises BOTH DFlash2 & SuffixAutomaton!)
static const int32_t kPromptRefactor[] = {
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
    4935, 25835, 279, 5860, 351, 992, 17, 15, 1968, 440, 874, 48794, 66814, 11, 9722, 1510,
    3524, 63, 310, 1510, 4190, 63, 321, 9976, 1396, 975, 3542, 18922, 25, 198, 1193, 10985,
    18, 313, 198, 262, 2153, 830, 283, 220, 15, 13, 15, 26, 198, 262, 2153, 374,
    283, 220, 15, 13, 15, 26, 198, 262, 2153, 1110, 283, 220, 15, 13, 15, 26,
    198, 262, 18920, 2153, 12391, 2654, 10985, 18, 5, 296, 8, 713, 19958, 313, 460, 830,
    348, 296, 1926, 478, 374, 348, 296, 2307, 478, 1110, 348, 296, 3805, 26, 333, 198,
    10738, 248046, 198, 248045, 74455, 198, 248068, 248069
};

// 4. "你好！请用一句话简短介绍 Grace-Blackwell 统一内存架构的优势。" (39 tokens)
static const int32_t kPromptZh[] = {
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
    109266, 6115, 139054, 110827, 117443, 97431, 30053, 12, 14004, 8884, 220, 98298, 108777, 100900, 110648, 1710,
    248046, 198, 248045, 74455, 198, 248068, 248069
};

template <size_t N>
std::vector<int32_t> to_vec(const int32_t (&arr)[N]) {
    return std::vector<int32_t>(arr, arr + N);
}

// Build a ~2K-token ChatML prompt exercising Tier-3 chunked prefill + PrefixCheckpointCache
std::vector<int32_t> build_long_prefill_prompt() {
    // Prefix: `<|im_start|>system\nThought process is off.<|im_end|>\n<|im_start|>user\n`
    std::vector<int32_t> out(kPromptJson, kPromptJson + 16);
    // Repeat structured technical clause body (~2K tokens)
    const int32_t body_clause[] = {
        30053, 12, 14004, 8884, 1471, 62, 16, 17, 16, 64, 318, 17, 20, 21, 11312, 11,
        220, 23, 4393, 553, 198
    };
    while (out.size() < 2048) {
        out.insert(out.end(), std::begin(body_clause), std::end(body_clause));
    }
    // Tail question: "What is 17 + 25? Reply with the exact integer only.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    out.insert(out.end(), kPromptMath + 16, kPromptMath + 40);
    return out;
}

// ============================================================================
// Self-Contained GPT-2 Byte-Level BPE `tokenizer/vocab.json` Reverse Decoder
// (Allows `bin/test_engine` to decode & verify UTF-8 text without linking `src/frontend/tokenizer.o`)
// ============================================================================
class MiniVocabDecoder {
public:
    bool init_from_pack(const sf::BasaltPack* pack) {
        if (!pack) return false;
        std::string_view sv = pack->section_string("tokenizer/vocab.json");
        if (sv.empty()) return false;

        build_gpt2_unicode_to_byte();
        pieces_.assign(sf::kVocabSize, std::string{});

        size_t i = 0;
        const size_t n = sv.size();
        while (i < n) {
            while (i < n && sv[i] != '"') ++i;
            if (i >= n) break;
            ++i; // skip opening quote
            std::string key_utf8;
            while (i < n && sv[i] != '"') {
                if (sv[i] == '\\' && i + 1 < n) {
                    ++i;
                    switch (sv[i]) {
                        case '"':  key_utf8.push_back('"');  ++i; break;
                        case '\\': key_utf8.push_back('\\'); ++i; break;
                        case '/':  key_utf8.push_back('/');  ++i; break;
                        case 'b':  key_utf8.push_back('\b'); ++i; break;
                        case 'f':  key_utf8.push_back('\f'); ++i; break;
                        case 'n':  key_utf8.push_back('\n'); ++i; break;
                        case 'r':  key_utf8.push_back('\r'); ++i; break;
                        case 't':  key_utf8.push_back('\t'); ++i; break;
                        case 'u': {
                            if (i + 4 < n) {
                                uint32_t cp = 0;
                                for (int k = 1; k <= 4; ++k) {
                                    char c = sv[i + k];
                                    cp <<= 4;
                                    if (c >= '0' && c <= '9') cp |= static_cast<uint32_t>(c - '0');
                                    else if (c >= 'a' && c <= 'f') cp |= static_cast<uint32_t>(c - 'a' + 10);
                                    else if (c >= 'A' && c <= 'F') cp |= static_cast<uint32_t>(c - 'A' + 10);
                                }
                                append_utf8(key_utf8, cp);
                                i += 5;
                            } else {
                                ++i;
                            }
                            break;
                        }
                        default: key_utf8.push_back(sv[i++]); break;
                    }
                } else {
                    key_utf8.push_back(sv[i++]);
                }
            }
            if (i < n && sv[i] == '"') ++i;
            while (i < n && sv[i] != ':') ++i;
            if (i < n) ++i;
            while (i < n && (sv[i] == ' ' || sv[i] == '\t' || sv[i] == '\n' || sv[i] == '\r')) ++i;
            int32_t id = 0;
            bool has_digit = false;
            while (i < n && sv[i] >= '0' && sv[i] <= '9') {
                id = id * 10 + (sv[i] - '0');
                has_digit = true;
                ++i;
            }
            if (has_digit && id >= 0 && id < sf::kVocabSize) {
                pieces_[static_cast<size_t>(id)] = (id >= 248044) ? key_utf8 : gpt2_to_raw_bytes(key_utf8);
            }
        }
        return true;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) {
            if (id >= 0 && static_cast<size_t>(id) < pieces_.size()) {
                out.append(pieces_[static_cast<size_t>(id)]);
            }
        }
        return out;
    }

private:
    std::unordered_map<uint32_t, uint8_t> u2b_;
    std::vector<std::string>              pieces_;

    static void append_utf8(std::string& s, uint32_t cp) {
        if (cp <= 0x7Fu) {
            s.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    void build_gpt2_unicode_to_byte() {
        bool direct[256]{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
            u2b_[cp] = static_cast<uint8_t>(b);
        }
    }

    std::string gpt2_to_raw_bytes(std::string_view s) const {
        std::string raw;
        raw.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            const uint8_t c0 = static_cast<uint8_t>(s[i]);
            uint32_t cp = c0;
            size_t adv = 1;
            if ((c0 & 0x80u) == 0) {
                cp = c0; adv = 1;
            } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
                cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
                adv = 2;
            } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
                cp = ((c0 & 0x0Fu) << 12) |
                     ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
                adv = 3;
            }
            auto it = u2b_.find(cp);
            if (it != u2b_.end()) {
                raw.push_back(static_cast<char>(it->second));
            } else {
                raw.append(s.substr(i, adv));
            }
            i += adv;
        }
        return raw;
    }
};

int g_failures = 0;
int g_checks   = 0;

#define CHECK_TRUE(cond, fmt, ...)                                                      \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                               \
        }                                                                               \
    } while (0)

void print_mismatch_detail(const char* label,
                           const std::vector<int32_t>& expected,
                           const std::vector<int32_t>& actual,
                           const MiniVocabDecoder& dec) {
    if (expected == actual) return;
    size_t diff_at = 0;
    while (diff_at < expected.size() && diff_at < actual.size() && expected[diff_at] == actual[diff_at]) {
        ++diff_at;
    }
    std::fprintf(stderr,
        "  [%s mismatch] expected_len=%zu, actual_len=%zu, first_diff_idx=%zu "
        "(exp=%d, got=%d)\n  expected_text: %s\n  actual_text  : %s\n",
        label, expected.size(), actual.size(), diff_at,
        diff_at < expected.size() ? expected[diff_at] : -1,
        diff_at < actual.size() ? actual[diff_at] : -1,
        dec.decode(expected).c_str(),
        dec.decode(actual).c_str());
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path = sf::default_model_path();
    bool wide_batch = false;
    bool two_block = sf::EngineConfig{}.allow_two_block_df;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if ((arg == "--model" || arg == "-m") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--two-block-df") {
            two_block = true;
        } else if (arg == "--no-two-block-df") {
            two_block = false;
        } else if (arg == "--wide-batch") {
            wide_batch = true;
        } else if (!arg.empty() && arg[0] != '-') {
            model_path = std::string(arg);
        }
    }

    if (::access(model_path.c_str(), R_OK) != 0) {
        std::fprintf(stderr, "[SKIP/ERR] Model pack not accessible at: %s\n", model_path.c_str());
        return 1;
    }

    std::printf("=== Superfast-Blackwell End-to-End 35B-A3B Engine Verification Suite ===\n");

    // ========================================================================
    // SUITE 1: Zero-Copy / UMA Load & Full-Model CUDA Graph Pre-Capture
    // ========================================================================
    sf::EngineConfig cfg{};
    cfg.model_path         = model_path;
    cfg.model_alias        = "qwen4-35b-a3b";
    cfg.max_context        = 32768;
    cfg.max_running        = wide_batch ? 64 : 16;
    cfg.kv_dtype           = "int8";
    cfg.drafter            = sf::DrafterMode::Hybrid;
    cfg.spec_tree_budget   = 32;
    cfg.spec_max_chain     = 63;
    cfg.allow_two_block_df = two_block;
    cfg.enable_cuda_graphs = true;
    cfg.warmup_graphs      = true;
    cfg.enable_prefix_cache= true;
    cfg.verbose            = true;

    sf::Engine engine;
    std::string err;
    const bool loaded = engine.load(cfg, &err);
    CHECK_TRUE(loaded, "Engine::load failed: %s", err.c_str());
    if (!loaded) return 1;

    const sf::EngineStats st0 = engine.stats();
    CHECK_TRUE(st0.loaded, "EngineStats::loaded should be true");
    CHECK_TRUE(st0.captured_target_graphs >= 8,
               "Expected >= 8 pre-captured 40L target CUDA graphs, got %d", st0.captured_target_graphs);
    CHECK_TRUE(st0.captured_dflash2_graphs >= 1,
               "Expected >= 1 pre-captured 5L DFlash2 CUDA graph, got %d", st0.captured_dflash2_graphs);
    std::printf("[PASS 1/7] Loaded in %.2f ms (target_graphs=%d, df2_graphs=%d, kv=%.2f GiB, ws=%.2f GiB)\n",
                st0.load_time_ms, st0.captured_target_graphs, st0.captured_dflash2_graphs,
                st0.kv_pool_gib, st0.gpu_workspace_gib);

    // Direct callers, including multi-slot batches, bypass the HTTP context check.
    {
        sf::GenerateRequest oversized{};
        oversized.prompt_tokens = to_vec(kPromptMath);
        oversized.max_new_tokens = cfg.max_context;
        const auto single = engine.generate(oversized);
        const auto batch = engine.generate_batch({oversized, oversized});
        const auto rejected = [](const sf::GenerateResult& r) {
            return !r.ok && r.output_tokens.empty() && r.error_message.find("max_context") != std::string::npos;
        };
        CHECK_TRUE(rejected(single) && batch.size() == 2 && rejected(batch[0]) && rejected(batch[1]),
                   "Direct single and batch context limits must reject before prefill");
    }

    MiniVocabDecoder decoder;
    CHECK_TRUE(decoder.init_from_pack(static_cast<const sf::BasaltPack*>(engine.raw_pack())),
               "MiniVocabDecoder::init_from_pack failed");

    // ========================================================================
    // SUITE 2: Semantic Accuracy (Math + Multilingual Chinese) & Stream Order
    // ========================================================================
    {
        engine.clear_prefix_cache();
        std::vector<int32_t> streamed_ids;
        int first_flags = 0;
        bool indices_monotonic = true;

        sf::GenerateRequest req{};
        req.prompt_tokens = to_vec(kPromptMath);
        req.max_new_tokens = 32;
        req.sampling.temperature = 0.0f;
        req.stream_cb = [&](const sf::TokenEvent& ev) -> bool {
            if (ev.is_first_token) ++first_flags;
            if (ev.output_index != static_cast<int32_t>(streamed_ids.size())) indices_monotonic = false;
            streamed_ids.push_back(ev.token_id);
            return true;
        };

        sf::GenerateResult res = engine.generate(req);
        const std::string ans = decoder.decode(res.output_tokens);
        CHECK_TRUE(res.ok, "Math generation failed: %s", res.error_message.c_str());
        CHECK_TRUE(streamed_ids == res.output_tokens, "Streamed token sequence != output_tokens");
        CHECK_TRUE(first_flags == 1 && indices_monotonic, "TokenEvent metadata mismatch");
        CHECK_TRUE(ans.find("42") != std::string::npos,
                   "Expected '42' in 17+25 answer, got: '%s'", ans.c_str());

        // Chinese coherence test
        sf::GenerateRequest zreq{};
        zreq.prompt_tokens = to_vec(kPromptZh);
        zreq.max_new_tokens = 64;
        zreq.sampling.temperature = 0.0f;
        sf::GenerateResult zres = engine.generate(zreq);
        const std::string zans = decoder.decode(zres.output_tokens);
        CHECK_TRUE(zres.ok && zres.generated_tokens >= 8, "Chinese generation too short (%d)", zres.generated_tokens);
        CHECK_TRUE(zans.find("\xEF\xBF\xBD") == std::string::npos, "Invalid UTF-8 in Chinese output: %s", zans.c_str());

        std::printf("[PASS 2/7] Semantic Math ('%s') & Chinese (%d toks, %.1f tok/s, dl=%.2f)\n",
                    ans.c_str(), zres.generated_tokens, zres.decode_tok_per_s, zres.mean_accepted_len);
    }

    // ========================================================================
    // SUITE 3: 100% Bit-Exact Greedy Speculative Tree Parity
    //          (`None` spec=1 vs `DFlash2` spec=16 vs `Suffix` spec=16 vs `Hybrid` spec=24)
    // ========================================================================
    {
        struct Fixture { const char* name; std::vector<int32_t> prompt; int32_t max_toks; };
        const Fixture cases[] = {
            {"CppRefactor", to_vec(kPromptRefactor), 96},
            {"CompactJSON", to_vec(kPromptJson),     96},
        };

        int64_t total_df2_acc = 0;
        int64_t total_sfx_acc = 0;

        for (const auto& fx : cases) {
            auto run_mode = [&](const char* spec_tag) {
                engine.clear_prefix_cache();
                sf::GenerateRequest r{};
                r.session_id           = spec_tag;
                r.prompt_tokens        = fx.prompt;
                r.max_new_tokens       = fx.max_toks;
                r.sampling.temperature = 0.0f;
                return engine.generate(r);
            };

            const sf::GenerateResult r_m1     = run_mode("__spec:none:1");
            const sf::GenerateResult r_none   = run_mode("__spec:none_tc:1");
            const sf::GenerateResult r_df2    = run_mode("__spec:df2_tc:16");
            const sf::GenerateResult r_suffix = run_mode("__spec:sfx_tc:16");
            const sf::GenerateResult r_hybrid = run_mode("__spec:hyb_tc:24");

            const auto production = run_mode("");
            CHECK_TRUE(production.ok && production.output_tokens == r_m1.output_tokens &&
                       r_m1.output_tokens == r_none.output_tokens,
                       "%s: ordinary hybrid, scalar and padded target paths differ", fx.name);
            CHECK_TRUE(r_m1.ok && r_none.ok && r_df2.ok && r_suffix.ok && r_hybrid.ok, "%s run failed", fx.name);
            if (r_m1.decode_steps > 0) {
                CHECK_TRUE(std::abs(r_m1.mean_accepted_len - 1.0) < 1e-6,
                           "%s spec=0 mean_accepted_len expected 1.0, got %.4f", fx.name, r_m1.mean_accepted_len);
            }

            print_mismatch_detail("DFlash2 vs None", r_none.output_tokens, r_df2.output_tokens, decoder);
            print_mismatch_detail("Suffix  vs None", r_none.output_tokens, r_suffix.output_tokens, decoder);
            print_mismatch_detail("Hybrid  vs None", r_none.output_tokens, r_hybrid.output_tokens, decoder);

            CHECK_TRUE(r_df2.output_tokens == r_none.output_tokens,
                       "%s: DFlash2 speculative output diverged from greedy target-only!", fx.name);
            CHECK_TRUE(r_suffix.output_tokens == r_none.output_tokens,
                       "%s: Suffix speculative output diverged from greedy target-only!", fx.name);
            CHECK_TRUE(r_hybrid.output_tokens == r_none.output_tokens,
                       "%s: Hybrid speculative output diverged from greedy target-only!", fx.name);
            CHECK_TRUE(r_hybrid.draft_accepted > 0 && r_hybrid.mean_accepted_len > 2.0,
                       "%s: Hybrid speculation had unexpectedly low dl=%.2f", fx.name, r_hybrid.mean_accepted_len);

            // Give the verifier one full-width correct chain, then a
            // deliberate error inside the next chain. A wrong-path KV or
            // recurrent-state commit would change the subsequent trajectory.
            if (std::strcmp(fx.name, "CppRefactor") == 0) {
                constexpr size_t wrong = 47;
                CHECK_TRUE(r_m1.output_tokens.size() > wrong, "Copy parity reference too short");
                if (r_m1.output_tokens.size() > wrong) {
                    engine.clear_prefix_cache();
                    sf::GenerateRequest copy{};
                    copy.prompt_tokens = fx.prompt;
                    copy.max_new_tokens = fx.max_toks;
                    copy.prediction_tokens = r_m1.output_tokens;
                    copy.prediction_tokens[wrong] = (copy.prediction_tokens[wrong] + 1) % sf::kVocabSize;
                    const auto corrected = engine.generate(copy);
                    CHECK_TRUE(corrected.ok && corrected.output_tokens == r_m1.output_tokens,
                               "Bad edit hint changed the verified output");
                    CHECK_TRUE(corrected.suffix_accepted >= 45,
                               "Expected at least 45 verified copy tokens, got %lld",
                               static_cast<long long>(corrected.suffix_accepted));
                }
            }

            total_df2_acc += r_hybrid.dflash2_accepted;
            total_sfx_acc += r_hybrid.suffix_accepted;

            const std::string text = decoder.decode(r_hybrid.output_tokens);
            if (std::strcmp(fx.name, "CppRefactor") == 0) {
                CHECK_TRUE(text.find("double x") != std::string::npos && text.find("Vec3") != std::string::npos,
                           "CppRefactor missing 'double x'/'Vec3': %s", text.c_str());
            } else {
                CHECK_TRUE(text.find("\"qwen4exp\"") != std::string::npos && text.find("256") != std::string::npos,
                           "CompactJSON missing '\"qwen4exp\"'/'256': %s", text.c_str());
            }

            std::printf("  [Greedy Parity %s] %d toks | M=1: %.1f tok/s (dl=%.2f) -> Hybrid: %.1f tok/s (dl=%.2f, df2=%lld, sfx=%lld) — 100%% BIT-IDENTICAL!\n",
                        fx.name, r_hybrid.generated_tokens,
                        r_m1.decode_tok_per_s, r_m1.mean_accepted_len,
                        r_hybrid.decode_tok_per_s, r_hybrid.mean_accepted_len,
                        static_cast<long long>(r_hybrid.dflash2_accepted),
                        static_cast<long long>(r_hybrid.suffix_accepted));
        }

        // Also verify free-form Python fib(10) = 55 generation speed & accuracy under Hybrid!
        {
            engine.clear_prefix_cache();
            sf::GenerateRequest py_req{};
            py_req.prompt_tokens        = to_vec(kPromptCode);
            py_req.max_new_tokens       = 96;
            py_req.sampling.temperature = 0.0f;
            const sf::GenerateResult py_res = engine.generate(py_req);
            const std::string py_txt = decoder.decode(py_res.output_tokens);
            CHECK_TRUE(py_res.ok && py_txt.find("def fib") != std::string::npos && py_txt.find("55") != std::string::npos,
                       "Python fib(10)=55 accuracy check failed: %s", py_txt.c_str());
            CHECK_TRUE(py_res.mean_accepted_len > 3.0, "PythonCode Hybrid dl expected > 3.0, got %.2f", py_res.mean_accepted_len);
            total_df2_acc += py_res.dflash2_accepted;
            std::printf("  [Python fib(10)=55] %d toks | Hybrid: %.1f tok/s (dl=%.2f, df2=%lld, sfx=%lld)\n",
                        py_res.generated_tokens, py_res.decode_tok_per_s, py_res.mean_accepted_len,
                        static_cast<long long>(py_res.dflash2_accepted), static_cast<long long>(py_res.suffix_accepted));
        }
        CHECK_TRUE(total_df2_acc > 0 && total_sfx_acc > 0,
                   "Expected both DFlash2 (%lld) and SuffixAutomaton (%lld) accepted tokens > 0!",
                   static_cast<long long>(total_df2_acc), static_cast<long long>(total_sfx_acc));
        std::printf("[PASS 3/7] 100%% Bit-Exact Greedy Speculative Tree Parity (None == DFlash2 == Suffix == Hybrid)\n");
    }

    // ========================================================================
    // SUITE 4: 100% Bit-Exact Seeded Stochastic Coupled Gumbel-Max Parity
    //          (`temp=0.8, top_k=24, top_p=0.92, min_p=0.03, penalties, logprobs=3`)
    // ========================================================================
    {
        auto make_stoch_req = [&](const char* spec_tag, int scores = -1) {
            sf::GenerateRequest r{};
            r.session_id                  = spec_tag;
            r.prompt_tokens               = to_vec(kPromptRefactor);
            r.max_new_tokens              = 48;
            r.sampling.temperature        = 0.80f;
            r.sampling.top_k              = 24;
            r.sampling.top_p              = 0.92f;
            r.sampling.min_p              = 0.03f;
            r.sampling.repetition_penalty = 1.08f;
            r.sampling.frequency_penalty  = 0.15f;
            r.sampling.presence_penalty   = 0.10f;
            r.sampling.penalty_last_n     = 64;
            r.sampling.has_seed           = true;
            r.sampling.seed               = 20261226ULL;
            r.sampling.logprobs           = scores;
            return r;
        };

        // Use `__spec:none_tc:1` (1 active token in M=8 Tensor Core MMA bucket) so both baseline
        // and speculative tree execute the exact same Blackwell Tensor Core MMA kernels!
        engine.clear_prefix_cache();
        const sf::GenerateResult s_none = engine.generate(make_stoch_req("__spec:none_tc:1"));
        engine.clear_prefix_cache();
        const sf::GenerateResult s_hyb  = engine.generate(make_stoch_req("__spec:hyb_tc:16"));

        engine.clear_prefix_cache();
        const auto scalar = engine.generate(make_stoch_req("__spec:none:1"));
        engine.clear_prefix_cache();
        const auto production = engine.generate(make_stoch_req(""));
        CHECK_TRUE(scalar.ok && production.ok && scalar.output_tokens == s_none.output_tokens &&
                   production.output_tokens == s_none.output_tokens,
                   "Production and scalar stochastic paths must agree with the padded target");
        CHECK_TRUE(s_none.ok && s_hyb.ok && s_hyb.draft_accepted > 0 && production.draft_accepted > 0,
                   "Stochastic generation must exercise speculative acceptance");
        print_mismatch_detail("Stochastic Hybrid vs None", s_none.output_tokens, s_hyb.output_tokens, decoder);
        CHECK_TRUE(s_hyb.output_tokens == s_none.output_tokens,
                   "Stochastic Coupled Gumbel-Max Hybrid trajectory diverged from spec=0!");
        // Score the same trajectory alone and while another request can speculate.
        engine.clear_prefix_cache();
        const auto reference = engine.generate(make_stoch_req("__spec:none:1", 3));
        const auto mixed = engine.generate_batch({make_stoch_req(""), make_stoch_req("", 3)});
        CHECK_TRUE(reference.ok && mixed.size() == 2 && mixed[1].ok && mixed[0].ok &&
                   mixed[1].cached_prefix_tokens == 0 && mixed[1].draft_tree_nodes_verified == 0 &&
                   mixed[0].draft_accepted > 0 && mixed[0].output_logprobs.empty() &&
                   reference.output_tokens == scalar.output_tokens &&
                   mixed[1].output_tokens == reference.output_tokens &&
                   mixed[0].output_tokens == production.output_tokens &&
                   mixed[1].output_logprobs == reference.output_logprobs &&
                   reference.output_logprobs.size() == reference.output_tokens.size(),
                   "Scoring changed the trajectory or the reported token log probabilities");
        auto exact_top_three = [&]() {
            if (mixed.size() != 2 || reference.output_top_logprobs.size() != reference.output_tokens.size() ||
                mixed[1].output_top_logprobs.size() != reference.output_tokens.size()) return false;
            for (size_t i = 0; i < reference.output_tokens.size(); ++i) {
                const auto& a = reference.output_top_logprobs[i];
                const auto& b = mixed[1].output_top_logprobs[i];
                if (a.size() != 3 || b.size() != 3) return false;
                for (int k = 0; k < 3; ++k) {
                    if (a[k].token_id != b[k].token_id || a[k].logprob != b[k].logprob) return false;
                }
            }
            return true;
        };
        CHECK_TRUE(exact_top_three(), "Expected bit-identical top-3 logprobs per token");

        std::printf("[PASS 4/7] 100%% Bit-Exact Seeded Stochastic Coupled Gumbel-Max Parity (%d toks, dl=%.2f, %.1f tok/s)\n",
                    s_hyb.generated_tokens, s_hyb.mean_accepted_len, s_hyb.decode_tok_per_s);
    }

    // ========================================================================
    // SUITE 5: Multi-Tier Prefix Checkpoint Cache Parity & Warm TTFT (<15 ms)
    // ========================================================================
    {
        const std::vector<int32_t> long_prompt = build_long_prefill_prompt();
        using Cache = sf::PrefixCheckpointCache;
        std::vector<int32_t> prompt(512, 1);
        CHECK_TRUE(Cache::checkpoint_cut(prompt.data(), 0, 512) == -1, "Short prompt split");
        prompt[340] = sf::kTokImEnd;
        CHECK_TRUE(Cache::checkpoint_cut(prompt.data(), 0, 512) == 342, "Missed real turn");
        prompt.assign(29300, 1);
        prompt[29288] = sf::kTokImEnd;
        prompt[29290] = sf::kTokImStart;
        prompt[29293] = sf::kTokThinkStart;
        CHECK_TRUE(Cache::checkpoint_cut(prompt.data(), 0, 29300) == ((29300 - 96) & ~63),
                   "Generation footer was mistaken for a reusable turn");
        prompt[29100] = sf::kTokImEnd;
        CHECK_TRUE(Cache::checkpoint_cut(prompt.data(), 0, 29300) == 29102, "Missed prior turn");
        engine.clear_prefix_cache();

        sf::GenerateRequest cold_req{};
        cold_req.session_id           = "sess_cache_test";
        cold_req.prompt_tokens        = long_prompt;
        cold_req.document_end         = static_cast<int32_t>(long_prompt.size()) - 24;
        cold_req.max_new_tokens       = 24;
        cold_req.sampling.temperature = 0.0f;
        const sf::GenerateResult r_cold = engine.generate(cold_req);

        // Tier-1 Exact 100% Full-Prompt Cache Hit
        const sf::GenerateResult r_warm_exact = engine.generate(cold_req);

        CHECK_TRUE(r_cold.ok && r_warm_exact.ok, "Prefix cache exact test failed");
        CHECK_TRUE(r_cold.cached_prefix_tokens == 0, "Cold run should have 0 cached tokens");
        CHECK_TRUE(r_warm_exact.cached_prefix_tokens == static_cast<int32_t>(long_prompt.size()),
                   "Tier-1 exact repeat expected %zu cached tokens, got %d",
                   long_prompt.size(), r_warm_exact.cached_prefix_tokens);
        CHECK_TRUE(r_warm_exact.output_tokens == r_cold.output_tokens,
                   "Tier-1 warm prefix-cached output tokens diverged from cold prefill!");
        CHECK_TRUE(r_warm_exact.ttft_ms < 15.0,
                   "Expected Tier-1 warm TTFT < 15 ms, got %.2f ms", r_warm_exact.ttft_ms);

        auto question = cold_req;
        question.prompt_tokens[long_prompt.size() - 15] ^= 1;
        const auto changed = engine.generate(question);
        CHECK_TRUE(changed.ok && changed.cached_prefix_tokens == question.document_end,
                   "Expected an exact document hit before the short question, got %d", changed.cached_prefix_tokens);

        // An edit 80 tokens from the end missed the former 17-token checkpoint.
        sf::GenerateRequest mod_req = cold_req;
        const size_t flip_idx = mod_req.prompt_tokens.size() - 80;
        mod_req.prompt_tokens[flip_idx] = (mod_req.prompt_tokens[flip_idx] == 20) ? 21 : 20;
        const sf::GenerateResult r_warm_doc = engine.generate(mod_req);

        engine.clear_prefix_cache();
        const sf::GenerateResult r_cold_doc = engine.generate(mod_req);

        CHECK_TRUE(r_warm_doc.cached_prefix_tokens == ((static_cast<int32_t>(long_prompt.size()) - 96) & ~63),
                   "Tier-2 shared-doc expected %zu cached tokens, got %d",
                   (long_prompt.size() - 96) & ~size_t(63), r_warm_doc.cached_prefix_tokens);
        print_mismatch_detail("Tier-2 Shared-Doc Warm vs Cold", r_cold_doc.output_tokens, r_warm_doc.output_tokens, decoder);
        CHECK_TRUE(r_warm_doc.output_tokens == r_cold_doc.output_tokens,
                   "Tier-2 shared-doc warm prefix-cached output diverged from cold prefill!");
        CHECK_TRUE(r_warm_doc.ttft_ms < r_cold.ttft_ms * 0.35,
                   "Expected Tier-2 shared-doc warm TTFT << cold TTFT (%.2f ms), got %.2f ms",
                   r_cold.ttft_ms, r_warm_doc.ttft_ms);

        std::printf("[PASS 5/7] Prefix Cache Exact Parity: prompt=%zu | cold_ttft=%.2f ms (%.0f tok/s) -> Tier1_ttft=%.2f ms, Tier2_ttft=%.2f ms (cached=%d/%zu)\n",
                    long_prompt.size(), r_cold.ttft_ms, r_cold.prefill_tok_per_s,
                    r_warm_exact.ttft_ms, r_warm_doc.ttft_ms,
                    r_warm_doc.cached_prefix_tokens, long_prompt.size());
        engine.clear_prefix_cache();
        const auto changed_cold = engine.generate(question);
        CHECK_TRUE(changed_cold.ok && changed_cold.output_tokens == changed.output_tokens,
                   "Question checkpoint changed the cold result");
    }

    // ========================================================================
    // SUITE 6: Continuous Multi-Stream Batching (`C = 4` & `C = 16`) + Parity
    // ========================================================================
    {
        const std::vector<int32_t> p4[4] = {
            to_vec(kPromptMath),
            to_vec(kPromptRefactor),
            to_vec(kPromptJson),
            to_vec(kPromptZh),
        };

        // 6a. Exact 0-ULP Continuous Batching Parity across C=1, C=4, and C=16 (`__spec:none_tc:1`)
        //     Proves zero cross-slot KV/GDN/PLE leakage across all 16 concurrent slots!
        std::vector<int32_t> ref_out[4];
        engine.clear_prefix_cache();
        for (int i = 0; i < 4; ++i) {
            sf::GenerateRequest r{};
            r.session_id = "__spec:none_tc:1";
            r.prompt_tokens = p4[i];
            r.max_new_tokens = 32;
            r.sampling.temperature = 0.0f;
            ref_out[i] = engine.generate(r).output_tokens;
        }

        engine.clear_prefix_cache();
        std::vector<sf::GenerateRequest> batch4_exact(4);
        for (int i = 0; i < 4; ++i) {
            batch4_exact[i].session_id = "__spec:none_tc:1";
            batch4_exact[i].prompt_tokens = p4[i];
            batch4_exact[i].max_new_tokens = 32;
            batch4_exact[i].sampling.temperature = 0.0f;
        }
        const auto res4_exact = engine.generate_batch(batch4_exact);
        for (int i = 0; i < 4; ++i) {
            CHECK_TRUE(res4_exact[i].ok, "C=4 exact stream %d failed", i);
            print_mismatch_detail("C=4 vs C=1", ref_out[i], res4_exact[i].output_tokens, decoder);
            CHECK_TRUE(res4_exact[i].output_tokens == ref_out[i], "C=4 stream %d diverged from C=1!", i);
        }

        engine.clear_prefix_cache();
        std::vector<sf::GenerateRequest> batch16_exact(16);
        for (int i = 0; i < 16; ++i) {
            batch16_exact[i].session_id = "__spec:none_tc:1";
            batch16_exact[i].prompt_tokens = p4[i % 4];
            batch16_exact[i].max_new_tokens = 32;
            batch16_exact[i].sampling.temperature = 0.0f;
        }
        const auto t16_0 = std::chrono::steady_clock::now();
        const auto res16 = engine.generate_batch(batch16_exact);
        const double wall16_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t16_0).count();
        int total16 = 0;
        for (int i = 0; i < 16; ++i) {
            CHECK_TRUE(res16[i].ok && res16[i].generated_tokens > 0, "C=16 stream %d failed", i);
            print_mismatch_detail("C=16 vs C=1", ref_out[i % 4], res16[i].output_tokens, decoder);
            CHECK_TRUE(res16[i].output_tokens == ref_out[i % 4], "C=16 stream %d diverged from C=1!", i);
            total16 += res16[i].generated_tokens;
        }

        // Exercise the normal scheduler without any forced bucket or speculation tags.
        for (auto& r : batch16_exact) r.session_id.clear();
        engine.clear_prefix_cache();
        const auto production16 = engine.generate_batch(batch16_exact);
        for (int i = 0; i < 16; ++i) {
            CHECK_TRUE(production16[i].ok && production16[i].output_tokens == ref_out[i % 4],
                       "C=16 untagged stream %d diverged from the single-request reference", i);
        }

        if (wide_batch) {
            for (int width : {32, 64}) {
                engine.clear_prefix_cache();
                std::vector<sf::GenerateRequest> batch;
                for (int i = 0; i < width; ++i) batch.push_back(batch16_exact[i % 4]);
                const auto results = engine.generate_batch(batch);
                CHECK_TRUE(results.size() == batch.size(), "C=%d result count mismatch", width);
                for (size_t i = 0; i < results.size(); ++i) {
                    CHECK_TRUE(results[i].ok && results[i].output_tokens == ref_out[i % 4],
                               "C=%d untagged stream %zu diverged from the single-request reference", width, i);
                }
            }
        }

        // 6b. High-Throughput Hybrid Speculative Multi-Stream Batching (`C = 4` Gear-2 DFlash2 + Suffix Sub-Trees)
        engine.clear_prefix_cache();
        std::vector<sf::GenerateRequest> batch4_hyb(4);
        for (int i = 0; i < 4; ++i) {
            batch4_hyb[i].prompt_tokens = p4[i];
            batch4_hyb[i].max_new_tokens = 48;
            batch4_hyb[i].sampling.temperature = 0.0f;
        }
        const auto t4_0 = std::chrono::steady_clock::now();
        const auto res4 = engine.generate_batch(batch4_hyb);
        const double wall4_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t4_0).count();
        int total4 = 0;
        for (int i = 0; i < 4; ++i) {
            CHECK_TRUE(res4[i].ok && res4[i].generated_tokens > 0, "C=4 hybrid stream %d failed", i);
            const auto& ids = res4[i].output_tokens;
            CHECK_TRUE(ids.size() >= ref_out[i].size() &&
                       std::equal(ref_out[i].begin(), ref_out[i].end(), ids.begin()),
                       "C=4 untagged stream %d diverged from the single-request reference", i);
            total4 += res4[i].generated_tokens;
        }
        CHECK_TRUE(engine.stats().captured_dflash2_graphs > st0.captured_dflash2_graphs,
                   "No additional DFlash2 graph captured for batched speculation");
        CHECK_TRUE(std::count_if(res4.begin(), res4.end(), [](const auto& result) {
                       return result.dflash2_accepted > 0 && result.decode_steps < result.generated_tokens - 1;
                   }) >= 2, "Expected verified neural proposals on multiple streams");
        CHECK_TRUE(decoder.decode(res4[0].output_tokens).find("42") != std::string::npos,
                   "C=4 hybrid stream 0 math check failed");
        CHECK_TRUE(decoder.decode(res4[1].output_tokens).find("double x") != std::string::npos,
                   "C=4 hybrid stream 1 refactor check failed");
        CHECK_TRUE(decoder.decode(res4[2].output_tokens).find("\"qwen4exp\"") != std::string::npos,
                   "C=4 hybrid stream 2 JSON check failed");

        std::printf("[PASS 6/7] Multi-Stream Batching Exact Parity: C=4 agg=%.1f tok/s (%d toks) | C=16 agg=%.1f tok/s (%d toks)\n",
                    static_cast<double>(total4) / std::max(1e-6, wall4_s), total4,
                    static_cast<double>(total16) / std::max(1e-6, wall16_s), total16);
    }

    // ========================================================================
    // SUITE 7: Early Stream Callback Cancellation & Clean Teardown
    // ========================================================================
    {
        sf::GenerateRequest creq{};
        creq.prompt_tokens = to_vec(kPromptCode);
        creq.max_new_tokens = 128;
        creq.sampling.temperature = 0.0f;
        int emitted = 0;
        creq.on_token = [&](int32_t) -> bool {
            return (++emitted < 5); // Stop immediately on 5th token
        };
        const sf::GenerateResult cres = engine.generate(creq);
        CHECK_TRUE(cres.generated_tokens == 5 && cres.finish_reason == "cancelled",
                   "Expected 5 tokens + finish_reason='cancelled', got %d ('%s')",
                   cres.generated_tokens, cres.finish_reason.c_str());

        engine.shutdown();
        CHECK_TRUE(!engine.is_loaded(), "Engine::is_loaded should be false after shutdown");
        std::printf("[PASS 7/7] Stream Cancellation (stopped cleanly at %d toks) & Engine Teardown\n",
                    cres.generated_tokens);
    }

    // Use a short window to wrap MTP history even during this small test.
    // Rejected rows must never affect target tokens, including when the
    // slot is reused after a completed request.
    cfg.max_running = 2;
    cfg.drafter = sf::DrafterMode::Mtp;
    cfg.mtp_window = 16;
    cfg.spec_tree_budget = 4;
    cfg.prefill_chunk_size = 256;
    err.clear();
    if (!engine.load(cfg, &err)) {
        CHECK_TRUE(false, "Native MTP load failed: %s", err.c_str());
    } else {
        sf::GenerateRequest req{};
        req.prompt_tokens = to_vec(kPromptCode);
        req.max_new_tokens = 48;
        req.sampling.temperature = 0.0f;
        const auto result = engine.generate(req);
        req.session_id = "__spec:none:1";
        const auto exact = engine.generate(req);
        CHECK_TRUE(result.ok && exact.ok && result.output_tokens == exact.output_tokens,
                   "MTP rolling window diverged from target: %s", result.error_message.c_str());
        CHECK_TRUE(result.mtp_proposed > 0 && result.dflash2_accepted == 0 &&
                   result.mtp_accepted > 0 && result.draft_accepted == result.mtp_accepted,
                   "MTP did not contribute accepted tokens");
        CHECK_TRUE(exact.mtp_proposed == 0, "Target-only run unexpectedly used MTP");
        std::vector<sf::GenerateRequest> sessions(2, req);
        for (auto& session : sessions) session.session_id.clear();
        sessions[1].prompt_tokens = to_vec(kPromptJson);
        sessions[1].max_new_tokens = 24;
        const auto both = engine.generate_batch(sessions);
        CHECK_TRUE(both.size() == 2 && both[0].ok && both[1].ok &&
                   both[0].output_tokens == exact.output_tokens &&
                   both[0].mtp_proposed > 0 && both[1].mtp_proposed > 0,
                   "Concurrent MTP slot reuse failed");
        std::printf("MTP rolling window: %lld of %lld proposals accepted\n",
                    static_cast<long long>(result.mtp_accepted), static_cast<long long>(result.mtp_proposed));
        engine.shutdown();
    }

    // Reuse the same graph with a different MTP ring allocation on every
    // request. Check the prompt checkpoint and two full-width copy commits.
    cfg.drafter = sf::DrafterMode::Hybrid;
    cfg.hybrid_mtp = true;
    cfg.spec_tree_budget = 12;
    setenv("SF_DF_K", "32", 1);
    setenv("SF_DF_KEEP", "8", 1);
    setenv("SF_MTP_QUARTERS", "3", 1);
    err.clear();
    if (!engine.load(cfg, &err)) {
        CHECK_TRUE(false, "Hybrid MTP load failed: %s", err.c_str());
    } else {
        sf::GenerateRequest req{};
        req.prompt_tokens = to_vec(kPromptRefactor);
        req.max_new_tokens = 113;
        req.ignore_eos = true;
        req.session_id = "__spec:none:1";
        const auto exact = engine.generate(req);
        engine.clear_prefix_cache();
        req.session_id.clear();
        const auto cold = engine.generate(req);
        const auto warm = engine.generate(req);
        CHECK_TRUE(exact.ok && cold.ok && warm.ok && exact.output_tokens.size() == 113 &&
                   cold.output_tokens == exact.output_tokens && warm.output_tokens == exact.output_tokens,
                   "MTP-assisted K32 replay diverged from target-only");
        CHECK_TRUE(cold.mtp_proposed && cold.mtp_accepted && !cold.cached_prefix_tokens &&
                   warm.cached_prefix_tokens == int(req.prompt_tokens.size()) &&
                   warm.mtp_proposed && engine.stats().captured_dflash2_graphs >= 4,
                   "Missing steered graph, MTP proposals or prompt snapshot");
        req.prediction_tokens = exact.output_tokens;
        const auto copy = engine.generate(req);
        CHECK_TRUE(copy.ok && copy.decode_steps == 2 && copy.suffix_accepted == 110 &&
                   copy.output_tokens == exact.output_tokens, "M64 + M48 copy parity failed, steps=%d hits=%lld",
                   int(copy.decode_steps), static_cast<long long>(copy.suffix_accepted));
        std::printf("Captured MTP + K32, cold / warm and M64 + M48 checked against M1\n");
        engine.shutdown();
    }
    if (g_failures == 0) {
        std::printf("\nALL %d END-TO-END ENGINE CHECKS PASSED (0 failures)!\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "\nENGINE VERIFICATION FAILED: %d / %d checks failed!\n", g_failures, g_checks);
    return 1;
}
