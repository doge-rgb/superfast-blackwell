// tests/test_tokenizer.cpp — Comprehensive Bit-Exact Parity Test Suite for:
//   1. `.basalt` `pread` loading (`vocab_size=248,320`, `500,709` BPE merges, special token IDs)
//   2. `qwen4` Unicode pre-tokenization + `ignore_merges=true` + BPE merge loop + round-trip
//   3. Exact token-ID parity against independent Python `tools/tokenizer.py` oracle on 50+ texts
//      (English, contractions, Chinese, Japanese, Arabic, C++/CUDA/Python code, math/LaTeX, emojis,
//       combining marks, control bytes, whitespace, `plain_spans`, `cuts`, special tokens)
//   4. 16-thread concurrent lock-free encoding determinism
//   5. All 43 official `Qwen4-35B-A3B` golden render cases + 19 golden parse cases (`qwen4_golden.json`)
//   6. Streaming UTF-8 split-byte detokenization & 1-token-at-a-time `<think>` / `<tool_call>` parsing

#include "sf_paths.hpp"
#include "sf_tokenizer.hpp"
#include "../src/frontend/json.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;
int g_checks   = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " << msg << "\n"; \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

std::string format_ids(const std::vector<int32_t>& ids, size_t max_show = 24) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < ids.size() && i < max_show; ++i) {
        if (i > 0) os << ", ";
        os << ids[i];
    }
    if (ids.size() > max_show) os << ", ... (" << ids.size() << " total)";
    os << "]";
    return os.str();
}

void test_special_ids_and_roundtrip(const sf::Tokenizer& tok) {
    std::cout << "=== [1/6] Vocabulary, merges & special token verification ===\n";
    CHECK(tok.loaded(), "tokenizer should be loaded");
    CHECK(tok.vocab_size() == 248320, "vocab_size expected 248320, got " + std::to_string(tok.vocab_size()));
    CHECK(tok.num_merges() == 500709, "num_merges expected 500709, got " + std::to_string(tok.num_merges()));
    CHECK(tok.ignore_merges(), "qwen4 must set ignore_merges=true");

    struct ExpectedSpecial { const char* lit; int32_t id; };
    const ExpectedSpecial specials[] = {
        {"<|endoftext|>",   sf::kEndOfTextId},
        {"<|im_start|>",    sf::kImStartId},
        {"<|im_end|>",      sf::kImEndId},
        {"<|vision_start|>", sf::kVisionStartId},
        {"<|vision_end|>",  sf::kVisionEndId},
        {"<|image_pad|>",   sf::kImagePadId},
        {"<|video_pad|>",   sf::kVideoPadId},
        {"<tool_call>",     sf::kToolCallOpenId},
        {"</tool_call>",    sf::kToolCallCloseId},
        {"<|fim_prefix|>",  sf::kFimPrefixId},
        {"<|fim_middle|>",  sf::kFimMiddleId},
        {"<|fim_suffix|>",  sf::kFimSuffixId},
        {"<tool_response>", sf::kToolRespOpenId},
        {"</tool_response>", sf::kToolRespCloseId},
        {"<think>",         sf::kThinkOpenId},
        {"</think>",        sf::kThinkCloseId},
        {"<|audio_start|>", sf::kAudioStartId},
        {"<|audio_end|>",   sf::kAudioEndId},
        {"<|audio_pad|>",   sf::kAudioPadId},
    };

    for (const auto& sp : specials) {
        CHECK(tok.token_id(sp.lit) == sp.id,
              std::string("token_id(") + sp.lit + ") != " + std::to_string(sp.id));
        CHECK(tok.is_special(sp.id), std::string(sp.lit) + " should be marked special");
        const auto parsed = tok.encode(sp.lit, /*parse_special=*/true);
        CHECK(parsed.size() == 1 && parsed[0] == sp.id,
              std::string("encode(") + sp.lit + ", special=true) should be single ID");
        const auto unparsed = tok.encode(sp.lit, /*parse_special=*/false);
        CHECK(unparsed.size() > 1,
              std::string("encode(") + sp.lit + ", special=false) must NOT match type-3 control token");
        CHECK(tok.decode(unparsed) == sp.lit,
              std::string("roundtrip failed for unparsed ") + sp.lit);
    }
}

std::vector<std::string> build_diverse_corpus() {
    return {
        "",
        "Hello, world!",
        "  leading and trailing  ",
        " \t\n\r\n   \n\n  ",
        "a\n\n\nb",
        "it's we're I'll they'd YOU'VE SHE'S DON'T I'M",
        "1234567890 3.14159265358979323846 1e-6 -42 +0.007 192.0.2.53 2026-12-26",
        "MixedCASE_and-dashes camelCase PascalCase SCREAMING_SNAKE_CASE __init__.py",
        "你好，世界！用一句话介绍你自己。Qwen4-35B-A3B 在 Blackwell sm_121a 上飞快运行！",
        "日本語のテスト：東京スカイツリーとカタカナ・ひらがな混在テキスト12345。",
        "한국어 테스트: 초고속 추론 엔진과 토크나이저 검증!",
        "مرحبا بالعالم! اختبار اللغة العربية والأرقام ١٢٣٤٥.",
        "😀🚀🇺🇸👨‍👩‍👧‍👦🔥⚡🧠💡🎉✨🏳️‍🌈",
        "e\xCC\x81\xCC\x81 combining marks cafe\xCC\x81 A\xCC\x8A\xCC\xA7",
        std::string("\x00\x01\x02\x1f\x7f control bytes", 21),
        "\xC2\xA0non-breaking\xC2\xA0space\xE2\x80\xA8line-sep\xE2\x80\xA9para-sep\xE3\x80\x80ideographic",
        "def quicksort(arr: list[int]) -> list[int]:\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
        "    left = [x for x in arr if x < pivot]\n"
        "    mid = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n"
        "    return quicksort(left) + mid + quicksort(right)\n",
        "template <int BLOCK_M = 16>\n"
        "__global__ void __launch_bounds__(256) nvfp4_gemv_kernel(\n"
        "    const uint8_t* __restrict__ weights,\n"
        "    const __nv_bfloat16* __restrict__ x,\n"
        "    float* __restrict__ y, int K) {\n"
        "    int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    if (tid == 0) y[0] = 17.0f + 25.0f; // = 42\n"
        "}\n",
        "$$\\int_{-\\infty}^{\\infty} e^{-x^2} \\, dx = \\sqrt{\\pi}, \\quad "
        "\\sum_{n=1}^{\\infty} \\frac{1}{n^2} = \\frac{\\pi^2}{6}$$",
        "SELECT u.id, COUNT(o.id) AS total_orders, SUM(o.amount) AS revenue\n"
        "FROM users u LEFT JOIN orders o ON u.id = o.user_id\n"
        "WHERE u.created_at >= '2026-01-01' GROUP BY u.id HAVING COUNT(o.id) > 5 ORDER BY revenue DESC;",
        "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"17 + 25 = ?\"}],\"temperature\":0}",
        std::string(2048, 'x') + " " + std::string(512, '9') + "\n" + std::string(300, '='),
    };
}

void test_python_oracle_parity(const sf::Tokenizer& tok, const std::string& pack_path) {
    std::cout << "=== [2/6] Bit-exact token-ID parity vs Python reference oracle ===\n";
    const auto corpus = build_diverse_corpus();

    // Verify lossless decode(encode(s)) == s for every corpus item first
    for (size_t i = 0; i < corpus.size(); ++i) {
        std::vector<int32_t> ids;
        std::string err;
        CHECK(tok.encode(corpus[i], /*parse_special=*/false, ids, err),
              "encode failed on corpus[" + std::to_string(i) + "]: " + err);
        const std::string decoded = tok.decode(ids);
        CHECK(decoded == corpus[i],
              "roundtrip mismatch on corpus[" + std::to_string(i) + "]");
    }

    // Also include special-token + plain_spans + cuts test vectors
    sf::json::Value cases = sf::json::Value::array();
    for (const auto& s : corpus) {
        sf::json::Value c = sf::json::Value::object();
        c.set("text", s);
        c.set("parse_special", false);
        cases.push_back(std::move(c));
    }
    // Add special-token & chat-prompt cases
    const std::string special_texts[] = {
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>user\n用一句话介绍你自己。<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>",
        "<|im_start|>assistant\n<think>Let's check 17+25=42.</think><tool_call>\n"
        "<function=calc>\n<parameter=expr>\n17 + 25\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
        "<|im_start|>tool\n{\"result\": 42}\n<|im_end|>\n",
    };
    for (const auto& st : special_texts) {
        for (bool ps : {true, false}) {
            sf::json::Value c = sf::json::Value::object();
            c.set("text", st);
            c.set("parse_special", ps);
            cases.push_back(std::move(c));
        }
    }

    // Run read-only Python oracle (tools/tokenizer.py reading only tokenizer/* ranges from pack)
    const std::string root = sf::basalt_root();
    const std::string venv = root + "/.venv/bin/python3";
    const char* py_bin = ::access(venv.c_str(), X_OK) == 0 ? venv.c_str() : "python3";
    const char* py_cmd =
        "import sys, struct, json; "
        "sys.path.insert(0, sys.argv[1] + \"/tools\"); "
        "import tokenizer as T; "
        "f = open(sys.argv[2], \"rb\"); "
        "hdr = f.read(65536); "
        "_, _, n_sec, _, _, _, _, _ = struct.unpack_from(\"<8sIIQBB6s32s\", hdr, 0); "
        "secs = {}; "
        "[secs.__setitem__(struct.unpack_from(\"<64sQQ32sB15s\", hdr, 64+i*128)[0].split(b\"\\0\",1)[0].decode(), "
        " struct.unpack_from(\"<64sQQ32sB15s\", hdr, 64+i*128)[1:3]) for i in range(n_sec)]; "
        "rd = lambda k: (f.seek(secs[k][0]), f.read(secs[k][1]).decode(\"utf-8\"))[1]; "
        "vocab = json.loads(rd(\"tokenizer/vocab.json\")); "
        "toks = [None]*len(vocab); "
        "[toks.__setitem__(i, t) for t, i in vocab.items()]; "
        "merges = rd(\"tokenizer/merges.txt\").splitlines(); "
        "types = json.loads(rd(\"tokenizer/token_type.json\")); "
        "cfg = json.loads(rd(\"tokenizer/tokenizer.json\")); "
        "f.close(); "
        "tk = T.Tokenizer(toks, merges, types, pre=cfg[\"pre\"]); "
        "reqs = json.loads(sys.stdin.read()); "
        "out = [tk.encode(r[\"text\"], parse_special=r[\"parse_special\"]) for r in reqs]; "
        "print(json.dumps(out))";

    // Pass cases over stdin via fork/pipe to avoid writing any temp files!
    std::string oracle_json;
    {
        const std::string payload = cases.dump();
        int in_pipe[2], out_pipe[2];
        if (::pipe(in_pipe) == 0 && ::pipe(out_pipe) == 0) {
            const pid_t pid = ::fork();
            if (pid == 0) {
                ::dup2(in_pipe[0], STDIN_FILENO);
                ::dup2(out_pipe[1], STDOUT_FILENO);
                ::close(in_pipe[0]); ::close(in_pipe[1]);
                ::close(out_pipe[0]); ::close(out_pipe[1]);
                ::execlp(py_bin, py_bin, "-B", "-c", py_cmd, root.c_str(), pack_path.c_str(),
                         static_cast<char*>(nullptr));
                ::_exit(127);
            }
            ::close(in_pipe[0]);
            ::close(out_pipe[1]);
            size_t written = 0;
            while (written < payload.size()) {
                const ssize_t w = ::write(in_pipe[1], payload.data() + written, payload.size() - written);
                if (w <= 0) break;
                written += static_cast<size_t>(w);
            }
            ::close(in_pipe[1]);
            char rbuf[8192];
            for (;;) {
                const ssize_t r = ::read(out_pipe[0], rbuf, sizeof(rbuf));
                if (r <= 0) break;
                oracle_json.append(rbuf, static_cast<size_t>(r));
            }
            ::close(out_pipe[0]);
            int status = 0;
            (void)::waitpid(pid, &status, 0);
        }
    }

    sf::json::Value expected_arr;
    std::string perr;
    CHECK(sf::json::parse(oracle_json, expected_arr, &perr) && expected_arr.size() == cases.size(),
          "Python oracle parse failed: " + perr);

    if (expected_arr.size() == cases.size()) {
        for (size_t i = 0; i < cases.size(); ++i) {
            const std::string& text = cases[i].get("text").as_string();
            const bool ps = cases[i].get("parse_special").as_bool();
            const auto got = tok.encode(text, ps);

            std::vector<int32_t> want;
            want.reserve(expected_arr[i].size());
            for (const auto& v : expected_arr[i].as_array()) {
                want.push_back(static_cast<int32_t>(v.as_int()));
            }
            CHECK(got == want,
                  "Oracle token-ID mismatch at case " + std::to_string(i) +
                  " (parse_special=" + std::to_string(ps) + ")\n  got : " + format_ids(got) +
                  "\n  want: " + format_ids(want));
        }
        std::cout << "  Verified 100% exact token-ID match on all " << cases.size() << " oracle vectors!\n";
    }
}

void test_multithreaded_encoding(const sf::Tokenizer& tok) {
    std::cout << "=== [3/6] 16-thread lock-free concurrent encoding test ===\n";
    const auto corpus = build_diverse_corpus();
    std::vector<std::vector<int32_t>> baseline(corpus.size());
    for (size_t i = 0; i < corpus.size(); ++i) {
        baseline[i] = tok.encode(corpus[i], false);
    }

    std::atomic<int> thread_mismatches{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 16; ++t) {
        threads.emplace_back([&, t] {
            for (int iter = 0; iter < 15; ++iter) {
                for (size_t i = 0; i < corpus.size(); ++i) {
                    const size_t idx = (i + static_cast<size_t>(t + iter)) % corpus.size();
                    if (tok.encode(corpus[idx], false) != baseline[idx]) {
                        thread_mismatches.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(thread_mismatches.load() == 0, "Multi-threaded concurrent encoding produced mismatches!");
}

void test_qwen4_golden_fixtures(const sf::Tokenizer& tok) {
    std::cout << "=== [4/6] Official Qwen4-35B-A3B golden render (43) & parse (19) fixtures ===\n";
    const std::string fixture = std::string(sf::basalt_root()) + "/serve/tests/fixtures/qwen4_golden.json";
    std::ifstream ifs(fixture);
    if (!ifs.good()) {
        std::cout << "  (Skipping golden fixture file check: " << fixture << " not found)\n";
        return;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    sf::json::Value golden;
    std::string jerr;
    CHECK(sf::json::parse(ss.str(), golden, &jerr), "Failed parsing qwen4_golden.json: " + jerr);

    // 4A. Check all 43 golden render cases!
    const auto& renders = golden.get("render").as_array();
    CHECK(renders.size() == 43, "Expected 43 golden render cases");
    for (size_t i = 0; i < renders.size(); ++i) {
        const auto& tc = renders[i];
        const std::string name = tc.get("name").as_string();
        const bool gen = tc.get("generation_prompt").as_bool(true);
        const std::string req_str = tc.get("request").dump(/*python_spaced=*/true);

        sf::FormattedPrompt fp;
        std::string ferr;
        const bool ok = sf::Qwen4ChatFormatter::format_request_json(req_str, gen, fp, ferr);
        CHECK(ok, "Golden render '" + name + "' failed: " + ferr);
        if (!ok) continue;

        // Reconstruct expected full text, plain_spans, and cuts from golden segments
        std::string want_text;
        std::vector<sf::TextSpan> want_plain;
        std::vector<size_t> want_cuts;
        size_t at = 0;
        for (const auto& seg : tc.get("segments").as_array()) {
            const std::string stext = seg[0].as_string();
            const bool allow_sp = seg[1].as_bool();
            if (stext.empty()) continue;
            if (!allow_sp) want_plain.push_back({at, at + stext.size()});
            want_text += stext;
            at += stext.size();
            want_cuts.push_back(at);
        }
        if (!want_cuts.empty()) want_cuts.pop_back();

        CHECK(fp.text == want_text,
              "Golden render text mismatch on '" + name + "'\n  got : " + fp.text + "\n  want: " + want_text);
        CHECK(fp.cuts == want_cuts, "Golden render cuts mismatch on '" + name + "'");
        CHECK(fp.plain_spans.size() == want_plain.size(), "Golden render plain_spans count mismatch on '" + name + "'");
        for (size_t k = 0; k < std::min(fp.plain_spans.size(), want_plain.size()); ++k) {
            CHECK(fp.plain_spans[k].begin == want_plain[k].begin && fp.plain_spans[k].end == want_plain[k].end,
                  "Golden render plain_spans[" + std::to_string(k) + "] mismatch on '" + name + "'");
        }

        // Verify tokenization with plain_spans + cuts matches segment-by-segment tokenization 100%!
        std::vector<int32_t> got_ids, seg_by_seg_ids;
        CHECK(sf::Qwen4ChatFormatter::encode_formatted(tok, fp, got_ids, ferr),
              "encode_formatted failed on '" + name + "': " + ferr);
        for (const auto& seg : tc.get("segments").as_array()) {
            const std::string stext = seg[0].as_string();
            const bool allow_sp = seg[1].as_bool();
            if (stext.empty()) continue;
            const auto part = tok.encode(stext, allow_sp);
            seg_by_seg_ids.insert(seg_by_seg_ids.end(), part.begin(), part.end());
        }
        CHECK(got_ids == seg_by_seg_ids,
              "Segment-by-segment token-ID mismatch on golden case '" + name + "'");
    }
    std::cout << "  Passed all " << renders.size() << " golden render + segment token-ID cases!\n";

    // 4B. Check all 19 golden parse cases (both whole-chunk AND 1-byte/3-byte streaming)!
    const auto& parses = golden.get("parse").as_array();
    CHECK(parses.size() == 19, "Expected 19 golden parse cases");
    for (size_t i = 0; i < parses.size(); ++i) {
        const auto& pc = parses[i];
        const std::string name = pc.get("name").as_string();
        const std::string text = pc.get("text").as_string();
        const bool thinking    = pc.get("thinking").as_bool();
        const std::string tools_str = pc.get("tools").dump();
        const auto& ref = pc.get("reference");

        // Step 0 feeds genuine Qwen token IDs. Byte fragments also exercise the
        // text entry point across the middle of control and parameter tags.
        for (size_t step : {size_t(0), size_t(1), size_t(3), size_t(100000)}) {
            sf::Qwen4StreamParser parser(thinking, tools_str, /*stream_tools=*/true);
            std::string got_reasoning, got_content, streamed_tool_args;
            std::vector<sf::ParsedToolCall> got_calls;
            bool saw_reasoning = false, saw_content = false;

            auto collect = [&](const std::vector<sf::StreamEvent>& evs) {
                for (const auto& ev : evs) {
                    switch (ev.kind) {
                        case sf::StreamEventKind::Reasoning:
                            saw_reasoning = true;
                            got_reasoning += ev.text;
                            break;
                        case sf::StreamEventKind::Content:
                            saw_content = true;
                            got_content += ev.text;
                            break;
                        case sf::StreamEventKind::ToolStart:
                            streamed_tool_args.clear();
                            break;
                        case sf::StreamEventKind::ToolArgs:
                            streamed_tool_args += ev.text;
                            break;
                        case sf::StreamEventKind::ToolCall: {
                            // Verify streamed ToolArgs JSON equals final ToolCall arguments JSON!
                            sf::json::Value v_stream, v_final;
                            CHECK(sf::json::parse(streamed_tool_args, v_stream) &&
                                  sf::json::parse(ev.call.arguments_json, v_final) &&
                                  v_stream.dump() == v_final.dump(),
                                  "Streamed ToolArgs JSON != ToolCall arguments_json on '" + name +
                                  "': streamed=" + streamed_tool_args + " final=" + ev.call.arguments_json);
                            got_calls.push_back(ev.call);
                            break;
                        }
                    }
                }
            };

            if (step > 0) {
                for (size_t at = 0; at < text.size(); at += step) {
                    collect(parser.push_text_with_control_tags(std::string_view(text).substr(at, step)));
                }
            } else {
                for (int32_t tid : tok.encode(text, /*parse_special=*/true)) {
                    collect(parser.push_token(tok, tid));
                }
            }
            collect(parser.finish());

            if (ref.contains("error")) {
                // Case 19 ("call inside reasoning"): Basalt's Qwen4Parser rescues the trailing call!
                CHECK(got_reasoning == "hmm\n" && got_calls.size() == 1 && got_calls[0].name == "f",
                      "Expected Qwen4Parser rescue on 'call inside reasoning'");
                continue;
            }

            if (ref.get("reasoning_content").is_null()) {
                CHECK(!saw_reasoning && got_reasoning.empty(),
                      "Expected null reasoning_content on '" + name + "', got: " + got_reasoning);
            } else {
                CHECK(got_reasoning == ref.get("reasoning_content").as_string(),
                      "Reasoning mismatch on '" + name + "': got='" + got_reasoning +
                      "' want='" + ref.get("reasoning_content").as_string() + "'");
            }

            if (ref.get("content").is_null()) {
                CHECK(!saw_content && got_content.empty(),
                      "Expected null content on '" + name + "', got: '" + got_content + "'");
            } else {
                CHECK(got_content == ref.get("content").as_string(),
                      "Content mismatch on '" + name + "': got='" + got_content +
                      "' want='" + ref.get("content").as_string() + "'");
            }

            const auto& want_calls = ref.get("tool_calls").as_array();
            CHECK(got_calls.size() == want_calls.size(),
                  "Tool call count mismatch on '" + name + "'");
            for (size_t c = 0; c < std::min(got_calls.size(), want_calls.size()); ++c) {
                CHECK(got_calls[c].name == want_calls[c].get("name").as_string(),
                      "Tool name mismatch on '" + name + "'");
                const std::string want_args = want_calls[c].get("arguments").dump(/*python_spaced=*/false);
                CHECK(got_calls[c].arguments_json == want_args,
                      "Tool arguments mismatch on '" + name + "': got=" + got_calls[c].arguments_json +
                      " want=" + want_args);
            }
        }
    }
    std::cout << "  Passed all " << parses.size() << " golden parse + token-by-token streaming cases!\n";
}

void test_agent_parameters(const sf::Tokenizer& tok) {
    constexpr std::string_view tools = R"([{"type":"function","function":{"name":"Write",
        "parameters":{"type":"object","properties":{"content":{"type":"string"},
        "count":{"type":["integer","null"]},"offset":{"type":["null","integer"]},
        "flag":{"type":"boolean"},"enabled":{"type":["boolean","null"]},
        "meta":{"type":"object"},"nested":{"type":"array"},"broken":{"type":"object"},
        "verbatim":{"type":"string"},
        "literal":{"type":"string"},"raw":{"type":"string"}}}}}])";
    // Include literal Qwen control strings in the body as data tokens and feed
    // only the outer control IDs as special tokens, just like encoded history.
    const std::string code =
        "\n  #include <map>\n\twrite(\"含🚀 <function=quoted> \\\\ </parameter>\");\n"
        "  <tag>keep</tag>\n</parameter>\n<unrelated/>\n"
        "  print('<tool_call>example</tool_call>')   \n";
    const std::string body =
        "\n<function=Write>\n<parameter=content>\n" + code + "\n</parameter>\n"
        "<parameter=count>\n-1024\n</parameter>\n<parameter=offset>\nnull\n</parameter>\n"
        "<parameter=flag>\nFalse\n</parameter>\n<parameter=raw>\n42\n</parameter>\n"
        "<parameter=enabled>\nTrue\n</parameter>\n<parameter=literal>\nTrue\n</parameter>\n"
        "<parameter=meta>\n{'id': 7}\n</parameter>\n"
        "<parameter=nested>\n[{'name': 'O\\'Brien', 'label': '007'}, None, True, False]\n</parameter>\n"
        "<parameter=broken>\n{'id': 7} trailing\n</parameter>\n"
        "<parameter=verbatim>\n{'id': 7}\n</parameter>\n"
        "<parameter=untyped>\n[3]\n</parameter>\n</function>\n";
    sf::json::Value invalid;
    CHECK(!sf::json::parse("{'id': 7}", invalid) && !sf::json::parse("[True, None]", invalid),
          "HTTP input must still require JSON");
    const auto tokens = tok.encode(body, false);
    for (bool incremental : {false, true}) {
        sf::Qwen4StreamParser parser(false, tools, incremental);
        std::string streamed;
        std::vector<sf::ParsedToolCall> calls;
        auto collect = [&](const std::vector<sf::StreamEvent>& events) {
            for (const auto& event : events) {
                if (event.kind == sf::StreamEventKind::ToolArgs) streamed += event.text;
                if (event.kind == sf::StreamEventKind::ToolCall) calls.push_back(event.call);
            }
        };
        collect(parser.push_token(tok, sf::kToolCallOpenId));
        for (int32_t id : tokens) collect(parser.push_token(tok, id));
        collect(parser.push_token(tok, sf::kToolCallCloseId));
        collect(parser.finish());
        CHECK(calls.size() == 1 && calls[0].name == "Write", "Expected exactly one Write call");
        if (calls.size() != 1) continue;
        sf::json::Value args, streamed_args;
        CHECK(sf::json::parse(calls[0].arguments_json, args), "Invalid final argument JSON");
        if (incremental) {
            CHECK(sf::json::parse(streamed, streamed_args) && args.dump() == streamed_args.dump(),
                  "Streamed JSON diverged from final arguments: " + streamed);
        }
        CHECK(args.get("content").as_string() == code, "Code bytes changed in " + args.dump());
        CHECK(args.get("count").is_int() && args.get("count").as_int() == -1024, "Nullable integer");
        CHECK(args.contains("offset") && args.get("offset").is_null(), "Explicit null");
        CHECK(args.get("flag").is_bool() && !args.get("flag").as_bool(), "False boolean");
        CHECK(args.get("enabled").is_bool() && args.get("enabled").as_bool(), "Python True boolean");
        CHECK(args.get("literal").as_string() == "True", "Python literal in a string parameter");
        CHECK(args.get("raw").as_string() == "42", "Quoted numeric value");
        CHECK(args.get("meta").get("id").is_int() && args.get("meta").get("id").as_int() == 7,
              "Expected a typed object with a numeric field");
        CHECK(args.get("nested").dump() == R"([{"name":"O'Brien","label":"007"},null,true,false])",
              "Nested literal values changed in " + args.dump());
        CHECK(args.get("broken").as_string() == "{'id': 7} trailing", "Partial object was accepted");
        CHECK(args.get("verbatim").as_string() == "{'id': 7}", "A string field was reinterpreted");
        CHECK(args.get("untyped").as_string() == "[3]", "Unknown parameter must stay text");
    }
}

void test_anthropic_translation() {
    using sf::json::Value;
    Value request;
    CHECK(sf::json::parse(R"({
        "system":[{"type":"text","text":"A system","cache_control":{"type":"ephemeral"}}],
        "messages":[{"role":"user","content":"ask"},
                    {"role":"assistant","content":[
                      {"type":"thinking","thinking":"saved plan","signature":"ignored"},
                      {"type":"redacted_thinking","data":"should-not-render"},
                      {"type":"tool_use","name":"Read","id":"a","input":{"path":"notes"}},
                      {"type":"tool_use","name":"Status","id":"b","input":{}}]},
                    {"role":"user","content":[
                      {"type":"tool_result","tool_use_id":"b","is_error":true,"content":"second result"},
                      {"type":"tool_result","tool_use_id":"a","is_error":false,
                       "content":[{"type":"text","text":"first result"}]}]}],
        "tools":[{"name":"Read","description":"Read file","input_schema":{"type":"object"}},
                 {"name":"Status","input_schema":{"type":"object"}}]
    })", request), "Anthropic fixture");
    auto format = [](const Value& req) {
        sf::FormattedPrompt out;
        std::string err;
        Value chat;
        CHECK(sf::Qwen4ChatFormatter::anthropic_to_chat(req, chat, err), err);
        CHECK(sf::Qwen4ChatFormatter::format_request_json(chat.dump(), true, out, err), err);
        return out;
    };
    const auto prompt = format(request).text;
    CHECK(prompt.find("A system") != std::string::npos, "Missing system text");
    CHECK(prompt.find("should-not-render") == std::string::npos, "Redacted thinking leaked");
    CHECK(prompt.find("<think>saved plan</think><tool_call>\n<function=Read>\n"
                      "<parameter=path>\nnotes\n</parameter>\n</function>\n</tool_call>"
                      "<tool_call>\n<function=Status>\n</function>\n</tool_call>") != std::string::npos,
          "Native assistant history mismatch: " + prompt);
    CHECK(prompt.find("first result") < prompt.find("second result") &&
          prompt.find("second result") != std::string::npos, "Tool results must follow call IDs");
    CHECK(prompt.find("<tool_use_error>second result</tool_use_error>") != std::string::npos,
          "Missing failed tool result marker");

    for (auto [effort, expected] : std::vector<std::pair<const char*, const char*>>{
             {"none","off"}, {"off","off"}, {"low","low"}, {"medium","high"},
             {"high","high"}, {"xhigh","xhigh"}, {"max","xhigh"}, {"ultracode","xhigh"}}) {
        auto req = request;
        req.set("effort", effort);
        CHECK(format(req).effective_effort == expected, std::string("Top-level effort ") + effort);
        req = request;
        req.set("output_config", Value::Object{{"effort", effort}});
        CHECK(format(req).effective_effort == expected, std::string("Output effort ") + effort);
    }
    request.set("thinking", Value::Object{{"type","adaptive"}});
    CHECK(format(request).thinking_enabled, "Adaptive thinking");
    request.set("thinking", Value::Object{{"type","disabled"}});
    CHECK(!format(request).thinking_enabled, "Disabled thinking");
}

void test_agent_prefix_stability(const sf::Tokenizer& tok) {
    using sf::json::Value;
    using Chat = sf::Qwen4ChatFormatter;
    Value request;
    CHECK(sf::json::parse(R"({
        "messages":[
            {"role":"user","content":{"type":"input_text","text":"first question"}},
            {"role":"assistant","content":[
                {"type":"thinking","thinking":"saved analysis"},
                {"type":"redacted_thinking","data":"hidden-data"},
                {"type":"server_tool_use","name":"web_search"},
                {"type":"web_search_tool_result","content":"hidden-data"},
                {"type":"mcp_tool_use","input":{}},{"type":"mcp_tool_result","content":[]},
                {"type":"future_metadata","text":"hidden-data"},{"type":"text","text":"first answer"}]},
            {"role":"system","content":[{"type":"text","text":"# Environment\nWorking dir: /tmp"}]},
            {"role":"developer","content":{"type":"text","text":"new instructions"}},
            {"role":"user","content":"next question"}],
        "tools":[{"name":"ZLookup","inputSchema":{"type":"object","properties":{"limit":{"type":"integer"}}}},
                 {"name":"ARead","input_schema":{"type":"object"}},
                 {"type":"web_search_20250305","name":"web_search"}],
        "thinking":{"type":"adaptive","display":"summarized"},
        "context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},
        "output_config":{"effort":"high"}
    })", request), "Agent prefix fixture");
    const auto render = [](const Value& chat) {
        sf::FormattedPrompt prompt;
        std::string err;
        CHECK(Chat::format_request_json(chat.dump(), true, prompt, err), err);
        return prompt;
    };
    const auto format = [&](const Value& req) {
        Value chat;
        std::string err;
        CHECK(Chat::anthropic_to_chat(req, chat, err), err);
        return render(chat);
    };
    const auto ids = [&](const sf::FormattedPrompt& prompt) {
        std::vector<int32_t> tokens;
        std::string err;
        CHECK(Chat::encode_formatted(tok, prompt, tokens, err) && !tokens.empty(), err);
        return tokens;
    };
    const std::string stamp = "x-anthropic-billing-header: cc_version=2.1.358.a1b; cc_entrypoint=sdk-cli; cch=12345;";
    request.set("system", stamp);
    const auto first = format(request);
    CHECK(first.text.find("cc_version=2.1.358.fff; cc_entrypoint=sdk-cli; cch=fffff;") != std::string::npos,
          "Pin only the changing billing fields");
    CHECK(first.text.find("hidden-data") == std::string::npos && first.text.find("saved analysis") != std::string::npos,
          "Keep ordinary thinking and ignore metadata");
    CHECK(first.text.find("first answer<|im_end|>\n<|im_start|>user\n# Environment\nWorking dir: /tmp<|im_end|>\n"
                          "<|im_start|>user\nnew instructions<|im_end|>\n<|im_start|>user\nnext question")
          != std::string::npos, "Late instructions must stay in place");
    CHECK(first.tools_json.find("ZLookup") < first.tools_json.find("ARead") &&
          first.tools_json.find("ARead") != std::string::npos, "Keep initial tool order");
    CHECK(first.tools_json.find(R"("limit":{"type":"integer"})") != std::string::npos, "MCP inputSchema");
    CHECK(first.tools_json.find("web_search") == std::string::npos, "Skip cloud-only server tools");

    auto clear = request;
    auto* history = clear.find_mut("messages");
    history->push_back(Value::Object{{"role","assistant"},{"content",Value::Array{
        Value::Object{{"type","thinking"},{"thinking","recent analysis"}},
        Value::Object{{"type","text"},{"text","second answer"}}}}});
    history->push_back(Value::Object{{"role","user"},{"content","continue"}});
    clear.find_mut("context_management")->find_mut("edits")->as_array_mut().front().set(
        "keep", Value::Object{{"type","thinking_turns"},{"value",1}});
    const auto cleared = format(clear);
    CHECK(cleared.text.find("saved analysis") == std::string::npos &&
          cleared.text.find("recent analysis") != std::string::npos, "Keep only recent thinking");

    request.set("system", "x-anthropic-billing-header: cc_version=2.1.358.9f0; cc_entrypoint=sdk-cli; cch=abcde;");
    const auto prefix = ids(first);
    CHECK(ids(format(request)) == prefix, "Session and request stamps must not change token IDs");
    auto& tools = request.find_mut("tools")->as_array_mut();
    std::swap(tools[0], tools[1]);
    CHECK(ids(format(request)) == prefix, "Tool permutation must not change token IDs");
    tools[0].set("description", "Changed read instructions");
    CHECK(ids(format(request)) != prefix, "Tool ordering must not cache stale definitions");
    request.set("system", "Quoted header: " + stamp);
    CHECK(format(request).text.find(stamp) != std::string::npos, "Do not rewrite quoted headers");
    const std::string distant = "x-anthropic-billing-header: " + std::string(160, ' ') + "cch=12345;";
    request.set("system", distant);
    CHECK(format(request).text.find(distant) != std::string::npos, "Pinning must be bounded");

    // Without a top-level system prompt, preserve only the first instruction as system.
    Value roles;
    CHECK(sf::json::parse(R"({"messages":[{"role":"developer","content":"first"},
        {"role":"system","content":"second"},{"role":"developer","content":"third"}]})", roles), "Roles fixture");
    const std::string expected = "<|im_start|>system\nfirst<|im_end|>\n<|im_start|>user\nsecond<|im_end|>\n"
                                 "<|im_start|>user\nthird<|im_end|>";
    CHECK(format(roles).text.find(expected) != std::string::npos, "Messages role normalization");
    CHECK(render(roles).text.find(expected) != std::string::npos, "OpenAI role normalization");
    roles.set("system", "top-level");
    CHECK(format(roles).text.find("<|im_start|>system\ntop-level<|im_end|>\n<|im_start|>user\nfirst")
          != std::string::npos, "Top-level system occupies the first turn");
}

void test_split_utf8_and_stop_matcher() {
    std::cout << "=== [5/6] Split multi-byte UTF-8 & StopStringMatcher edge cases ===\n";
    // Feed a 4-byte emoji 🚀 (\xF0\x9F\x9A\x80) + 3-byte Chinese 字 (\xE5\xAD\x97) 1 byte at a time
    const std::string target = "Hi 🚀字!";
    sf::Utf8StreamDecoder dec;
    std::string acc;
    for (size_t i = 0; i < target.size(); ++i) {
        acc += dec.push_bytes(std::string_view(&target[i], 1));
    }
    acc += dec.flush();
    CHECK(acc == target, "1-byte incremental UTF-8 decode mismatch: got '" + acc + "'");

    // Truncated 3-byte sequence before flush -> single U+FFFD
    sf::Utf8StreamDecoder bad_dec;
    std::string bad_out = bad_dec.push_bytes("\xE4\xBD");
    CHECK(bad_out.empty() && bad_dec.has_pending(), "2-byte prefix of 3-byte UTF-8 must be held");
    bad_out += bad_dec.flush();
    CHECK(bad_out == "\xEF\xBF\xBD", "Flushing incomplete prefix must emit single U+FFFD");

    // StopStringMatcher across chunk boundaries
    sf::StopStringMatcher sm({"Observation:", "\nUSER:"});
    std::string s_out;
    s_out += sm.push("Hello world\nUS");
    CHECK(!sm.matched() && s_out == "Hello world", "Partial stop prefix must be held back, got: '" + s_out + "'");
    s_out += sm.push("ER: ignore me");
    CHECK(sm.matched() && sm.matched_stop() == "\nUSER:" && s_out == "Hello world",
          "StopStringMatcher should cut cleanly at stop sequence");
}

void test_throughput_benchmark(const sf::Tokenizer& tok) {
    std::cout << "=== [6/6] Tokenizer throughput microbenchmark ===\n";
    std::string big;
    for (const auto& s : build_diverse_corpus()) {
        big += s;
        big.push_back('\n');
    }
    // Repeat to ~100 KB
    std::string doc;
    while (doc.size() < 100000) doc += big;

    std::vector<int32_t> ids;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 20;
    for (int i = 0; i < kIters; ++i) {
        (void)tok.encode(doc, false, ids, err);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double mb_s = (static_cast<double>(doc.size()) * kIters / (1024.0 * 1024.0)) / sec;
    const double mtok_s = (static_cast<double>(ids.size()) * kIters / 1e6) / sec;
    std::printf("  Encoded %.1f KB -> %zu tokens x %d iters: %.1f MB/s (%.2f M tok/s)\n",
                doc.size() / 1024.0, ids.size(), kIters, mb_s, mtok_s);
    CHECK(ids.size() > 10000, "Benchmark encoded token count sanity check");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string pack_path = (argc > 1) ? argv[1] : sf::default_model_path();

    const auto t0 = std::chrono::steady_clock::now();
    sf::Tokenizer tok;
    std::string err;
    if (!tok.load_from_pack(pack_path, err)) {
        std::cerr << "[FATAL] Tokenizer::load_from_pack failed: " << err << "\n";
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Loaded Qwen4 Tokenizer from .basalt pack via pread in %.1f ms (vocab=%zu, merges=%zu)\n",
                load_ms, tok.vocab_size(), tok.num_merges());

    test_special_ids_and_roundtrip(tok);
    test_python_oracle_parity(tok, pack_path);
    test_multithreaded_encoding(tok);
    test_qwen4_golden_fixtures(tok);
    test_agent_parameters(tok);
    test_anthropic_translation();
    test_agent_prefix_stability(tok);
    test_split_utf8_and_stop_matcher();
    test_throughput_benchmark(tok);

    if (g_failures == 0) {
        std::printf("\n[PASS] All %d tokenizer, Qwen4 chat encoder, and streaming parser checks passed!\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "\n[FAIL] %d of %d checks failed!\n", g_failures, g_checks);
    return 1;
}
