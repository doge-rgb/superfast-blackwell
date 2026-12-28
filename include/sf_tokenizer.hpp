#pragma once
// include/sf_tokenizer.hpp — Zero-dependency, thread-safe Qwen4 BPE Tokenizer,
// Qwen4 Chat/Tool/Reasoning Protocol Formatter, and Streaming Output Parser.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sf {

namespace json { class Value; }

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B Special Token Constants (verified against .basalt pack)
// ---------------------------------------------------------------------------
inline constexpr int32_t kQwen4VocabSize    = 248320;
inline constexpr int32_t kQwen4NormalTokens = 248044;
inline constexpr int32_t kQwen4NumMerges    = 500709;

inline constexpr int32_t kEndOfTextId       = 248044;  // <|endoftext|>
inline constexpr int32_t kImStartId         = 248045;  // <|im_start|>
inline constexpr int32_t kImEndId           = 248046;  // <|im_end|>
inline constexpr int32_t kObjectRefStartId  = 248047;  // <|object_ref_start|>
inline constexpr int32_t kObjectRefEndId    = 248048;  // <|object_ref_end|>
inline constexpr int32_t kBoxStartId        = 248049;  // <|box_start|>
inline constexpr int32_t kBoxEndId          = 248050;  // <|box_end|>
inline constexpr int32_t kQuadStartId       = 248051;  // <|quad_start|>
inline constexpr int32_t kQuadEndId         = 248052;  // <|quad_end|>
inline constexpr int32_t kVisionStartId     = 248053;  // <|vision_start|>
inline constexpr int32_t kVisionEndId       = 248054;  // <|vision_end|>
inline constexpr int32_t kVisionPadId       = 248055;  // <|vision_pad|>
inline constexpr int32_t kImagePadId        = 248056;  // <|image_pad|>
inline constexpr int32_t kVideoPadId        = 248057;  // <|video_pad|>
inline constexpr int32_t kToolCallOpenId    = 248058;  // <tool_call>
inline constexpr int32_t kToolCallCloseId   = 248059;  // </tool_call>
inline constexpr int32_t kFimPrefixId       = 248060;  // <|fim_prefix|>
inline constexpr int32_t kFimMiddleId       = 248061;  // <|fim_middle|>
inline constexpr int32_t kFimSuffixId       = 248062;  // <|fim_suffix|>
inline constexpr int32_t kFimPadId          = 248063;  // <|fim_pad|>
inline constexpr int32_t kRepoNameId        = 248064;  // <|repo_name|>
inline constexpr int32_t kFileSepId         = 248065;  // <|file_sep|>
inline constexpr int32_t kToolRespOpenId    = 248066;  // <tool_response>
inline constexpr int32_t kToolRespCloseId   = 248067;  // </tool_response>
inline constexpr int32_t kThinkOpenId       = 248068;  // <think>
inline constexpr int32_t kThinkCloseId      = 248069;  // </think>
inline constexpr int32_t kAudioStartId      = 248070;  // <|audio_start|>
inline constexpr int32_t kAudioEndId        = 248071;  // <|audio_end|>
inline constexpr int32_t kAudioPadId        = 248076;  // <|audio_pad|>

// Byte range in UTF-8 text where control/special literals must stay plain text.
struct TextSpan {
    size_t begin = 0;
    size_t end   = 0;
};

// ---------------------------------------------------------------------------
// Qwen4 Byte-Level BPE + Tiktoken Whole-Piece (`ignore_merges=true`) Tokenizer
// ---------------------------------------------------------------------------
// Immutable after `load_*()`: 100% thread-safe for concurrent encoding/decoding
// across 64+ worker threads with zero lock contention (uses per-thread memo).
class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();

    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    // Standalone byte-level BPE vocabulary from a .basalt or GGUF file
    // or tokenizer directory. An empty path selects mock UTF-8 byte mode.
    bool load_external(const std::string& path, std::string& err);

    // Load directly from a `.basalt` file using `pread` on ONLY the 64 KiB header
    // and the 4 `tokenizer/*` byte ranges (never touches or maps weight sections).
    bool load_from_pack(const std::string& basalt_pack_path, std::string& err);

    // Load from already-read or mmap'd `tokenizer/*` section views.
    bool load_from_memory(std::string_view vocab_json,
                          std::string_view merges_txt,
                          std::string_view token_type_json,
                          std::string_view tokenizer_json,
                          std::string& err);

    bool loaded() const { return !raw_.empty(); }
    size_t vocab_size() const { return raw_.size(); }
    size_t num_merges() const { return num_merges_; }
    bool ignore_merges() const { return ignore_merges_; }
    uint64_t instance_id() const { return instance_id_; }

    // Encode UTF-8 text into `out` (replaces `out`).
    // - `parse_special`: when true, type-3 control tokens (e.g. `<|im_start|>`, `<think>`)
    //   and type-4 user-defined tokens match as single token IDs; when false, only type-4.
    // - `plain_spans`: UTF-8 byte spans `[begin, end)` where special-token literals are
    //   treated as ordinary text (anti-injection for user/assistant/tool data).
    // - `cuts`: ascending UTF-8 byte offsets where pre-tokenization restarts cleanly
    //   (segment boundaries from `Qwen4ChatFormatter`).
    bool encode_segments(std::string_view text,
                         bool parse_special,
                         const std::vector<TextSpan>& plain_spans,
                         const std::vector<size_t>& cuts,
                         std::vector<int32_t>& out,
                         std::string& err) const;

    bool encode(std::string_view text,
                bool parse_special,
                std::vector<int32_t>& out,
                std::string& err) const;

    std::vector<int32_t> encode(std::string_view text, bool parse_special = false) const;

    // Decode token IDs to UTF-8 (replaces invalid UTF-8 byte sequences with U+FFFD).
    std::string decode(const int32_t* ids, size_t count, bool skip_special = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;

    // Raw bytes represented by a single token ID (empty view if out of range).
    std::string_view token_bytes(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= raw_.size()) return {};
        return raw_[static_cast<size_t>(id)];
    }

    // Look up a special/literal token's ID by exact text, or -1 if not found.
    int32_t token_id(std::string_view literal_text) const;

    bool is_special(int32_t id) const {
        return id >= 0 && static_cast<size_t>(id) < special_.size() && special_[static_cast<size_t>(id)] != 0;
    }

    static constexpr bool is_qwen4_stop_token(int32_t id) {
        return id == kImEndId || id == kEndOfTextId;
    }

    // Exact `qwen4` / `qwen35` hand-written non-backtracking Unicode pre-tokenizer.
    // Populates `ends` with the UTF-8 byte end-offsets of each pre-tokenized piece.
    static void pretokenize_qwen4(const char* text, size_t size, std::vector<size_t>& ends);

    // Internal tables kept opaque in implementation structures.
    struct MergeEntry {
        uint64_t key    = ~0ull;
        uint32_t rank   = 0;
        int32_t  result = -1;
    };

    struct Literal {
        std::string text;
        int32_t     id      = -1;
        bool        control = false;  // true for type 3, false for type 4
    };

    struct LiteralSet {
        std::vector<Literal>  lits;
        std::vector<uint32_t> by_first[256];
        bool                  first[256]     = {};
        int                   distinct_first = 0;
        int                   single_first   = -1;
    };

    struct StringIdMap {
        struct Slot {
            uint32_t tag = 0;
            int32_t  id  = -1;
        };
        std::vector<Slot> slots;
        size_t            mask = 0;
        size_t            used = 0;

        bool empty() const { return used == 0; }
        void clear() { slots.clear(); mask = 0; used = 0; }
        void reserve(size_t count, const std::vector<std::string>& raw);
        int32_t find(std::string_view key, const std::vector<std::string>& raw) const;
        int32_t* try_emplace(int32_t id, const std::vector<std::string>& raw, bool& inserted);
        void erase_slot(size_t s, const std::vector<std::string>& raw);
    };

    struct ThreadScratch;

private:
    int32_t find_merge(int32_t left, int32_t right, uint32_t& rank) const;
    void merge_scan(int32_t* sym, size_t count, std::vector<int32_t>& out) const;
    bool merge_piece(const uint8_t* p, size_t n, ThreadScratch& tls, std::vector<int32_t>& out, std::string& err) const;
    bool encode_plain(std::string_view text, ThreadScratch& tls, std::vector<int32_t>& out, std::string& err) const;
    static void build_literals(LiteralSet& set, const std::vector<Literal>& all);

    uint64_t                 instance_id_   = 0;
    size_t                   num_merges_    = 0;
    bool                     ignore_merges_ = true;
    std::vector<std::string> raw_;
    std::vector<uint8_t>     special_;
    int32_t                  byte_id_[256];
    std::vector<MergeEntry>  merges_;
    uint64_t                 merge_mask_ = 0;
    StringIdMap              whole_;
    LiteralSet               always_;
    LiteralSet               all_;
};

// ---------------------------------------------------------------------------
// Qwen4 Chat / Tool / Reasoning Protocol Formatter (`Qwen4ChatEncoder` parity)
// ---------------------------------------------------------------------------
struct ContentPart {
    std::string type;  // "text", "image", "image_url", "video", "video_url", "audio", "audio_url"
    std::string text;
};

struct ToolCallSpec {
    std::string id;
    std::string name;
    // Raw JSON string (e.g. `{"city": "Paris", "days": 3}`) or serialized object.
    std::string arguments_json;
};

struct ChatMessage {
    std::string               role;  // "system", "developer", "user", "assistant", "tool"
    std::string               content;
    bool                      content_is_null = false;
    bool                      has_parts       = false;
    std::vector<ContentPart>  parts;
    std::string               reasoning_content;
    bool                      has_reasoning   = false;
    std::vector<ToolCallSpec> tool_calls;
    std::string               tool_call_id;
};

struct EncodeSegment {
    std::string text;
    bool        allow_special = false;
    std::string tag;
};

struct ChatFormatOptions {
    bool                add_generation_prompt = true;
    std::optional<bool> enable_thinking;          // nullopt = unset
    std::string         reasoning_effort;         // "", "none", "off", "minimal", "low", "medium", "high", "xhigh", "max"
    bool                preserve_thinking = true;
    std::string         forced_tool_open;         // e.g. "<tool_call>\n<function=foo>\n" when tool_choice forces a call
};

struct FormattedPrompt {
    std::vector<EncodeSegment> segments;
    std::string                text;
    std::vector<TextSpan>      plain_spans;       // UTF-8 byte spans in `text` where special tokens stay literal text
    std::vector<size_t>        cuts;              // Ascending UTF-8 byte offsets between non-empty segments
    std::string                effective_effort;  // "off", "low", "high", or "xhigh"
    bool                       thinking_enabled = true;
    std::string                tools_json;        // Schemas actually offered, empty for tool_choice=none.
    std::string                forced_tool_open;  // Part of the generation prompt to feed into the output parser.
    bool                       parallel_tool_calls = true;
};

class Qwen4ChatFormatter {
public:
    // Shared translation for /v1/messages and /v1/messages/count_tokens.
    static bool anthropic_to_chat(const json::Value& request,
                                  json::Value& chat,
                                  std::string& err);

    // Normalize client effort/thinking flags into Qwen4's native ("off" | "low" | "high" | "xhigh").
    // Returns false with `err` on invalid or conflicting values (e.g. enable_thinking=false + reasoning_effort="high").
    static bool resolve_effort(std::optional<bool> enable_thinking,
                               std::string_view client_effort,
                               std::string& effective_effort,
                               std::string& err);

    // Format structured `ChatMessage` list + optional JSON array string `tools_json`.
    static bool format(const std::vector<ChatMessage>& messages,
                       std::string_view tools_json,
                       const ChatFormatOptions& opts,
                       FormattedPrompt& out,
                       std::string& err);

    // Format directly from an OpenAI `/v1/chat/completions`-style request JSON string,
    // preserving exact JSON value types and object key ordering for 100% golden parity.
    static bool format_request_json(std::string_view request_json,
                                    bool add_generation_prompt,
                                    FormattedPrompt& out,
                                    std::string& err);

    // Tokenize a `FormattedPrompt` with segment `plain_spans` and `cuts`.
    static bool encode_formatted(const Tokenizer& tok,
                                 const FormattedPrompt& formatted,
                                 std::vector<int32_t>& out_ids,
                                 std::string& err);

    // Compute automatic thinking token budget given `max_new_tokens` and optional explicit `requested_budget`.
    // Returns 0 when unbounded or when thinking is disabled.
    static int32_t compute_thinking_budget(int32_t max_new_tokens,
                                           int32_t requested_budget = -1,
                                           bool has_explicit_budget = false);
};

// ---------------------------------------------------------------------------
// Incremental UTF-8 Decoder & Stop-String Matcher
// ---------------------------------------------------------------------------
class Utf8StreamDecoder {
public:
    // Feed arbitrary raw token bytes; returns valid complete UTF-8 characters
    // (holding 1..3 trailing incomplete multi-byte bytes, and replacing invalid
    // sequences with U+FFFD just like Python's incremental UTF-8 replace decoder).
    std::string push_bytes(std::string_view bytes);

    // Flush any dangling incomplete UTF-8 prefix as U+FFFD (e.g. before a control token or at EOS).
    std::string flush();

    bool has_pending() const { return pending_len_ > 0; }
    void reset() { pending_len_ = 0; }

private:
    uint8_t pending_[4]  = {};
    size_t  pending_len_ = 0;
};

class StopStringMatcher {
public:
    StopStringMatcher() = default;
    explicit StopStringMatcher(std::vector<std::string> stops);

    bool active() const { return !stops_.empty(); }
    bool matched() const { return matched_; }
    const std::string& matched_stop() const { return matched_stop_; }

    // Feed newly decoded content; returns safe prefix guaranteed not to contain
    // or start any stop string. Sets `matched() = true` once any stop string hits.
    std::string push(std::string_view text);

    // Flush held partial prefix when transitioning out of content or at normal EOS.
    std::string flush();

private:
    std::vector<std::string> stops_;
    std::string              held_;
    bool                     matched_ = false;
    std::string              matched_stop_;
};

// ---------------------------------------------------------------------------
// Streaming Qwen4 Output Parser (`<think>...</think>` + `<tool_call>...</tool_call>`)
// ---------------------------------------------------------------------------
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;  // Compact valid JSON object string (e.g. `{"city":"Paris","days":3}`)
};

enum class StreamEventKind {
    Reasoning,  // Delta for `reasoning_content` / `response.reasoning_*`
    Content,    // Delta for `content` / `response.output_text.delta`
    ToolStart,  // Tool call header `<function=NAME>` recognized (id + name populated)
    ToolArgs,   // Incremental JSON arguments fragment for active tool call
    ToolCall,   // Complete parsed tool call (`</tool_call>` reached)
};

struct StreamEvent {
    StreamEventKind kind = StreamEventKind::Content;
    std::string     text;
    ParsedToolCall  call;
    size_t          tool_index = 0;
};

class Qwen4StreamParser {
public:
    // `thinking_enabled`: true when prompt opened `<think>`, false when prompt prefilled `<think></think>`.
    // `tools_json`: JSON array of offered tools (schemas drive string vs typed JSON parameter decoding).
    // `stream_tools`: when true, emits incremental `ToolStart` + `ToolArgs` before `ToolCall`.
    Qwen4StreamParser(bool thinking_enabled = true,
                      std::string_view tools_json = {},
                      bool stream_tools = true,
                      std::vector<std::string> stop_strings = {},
                      bool parallel_tool_calls = true);
    ~Qwen4StreamParser();

    Qwen4StreamParser(Qwen4StreamParser&&) noexcept;
    Qwen4StreamParser& operator=(Qwen4StreamParser&&) noexcept;

    // Primary token-ID streaming entry point: distinguishes real Qwen4 control token IDs
    // (`</think>`=248069, `<tool_call>`=248058, `</tool_call>`=248059) from literal text tokens!
    std::vector<StreamEvent> push_token(const Tokenizer& tok, int32_t token_id);

    // Text-level entry point (where `<think>`, `</think>`, `<tool_call>`, `</tool_call>` in `text`
    // act as control tags — convenient for fixture tests like `qwen4_golden.json`).
    std::vector<StreamEvent> push_text_with_control_tags(std::string_view text);

    // Finalize stream at EOS / length cap (`capped = true` if stopped by `max_tokens`).
    std::vector<StreamEvent> finish(bool capped = false);

    bool in_reasoning() const;
    bool stop_matched() const;
    std::string matched_stop() const;
    size_t reasoning_tokens() const { return reasoning_tokens_; }
    size_t tool_calls_emitted() const { return tool_calls_count_; }

private:
    struct Impl;
    Impl*  impl_             = nullptr;
    size_t reasoning_tokens_ = 0;
    size_t tool_calls_count_ = 0;
};

}  // namespace sf
