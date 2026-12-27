#pragma once

#include "sf_engine.hpp"
#include "sf_tokenizer.hpp"
#include "../engine/edit_drafter.hpp"
#include <unordered_set>

namespace sf {

// Build once per tokenizer. Treat only identifier pieces as variables. Keep
// syntax, special tokens, numbers and language keywords fixed across matches.
inline std::shared_ptr<const std::vector<uint8_t>> build_sam_literals(const Tokenizer& tok) {
    static const std::unordered_set<std::string_view> keywords{
        "def", "return", "if", "elif", "else", "for", "while", "in", "not", "and", "or", "is",
        "None", "True", "False", "class", "import", "from", "as", "try", "except", "finally",
        "raise", "with", "lambda", "yield", "pass", "break", "continue", "async", "await",
        "self", "cls", "len", "range", "enumerate", "zip", "isinstance", "int", "str", "float",
        "bool", "list", "dict", "set", "tuple", "Optional", "List", "Dict", "Any",
        "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "match", "use", "mod",
        "const", "static", "void", "double", "char", "auto", "nullptr", "true", "false", "null",
        "function", "var", "typeof", "new", "switch", "case", "default", "throw", "catch",
        "template", "typename", "constexpr", "std", "using", "namespace", "public", "private"
    };

    auto flags = std::make_shared<std::vector<uint8_t>>(tok.vocab_size(), 1);
    for (int32_t i = 0; i < int(flags->size()); ++i) {
        if (tok.is_special(i)) continue;
        std::string_view text = tok.token_bytes(i);
        if (!text.empty() && text.front() == ' ') text.remove_prefix(1);
        if (text.empty() || (text.front() >= '0' && text.front() <= '9')) continue;
        if (std::all_of(text.begin(), text.end(), [](char c) {
                return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                       (c >= '0' && c <= '9') || c == '_';
            }) && !keywords.contains(text)) (*flags)[i] = 0;
    }
    return flags;
}

// A blank line before a short final question can shorten a cache-hit
// prefill. Identify the actual token boundary, including merged punctuation.
inline int32_t document_boundary(const Tokenizer& tok, const std::vector<int32_t>& ids) {
    const int n = static_cast<int>(ids.size());
    if (n < 2048) return -1;
    for (int i = n - 13; i >= n - 81; --i) {
        if (ids[i] == kImStartId || ids[i] == kImEndId) break;
        const auto bytes = tok.token_bytes(ids[i]);
        if (bytes.ends_with("\n\n") || bytes.ends_with("\r\n\r\n")) return i + 1;
    }
    return -1;
}

// Only the latest user turn can suggest an edit. Encode as ordinary text.
// The first actual target token must match before any hint is considered.
inline std::vector<int32_t> edit_prediction(const Tokenizer& tok, std::string_view prompt) {
    constexpr std::string_view marker = "<|im_start|>user\n";
    const auto start = prompt.rfind(marker);
    if (start != prompt.npos) {
        prompt.remove_prefix(start + marker.size());
        prompt = prompt.substr(0, prompt.find("<|im_end|>"));
    }
    if (prompt.size() > 256 * 1024) return {};
    auto hint = fenced_edit_draft(prompt);
    return hint.empty() ? std::vector<int32_t>{} : tok.encode(hint, false);
}

} // namespace sf
