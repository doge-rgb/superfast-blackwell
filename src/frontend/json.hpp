#pragma once
// src/frontend/json.hpp — Zero-dependency, fast, order-preserving RFC 8259 JSON DOM,
// parser, and serializer for the Superfast-Blackwell frontend.

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sf::json {

enum class Type : uint8_t {
    Null,
    Bool,
    Int,
    Float,
    String,
    Array,
    Object,
};

class Value {
public:
    using Array  = std::vector<Value>;
    using Member = std::pair<std::string, Value>;
    using Object = std::vector<Member>;

    Value() : type_(Type::Null) {}
    Value(std::nullptr_t) : type_(Type::Null) {}
    Value(bool b) : type_(Type::Bool), b_(b) {}
    Value(int i) : type_(Type::Int), i_(i) {}
    Value(int64_t i) : type_(Type::Int), i_(i) {}
    Value(uint64_t u) : type_(Type::Int), i_(static_cast<int64_t>(u)) {}
    Value(double d) : type_(Type::Float), d_(d) {}
    Value(const char* s) : type_(Type::String), s_(s ? s : "") {}
    Value(std::string_view sv) : type_(Type::String), s_(sv) {}
    Value(std::string s) : type_(Type::String), s_(std::move(s)) {}
    Value(Array a) : type_(Type::Array), a_(std::move(a)) {}
    Value(Object o) : type_(Type::Object), o_(std::move(o)) {}

    static Value array() { return Value(Array{}); }
    static Value object() { return Value(Object{}); }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_int() const { return type_ == Type::Int; }
    bool is_float() const { return type_ == Type::Float; }
    bool is_number() const { return type_ == Type::Int || type_ == Type::Float; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool(bool def = false) const { return type_ == Type::Bool ? b_ : def; }
    int64_t as_int(int64_t def = 0) const {
        if (type_ == Type::Int) return i_;
        if (type_ == Type::Float && std::isfinite(d_)) return static_cast<int64_t>(d_);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type_ == Type::Float) return d_;
        if (type_ == Type::Int) return static_cast<double>(i_);
        return def;
    }
    const std::string& as_string() const {
        static const std::string kEmpty;
        return type_ == Type::String ? s_ : kEmpty;
    }
    std::string as_string_or(std::string_view def) const {
        return type_ == Type::String ? s_ : std::string(def);
    }

    const Array& as_array() const {
        static const Array kEmpty;
        return type_ == Type::Array ? a_ : kEmpty;
    }
    Array& as_array_mut() {
        if (type_ != Type::Array) { *this = Value::array(); }
        return a_;
    }

    const Object& as_object() const {
        static const Object kEmpty;
        return type_ == Type::Object ? o_ : kEmpty;
    }
    Object& as_object_mut() {
        if (type_ != Type::Object) { *this = Value::object(); }
        return o_;
    }

    size_t size() const {
        if (type_ == Type::Array) return a_.size();
        if (type_ == Type::Object) return o_.size();
        return 0;
    }
    bool empty() const {
        if (type_ == Type::Array) return a_.empty();
        if (type_ == Type::Object) return o_.empty();
        if (type_ == Type::String) return s_.empty();
        return type_ == Type::Null;
    }

    void push_back(Value v) {
        as_array_mut().push_back(std::move(v));
    }

    // Preserves insertion order; replaces in-place if key already exists.
    void set(std::string_view key, Value v) {
        auto& obj = as_object_mut();
        for (auto& kv : obj) {
            if (kv.first == key) {
                kv.second = std::move(v);
                return;
            }
        }
        obj.emplace_back(std::string(key), std::move(v));
    }

    // Appends unconditionally (used by parser when duplicate keys might occur).
    void append_member(std::string key, Value v) {
        as_object_mut().emplace_back(std::move(key), std::move(v));
    }

    bool contains(std::string_view key) const {
        return find(key) != nullptr;
    }

    const Value* find(std::string_view key) const {
        if (type_ != Type::Object) return nullptr;
        // Last key wins if duplicate keys existed in input JSON (matching Python json.loads).
        for (size_t idx = o_.size(); idx-- > 0;) {
            if (o_[idx].first == key) return &o_[idx].second;
        }
        return nullptr;
    }

    Value* find_mut(std::string_view key) {
        if (type_ != Type::Object) return nullptr;
        for (size_t idx = o_.size(); idx-- > 0;) {
            if (o_[idx].first == key) return &o_[idx].second;
        }
        return nullptr;
    }

    const Value& get(std::string_view key) const {
        static const Value kNull;
        const Value* p = find(key);
        return p ? *p : kNull;
    }

    const Value& operator[](size_t i) const {
        static const Value kNull;
        return (type_ == Type::Array && i < a_.size()) ? a_[i] : kNull;
    }

    // Serialize to UTF-8 JSON (`ensure_ascii=False`).
    // When `python_spaced == true`, formats with `", "` and `": "` matching Python's
    // `json.dumps(obj, ensure_ascii=False)` byte-for-byte!
    std::string dump(bool python_spaced = false) const {
        std::string out;
        out.reserve(64);
        dump_to(out, python_spaced);
        return out;
    }

    void dump_to(std::string& out, bool python_spaced = false) const {
        switch (type_) {
            case Type::Null:
                out.append("null", 4);
                break;
            case Type::Bool:
                if (b_) out.append("true", 4);
                else out.append("false", 5);
                break;
            case Type::Int: {
                char buf[32];
                auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), i_);
                out.append(buf, static_cast<size_t>(ptr - buf));
                break;
            }
            case Type::Float: {
                if (!std::isfinite(d_)) {
                    out.append("null", 4);
                } else {
                    char buf[64];
                    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), d_);
                    std::string_view sv(buf, static_cast<size_t>(ptr - buf));
                    out.append(sv);
                    // Match Python float formatting (`1.0`, not `1`): if no '.' or 'e'/'E', append ".0".
                    if (sv.find('.') == std::string_view::npos &&
                        sv.find('e') == std::string_view::npos &&
                        sv.find('E') == std::string_view::npos) {
                        out.append(".0", 2);
                    }
                }
                break;
            }
            case Type::String:
                append_escaped_string(out, s_);
                break;
            case Type::Array: {
                out.push_back('[');
                for (size_t idx = 0; idx < a_.size(); ++idx) {
                    if (idx > 0) {
                        if (python_spaced) out.append(", ", 2);
                        else out.push_back(',');
                    }
                    a_[idx].dump_to(out, python_spaced);
                }
                out.push_back(']');
                break;
            }
            case Type::Object: {
                out.push_back('{');
                for (size_t idx = 0; idx < o_.size(); ++idx) {
                    if (idx > 0) {
                        if (python_spaced) out.append(", ", 2);
                        else out.push_back(',');
                    }
                    append_escaped_string(out, o_[idx].first);
                    if (python_spaced) out.append(": ", 2);
                    else out.push_back(':');
                    o_[idx].second.dump_to(out, python_spaced);
                }
                out.push_back('}');
                break;
            }
        }
    }

    static void append_escaped_string(std::string& out, std::string_view s) {
        out.push_back('"');
        append_escaped_inner(out, s);
        out.push_back('"');
    }

    static void append_escaped_inner(std::string& out, std::string_view s) {
        size_t run_start = 0;
        for (size_t idx = 0; idx < s.size(); ++idx) {
            const uint8_t c = static_cast<uint8_t>(s[idx]);
            if (c == '"' || c == '\\' || c < 0x20) {
                if (idx > run_start) out.append(s.data() + run_start, idx - run_start);
                switch (c) {
                    case '"':  out.append("\\\"", 2); break;
                    case '\\': out.append("\\\\", 2); break;
                    case '\b': out.append("\\b", 2);  break;
                    case '\f': out.append("\\f", 2);  break;
                    case '\n': out.append("\\n", 2);  break;
                    case '\r': out.append("\\r", 2);  break;
                    case '\t': out.append("\\t", 2);  break;
                    default: {
                        char hex[7];
                        std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                        out.append(hex, 6);
                        break;
                    }
                }
                run_start = idx + 1;
            }
        }
        if (s.size() > run_start) out.append(s.data() + run_start, s.size() - run_start);
    }

private:
    Type        type_ = Type::Null;
    bool        b_    = false;
    int64_t     i_    = 0;
    double      d_    = 0.0;
    std::string s_;
    Array       a_;
    Object      o_;
};

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.append("\xEF\xBF\xBD", 3);
    }
}

namespace detail {

struct Parser {
    std::string_view src;
    size_t           pos = 0;
    std::string*     err = nullptr;
    int              depth = 0;
    bool             tool_literals = false;

    static constexpr int kMaxDepth = 256;

    bool fail(std::string_view msg) {
        if (err && err->empty()) {
            *err = std::string(msg) + " at byte " + std::to_string(pos);
        }
        return false;
    }

    void skip_ws() {
        const size_t n = src.size();
        const char* p = src.data();
        while (pos < n) {
            const char c = p[pos];
            if (c == ' ' || c == '\n' || c == '\r' || c == '\t') ++pos;
            else break;
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > src.size()) return fail("truncated four-digit Unicode escape");
        out = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = src[pos++];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else return fail("invalid hex digit in Unicode escape");
            out = (out << 4) | d;
        }
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos >= src.size() || (src[pos] != '"' && !(tool_literals && src[pos] == '\'')))
            return fail("expected '\"'");
        const auto quote = static_cast<uint8_t>(src[pos++]);
        out.clear();
        const char* data = src.data();
        const size_t n = src.size();
        while (pos < n) {
            const size_t start = pos;
            while (pos < n) {
                const uint8_t c = static_cast<uint8_t>(data[pos]);
                if (c == quote || c == '\\' || c < 0x20) break;
                ++pos;
            }
            if (pos > start) out.append(data + start, pos - start);
            if (pos >= n) return fail("unterminated JSON string");
            const uint8_t c = static_cast<uint8_t>(data[pos]);
            if (c == quote) {
                ++pos;
                return true;
            }
            if (c < 0x20) return fail("unescaped control character in JSON string");
            // backslash escape
            ++pos;
            if (pos >= n) return fail("unterminated escape in JSON string");
            const char esc = data[pos++];
            switch (esc) {
                case '\'':
                    if (!tool_literals) return fail("invalid JSON escape");
                    out.push_back('\'');
                    break;
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos + 2 <= n && data[pos] == '\\' && data[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                            } else {
                                return fail("invalid UTF-16 low surrogate");
                            }
                        } else {
                            return fail("unpaired UTF-16 high surrogate");
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail("unpaired UTF-16 low surrogate");
                    }
                    append_utf8_cp(out, cp);
                    break;
                }
                default:
                    return fail("invalid JSON string escape");
            }
        }
        return fail("unterminated JSON string");
    }

    bool parse_number(Value& out) {
        const size_t start = pos;
        const size_t n = src.size();
        if (pos < n && src[pos] == '-') ++pos;
        if (pos >= n) return fail("invalid number");
        if (src[pos] == '0') {
            ++pos;
            if (pos < n && src[pos] >= '0' && src[pos] <= '9') {
                return fail("leading zero in JSON number");
            }
        } else if (src[pos] >= '1' && src[pos] <= '9') {
            while (pos < n && src[pos] >= '0' && src[pos] <= '9') ++pos;
        } else {
            return fail("invalid number");
        }
        bool is_float = false;
        if (pos < n && src[pos] == '.') {
            is_float = true;
            ++pos;
            if (pos >= n || src[pos] < '0' || src[pos] > '9') return fail("invalid fraction in number");
            while (pos < n && src[pos] >= '0' && src[pos] <= '9') ++pos;
        }
        if (pos < n && (src[pos] == 'e' || src[pos] == 'E')) {
            is_float = true;
            ++pos;
            if (pos < n && (src[pos] == '+' || src[pos] == '-')) ++pos;
            if (pos >= n || src[pos] < '0' || src[pos] > '9') return fail("invalid exponent in number");
            while (pos < n && src[pos] >= '0' && src[pos] <= '9') ++pos;
        }
        const char* first = src.data() + start;
        const char* last  = src.data() + pos;
        if (!is_float) {
            int64_t iv = 0;
            auto [ptr, ec] = std::from_chars(first, last, iv);
            if (ec == std::errc{} && ptr == last) {
                out = Value(iv);
                return true;
            }
        }
        double dv = 0.0;
        auto [ptr, ec] = std::from_chars(first, last, dv);
        if (ec != std::errc{} || ptr != last || !std::isfinite(dv)) {
            return fail("number out of range");
        }
        out = Value(dv);
        return true;
    }

    bool parse_value(Value& out) {
        skip_ws();
        if (pos >= src.size()) return fail("unexpected end of JSON");
        if (depth > kMaxDepth) return fail("JSON nesting too deep");
        const char c = src[pos];
        if (tool_literals) {
            const auto rest = src.substr(pos);
            if (rest.starts_with("None"))  { pos += 4; out = Value(nullptr); return true; }
            if (rest.starts_with("True"))  { pos += 4; out = Value(true);    return true; }
            if (rest.starts_with("False")) { pos += 5; out = Value(false);   return true; }
        }
        switch (c) {
            case 'n':
                if (src.substr(pos, 4) == "null") {
                    pos += 4;
                    out = Value(nullptr);
                    return true;
                }
                return fail("expected 'null'");
            case 't':
                if (src.substr(pos, 4) == "true") {
                    pos += 4;
                    out = Value(true);
                    return true;
                }
                return fail("expected 'true'");
            case 'f':
                if (src.substr(pos, 5) == "false") {
                    pos += 5;
                    out = Value(false);
                    return true;
                }
                return fail("expected 'false'");
            case '\'':
            case '"': {
                std::string s;
                if (!parse_string(s)) return false;
                out = Value(std::move(s));
                return true;
            }
            case '[': {
                ++pos;
                ++depth;
                Value::Array arr;
                skip_ws();
                if (pos < src.size() && src[pos] == ']') {
                    ++pos;
                    --depth;
                    out = Value(std::move(arr));
                    return true;
                }
                for (;;) {
                    Value elem;
                    if (!parse_value(elem)) return false;
                    arr.push_back(std::move(elem));
                    skip_ws();
                    if (pos >= src.size()) return fail("unterminated JSON array");
                    if (src[pos] == ',') {
                        ++pos;
                        continue;
                    }
                    if (src[pos] == ']') {
                        ++pos;
                        --depth;
                        out = Value(std::move(arr));
                        return true;
                    }
                    return fail("expected ',' or ']' in array");
                }
            }
            case '{': {
                ++pos;
                ++depth;
                Value obj = Value::object();
                skip_ws();
                if (pos < src.size() && src[pos] == '}') {
                    ++pos;
                    --depth;
                    out = std::move(obj);
                    return true;
                }
                for (;;) {
                    skip_ws();
                    std::string key;
                    if (!parse_string(key)) return false;
                    skip_ws();
                    if (pos >= src.size() || src[pos] != ':') return fail("expected ':' after object key");
                    ++pos;
                    Value val;
                    if (!parse_value(val)) return false;
                    // Match Python dict: replace existing key value in-place, preserving first insertion order!
                    obj.set(key, std::move(val));
                    skip_ws();
                    if (pos >= src.size()) return fail("unterminated JSON object");
                    if (src[pos] == ',') {
                        ++pos;
                        continue;
                    }
                    if (src[pos] == '}') {
                        ++pos;
                        --depth;
                        out = std::move(obj);
                        return true;
                    }
                    return fail("expected ',' or '}' in object");
                }
            }
            default:
                if (c == '-' || (c >= '0' && c <= '9')) {
                    return parse_number(out);
                }
                return fail("unexpected character in JSON");
        }
    }
};

}  // namespace detail

inline bool parse(std::string_view text, Value& out, std::string* err = nullptr) {
    if (err) err->clear();
    detail::Parser p{text, 0, err, 0};
    if (!p.parse_value(out)) return false;
    p.skip_ws();
    if (p.pos != text.size()) {
        return p.fail("trailing characters after JSON value");
    }
    return true;
}

// Only for model-generated object and array fields. Keep HTTP JSON strict
// and retain the normal nesting limit, escape checks and full-input check.
inline bool parse_tool_container(std::string_view text, Value& out) {
    detail::Parser p{text, 0, nullptr, 0, true};
    p.skip_ws();
    if (p.pos == text.size() || (text[p.pos] != '{' && text[p.pos] != '[')) return false;
    if (!p.parse_value(out)) return false;
    p.skip_ws();
    return p.pos == text.size();
}

}  // namespace sf::json
