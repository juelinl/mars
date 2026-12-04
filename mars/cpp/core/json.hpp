#pragma once
// Minimal JSON reader for small trusted-format files (the bundle manifest):
// objects, arrays, strings (with \" \\ \/ \b \f \n \r \t \uXXXX < 0x80),
// numbers, true/false/null. Writers emit JSON text directly.
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mars::json {
// A parsed value: `type` says which member holds it. Accessors throw std::runtime_error on a
// type mismatch or a missing field.
struct value {
    enum class kind {
        null,
        boolean,
        number,
        string,
        array,
        object
    };
    kind type = kind::null;
    bool flag = false;
    double number = 0;
    std::string text;
    std::vector<value> items;
    std::map<std::string, value> fields;

    bool has(const std::string& key) const { return type == kind::object && fields.count(key); }

    const value& at(const std::string& key) const {
        if (type != kind::object)
            throw std::runtime_error("JSON: not an object (looking for \"" + key + "\")");
        auto it = fields.find(key);
        if (it == fields.end())
            throw std::runtime_error("JSON: missing field \"" + key + "\"");
        return it->second;
    }

    const std::string& str() const {
        if (type != kind::string)
            throw std::runtime_error("JSON: expected a string");
        return text;
    }

    // A non-negative integer up to 2^53, the range a double holds exactly.
    uint64_t u64() const {
        if (type != kind::number || number < 0 || number != std::floor(number) ||
            number > 9007199254740992.0)
            throw std::runtime_error("JSON: expected a non-negative integer");
        return uint64_t(number);
    }
};

class parser {
    const std::string& s_;
    size_t i_ = 0;

    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("JSON: ") + what + " at byte " + std::to_string(i_));
    }

    void space() {
        while (i_ < s_.size() &&
               (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t'))
            ++i_;
    }

    bool take(char c) {
        space();
        if (i_ < s_.size() && s_[i_] == c) {
            ++i_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!take(c))
            fail("unexpected character");
    }

    bool word(const char* w) {
        size_t n = std::char_traits<char>::length(w);
        if (s_.compare(i_, n, w) == 0) {
            i_ += n;
            return true;
        }
        return false;
    }

    std::string string() {
        expect('"');
        std::string out;
        while (true) {
            if (i_ >= s_.size())
                fail("unterminated string");
            char c = s_[i_++];
            if (c == '"')
                return out;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i_ >= s_.size())
                fail("bad escape");
            char e = s_[i_++];
            switch (e) {
                case '"':
                case '\\':
                case '/':
                    out += e;
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u': {
                    if (i_ + 4 > s_.size())
                        fail("bad \\u escape");
                    const unsigned code = unsigned(std::stoul(s_.substr(i_, 4), nullptr, 16));
                    if (code >= 0x80)
                        fail("non-ASCII \\u escape unsupported");
                    out += char(code);
                    i_ += 4;
                    break;
                }
                default:
                    fail("bad escape");
            }
        }
    }

    value any(int depth) {
        if (depth > 64)
            fail("nesting too deep");
        space();
        value v;
        if (i_ >= s_.size())
            fail("unexpected end");
        const char c = s_[i_];
        if (c == '{') {
            ++i_;
            v.type = value::kind::object;
            if (take('}'))
                return v;
            do {
                space();
                std::string key = string();
                expect(':');
                if (v.fields.count(key))
                    fail("duplicate key");
                v.fields.emplace(std::move(key), any(depth + 1));
            } while (take(','));
            expect('}');
        } else if (c == '[') {
            ++i_;
            v.type = value::kind::array;
            if (take(']'))
                return v;
            do
                v.items.push_back(any(depth + 1));
            while (take(','));
            expect(']');
        } else if (c == '"') {
            v.type = value::kind::string;
            v.text = string();
        } else if (word("true")) {
            v.type = value::kind::boolean;
            v.flag = true;
        } else if (word("false")) {
            v.type = value::kind::boolean;
        } else if (word("null")) {
        } else {
            size_t used = 0;
            try {
                v.number = std::stod(s_.substr(i_, 32), &used);
            } catch (...) {
                fail("bad value");
            }
            if (!used)
                fail("bad value");
            i_ += used;
            v.type = value::kind::number;
        }
        return v;
    }

public:
    explicit parser(const std::string& text) : s_(text) {}

    value parse() {
        value v = any(0);
        space();
        if (i_ != s_.size())
            fail("trailing characters");
        return v;
    }
};

// Parses one complete document; throws std::runtime_error with the byte offset of an error.
inline value parse(const std::string& text) {
    return parser(text).parse();
}

// A JSON string literal for writers.
inline std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (c == '\n')
            out += "\\n";
        else if (static_cast<unsigned char>(c) < 0x20)
            throw std::invalid_argument("JSON: control character in string");
        else
            out += c;
    }
    return out + "\"";
}
}  // namespace mars::json
