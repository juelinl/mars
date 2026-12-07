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
        kNull,
        kBoolean,
        kNumber,
        kString,
        kArray,
        kObject
    };
    kind type = kind::kNull;
    bool flag = false;
    double number = 0;
    std::string text;
    std::vector<value> items;
    std::map<std::string, value> fields;

    bool has(const std::string& key) const { return type == kind::kObject && fields.count(key); }

    const value& at(const std::string& key) const {
        if (type != kind::kObject)
            throw std::runtime_error("JSON: not an object (looking for \"" + key + "\")");
        auto it = fields.find(key);
        if (it == fields.end())
            throw std::runtime_error("JSON: missing field \"" + key + "\"");
        return it->second;
    }

    const std::string& str() const {
        if (type != kind::kString)
            throw std::runtime_error("JSON: expected a string");
        return text;
    }

    double num() const {
        if (type != kind::kNumber)
            throw std::runtime_error("JSON: expected a number");
        return number;
    }

    // A non-negative integer up to 2^53, the range a double holds exactly.
    uint64_t u64() const {
        if (type != kind::kNumber || number < 0 || number != std::floor(number) ||
            number > 9007199254740992.0)
            throw std::runtime_error("JSON: expected a non-negative integer");
        return uint64_t(number);
    }
};

class parser {
    const std::string& text_;
    size_t position_ = 0;

    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("JSON: ") + what + " at byte " +
                                 std::to_string(position_));
    }

    void space() {
        while (position_ < text_.size() && (text_[position_] == ' ' || text_[position_] == '\n' ||
                                            text_[position_] == '\r' || text_[position_] == '\t'))
            ++position_;
    }

    bool take(char c) {
        space();
        if (position_ < text_.size() && text_[position_] == c) {
            ++position_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!take(c))
            fail("unexpected character");
    }

    bool word(const char* text) {
        size_t length = std::char_traits<char>::length(text);
        if (text_.compare(position_, length, text) == 0) {
            position_ += length;
            return true;
        }
        return false;
    }

    std::string string() {
        expect('"');
        std::string out;
        while (true) {
            if (position_ >= text_.size())
                fail("unterminated string");
            char c = text_[position_++];
            if (c == '"')
                return out;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (position_ >= text_.size())
                fail("bad escape");
            char e = text_[position_++];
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
                    if (position_ + 4 > text_.size())
                        fail("bad \\u escape");
                    const unsigned code =
                        unsigned(std::stoul(text_.substr(position_, 4), nullptr, 16));
                    if (code >= 0x80)
                        fail("non-ASCII \\u escape unsupported");
                    out += char(code);
                    position_ += 4;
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
        if (position_ >= text_.size())
            fail("unexpected end");
        const char c = text_[position_];
        if (c == '{') {
            ++position_;
            v.type = value::kind::kObject;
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
            ++position_;
            v.type = value::kind::kArray;
            if (take(']'))
                return v;
            do
                v.items.push_back(any(depth + 1));
            while (take(','));
            expect(']');
        } else if (c == '"') {
            v.type = value::kind::kString;
            v.text = string();
        } else if (word("true")) {
            v.type = value::kind::kBoolean;
            v.flag = true;
        } else if (word("false")) {
            v.type = value::kind::kBoolean;
        } else if (word("null")) {
        } else {
            size_t used = 0;
            try {
                v.number = std::stod(text_.substr(position_, 32), &used);
            } catch (...) {
                fail("bad value");
            }
            if (!used)
                fail("bad value");
            position_ += used;
            v.type = value::kind::kNumber;
        }
        return v;
    }

public:
    explicit parser(const std::string& text) : text_(text) {}

    value parse() {
        value v = any(0);
        space();
        if (position_ != text_.size())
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
