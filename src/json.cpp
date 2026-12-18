#include "json.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "utf8.h"

namespace ghostane::json {
namespace {

constexpr int kMaxDepth = 64;

class Parser {
 public:
  explicit Parser(std::string_view text) : text_(text) {}

  std::optional<Value> parse_document(std::string *error) {
    skip_whitespace();
    std::optional<Value> value = parse_value(0);
    if (!value.has_value()) {
      if (error) *error = error_;
      return std::nullopt;
    }
    skip_whitespace();
    if (pos_ != text_.size()) {
      fail("unexpected trailing characters");
      if (error) *error = error_;
      return std::nullopt;
    }
    return value;
  }

 private:
  void fail(const std::string &message) {
    if (error_.empty()) error_ = message + " at offset " + std::to_string(pos_);
  }

  void skip_whitespace() {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  std::optional<Value> parse_value(int depth) {
    if (depth > kMaxDepth) {
      fail("JSON nesting too deep");
      return std::nullopt;
    }
    if (pos_ >= text_.size()) {
      fail("unexpected end of JSON input");
      return std::nullopt;
    }
    const char c = text_[pos_];
    if (c == '{') return parse_object(depth);
    if (c == '[') return parse_array(depth);
    if (c == '"') return parse_string_value();
    if (c == 't') return parse_literal("true", true);
    if (c == 'f') return parse_literal("false", false);
    if (c == 'n') return parse_null();
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    fail("unexpected character in JSON value");
    return std::nullopt;
  }

  std::optional<Value> parse_literal(std::string_view literal, bool boolean) {
    if (text_.substr(pos_, literal.size()) != literal) {
      fail("invalid JSON literal");
      return std::nullopt;
    }
    pos_ += literal.size();
    Value value;
    value.type = Value::Type::Boolean;
    value.boolean = boolean;
    return value;
  }

  std::optional<Value> parse_null() {
    if (text_.substr(pos_, 4) != "null") {
      fail("invalid JSON literal");
      return std::nullopt;
    }
    pos_ += 4;
    Value value;
    value.type = Value::Type::Null;
    return value;
  }

  std::optional<Value> parse_number() {
    const std::size_t start = pos_;
    if (pos_ < text_.size() && text_[pos_] == '-') ++pos_;
    if (pos_ >= text_.size()) {
      fail("invalid JSON number");
      return std::nullopt;
    }
    if (text_[pos_] == '0') {
      ++pos_;
      if (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
        fail("leading zero in JSON number");
        return std::nullopt;
      }
    } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
      while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) ++pos_;
    } else {
      fail("invalid JSON number");
      return std::nullopt;
    }
    bool integral_literal = true;
    if (pos_ < text_.size() && text_[pos_] == '.') {
      integral_literal = false;
      ++pos_;
      if (pos_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
        fail("invalid JSON number fraction");
        return std::nullopt;
      }
      while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) ++pos_;
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      integral_literal = false;
      ++pos_;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
      if (pos_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
        fail("invalid JSON number exponent");
        return std::nullopt;
      }
      while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) ++pos_;
    }
    const std::string literal(text_.substr(start, pos_ - start));
    Value value;
    value.type = Value::Type::Number;
    errno = 0;
    char *end = nullptr;
    value.number = std::strtod(literal.c_str(), &end);
    if (end == nullptr || *end != '\0' || !std::isfinite(value.number)) {
      fail("JSON number out of range");
      return std::nullopt;
    }
    if (integral_literal) {
      errno = 0;
      char *int_end = nullptr;
      const long long parsed = std::strtoll(literal.c_str(), &int_end, 10);
      if (errno == 0 && int_end != nullptr && *int_end == '\0') {
        value.integer = static_cast<int64_t>(parsed);
        value.number_is_integer = true;
      }
    }
    return value;
  }

  static bool hex_digit(char c, unsigned *out) {
    if (c >= '0' && c <= '9') { *out = static_cast<unsigned>(c - '0'); return true; }
    if (c >= 'a' && c <= 'f') { *out = static_cast<unsigned>(c - 'a' + 10); return true; }
    if (c >= 'A' && c <= 'F') { *out = static_cast<unsigned>(c - 'A' + 10); return true; }
    return false;
  }

  bool parse_hex4(char32_t *out) {
    if (pos_ + 4 > text_.size()) return false;
    char32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      unsigned digit = 0;
      if (!hex_digit(text_[pos_ + static_cast<std::size_t>(i)], &digit)) return false;
      value = (value << 4) | digit;
    }
    pos_ += 4;
    *out = value;
    return true;
  }

  std::optional<std::string> parse_string() {
    if (pos_ >= text_.size() || text_[pos_] != '"') {
      fail("expected JSON string");
      return std::nullopt;
    }
    ++pos_;
    std::string out;
    while (pos_ < text_.size()) {
      const unsigned char c = static_cast<unsigned char>(text_[pos_]);
      if (c == '"') {
        ++pos_;
        if (!utf8::is_valid(out)) {
          fail("JSON string is not valid UTF-8");
          return std::nullopt;
        }
        return out;
      }
      if (c < 0x20) {
        fail("unescaped control character in JSON string");
        return std::nullopt;
      }
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        ++pos_;
        continue;
      }
      ++pos_;
      if (pos_ >= text_.size()) {
        fail("unterminated escape in JSON string");
        return std::nullopt;
      }
      const char escape = text_[pos_++];
      switch (escape) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          char32_t unit = 0;
          if (!parse_hex4(&unit)) {
            fail("invalid unicode escape in JSON string");
            return std::nullopt;
          }
          if (unit >= 0xD800 && unit <= 0xDBFF) {
            if (pos_ + 2 > text_.size() || text_[pos_] != '\\' || text_[pos_ + 1] != 'u') {
              fail("lone high surrogate in JSON string");
              return std::nullopt;
            }
            pos_ += 2;
            char32_t low = 0;
            if (!parse_hex4(&low) || low < 0xDC00 || low > 0xDFFF) {
              fail("invalid low surrogate in JSON string");
              return std::nullopt;
            }
            unit = 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00);
          } else if (unit >= 0xDC00 && unit <= 0xDFFF) {
            fail("lone low surrogate in JSON string");
            return std::nullopt;
          }
          utf8::append_code_point(out, unit);
          break;
        }
        default:
          fail("invalid escape in JSON string");
          return std::nullopt;
      }
    }
    fail("unterminated JSON string");
    return std::nullopt;
  }

  std::optional<Value> parse_string_value() {
    std::optional<std::string> parsed = parse_string();
    if (!parsed.has_value()) return std::nullopt;
    Value value;
    value.type = Value::Type::String;
    value.string = std::move(*parsed);
    return value;
  }

  std::optional<Value> parse_array(int depth) {
    ++pos_;
    Value value;
    value.type = Value::Type::Array;
    skip_whitespace();
    if (pos_ < text_.size() && text_[pos_] == ']') {
      ++pos_;
      return value;
    }
    for (;;) {
      skip_whitespace();
      std::optional<Value> item = parse_value(depth + 1);
      if (!item.has_value()) return std::nullopt;
      value.array.push_back(std::move(*item));
      skip_whitespace();
      if (pos_ >= text_.size()) {
        fail("unterminated JSON array");
        return std::nullopt;
      }
      if (text_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (text_[pos_] == ']') {
        ++pos_;
        return value;
      }
      fail("expected ',' or ']' in JSON array");
      return std::nullopt;
    }
  }

  std::optional<Value> parse_object(int depth) {
    ++pos_;
    Value value;
    value.type = Value::Type::Object;
    skip_whitespace();
    if (pos_ < text_.size() && text_[pos_] == '}') {
      ++pos_;
      return value;
    }
    for (;;) {
      skip_whitespace();
      std::optional<std::string> key = parse_string();
      if (!key.has_value()) return std::nullopt;
      for (const auto &member : value.object) {
        if (member.first == *key) {
          fail("duplicate JSON object key '" + *key + "'");
          return std::nullopt;
        }
      }
      skip_whitespace();
      if (pos_ >= text_.size() || text_[pos_] != ':') {
        fail("expected ':' after JSON object key");
        return std::nullopt;
      }
      ++pos_;
      skip_whitespace();
      std::optional<Value> member = parse_value(depth + 1);
      if (!member.has_value()) return std::nullopt;
      value.object.emplace_back(std::move(*key), std::move(*member));
      skip_whitespace();
      if (pos_ >= text_.size()) {
        fail("unterminated JSON object");
        return std::nullopt;
      }
      if (text_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (text_[pos_] == '}') {
        ++pos_;
        return value;
      }
      fail("expected ',' or '}' in JSON object");
      return std::nullopt;
    }
  }

  std::string_view text_;
  std::size_t pos_ = 0;
  std::string error_;
};

}  // namespace

const Value *Value::find(std::string_view key) const {
  if (type != Type::Object) return nullptr;
  for (const auto &member : object) {
    if (member.first == key) return &member.second;
  }
  return nullptr;
}

std::optional<Value> parse(std::string_view text, std::string *error) {
  Parser parser(text);
  return parser.parse_document(error);
}

std::string quote(std::string_view text) {
  static const char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(text.size() + 2);
  out.push_back('"');
  for (const char raw : text) {
    const unsigned char c = static_cast<unsigned char>(raw);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0x0F]);
        } else {
          out.push_back(raw);
        }
    }
  }
  out.push_back('"');
  return out;
}

}  // namespace ghostane::json
