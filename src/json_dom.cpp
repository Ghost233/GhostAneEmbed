#include "json_dom.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace ghostane {
namespace {

class Parser {
 public:
  explicit Parser(const std::string &text) : text_(text) {}

  Json parse_document() {
    skip_ws();
    Json value = parse_value(0);
    skip_ws();
    if (pos_ != text_.size()) fail("trailing characters after JSON value");
    return value;
  }

 private:
  [[noreturn]] void fail(const std::string &message) const {
    throw JsonError("JSON parse error at byte " + std::to_string(pos_) + ": " + message);
  }

  void skip_ws() {
    while (pos_ < text_.size()) {
      const char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool consume(char expected) {
    if (pos_ < text_.size() && text_[pos_] == expected) {
      ++pos_;
      return true;
    }
    return false;
  }

  Json parse_value(int depth) {
    if (depth > 200) fail("nesting too deep");
    if (pos_ >= text_.size()) fail("unexpected end of input");
    const char c = text_[pos_];
    if (c == '{') return parse_object(depth);
    if (c == '[') return parse_array(depth);
    if (c == '"') return Json(parse_string());
    if (c == 't') {
      expect_literal("true");
      return Json(true);
    }
    if (c == 'f') {
      expect_literal("false");
      return Json(false);
    }
    if (c == 'n') {
      expect_literal("null");
      return Json();
    }
    return parse_number();
  }

  void expect_literal(const char *literal) {
    const std::size_t length = std::char_traits<char>::length(literal);
    if (text_.compare(pos_, length, literal) != 0) fail("invalid literal");
    pos_ += length;
  }

  static void append_utf8(std::string &out, unsigned int code_point) {
    if (code_point <= 0x7f) {
      out.push_back(static_cast<char>(code_point));
    } else if (code_point <= 0x7ff) {
      out.push_back(static_cast<char>(0xc0 | (code_point >> 6)));
      out.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else if (code_point <= 0xffff) {
      out.push_back(static_cast<char>(0xe0 | (code_point >> 12)));
      out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else {
      out.push_back(static_cast<char>(0xf0 | (code_point >> 18)));
      out.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    }
  }

  unsigned int parse_hex4() {
    if (pos_ + 4 > text_.size()) fail("truncated \\u escape");
    unsigned int value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[pos_++];
      value <<= 4;
      if (c >= '0' && c <= '9') {
        value |= static_cast<unsigned int>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        value |= static_cast<unsigned int>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        value |= static_cast<unsigned int>(c - 'A' + 10);
      } else {
        fail("invalid \\u escape");
      }
    }
    return value;
  }

  std::string parse_string() {
    if (!consume('"')) fail("expected string");
    std::string out;
    while (pos_ < text_.size()) {
      const unsigned char c = static_cast<unsigned char>(text_[pos_++]);
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= text_.size()) fail("truncated escape");
        const char e = text_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            unsigned int cp = parse_hex4();
            if (cp >= 0xd800 && cp <= 0xdbff) {
              if (pos_ + 2 > text_.size() || text_[pos_] != '\\' || text_[pos_ + 1] != 'u') {
                fail("missing low surrogate");
              }
              pos_ += 2;
              const unsigned int low = parse_hex4();
              if (low < 0xdc00 || low > 0xdfff) fail("invalid low surrogate");
              cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
            } else if (cp >= 0xdc00 && cp <= 0xdfff) {
              fail("unexpected low surrogate");
            }
            append_utf8(out, cp);
            break;
          }
          default:
            fail("invalid escape");
        }
      } else if (c < 0x20) {
        fail("control character in string");
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
    fail("unterminated string");
  }

  Json parse_number() {
    const std::size_t start = pos_;
    if (pos_ < text_.size() && text_[pos_] == '-') ++pos_;
    if (pos_ >= text_.size()) fail("invalid number");
    if (text_[pos_] == '0') {
      ++pos_;
    } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    } else {
      fail("invalid number");
    }
    if (pos_ < text_.size() && text_[pos_] == '.') {
      ++pos_;
      if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') fail("invalid number fraction");
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
      if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') fail("invalid number exponent");
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    }
    const std::string token = text_.substr(start, pos_ - start);
    char *end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end == nullptr || *end != '\0') fail("invalid number");
    return Json(value);
  }

  Json parse_array(int depth) {
    consume('[');
    Json result = Json::array();
    skip_ws();
    if (consume(']')) return result;
    for (;;) {
      skip_ws();
      result.push(parse_value(depth + 1));
      skip_ws();
      if (consume(']')) return result;
      if (!consume(',')) fail("expected ',' or ']' in array");
    }
  }

  Json parse_object(int depth) {
    consume('{');
    Json result = Json::object();
    skip_ws();
    if (consume('}')) return result;
    for (;;) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      if (!consume(':')) fail("expected ':' after object key");
      skip_ws();
      result.set(key, parse_value(depth + 1));
      skip_ws();
      if (consume('}')) return result;
      if (!consume(',')) fail("expected ',' or '}' in object");
    }
  }

  const std::string &text_;
  std::size_t pos_ = 0;
};

}  // namespace

Json::Json(bool value) : type_(Type::Bool), bool_(value) {}
Json::Json(int value) : type_(Type::Number), number_(static_cast<double>(value)) {}
Json::Json(long long value) : type_(Type::Number), number_(static_cast<double>(value)) {}
Json::Json(double value) : type_(Type::Number), number_(value) {}
Json::Json(std::string value) : type_(Type::String), string_(std::move(value)) {}
Json::Json(const char *value) : type_(Type::String), string_(value != nullptr ? value : "") {}

Json Json::array() {
  Json value;
  value.type_ = Type::Array;
  return value;
}

Json Json::object() {
  Json value;
  value.type_ = Type::Object;
  return value;
}

bool Json::as_bool() const {
  if (type_ != Type::Bool) throw JsonError("JSON value is not a boolean");
  return bool_;
}

double Json::as_number() const {
  if (type_ != Type::Number) throw JsonError("JSON value is not a number");
  return number_;
}

long long Json::as_int64() const {
  const double value = as_number();
  if (!std::isfinite(value) || value != std::floor(value) || value < -9.0e15 || value > 9.0e15) {
    throw JsonError("JSON number is not an integer");
  }
  return static_cast<long long>(value);
}

int Json::as_int() const {
  const long long value = as_int64();
  if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
    throw JsonError("JSON integer out of range");
  }
  return static_cast<int>(value);
}

const std::string &Json::as_string() const {
  if (type_ != Type::String) throw JsonError("JSON value is not a string");
  return string_;
}

const std::vector<Json> &Json::as_array() const {
  if (type_ != Type::Array) throw JsonError("JSON value is not an array");
  return array_;
}

std::vector<Json> &Json::as_array() {
  if (type_ != Type::Array) throw JsonError("JSON value is not an array");
  return array_;
}

const std::vector<std::pair<std::string, Json>> &Json::as_object() const {
  if (type_ != Type::Object) throw JsonError("JSON value is not an object");
  return object_;
}

void Json::push(Json value) {
  if (type_ != Type::Array) throw JsonError("JSON value is not an array");
  array_.push_back(std::move(value));
}

void Json::set(const std::string &key, Json value) {
  if (type_ != Type::Object) throw JsonError("JSON value is not an object");
  object_.emplace_back(key, std::move(value));
}

const Json &Json::at(const std::string &key) const {
  if (const Json *found = find(key)) return *found;
  throw JsonError("missing JSON key '" + key + "'");
}

const Json *Json::find(const std::string &key) const {
  if (type_ != Type::Object) return nullptr;
  // Later duplicate keys override earlier ones (object_ is insertion-ordered).
  for (auto it = object_.rbegin(); it != object_.rend(); ++it) {
    if (it->first == key) return &it->second;
  }
  return nullptr;
}

bool Json::contains(const std::string &key) const { return find(key) != nullptr; }

std::vector<int> Json::as_int_vector() const {
  std::vector<int> out;
  out.reserve(as_array().size());
  for (const Json &item : as_array()) out.push_back(item.as_int());
  return out;
}

std::string Json::dump_escaped_string() const { return json_escape(as_string()); }

std::string json_escape(const std::string &value) {
  std::string out = "\"";
  for (const unsigned char c : value) {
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
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(c));
          out += buffer;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
  return out;
}

std::string json_number(double value) {
  if (!std::isfinite(value)) return "null";
  if (value == std::floor(value) && std::fabs(value) < 1.0e15) {
    return std::to_string(static_cast<long long>(value));
  }
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::general, 12);
  if (result.ec == std::errc()) return std::string(buffer, result.ptr);
  std::snprintf(buffer, sizeof(buffer), "%.12g", value);
  return buffer;
}

namespace {

bool array_is_numeric(const Json &value) {
  for (const Json &item : value.as_array()) {
    if (!item.is_number()) return false;
  }
  return true;
}

void dump_value(const Json &value, std::string &out, int indent, int depth) {
  auto newline = [&](int level) {
    if (indent > 0) {
      out.push_back('\n');
      out.append(static_cast<std::size_t>(level * indent), ' ');
    }
  };
  switch (value.type()) {
    case Json::Type::Null: out += "null"; break;
    case Json::Type::Bool: out += value.as_bool() ? "true" : "false"; break;
    case Json::Type::Number: out += json_number(value.as_number()); break;
    case Json::Type::String: out += json_escape(value.as_string()); break;
    case Json::Type::Array: {
      const auto &items = value.as_array();
      if (items.empty()) {
        out += "[]";
        break;
      }
      if (indent < 0 || array_is_numeric(value)) {
        out.push_back('[');
        for (std::size_t i = 0; i < items.size(); ++i) {
          if (i) out += indent < 0 ? "," : ", ";
          dump_value(items[i], out, -1, depth + 1);
        }
        out.push_back(']');
        break;
      }
      out.push_back('[');
      for (std::size_t i = 0; i < items.size(); ++i) {
        if (i) out.push_back(',');
        newline(depth + 1);
        dump_value(items[i], out, indent, depth + 1);
      }
      newline(depth);
      out.push_back(']');
      break;
    }
    case Json::Type::Object: {
      const auto &entries = value.as_object();
      if (entries.empty()) {
        out += "{}";
        break;
      }
      out.push_back('{');
      for (std::size_t i = 0; i < entries.size(); ++i) {
        if (i) out.push_back(',');
        newline(depth + 1);
        out += json_escape(entries[i].first);
        out += indent < 0 ? ":" : ": ";
        dump_value(entries[i].second, out, indent, depth + 1);
      }
      newline(depth);
      out.push_back('}');
      break;
    }
  }
}

}  // namespace

std::string Json::dump(int indent) const {
  std::string out;
  dump_value(*this, out, indent, 0);
  if (indent > 0) out.push_back('\n');
  return out;
}

Json Json::parse(const std::string &text) {
  Parser parser(text);
  return parser.parse_document();
}

}  // namespace ghostane
