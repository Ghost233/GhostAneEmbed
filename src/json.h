#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ghostane::json {

// Minimal JSON tree used by the HTTP endpoints. Object members keep their
// input order; duplicate keys are rejected by the parser.
struct Value {
  enum class Type { Null, Boolean, Number, String, Array, Object };

  Type type = Type::Null;
  bool boolean = false;
  double number = 0.0;
  int64_t integer = 0;
  // True only when the literal is an integer without fraction or exponent
  // and fits in int64.
  bool number_is_integer = false;
  std::string string;
  std::vector<Value> array;
  std::vector<std::pair<std::string, Value>> object;

  const Value *find(std::string_view key) const;
};

// Parses one complete JSON document. Rejects invalid UTF-8, lone surrogate
// escapes, trailing data and nesting deeper than 64 levels.
std::optional<Value> parse(std::string_view text, std::string *error);

// Returns a JSON string literal (including quotes) for valid UTF-8 text.
std::string quote(std::string_view text);

}  // namespace ghostane::json
