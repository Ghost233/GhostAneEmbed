#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ghostane {

class JsonError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Minimal JSON value used for model configs, reference manifests and reports.
class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Json() = default;
  explicit Json(bool value);
  explicit Json(int value);
  explicit Json(long long value);
  explicit Json(double value);
  explicit Json(std::string value);
  explicit Json(const char *value);

  static Json array();
  static Json object();

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_bool() const { return type_ == Type::Bool; }
  bool is_number() const { return type_ == Type::Number; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }

  bool as_bool() const;
  double as_number() const;
  long long as_int64() const;
  int as_int() const;
  const std::string &as_string() const;
  const std::vector<Json> &as_array() const;
  std::vector<Json> &as_array();
  const std::vector<std::pair<std::string, Json>> &as_object() const;

  void push(Json value);
  void set(const std::string &key, Json value);
  const Json &at(const std::string &key) const;
  const Json *find(const std::string &key) const;
  bool contains(const std::string &key) const;

  std::vector<int> as_int_vector() const;
  std::string dump_escaped_string() const;

  // Serializes to JSON text. indent > 0 pretty-prints; indent < 0 is compact.
  std::string dump(int indent = 2) const;

  // Parses a complete JSON document; throws JsonError on malformed input.
  static Json parse(const std::string &text);

 private:
  Type type_ = Type::Null;
  bool bool_ = false;
  double number_ = 0.0;
  std::string string_;
  std::vector<Json> array_;
  std::vector<std::pair<std::string, Json>> object_;
};

std::string json_escape(const std::string &value);
std::string json_number(double value);

}  // namespace ghostane
