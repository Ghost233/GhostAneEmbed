#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ghostane::gguf {

// Subset of a GGUF metadata value needed by the tokenizer loader. Arrays of
// strings and arrays of integers are kept; other scalar kinds are kept as
// numbers or skipped.
struct MetaValue {
  enum class Kind { String, Strings, Integers, Bool, Integer, Float, Skipped };
  Kind kind = Kind::Skipped;
  std::string string;
  std::vector<std::string> strings;
  std::vector<int64_t> integers;
  bool boolean = false;
  int64_t integer = 0;
  double floating = 0.0;
};

struct Metadata {
  std::uint32_t version = 0;
  std::uint64_t tensor_count = 0;
  std::unordered_map<std::string, MetaValue> values;
};

// Reads the metadata key-value section of a GGUF v2/v3 file. Only metadata is
// read; tensor data is never touched. Returns std::nullopt and fills *error
// with a diagnostic naming the file on any I/O, format or truncation error.
std::optional<Metadata> read_metadata(const std::string &path, std::string *error);

}  // namespace ghostane::gguf
