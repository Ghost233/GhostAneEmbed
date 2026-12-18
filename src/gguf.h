#pragma once

#include <cstdint>
#include <memory>
#include <optional>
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

// One GGUF tensor descriptor from the tensor-info region. `dimensions` keeps
// the GGUF ne order (ne[0] is the contiguous/fastest-varying dimension).
// `offset` is relative to the aligned tensor-data section and
// `absolute_offset` is the validated file offset of the tensor payload.
struct TensorInfo {
  std::string name;
  std::vector<std::uint64_t> dimensions;
  std::uint32_t ggml_type = 0;
  std::string type_name;
  std::uint64_t offset = 0;
  std::uint64_t absolute_offset = 0;
  std::uint64_t byte_size = 0;
};

// Read-only memory mapping of a complete GGUF v2/v3 file. Construction parses
// header metadata, every tensor descriptor (name, dims, ggml type in
// {F32, F16, BF16}, data offset) and validates alignment, bounds and duplicates.
// The file is opened O_RDONLY and mapped PROT_READ/MAP_PRIVATE; nothing is
// written. Unsupported/quantized tensor types are rejected with a diagnostic
// naming the offending tensor and its ggml type.
class MappedModel {
 public:
  MappedModel();
  ~MappedModel();
  MappedModel(MappedModel &&other) noexcept;
  MappedModel &operator=(MappedModel &&other) noexcept;
  MappedModel(const MappedModel &) = delete;
  MappedModel &operator=(const MappedModel &) = delete;

  const Metadata &metadata() const;
  const std::vector<TensorInfo> &tensors() const;
  const TensorInfo *find_tensor(const std::string &name) const;
  const std::uint8_t *tensor_bytes(const TensorInfo &info) const;
  std::uint64_t alignment() const;
  std::uint64_t tensor_data_offset() const;
  std::uint64_t file_size() const;
  bool valid() const;

  friend bool read_model(const std::string &path, MappedModel *out, std::string *error);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Parses a complete GGUF v2/v3 file read-only through an mmap. On failure fills
// *error with a diagnostic naming the file; when a tensor is at fault the
// message also names that tensor.
bool read_model(const std::string &path, MappedModel *out, std::string *error);

// Reads the metadata key-value section of a GGUF v2/v3 file. Only metadata is
// read; tensor data is never touched. Returns std::nullopt and fills *error
// with a diagnostic naming the file on any I/O, format or truncation error.
std::optional<Metadata> read_metadata(const std::string &path, std::string *error);

}  // namespace ghostane::gguf
