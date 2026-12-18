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

// GGUF Q8_0 block layout: one little-endian IEEE FP16 scale d followed by 32
// signed int8 quantized values qs (34 bytes for 32 elements). The dequantized
// value is float(d) * float(qs[i]).
inline constexpr std::uint64_t kQ8_0BlockElements = 32;
inline constexpr std::uint64_t kQ8_0BlockBytes = 34;

// Read-only memory mapping of a complete GGUF v2/v3 file. Construction parses
// header metadata, every tensor descriptor (name, dims, ggml type in
// {F32, F16, BF16, Q8_0}, data offset) and validates alignment, bounds, Q8_0
// block alignment/byte size and duplicates plus Q8_0 finite block scales.
// The file is opened O_RDONLY and mapped PROT_READ/MAP_PRIVATE; nothing is
// written. Unsupported tensor types (for example Q4_K, Q8_1) are rejected
// with a diagnostic naming the offending tensor and its ggml type.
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

// Decodes one 34-byte Q8_0 block into 32 FP32 values. Rejects a non-finite
// FP16 scale (Inf/NaN); zero and subnormal finite scales are accepted.
bool q8_0_decode_block(const std::uint8_t *block, float *out32, std::string *error);

// Validates a complete Q8_0 payload: element count divisible by 32, at least
// blocks*34 bytes available, and every block scale finite.
bool q8_0_validate(const std::uint8_t *data, std::uint64_t payload_bytes, std::uint64_t elements,
                   std::string *error);

// Native read-only dequantization of a complete Q8_0 payload into FP32 values
// in GGUF ne/row-major order; shares validation with q8_0_validate.
bool q8_0_dequantize(const std::uint8_t *data, std::uint64_t payload_bytes, std::uint64_t elements,
                     std::vector<float> *out, std::string *error);

}  // namespace ghostane::gguf
