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
  enum class Kind { String, Strings, Integers, Floats, Bool, Integer, Float, Skipped };
  Kind kind = Kind::Skipped;
  std::string string;
  std::vector<std::string> strings;
  std::vector<int64_t> integers;
  std::vector<double> floats;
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

// GGML K-quant super-block sizes (QK_K = 256 elements per super-block). Each
// block is laid out exactly as the GGML packed struct with little-endian FP16
// super-scales: Q2_K 84, Q3_K 110, Q4_K 144, Q5_K 176, Q6_K 210 bytes.
inline constexpr std::uint64_t kKQuantBlockElements = 256;
inline constexpr std::uint64_t kQ2KBlockBytes = 84;
inline constexpr std::uint64_t kQ3KBlockBytes = 110;
inline constexpr std::uint64_t kQ4KBlockBytes = 144;
inline constexpr std::uint64_t kQ5KBlockBytes = 176;
inline constexpr std::uint64_t kQ6KBlockBytes = 210;

// GGML non-linear 4-bit IQ4 block layouts used by Unsloth Dynamic (UD)
// mixed-precision GGUFs: IQ4_NL (type 20) is 32 elements in 18 bytes
// (FP16 d + 16 packed nibble bytes); IQ4_XS (type 23) is 256 elements in
// 136 bytes (FP16 d + u16 scales_h + 4 scales_l bytes + 128 packed nibbles).
inline constexpr std::uint64_t kIq4NlBlockElements = 32;
inline constexpr std::uint64_t kIq4NlBlockBytes = 18;
inline constexpr std::uint64_t kIq4XsBlockElements = 256;
inline constexpr std::uint64_t kIq4XsBlockBytes = 136;

// Read-only memory mapping of a complete GGUF v2/v3 file. Construction parses
// header metadata, every tensor descriptor (name, dims, ggml type in
// {F32, F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS}, data offset) and
// validates alignment, bounds, block alignment/byte size and duplicates plus
// finite Q8_0/K-quant/IQ4 block scales. The file is opened O_RDONLY and mapped
// PROT_READ/MAP_PRIVATE; nothing is written. Unsupported tensor types (for
// example Q8_1, Q8_K or IQ2_XXS) are rejected with a diagnostic naming the
// offending tensor and its ggml type.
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

// True for the GGML K-quant weight types Q2_K (10), Q3_K (11), Q4_K (12),
// Q5_K (13) and Q6_K (14). Q8_K is an activation/quantization intermediate and
// is not a supported weight type here.
bool is_k_quant_type(std::uint32_t ggml_type);

// Returns the packed byte size of one 256-element super-block for a supported
// K-quant type, or 0 for any other ggml type.
std::uint64_t k_quant_block_bytes(std::uint32_t ggml_type);

// Maps a GGUF ggml type name (F32, F16, BF16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K,
// Q6_K, IQ4_NL, IQ4_XS) to its numeric type code; returns std::nullopt for any other name.
std::optional<std::uint32_t> ggml_type_from_name(const std::string &type_name);

// Decodes one complete K-quant super-block (256 elements) into 256 FP32 values
// in GGUF ne/row-major order. All FP16 super-scales (d and dmin where the
// layout has one) are validated finite (Inf/NaN rejected; zero and subnormal
// finite scales accepted) before any output is written.
bool k_quant_decode_block(std::uint32_t ggml_type, const std::uint8_t *block, float *out256,
                          std::string *error);

// Validates a complete K-quant payload: supported type, element count
// divisible by 256, at least blocks*block_bytes available, and every
// super-block FP16 scale finite. Diagnostics name the type and block index.
bool k_quant_validate(std::uint32_t ggml_type, const std::uint8_t *data, std::uint64_t payload_bytes,
                      std::uint64_t elements, std::string *error);

// Native read-only dequantization of a complete K-quant payload into FP32
// values in GGUF ne/row-major order; shares validation with k_quant_validate.
bool k_quant_dequantize(std::uint32_t ggml_type, const std::uint8_t *data, std::uint64_t payload_bytes,
                        std::uint64_t elements, std::vector<float> *out, std::string *error);

// True for the GGML non-linear 4-bit IQ4 weight types IQ4_NL (20) and IQ4_XS (23).
bool is_iq4_type(std::uint32_t ggml_type);

// Decodes one complete IQ4 block (IQ4_NL 32 elements / 18 bytes, IQ4_XS 256
// elements / 136 bytes) into FP32 values using the fixed 16-value GGML
// non-linear lookup table and the block FP16 scale(s). Non-finite FP16 scales
// (Inf/NaN) are rejected before any output is written.
bool iq4_decode_block(std::uint32_t ggml_type, const std::uint8_t *block, float *out,
                      std::string *error);

// Validates an IQ4 payload: supported type, element count divisible by the
// block size, enough bytes, and every block FP16 scale finite.
bool iq4_validate(std::uint32_t ggml_type, const std::uint8_t *data, std::uint64_t payload_bytes,
                  std::uint64_t elements, std::string *error);

// Native read-only dequantization of a complete IQ4 payload into FP32 values in
// GGUF ne/row-major order; shares validation with iq4_validate.
bool iq4_dequantize(std::uint32_t ggml_type, const std::uint8_t *data, std::uint64_t payload_bytes,
                    std::uint64_t elements, std::vector<float> *out, std::string *error);

}  // namespace ghostane::gguf
