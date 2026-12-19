#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ghostane {

struct SafetensorInfo {
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::size_t offset = 0;  // byte offset from the start of the data section
  std::size_t nbytes = 0;
};

// Read-only memory-mapped safetensors file. The source file is opened O_RDONLY
// and mapped PROT_READ; it is never written or modified.
class SafetensorsFile {
 public:
  SafetensorsFile() = default;
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile &) = delete;
  SafetensorsFile &operator=(const SafetensorsFile &) = delete;
  SafetensorsFile(SafetensorsFile &&other) noexcept;
  SafetensorsFile &operator=(SafetensorsFile &&other) noexcept;

  static SafetensorsFile open_readonly(const std::string &path);

  bool contains(const std::string &name) const { return tensors_.count(name) != 0; }
  std::vector<std::string> tensor_names() const;
  const SafetensorInfo &info(const std::string &name) const;
  // Names of all non-metadata tensors in the mapped header (sorted).
  std::vector<std::string> names() const;

  // Decodes BF16, F32 or F16 tensor into FP32 row-major values. BF16 -> FP32
  // is an exact widening, matching the official reference's float32 model;
  // F16 is widened exactly by the shared conversion used by MLX affine
  // high-precision tensors.
  std::vector<float> to_float32(const std::string &name) const;
  // Decodes one row of a 2-D BF16/F32 tensor directly without materializing
  // the whole matrix (used for the mmap-backed token embedding lookup).
  std::vector<float> row_to_float32(const std::string &name, std::int64_t row) const;

  // Read-only raw tensor bytes in their on-disk dtype (valid while this file
  // object is open). Used by the T14 raw-weight converter for direct copies.
  struct RawTensorView {
    const std::uint8_t *data = nullptr;
    std::size_t bytes = 0;
  };
  RawTensorView raw_view(const std::string &name) const;

 private:
  void reset();
  const std::uint8_t *data_ptr(const SafetensorInfo &info) const;

  int fd_ = -1;
  const std::uint8_t *mapping_ = nullptr;
  std::size_t file_bytes_ = 0;
  std::size_t data_start_ = 0;
  std::unordered_map<std::string, SafetensorInfo> tensors_;
};

// SHA-256 helpers; return lowercase hex.
std::string sha256_file(const std::string &path);
std::string sha256_bytes(const std::string &data);

}  // namespace ghostane
