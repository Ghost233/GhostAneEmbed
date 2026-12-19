#include "wemm_weights.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <algorithm>

#include "json_dom.h"

namespace ghostane {

namespace {

float float16_bits_to_float(std::uint16_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  const std::uint32_t exponent = (bits >> 10) & 0x1fu;
  const std::uint32_t mantissa = bits & 0x3ffu;
  std::uint32_t out_bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      out_bits = sign;
    } else {
      std::uint32_t m = mantissa;
      int exp = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --exp;
      }
      m &= 0x3ffu;
      out_bits = sign | (static_cast<std::uint32_t>(exp + 127) << 23) | (m << 13);
    }
  } else if (exponent == 0x1fu) {
    out_bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    out_bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &out_bits, sizeof(value));
  return value;
}

}  // namespace

SafetensorsFile::~SafetensorsFile() { reset(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile &&other) noexcept
    : fd_(other.fd_),
      mapping_(other.mapping_),
      file_bytes_(other.file_bytes_),
      data_start_(other.data_start_),
      tensors_(std::move(other.tensors_)) {
  other.fd_ = -1;
  other.mapping_ = nullptr;
  other.file_bytes_ = 0;
  other.data_start_ = 0;
}

SafetensorsFile &SafetensorsFile::operator=(SafetensorsFile &&other) noexcept {
  if (this != &other) {
    reset();
    fd_ = other.fd_;
    mapping_ = other.mapping_;
    file_bytes_ = other.file_bytes_;
    data_start_ = other.data_start_;
    tensors_ = std::move(other.tensors_);
    other.fd_ = -1;
    other.mapping_ = nullptr;
    other.file_bytes_ = 0;
    other.data_start_ = 0;
  }
  return *this;
}

void SafetensorsFile::reset() {
  if (mapping_ != nullptr && mapping_ != MAP_FAILED) {
    ::munmap(const_cast<std::uint8_t *>(mapping_), file_bytes_);
  }
  mapping_ = nullptr;
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
  file_bytes_ = 0;
  data_start_ = 0;
  tensors_.clear();
}

SafetensorsFile SafetensorsFile::open_readonly(const std::string &path) {
  SafetensorsFile file;
  file.fd_ = ::open(path.c_str(), O_RDONLY);
  if (file.fd_ < 0) {
    throw std::runtime_error("cannot open weights '" + path + "': " + std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(file.fd_, &st) != 0) {
    const std::string message = std::strerror(errno);
    file.reset();
    throw std::runtime_error("cannot stat weights '" + path + "': " + message);
  }
  file.file_bytes_ = static_cast<std::size_t>(st.st_size);
  if (file.file_bytes_ < 8) {
    file.reset();
    throw std::runtime_error("weights file is truncated: " + path);
  }
  void *mapped = ::mmap(nullptr, file.file_bytes_, PROT_READ, MAP_PRIVATE, file.fd_, 0);
  if (mapped == MAP_FAILED) {
    const std::string message = std::strerror(errno);
    file.reset();
    throw std::runtime_error("cannot map weights '" + path + "': " + message);
  }
  file.mapping_ = static_cast<const std::uint8_t *>(mapped);
  std::uint64_t header_length = 0;
  std::memcpy(&header_length, file.mapping_, sizeof(header_length));
  if (header_length > file.file_bytes_ - 8) {
    file.reset();
    throw std::runtime_error("invalid safetensors header length in " + path);
  }
  file.data_start_ = 8 + static_cast<std::size_t>(header_length);
  const std::string header_text(reinterpret_cast<const char *>(file.mapping_ + 8),
                                static_cast<std::size_t>(header_length));
  Json header;
  try {
    header = Json::parse(header_text);
  } catch (const std::exception &error) {
    file.reset();
    throw std::runtime_error("invalid safetensors header: " + std::string(error.what()));
  }
  for (const auto &entry : header.as_object()) {
    if (entry.first == "__metadata__") continue;
    const Json &value = entry.second;
    SafetensorInfo info;
    info.dtype = value.at("dtype").as_string();
    for (const Json &dim : value.at("shape").as_array()) {
      info.shape.push_back(static_cast<std::int64_t>(dim.as_int64()));
    }
    const auto &offsets = value.at("data_offsets").as_array();
    if (offsets.size() != 2) throw std::runtime_error("invalid tensor offsets for " + entry.first);
    info.offset = static_cast<std::size_t>(offsets[0].as_int64());
    info.nbytes = static_cast<std::size_t>(offsets[1].as_int64() - offsets[0].as_int64());
    if (file.data_start_ + info.offset + info.nbytes > file.file_bytes_) {
      throw std::runtime_error("tensor '" + entry.first + "' exceeds weights file size");
    }
    file.tensors_.emplace(entry.first, std::move(info));
  }
  return file;
}

const SafetensorInfo &SafetensorsFile::info(const std::string &name) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("missing tensor '" + name + "' in weights file");
  return it->second;
}

std::vector<std::string> SafetensorsFile::names() const {
  std::vector<std::string> out;
  out.reserve(tensors_.size());
  for (const auto &entry : tensors_) out.push_back(entry.first);
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<std::string> SafetensorsFile::tensor_names() const {
  std::vector<std::string> names;
  names.reserve(tensors_.size());
  for (const auto &entry : tensors_) names.push_back(entry.first);
  std::sort(names.begin(), names.end());
  return names;
}

const std::uint8_t *SafetensorsFile::data_ptr(const SafetensorInfo &info) const {
  return mapping_ + data_start_ + info.offset;
}

std::vector<float> SafetensorsFile::to_float32(const std::string &name) const {
  const SafetensorInfo &t = info(name);
  std::size_t count = 1;
  for (const std::int64_t dim : t.shape) count *= static_cast<std::size_t>(dim);
  const std::uint8_t *src = data_ptr(t);
  std::vector<float> out(count);
  if (t.dtype == "BF16") {
    if (t.nbytes != count * 2) throw std::runtime_error("BF16 size mismatch for " + name);
    for (std::size_t i = 0; i < count; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + i * 2, 2);
      std::uint32_t expanded = static_cast<std::uint32_t>(bits) << 16;
      std::memcpy(&out[i], &expanded, 4);
    }
  } else if (t.dtype == "F32") {
    if (t.nbytes != count * 4) throw std::runtime_error("F32 size mismatch for " + name);
    std::memcpy(out.data(), src, count * 4);
  } else if (t.dtype == "F16") {
    if (t.nbytes != count * 2) throw std::runtime_error("F16 size mismatch for " + name);
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint16_t bits = static_cast<std::uint16_t>(src[i * 2] | (src[i * 2 + 1] << 8));
      out[i] = float16_bits_to_float(bits);
    }
  } else {
    throw std::runtime_error("unsupported tensor dtype '" + t.dtype + "' for " + name);
  }
  return out;
}

std::vector<float> SafetensorsFile::row_to_float32(const std::string &name, std::int64_t row) const {
  const SafetensorInfo &t = info(name);
  if (t.shape.size() != 2 || row < 0 || row >= t.shape[0]) {
    throw std::runtime_error("invalid row lookup for tensor " + name);
  }
  const std::size_t cols = static_cast<std::size_t>(t.shape[1]);
  const std::uint8_t *src = data_ptr(t);
  std::vector<float> out(cols);
  if (t.dtype == "BF16") {
    const std::uint8_t *row_ptr = src + static_cast<std::size_t>(row) * cols * 2;
    for (std::size_t i = 0; i < cols; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, row_ptr + i * 2, 2);
      std::uint32_t expanded = static_cast<std::uint32_t>(bits) << 16;
      std::memcpy(&out[i], &expanded, 4);
    }
  } else if (t.dtype == "F32") {
    std::memcpy(out.data(), src + static_cast<std::size_t>(row) * cols * 4, cols * 4);
  } else if (t.dtype == "F16") {
    const std::uint8_t *row_ptr = src + static_cast<std::size_t>(row) * cols * 2;
    for (std::size_t i = 0; i < cols; ++i) {
      const std::uint16_t bits = static_cast<std::uint16_t>(row_ptr[i * 2] | (row_ptr[i * 2 + 1] << 8));
      out[i] = float16_bits_to_float(bits);
    }
  } else {
    throw std::runtime_error("unsupported tensor dtype '" + t.dtype + "' for " + name);
  }
  return out;
}

SafetensorsFile::RawTensorView SafetensorsFile::raw_view(const std::string &name) const {
  const SafetensorInfo &t = info(name);
  return RawTensorView{data_ptr(t), t.nbytes};
}

std::string sha256_bytes(const std::string &data) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest);
  static const char *hex = "0123456789abcdef";
  std::string out;
  out.reserve(CC_SHA256_DIGEST_LENGTH * 2);
  for (const unsigned char byte : digest) {
    out.push_back(hex[byte >> 4]);
    out.push_back(hex[byte & 0x0f]);
  }
  return out;
}

std::string sha256_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open '" + path + "' for hashing");
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  std::vector<char> buffer(1 << 20);
  while (in) {
    in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize n = in.gcount();
    if (n > 0) CC_SHA256_Update(&ctx, buffer.data(), static_cast<CC_LONG>(n));
  }
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &ctx);
  static const char *hex = "0123456789abcdef";
  std::string out;
  out.reserve(CC_SHA256_DIGEST_LENGTH * 2);
  for (const unsigned char byte : digest) {
    out.push_back(hex[byte >> 4]);
    out.push_back(hex[byte & 0x0f]);
  }
  return out;
}

}  // namespace ghostane
