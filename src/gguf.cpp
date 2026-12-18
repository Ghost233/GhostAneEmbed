#include "gguf.h"

#include <sys/stat.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>

namespace ghostane::gguf {
namespace {

constexpr std::uint64_t kMaxStringBytes = 64ull << 20;
constexpr std::uint64_t kMaxArrayElements = 16ull << 20;
constexpr std::uint64_t kMaxMetadataKeys = 1ull << 20;

struct FileCloser {
  void operator()(std::FILE *file) const {
    if (file != nullptr) std::fclose(file);
  }
};

class Reader {
 public:
  Reader(std::FILE *file, std::uint64_t size) : file_(file), size_(size) {}

  bool read_bytes(void *out, std::size_t length) {
    if (length == 0) return true;
    if (position_ > size_ || length > size_ - position_) return truncated();
    if (std::fread(out, 1, length, file_) != length) return truncated();
    position_ += length;
    return true;
  }

  bool read_u32(std::uint32_t *out) {
    unsigned char bytes[4];
    if (!read_bytes(bytes, 4)) return false;
    *out = static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) | (static_cast<std::uint32_t>(bytes[3]) << 24);
    return true;
  }

  bool read_u64(std::uint64_t *out) {
    unsigned char bytes[8];
    if (!read_bytes(bytes, 8)) return false;
    std::uint64_t value = 0;
    for (int i = 7; i >= 0; --i) value = (value << 8) | bytes[i];
    *out = value;
    return true;
  }

  bool read_string(std::string *out) {
    std::uint64_t length = 0;
    if (!read_u64(&length)) return false;
    if (length > kMaxStringBytes) {
      error_ = "GGUF string length is out of bounds";
      return false;
    }
    if (position_ > size_ || length > size_ - position_) return truncated();
    out->resize(static_cast<std::size_t>(length));
    return read_bytes(out->data(), static_cast<std::size_t>(length));
  }

  bool truncated() {
    error_ = "unexpected end of file while reading GGUF metadata";
    return false;
  }

  bool fail(const std::string &message) {
    error_ = message;
    return false;
  }

  const std::string &error() const { return error_; }

 private:
  std::FILE *file_;
  std::uint64_t size_;
  std::uint64_t position_ = 0;
  std::string error_;
};

// GGUF value type ids.
enum : std::uint32_t {
  kUint8 = 0,
  kInt8 = 1,
  kUint16 = 2,
  kInt16 = 3,
  kUint32 = 4,
  kInt32 = 5,
  kFloat32 = 6,
  kBool = 7,
  kString = 8,
  kArray = 9,
  kUint64 = 10,
  kInt64 = 11,
  kFloat64 = 12,
};

bool scalar_size(std::uint32_t type, std::uint64_t *size) {
  switch (type) {
    case kUint8: case kInt8: case kBool: *size = 1; return true;
    case kUint16: case kInt16: *size = 2; return true;
    case kUint32: case kInt32: case kFloat32: *size = 4; return true;
    case kUint64: case kInt64: case kFloat64: *size = 8; return true;
    default: return false;
  }
}

bool read_scalar_integer(Reader &reader, std::uint32_t type, std::int64_t *out) {
  std::uint64_t size = 0;
  if (!scalar_size(type, &size) || type == kFloat32 || type == kFloat64) {
    return reader.fail("internal: expected integer GGUF scalar");
  }
  unsigned char bytes[8] = {};
  if (!reader.read_bytes(bytes, static_cast<std::size_t>(size))) return false;
  std::uint64_t raw = 0;
  for (std::size_t i = 0; i < size; ++i) raw |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
  switch (type) {
    case kUint8: case kBool: *out = static_cast<std::int64_t>(raw); return true;
    case kInt8: *out = static_cast<std::int8_t>(raw); return true;
    case kUint16: *out = static_cast<std::int64_t>(raw); return true;
    case kInt16: *out = static_cast<std::int16_t>(raw); return true;
    case kUint32: *out = static_cast<std::int64_t>(raw); return true;
    case kInt32: *out = static_cast<std::int32_t>(raw); return true;
    case kUint64: *out = static_cast<std::int64_t>(raw); return true;
    case kInt64: *out = static_cast<std::int64_t>(raw); return true;
    default: return reader.fail("unsupported GGUF integer type");
  }
}

bool read_value(Reader &reader, std::uint32_t type, int depth, MetaValue *out);

bool read_array(Reader &reader, int depth, MetaValue *out) {
  if (depth > 8) return reader.fail("GGUF array nesting is too deep");
  std::uint32_t element_type = 0;
  std::uint64_t count = 0;
  if (!reader.read_u32(&element_type) || !reader.read_u64(&count)) return false;
  if (count > kMaxArrayElements) return reader.fail("GGUF array is too large");
  if (element_type == kString) {
    out->kind = MetaValue::Kind::Strings;
    out->strings.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
      std::string value;
      if (!reader.read_string(&value)) return false;
      out->strings.push_back(std::move(value));
    }
    return true;
  }
  if (element_type != kArray && element_type != kFloat32 && element_type != kFloat64) {
    std::uint64_t size = 0;
    if (!scalar_size(element_type, &size)) return reader.fail("unknown GGUF array element type");
    out->kind = MetaValue::Kind::Integers;
    out->integers.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
      std::int64_t value = 0;
      if (!read_scalar_integer(reader, element_type, &value)) return false;
      out->integers.push_back(value);
    }
    return true;
  }
  // Arrays of arrays are not used by the tokenizer; skip them.
  for (std::uint64_t i = 0; i < count; ++i) {
    MetaValue ignored;
    if (!read_value(reader, element_type, depth + 1, &ignored)) return false;
  }
  out->kind = MetaValue::Kind::Skipped;
  return true;
}

bool read_value(Reader &reader, std::uint32_t type, int depth, MetaValue *out) {
  switch (type) {
    case kString:
      out->kind = MetaValue::Kind::String;
      return reader.read_string(&out->string);
    case kBool: {
      unsigned char byte = 0;
      if (!reader.read_bytes(&byte, 1)) return false;
      out->kind = MetaValue::Kind::Bool;
      out->boolean = byte != 0;
      return true;
    }
    case kFloat32:
    case kFloat64: {
      std::uint64_t size = type == kFloat32 ? 4 : 8;
      unsigned char bytes[8] = {};
      if (!reader.read_bytes(bytes, static_cast<std::size_t>(size))) return false;
      out->kind = MetaValue::Kind::Float;
      if (type == kFloat32) {
        float value = 0;
        std::memcpy(&value, bytes, 4);
        out->floating = value;
      } else {
        double value = 0;
        std::memcpy(&value, bytes, 8);
        out->floating = value;
      }
      return true;
    }
    case kArray:
      return read_array(reader, depth, out);
    default: {
      std::int64_t value = 0;
      if (!read_scalar_integer(reader, type, &value)) return false;
      out->kind = MetaValue::Kind::Integer;
      out->integer = value;
      return true;
    }
  }
}

}  // namespace

std::optional<Metadata> read_metadata(const std::string &path, std::string *error) {
  auto fail = [&](const std::string &message) -> std::optional<Metadata> {
    if (error) *error = message;
    return std::nullopt;
  };

  struct stat info {};
  if (::stat(path.c_str(), &info) != 0) {
    return fail("cannot open model file '" + path + "': " + std::strerror(errno));
  }
  if (S_ISDIR(info.st_mode)) {
    return fail("cannot open model file '" + path + "': is a directory, expected a .gguf file");
  }
  std::unique_ptr<std::FILE, FileCloser> file(std::fopen(path.c_str(), "rb"));
  if (!file) {
    return fail("cannot open model file '" + path + "': " + std::strerror(errno));
  }
  if (info.st_size < 0) return fail("cannot determine size of model file '" + path + "'");
  Reader reader(file.get(), static_cast<std::uint64_t>(info.st_size));

  char magic[4];
  if (!reader.read_bytes(magic, 4)) {
    return fail("'" + path + "' is not a GGUF file (file is too short)");
  }
  if (std::memcmp(magic, "GGUF", 4) != 0) {
    return fail("'" + path + "' is not a GGUF file (bad magic)");
  }
  Metadata metadata;
  std::uint64_t tensor_count = 0;
  std::uint64_t kv_count = 0;
  if (!reader.read_u32(&metadata.version) || !reader.read_u64(&tensor_count) || !reader.read_u64(&kv_count)) {
    return fail("'" + path + "': " + reader.error());
  }
  if (metadata.version != 2 && metadata.version != 3) {
    return fail("'" + path + "': unsupported GGUF version " + std::to_string(metadata.version) +
                " (expected 2 or 3)");
  }
  metadata.tensor_count = tensor_count;
  if (kv_count > kMaxMetadataKeys) {
    return fail("'" + path + "': GGUF metadata key count is too large");
  }
  for (std::uint64_t i = 0; i < kv_count; ++i) {
    std::string key;
    if (!reader.read_string(&key)) return fail("'" + path + "': " + reader.error());
    std::uint32_t type = 0;
    if (!reader.read_u32(&type)) return fail("'" + path + "': " + reader.error());
    MetaValue value;
    if (!read_value(reader, type, 0, &value)) return fail("'" + path + "': " + reader.error());
    metadata.values.emplace(std::move(key), std::move(value));
  }
  return metadata;
}

namespace {

class MemReader {
 public:
  MemReader(const std::uint8_t *data, std::uint64_t size) : data_(data), size_(size) {}

  bool read_bytes(void *out, std::size_t length) {
    if (length == 0) return true;
    if (position_ > size_ || length > size_ - position_) return truncated();
    std::memcpy(out, data_ + position_, length);
    position_ += length;
    return true;
  }

  bool read_u32(std::uint32_t *out) {
    unsigned char bytes[4];
    if (!read_bytes(bytes, 4)) return false;
    *out = static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) | (static_cast<std::uint32_t>(bytes[3]) << 24);
    return true;
  }

  bool read_u64(std::uint64_t *out) {
    unsigned char bytes[8];
    if (!read_bytes(bytes, 8)) return false;
    std::uint64_t value = 0;
    for (int i = 7; i >= 0; --i) value = (value << 8) | bytes[i];
    *out = value;
    return true;
  }

  bool read_string(std::string *out) {
    std::uint64_t length = 0;
    if (!read_u64(&length)) return false;
    if (length > kMaxStringBytes) return fail("GGUF string length is out of bounds");
    if (position_ > size_ || length > size_ - position_) return truncated();
    out->resize(static_cast<std::size_t>(length));
    return read_bytes(out->data(), static_cast<std::size_t>(length));
  }

  bool truncated() { return fail("unexpected end of file while reading GGUF metadata"); }

  bool fail(const std::string &message) {
    error_ = message;
    return false;
  }

  const std::string &error() const { return error_; }
  std::uint64_t position() const { return position_; }

 private:
  const std::uint8_t *data_;
  std::uint64_t size_;
  std::uint64_t position_ = 0;
  std::string error_;
};

bool read_mem_scalar_integer(MemReader &reader, std::uint32_t type, std::int64_t *out) {
  std::uint64_t size = 0;
  if (!scalar_size(type, &size) || type == kFloat32 || type == kFloat64) {
    return reader.fail("internal: expected integer GGUF scalar");
  }
  unsigned char bytes[8] = {};
  if (!reader.read_bytes(bytes, static_cast<std::size_t>(size))) return false;
  std::uint64_t raw = 0;
  for (std::size_t i = 0; i < size; ++i) raw |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
  switch (type) {
    case kUint8: case kBool: *out = static_cast<std::int64_t>(raw); return true;
    case kInt8: *out = static_cast<std::int8_t>(raw); return true;
    case kUint16: *out = static_cast<std::int64_t>(raw); return true;
    case kInt16: *out = static_cast<std::int16_t>(raw); return true;
    case kUint32: *out = static_cast<std::int64_t>(raw); return true;
    case kInt32: *out = static_cast<std::int32_t>(raw); return true;
    case kUint64: *out = static_cast<std::int64_t>(raw); return true;
    case kInt64: *out = static_cast<std::int64_t>(raw); return true;
    default: return reader.fail("unsupported GGUF integer type");
  }
}

bool read_mem_value(MemReader &reader, std::uint32_t type, int depth, MetaValue *out);

bool read_mem_array(MemReader &reader, int depth, MetaValue *out) {
  if (depth > 8) return reader.fail("GGUF array nesting is too deep");
  std::uint32_t element_type = 0;
  std::uint64_t count = 0;
  if (!reader.read_u32(&element_type) || !reader.read_u64(&count)) return false;
  if (count > kMaxArrayElements) return reader.fail("GGUF array is too large");
  if (element_type == kString) {
    out->kind = MetaValue::Kind::Strings;
    out->strings.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
      std::string value;
      if (!reader.read_string(&value)) return false;
      out->strings.push_back(std::move(value));
    }
    return true;
  }
  if (element_type != kArray && element_type != kFloat32 && element_type != kFloat64) {
    std::uint64_t size = 0;
    if (!scalar_size(element_type, &size)) return reader.fail("unknown GGUF array element type");
    out->kind = MetaValue::Kind::Integers;
    out->integers.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
      std::int64_t value = 0;
      if (!read_mem_scalar_integer(reader, element_type, &value)) return false;
      out->integers.push_back(value);
    }
    return true;
  }
  for (std::uint64_t i = 0; i < count; ++i) {
    MetaValue ignored;
    if (!read_mem_value(reader, element_type, depth + 1, &ignored)) return false;
  }
  out->kind = MetaValue::Kind::Skipped;
  return true;
}

bool read_mem_value(MemReader &reader, std::uint32_t type, int depth, MetaValue *out) {
  switch (type) {
    case kString:
      out->kind = MetaValue::Kind::String;
      return reader.read_string(&out->string);
    case kBool: {
      unsigned char byte = 0;
      if (!reader.read_bytes(&byte, 1)) return false;
      out->kind = MetaValue::Kind::Bool;
      out->boolean = byte != 0;
      return true;
    }
    case kFloat32:
    case kFloat64: {
      std::uint64_t size = type == kFloat32 ? 4 : 8;
      unsigned char bytes[8] = {};
      if (!reader.read_bytes(bytes, static_cast<std::size_t>(size))) return false;
      out->kind = MetaValue::Kind::Float;
      if (type == kFloat32) {
        float value = 0;
        std::memcpy(&value, bytes, 4);
        out->floating = value;
      } else {
        double value = 0;
        std::memcpy(&value, bytes, 8);
        out->floating = value;
      }
      return true;
    }
    case kArray:
      return read_mem_array(reader, depth, out);
    default: {
      std::int64_t value = 0;
      if (!read_mem_scalar_integer(reader, type, &value)) return false;
      out->kind = MetaValue::Kind::Integer;
      out->integer = value;
      return true;
    }
  }
}

std::string ggml_type_name(std::uint32_t type) {
  switch (type) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 9: return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 15: return "Q8_K";
    case 30: return "BF16";
    default: return "type_" + std::to_string(type);
  }
}

bool fixed_element_bytes(std::uint32_t type, std::uint64_t *bytes) {
  switch (type) {
    case 0: *bytes = 4; return true;
    case 1: *bytes = 2; return true;
    case 30: *bytes = 2; return true;
    default: return false;
  }
}

float fp16_bits_to_float(std::uint16_t bits) {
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

std::uint16_t q8_0_scale_bits(const std::uint8_t *block) {
  return static_cast<std::uint16_t>(block[0] | (static_cast<std::uint16_t>(block[1]) << 8));
}

}  // namespace

bool q8_0_decode_block(const std::uint8_t *block, float *out32, std::string *error) {
  if (block == nullptr || out32 == nullptr) {
    if (error != nullptr) *error = "internal: null Q8_0 block input/output";
    return false;
  }
  const std::uint16_t bits = q8_0_scale_bits(block);
  if ((bits & 0x7c00u) == 0x7c00u) {
    if (error != nullptr) {
      char message[96];
      std::snprintf(message, sizeof(message), "non-finite Q8_0 scale (raw fp16 0x%04x)",
                    static_cast<unsigned>(bits));
      *error = message;
    }
    return false;
  }
  const float scale = fp16_bits_to_float(bits);
  for (std::size_t i = 0; i < kQ8_0BlockElements; ++i) {
    const std::int8_t q = static_cast<std::int8_t>(block[2 + i]);
    out32[i] = scale * static_cast<float>(q);
  }
  if (error != nullptr) error->clear();
  return true;
}

bool q8_0_validate(const std::uint8_t *data, std::uint64_t payload_bytes, std::uint64_t elements,
                   std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (data == nullptr) return fail("internal: null Q8_0 payload");
  if (elements % kQ8_0BlockElements != 0) {
    return fail("Q8_0 element count " + std::to_string(elements) + " is not a multiple of 32");
  }
  const std::uint64_t blocks = elements / kQ8_0BlockElements;
  if (blocks > UINT64_MAX / kQ8_0BlockBytes) return fail("Q8_0 payload byte size overflows");
  const std::uint64_t expected = blocks * kQ8_0BlockBytes;
  if (payload_bytes < expected) {
    return fail("Q8_0 payload is truncated: expected " + std::to_string(expected) + " bytes for " +
                std::to_string(elements) + " elements, got " + std::to_string(payload_bytes));
  }
  for (std::uint64_t block = 0; block < blocks; ++block) {
    const std::uint16_t bits = q8_0_scale_bits(data + block * kQ8_0BlockBytes);
    if ((bits & 0x7c00u) == 0x7c00u) {
      char message[128];
      std::snprintf(message, sizeof(message), "non-finite Q8_0 scale at block %llu (raw fp16 0x%04x)",
                    static_cast<unsigned long long>(block), static_cast<unsigned>(bits));
      return fail(message);
    }
  }
  if (error != nullptr) error->clear();
  return true;
}

bool q8_0_dequantize(const std::uint8_t *data, std::uint64_t payload_bytes, std::uint64_t elements,
                     std::vector<float> *out, std::string *error) {
  if (out == nullptr) {
    if (error != nullptr) *error = "internal: null Q8_0 output";
    return false;
  }
  out->clear();
  if (!q8_0_validate(data, payload_bytes, elements, error)) return false;
  const std::uint64_t blocks = elements / kQ8_0BlockElements;
  out->resize(static_cast<std::size_t>(elements));
  for (std::uint64_t block = 0; block < blocks; ++block) {
    const std::uint8_t *source = data + block * kQ8_0BlockBytes;
    std::string block_error;
    if (!q8_0_decode_block(source, out->data() + block * kQ8_0BlockElements, &block_error)) {
      if (error != nullptr) {
        *error = "non-finite Q8_0 scale at block " + std::to_string(block) + ": " + block_error;
      }
      out->clear();
      return false;
    }
  }
  if (error != nullptr) error->clear();
  return true;
}

struct MappedModel::Impl {
  int fd = -1;
  const std::uint8_t *mapping = nullptr;
  std::uint64_t file_size = 0;
  std::uint64_t alignment = 32;
  std::uint64_t tensor_data_offset = 0;
  Metadata metadata;
  std::vector<TensorInfo> tensors;

  ~Impl() { reset(); }
  void reset() {
    if (mapping != nullptr && mapping != MAP_FAILED) ::munmap(const_cast<std::uint8_t *>(mapping), file_size);
    mapping = nullptr;
    if (fd >= 0) ::close(fd);
    fd = -1;
  }
};

MappedModel::MappedModel() : impl_(std::make_unique<Impl>()) {}
MappedModel::~MappedModel() = default;
MappedModel::MappedModel(MappedModel &&other) noexcept = default;
MappedModel &MappedModel::operator=(MappedModel &&other) noexcept = default;

const Metadata &MappedModel::metadata() const { return impl_->metadata; }
const std::vector<TensorInfo> &MappedModel::tensors() const { return impl_->tensors; }
std::uint64_t MappedModel::alignment() const { return impl_->alignment; }
std::uint64_t MappedModel::tensor_data_offset() const { return impl_->tensor_data_offset; }
std::uint64_t MappedModel::file_size() const { return impl_->file_size; }
bool MappedModel::valid() const { return impl_->mapping != nullptr; }

const TensorInfo *MappedModel::find_tensor(const std::string &name) const {
  for (const TensorInfo &info : impl_->tensors) {
    if (info.name == name) return &info;
  }
  return nullptr;
}

const std::uint8_t *MappedModel::tensor_bytes(const TensorInfo &info) const {
  if (impl_->mapping == nullptr || info.absolute_offset > impl_->file_size ||
      info.byte_size > impl_->file_size - info.absolute_offset) {
    return nullptr;
  }
  return impl_->mapping + info.absolute_offset;
}

bool read_model(const std::string &path, MappedModel *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("internal: GGUF model output is null");
  *out = MappedModel();
  const std::string prefix = "'" + path + "': ";
  struct stat info {};
  if (::stat(path.c_str(), &info) != 0) {
    return fail("cannot open model file '" + path + "': " + std::strerror(errno));
  }
  if (S_ISDIR(info.st_mode)) {
    return fail("cannot open model file '" + path + "': is a directory, expected a .gguf file");
  }
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail("cannot open model file '" + path + "': " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const std::string message = std::strerror(errno);
    ::close(fd);
    return fail("cannot stat model file '" + path + "': " + message);
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    return fail("cannot open model file '" + path + "': not a regular file");
  }
  if (st.st_size <= 0) {
    ::close(fd);
    return fail("'" + path + "' is not a GGUF file (file is too short)");
  }
  const std::uint64_t file_size = static_cast<std::uint64_t>(st.st_size);
  void *mapping = ::mmap(nullptr, static_cast<std::size_t>(file_size), PROT_READ, MAP_PRIVATE, fd, 0);
  if (mapping == MAP_FAILED) {
    const std::string message = std::strerror(errno);
    ::close(fd);
    return fail("cannot map model file '" + path + "' read-only: " + message);
  }
  ::close(fd);
  // The file descriptor can be closed after mmap; keep the mapping alive in the Impl.
  auto model = std::make_unique<MappedModel::Impl>();
  model->fd = -1;
  model->mapping = static_cast<const std::uint8_t *>(mapping);
  model->file_size = file_size;
  // The local unique_ptr unmaps automatically on every return; no early release so
  // diagnostics can still read tensor names from the parsed inventory.
  auto release = [&]() {};
  MemReader reader(model->mapping, file_size);
  unsigned char magic[4] = {};
  if (!reader.read_bytes(magic, 4)) {
    release();
    return fail("'" + path + "' is not a GGUF file (file is too short)");
  }
  if (std::memcmp(magic, "GGUF", 4) != 0) {
    release();
    return fail("'" + path + "' is not a GGUF file (bad magic)");
  }
  std::uint64_t tensor_count = 0;
  std::uint64_t kv_count = 0;
  if (!reader.read_u32(&model->metadata.version) || !reader.read_u64(&tensor_count) || !reader.read_u64(&kv_count)) {
    const std::string message = reader.error();
    release();
    return fail(prefix + message);
  }
  if (model->metadata.version != 2 && model->metadata.version != 3) {
    release();
    return fail(prefix + "unsupported GGUF version " + std::to_string(model->metadata.version) +
                " (expected 2 or 3)");
  }
  if (kv_count > kMaxMetadataKeys) {
    release();
    return fail(prefix + "GGUF metadata key count is too large");
  }
  if (tensor_count > (1ull << 20)) {
    release();
    return fail(prefix + "GGUF tensor count is too large");
  }
  model->metadata.tensor_count = tensor_count;
  for (std::uint64_t i = 0; i < kv_count; ++i) {
    std::string key;
    if (!reader.read_string(&key)) {
      const std::string message = reader.error();
      release();
      return fail(prefix + message);
    }
    std::uint32_t type = 0;
    if (!reader.read_u32(&type)) {
      const std::string message = reader.error();
      release();
      return fail(prefix + message);
    }
    MetaValue value;
    if (!read_mem_value(reader, type, 0, &value)) {
      const std::string message = reader.error();
      release();
      return fail(prefix + message);
    }
    model->metadata.values.emplace(std::move(key), std::move(value));
  }
  if (const auto alignment_it = model->metadata.values.find("general.alignment");
      alignment_it != model->metadata.values.end()) {
    if (alignment_it->second.kind != MetaValue::Kind::Integer ||
        alignment_it->second.integer <= 0 || alignment_it->second.integer > (1ll << 20) ||
        (alignment_it->second.integer & (alignment_it->second.integer - 1)) != 0) {
      release();
      return fail(prefix + "GGUF general.alignment must be a positive power of two (<= 1048576)");
    }
    model->alignment = static_cast<std::uint64_t>(alignment_it->second.integer);
  }
  model->tensors.reserve(static_cast<std::size_t>(tensor_count));
  std::unordered_map<std::string, std::size_t> seen;
  seen.reserve(static_cast<std::size_t>(tensor_count) * 2 + 1);
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    TensorInfo tensor;
    if (!reader.read_string(&tensor.name)) {
      const std::string message = reader.error();
      release();
      return fail(prefix + "tensor #" + std::to_string(i) + ": " + message);
    }
    std::uint32_t ndims = 0;
    if (!reader.read_u32(&ndims) || ndims == 0 || ndims > 8) {
      release();
      return fail(prefix + "GGUF tensor '" + tensor.name + "' has invalid rank (must be 1..8)");
    }
    tensor.dimensions.resize(ndims);
    std::uint64_t elements = 1;
    for (std::uint32_t d = 0; d < ndims; ++d) {
      if (!reader.read_u64(&tensor.dimensions[d])) {
        const std::string message = reader.error();
        release();
        return fail(prefix + "GGUF tensor '" + tensor.name + "': " + message);
      }
      if (tensor.dimensions[d] == 0 || elements > (UINT64_MAX / tensor.dimensions[d])) {
        release();
        return fail(prefix + "GGUF tensor '" + tensor.name + "' has an invalid/overflowing dimension");
      }
      elements *= tensor.dimensions[d];
    }
    if (!reader.read_u32(&tensor.ggml_type) || !reader.read_u64(&tensor.offset)) {
      const std::string message = reader.error();
      release();
      return fail(prefix + "GGUF tensor '" + tensor.name + "': " + message);
    }
    tensor.type_name = ggml_type_name(tensor.ggml_type);
    if (tensor.ggml_type == 8) {
      // Q8_0 blocks run along the contiguous ne[0] dimension; every row must
      // be a whole number of 32-element blocks.
      if (tensor.dimensions[0] % kQ8_0BlockElements != 0) {
        release();
        return fail(prefix + "GGUF tensor '" + tensor.name + "' has Q8_0 block alignment violation: ne[0]=" +
                    std::to_string(tensor.dimensions[0]) + " is not a multiple of 32");
      }
      std::uint64_t blocks = tensor.dimensions[0] / kQ8_0BlockElements;
      for (std::size_t d = 1; d < tensor.dimensions.size(); ++d) {
        if (blocks > UINT64_MAX / tensor.dimensions[d]) {
          release();
          return fail(prefix + "GGUF tensor '" + tensor.name + "' Q8_0 block count overflows");
        }
        blocks *= tensor.dimensions[d];
      }
      if (blocks > UINT64_MAX / kQ8_0BlockBytes) {
        release();
        return fail(prefix + "GGUF tensor '" + tensor.name + "' Q8_0 byte size overflows");
      }
      tensor.byte_size = blocks * kQ8_0BlockBytes;
    } else {
      std::uint64_t element_bytes = 0;
      if (!fixed_element_bytes(tensor.ggml_type, &element_bytes)) {
        release();
        return fail(prefix + "GGUF tensor '" + tensor.name + "' has unsupported ggml type " + tensor.type_name +
                    " (code " + std::to_string(tensor.ggml_type) +
                    "); GGUF import supports F32, F16, BF16 and Q8_0");
      }
      if (elements > UINT64_MAX / element_bytes) {
        release();
        return fail(prefix + "GGUF tensor '" + tensor.name + "' byte size overflows");
      }
      tensor.byte_size = elements * element_bytes;
    }
    if (!seen.emplace(tensor.name, i).second) {
      release();
      return fail(prefix + "duplicate GGUF tensor name '" + tensor.name + "'");
    }
    model->tensors.push_back(std::move(tensor));
  }
  const std::uint64_t info_end = reader.position();
  const std::uint64_t alignment = model->alignment;
  if (info_end > UINT64_MAX - (alignment - 1)) {
    release();
    return fail(prefix + "GGUF tensor data alignment overflows");
  }
  const std::uint64_t data_offset = (info_end + alignment - 1) / alignment * alignment;
  if (data_offset > file_size) {
    release();
    return fail(prefix + "GGUF tensor data section starts past end of file (offset " +
                std::to_string(data_offset) + ", file size " + std::to_string(file_size) + ")");
  }
  model->tensor_data_offset = data_offset;
  for (TensorInfo &tensor : model->tensors) {
    if (tensor.offset % alignment != 0) {
      release();
      return fail(prefix + "GGUF tensor '" + tensor.name + "' data offset " + std::to_string(tensor.offset) +
                  " is not aligned to " + std::to_string(alignment) + " bytes");
    }
    if (tensor.offset > file_size - data_offset) {
      release();
      return fail(prefix + "GGUF tensor '" + tensor.name + "' data offset " + std::to_string(tensor.offset) +
                  " is out of bounds for file size " + std::to_string(file_size));
    }
    tensor.absolute_offset = data_offset + tensor.offset;
    if (tensor.byte_size > file_size - tensor.absolute_offset) {
      release();
      return fail(prefix + "GGUF tensor '" + tensor.name + "' data range [" +
                  std::to_string(tensor.absolute_offset) + ", " +
                  std::to_string(tensor.absolute_offset + tensor.byte_size) +
                  ") exceeds file size " + std::to_string(file_size));
    }
    if (tensor.ggml_type == 8) {
      const std::uint64_t elements = (tensor.byte_size / kQ8_0BlockBytes) * kQ8_0BlockElements;
      std::string scale_error;
      if (!q8_0_validate(model->mapping + tensor.absolute_offset, tensor.byte_size, elements, &scale_error)) {
        release();
        return fail(prefix + "GGUF tensor '" + tensor.name + "' " + scale_error);
      }
    }
  }
  *out = MappedModel();
  out->impl_ = std::move(model);
  return true;
}

}  // namespace ghostane::gguf
