#include "gguf.h"

#include <sys/stat.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>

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

}  // namespace ghostane::gguf
