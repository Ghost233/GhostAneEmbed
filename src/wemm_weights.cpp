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
#include <set>
#include <stdexcept>

#include "json_dom.h"

namespace ghostane {

namespace {

bool is_regular_file(const std::string &path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool is_safe_relative_shard_name(const std::string &rel) {
  if (rel.empty()) return false;
  if (rel[0] == '/' || rel[0] == '\\') return false;
  if (rel.find('\\') != std::string::npos) return false;
  std::size_t start = 0;
  while (start <= rel.size()) {
    const std::size_t slash = rel.find('/', start);
    const std::size_t len = (slash == std::string::npos ? rel.size() : slash) - start;
    if (len == 0) return false;
    const std::string part = rel.substr(start, len);
    if (part == "." || part == "..") return false;
    if (slash == std::string::npos) break;
    start = slash + 1;
  }
  return true;
}

bool parse_weight_map(const std::string &index_path, const std::string &model_dir,
                      std::vector<std::string> *sorted_shards,
                      std::unordered_map<std::string, std::string> *tensor_to_shard,
                      std::string *error) {
  auto fail = [&](const std::string &msg) {
    if (error != nullptr) *error = msg;
    return false;
  };
  std::ifstream in(index_path, std::ios::binary);
  if (!in) return fail("cannot open safetensors index '" + index_path + "'");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Json root;
  try {
    root = Json::parse(text);
  } catch (const std::exception &e) {
    return fail("invalid safetensors index JSON '" + index_path + "': " + e.what());
  }
  if (!root.is_object()) return fail("safetensors index must be a JSON object: " + index_path);
  const Json *wmap = root.find("weight_map");
  if (wmap == nullptr || !wmap->is_object()) {
    return fail("safetensors index is missing object 'weight_map': " + index_path);
  }
  if (wmap->as_object().empty()) {
    return fail("safetensors index 'weight_map' is empty: " + index_path);
  }
  std::set<std::string> shard_set;
  for (const auto &entry : wmap->as_object()) {
    if (!entry.second.is_string()) {
      return fail("safetensors index weight_map entry '" + entry.first + "' must be a shard filename string");
    }
    const std::string &shard = entry.second.as_string();
    if (!is_safe_relative_shard_name(shard)) {
      return fail("safetensors index references unsafe shard path '" + shard + "' for tensor '" + entry.first + "'");
    }
    if (!is_regular_file(model_dir + "/" + shard)) {
      return fail("safetensors index references missing shard '" + shard + "' in '" + model_dir + "'");
    }
    shard_set.insert(shard);
    if (tensor_to_shard != nullptr) tensor_to_shard->emplace(entry.first, shard);
  }
  if (sorted_shards != nullptr) {
    sorted_shards->assign(shard_set.begin(), shard_set.end());
  }
  if (error != nullptr) error->clear();
  return true;
}

std::string parent_dir_of(const std::string &path) {
  const std::size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? std::string(".") : (slash == 0 ? std::string("/") : path.substr(0, slash));
}

bool ends_with_index_json(const std::string &path) {
  const std::string suffix = ".index.json";
  return path.size() >= suffix.size() && path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0;
}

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

bool resolve_safetensors_layout(const std::string &model_dir, SafetensorsLayout *out,
                                std::string *error) {
  auto fail = [&](const std::string &msg) {
    if (error != nullptr) *error = msg;
    return false;
  };
  const std::string single_path = model_dir + "/model.safetensors";
  if (is_regular_file(single_path)) {
    if (out != nullptr) {
      out->is_sharded = false;
      out->index_file.clear();
      out->shard_files = {"model.safetensors"};
    }
    if (error != nullptr) error->clear();
    return true;
  }
  const std::string index_path = model_dir + "/model.safetensors.index.json";
  if (is_regular_file(index_path)) {
    std::vector<std::string> shards;
    if (!parse_weight_map(index_path, model_dir, &shards, nullptr, error)) return false;
    if (out != nullptr) {
      out->is_sharded = true;
      out->index_file = "model.safetensors.index.json";
      out->shard_files = std::move(shards);
    }
    if (error != nullptr) error->clear();
    return true;
  }
  return fail("missing 'model.safetensors' or 'model.safetensors.index.json' in '" + model_dir + "'");
}

SafetensorsFile::~SafetensorsFile() { reset(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile &&other) noexcept
    : shards_(std::move(other.shards_)),
      tensors_(std::move(other.tensors_)),
      tensor_shards_(std::move(other.tensor_shards_)) {
  other.shards_.clear();
}

SafetensorsFile &SafetensorsFile::operator=(SafetensorsFile &&other) noexcept {
  if (this != &other) {
    reset();
    shards_ = std::move(other.shards_);
    tensors_ = std::move(other.tensors_);
    tensor_shards_ = std::move(other.tensor_shards_);
    other.shards_.clear();
  }
  return *this;
}

void SafetensorsFile::reset() {
  for (Shard &shard : shards_) {
    if (shard.mapping != nullptr && shard.mapping != MAP_FAILED) {
      ::munmap(const_cast<std::uint8_t *>(shard.mapping), shard.file_bytes);
    }
    shard.mapping = nullptr;
    if (shard.fd >= 0) ::close(shard.fd);
    shard.fd = -1;
    shard.file_bytes = 0;
    shard.data_start = 0;
  }
  shards_.clear();
  tensors_.clear();
  tensor_shards_.clear();
}

namespace {
void map_single_shard(const std::string &path,
                      std::vector<std::pair<std::string, SafetensorInfo>> *out_tensors,
                      int *out_fd, const std::uint8_t **out_mapping,
                      std::size_t *out_file_bytes, std::size_t *out_data_start) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("cannot open weights '" + path + "': " + std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const std::string message = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error("cannot stat weights '" + path + "': " + message);
  }
  const std::size_t file_bytes = static_cast<std::size_t>(st.st_size);
  if (file_bytes < 8) {
    ::close(fd);
    throw std::runtime_error("weights file is truncated: " + path);
  }
  void *mapped = ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  if (mapped == MAP_FAILED) {
    const std::string message = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error("cannot map weights '" + path + "': " + message);
  }
  const auto *bytes = static_cast<const std::uint8_t *>(mapped);
  std::uint64_t header_length = 0;
  std::memcpy(&header_length, bytes, sizeof(header_length));
  if (header_length > file_bytes - 8) {
    ::munmap(mapped, file_bytes);
    ::close(fd);
    throw std::runtime_error("invalid safetensors header length in " + path);
  }
  const std::size_t data_start = 8 + static_cast<std::size_t>(header_length);
  const std::string header_text(reinterpret_cast<const char *>(bytes + 8),
                                static_cast<std::size_t>(header_length));
  Json header;
  try {
    header = Json::parse(header_text);
  } catch (const std::exception &error) {
    ::munmap(mapped, file_bytes);
    ::close(fd);
    throw std::runtime_error("invalid safetensors header in '" + path + "': " + error.what());
  }
  try {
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
      if (data_start + info.offset + info.nbytes > file_bytes) {
        throw std::runtime_error("tensor '" + entry.first + "' exceeds weights file size");
      }
      out_tensors->emplace_back(entry.first, std::move(info));
    }
  } catch (...) {
    ::munmap(mapped, file_bytes);
    ::close(fd);
    throw;
  }
  *out_fd = fd;
  *out_mapping = bytes;
  *out_file_bytes = file_bytes;
  *out_data_start = data_start;
}
}  // namespace

SafetensorsFile SafetensorsFile::open_readonly(const std::string &path) {
  SafetensorsFile file;
  if (ends_with_index_json(path)) {
    const std::string model_dir = parent_dir_of(path);
    std::vector<std::string> shard_names;
    std::unordered_map<std::string, std::string> tensor_to_shard;
    std::string error;
    if (!parse_weight_map(path, model_dir, &shard_names, &tensor_to_shard, &error)) {
      throw std::runtime_error(error);
    }
    file.shards_.reserve(shard_names.size());
    std::unordered_map<std::string, std::size_t> shard_index_by_name;
    for (std::size_t si = 0; si < shard_names.size(); ++si) {
      shard_index_by_name.emplace(shard_names[si], si);
      Shard shard;
      std::vector<std::pair<std::string, SafetensorInfo>> parsed;
      map_single_shard(model_dir + "/" + shard_names[si], &parsed, &shard.fd, &shard.mapping,
                       &shard.file_bytes, &shard.data_start);
      file.shards_.push_back(shard);
      for (auto &kv : parsed) {
        if (file.tensors_.count(kv.first) != 0) {
          throw std::runtime_error("duplicate tensor '" + kv.first + "' across safetensors shards");
        }
        file.tensors_.emplace(kv.first, std::move(kv.second));
        file.tensor_shards_.emplace(kv.first, si);
      }
    }
    for (const auto &entry : tensor_to_shard) {
      const auto it = file.tensor_shards_.find(entry.first);
      if (it == file.tensor_shards_.end()) {
        throw std::runtime_error("weight_map tensor '" + entry.first + "' missing from shard '" +
                                 entry.second + "'");
      }
      if (shard_names[it->second] != entry.second) {
        throw std::runtime_error("weight_map tensor '" + entry.first + "' mapped to '" + entry.second +
                                 "' but found in '" + shard_names[it->second] + "'");
      }
    }
    return file;
  }
  Shard shard;
  std::vector<std::pair<std::string, SafetensorInfo>> parsed;
  map_single_shard(path, &parsed, &shard.fd, &shard.mapping, &shard.file_bytes, &shard.data_start);
  file.shards_.push_back(shard);
  for (auto &kv : parsed) {
    file.tensor_shards_.emplace(kv.first, 0);
    file.tensors_.emplace(std::move(kv.first), std::move(kv.second));
  }
  return file;
}

SafetensorsFile SafetensorsFile::open_model_dir_readonly(const std::string &model_dir) {
  SafetensorsLayout layout;
  std::string error;
  if (!resolve_safetensors_layout(model_dir, &layout, &error)) {
    throw std::runtime_error(error);
  }
  if (layout.is_sharded) return open_readonly(model_dir + "/" + layout.index_file);
  return open_readonly(model_dir + "/" + layout.shard_files.front());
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

const std::uint8_t *SafetensorsFile::data_ptr(const std::string &name,
                                                const SafetensorInfo &info) const {
  const auto it = tensor_shards_.find(name);
  if (it == tensor_shards_.end() || it->second >= shards_.size()) {
    throw std::runtime_error("internal safetensors shard mapping missing for '" + name + "'");
  }
  const Shard &shard = shards_[it->second];
  return shard.mapping + shard.data_start + info.offset;
}

std::vector<float> SafetensorsFile::to_float32(const std::string &name) const {
  const SafetensorInfo &t = info(name);
  std::size_t count = 1;
  for (const std::int64_t dim : t.shape) count *= static_cast<std::size_t>(dim);
  const std::uint8_t *src = data_ptr(name, t);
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
  const std::uint8_t *src = data_ptr(name, t);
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
  return RawTensorView{data_ptr(name, t), t.nbytes};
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

std::string wemm_safetensors_weights_sha256(
    const std::string &model_dir, const SafetensorsLayout &layout,
    std::vector<std::pair<std::string, std::string>> *per_file) {
  if (!layout.is_sharded) {
    const std::string rel = layout.shard_files.empty() ? std::string("model.safetensors") : layout.shard_files.front();
    const std::string digest = sha256_file(model_dir + "/" + rel);
    if (per_file != nullptr) *per_file = {{rel, digest}};
    return digest;
  }
  std::vector<std::string> files;
  files.push_back(layout.index_file);
  for (const std::string &s : layout.shard_files) files.push_back(s);
  std::sort(files.begin(), files.end());
  files.erase(std::unique(files.begin(), files.end()), files.end());
  std::vector<std::pair<std::string, std::string>> hashed;
  hashed.reserve(files.size());
  std::string preimage = "safetensors-sharded-v1\n";
  for (const std::string &rel : files) {
    const std::string digest = sha256_file(model_dir + "/" + rel);
    hashed.emplace_back(rel, digest);
    preimage += rel + "=" + digest + "\n";
  }
  if (per_file != nullptr) *per_file = std::move(hashed);
  return sha256_bytes(preimage);
}

}  // namespace ghostane
