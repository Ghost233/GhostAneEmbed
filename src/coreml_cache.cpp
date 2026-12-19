#include "coreml_cache.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "wemm_weights.h"

namespace ghostane {
namespace {

namespace fs = std::filesystem;

std::string trim_trailing_slashes(std::string value) {
  while (value.size() > 1 && value.back() == '/') value.pop_back();
  return value;
}

std::string join_path(const std::string &base, const std::string &child) {
  const std::string trimmed = trim_trailing_slashes(base);
  if (trimmed.empty()) return child;
  if (trimmed == "/") return "/" + child;
  return trimmed + "/" + child;
}

std::string current_utc_timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm parts{};
  gmtime_r(&now, &parts);
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &parts);
  return buffer;
}

bool is_sha256_hex(const std::string &value) {
  if (value.size() != 64) return false;
  for (const char c : value) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool is_safe_relative_path(const std::string &path) {
  if (path.empty() || path.front() == '/' || path.find('\\') != std::string::npos) return false;
  std::size_t start = 0;
  while (start <= path.size()) {
    const std::size_t slash = path.find('/', start);
    const std::string segment = path.substr(start, slash == std::string::npos ? std::string::npos : slash - start);
    if (segment.empty() || segment == "." || segment == "..") return false;
    if (slash == std::string::npos) break;
    start = slash + 1;
  }
  return true;
}

bool read_text_file(const std::string &path, std::string *out, std::string *error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error != nullptr) *error = std::strerror(errno);
    return false;
  }
  out->assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  if (in.bad()) {
    if (error != nullptr) *error = "read failed";
    return false;
  }
  return true;
}

bool write_text_atomic(const std::string &path, const std::string &content, std::string *error) {
  std::error_code ec;
  const fs::path target(path);
  const fs::path parent = target.parent_path();
  if (!parent.empty()) {
    fs::create_directories(parent, ec);
    if (ec) {
      if (error != nullptr) *error = "cannot create directory '" + parent.string() + "': " + ec.message();
      return false;
    }
  }
  static std::atomic<unsigned long long> sequence{0};
  const fs::path temp_path =
      (parent.empty() ? fs::path(".") : parent) /
      fs::path("." + target.filename().string() + ".tmp-" + std::to_string(static_cast<long long>(::getpid())) +
               "-" + std::to_string(++sequence));
  const std::string temp = temp_path.string();
  const int fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
  if (fd < 0) {
    if (error != nullptr) *error = "cannot create temporary file '" + temp + "': " + std::strerror(errno);
    return false;
  }
  auto abort_write = [&](const std::string &message) {
    ::close(fd);
    ::unlink(temp.c_str());
    if (error != nullptr) *error = message;
    return false;
  };
  std::size_t written = 0;
  while (written < content.size()) {
    const ssize_t count = ::write(fd, content.data() + written, content.size() - written);
    if (count < 0) {
      if (errno == EINTR) continue;
      return abort_write("cannot write temporary file '" + temp + "': " + std::strerror(errno));
    }
    if (count == 0) return abort_write("cannot write temporary file '" + temp + "': short write");
    written += static_cast<std::size_t>(count);
  }
  if (::fsync(fd) != 0) {
    const std::string detail = std::strerror(errno);
    return abort_write("cannot fsync temporary file '" + temp + "': " + detail);
  }
  if (::close(fd) != 0) {
    const std::string detail = std::strerror(errno);
    ::unlink(temp.c_str());
    if (error != nullptr) *error = "cannot close temporary file '" + temp + "': " + detail;
    return false;
  }
  if (::rename(temp.c_str(), path.c_str()) != 0) {
    const std::string detail = std::strerror(errno);
    ::unlink(temp.c_str());
    if (error != nullptr) *error = "cannot rename '" + temp + "' to '" + path + "': " + detail;
    return false;
  }
  return true;
}

bool collect_regular_files(const std::string &root_dir, const std::string &context,
                           std::vector<std::pair<std::string, std::string>> *files, std::string *error) {
  std::error_code ec;
  const fs::path root = fs::absolute(fs::path(root_dir), ec).lexically_normal();
  if (ec || !fs::is_directory(root, ec)) {
    if (error != nullptr) {
      *error = "cannot scan " + context + " '" + root_dir + "': " +
               (ec ? ec.message() : std::string("not a directory"));
    }
    return false;
  }
  std::vector<std::pair<std::string, std::string>> found;
  fs::recursive_directory_iterator iterator(root, fs::directory_options::none, ec);
  const fs::recursive_directory_iterator end;
  if (ec) {
    if (error != nullptr) *error = "cannot scan " + context + " '" + root_dir + "': " + ec.message();
    return false;
  }
  for (; iterator != end; iterator.increment(ec)) {
    if (ec) {
      if (error != nullptr) *error = "cannot scan " + context + " '" + root_dir + "': " + ec.message();
      return false;
    }
    std::error_code status_ec;
    const fs::file_status status = iterator->symlink_status(status_ec);
    if (status_ec) {
      if (error != nullptr) *error = "cannot stat '" + iterator->path().string() + "': " + status_ec.message();
      return false;
    }
    if (!fs::is_regular_file(status)) continue;
    const fs::path relative = iterator->path().lexically_relative(root);
    found.emplace_back(relative.generic_string(), iterator->path().string());
  }
  if (ec) {
    if (error != nullptr) *error = "cannot scan " + context + " '" + root_dir + "': " + ec.message();
    return false;
  }
  std::sort(found.begin(), found.end(), [](const auto &left, const auto &right) { return left.first < right.first; });
  *files = std::move(found);
  return true;
}

std::string aggregate_source_fingerprint(const std::vector<CoreMlFileDigest> &files) {
  std::string material = "ghostane-embed-coreml-source-fingerprint/1\n";
  for (const CoreMlFileDigest &file : files) {
    material += file.path;
    material.push_back('\0');
    material += std::to_string(file.bytes);
    material.push_back('\0');
    material += file.sha256;
    material.push_back('\n');
  }
  return sha256_bytes(material);
}

Json config_to_json(const CoreMlCacheConfig &config) {
  Json object = Json::object();
  object.set("model_name", Json(config.model_name));
  object.set("function_name", Json(config.function_name));
  object.set("bucket_tokens", Json(static_cast<long long>(config.bucket_tokens)));
  object.set("compute_units", Json(config.compute_units));
  object.set("profile", Json(config.profile));
  object.set("requested_quant", Json(config.requested_quant));
  if (!config.source_dtype.empty()) object.set("source_dtype", Json(config.source_dtype));
  if (!config.converter_version.empty()) object.set("converter_version", Json(config.converter_version));
  object.set("os_version", Json(config.os_version));
  return object;
}

Json files_to_json(const std::vector<CoreMlFileDigest> &files) {
  Json array = Json::array();
  for (const CoreMlFileDigest &file : files) {
    Json item = Json::object();
    item.set("path", Json(file.path));
    item.set("bytes", Json(static_cast<long long>(file.bytes)));
    item.set("sha256", Json(file.sha256));
    array.push(std::move(item));
  }
  return array;
}

const Json *member(const Json &object, const char *key, const std::string &context, std::string *error) {
  if (!object.is_object()) {
    if (error != nullptr) *error = context + " must be a JSON object";
    return nullptr;
  }
  const Json *value = object.find(key);
  if (value == nullptr) {
    if (error != nullptr) *error = context + " is missing field '" + key + "'";
    return nullptr;
  }
  return value;
}

bool read_string_field(const Json &object, const char *key, const std::string &context, std::string *out,
                       std::string *error) {
  const Json *value = member(object, key, context, error);
  if (value == nullptr) return false;
  if (!value->is_string()) {
    if (error != nullptr) *error = context + "." + key + " must be a string";
    return false;
  }
  *out = value->as_string();
  return true;
}

bool json_to_u64(const Json &value, std::uint64_t *out) {
  if (!value.is_number()) return false;
  try {
    const long long parsed = value.as_int64();
    if (parsed < 0) return false;
    *out = static_cast<std::uint64_t>(parsed);
    return true;
  } catch (const JsonError &) {
    return false;
  }
}

bool read_u64_field(const Json &object, const char *key, const std::string &context, std::uint64_t *out,
                    std::string *error) {
  const Json *value = member(object, key, context, error);
  if (value == nullptr) return false;
  if (!json_to_u64(*value, out)) {
    if (error != nullptr) *error = context + "." + key + " must be a non-negative integer";
    return false;
  }
  return true;
}

bool read_files_field(const Json &object, const char *key, const std::string &context,
                      std::vector<CoreMlFileDigest> *out, std::string *error) {
  const Json *array = member(object, key, context, error);
  if (array == nullptr) return false;
  if (!array->is_array()) {
    if (error != nullptr) *error = context + "." + key + " must be an array";
    return false;
  }
  std::vector<CoreMlFileDigest> files;
  for (const Json &item : array->as_array()) {
    const std::string item_context = context + "." + key + " item";
    if (!item.is_object()) {
      if (error != nullptr) *error = item_context + " must be an object";
      return false;
    }
    CoreMlFileDigest file;
    if (!read_string_field(item, "path", item_context, &file.path, error) ||
        !read_u64_field(item, "bytes", item_context, &file.bytes, error) ||
        !read_string_field(item, "sha256", item_context, &file.sha256, error)) {
      return false;
    }
    if (!is_safe_relative_path(file.path)) {
      if (error != nullptr) *error = item_context + ".path must be a relative path without '.' or '..' segments";
      return false;
    }
    if (!is_sha256_hex(file.sha256)) {
      if (error != nullptr) *error = item_context + ".sha256 must be a lowercase SHA-256 hex digest";
      return false;
    }
    files.push_back(std::move(file));
  }
  *out = std::move(files);
  return true;
}

}  // namespace

CacheDirResolution resolve_cache_directory(const CacheDirInputs &inputs) {
  if (!inputs.cli_cache_dir.empty()) {
    return {trim_trailing_slashes(inputs.cli_cache_dir), "cli:--cache-dir"};
  }
  if (!inputs.env_cache_dir.empty()) {
    return {trim_trailing_slashes(inputs.env_cache_dir), "env:GHOST_ANE_EMBED_CACHE_DIR"};
  }
  if (!inputs.home.empty()) {
    return {join_path(inputs.home, "Library/Caches/GhostAneEmbed"),
            "default:$HOME/Library/Caches/GhostAneEmbed"};
  }
  if (!inputs.passwd_home.empty()) {
    return {join_path(inputs.passwd_home, "Library/Caches/GhostAneEmbed"), "default:passwd"};
  }
  return {"/tmp/GhostAneEmbed", "default:/tmp/GhostAneEmbed"};
}

namespace {

bool fingerprint_required_source_files(const std::string &model_dir, const char *description,
                                       const std::vector<std::string> &required_source_files,
                                       CoreMlSourceFingerprint *out, std::string *error) {
  std::vector<std::pair<std::string, std::string>> paths;
  if (!collect_regular_files(model_dir, description, &paths, error)) return false;
  for (const std::string &required : required_source_files) {
    const bool present =
        std::any_of(paths.begin(), paths.end(), [&](const auto &entry) { return entry.first == required; });
    if (!present) {
      if (error != nullptr) {
        *error = std::string(description) + " '" + model_dir + "' is missing required file '" + required + "'";
      }
      return false;
    }
  }
  std::vector<CoreMlFileDigest> files;
  files.reserve(paths.size());
  for (const auto &[relative, absolute] : paths) {
    std::error_code ec;
    const std::uint64_t bytes = static_cast<std::uint64_t>(fs::file_size(absolute, ec));
    if (ec) {
      if (error != nullptr) *error = "cannot stat source file '" + absolute + "': " + ec.message();
      return false;
    }
    std::string sha256;
    try {
      sha256 = sha256_file(absolute);
    } catch (const std::exception &exception) {
      if (error != nullptr) *error = std::string("cannot hash source file '") + absolute + "': " + exception.what();
      return false;
    }
    files.push_back(CoreMlFileDigest{relative, bytes, sha256});
  }
  CoreMlSourceFingerprint fingerprint;
  fingerprint.sha256 = aggregate_source_fingerprint(files);
  fingerprint.files = std::move(files);
  *out = std::move(fingerprint);
  return true;
}

}  // namespace

bool compute_coreml_source_fingerprint(const std::string &model_dir, CoreMlSourceFingerprint *out,
                                       std::string *error) {
  static const std::vector<std::string> required_source_files = {
      "EmbeddingGemma2Text.mlpackage/Manifest.json",
      "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
      "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
      "embeddings.bf16", "tokenizer.json"};
  return fingerprint_required_source_files(model_dir, "Core ML source directory", required_source_files, out,
                                          error);
}

bool compute_gemma_raw_source_fingerprint(const std::string &model_dir, CoreMlSourceFingerprint *out,
                                          std::string *error) {
  static const std::vector<std::string> required_source_files = {"config.json", "model.safetensors",
                                                                   "tokenizer.json"};
  return fingerprint_required_source_files(model_dir, "raw safetensors source directory", required_source_files,
                                          out, error);
}

bool compute_gemma_mlx_source_fingerprint(const std::string &model_dir, CoreMlSourceFingerprint *out,
                                          std::string *error) {
  static const std::vector<std::string> required_source_files = {"config.json", "model.safetensors",
                                                                   "tokenizer.json"};
  return fingerprint_required_source_files(model_dir, "MLX affine source directory", required_source_files, out,
                                          error);
}

bool compute_gemma_gguf_source_fingerprint(const std::string &gguf_path, CoreMlSourceFingerprint *out,
                                           std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  std::error_code ec;
  const fs::path path(gguf_path);
  if (!fs::is_regular_file(path, ec)) {
    return fail("GGUF source '" + gguf_path + "' is not a regular file");
  }
  const std::uint64_t bytes = static_cast<std::uint64_t>(fs::file_size(path, ec));
  if (ec) return fail("cannot stat GGUF source '" + gguf_path + "': " + ec.message());
  std::string sha256;
  try {
    sha256 = sha256_file(gguf_path);
  } catch (const std::exception &exception) {
    return fail("cannot hash GGUF source '" + gguf_path + "': " + exception.what());
  }
  CoreMlSourceFingerprint fingerprint;
  fingerprint.files.push_back(CoreMlFileDigest{path.filename().generic_string(), bytes, sha256});
  fingerprint.sha256 = aggregate_source_fingerprint(fingerprint.files);
  if (out != nullptr) *out = std::move(fingerprint);
  if (error != nullptr) error->clear();
  return true;
}

std::string compute_coreml_cache_key(const CoreMlSourceFingerprint &source, const CoreMlCacheConfig &config) {
  Json document = Json::object();
  document.set("format", Json("ghostane-embed-coreml-cache-key/1"));
  document.set("source_fingerprint", Json(source.sha256));
  document.set("config", config_to_json(config));
  return sha256_bytes(document.dump(-1));
}

CoreMlCachePaths coreml_cache_paths(const std::string &cache_dir, const std::string &cache_key) {
  CoreMlCachePaths paths;
  paths.cache_dir = cache_dir;
  paths.root_dir = join_path(cache_dir, kCoreMlCacheRootName);
  paths.entry_dir = join_path(paths.root_dir, cache_key);
  paths.manifest_path = join_path(paths.entry_dir, kCoreMlManifestName);
  paths.artifact_dir = join_path(paths.entry_dir, kCoreMlArtifactDirName);
  return paths;
}

Json coreml_manifest_to_json(const CoreMlCacheManifest &manifest) {
  Json document = Json::object();
  document.set("format", Json(manifest.format));
  document.set("cache_key", Json(manifest.cache_key));
  document.set("created_at", Json(manifest.created_at));
  Json source = Json::object();
  source.set("sha256", Json(manifest.source.sha256));
  source.set("files", files_to_json(manifest.source.files));
  document.set("source", std::move(source));
  document.set("config", config_to_json(manifest.config));
  Json artifact = Json::object();
  artifact.set("directory", Json(manifest.artifact_directory));
  artifact.set("file_count", Json(static_cast<long long>(manifest.artifact_files.size())));
  artifact.set("bytes", Json(static_cast<long long>(manifest.artifact_bytes)));
  artifact.set("files", files_to_json(manifest.artifact_files));
  document.set("artifact", std::move(artifact));
  if (!manifest.generated_files.empty()) {
    document.set("generated_files", files_to_json(manifest.generated_files));
  }
  return document;
}

bool coreml_manifest_from_json(const Json &document, CoreMlCacheManifest *out, std::string *error) {
  const std::string context = "manifest";
  if (!document.is_object()) {
    if (error != nullptr) *error = "manifest must be a JSON object";
    return false;
  }
  CoreMlCacheManifest manifest;
  if (!read_string_field(document, "format", context, &manifest.format, error) ||
      !read_string_field(document, "cache_key", context, &manifest.cache_key, error) ||
      !read_string_field(document, "created_at", context, &manifest.created_at, error)) {
    return false;
  }
  const Json *source = member(document, "source", context, error);
  if (source == nullptr) return false;
  if (!source->is_object()) {
    if (error != nullptr) *error = "manifest.source must be a JSON object";
    return false;
  }
  if (!read_string_field(*source, "sha256", "manifest.source", &manifest.source.sha256, error) ||
      !read_files_field(*source, "files", "manifest.source", &manifest.source.files, error)) {
    return false;
  }
  if (!is_sha256_hex(manifest.source.sha256)) {
    if (error != nullptr) *error = "manifest.source.sha256 must be a lowercase SHA-256 hex digest";
    return false;
  }
  const Json *config = member(document, "config", context, error);
  if (config == nullptr) return false;
  if (!config->is_object()) {
    if (error != nullptr) *error = "manifest.config must be a JSON object";
    return false;
  }
  std::uint64_t bucket_tokens = 0;
  if (!read_string_field(*config, "model_name", "manifest.config", &manifest.config.model_name, error) ||
      !read_string_field(*config, "function_name", "manifest.config", &manifest.config.function_name, error) ||
      !read_u64_field(*config, "bucket_tokens", "manifest.config", &bucket_tokens, error) ||
      !read_string_field(*config, "compute_units", "manifest.config", &manifest.config.compute_units, error) ||
      !read_string_field(*config, "profile", "manifest.config", &manifest.config.profile, error) ||
      !read_string_field(*config, "requested_quant", "manifest.config", &manifest.config.requested_quant,
                         error) ||
      !read_string_field(*config, "os_version", "manifest.config", &manifest.config.os_version, error)) {
    return false;
  }
  if (const Json *source_dtype = config->find("source_dtype"); source_dtype != nullptr) {
    if (!source_dtype->is_string()) {
      if (error != nullptr) *error = "manifest.config.source_dtype must be a string";
      return false;
    }
    manifest.config.source_dtype = source_dtype->as_string();
  }
  if (const Json *converter_version = config->find("converter_version"); converter_version != nullptr) {
    if (!converter_version->is_string()) {
      if (error != nullptr) *error = "manifest.config.converter_version must be a string";
      return false;
    }
    manifest.config.converter_version = converter_version->as_string();
  }
  if (bucket_tokens == 0 || bucket_tokens > static_cast<std::uint64_t>(SIZE_MAX)) {
    if (error != nullptr) *error = "manifest.config.bucket_tokens is out of range";
    return false;
  }
  manifest.config.bucket_tokens = static_cast<std::size_t>(bucket_tokens);
  const Json *artifact = member(document, "artifact", context, error);
  if (artifact == nullptr) return false;
  if (!artifact->is_object()) {
    if (error != nullptr) *error = "manifest.artifact must be a JSON object";
    return false;
  }
  std::uint64_t file_count = 0;
  if (!read_string_field(*artifact, "directory", "manifest.artifact", &manifest.artifact_directory, error) ||
      !read_u64_field(*artifact, "file_count", "manifest.artifact", &file_count, error) ||
      !read_u64_field(*artifact, "bytes", "manifest.artifact", &manifest.artifact_bytes, error) ||
      !read_files_field(*artifact, "files", "manifest.artifact", &manifest.artifact_files, error)) {
    return false;
  }
  if (file_count != manifest.artifact_files.size()) {
    if (error != nullptr) *error = "manifest.artifact.file_count does not match its files array";
    return false;
  }
  if (document.find("generated_files") != nullptr) {
    manifest.generated_files.clear();
    if (!read_files_field(document, "generated_files", context, &manifest.generated_files, error)) return false;
  }
  *out = std::move(manifest);
  return true;
}

bool scan_coreml_artifact(const std::string &artifact_dir, std::vector<CoreMlFileDigest> *files,
                          std::uint64_t *total_bytes, std::string *error) {
  std::vector<std::pair<std::string, std::string>> paths;
  if (!collect_regular_files(artifact_dir, "compiled artifact directory", &paths, error)) return false;
  if (paths.empty()) {
    if (error != nullptr) *error = "compiled artifact directory '" + artifact_dir + "' contains no regular files";
    return false;
  }
  std::vector<CoreMlFileDigest> inventory;
  inventory.reserve(paths.size());
  std::uint64_t total = 0;
  for (const auto &[relative, absolute] : paths) {
    std::error_code ec;
    const std::uint64_t bytes = static_cast<std::uint64_t>(fs::file_size(absolute, ec));
    if (ec) {
      if (error != nullptr) *error = "cannot stat artifact file '" + absolute + "': " + ec.message();
      return false;
    }
    std::string sha256;
    try {
      sha256 = sha256_file(absolute);
    } catch (const std::exception &exception) {
      if (error != nullptr) *error = std::string("cannot hash artifact file '") + absolute + "': " + exception.what();
      return false;
    }
    inventory.push_back(CoreMlFileDigest{relative, bytes, sha256});
    total += bytes;
  }
  if (files != nullptr) *files = std::move(inventory);
  if (total_bytes != nullptr) *total_bytes = total;
  return true;
}

bool build_coreml_cache_manifest(const CoreMlSourceFingerprint &source, const CoreMlCacheConfig &config,
                                 const std::string &artifact_dir, CoreMlCacheManifest *out,
                                 std::string *error) {
  return build_coreml_cache_manifest(source, config, artifact_dir, kCoreMlArtifactDirName, out, error);
}

bool build_coreml_cache_manifest(const CoreMlSourceFingerprint &source, const CoreMlCacheConfig &config,
                                 const std::string &artifact_dir, const std::string &artifact_directory,
                                 CoreMlCacheManifest *out, std::string *error) {
  std::vector<CoreMlFileDigest> files;
  std::uint64_t total = 0;
  if (!scan_coreml_artifact(artifact_dir, &files, &total, error)) return false;
  CoreMlCacheManifest manifest;
  manifest.format = kCoreMlCacheFormat;
  manifest.cache_key = compute_coreml_cache_key(source, config);
  manifest.created_at = current_utc_timestamp();
  manifest.source = source;
  manifest.config = config;
  manifest.artifact_directory = artifact_directory;
  manifest.artifact_files = std::move(files);
  manifest.artifact_bytes = total;
  *out = std::move(manifest);
  return true;
}

CoreMlCacheValidation validate_coreml_cache_entry(const CoreMlCachePaths &paths,
                                                  const CoreMlSourceFingerprint &source,
                                                  const CoreMlCacheConfig &config, std::string *reason) {
  auto invalid = [&](const std::string &message) {
    if (reason != nullptr) *reason = message;
    return CoreMlCacheValidation::kInvalid;
  };
  std::error_code ec;
  if (!fs::is_directory(paths.entry_dir, ec)) {
    if (reason != nullptr) *reason = "cache manifest missing: no cache entry at '" + paths.entry_dir + "'";
    return CoreMlCacheValidation::kMiss;
  }
  if (!fs::exists(paths.manifest_path, ec)) {
    if (reason != nullptr) *reason = "cache manifest missing: '" + paths.manifest_path + "'";
    return CoreMlCacheValidation::kMiss;
  }
  if (!fs::is_regular_file(paths.manifest_path, ec)) {
    return invalid("cache manifest is not a regular file: '" + paths.manifest_path + "'");
  }
  std::string text;
  std::string read_error;
  if (!read_text_file(paths.manifest_path, &text, &read_error)) {
    return invalid("cannot read cache manifest '" + paths.manifest_path + "': " + read_error);
  }
  Json document;
  try {
    document = Json::parse(text);
  } catch (const JsonError &exception) {
    return invalid("cache manifest '" + paths.manifest_path + "' is not valid JSON: " + exception.what());
  }
  CoreMlCacheManifest manifest;
  std::string parse_error;
  if (!coreml_manifest_from_json(document, &manifest, &parse_error)) {
    return invalid("cache manifest is invalid: " + parse_error);
  }
  if (manifest.format != kCoreMlCacheFormat) {
    return invalid("manifest format mismatch: found '" + manifest.format + "', expected '" +
                   std::string(kCoreMlCacheFormat) + "'");
  }
  const std::string expected_key = compute_coreml_cache_key(source, config);
  if (manifest.cache_key != expected_key) {
    return invalid("manifest cache_key mismatch: found '" + manifest.cache_key + "', expected '" +
                   expected_key + "'");
  }
  if (manifest.source.sha256 != source.sha256) {
    return invalid("manifest source fingerprint mismatch: found '" + manifest.source.sha256 + "', expected '" +
                   source.sha256 + "'");
  }
  if (manifest.source.files != source.files) {
    return invalid("manifest source file inventory mismatch: cached metadata does not match the read-only source");
  }
  auto config_mismatch = [&](const char *field, const std::string &found, const std::string &expected) {
    return invalid(std::string("manifest config mismatch for ") + field + ": found '" + found + "', expected '" +
                   expected + "'");
  };
  if (manifest.config.model_name != config.model_name) {
    return config_mismatch("model_name", manifest.config.model_name, config.model_name);
  }
  if (manifest.config.function_name != config.function_name) {
    return config_mismatch("function_name", manifest.config.function_name, config.function_name);
  }
  if (manifest.config.bucket_tokens != config.bucket_tokens) {
    return config_mismatch("bucket_tokens", std::to_string(manifest.config.bucket_tokens),
                           std::to_string(config.bucket_tokens));
  }
  if (manifest.config.compute_units != config.compute_units) {
    return config_mismatch("compute_units", manifest.config.compute_units, config.compute_units);
  }
  if (manifest.config.profile != config.profile) {
    return config_mismatch("profile", manifest.config.profile, config.profile);
  }
  if (manifest.config.requested_quant != config.requested_quant) {
    return config_mismatch("requested_quant", manifest.config.requested_quant, config.requested_quant);
  }
  if (manifest.config.source_dtype != config.source_dtype) {
    return config_mismatch("source_dtype", manifest.config.source_dtype, config.source_dtype);
  }
  if (manifest.config.converter_version != config.converter_version) {
    return config_mismatch("converter_version", manifest.config.converter_version, config.converter_version);
  }
  if (manifest.config.os_version != config.os_version) {
    return config_mismatch("os_version", manifest.config.os_version, config.os_version);
  }
  const std::string expected_artifact_directory = fs::path(paths.artifact_dir).filename().string();
  if (manifest.artifact_directory != expected_artifact_directory) {
    return invalid("manifest artifact directory mismatch: found '" + manifest.artifact_directory + "', expected '" +
                   expected_artifact_directory + "'");
  }
  if (manifest.artifact_files.empty()) {
    return invalid("manifest artifact inventory is empty");
  }
  std::uint64_t recorded_total = 0;
  for (const CoreMlFileDigest &file : manifest.artifact_files) recorded_total += file.bytes;
  if (recorded_total != manifest.artifact_bytes) {
    return invalid("manifest artifact byte total does not match its file inventory");
  }
  if (!fs::is_directory(paths.artifact_dir, ec)) {
    return invalid("cached compiled artifact directory is missing: '" + paths.artifact_dir + "'");
  }
  for (const CoreMlFileDigest &file : manifest.artifact_files) {
    const fs::path full = fs::path(paths.artifact_dir) / fs::path(file.path);
    std::error_code status_ec;
    const fs::file_status status = fs::symlink_status(full, status_ec);
    if (status_ec || !fs::is_regular_file(status)) {
      return invalid("manifest artifact file is missing or not a regular file: '" + file.path + "'");
    }
    const std::uint64_t actual_bytes = static_cast<std::uint64_t>(fs::file_size(full, status_ec));
    if (status_ec) {
      return invalid("cannot stat cached artifact file '" + file.path + "': " + status_ec.message());
    }
    if (actual_bytes != file.bytes) {
      return invalid("manifest artifact size mismatch for '" + file.path + "': found " +
                     std::to_string(actual_bytes) + " bytes, expected " + std::to_string(file.bytes) + " bytes");
    }
    std::string actual_sha256;
    try {
      actual_sha256 = sha256_file(full.string());
    } catch (const std::exception &exception) {
      return invalid("cannot hash cached artifact file '" + file.path + "': " + exception.what());
    }
    if (actual_sha256 != file.sha256) {
      return invalid("manifest artifact checksum mismatch for '" + file.path + "': found " + actual_sha256 +
                     ", expected " + file.sha256);
    }
  }
  for (const CoreMlFileDigest &file : manifest.generated_files) {
    const fs::path full = fs::path(paths.entry_dir) / fs::path(file.path);
    std::error_code status_ec;
    const fs::file_status status = fs::symlink_status(full, status_ec);
    if (status_ec || !fs::is_regular_file(status)) {
      return invalid("manifest generated asset is missing or not a regular file: '" + file.path + "'");
    }
    const std::uint64_t actual_bytes = static_cast<std::uint64_t>(fs::file_size(full, status_ec));
    if (status_ec) {
      return invalid("cannot stat generated asset '" + file.path + "': " + status_ec.message());
    }
    if (actual_bytes != file.bytes) {
      return invalid("manifest generated asset size mismatch for '" + file.path + "': found " +
                     std::to_string(actual_bytes) + " bytes, expected " + std::to_string(file.bytes) + " bytes");
    }
    std::string actual_sha256;
    try {
      actual_sha256 = sha256_file(full.string());
    } catch (const std::exception &exception) {
      return invalid("cannot hash generated asset '" + file.path + "': " + exception.what());
    }
    if (actual_sha256 != file.sha256) {
      return invalid("manifest generated asset checksum mismatch for '" + file.path + "': found " + actual_sha256 +
                     ", expected " + file.sha256);
    }
  }
  if (reason != nullptr) {
    *reason = "manifest and artifact checksums verified (" + std::to_string(manifest.artifact_files.size()) +
              " compiled files, " + std::to_string(manifest.generated_files.size()) + " generated assets)";
  }
  return CoreMlCacheValidation::kHit;
}

bool prepare_coreml_staging_path(const CoreMlCachePaths &paths, std::string *staging_artifact_path,
                                 std::string *error) {
  std::error_code ec;
  fs::create_directories(paths.entry_dir, ec);
  if (ec) {
    if (error != nullptr) {
      *error = "cannot create Core ML cache directory '" + paths.entry_dir + "' under cache root '" +
               paths.cache_dir + "': " + ec.message() +
               " (check --cache-dir / GHOST_ANE_EMBED_CACHE_DIR writability)";
    }
    return false;
  }
  if (!fs::is_directory(paths.entry_dir, ec)) {
    if (error != nullptr) {
      *error = "Core ML cache entry path '" + paths.entry_dir + "' is not a directory under cache root '" +
               paths.cache_dir + "'";
    }
    return false;
  }
  static std::atomic<unsigned long long> sequence{0};
  for (int attempt = 0; attempt < 100; ++attempt) {
    const std::string candidate = join_path(
        paths.entry_dir, ".staging-" + std::string(kCoreMlArtifactDirName) + "-" +
                         std::to_string(static_cast<long long>(::getpid())) + "-" + std::to_string(++sequence));
    std::error_code exists_ec;
    if (!fs::exists(candidate, exists_ec)) {
      if (staging_artifact_path != nullptr) *staging_artifact_path = candidate;
      return true;
    }
  }
  if (error != nullptr) *error = "cannot allocate a unique staging path below '" + paths.entry_dir + "'";
  return false;
}

void discard_coreml_staging(const std::string &staging_artifact_path) {
  if (staging_artifact_path.empty()) return;
  if (staging_artifact_path.find("/.staging-") == std::string::npos) return;
  std::error_code ec;
  fs::remove_all(staging_artifact_path, ec);
}

bool invalidate_coreml_cache_entry(const CoreMlCachePaths &paths, std::string *error) {
  std::error_code ec;
  std::string failures;
  // Remove the manifest first: without it the entry can never validate as a
  // hit even if artifact cleanup is interrupted or fails.
  ec.clear();
  if (fs::exists(paths.manifest_path, ec) || fs::is_symlink(paths.manifest_path, ec)) {
    ec.clear();
    fs::remove(paths.manifest_path, ec);
    if (ec) {
      failures += "cannot remove cache manifest '" + paths.manifest_path + "': " + ec.message() + "; ";
    }
  }
  ec.clear();
  if (fs::exists(paths.artifact_dir, ec) || fs::is_symlink(paths.artifact_dir, ec)) {
    ec.clear();
    fs::remove_all(paths.artifact_dir, ec);
    if (ec) {
      failures += "cannot remove cached artifact '" + paths.artifact_dir + "': " + ec.message() + "; ";
    }
  }
  if (!failures.empty()) {
    if (error != nullptr) *error = failures;
    return false;
  }
  return true;
}

bool write_coreml_manifest_atomic(const std::string &manifest_path, const CoreMlCacheManifest &manifest,
                                  std::string *error) {
  const std::string text = coreml_manifest_to_json(manifest).dump(2);
  std::string detail;
  if (!write_text_atomic(manifest_path, text, &detail)) {
    if (error != nullptr) *error = "cannot write Core ML cache manifest '" + manifest_path + "': " + detail;
    return false;
  }
  return true;
}

bool publish_coreml_cache_entry(const CoreMlCachePaths &paths, const std::string &staged_artifact_dir,
                                const CoreMlCacheManifest &manifest, std::string *error) {
  std::error_code ec;
  if (!fs::is_directory(staged_artifact_dir, ec)) {
    if (error != nullptr) *error = "staged compiled artifact is missing: '" + staged_artifact_dir + "'";
    return false;
  }
  fs::create_directories(paths.entry_dir, ec);
  if (ec) {
    if (error != nullptr) {
      *error = "cannot create Core ML cache directory '" + paths.entry_dir + "' under cache root '" +
               paths.cache_dir + "': " + ec.message();
    }
    return false;
  }
  static std::atomic<unsigned long long> sequence{0};
  const fs::path artifact(paths.artifact_dir);
  const fs::path staged(staged_artifact_dir);
  const std::string suffix = std::to_string(static_cast<long long>(::getpid())) + "-" + std::to_string(++sequence);
  const fs::path backup = fs::path(paths.entry_dir) / (".previous-" + std::string(kCoreMlArtifactDirName) + "-" + suffix);
  bool moved_old = false;
  const bool had_old = fs::exists(artifact, ec) || fs::is_symlink(artifact, ec);
  if (had_old) {
    ec.clear();
    fs::rename(artifact, backup, ec);
    if (ec) {
      if (error != nullptr) {
        *error = "cannot move existing cached artifact '" + artifact.string() + "' aside: " + ec.message();
      }
      return false;
    }
    moved_old = true;
  }
  ec.clear();
  fs::rename(staged, artifact, ec);
  if (ec) {
    const std::string detail = ec.message();
    if (moved_old) {
      std::error_code restore_ec;
      fs::rename(backup, artifact, restore_ec);
    }
    if (error != nullptr) {
      *error = "cannot publish compiled artifact to '" + artifact.string() + "': " + detail;
    }
    return false;
  }
  std::string manifest_error;
  if (!write_coreml_manifest_atomic(paths.manifest_path, manifest, &manifest_error)) {
    std::error_code rollback_ec;
    fs::remove_all(artifact, rollback_ec);
    if (moved_old) {
      rollback_ec.clear();
      fs::rename(backup, artifact, rollback_ec);
    }
    if (error != nullptr) *error = manifest_error;
    return false;
  }
  if (moved_old) {
    std::error_code cleanup_ec;
    fs::remove_all(backup, cleanup_ec);
  }
  return true;
}

}  // namespace ghostane
