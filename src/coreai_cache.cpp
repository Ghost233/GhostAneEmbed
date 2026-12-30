#include "coreai_cache.h"

#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <system_error>

#include "gemma_gguf_converter.h"
#include "signals.h"
#include "wemm_weights.h"

extern char **environ;

static_assert(sizeof(GhostaneCoreAiTensorSpec) == 48, "CoreAI tensor spec ABI mismatch");
static_assert(offsetof(GhostaneCoreAiTensorSpec, scalar_type) == 8, "scalar_type offset mismatch");
static_assert(offsetof(GhostaneCoreAiTensorSpec, rank) == 12, "rank offset mismatch");
static_assert(offsetof(GhostaneCoreAiTensorSpec, shape) == 16, "shape offset mismatch");
static_assert(sizeof(GhostaneCoreAiTensorInput) == 64, "CoreAI tensor input ABI mismatch");
static_assert(offsetof(GhostaneCoreAiTensorInput, rank) == 8, "input rank offset mismatch");
static_assert(offsetof(GhostaneCoreAiTensorInput, shape) == 16, "input shape offset mismatch");
static_assert(offsetof(GhostaneCoreAiTensorInput, f16_data) == 48, "f16_data offset mismatch");
static_assert(offsetof(GhostaneCoreAiTensorInput, element_count) == 56, "element_count offset mismatch");

#if !defined(GHOSTANE_HAS_COREAI)
extern "C" {
int32_t ghostane_coreai_is_supported(void) { return 0; }
int32_t ghostane_coreai_device_arch(char *out_buf, int32_t out_cap) {
  if (out_buf && out_cap > 0) out_buf[0] = '\0';
  return GHOSTANE_COREAI_UNSUPPORTED;
}
int32_t ghostane_coreai_probe_and_load(const char *, const char *, const GhostaneCoreAiTensorSpec *, int32_t,
                                       const GhostaneCoreAiTensorSpec *, void **, char *err_buf, int32_t err_cap) {
  if (err_buf && err_cap > 0) std::snprintf(err_buf, static_cast<std::size_t>(err_cap), "Core AI unavailable in this build");
  return GHOSTANE_COREAI_UNSUPPORTED;
}
int32_t ghostane_coreai_specialize_and_load(const char *, const char *, const GhostaneCoreAiTensorSpec *, int32_t,
                                            const GhostaneCoreAiTensorSpec *, void **, int64_t *, char *err_buf, int32_t err_cap) {
  if (err_buf && err_cap > 0) std::snprintf(err_buf, static_cast<std::size_t>(err_cap), "Core AI unavailable in this build");
  return GHOSTANE_COREAI_UNSUPPORTED;
}
int32_t ghostane_coreai_delete_entries(const char *, char *err_buf, int32_t err_cap) {
  if (err_buf && err_cap > 0) std::snprintf(err_buf, static_cast<std::size_t>(err_cap), "Core AI unavailable in this build");
  return GHOSTANE_COREAI_UNSUPPORTED;
}
int32_t ghostane_coreai_run_f16_to_f32(void *, const GhostaneCoreAiTensorInput *, int32_t, const char *, size_t,
                                       float *, size_t, char *err_buf, int32_t err_cap) {
  if (err_buf && err_cap > 0) std::snprintf(err_buf, static_cast<std::size_t>(err_cap), "Core AI unavailable in this build");
  return GHOSTANE_COREAI_UNSUPPORTED;
}
void ghostane_coreai_release(void *) {}
}  // extern "C"
#endif

namespace ghostane {
namespace {

namespace fs = std::filesystem;
constexpr std::size_t kHiddenSize = 512;
constexpr std::size_t kEmbeddingDim = 768;
constexpr std::uint64_t kEmbeddingTableBytes = 262144ULL * kHiddenSize * 2ULL;

bool is_hex64(const std::string &value) {
  if (value.size() != 64) return false;
  for (char ch : value) {
    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
  }
  return true;
}

std::string current_rfc3339_utc() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  ::gmtime_r(&now, &utc);
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
                utc.tm_hour, utc.tm_min, utc.tm_sec);
  return buffer;
}

std::string read_text_file(const std::string &path, std::string *error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error) *error = "cannot open '" + path + "'";
    return {};
  }
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

bool write_text_atomic(const std::string &path, const std::string &content, std::string *error) {
  static std::atomic<unsigned long long> seq{0};
  const fs::path target(path);
  const std::string tmp = (target.parent_path() / (".tmp-" + target.filename().string() + "-" +
                          std::to_string(static_cast<long long>(::getpid())) + "-" + std::to_string(++seq))).string();
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    if (error) *error = "cannot open temporary file '" + tmp + "': " + std::strerror(errno);
    return false;
  }
  const char *cursor = content.data();
  std::size_t remaining = content.size();
  while (remaining > 0) {
    const ssize_t written = ::write(fd, cursor, remaining);
    if (written < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      ::unlink(tmp.c_str());
      if (error) *error = "cannot write temporary file '" + tmp + "': " + std::strerror(err);
      return false;
    }
    cursor += written;
    remaining -= static_cast<std::size_t>(written);
  }
  if (::fsync(fd) != 0) {
    const int err = errno;
    ::close(fd);
    ::unlink(tmp.c_str());
    if (error) *error = "cannot fsync temporary file '" + tmp + "': " + std::strerror(err);
    return false;
  }
  ::close(fd);
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    const int err = errno;
    ::unlink(tmp.c_str());
    if (error) *error = "cannot rename '" + tmp + "' to '" + path + "': " + std::strerror(err);
    return false;
  }
  return true;
}

bool regular_nonempty(const std::string &path) {
  std::error_code ec;
  return fs::is_regular_file(path, ec) && !ec && fs::file_size(path, ec) > 0 && !ec;
}

std::string executable_directory() {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  if (size == 0) return {};
  std::string buf(size, '\0');
  if (_NSGetExecutablePath(buf.data(), &size) != 0) return {};
  const fs::path exe(buf.c_str());
  std::error_code ec;
  const fs::path resolved = fs::weakly_canonical(exe, ec);
  return (ec ? exe : resolved).parent_path().string();
}

bool is_executable_regular_file(const fs::path &path) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec) || ec) return false;
  return ::access(path.c_str(), X_OK) == 0;
}

std::string hash_converter_bundle(const fs::path &converter_exe, std::string *error) {
  std::vector<std::pair<std::string, fs::path>> items;
  items.emplace_back("__converter_bin__", converter_exe);
  const fs::path companion = converter_exe.parent_path() / "coreai-converter";
  std::error_code ec;
  if (fs::is_directory(companion, ec) && !ec) {
    fs::recursive_directory_iterator it(companion, fs::directory_options::skip_permission_denied, ec);
    const fs::recursive_directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
      std::error_code st_ec;
      const fs::file_status st = it->symlink_status(st_ec);
      if (st_ec || !fs::is_regular_file(st)) continue;
      if (it->path().extension() == ".py") {
        const fs::path rel = it->path().lexically_relative(companion);
        items.emplace_back("coreai-converter/" + rel.generic_string(), it->path());
      }
    }
  }
  std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  std::string aggregate;
  for (const auto &[label, path] : items) {
    std::string digest;
    try {
      digest = sha256_file(path.string());
    } catch (const std::exception &ex) {
      if (error) *error = "cannot hash converter file '" + path.string() + "': " + ex.what();
      return {};
    }
    aggregate += label + "=" + digest + "\n";
  }
  return sha256_bytes(aggregate);
}

bool measure_aimodel_artifact(const std::string &aimodel_path,
                              bool *out_is_dir,
                              std::uint64_t *out_bytes,
                              std::string *out_sha256,
                              std::vector<CoreMlFileDigest> *out_files,
                              std::string *error) {
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(aimodel_path, ec);
  if (ec || (!fs::is_regular_file(st) && !fs::is_directory(st))) {
    if (error) *error = "aimodel artifact missing or unsupported file type: '" + aimodel_path + "'";
    return false;
  }
  if (fs::is_regular_file(st)) {
    const std::uint64_t bytes = static_cast<std::uint64_t>(fs::file_size(aimodel_path, ec));
    if (ec || bytes == 0) {
      if (error) *error = "aimodel file is empty or unreadable: '" + aimodel_path + "'";
      return false;
    }
    std::string digest;
    try {
      digest = sha256_file(aimodel_path);
    } catch (const std::exception &ex) {
      if (error) *error = "cannot hash aimodel file '" + aimodel_path + "': " + ex.what();
      return false;
    }
    if (out_is_dir) *out_is_dir = false;
    if (out_bytes) *out_bytes = bytes;
    if (out_sha256) *out_sha256 = digest;
    if (out_files) out_files->clear();
    return true;
  }
  std::vector<CoreMlFileDigest> files;
  std::uint64_t total = 0;
  if (!scan_coreml_artifact(aimodel_path, &files, &total, error)) return false;
  if (files.empty() || total == 0) {
    if (error) *error = "aimodel directory is empty: '" + aimodel_path + "'";
    return false;
  }
  std::string aggregate;
  for (const CoreMlFileDigest &f : files) {
    aggregate += f.path + ":" + std::to_string(f.bytes) + ":" + f.sha256 + "\n";
  }
  if (out_is_dir) *out_is_dir = true;
  if (out_bytes) *out_bytes = total;
  if (out_sha256) *out_sha256 = sha256_bytes(aggregate);
  if (out_files) *out_files = std::move(files);
  return true;
}

// Sum only ordinary files owned by this entry. Never present an incomplete
// traversal or the system-private specialization as verified disk usage.
bool entry_bytes(const std::string &entry, std::uint64_t *out) {
  std::error_code ec;
  if (!fs::is_directory(fs::symlink_status(entry, ec)) || ec) return false;
  std::uint64_t total = 0;
  fs::recursive_directory_iterator it(entry, ec), end;
  for (; !ec && it != end; it.increment(ec)) {
    const auto status = it->symlink_status(ec);
    if (ec || fs::is_symlink(status)) return false;
    if (!fs::is_regular_file(status)) continue;
    const auto bytes = it->file_size(ec);
    if (ec) return false;
    total += bytes;
  }
  if (ec) return false;
  *out = total;
  return true;
}

class ScopedFileLock {
 public:
  ScopedFileLock() = default;
  ~ScopedFileLock() {
    if (fd_ >= 0) {
      ::flock(fd_, LOCK_UN);
      ::close(fd_);
    }
  }
  ScopedFileLock(const ScopedFileLock &) = delete;
  ScopedFileLock &operator=(const ScopedFileLock &) = delete;
  bool lock(const std::string &path, std::string *error) {
    fd_ = ::open(path.c_str(), O_CREAT | O_RDWR, 0600);
    if (fd_ < 0) {
      if (error) *error = "cannot open Core AI cache lock '" + path + "': " + std::strerror(errno);
      return false;
    }
    while (::flock(fd_, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd_);
      fd_ = -1;
      if (error) *error = "cannot lock Core AI cache lock '" + path + "': " + std::strerror(err);
      return false;
    }
    return true;
  }
 private:
  int fd_ = -1;
};

bool valid_mlpackage_and_report(const CoreAiCachePaths &paths,
                                const CoreMlSourceFingerprint &source_fingerprint,
                                const std::string &source_dtype,
                                const GemmaTextBucket &bucket) {
  try {
    if (!regular_nonempty(paths.package_path + "/Manifest.json") ||
        !regular_nonempty(paths.package_path + "/Data/com.apple.CoreML/model.mlmodel") ||
        !regular_nonempty(paths.package_path + "/Data/com.apple.CoreML/weights/weight.bin") ||
        !regular_nonempty(paths.report_path)) {
      return false;
    }
    if (bucket.tokens == 64) {
      std::error_code ec;
      if (!fs::is_regular_file(paths.embeddings_table_path, ec) || ec ||
          fs::file_size(paths.embeddings_table_path, ec) != kEmbeddingTableBytes || ec) {
        return false;
      }
    }
    std::string read_err;
    const std::string text = read_text_file(paths.report_path, &read_err);
    if (text.empty()) return false;
    const Json report = Json::parse(text);
    if (!report.is_object()) return false;
    const Json *fn = report.find("function_name");
    const Json *tokens = report.find("bucket_tokens");
    const Json *dtype = report.find("source_dtype");
    const Json *source = report.find("source");
    const Json *pkg = report.find("package");
    if (!fn || !fn->is_string() || fn->as_string() != bucket.function ||
        !tokens || !tokens->is_number() || tokens->as_int64() != static_cast<long long>(bucket.tokens) ||
        !dtype || !dtype->is_string() || dtype->as_string() != source_dtype ||
        !source || !source->is_object() || !pkg || !pkg->is_object()) {
      return false;
    }
    const Json *fp = source->find("fingerprint_sha256");
    const Json *model_sha = pkg->find("model_mlmodel_sha256");
    const Json *weight_sha = pkg->find("weight_bin_sha256");
    if (!fp || !fp->is_string() || fp->as_string() != source_fingerprint.sha256 ||
        !model_sha || !model_sha->is_string() || !weight_sha || !weight_sha->is_string()) {
      return false;
    }
    return sha256_file(paths.package_path + "/Data/com.apple.CoreML/model.mlmodel") == model_sha->as_string() &&
           sha256_file(paths.package_path + "/Data/com.apple.CoreML/weights/weight.bin") == weight_sha->as_string();
  } catch (...) {
    return false;
  }
}

bool run_converter_process(const std::string &converter_path,
                           const std::string &mlpackage_path,
                           const std::string &target_aimodel_path,
                           std::string *error) {
  if (fs::exists(target_aimodel_path)) {
    if (error) *error = "converter target path already exists: '" + target_aimodel_path + "'";
    return false;
  }
  std::vector<char *> argv;
  argv.push_back(const_cast<char *>(converter_path.c_str()));
  argv.push_back(const_cast<char *>(mlpackage_path.c_str()));
  argv.push_back(const_cast<char *>(target_aimodel_path.c_str()));
  argv.push_back(nullptr);
  pid_t pid = -1;
  posix_spawn_file_actions_t actions;
  int spawn_err = posix_spawn_file_actions_init(&actions);
  if (spawn_err == 0) {
    spawn_err = posix_spawn_file_actions_adddup2(&actions, STDERR_FILENO, STDOUT_FILENO);
    if (spawn_err == 0) {
      spawn_err = ::posix_spawn(&pid, converter_path.c_str(), &actions, nullptr, argv.data(), environ);
    }
    posix_spawn_file_actions_destroy(&actions);
  }
  if (spawn_err != 0) {
    if (error) *error = "cannot spawn Core AI converter '" + converter_path + "': " + std::strerror(spawn_err);
    return false;
  }
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno == EINTR) continue;
    if (error) *error = "waitpid failed for Core AI converter: " + std::string(std::strerror(errno));
    return false;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    if (error) {
      if (WIFEXITED(status)) {
        *error = "Core AI converter exited with status " + std::to_string(WEXITSTATUS(status));
      } else if (WIFSIGNALED(status)) {
        *error = "Core AI converter killed by signal " + std::to_string(WTERMSIG(status));
      } else {
        *error = "Core AI converter terminated abnormally";
      }
    }
    return false;
  }
  return true;
}

bool validate_manifest_contents(const CoreAiCacheManifest &manifest,
                                const CoreAiCachePaths &paths,
                                const std::string &cache_key,
                                const CoreMlSourceFingerprint &source_fingerprint,
                                const std::string &source_dtype,
                                const GemmaTextBucket &bucket,
                                const CoreAiConverterResolution &converter,
                                const std::string &current_os,
                                const std::string &current_arch,
                                std::string *reason) {
  auto bad = [&](const std::string &msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (manifest.format != kCoreAiCacheFormat) return bad("manifest format mismatch");
  if (manifest.cache_key != cache_key) return bad("manifest cache_key mismatch");
  if (manifest.source_sha256 != source_fingerprint.sha256) return bad("source fingerprint mismatch");
  if (manifest.source_dtype != source_dtype) return bad("source dtype mismatch");
  if (manifest.function_name != bucket.function) return bad("function name mismatch");
  if (manifest.bucket_tokens != bucket.tokens) return bad("bucket_tokens mismatch");
  if (manifest.slots != bucket.slots) return bad("slots mismatch");
  if (manifest.graph_version != coreai_bucket_graph_version(bucket)) return bad("graph version mismatch");
  if (manifest.preferred_compute_unit_kind != kCoreAiComputeUnits) return bad("compute unit option mismatch");
  if (manifest.expect_frequent_reshapes) return bad("expect_frequent_reshapes mismatch");
  if (manifest.coreai_function != kCoreAiFunctionName) return bad("Core AI function name mismatch");
  if (!current_os.empty() && manifest.os_version != current_os) return bad("OS version changed");
  if (!current_arch.empty() && manifest.device_arch != current_arch) return bad("device architecture changed");
  if (converter.available && !converter.sha256.empty() && manifest.converter_sha256 != converter.sha256) {
    return bad("converter version changed");
  }
  if (manifest.aimodel_filename != paths.aimodel_filename) return bad("aimodel filename mismatch");
  bool is_dir = false;
  std::uint64_t bytes = 0;
  std::string sha;
  std::vector<CoreMlFileDigest> files;
  std::string measure_err;
  if (!measure_aimodel_artifact(paths.aimodel_path, &is_dir, &bytes, &sha, &files, &measure_err)) {
    return bad(measure_err);
  }
  if (is_dir != manifest.aimodel_is_directory || bytes != manifest.aimodel_bytes || sha != manifest.aimodel_sha256) {
    return bad("aimodel artifact integrity mismatch");
  }
  if (is_dir && files != manifest.aimodel_files) {
    return bad("aimodel bundle file inventory mismatch");
  }
  return true;
}

bool safe_remove_entry_dir(const CoreAiCachePaths &paths, std::string *error) {
  const fs::path entry(paths.entry_dir);
  const fs::path root(paths.root_dir);
  const std::string key = entry.filename().string();
  if (entry.parent_path() != root || !is_hex64(key)) {
    if (error) *error = "refusing to delete unexpected Core AI cache path '" + paths.entry_dir + "'";
    return false;
  }
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(entry, ec);
  if (ec) {
    if (!fs::exists(entry, ec)) return true;
    if (error) *error = "cannot stat Core AI cache entry '" + paths.entry_dir + "': " + ec.message();
    return false;
  }
  if (fs::is_symlink(st)) {
    if (error) *error = "refusing to traverse symlink Core AI cache entry '" + paths.entry_dir + "'";
    return false;
  }
  ec.clear();
  fs::remove_all(entry, ec);
  if (ec) {
    if (error) *error = "cannot remove Core AI cache entry '" + paths.entry_dir + "': " + ec.message();
    return false;
  }
  return true;
}

std::string cache_dir_from_env_or_default(const std::string &cli_cache_dir) {
  CacheDirInputs inputs;
  inputs.cli_cache_dir = cli_cache_dir;
  if (const char *env = std::getenv("GHOST_ANE_EMBED_CACHE_DIR"); env != nullptr) {
    inputs.env_cache_dir = env;
  }
  if (const char *home = std::getenv("HOME"); home != nullptr) {
    inputs.home = home;
  }
  return resolve_cache_directory(inputs).path;
}

}  // namespace

const char *coreai_bucket_state_name(CoreAiBucketState state) {
  switch (state) {
    case CoreAiBucketState::kCached: return "cached";
    case CoreAiBucketState::kMissing: return "missing";
    case CoreAiBucketState::kInvalid: return "invalid";
    case CoreAiBucketState::kUnknown: return "unknown";
  }
  return "unknown";
}

const char *coreai_cache_action_name(CoreAiCacheAction action) {
  switch (action) {
    case CoreAiCacheAction::kStatus: return "status";
    case CoreAiCacheAction::kPrepare: return "prepare";
    case CoreAiCacheAction::kRebuild: return "rebuild";
    case CoreAiCacheAction::kClear: return "clear";
  }
  return "status";
}

bool parse_coreai_cache_action(const std::string &value, CoreAiCacheAction *out) {
  if (value == "status") { if (out) *out = CoreAiCacheAction::kStatus; return true; }
  if (value == "prepare") { if (out) *out = CoreAiCacheAction::kPrepare; return true; }
  if (value == "rebuild") { if (out) *out = CoreAiCacheAction::kRebuild; return true; }
  if (value == "clear") { if (out) *out = CoreAiCacheAction::kClear; return true; }
  return false;
}

bool coreai_runtime_supported() {
  return ghostane_coreai_is_supported() == 1;
}

std::string coreai_device_architecture() {
  char buffer[128] = {};
  if (ghostane_coreai_device_arch(buffer, static_cast<int32_t>(sizeof(buffer))) == GHOSTANE_COREAI_OK) {
    return std::string(buffer);
  }
  struct utsname uts{};
  if (::uname(&uts) == 0) return std::string(uts.machine);
  return {};
}

std::string coreai_current_os_version() {
  char product[64] = {};
  size_t len = sizeof(product);
  std::string out;
  std::FILE *fp = ::popen("/usr/bin/sw_vers -productVersion 2>/dev/null", "r");
  if (fp != nullptr) {
    if (std::fgets(product, static_cast<int>(len), fp) != nullptr) {
      out = product;
      while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    }
    ::pclose(fp);
  }
  if (!out.empty()) return out;
  struct utsname uts{};
  if (::uname(&uts) == 0) return std::string(uts.release);
  return {};
}

bool resolve_coreai_converter(const std::string &env_override,
                              const std::string &executable_dir,
                              CoreAiConverterResolution *out,
                              std::string *error) {
  if (out) *out = CoreAiConverterResolution{};
  if (!env_override.empty()) {
    const fs::path path(env_override);
    if (!is_executable_regular_file(path)) {
      if (error) {
        *error = std::string(kCoreAiConverterEnv) + " does not point to an executable regular file: '" +
                 env_override + "'";
      }
      return false;
    }
    std::error_code ec;
    const fs::path resolved = fs::weakly_canonical(path, ec);
    const fs::path effective = ec ? path : resolved;
    const std::string digest = hash_converter_bundle(effective, error);
    if (digest.empty()) return false;
    if (out) {
      out->available = true;
      out->explicit_env = true;
      out->path = effective.string();
      out->source = std::string("env:") + kCoreAiConverterEnv;
      out->sha256 = digest;
    }
    return true;
  }
  if (!executable_dir.empty()) {
    const fs::path candidate = fs::path(executable_dir) / kCoreAiDefaultConverterName;
    if (is_executable_regular_file(candidate)) {
      std::error_code ec;
      const fs::path resolved = fs::weakly_canonical(candidate, ec);
      const fs::path effective = ec ? candidate : resolved;
      const std::string digest = hash_converter_bundle(effective, error);
      if (digest.empty()) return false;
      if (out) {
        out->available = true;
        out->explicit_env = false;
        out->path = effective.string();
        out->source = std::string("adjacent:") + kCoreAiDefaultConverterName;
        out->sha256 = digest;
      }
      return true;
    }
  }
  if (out) out->source = "unavailable";
  return true;
}

bool resolve_coreai_converter(CoreAiConverterResolution *out, std::string *error) {
  const char *env = std::getenv(kCoreAiConverterEnv);
  return resolve_coreai_converter(env ? std::string(env) : std::string(), executable_directory(), out, error);
}

std::string coreai_bucket_graph_version(const GemmaTextBucket &bucket) {
  return "coreai-gguf-text-bucket-v1-slots" + std::to_string(bucket.slots);
}

std::string coreai_bucket_basename(const GemmaTextBucket &bucket) {
  return "EmbeddingGemma2Text" + std::to_string(bucket.tokens);
}

std::string compute_coreai_cache_key(const CoreMlSourceFingerprint &source,
                                     const GemmaTextBucket &bucket,
                                     const std::string &source_dtype) {
  CoreMlCacheConfig config;
  config.model_name = "embeddinggemma-2";
  config.function_name = bucket.function;
  config.bucket_tokens = bucket.tokens;
  config.compute_units = kCoreAiComputeUnits;
  config.profile = kCoreAiProfile;
  config.requested_quant = "original";
  config.source_dtype = source_dtype;
  config.converter_version = coreai_bucket_graph_version(bucket);
  config.os_version = "";
  return compute_coreml_cache_key(source, config);
}

CoreAiCachePaths coreai_cache_paths(const std::string &cache_dir,
                                    const std::string &cache_key,
                                    const GemmaTextBucket &bucket) {
  CoreAiCachePaths paths;
  paths.cache_dir = cache_dir;
  paths.root_dir = cache_dir + "/" + kCoreAiCacheRootName;
  paths.entry_dir = paths.root_dir + "/" + cache_key;
  paths.lock_path = paths.root_dir + "/" + cache_key + ".lock";
  paths.manifest_path = paths.entry_dir + "/" + kCoreAiManifestName;
  const std::string base = coreai_bucket_basename(bucket);
  paths.package_dir_name = (bucket.tokens == 64) ? "EmbeddingGemma2Text.mlpackage" : (base + ".mlpackage");
  paths.package_path = paths.entry_dir + "/" + paths.package_dir_name;
  paths.aimodel_filename = base + ".aimodel";
  paths.aimodel_path = paths.entry_dir + "/" + paths.aimodel_filename;
  paths.report_path = paths.entry_dir + "/conversion_report.json";
  paths.embeddings_table_path = paths.entry_dir + "/embeddings.bf16";
  return paths;
}

bool select_coreai_buckets(std::size_t requested_ctx,
                           std::vector<GemmaTextBucket> *out_buckets,
                           std::size_t *out_limit,
                           std::string *error) {
  const std::vector<GemmaTextBucket> all = gemma_gguf_text_buckets();
  std::size_t limit = 0;
  if (!resolve_gemma_context_limit(requested_ctx, all, &limit, error)) return false;
  const auto end = std::find_if(all.begin(), all.end(),
                                [limit](const GemmaTextBucket &b) { return b.tokens >= limit; });
  if (end == all.end()) {
    if (error) *error = "no EmbeddingGemma 2 text bucket covers ctx-size " + std::to_string(limit);
    return false;
  }
  if (out_limit) *out_limit = limit;
  if (out_buckets) {
    out_buckets->assign(all.begin(), end + 1);
  }
  return true;
}

bool coreai_build_bucket_tensor_specs(const GemmaTextBucket &bucket,
                                      GhostaneCoreAiTensorSpec inputs[4],
                                      GhostaneCoreAiTensorSpec *output,
                                      std::string *error) {
  if (bucket.tokens == 0 || bucket.slots == 0) {
    if (error) *error = "invalid bucket geometry for Core AI tensor contract";
    return false;
  }
  const int64_t S = static_cast<int64_t>(bucket.tokens);
  const int64_t K = static_cast<int64_t>(bucket.slots);
  inputs[0] = {"inputs_embeds", GHOSTANE_COREAI_FLOAT16, 3, {1, S, static_cast<int64_t>(kHiddenSize), 0}};
  switch (bucket.kind) {
    case GemmaBucketKind::kPackedSquare:
      inputs[1] = {"global_bias", GHOSTANE_COREAI_FLOAT16, 4, {1, 1, S, S}};
      inputs[2] = {"local_bias", GHOSTANE_COREAI_FLOAT16, 4, {1, 1, S, S}};
      inputs[3] = {"pool", GHOSTANE_COREAI_FLOAT16, 2, {K, S, 0, 0}};
      break;
    case GemmaBucketKind::kPackedWindow:
      inputs[1] = {"global_bias", GHOSTANE_COREAI_FLOAT16, 4, {1, 1, S, S}};
      inputs[2] = {"band_bias", GHOSTANE_COREAI_FLOAT16, 4, {1, 1, S, 1536}};
      inputs[3] = {"pool", GHOSTANE_COREAI_FLOAT16, 2, {K, S, 0, 0}};
      break;
    case GemmaBucketKind::kLongWindow:
      inputs[1] = {"band_bias", GHOSTANE_COREAI_FLOAT16, 4, {1, 1, S, 1536}};
      inputs[2] = {"key_bias", GHOSTANE_COREAI_FLOAT16, 4, {1, 1, 1, S}};
      inputs[3] = {"pool", GHOSTANE_COREAI_FLOAT16, 2, {1, S, 0, 0}};
      break;
  }
  if (output) {
    *output = {"embedding", GHOSTANE_COREAI_FLOAT32, 2, {K, static_cast<int64_t>(kEmbeddingDim), 0, 0}};
  }
  return true;
}

Json coreai_manifest_to_json(const CoreAiCacheManifest &m) {
  Json doc = Json::object();
  doc.set("format", Json(m.format));
  doc.set("cache_key", Json(m.cache_key));
  doc.set("source_sha256", Json(m.source_sha256));
  doc.set("source_dtype", Json(m.source_dtype));
  doc.set("model_name", Json(m.model_name));
  doc.set("function_name", Json(m.function_name));
  doc.set("bucket_tokens", Json(static_cast<long long>(m.bucket_tokens)));
  doc.set("slots", Json(static_cast<long long>(m.slots)));
  doc.set("graph_version", Json(m.graph_version));
  doc.set("preferred_compute_unit_kind", Json(m.preferred_compute_unit_kind));
  doc.set("expect_frequent_reshapes", Json(m.expect_frequent_reshapes));
  doc.set("coreai_function", Json(m.coreai_function));
  doc.set("os_version", Json(m.os_version));
  doc.set("device_arch", Json(m.device_arch));
  doc.set("converter_sha256", Json(m.converter_sha256));
  doc.set("aimodel_filename", Json(m.aimodel_filename));
  doc.set("aimodel_is_directory", Json(m.aimodel_is_directory));
  doc.set("aimodel_bytes", Json(static_cast<long long>(m.aimodel_bytes)));
  doc.set("aimodel_sha256", Json(m.aimodel_sha256));
  Json files = Json::array();
  for (const CoreMlFileDigest &f : m.aimodel_files) {
    Json item = Json::object();
    item.set("path", Json(f.path));
    item.set("bytes", Json(static_cast<long long>(f.bytes)));
    item.set("sha256", Json(f.sha256));
    files.push(std::move(item));
  }
  doc.set("aimodel_files", std::move(files));
  doc.set("compiled_at", Json(m.compiled_at));
  doc.set("compile_ms", Json(static_cast<long long>(m.compile_ms)));
  return doc;
}

bool coreai_manifest_from_json(const Json &doc, CoreAiCacheManifest *out, std::string *error) {
  if (!doc.is_object()) {
    if (error) *error = "manifest is not a JSON object";
    return false;
  }
  auto get_str = [&](const char *key, std::string *dst, bool required = true) -> bool {
    const Json *v = doc.find(key);
    if (!v) {
      if (!required) return true;
      if (error) *error = std::string("manifest missing string field '") + key + "'";
      return false;
    }
    if (!v->is_string()) {
      if (error) *error = std::string("manifest field '") + key + "' must be a string";
      return false;
    }
    if (dst) *dst = v->as_string();
    return true;
  };
  auto get_i64 = [&](const char *key, std::int64_t *dst) -> bool {
    const Json *v = doc.find(key);
    if (!v || !v->is_number() || v->as_int64() < 0) {
      if (error) *error = std::string("manifest field '") + key + "' must be a non-negative integer";
      return false;
    }
    if (dst) *dst = v->as_int64();
    return true;
  };
  CoreAiCacheManifest m;
  std::int64_t tokens = 0, slots = 0, bytes = 0, compile_ms = 0;
  if (!get_str("format", &m.format) ||
      !get_str("cache_key", &m.cache_key) ||
      !get_str("source_sha256", &m.source_sha256) ||
      !get_str("source_dtype", &m.source_dtype) ||
      !get_str("model_name", &m.model_name) ||
      !get_str("function_name", &m.function_name) ||
      !get_i64("bucket_tokens", &tokens) ||
      !get_i64("slots", &slots) ||
      !get_str("graph_version", &m.graph_version) ||
      !get_str("preferred_compute_unit_kind", &m.preferred_compute_unit_kind) ||
      !get_str("coreai_function", &m.coreai_function) ||
      !get_str("os_version", &m.os_version) ||
      !get_str("device_arch", &m.device_arch) ||
      !get_str("converter_sha256", &m.converter_sha256, false) ||
      !get_str("aimodel_filename", &m.aimodel_filename) ||
      !get_i64("aimodel_bytes", &bytes) ||
      !get_str("aimodel_sha256", &m.aimodel_sha256) ||
      !get_str("compiled_at", &m.compiled_at, false) ||
      !get_i64("compile_ms", &compile_ms)) {
    return false;
  }
  const Json *reshapes = doc.find("expect_frequent_reshapes");
  if (!reshapes || !reshapes->is_bool()) {
    if (error) *error = "manifest field 'expect_frequent_reshapes' must be boolean";
    return false;
  }
  const Json *is_dir = doc.find("aimodel_is_directory");
  if (!is_dir || !is_dir->is_bool()) {
    if (error) *error = "manifest field 'aimodel_is_directory' must be boolean";
    return false;
  }
  m.bucket_tokens = static_cast<std::size_t>(tokens);
  m.slots = static_cast<std::size_t>(slots);
  m.expect_frequent_reshapes = reshapes->as_bool();
  m.aimodel_is_directory = is_dir->as_bool();
  m.aimodel_bytes = static_cast<std::uint64_t>(bytes);
  m.compile_ms = compile_ms;
  if (const Json *files = doc.find("aimodel_files"); files != nullptr) {
    if (!files->is_array()) {
      if (error) *error = "manifest field 'aimodel_files' must be an array";
      return false;
    }
    for (const Json &item : files->as_array()) {
      if (!item.is_object()) {
        if (error) *error = "manifest aimodel_files entry must be an object";
        return false;
      }
      const Json *p = item.find("path");
      const Json *b = item.find("bytes");
      const Json *s = item.find("sha256");
      if (!p || !p->is_string() || !b || !b->is_number() || b->as_int64() < 0 || !s || !s->is_string()) {
        if (error) *error = "manifest aimodel_files entry malformed";
        return false;
      }
      m.aimodel_files.push_back(CoreMlFileDigest{p->as_string(), static_cast<std::uint64_t>(b->as_int64()), s->as_string()});
    }
  }
  if (out) *out = std::move(m);
  return true;
}

Json coreai_cache_report_to_json(const CoreAiCacheCommandReport &report) {
  Json root = Json::object();
  root.set("supported", Json(report.supported));
  Json arr = Json::array();
  for (const CoreAiBucketReport &b : report.buckets) {
    Json item = Json::object();
    item.set("tokens", Json(static_cast<long long>(b.tokens)));
    item.set("state", Json(coreai_bucket_state_name(b.state)));
    if (b.has_bytes) item.set("bytes", Json(static_cast<long long>(b.bytes)));
    if (!b.compiled_at.empty()) item.set("compiled_at", Json(b.compiled_at));
    if (b.has_compile_ms) item.set("compile_ms", Json(static_cast<long long>(b.compile_ms)));
    arr.push(std::move(item));
  }
  root.set("buckets", std::move(arr));
  return root;
}

CoreAiBucketReport coreai_inspect_bucket(const std::string &cache_dir,
                                         const CoreMlSourceFingerprint &source_fingerprint,
                                         const std::string &source_dtype,
                                         const GemmaTextBucket &bucket,
                                         const CoreAiConverterResolution &converter,
                                         bool check_system_cache) {
  CoreAiBucketReport out;
  out.tokens = bucket.tokens;
  const std::string key = compute_coreai_cache_key(source_fingerprint, bucket, source_dtype);
  const CoreAiCachePaths paths = coreai_cache_paths(cache_dir, key, bucket);
  std::error_code ec;
  const bool has_entry = fs::exists(paths.entry_dir, ec) && !ec;
  const bool has_manifest = fs::exists(paths.manifest_path, ec) && !ec;
  const bool has_aimodel = fs::exists(paths.aimodel_path, ec) && !ec;
  if (has_aimodel) {
    std::uint64_t bytes = 0;
    if (entry_bytes(paths.entry_dir, &bytes)) {
      out.has_bytes = true;
      out.bytes = bytes;
    }
  }
  if (!has_entry) {
    out.state = CoreAiBucketState::kMissing;
    out.reason = "cache entry missing";
    return out;
  }
  if (!has_manifest && !has_aimodel) {
    std::error_code empty_ec;
    const bool empty = fs::is_directory(paths.entry_dir, empty_ec) && !empty_ec &&
                       fs::is_empty(paths.entry_dir, empty_ec) && !empty_ec;
    out.state = empty ? CoreAiBucketState::kMissing : CoreAiBucketState::kInvalid;
    out.reason = empty ? "cache entry missing" : "partial cache entry without manifest or aimodel";
    return out;
  }
  if (!has_manifest || !has_aimodel) {
    out.state = CoreAiBucketState::kInvalid;
    out.reason = !has_manifest ? "manifest missing" : "aimodel missing";
    return out;
  }
  std::string read_err;
  const std::string text = read_text_file(paths.manifest_path, &read_err);
  if (text.empty()) {
    out.state = CoreAiBucketState::kInvalid;
    out.reason = read_err;
    return out;
  }
  CoreAiCacheManifest manifest;
  try {
    std::string parse_err;
    if (!coreai_manifest_from_json(Json::parse(text), &manifest, &parse_err)) {
      out.state = CoreAiBucketState::kInvalid;
      out.reason = parse_err;
      return out;
    }
  } catch (const std::exception &ex) {
    out.state = CoreAiBucketState::kInvalid;
    out.reason = std::string("manifest JSON error: ") + ex.what();
    return out;
  }
  const std::string os_version = coreai_current_os_version();
  const std::string arch = coreai_device_architecture();
  std::string reason;
  if (!validate_manifest_contents(manifest, paths, key, source_fingerprint, source_dtype, bucket,
                                  converter, os_version, arch, &reason)) {
    out.state = CoreAiBucketState::kInvalid;
    out.reason = reason;
    return out;
  }
  out.compiled_at = manifest.compiled_at;
  out.has_compile_ms = true;
  out.compile_ms = manifest.compile_ms;
  if (bucket.tokens == 64) {
    std::error_code tbl_ec;
    if (!fs::is_regular_file(paths.embeddings_table_path, tbl_ec) || tbl_ec ||
        fs::file_size(paths.embeddings_table_path, tbl_ec) != kEmbeddingTableBytes || tbl_ec ||
        !regular_nonempty(paths.report_path)) {
      out.state = CoreAiBucketState::kInvalid;
      out.reason = "embed_64 embeddings.bf16 or conversion_report.json missing";
      return out;
    }
  }
  if (!check_system_cache) {
    out.state = CoreAiBucketState::kUnknown;
    out.reason = "system Core AI cache check disabled";
    return out;
  }
  if (!coreai_runtime_supported()) {
    out.state = CoreAiBucketState::kUnknown;
    out.reason = "Core AI requires macOS 27 or later";
    return out;
  }
  GhostaneCoreAiTensorSpec expected_inputs[4];
  GhostaneCoreAiTensorSpec expected_output;
  std::string spec_err;
  if (!coreai_build_bucket_tensor_specs(bucket, expected_inputs, &expected_output, &spec_err)) {
    out.state = CoreAiBucketState::kInvalid;
    out.reason = spec_err;
    return out;
  }
  char err_buf[512] = {};
  const int32_t rc = ghostane_coreai_probe_and_load(
      paths.aimodel_path.c_str(), kCoreAiFunctionName, expected_inputs, 4, &expected_output,
      nullptr, err_buf, static_cast<int32_t>(sizeof(err_buf)));
  if (rc == GHOSTANE_COREAI_OK) {
    out.state = CoreAiBucketState::kCached;
    out.reason = "verified persistent cache hit and loadFunction(main)";
  } else if (rc == GHOSTANE_COREAI_MISS || rc == GHOSTANE_COREAI_INVALID) {
    out.state = CoreAiBucketState::kInvalid;
    out.reason = err_buf[0] ? std::string(err_buf) : "Core AI cache miss or loadFunction failed";
  } else {
    out.state = CoreAiBucketState::kUnknown;
    out.reason = err_buf[0] ? std::string(err_buf) : "Core AI system cache status unknown";
  }
  return out;
}

bool coreai_prepare_and_load_bucket(const std::string &cache_dir,
                                    const std::string &gguf_path,
                                    const CoreMlSourceFingerprint &source_fingerprint,
                                    const std::string &source_dtype,
                                    const GemmaTextBucket &bucket,
                                    const CoreAiConverterResolution &converter,
                                    bool force_rebuild,
                                    bool keep_handle,
                                    CoreAiLoadResult *out,
                                    std::string *error) {
  if (!coreai_runtime_supported()) {
    if (error) *error = "Core AI persistent cache requires macOS 27 or later";
    return false;
  }
  const std::string key = compute_coreai_cache_key(source_fingerprint, bucket, source_dtype);
  const CoreAiCachePaths paths = coreai_cache_paths(cache_dir, key, bucket);
  if (out) {
    out->paths = paths;
    out->cache_key = key;
  }
  std::error_code ec;
  fs::create_directories(paths.root_dir, ec);
  if (ec) {
    if (error) *error = "cannot create Core AI cache root '" + paths.root_dir + "': " + ec.message();
    return false;
  }
  ScopedFileLock lock;
  if (!lock.lock(paths.lock_path, error)) return false;

  GhostaneCoreAiTensorSpec expected_inputs[4];
  GhostaneCoreAiTensorSpec expected_output;
  if (!coreai_build_bucket_tensor_specs(bucket, expected_inputs, &expected_output, error)) return false;

  const std::string os_version = coreai_current_os_version();
  const std::string arch = coreai_device_architecture();

  using Clock = std::chrono::steady_clock;
  auto elapsed_ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  const auto validation_start = Clock::now();
  auto try_hit = [&](CoreAiBucketState *out_state, std::string *out_reason) -> bool {
    if (out_state) *out_state = CoreAiBucketState::kMissing;
    std::error_code st_ec;
    if (!fs::exists(paths.manifest_path, st_ec) || !fs::exists(paths.aimodel_path, st_ec)) {
      if (out_reason) *out_reason = "cache entry missing";
      return false;
    }
    std::string read_err;
    const std::string text = read_text_file(paths.manifest_path, &read_err);
    CoreAiCacheManifest manifest;
    try {
      std::string parse_err;
      if (text.empty() || !coreai_manifest_from_json(Json::parse(text), &manifest, &parse_err)) {
        if (out_state) *out_state = CoreAiBucketState::kInvalid;
        if (out_reason) *out_reason = text.empty() ? read_err : parse_err;
        return false;
      }
    } catch (const std::exception &ex) {
      if (out_state) *out_state = CoreAiBucketState::kInvalid;
      if (out_reason) *out_reason = std::string("manifest JSON error: ") + ex.what();
      return false;
    }
    std::string reason;
    if (!validate_manifest_contents(manifest, paths, key, source_fingerprint, source_dtype, bucket,
                                    converter, os_version, arch, &reason)) {
      if (out_state) *out_state = CoreAiBucketState::kInvalid;
      if (out_reason) *out_reason = reason;
      return false;
    }
    if (bucket.tokens == 64) {
      std::error_code tbl_ec;
      if (!fs::is_regular_file(paths.embeddings_table_path, tbl_ec) || tbl_ec ||
          fs::file_size(paths.embeddings_table_path, tbl_ec) != kEmbeddingTableBytes ||
          !regular_nonempty(paths.report_path)) {
        if (out_state) *out_state = CoreAiBucketState::kInvalid;
        if (out_reason) *out_reason = "embed_64 embeddings.bf16 or conversion_report.json missing";
        return false;
      }
    }
    void *handle = nullptr;
    char err_buf[512] = {};
    if (out) out->validation_ms = elapsed_ms(validation_start);
    const auto load_start = Clock::now();
    const int32_t rc = ghostane_coreai_probe_and_load(
        paths.aimodel_path.c_str(), kCoreAiFunctionName, expected_inputs, 4, &expected_output,
        keep_handle ? &handle : nullptr, err_buf, static_cast<int32_t>(sizeof(err_buf)));
    if (rc == GHOSTANE_COREAI_OK) {
      if (out_state) *out_state = CoreAiBucketState::kCached;
      if (out_reason) *out_reason = "persistent cache hit and loadFunction(main) succeeded";
      if (out) {
        out->handle = handle;
        out->initial_state = CoreAiBucketState::kCached;
        out->load_ms = elapsed_ms(load_start);
        out->decision = "hit";
        out->action = "load";
        out->reason = "persistent cache hit and loadFunction(main) succeeded";
        out->aimodel_bytes = manifest.aimodel_bytes;
        out->compiled_at = manifest.compiled_at;
        out->compile_ms = manifest.compile_ms;
      } else if (handle != nullptr) {
        ghostane_coreai_release(handle);
      }
      return true;
    }
    if (out_state) *out_state = CoreAiBucketState::kInvalid;
    if (out_reason) *out_reason = err_buf[0] ? std::string(err_buf) : "Core AI cache miss";
    return false;
  };

  CoreAiBucketState initial_state = CoreAiBucketState::kMissing;
  std::string initial_reason;
  if (!force_rebuild && try_hit(&initial_state, &initial_reason)) {
    std::fprintf(stderr, "%s: coreai cache hit: bucket=%zu key=%s\n",
                 "ghost-ane-embed", bucket.tokens, key.c_str());
    return true;
  }
  if (!converter.available) {
    if (error) *error = "Core AI converter not found (set GHOSTANE_COREAI_CONVERTER or install ghost-ane-coreai-convert next to ghost-ane-embed)";
    return false;
  }
  if (shutdown_requested()) {
    if (error) *error = "Core AI cache preparation interrupted";
    return false;
  }

  const auto conversion_start = Clock::now();
  // Remove old system cache entry before replacing the stable .aimodel file.
  if (fs::exists(paths.aimodel_path, ec)) {
    char del_err[512] = {};
    const int32_t del_rc = ghostane_coreai_delete_entries(paths.aimodel_path.c_str(), del_err, static_cast<int32_t>(sizeof(del_err)));
    if (del_rc != GHOSTANE_COREAI_OK && del_rc != GHOSTANE_COREAI_UNSUPPORTED) {
      std::fprintf(stderr, "%s: warning: deleteEntries before rebuild failed for bucket=%zu: %s\n",
                   "ghost-ane-embed", bucket.tokens, del_err);
    }
  }

  fs::create_directories(paths.entry_dir, ec);
  if (ec) {
    if (error) *error = "cannot create Core AI cache entry dir '" + paths.entry_dir + "': " + ec.message();
    return false;
  }
  // Invalidate manifest first so interrupted rebuilds never appear valid.
  ec.clear();
  fs::remove(paths.manifest_path, ec);

  if (force_rebuild || !valid_mlpackage_and_report(paths, source_fingerprint, source_dtype, bucket)) {
    static std::atomic<unsigned long long> pkg_seq{0};
    const std::string pkg_stage = paths.root_dir + "/.staging-pkg-" + key + "-" +
                                  std::to_string(static_cast<long long>(::getpid())) + "-" + std::to_string(++pkg_seq);
    fs::remove_all(pkg_stage, ec);
    fs::create_directories(pkg_stage, ec);
    if (ec) {
      if (error) *error = "cannot create Core AI package staging dir: " + ec.message();
      return false;
    }
    GemmaPackageReport report;
    std::string gen_err;
    std::fprintf(stderr, "%s: coreai prepare: generating mlpackage bucket=%zu\n",
                 "ghost-ane-embed", bucket.tokens);
    const bool ok = (bucket.tokens == 64)
        ? generate_gemma_gguf_coreml_package(gguf_path, pkg_stage, &source_fingerprint, &report, &gen_err)
        : generate_gemma_gguf_text_bucket_package(gguf_path, pkg_stage, static_cast<int>(bucket.tokens),
                                                  static_cast<int>(bucket.slots), bucket.function,
                                                  paths.package_dir_name, &source_fingerprint, &report, &gen_err);
    if (!ok) {
      fs::remove_all(pkg_stage, ec);
      if (error) *error = "cannot generate GGUF mlpackage for bucket " + std::to_string(bucket.tokens) + ": " + gen_err;
      return false;
    }
    auto move_item = [&](const std::string &name) -> bool {
      const fs::path src = fs::path(pkg_stage) / name;
      const fs::path dst = fs::path(paths.entry_dir) / name;
      std::error_code mv_ec;
      fs::remove_all(dst, mv_ec);
      mv_ec.clear();
      fs::rename(src, dst, mv_ec);
      if (mv_ec) {
        if (error) *error = "cannot publish '" + name + "' into Core AI cache entry: " + mv_ec.message();
        return false;
      }
      return true;
    };
    bool published = move_item(paths.package_dir_name) && move_item("conversion_report.json");
    if (published && bucket.tokens == 64) published = move_item("embeddings.bf16");
    fs::remove_all(pkg_stage, ec);
    if (!published) return false;
  }

  if (shutdown_requested()) {
    if (error) *error = "Core AI cache preparation interrupted";
    return false;
  }

  // Converter requires the target .aimodel path not to exist beforehand and
  // keeps the fixed basename. Convert inside a fresh staging directory, then
  // rename to the stable URL before calling AIModel.specialize(.persistent).
  static std::atomic<unsigned long long> ai_seq{0};
  const std::string ai_stage_dir = paths.entry_dir + "/.staging-aimodel-" +
                                   std::to_string(static_cast<long long>(::getpid())) + "-" + std::to_string(++ai_seq);
  fs::remove_all(ai_stage_dir, ec);
  fs::create_directories(ai_stage_dir, ec);
  if (ec) {
    if (error) *error = "cannot create Core AI aimodel staging dir: " + ec.message();
    return false;
  }
  const std::string staged_aimodel = ai_stage_dir + "/" + paths.aimodel_filename;
  std::fprintf(stderr, "%s: coreai prepare: converting bucket=%zu via %s\n",
               "ghost-ane-embed", bucket.tokens, converter.source.c_str());
  std::string conv_err;
  if (!run_converter_process(converter.path, paths.package_path, staged_aimodel, &conv_err)) {
    fs::remove_all(ai_stage_dir, ec);
    if (error) *error = "Core AI conversion failed for bucket " + std::to_string(bucket.tokens) + ": " + conv_err;
    return false;
  }
  bool is_dir = false;
  std::uint64_t aimodel_bytes = 0;
  std::string aimodel_sha;
  std::vector<CoreMlFileDigest> aimodel_files;
  if (!measure_aimodel_artifact(staged_aimodel, &is_dir, &aimodel_bytes, &aimodel_sha, &aimodel_files, error)) {
    fs::remove_all(ai_stage_dir, ec);
    return false;
  }
  ec.clear();
  fs::remove_all(paths.aimodel_path, ec);
  ec.clear();
  fs::rename(staged_aimodel, paths.aimodel_path, ec);
  std::error_code cleanup_ec;
  fs::remove_all(ai_stage_dir, cleanup_ec);
  if (ec) {
    if (error) *error = "cannot publish aimodel to stable path '" + paths.aimodel_path + "': " + ec.message();
    return false;
  }

  if (shutdown_requested()) {
    if (error) *error = "Core AI cache preparation interrupted";
    return false;
  }

  std::fprintf(stderr, "%s: coreai prepare: specializing bucket=%zu bytes=%llu\n",
               "ghost-ane-embed", bucket.tokens, static_cast<unsigned long long>(aimodel_bytes));
  void *handle = nullptr;
  int64_t compile_ms = 0;
  char spec_err[512] = {};
  if (out) out->conversion_ms = elapsed_ms(conversion_start);
  const auto load_start = Clock::now();
  const int32_t spec_rc = ghostane_coreai_specialize_and_load(
      paths.aimodel_path.c_str(), kCoreAiFunctionName, expected_inputs, 4, &expected_output,
      keep_handle ? &handle : nullptr, &compile_ms, spec_err, static_cast<int32_t>(sizeof(spec_err)));
  if (out) out->load_ms = std::max(0.0, elapsed_ms(load_start) - compile_ms);
  if (spec_rc != GHOSTANE_COREAI_OK) {
    if (error) {
      *error = "Core AI specialize/load failed for bucket " + std::to_string(bucket.tokens) + ": " +
               (spec_err[0] ? std::string(spec_err) : "unknown error");
    }
    return false;
  }

  CoreAiCacheManifest manifest;
  manifest.format = kCoreAiCacheFormat;
  manifest.cache_key = key;
  manifest.source_sha256 = source_fingerprint.sha256;
  manifest.source_dtype = source_dtype;
  manifest.model_name = "embeddinggemma-2";
  manifest.function_name = bucket.function;
  manifest.bucket_tokens = bucket.tokens;
  manifest.slots = bucket.slots;
  manifest.graph_version = coreai_bucket_graph_version(bucket);
  manifest.preferred_compute_unit_kind = kCoreAiComputeUnits;
  manifest.expect_frequent_reshapes = false;
  manifest.coreai_function = kCoreAiFunctionName;
  manifest.os_version = os_version;
  manifest.device_arch = arch;
  manifest.converter_sha256 = converter.sha256;
  manifest.aimodel_filename = paths.aimodel_filename;
  manifest.aimodel_is_directory = is_dir;
  manifest.aimodel_bytes = aimodel_bytes;
  manifest.aimodel_sha256 = aimodel_sha;
  manifest.aimodel_files = std::move(aimodel_files);
  manifest.compiled_at = current_rfc3339_utc();
  manifest.compile_ms = compile_ms;
  std::string manifest_err;
  if (!write_text_atomic(paths.manifest_path, coreai_manifest_to_json(manifest).dump(2), &manifest_err)) {
    if (handle != nullptr) ghostane_coreai_release(handle);
    if (error) *error = manifest_err;
    return false;
  }
  if (out) {
    out->handle = handle;
    out->initial_state = force_rebuild ? CoreAiBucketState::kInvalid : initial_state;
    out->decision = force_rebuild ? "invalid" : (initial_state == CoreAiBucketState::kMissing ? "miss" : "invalid");
    out->action = "specialize";
    out->reason = force_rebuild ? "explicit rebuild" : initial_reason;
    out->aimodel_bytes = aimodel_bytes;
    out->compiled_at = manifest.compiled_at;
    out->compile_ms = compile_ms;
    out->converter_invoked = true;
    out->specialize_invoked = true;
  }
  std::fprintf(stderr, "%s: coreai ready: bucket=%zu state=cached bytes=%llu compile_ms=%lld\n",
               "ghost-ane-embed", bucket.tokens, static_cast<unsigned long long>(aimodel_bytes),
               static_cast<long long>(compile_ms));
  return true;
}

bool coreai_clear_bucket(const std::string &cache_dir,
                         const CoreMlSourceFingerprint &source_fingerprint,
                         const std::string &source_dtype,
                         const GemmaTextBucket &bucket,
                         CoreAiBucketReport *out_report,
                         std::string *error) {
  const std::string key = compute_coreai_cache_key(source_fingerprint, bucket, source_dtype);
  const CoreAiCachePaths paths = coreai_cache_paths(cache_dir, key, bucket);
  if (out_report) {
    *out_report = CoreAiBucketReport{};
    out_report->tokens = bucket.tokens;
    out_report->state = CoreAiBucketState::kMissing;
  }
  std::error_code ec;
  if (!fs::is_directory(paths.root_dir, ec) || ec) {
    return true;
  }
  ScopedFileLock lock;
  if (!lock.lock(paths.lock_path, error)) return false;

  if (fs::exists(paths.aimodel_path, ec) && !ec) {
    if (coreai_runtime_supported()) {
      char del_err[512] = {};
      const int32_t rc = ghostane_coreai_delete_entries(paths.aimodel_path.c_str(), del_err,
                                                        static_cast<int32_t>(sizeof(del_err)));
      if (rc != GHOSTANE_COREAI_OK && rc != GHOSTANE_COREAI_UNSUPPORTED) {
        if (error) *error = "cannot delete Core AI cache entry for bucket " + std::to_string(bucket.tokens) + ": " + del_err;
        return false;
      }
    }
  }
  if (!safe_remove_entry_dir(paths, error)) return false;
  std::fprintf(stderr, "%s: coreai clear: bucket=%zu state=missing\n",
               "ghost-ane-embed", bucket.tokens);
  return true;
}

int run_coreai_cache_command(CoreAiCacheAction action,
                             const std::string &model_path,
                             const std::string &cli_cache_dir,
                             std::size_t requested_ctx) {
  const auto public_error = [](const std::string &message) {
    return message.find('/') == std::string::npos ? message.c_str() : "operation failed (local path omitted)";
  };
  const bool supported = coreai_runtime_supported();
  std::vector<GemmaTextBucket> buckets;
  std::size_t ctx_limit = 0;
  std::string err;
  if (!select_coreai_buckets(requested_ctx, &buckets, &ctx_limit, &err)) {
    std::fprintf(stderr, "ghost-ane-embed: coreai-cache: %s\n", public_error(err));
    return 2;
  }
  if (model_path.empty() || model_path.front() != '/') {
    std::fprintf(stderr, "ghost-ane-embed: coreai-cache: --model must be an absolute GGUF file path\n");
    return 2;
  }
  if (!looks_like_gemma_gguf_file(model_path)) {
    std::fprintf(stderr, "ghost-ane-embed: coreai-cache: model is not a GGUF file\n");
    return 1;
  }
  if (!validate_gemma_gguf_file(model_path, &err)) {
    std::fprintf(stderr, "ghost-ane-embed: coreai-cache: %s\n", public_error(err));
    return 1;
  }
  std::string source_dtype;
  if (!gemma_gguf_source_dtype(model_path, &source_dtype, &err)) {
    std::fprintf(stderr, "ghost-ane-embed: coreai-cache: %s\n", public_error(err));
    return 1;
  }
  CoreAiCacheCommandReport report;
  if (!supported || source_dtype != kCoreAiF16GgufSourceDtype) {
    report.supported = false;
    for (const GemmaTextBucket &b : buckets) {
      CoreAiBucketReport br;
      br.tokens = b.tokens;
      br.state = CoreAiBucketState::kUnknown;
      report.buckets.push_back(std::move(br));
    }
    std::fprintf(stderr, "ghost-ane-embed: coreai-cache: unsupported (%s)\n",
                 !supported ? "requires macOS 27+ with Core AI" : "only f16-gguf is supported");
    std::printf("%s\n", coreai_cache_report_to_json(report).dump(-1).c_str());
    std::fflush(stdout);
    return action == CoreAiCacheAction::kStatus ? 0 : 1;
  }

  // Compute source fingerprint ONCE across all buckets.
  CoreMlSourceFingerprint source_fingerprint;
  if (!compute_gemma_gguf_source_fingerprint(model_path, &source_fingerprint, &err)) {
    std::fprintf(stderr, "ghost-ane-embed: coreai-cache: %s\n", public_error(err));
    return 1;
  }
  const std::string cache_dir = cache_dir_from_env_or_default(cli_cache_dir);
  CoreAiConverterResolution converter;
  std::string conv_err;
  if (!resolve_coreai_converter(&converter, &conv_err)) {
    if (action == CoreAiCacheAction::kPrepare || action == CoreAiCacheAction::kRebuild) {
      std::fprintf(stderr, "ghost-ane-embed: coreai-cache: %s\n", public_error(conv_err));
      return 1;
    }
    std::fprintf(stderr, "ghost-ane-embed: coreai-cache: warning: %s\n", public_error(conv_err));
  }

  report.supported = true;
  bool failed = false;
  std::fprintf(stderr, "ghost-ane-embed: coreai-cache: action=%s ctx_size=%zu buckets=%zu\n",
               coreai_cache_action_name(action), ctx_limit, buckets.size());
  for (const GemmaTextBucket &bucket : buckets) {
    if (action == CoreAiCacheAction::kStatus) {
      CoreAiBucketReport br = coreai_inspect_bucket(cache_dir, source_fingerprint, source_dtype, bucket, converter, true);
      std::fprintf(stderr, "ghost-ane-embed: coreai-cache: bucket=%zu state=%s\n",
                   bucket.tokens, coreai_bucket_state_name(br.state));
      report.buckets.push_back(std::move(br));
    } else if (action == CoreAiCacheAction::kPrepare || action == CoreAiCacheAction::kRebuild) {
      CoreAiLoadResult res;
      std::string bucket_err;
      if (!coreai_prepare_and_load_bucket(cache_dir, model_path, source_fingerprint, source_dtype,
                                          bucket, converter, action == CoreAiCacheAction::kRebuild,
                                          false, &res, &bucket_err)) {
        std::fprintf(stderr, "ghost-ane-embed: coreai-cache: bucket=%zu failed: %s\n",
                     bucket.tokens, public_error(bucket_err));
        CoreAiBucketReport br = coreai_inspect_bucket(cache_dir, source_fingerprint, source_dtype, bucket, converter, false);
        report.buckets.push_back(std::move(br));
        failed = true;
        break;
      }
      CoreAiBucketReport br;
      br.tokens = bucket.tokens;
      br.state = CoreAiBucketState::kCached;
      br.has_bytes = entry_bytes(res.paths.entry_dir, &br.bytes);
      br.compiled_at = res.compiled_at;
      br.has_compile_ms = true;
      br.compile_ms = res.compile_ms;
      report.buckets.push_back(std::move(br));
    } else if (action == CoreAiCacheAction::kClear) {
      CoreAiBucketReport br;
      std::string clear_err;
      if (!coreai_clear_bucket(cache_dir, source_fingerprint, source_dtype, bucket, &br, &clear_err)) {
        std::fprintf(stderr, "ghost-ane-embed: coreai-cache: bucket=%zu clear failed: %s\n",
                     bucket.tokens, public_error(clear_err));
        br.tokens = bucket.tokens;
        br.state = CoreAiBucketState::kUnknown;
        failed = true;
      }
      report.buckets.push_back(std::move(br));
    }
  }
  std::printf("%s\n", coreai_cache_report_to_json(report).dump(-1).c_str());
  std::fflush(stdout);
  return failed ? 1 : 0;
}

}  // namespace ghostane
