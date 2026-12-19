// Black-box acceptance tests for T18b MLX NVFP4 quantized EmbeddingGemma 2
// import (FP4 E2M1 elements, FP8 E4M3FN group scales per group_size=16, optional
// F32 scalar global_scale tensor, no biases, mixed affine/mxfp4/mxfp8/false
// high-precision overrides): real ghost-ane-embed process, HTTP endpoints,
// per-source CPU FP32 dequantized references, native conversion report/module
// scale checks, content-addressed cache, requested_quant isolation, source
// preservation and rejection diagnostics. Skipped (exit 77) when no NVFP4
// sources manifest is set.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "json.h"
#include "json_dom.h"
#include "wemm_weights.h"

extern char **environ;
namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool write_file(const std::string &path, const std::string &content) {
  std::error_code ec;
  fs::create_directories(fs::path(path).parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
  return static_cast<bool>(out);
}

std::string make_temp_dir(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return std::string(created);
}

std::string make_temp_path(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  const int fd = ::mkstemp(buffer.data());
  if (fd < 0) {
    std::perror("mkstemp");
    std::exit(2);
  }
  ::close(fd);
  return std::string(buffer.data());
}

struct FileState {
  std::uint64_t inode = 0;
  long long mtime_ns = 0;
  std::uint64_t bytes = 0;
  std::string sha256;
  bool operator==(const FileState &other) const {
    return inode == other.inode && mtime_ns == other.mtime_ns && bytes == other.bytes && sha256 == other.sha256;
  }
};

std::map<std::string, FileState> snapshot_tree(const std::string &root) {
  std::map<std::string, FileState> snapshot;
  std::error_code ec;
  const fs::path base(root);
  if (!fs::is_directory(base, ec)) return snapshot;
  for (fs::recursive_directory_iterator it(base, ec), end; !ec && it != end; it.increment(ec)) {
    const fs::file_status status = it->symlink_status(ec);
    if (ec || !fs::is_regular_file(status)) continue;
    const std::string relative = it->path().lexically_relative(base).generic_string();
    struct stat st {};
    if (::stat(it->path().c_str(), &st) != 0) continue;
    FileState state;
    state.inode = static_cast<std::uint64_t>(st.st_ino);
    state.mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
    state.bytes = static_cast<std::uint64_t>(st.st_size);
    try {
      state.sha256 = ghostane::sha256_file(it->path().string());
    } catch (...) {
      state.sha256 = "<unreadable>";
    }
    snapshot.emplace(relative, std::move(state));
  }
  return snapshot;
}

std::vector<std::string> build_env(const std::string &home, const std::string &tmpdir) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("HOME=", 0) == 0 || entry.rfind("CFFIXED_USER_HOME=", 0) == 0 ||
        entry.rfind("TMPDIR=", 0) == 0 || entry.rfind("GHOST_ANE_EMBED_CACHE_DIR=", 0) == 0) {
      continue;
    }
    env.push_back(entry);
  }
  env.push_back("HOME=" + home);
  env.push_back("CFFIXED_USER_HOME=" + home);
  env.push_back("TMPDIR=" + tmpdir);
  return env;
}

struct Child {
  pid_t pid = -1;
  std::string output_path;
};

Child spawn_child(const std::string &exe, const std::vector<std::string> &args,
                  const std::vector<std::string> &env) {
  Child child;
  child.output_path = make_temp_path("ghostane-t17-log");
  const int out_fd = ::open(child.output_path.c_str(), O_WRONLY | O_TRUNC);
  if (out_fd < 0) {
    std::perror("open");
    std::exit(2);
  }
  std::vector<std::string> storage;
  storage.push_back(exe);
  storage.insert(storage.end(), args.begin(), args.end());
  std::vector<char *> argv;
  for (std::string &value : storage) argv.push_back(value.data());
  argv.push_back(nullptr);
  std::vector<std::string> env_storage = env;
  std::vector<char *> envp;
  for (std::string &value : env_storage) envp.push_back(value.data());
  envp.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDERR_FILENO);
  posix_spawn_file_actions_addclose(&actions, out_fd);
  const int rc = posix_spawn(&child.pid, exe.c_str(), &actions, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  ::close(out_fd);
  if (rc != 0) {
    std::fprintf(stderr, "cannot spawn %s: %s\n", exe.c_str(), std::strerror(rc));
    std::exit(2);
  }
  return child;
}

int wait_for_exit(pid_t pid, int timeout_ms) {
  constexpr int kStepMs = 20;
  int waited = 0;
  int status = 0;
  for (;;) {
    const pid_t result = ::waitpid(pid, &status, WNOHANG);
    if (result == pid) return status;
    if (result < 0 && errno != EINTR) return -1;
    if (waited >= timeout_ms) {
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &status, 0);
      return status;
    }
    ::usleep(kStepMs * 1000);
    waited += kStepMs;
  }
}

int stop_child(Child &child) {
  if (child.pid <= 0) return -1;
  ::kill(child.pid, SIGTERM);
  const int status = wait_for_exit(child.pid, 20000);
  child.pid = -1;
  return status;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }
bool exited_nonzero(int status) { return WIFEXITED(status) && WEXITSTATUS(status) != 0; }

std::uint16_t reserve_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    std::perror("bind");
    std::exit(2);
  }
  socklen_t length = sizeof(addr);
  ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &length);
  const std::uint16_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

bool try_connect(std::uint16_t port, int timeout_ms) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;
  ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  bool connected = false;
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    connected = true;
  } else if (errno == EINPROGRESS) {
    pollfd descriptor{fd, POLLOUT, 0};
    if (::poll(&descriptor, 1, timeout_ms) > 0) {
      int error = 0;
      socklen_t length = sizeof(error);
      ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &length);
      connected = error == 0;
    }
  }
  ::close(fd);
  return connected;
}

struct HttpResult {
  bool connected = false;
  int status = 0;
  std::string body;
};

HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{180, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(sockaddr)) == 0) {
    result.connected = true;
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (method == "POST") {
      request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    request += "\r\n";
    request += body;
    std::size_t sent = 0;
    while (sent < request.size()) {
      const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, 0);
      if (n <= 0) break;
      sent += static_cast<std::size_t>(n);
    }
    std::string raw;
    char buffer[16384];
    for (;;) {
      const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
      if (n <= 0) break;
      raw.append(buffer, static_cast<std::size_t>(n));
    }
    const std::size_t header_end = raw.find("\r\n\r\n");
    if (header_end != std::string::npos) {
      const std::string header = raw.substr(0, header_end);
      const std::size_t space = header.find(' ');
      if (header.rfind("HTTP/1.", 0) == 0 && space != std::string::npos) {
        result.status = std::atoi(header.c_str() + space + 1);
      }
      result.body = raw.substr(header_end + 4);
    }
  }
  ::close(fd);
  return result;
}

std::vector<double> json_numbers(const ghostane::json::Value &value, bool *ok) {
  std::vector<double> out;
  *ok = value.type == ghostane::json::Value::Type::Array;
  if (!*ok) return out;
  for (const auto &item : value.array) {
    if (item.type != ghostane::json::Value::Type::Number) {
      *ok = false;
      return {};
    }
    out.push_back(item.number);
  }
  return out;
}

double l2_norm(const std::vector<double> &values) {
  double sum = 0.0;
  for (double x : values) sum += x * x;
  return std::sqrt(sum);
}

double cosine(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na <= 0.0 || nb <= 0.0) return -2.0;
  return dot / std::sqrt(na * nb);
}

struct EmbedReply {
  int status = 0;
  std::vector<double> embedding;
  std::string model;
  int dimensions = 0;
  int prompt_tokens = 0;
  bool valid = false;
};

EmbedReply request_embedding(std::uint16_t port, const std::string &input, int dimensions = 0) {
  EmbedReply reply;
  std::string body = "{\"input\":" + ghostane::json::quote(input) + ",\"model\":\"embeddinggemma-2\",\"encoding_format\":\"float\"";
  if (dimensions != 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  const HttpResult http = http_request(port, "POST", "/v1/embeddings", body);
  reply.status = http.status;
  if (http.status != 200) return reply;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root.has_value()) return reply;
  if (const auto *model = root->find("model")) reply.model = model->string;
  if (const auto *dims = root->find("dimensions"); dims && dims->type == ghostane::json::Value::Type::Number) {
    reply.dimensions = static_cast<int>(dims->integer);
  }
  if (const auto *usage = root->find("usage")) {
    if (const auto *pt = usage->find("prompt_tokens"); pt && pt->type == ghostane::json::Value::Type::Number) {
      reply.prompt_tokens = static_cast<int>(pt->integer);
    }
  }
  const auto *data = root->find("data");
  if (!data || data->array.size() != 1) return reply;
  const auto *embedding = data->array[0].find("embedding");
  if (!embedding) return reply;
  bool ok = false;
  reply.embedding = json_numbers(*embedding, &ok);
  const int expected = dimensions == 0 ? 768 : dimensions;
  reply.valid = ok && reply.embedding.size() == static_cast<std::size_t>(expected);
  return reply;
}

struct Service {
  Child child;
  std::uint16_t port = 0;
};

struct RunResult {
  bool ready = false;
  bool saw_loading = false;
  bool exited_early = false;
  int exit_status = -1;
  double ready_ms = 0.0;
  std::string log;
};

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir, const std::vector<std::string> &extra_args = {}) {
  Service service;
  service.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                   std::to_string(service.port), "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, args, build_env(home_dir, home_dir));
  return service;
}

RunResult wait_ready(Service &service, int timeout_ms) {
  RunResult result;
  const auto started = std::chrono::steady_clock::now();
  bool connected = false;
  auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  };
  while (elapsed_ms() < timeout_ms) {
    if (try_connect(service.port, 50)) {
      connected = true;
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) {
      result.exited_early = true;
      result.exit_status = status;
      service.child.pid = -1;
      result.log = read_file(service.child.output_path);
      return result;
    }
    ::usleep(10000);
  }
  if (!connected) {
    result.log = read_file(service.child.output_path);
    return result;
  }
  while (elapsed_ms() < timeout_ms) {
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    if (health.status == 503 && has(health.body, "loading")) result.saw_loading = true;
    if (health.status == 200 && has(health.body, "ok")) {
      result.ready = true;
      result.ready_ms = elapsed_ms();
      // The server flips /health to 200 just before it emits the remaining
      // ready/ane-quant log lines; wait for the terminal log marker so log
      // assertions observe the complete startup record instead of racing.
      const auto log_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
      do {
        result.log = read_file(service.child.output_path);
        if (has(result.log, "embedding engine ready:") && has(result.log, "ane quant:")) break;
        ::usleep(10000);
      } while (std::chrono::steady_clock::now() < log_deadline);
      return result;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) {
      result.exited_early = true;
      result.exit_status = status;
      service.child.pid = -1;
      result.log = read_file(service.child.output_path);
      return result;
    }
    ::usleep(20000);
  }
  result.log = read_file(service.child.output_path);
  return result;
}

bool stop_service(Service &service, RunResult &run) {
  const int status = stop_child(service.child);
  run.exit_status = status;
  if (run.log.empty()) run.log = read_file(service.child.output_path);
  ::unlink(service.child.output_path.c_str());
  return exited_ok(status);
}

std::string find_log_line(const std::string &log, const std::string &needle) {
  std::size_t start = 0;
  while (start < log.size()) {
    std::size_t end = log.find('\n', start);
    if (end == std::string::npos) end = log.size();
    const std::string line = log.substr(start, end - start);
    if (has(line, needle)) return line;
    start = end + 1;
  }
  return {};
}

std::string field(const std::string &line, const std::string &key) {
  const std::string needle = " " + key + "=";
  const std::size_t position = line.find(needle);
  if (position == std::string::npos) return "";
  const std::size_t value_start = position + needle.size();
  const std::size_t value_end = line.find(' ', value_start);
  return line.substr(value_start, value_end == std::string::npos ? std::string::npos : value_end - value_start);
}

double number_field(const std::string &line, const std::string &key) {
  const std::string value = field(line, key);
  if (value.empty()) return -1.0;
  try {
    return std::stod(value);
  } catch (...) {
    return -1.0;
  }
}

std::string jstr(const ghostane::Json &object, const char *key) {
  const ghostane::Json *value = object.find(key);
  return value != nullptr && value->is_string() ? value->as_string() : std::string();
}

long long jint(const ghostane::Json &object, const char *key) {
  const ghostane::Json *value = object.find(key);
  return value != nullptr && value->is_number() ? static_cast<long long>(value->as_number()) : -999;
}

const ghostane::Json *jarr(const ghostane::Json &object, const char *key) {
  const ghostane::Json *value = object.find(key);
  return value != nullptr && value->is_array() ? value : nullptr;
}

std::vector<long long> int_vec(const ghostane::Json *array) {
  std::vector<long long> out;
  if (array == nullptr || !array->is_array()) return out;
  for (const auto &item : array->as_array()) {
    if (!item.is_number()) return {};
    out.push_back(static_cast<long long>(item.as_number()));
  }
  return out;
}

struct RefCase {
  std::string id;
  std::string input;
  std::vector<double> embedding;
  int token_count = 0;
  double official_cosine = 0.0;
};

struct RefSource {
  std::string name;
  std::string source_dtype;
  double cosine_min = 0.995;
  ghostane::Json schemes;
  std::vector<RefCase> cases;
};

struct ManifestModule {
  std::string module;
  int bits = 0;
  int group_size = 0;
  std::string mode;
  bool override_listed = false;
  bool has_biases = false;
  bool has_global_scale = false;
  std::string scale_encoding;
  std::vector<long long> weight_shape;
  std::vector<long long> scales_shape;
  std::vector<long long> biases_shape;
  std::string weight_dtype, scales_dtype, biases_dtype;
};

struct SourceSpec {
  std::string name;
  std::string path;
  std::string expected_dtype;
  std::uint64_t config_bytes = 0, model_bytes = 0, tokenizer_bytes = 0;
  std::string config_sha, model_sha, tokenizer_sha;
  int quantized_count = 0;
  int affine_count = 0;
  int mxfp_count = 0;
  int nvfp4_count = 0;
  int nvfp4_global_scale_count = 0;
  int tensor_count = 0;
  std::vector<ManifestModule> modules;
  std::vector<std::string> disabled_modules;
  ghostane::Json schemes = ghostane::Json::object();
};

bool jbool(const ghostane::Json &object, const char *key, bool fallback) {
  const ghostane::Json *value = object.find(key);
  return value != nullptr && value->is_bool() ? value->as_bool() : fallback;
}

bool load_manifest(const std::string &path, std::vector<SourceSpec> *out) {
  ghostane::Json root;
  try {
    root = ghostane::Json::parse(read_file(path));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "cannot parse manifest %s: %s\n", path.c_str(), e.what());
    return false;
  }
  const ghostane::Json *sources = jarr(root, "sources");
  if (sources == nullptr) return false;
  for (const auto &item : sources->as_array()) {
    SourceSpec spec;
    spec.name = jstr(item, "name");
    spec.path = jstr(item, "path");
    spec.expected_dtype = jstr(item, "expected_source_dtype");
    spec.quantized_count = static_cast<int>(jint(item, "quantized_module_count"));
    spec.tensor_count = static_cast<int>(jint(item, "tensor_count"));
    const ghostane::Json *schemes = item.find("schemes");
    if (schemes != nullptr && schemes->is_object()) spec.schemes = *schemes;
    const ghostane::Json *files = item.find("files");
    if (files == nullptr) return false;
    const ghostane::Json *config = files->find("config.json");
    const ghostane::Json *model = files->find("model.safetensors");
    const ghostane::Json *tokenizer = files->find("tokenizer.json");
    if (!config || !model || !tokenizer) return false;
    spec.config_sha = jstr(*config, "sha256");
    spec.model_sha = jstr(*model, "sha256");
    spec.tokenizer_sha = jstr(*tokenizer, "sha256");
    spec.config_bytes = static_cast<std::uint64_t>(jint(*config, "bytes"));
    spec.model_bytes = static_cast<std::uint64_t>(jint(*model, "bytes"));
    spec.tokenizer_bytes = static_cast<std::uint64_t>(jint(*tokenizer, "bytes"));
    const ghostane::Json *modules = jarr(item, "quantized_modules");
    if (modules == nullptr) return false;
    for (const auto &m : modules->as_array()) {
      ManifestModule mm;
      mm.module = jstr(m, "module");
      mm.bits = static_cast<int>(jint(m, "bits"));
      mm.group_size = static_cast<int>(jint(m, "group_size"));
      mm.mode = jstr(m, "mode");
      mm.override_listed = jbool(m, "override", false);
      mm.has_biases = jbool(m, "has_biases", mm.mode == "affine");
      mm.has_global_scale = jbool(m, "has_global_scale", false);
      mm.scale_encoding = jstr(m, "scale_encoding");
      mm.weight_shape = int_vec(m.find("weight_shape"));
      mm.scales_shape = int_vec(m.find("scales_shape"));
      mm.biases_shape = int_vec(m.find("biases_shape"));
      mm.weight_dtype = jstr(m, "weight_dtype");
      mm.scales_dtype = jstr(m, "scales_dtype");
      mm.biases_dtype = jstr(m, "biases_dtype");
      if (mm.mode == "affine") {
        ++spec.affine_count;
      } else if (mm.mode == "nvfp4") {
        ++spec.nvfp4_count;
        if (mm.has_global_scale) ++spec.nvfp4_global_scale_count;
      } else {
        ++spec.mxfp_count;
      }
      spec.modules.push_back(std::move(mm));
    }
    if (const ghostane::Json *hp = jarr(item, "high_precision_weights"); hp != nullptr) {
      for (const auto &w : hp->as_array()) {
        if (w.is_string()) spec.disabled_modules.push_back(w.as_string());
      }
    }
    out->push_back(std::move(spec));
  }
  return !out->empty();
}
bool load_references(const std::string &path, std::map<std::string, RefSource> *out) {
  ghostane::Json root;
  try {
    root = ghostane::Json::parse(read_file(path));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "cannot parse references %s: %s\n", path.c_str(), e.what());
    return false;
  }
  const ghostane::Json *ref = root.find("reference");
  double cosine_min = 0.995;
  if (ref != nullptr) {
    if (const ghostane::Json *cm = ref->find("cosine_min"); cm != nullptr && cm->is_number()) cosine_min = cm->as_number();
  }
  const ghostane::Json *sources = jarr(root, "sources");
  if (sources == nullptr) return false;
  for (const auto &item : sources->as_array()) {
    RefSource source;
    source.name = jstr(item, "name");
    source.source_dtype = jstr(item, "source_dtype");
    source.cosine_min = cosine_min;
    if (const ghostane::Json *schemes = item.find("schemes"); schemes != nullptr) source.schemes = *schemes;
    const ghostane::Json *cases = jarr(item, "cases");
    if (cases == nullptr) return false;
    for (const auto &c : cases->as_array()) {
      RefCase rc;
      rc.id = jstr(c, "id");
      rc.input = jstr(c, "input");
      rc.token_count = static_cast<int>(jint(c, "token_count"));
      if (const ghostane::Json *oc = c.find("official_cosine"); oc != nullptr && oc->is_number()) rc.official_cosine = oc->as_number();
      if (const ghostane::Json *emb = c.find("embedding"); emb != nullptr) {
        for (const auto &v : emb->as_array()) {
          if (!v.is_number()) return false;
          rc.embedding.push_back(v.as_number());
        }
      }
      source.cases.push_back(std::move(rc));
    }
    (*out)[source.name] = std::move(source);
  }
  return !out->empty();
}

struct HeaderInfo {
  ghostane::Json header;
  std::uint64_t data_start = 0;
  std::uint64_t file_size = 0;
};

bool read_safetensors_header(const std::string &path, HeaderInfo *out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::uint64_t header_len = 0;
  in.read(reinterpret_cast<char *>(&header_len), 8);
  if (!in || header_len == 0 || header_len > (1ull << 26)) return false;
  std::string text(static_cast<std::size_t>(header_len), '\0');
  in.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (!in) return false;
  try {
    out->header = ghostane::Json::parse(text);
  } catch (...) {
    return false;
  }
  out->data_start = 8 + header_len;
  std::error_code ec;
  out->file_size = static_cast<std::uint64_t>(fs::file_size(path, ec));
  return !ec;
}

bool check_header_tensor(const HeaderInfo &info, const std::string &name, const std::string &dtype,
                         const std::vector<long long> &shape) {
  const ghostane::Json *entry = info.header.find(name);
  if (entry == nullptr) return false;
  if (jstr(*entry, "dtype") != dtype) return false;
  if (int_vec(entry->find("shape")) != shape) return false;
  const ghostane::Json *offsets = jarr(*entry, "data_offsets");
  if (offsets == nullptr || offsets->as_array().size() != 2) return false;
  const long long start = static_cast<long long>(offsets->as_array()[0].as_number());
  const long long end = static_cast<long long>(offsets->as_array()[1].as_number());
  return start >= 0 && end >= start && info.data_start + static_cast<std::uint64_t>(end) <= info.file_size;
}

std::string sha256_source_tensor(const HeaderInfo &info, const std::string &path, const std::string &name) {
  const ghostane::Json *entry = info.header.find(name);
  if (entry == nullptr) return {};
  const ghostane::Json *offsets = jarr(*entry, "data_offsets");
  if (offsets == nullptr || offsets->as_array().size() != 2) return {};
  const std::uint64_t start = info.data_start + static_cast<std::uint64_t>(offsets->as_array()[0].as_number());
  const std::uint64_t end = info.data_start + static_cast<std::uint64_t>(offsets->as_array()[1].as_number());
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  in.seekg(static_cast<std::streamoff>(start));
  std::string data(static_cast<std::size_t>(end - start), '\0');
  in.read(data.data(), static_cast<std::streamsize>(data.size()));
  if (!in) return {};
  return ghostane::sha256_bytes(data);
}

bool verify_embedding_against_reference(std::uint16_t port, const RefSource &reference, const std::string &label,
                                        std::vector<double> *first_vector) {
  bool all_ok = true;
  bool all_finite = true;
  double min_cos = 1.0;
  double min_official = 1.0;
  for (const RefCase &c : reference.cases) {
    const EmbedReply reply = request_embedding(port, c.input);
    bool finite = reply.valid;
    for (double value : reply.embedding) finite = finite && std::isfinite(value);
    const double norm = l2_norm(reply.embedding);
    const double cos = cosine(reply.embedding, c.embedding);
    min_cos = std::min(min_cos, cos);
    min_official = std::min(min_official, c.official_cosine);
    all_finite = all_finite && finite;
    const bool ok = reply.status == 200 && reply.valid && finite && reply.model == "embeddinggemma-2" &&
                     std::fabs(norm - 1.0) <= 0.005 && cos >= reference.cosine_min &&
                     reply.prompt_tokens == c.token_count;
    if (!ok) {
      std::printf("  %s case %s failed: status=%d valid=%d finite=%d norm=%.9f cos=%.9f tokens=%d/%d\n",
                  label.c_str(), c.id.c_str(), reply.status, reply.valid, finite, norm, cos, reply.prompt_tokens,
                  c.token_count);
      all_ok = false;
    }
    if (first_vector != nullptr && first_vector->empty()) *first_vector = reply.embedding;
  }
  check(all_ok, label + ": all " + std::to_string(reference.cases.size()) +
                    " cases finite, L2-normalized, token counts exact, cosine >= " +
                    std::to_string(reference.cosine_min) + " vs same-source CPU FP32 dequantized reference (min " +
                    std::to_string(min_cos) + "); min official high-precision cosine " + std::to_string(min_official));
  check(all_finite, label + ": all native embedding values finite");
  return all_ok;
}

bool verify_mrl(std::uint16_t port, const RefSource &reference, const std::string &label) {
  std::map<int, double> min_cos;
  bool all_finite = true;
  bool all_norm = true;
  bool all_size = true;
  for (const RefCase &c : reference.cases) {
    for (const int dim : {128, 256, 512, 768}) {
      std::vector<double> sliced(c.embedding.begin(), c.embedding.begin() + dim);
      const double norm = l2_norm(sliced);
      for (double &v : sliced) v /= norm;
      const EmbedReply reply = request_embedding(port, c.input, dim);
      bool finite = reply.valid;
      for (double value : reply.embedding) finite = finite && std::isfinite(value);
      const double norm_reply = l2_norm(reply.embedding);
      const double cos = cosine(reply.embedding, sliced);
      min_cos[dim] = min_cos.count(dim) == 0 ? cos : std::min(min_cos[dim], cos);
      all_finite = all_finite && finite;
      all_norm = all_norm && std::fabs(norm_reply - 1.0) <= 0.005;
      all_size = all_size && reply.status == 200 && reply.valid && reply.dimensions == dim &&
                 reply.embedding.size() == static_cast<std::size_t>(dim);
    }
  }
  for (const int dim : {128, 256, 512, 768}) {
    check(min_cos[dim] >= reference.cosine_min, label + ": MRL dimensions " + std::to_string(dim) +
                                                     " cosine >= " + std::to_string(reference.cosine_min) +
                                                     " vs normalized dequantized FP32 reference (min " +
                                                     std::to_string(min_cos[dim]) + ")");
  }
  check(all_size, label + ": all MRL replies echo the requested dimensions and vector length");
  check(all_finite, label + ": all MRL embedding values finite");
  check(all_norm, label + ": all MRL embeddings L2-normalized after renormalization");
  return all_size && all_finite && all_norm && min_cos[128] >= reference.cosine_min &&
         min_cos[256] >= reference.cosine_min && min_cos[512] >= reference.cosine_min &&
         min_cos[768] >= reference.cosine_min;
}

void test_props(std::uint16_t port, const std::string &source_dtype, const std::string &requested_quant) {
  std::printf("\n[HTTP metadata: /health, /props, /v1/models]\n");
  const HttpResult health = http_request(port, "GET", "/health", "");
  check(health.status == 200 && has(health.body, "\"status\":\"ok\""), "/health returns 200 ok once loaded");
  const HttpResult props = http_request(port, "GET", "/props", "");
  check(props.status == 200, "/props returns 200");
  std::string props_error;
  const auto root = ghostane::json::parse(props.body, &props_error);
  check(root.has_value(), "/props body is valid JSON");
  if (!root.has_value()) return;
  check(root->find("id") && root->find("id")->string == "embeddinggemma-2", "/props reports model id embeddinggemma-2");
  check(root->find("function") && root->find("function")->string == "embed_64", "/props reports function embed_64");
  check(root->find("bucket_tokens") && root->find("bucket_tokens")->integer == 64, "/props reports 64-token bucket");
  check(root->find("profile") && root->find("profile")->string == "fp16" &&
            root->find("effective_profile") && root->find("effective_profile")->string == "fp16",
        "/props reports actual profile/effective_profile fp16");
  check(root->find("compute_units") && root->find("compute_units")->string == "cpuAndNeuralEngine",
        "/props reports cpuAndNeuralEngine");
  check(root->find("output_dimensions") && root->find("output_dimensions")->integer == 768,
        "/props reports 768 dimensions");
  check(root->find("requested_quant") && root->find("requested_quant")->string == requested_quant,
        "/props reports requested_quant=" + requested_quant);
  check(root->find("source_dtype") && root->find("source_dtype")->string == source_dtype,
        "/props reports actual source_dtype=" + source_dtype);
  if (const auto *wc = root->find("weight_conversion"); wc != nullptr) {
    check(wc->string == source_dtype + "-to-coreml-fp16+bf16-embedding-table",
          "/props reports weight_conversion=" + source_dtype + "-to-coreml-fp16+bf16-embedding-table");
  } else {
    check(false, "/props reports weight_conversion");
  }
  const HttpResult models = http_request(port, "GET", "/v1/models", "");
  bool models_ok = models.status == 200 && has(models.body, "\"object\":\"list\"") &&
                   has(models.body, "embeddinggemma-2") && has(models.body, "\"source_dtype\":\"" + source_dtype + "\"") &&
                   has(models.body, "\"requested_quant\":\"" + requested_quant + "\"");
  check(models_ok, "/v1/models lists embeddinggemma-2 with source_dtype and requested_quant");
}

struct DerivedConfig {
  ghostane::Json config;
  bool ok = false;
};

bool load_base_config(const SourceSpec &spec, ghostane::Json *out) {
  try {
    *out = ghostane::Json::parse(read_file(spec.path + "/config.json"));
  } catch (...) {
    return false;
  }
  return out->is_object();
}

bool write_config_with_rule(const ghostane::Json &base, const std::string &path, int bits, int group_size,
                            const std::string &mode, const std::string &override_module,
                            const ghostane::Json *override_value, bool global_scale = false) {
  ghostane::Json config = base;
  ghostane::Json quantization = ghostane::Json::object();
  quantization.set("group_size", ghostane::Json(group_size));
  quantization.set("bits", ghostane::Json(bits));
  quantization.set("mode", ghostane::Json(mode));
  if (global_scale) quantization.set("global_scale", ghostane::Json(true));
  if (!override_module.empty() && override_value != nullptr) {
    quantization.set(override_module, *override_value);
  }
  config.set("quantization", quantization);
  config.set("quantization_config", quantization);
  return write_file(path, config.dump(2) + "\n");
}

bool erase_header_tensor(ghostane::Json &header, const std::string &name) {
  ghostane::Json rebuilt = ghostane::Json::object();
  bool removed = false;
  for (const auto &entry : header.as_object()) {
    if (entry.first == name) {
      removed = true;
      continue;
    }
    rebuilt.set(entry.first, entry.second);
  }
  header = std::move(rebuilt);
  return removed;
}

struct PayloadPatch {
  std::string tensor;
  std::uint64_t offset = 0;
  std::vector<std::uint8_t> bytes;
};

// Writes a sparse derived safetensors copy carrying a mutated header and optional
// payload byte patches (used only under TMPDIR for rejection diagnostics; the
// read-only source is never modified).
bool write_mutated_header_sparse(const SourceSpec &spec, const std::string &dest,
                                 const std::function<bool(ghostane::Json &)> &mutate,
                                 const std::vector<PayloadPatch> &patches = {}) {
  const std::string path = spec.path + "/model.safetensors";
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::uint64_t header_len = 0;
  in.read(reinterpret_cast<char *>(&header_len), 8);
  if (!in || header_len == 0 || header_len > (1ull << 26)) return false;
  std::string text(static_cast<std::size_t>(header_len), '\0');
  in.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (!in) return false;
  std::error_code ec;
  const std::uint64_t original_size = static_cast<std::uint64_t>(fs::file_size(path, ec));
  if (ec || original_size < 8 + header_len) return false;
  const std::uint64_t payload_size = original_size - 8 - header_len;
  ghostane::Json header;
  try {
    header = ghostane::Json::parse(text);
  } catch (...) {
    return false;
  }
  if (!header.is_object() || !mutate(header)) return false;
  const std::string mutated = header.dump(-1);
  const std::uint64_t new_len = mutated.size();
  const int fd = ::open(dest.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  bool ok = ::write(fd, &new_len, 8) == 8 &&
            ::write(fd, mutated.data(), static_cast<ssize_t>(mutated.size())) == static_cast<ssize_t>(mutated.size()) &&
            ::ftruncate(fd, static_cast<off_t>(8 + new_len + payload_size)) == 0;
  for (const PayloadPatch &patch : patches) {
    if (!ok) break;
    const ghostane::Json *entry = header.find(patch.tensor);
    if (entry == nullptr) {
      ok = false;
      break;
    }
    const ghostane::Json *offsets = jarr(*entry, "data_offsets");
    if (offsets == nullptr || offsets->as_array().size() != 2) {
      ok = false;
      break;
    }
    const std::uint64_t start = 8 + new_len + static_cast<std::uint64_t>(offsets->as_array()[0].as_number());
    ok = ::pwrite(fd, patch.bytes.data(), static_cast<ssize_t>(patch.bytes.size()),
                  static_cast<off_t>(start + patch.offset)) == static_cast<ssize_t>(patch.bytes.size());
  }
  ::close(fd);
  return ok;
}

bool replace_header_tensor_shape(ghostane::Json &header, const std::string &name,
                                 const std::vector<long long> &shape) {
  const ghostane::Json *existing = header.find(name);
  if (existing == nullptr) return false;
  ghostane::Json shape_json = ghostane::Json::array();
  for (const long long dim : shape) shape_json.push(ghostane::Json(static_cast<long long>(dim)));
  ghostane::Json rebuilt = ghostane::Json::object();
  for (const auto &entry : header.as_object()) {
    if (entry.first != name) {
      rebuilt.set(entry.first, entry.second);
      continue;
    }
    ghostane::Json copy = entry.second;
    copy.set("shape", shape_json);
    rebuilt.set(name, std::move(copy));
  }
  header = std::move(rebuilt);
  return true;
}

bool replace_header_tensor_dtype(ghostane::Json &header, const std::string &name, const std::string &dtype) {
  if (header.find(name) == nullptr) return false;
  ghostane::Json rebuilt = ghostane::Json::object();
  for (const auto &entry : header.as_object()) {
    if (entry.first != name) {
      rebuilt.set(entry.first, entry.second);
      continue;
    }
    ghostane::Json copy = entry.second;
    copy.set("dtype", ghostane::Json(dtype));
    rebuilt.set(name, std::move(copy));
  }
  header = std::move(rebuilt);
  return true;
}

bool add_header_tensor(ghostane::Json &header, const std::string &name, const std::string &dtype,
                       const std::vector<long long> &shape, long long start, long long end) {
  if (header.find(name) != nullptr) return false;
  ghostane::Json entry = ghostane::Json::object();
  entry.set("dtype", ghostane::Json(dtype));
  ghostane::Json shape_json = ghostane::Json::array();
  for (const long long dim : shape) shape_json.push(ghostane::Json(static_cast<long long>(dim)));
  entry.set("shape", shape_json);
  ghostane::Json offsets = ghostane::Json::array();
  offsets.push(ghostane::Json(start));
  offsets.push(ghostane::Json(end));
  entry.set("data_offsets", offsets);
  ghostane::Json rebuilt = ghostane::Json::object();
  for (const auto &item : header.as_object()) rebuilt.set(item.first, item.second);
  rebuilt.set(name, std::move(entry));
  header = std::move(rebuilt);
  return true;
}

void verify_rejection(const std::string &exe, const std::vector<SourceSpec> &specs, const std::string &scratch,
                      const std::string &home) {
  std::printf("\n[rejection diagnostics: NVFP4 bits/group/mode/overrides, missing tensors/global_scale, wrong grouping/scales/weight dtype, unexpected biases/global_scale, invalid E4M3FN NaN scale codes, invalid global_scale dtype/shape/value, read-only derived copies]\n");
  const SourceSpec *base = nullptr;
  const SourceSpec *base_gs = nullptr;
  for (const SourceSpec &candidate : specs) {
    if (candidate.name == "uniform-nvfp4-g16" || (base == nullptr && candidate.expected_dtype == "mlx-nvfp4-g16" && candidate.nvfp4_global_scale_count == 0)) base = &candidate;
    if (candidate.name == "uniform-nvfp4-g16-global-scale" || (base_gs == nullptr && candidate.expected_dtype == "mlx-nvfp4-g16" && candidate.quantized_count > 0 && candidate.nvfp4_global_scale_count == candidate.quantized_count)) base_gs = &candidate;
  }
  if (base == nullptr) {
    check(false, "NVFP4 plain base source present for rejection diagnostics");
    return;
  }
  if (base_gs == nullptr) base_gs = base;
  auto run_reject = [&](const std::string &dir, const std::vector<std::string> &needles, const std::string &label) {
    const std::vector<std::string> args = {"-m", dir, "--host", "127.0.0.1", "--port",
                                           std::to_string(reserve_free_port()), "--cache-dir", scratch + "/cache"};
    Child child = spawn_child(exe, args, build_env(home, home));
    const int status = wait_for_exit(child.pid, 60000);
    const std::string log = read_file(child.output_path);
    ::unlink(child.output_path.c_str());
    bool ok = exited_nonzero(status);
    for (const std::string &needle : needles) ok = ok && has(log, needle);
    check(ok, label);
    if (!ok) std::printf("  log: %.1600s\n", log.c_str());
  };
  ghostane::Json base_config;
  ghostane::Json base_gs_config;
  check(load_base_config(*base, &base_config), "NVFP4 plain rejection base config readable");
  check(load_base_config(*base_gs, &base_gs_config), "NVFP4 global-scale rejection base config readable");
  if (!base_config.is_object() || !base_gs_config.is_object()) return;
  HeaderInfo base_header;
  check(read_safetensors_header(base->path + "/model.safetensors", &base_header), "NVFP4 base source safetensors header readable for rejection shape diagnostics");
  auto make_dir_from = [&](const std::string &name, const SourceSpec &source) {
    const std::string dir = scratch + "/" + name;
    fs::create_directories(dir);
    fs::create_symlink(source.path + "/tokenizer.json", dir + "/tokenizer.json");
    fs::create_symlink(source.path + "/model.safetensors", dir + "/model.safetensors");
    return dir;
  };
  auto make_dir = [&](const std::string &name) { return make_dir_from(name, *base); };
  auto make_materialized_dir = [&](const std::string &name, const SourceSpec &source) {
    const std::string dir = scratch + "/" + name;
    fs::create_directories(dir);
    fs::copy_file(source.path + "/config.json", dir + "/config.json");
    fs::permissions(dir + "/config.json", fs::perms::owner_write, fs::perm_options::add);
    fs::copy_file(source.path + "/tokenizer.json", dir + "/tokenizer.json");
    return dir;
  };
  auto override_object = [](int group_size, int bits, const std::string &mode, bool global_scale = false) {
    ghostane::Json value = ghostane::Json::object();
    value.set("group_size", ghostane::Json(group_size));
    value.set("bits", ghostane::Json(bits));
    value.set("mode", ghostane::Json(mode));
    if (global_scale) value.set("global_scale", ghostane::Json(true));
    return value;
  };
  auto shape_fragment = [](const std::vector<long long> &shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
      if (i != 0) text += ", ";
      text += std::to_string(shape[i]);
    }
    return text + "]";
  };
  const std::string down = "language_model.layers.0.mlp.down_proj";
  const std::string embed = "language_model.embed_tokens";
  std::vector<long long> down_weight_shape, down_scales_shape;
  if (const ghostane::Json *we = base_header.header.find(down + ".weight"); we != nullptr) down_weight_shape = int_vec(we->find("shape"));
  if (const ghostane::Json *se = base_header.header.find(down + ".scales"); se != nullptr) down_scales_shape = int_vec(se->find("shape"));
  const bool shapes_known = down_weight_shape.size() == 2 && down_scales_shape.size() == 2 && down_scales_shape[0] == down_weight_shape[0];
  check(shapes_known, "NVFP4 base header carries 2-D packed weight and group-scale shapes for down_proj");

  {
    const std::string dir = make_dir("nvfp4-bits-8");
    check(write_config_with_rule(base_config, dir + "/config.json", 8, 16, "nvfp4", "", nullptr), "nvfp4 bits=8 derived config written");
    run_reject(dir, {"nvfp4", "bits=8", "nvfp4 requires bits=4", "got bits=8"}, "nvfp4 bits=8 rejected naming mode and required bits=4");
  }
  {
    const std::string dir = make_dir("nvfp4-group-32");
    check(write_config_with_rule(base_config, dir + "/config.json", 4, 32, "nvfp4", "", nullptr), "nvfp4 group_size=32 derived config written");
    run_reject(dir, {"nvfp4", "group_size=32", "nvfp4 requires group_size=16", "got group_size=32"}, "nvfp4 group_size=32 rejected naming mode and required group_size=16");
  }
  {
    const std::string dir = make_dir("mode-mxfp3");
    check(write_config_with_rule(base_config, dir + "/config.json", 4, 32, "mxfp3", "", nullptr), "mode=mxfp3 derived config written");
    run_reject(dir, {"mode 'mxfp3'", "supported modes: affine, mxfp4, mxfp8, nvfp4"}, "unknown mode mxfp3 rejected with supported modes including nvfp4");
  }
  {
    const std::string dir = make_dir("unknown-module-override");
    ghostane::Json value(false);
    check(write_config_with_rule(base_config, dir + "/config.json", 4, 16, "nvfp4",
                                 "language_model.layers.0.self_attn.typo_proj", &value),
          "unknown override derived config written");
    run_reject(dir, {"typo_proj", "not an EmbeddingGemma 2 text-trunk quantizable module"},
               "unknown per-module override key rejected under nvfp4");
  }
  {
    const std::string dir = make_dir("override-nvfp4-bits-8");
    const ghostane::Json value = override_object(16, 8, "nvfp4");
    check(write_config_with_rule(base_config, dir + "/config.json", 4, 16, "nvfp4",
                                 "language_model.layers.0.self_attn.q_proj", &value),
          "override nvfp4 bits=8 derived config written");
    run_reject(dir, {"layers.0.self_attn.q_proj", "nvfp4", "bits=4", "got bits=8"},
               "per-module nvfp4 override bits=8 rejected naming module and required bits");
  }
  {
    const std::string dir = make_dir("override-nvfp4-group-32");
    const ghostane::Json value = override_object(32, 4, "nvfp4");
    check(write_config_with_rule(base_config, dir + "/config.json", 4, 16, "nvfp4",
                                 "language_model.layers.0.self_attn.q_proj", &value),
          "override nvfp4 group_size=32 derived config written");
    run_reject(dir, {"layers.0.self_attn.q_proj", "nvfp4", "group_size=16", "got group_size=32"},
               "per-module nvfp4 override group_size=32 rejected naming module and required group_size=16");
  }
  {
    const std::string dir = make_dir("override-affine-global-scale");
    ghostane::Json value = ghostane::Json::object();
    value.set("group_size", ghostane::Json(32));
    value.set("bits", ghostane::Json(4));
    value.set("mode", ghostane::Json("affine"));
    value.set("global_scale", ghostane::Json(true));
    check(write_config_with_rule(base_config, dir + "/config.json", 4, 16, "nvfp4",
                                 "language_model.layers.0.self_attn.q_proj", &value),
          "override affine with global_scale=true derived config written");
    run_reject(dir, {"layers.0.self_attn.q_proj.global_scale", "global_scale=true is only supported for MLX nvfp4"},
               "per-module global_scale=true on affine override rejected naming field");
  }
  {
    const std::string dir = make_dir("missing-tokenizer");
    fs::remove(dir + "/tokenizer.json");
    fs::copy_file(base->path + "/config.json", dir + "/config.json");
    run_reject(dir, {"missing 'tokenizer.json'", "MLX NVFP4 source"}, "missing tokenizer.json rejected with NVFP4 diagnostic");
  }
  {
    const std::string dir = make_dir("missing-model");
    fs::remove(dir + "/model.safetensors");
    fs::copy_file(base->path + "/config.json", dir + "/config.json");
    run_reject(dir, {"missing 'model.safetensors'", "MLX NVFP4 source"}, "missing model.safetensors rejected with NVFP4 diagnostic");
  }
  {
    const std::string dir = make_dir("missing-quantization-config");
    ghostane::Json stripped = ghostane::Json::object();
    for (const auto &entry : base_config.as_object()) {
      if (entry.first == "quantization" || entry.first == "quantization_config") continue;
      stripped.set(entry.first, entry.second);
    }
    check(write_file(dir + "/config.json", stripped.dump(2) + "\n"), "derived config without quantization written");
    run_reject(dir, {"unsupported dtype", "U32", "expected BF16 or F32"},
               "removed MLX quantization config falls back to raw safetensors path and explicitly rejects U32 packed weights");
  }
  auto write_base_config = [&](const std::string &dir) {
    return write_config_with_rule(base_config, dir + "/config.json", 4, 16, "nvfp4", "", nullptr);
  };
  const ghostane::Json down_global_override = override_object(16, 4, "nvfp4", true);
  auto write_down_gs_config = [&](const std::string &dir) {
    return write_config_with_rule(base_config, dir + "/config.json", 4, 16, "nvfp4",
                                  "language_model.layers.0.mlp.down_proj", &down_global_override);
  };
  {
    const std::string dir = make_materialized_dir("missing-scales", *base);
    check(write_base_config(dir), "nvfp4 config for missing-scales written");
    const bool written = write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return erase_header_tensor(h, down + ".scales");
    });
    check(written, "missing-scales derived sparse safetensors written");
    run_reject(dir, {down + ".scales", "missing tensor", down, "group_size=16", "U8 FP8 E4M3FN"},
               "missing nvfp4 .scales tensor rejected naming module, scales tensor and required U8 FP8 E4M3FN group scales");
  }
  {
    const std::string dir = make_materialized_dir("missing-weight", *base);
    check(write_base_config(dir), "nvfp4 config for missing-weight written");
    const bool written = write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return erase_header_tensor(h, down + ".weight");
    });
    check(written, "missing-weight derived sparse safetensors written");
    run_reject(dir, {down + ".weight", "missing tensor", down}, "missing nvfp4 packed .weight tensor rejected naming module");
  }
  {
    const std::string dir = make_dir("missing-global-scale");
    check(write_config_with_rule(base_config, dir + "/config.json", 4, 16, "nvfp4", "", nullptr, true),
          "global_scale=true config over plain source written");
    run_reject(dir, {embed + ".global_scale", "missing tensor", "F32 scalar global_scale", "global_scale=true", embed},
               "missing per-module F32 global_scale tensor rejected naming module and tensor when config enables global_scale");
  }
  if (shapes_known) {
    {
      const std::string dir = make_materialized_dir("wrong-scales-shape-group-32", *base);
      check(write_base_config(dir), "nvfp4 config for wrong-scales-shape written");
      const std::vector<long long> wrong = {down_scales_shape[0], down_scales_shape[1] * 2};
      const bool written = write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
        return replace_header_tensor_shape(h, down + ".scales", wrong);
      });
      check(written, "wrong-scales-shape derived sparse safetensors written");
      run_reject(dir, {down + ".scales", "has shape " + shape_fragment(wrong), "expected " + shape_fragment(down_scales_shape), "group_size=16"},
                 "wrong nvfp4 scales shape (cols/32 grouping) rejected naming actual and expected [rows, cols/16] shape");
    }
    {
      const std::string dir = make_materialized_dir("wrong-weight-shape", *base);
      check(write_base_config(dir), "nvfp4 config for wrong-weight-shape written");
      const std::vector<long long> wrong = {down_weight_shape[0], down_weight_shape[1] * 2};
      const bool written = write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
        return replace_header_tensor_shape(h, down + ".weight", wrong);
      });
      check(written, "wrong-weight-shape derived sparse safetensors written");
      run_reject(dir, {down + ".weight", "has shape " + shape_fragment(wrong), "expected " + shape_fragment(down_weight_shape), "group_size=16"},
                 "wrong nvfp4 packed weight shape rejected naming actual and expected U32 packed shape");
    }
  }
  {
    const std::string dir = make_materialized_dir("wrong-scales-dtype", *base);
    check(write_base_config(dir), "nvfp4 config for wrong-scales-dtype written");
    const bool written = write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return replace_header_tensor_dtype(h, down + ".scales", "F32");
    });
    check(written, "wrong-scales-dtype derived sparse safetensors written");
    run_reject(dir, {down + ".scales", "dtype 'F32'", "expected U8 FP8 E4M3FN", "group_size=16", down},
               "nvfp4 scales dtype F32 rejected naming tensor and expected U8 FP8 E4M3FN group scale bytes");
  }
  {
    const std::string dir = make_materialized_dir("wrong-weight-dtype", *base);
    check(write_base_config(dir), "nvfp4 config for wrong-weight-dtype written");
    const bool written = write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return replace_header_tensor_dtype(h, down + ".weight", "U16");
    });
    check(written, "wrong-weight-dtype derived sparse safetensors written");
    run_reject(dir, {down + ".weight", "U16", "expected U32 packed uint32", down},
               "non-U32 nvfp4 packed weight dtype rejected naming tensor and expected U32");
  }
  {
    const std::string dir = make_materialized_dir("unexpected-biases", *base);
    check(write_base_config(dir), "nvfp4 config for unexpected-biases written");
    check(write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return add_header_tensor(h, down + ".biases", "U8", down_scales_shape, 0, down_scales_shape[0] * down_scales_shape[1]);
    }), "unexpected-biases derived sparse safetensors written");
    run_reject(dir, {down + ".biases", "unexpected tensor", "nvfp4 mode carries no biases", down},
               "unexpected .biases tensor on nvfp4 module rejected naming tensor and no-biases rule");
  }
  {
    const std::string dir = make_materialized_dir("unexpected-global-scale", *base);
    check(write_base_config(dir), "nvfp4 config for unexpected-global-scale written");
    check(write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return add_header_tensor(h, down + ".global_scale", "F32", {}, 0, 4);
    }), "unexpected-global-scale derived sparse safetensors written");
    run_reject(dir, {down + ".global_scale", "unexpected tensor", "does not enable global_scale", down},
               "unexpected .global_scale tensor without config global_scale=true rejected naming tensor");
  }
  {
    const std::string dir = make_materialized_dir("wrong-global-scale-dtype", *base);
    check(write_down_gs_config(dir), "nvfp4 per-module global_scale config for wrong dtype written");
    check(write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return add_header_tensor(h, down + ".global_scale", "F16", {}, 0, 4);
    }), "wrong-global-scale-dtype derived sparse safetensors written");
    run_reject(dir, {down + ".global_scale", "dtype 'F16'", "expected F32 scalar global_scale", down},
               "non-F32 global_scale tensor rejected naming tensor and expected F32 scalar");
  }
  {
    const std::string dir = make_materialized_dir("wrong-global-scale-shape", *base);
    check(write_down_gs_config(dir), "nvfp4 per-module global_scale config for wrong shape written");
    check(write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return add_header_tensor(h, down + ".global_scale", "F32", {1}, 0, 4);
    }), "wrong-global-scale-shape derived sparse safetensors written");
    run_reject(dir, {down + ".global_scale", "has shape [1]", "expected [] scalar F32", down},
               "non-scalar global_scale shape [1] rejected naming tensor and expected [] scalar");
  }
  {
    const std::string dir = make_materialized_dir("invalid-global-scale-nan", *base);
    check(write_down_gs_config(dir), "nvfp4 per-module global_scale config for NaN value written");
    std::vector<PayloadPatch> patches;
    patches.push_back({down + ".global_scale", 0, {0x00, 0x00, 0xC0, 0x7F}});
    check(write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return add_header_tensor(h, down + ".global_scale", "F32", {}, 0, 4);
    }, patches), "NaN global_scale derived sparse safetensors written");
    run_reject(dir, {down + ".global_scale", "finite positive float32 scalar", "nan"},
               "non-finite NaN global_scale value rejected naming tensor");
  }
  {
    const std::string dir = make_materialized_dir("invalid-global-scale-zero", *base);
    check(write_down_gs_config(dir), "nvfp4 per-module global_scale config for zero value written");
    std::vector<PayloadPatch> patches;
    patches.push_back({down + ".global_scale", 0, {0x00, 0x00, 0x00, 0x00}});
    check(write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &h) {
      return add_header_tensor(h, down + ".global_scale", "F32", {}, 0, 4);
    }, patches), "zero global_scale derived sparse safetensors written");
    run_reject(dir, {down + ".global_scale", "finite positive float32 scalar", "(got 0)"},
               "zero global_scale value rejected naming tensor as non-positive");
  }
  {
    const std::string dir = make_materialized_dir("invalid-e4m3fn-nan-7f", *base);
    check(write_base_config(dir), "nvfp4 config for E4M3FN NaN 0x7F written");
    std::vector<PayloadPatch> patches;
    patches.push_back({embed + ".scales", 0, {0x7F}});
    check(write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &) { return true; }, patches),
          "invalid E4M3FN 0x7F scale derived sparse safetensors written");
    run_reject(dir, {embed + ".scales", "E4M3FN NaN scale code 0x7F", "row 0 group 0", embed},
               "E4M3FN 0x7F NaN scale encoding rejected naming module, scales tensor and row/group");
  }
  {
    const std::string dir = make_materialized_dir("invalid-e4m3fn-nan-ff", *base);
    check(write_base_config(dir), "nvfp4 config for E4M3FN NaN 0xFF written");
    std::vector<PayloadPatch> patches;
    patches.push_back({embed + ".scales", 0, {0xFF}});
    check(write_mutated_header_sparse(*base, dir + "/model.safetensors", [&](ghostane::Json &) { return true; }, patches),
          "invalid E4M3FN 0xFF scale derived sparse safetensors written");
    run_reject(dir, {embed + ".scales", "E4M3FN NaN scale code 0xFF", "row 0 group 0", embed},
               "E4M3FN 0xFF NaN scale encoding rejected naming module, scales tensor and row/group");
  }
}

std::string find_new_entry(const std::string &cache, const std::set<std::string> &known) {
  std::error_code ec;
  for (const auto &it : fs::directory_iterator(cache + "/coreml", ec)) {
    const std::string candidate = it.path().string();
    if (it.is_directory() && fs::is_regular_file(it.path() / "manifest.json") && known.count(candidate) == 0) {
      return candidate;
    }
  }
  return {};
}

bool report_matches_modules(const ghostane::Json &report, const SourceSpec &spec, const RefSource &reference) {
  const ghostane::Json *details = report.find("source_details");
  if (details == nullptr || !details->is_object()) return false;
  if (jstr(*details, "format") != "mlx-nvfp4") return false;
  if (jstr(*details, "source_dtype") != spec.expected_dtype) return false;
  if (jint(*details, "quantized_modules") != spec.quantized_count) return false;
  if (jint(*details, "affine_quantized_modules") != spec.affine_count) return false;
  if (jint(*details, "mxfp_quantized_modules") != spec.mxfp_count) return false;
  if (jint(*details, "nvfp4_quantized_modules") != spec.nvfp4_count) return false;
  if (jint(*details, "nvfp4_global_scale_modules") != spec.nvfp4_global_scale_count) return false;
  if (jint(*details, "unquantized_quantizable_modules") != 219 - spec.quantized_count) return false;
  if (jint(*details, "canonical_text_tensors") != 413) return false;
  if (jint(*details, "model_tensors") != 413 + 2 * spec.affine_count + spec.mxfp_count + spec.nvfp4_count +
                                                spec.nvfp4_global_scale_count) return false;
  const ghostane::Json *schemes = details->find("schemes");
  if (schemes == nullptr || !schemes->is_object()) return false;
  if (schemes->as_object().size() != reference.schemes.as_object().size()) return false;
  for (const auto &entry : reference.schemes.as_object()) {
    const ghostane::Json *actual = schemes->find(entry.first);
    if (actual == nullptr || !actual->is_number() || actual->as_int64() != entry.second.as_int64()) return false;
  }
  const ghostane::Json *modules = jarr(*details, "modules");
  if (modules == nullptr || modules->as_array().size() != spec.modules.size()) return false;
  for (const auto &item : modules->as_array()) {
    const std::string module = jstr(item, "module");
    const auto found = std::find_if(spec.modules.begin(), spec.modules.end(),
                                    [&](const ManifestModule &m) { return m.module == module; });
    if (found == spec.modules.end()) return false;
    if (jint(item, "bits") != found->bits || jint(item, "group_size") != found->group_size) return false;
    if (jstr(item, "mode") != found->mode) return false;
    if (int_vec(item.find("weight_shape")) != found->weight_shape) return false;
    if (int_vec(item.find("scales_shape")) != found->scales_shape) return false;
    if (jstr(item, "weight_dtype") != "U32" || jstr(item, "scales_dtype") != found->scales_dtype) return false;
    if (found->mode == "affine") {
      if (int_vec(item.find("biases_shape")) != found->biases_shape) return false;
      if (jstr(item, "biases_dtype") != found->biases_dtype) return false;
    } else if (found->mode == "nvfp4") {
      if (item.find("biases_shape") != nullptr || item.find("biases_dtype") != nullptr) return false;
      if (jstr(item, "scale_encoding") != "e4m3fn" || jbool(item, "has_biases", true)) return false;
      if (jbool(item, "has_global_scale", false) != found->has_global_scale) return false;
      if (found->has_global_scale) {
        if (jstr(item, "global_scale_dtype") != "F32") return false;
        const ghostane::Json *gss = item.find("global_scale_shape");
        if (gss == nullptr || !gss->is_array() || !gss->as_array().empty()) return false;
      } else if (item.find("global_scale_dtype") != nullptr || item.find("global_scale_shape") != nullptr) {
        return false;
      }
    } else {
      if (item.find("biases_shape") != nullptr || item.find("biases_dtype") != nullptr) return false;
      if (jstr(item, "scale_encoding") != "ue8m0" || jbool(item, "has_biases", true)) return false;
    }
  }
  return true;
}
}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <ghost-ane-embed> <mlx-nvfp4-sources-manifest.json> <reference-mlx-nvfp4-cases.json>\n", argv[0]);
    return 2;
  }
  const std::string exe = argv[1];
  const std::string manifest_path = argv[2];
  const std::string reference_path = argv[3];
  if (manifest_path.empty() || !fs::is_regular_file(manifest_path)) {
    std::printf("SKIP: no T18b MLX NVFP4 sources manifest configured\n");
    return 77;
  }
  std::vector<SourceSpec> specs;
  std::map<std::string, RefSource> references;
  if (!load_manifest(manifest_path, &specs) || !load_references(reference_path, &references)) {
    std::fprintf(stderr, "cannot load T18b manifest/reference inputs\n");
    return 2;
  }
  const std::string temp = make_temp_dir("ghostane-t18b-blackbox");
  const std::string home = temp + "/home";
  const std::string cache = temp + "/cache";
  fs::create_directories(home);
  fs::create_directories(temp + "/tmp");
  if (argc >= 5 && std::string(argv[4]) == "--rejections-only") {
    // Fast focused replay of the real-CLI rejection diagnostics for derived
    // copies (used during development; the full run below still executes them).
    verify_rejection(exe, specs, temp + "/rejects", home);
    std::error_code cleanup_ec;
    fs::remove_all(temp, cleanup_ec);
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
  }
  std::printf("[T18b MLX NVFP4 import blackbox] %zu source(s)\n", specs.size());
  std::set<std::string> known_entries;
  std::set<std::string> seen_keys;
  int ran = 0;
  std::string first_entry_dir;
  for (SourceSpec &spec : specs) {
    const auto ref_it = references.find(spec.name);
    if (ref_it == references.end()) {
      check(false, "reference vectors present for source " + spec.name);
      continue;
    }
    const RefSource &reference = ref_it->second;
    if (!fs::is_directory(spec.path)) {
      std::printf("SKIP: source directory absent: %s\n", spec.path.c_str());
      continue;
    }
    ++ran;
    std::printf("\n===== %s: %s (%s) =====\n", spec.name.c_str(), spec.path.c_str(), spec.expected_dtype.c_str());
    const auto before = snapshot_tree(spec.path);
    check(before.size() == 3 && before.count("config.json") && before.count("model.safetensors") &&
              before.count("tokenizer.json"),
          spec.name + ": source snapshot captured (config.json/model.safetensors/tokenizer.json)");
    HeaderInfo header;
    check(read_safetensors_header(spec.path + "/model.safetensors", &header), spec.name + ": source safetensors header readable");
    bool header_modules_ok = true;
    bool module_grouping_ok = true;
    bool header_global_scale_ok = true;
    for (const ManifestModule &m : spec.modules) {
      const bool affine = m.mode == "affine";
      const bool nvfp4 = m.mode == "nvfp4";
      if (affine) {
        module_grouping_ok = module_grouping_ok && m.has_biases && m.biases_shape == m.scales_shape &&
                             !m.biases_dtype.empty() && m.group_size > 0;
      } else {
        if (m.mode == "mxfp4") {
          module_grouping_ok = module_grouping_ok && m.bits == 4 && m.group_size == 32 && m.scale_encoding == "ue8m0";
        } else if (m.mode == "mxfp8") {
          module_grouping_ok = module_grouping_ok && m.bits == 8 && m.group_size == 32 && m.scale_encoding == "ue8m0";
        } else if (m.mode == "nvfp4") {
          module_grouping_ok = module_grouping_ok && m.bits == 4 && m.group_size == 16 && m.scale_encoding == "e4m3fn";
        } else {
          module_grouping_ok = false;
        }
        module_grouping_ok = module_grouping_ok && !m.has_biases && m.scales_dtype == "U8" &&
                             header.header.find(m.module + ".biases") == nullptr;
      }
      if (!check_header_tensor(header, m.module + ".weight", "U32", m.weight_shape) ||
          !check_header_tensor(header, m.module + ".scales", m.scales_dtype, m.scales_shape)) {
        header_modules_ok = false;
      }
      if (affine) {
        if (!check_header_tensor(header, m.module + ".biases", m.biases_dtype, m.biases_shape)) header_modules_ok = false;
      } else if (nvfp4) {
        if (header.header.find(m.module + ".biases") != nullptr) header_modules_ok = false;
        if (m.has_global_scale) {
          if (!check_header_tensor(header, m.module + ".global_scale", "F32", {})) header_global_scale_ok = false;
        } else if (header.header.find(m.module + ".global_scale") != nullptr) {
          header_global_scale_ok = false;
        }
      }
      if (m.weight_shape.size() != 2 || m.scales_shape.size() != 2 || m.scales_shape[0] != m.weight_shape[0] ||
          m.group_size <= 0 || m.bits <= 0) {
        module_grouping_ok = false;
        continue;
      }
      const long long cols = m.weight_shape[1] * 32 / m.bits;
      if (m.weight_shape[1] * 32 % m.bits != 0 || cols != m.scales_shape[1] * m.group_size ||
          cols % m.group_size != 0) {
        module_grouping_ok = false;
      }
    }
    check(header_modules_ok,
          spec.name + ": source header independently matches manifest for every quantized module: U32 packed weight, U8 FP8 E4M3FN scales [rows, cols/16] with no biases for NVFP4, U8 UE8M0 scales for MXFP overrides, BF16 scales/biases for affine overrides");
    check(header_global_scale_ok,
          spec.name + ": source header independently confirms scalar F32 global_scale tensors exactly for NVFP4 modules with config global_scale=true and none for plain NVFP4 modules");
    check(module_grouping_ok,
          spec.name + ": manifest grouping independently verified: nvfp4=bits 4/g16, mxfp4=bits 4/g32, mxfp8=bits 8/g32, one shared scale per group, affine overrides grouped by declared group_size with matching biases shape");

    std::printf("\n[cold conversion + Core ML compile + ANE load]\n");
    Service cold = start_service(exe, spec.path, cache, home);
    RunResult cold_run = wait_ready(cold, 900000);
    check(cold_run.ready, spec.name + ": cold model becomes ready (/health 200 ok)");
    check(cold_run.saw_loading, spec.name + ": /health reports 503 loading while converting/compiling");
    if (!cold_run.ready) {
      std::printf("cold log tail:\n%.4000s\n", cold_run.log.substr(cold_run.log.size() > 4000 ? cold_run.log.size() - 4000 : 0).c_str());
    }
    const std::string cold_cache_line = find_log_line(cold_run.log, "coreml cache decision=");
    check(has(cold_cache_line, "decision=miss") && has(cold_cache_line, "action=compile") &&
              has(cold_cache_line, "compile_calls=1"),
          spec.name + ": cold start records cache miss, compile action and one Core ML compile call");
    check(number_field(cold_cache_line, "compile_ms") > 0.0 && number_field(cold_cache_line, "load_ms") > 0.0,
          spec.name + ": cold start records real compile and load timing");
    const std::string cold_convert_line = find_log_line(cold_run.log, "gemma mlx conversion decision=");
    check(has(cold_convert_line, "decision=generated") && has(cold_convert_line, "calls=1") &&
              has(cold_convert_line, "overflow=0") && has(cold_convert_line, "nonfinite=0") &&
              has(cold_convert_line, "source_dtype=" + spec.expected_dtype) &&
              has(cold_convert_line, "source_model_sha256=" + spec.model_sha) &&
              has(cold_convert_line, "quantized_modules=" + std::to_string(spec.quantized_count)) &&
              has(cold_convert_line, "weight_tensors=412") &&
              has(cold_convert_line, "weight_elements=136784920"),
          spec.name + ": cold start records native MLX NVFP4 conversion, zero overflow/non-finite, dtype, source SHA-256, quantized modules and weight totals");
    check(number_field(cold_convert_line, "conversion_ms") > 0.0, spec.name + ": cold conversion timing recorded");
    const std::string plan_line = find_log_line(cold_run.log, "compute plan: function=embed_64");
    check(has(plan_line, "neural_engine ops=") && has(plan_line, "weight=1.000000"),
          spec.name + ": compute plan assigns the graph to the Neural Engine (weight 1.000000)");
    const std::string ready_line = find_log_line(cold_run.log, "embedding engine ready:");
    check(has(ready_line, "compute_units=cpuAndNeuralEngine") && has(ready_line, "profile=fp16") &&
              has(ready_line, "bucket=64 tokens"),
          spec.name + ": ready log records actual profile/compute units/bucket");
    const std::string quant_line = find_log_line(cold_run.log, "ane quant: requested_quant=");
    check(has(quant_line, "requested_quant=original") && has(quant_line, "source_dtype=" + spec.expected_dtype) &&
              has(quant_line, "effective_profile=fp16") &&
              has(quant_line, "weight_conversion=" + spec.expected_dtype + "-to-coreml-fp16+bf16-embedding-table"),
          spec.name + ": ane quant metadata reports requested_quant, actual source_dtype, effective profile and conversion route");

    const std::string entry_dir = find_new_entry(cache, known_entries);
    check(!entry_dir.empty(), spec.name + ": new content-addressed cache entry with manifest exists under <cache>/coreml");
    known_entries.insert(entry_dir);
    if (first_entry_dir.empty()) first_entry_dir = entry_dir;
    ghostane::CoreMlCacheManifest manifest;
    std::string manifest_error;
    bool manifest_ok = false;
    try {
      const ghostane::Json doc = ghostane::Json::parse(read_file(entry_dir + "/manifest.json"));
      manifest_ok = ghostane::coreml_manifest_from_json(doc, &manifest, &manifest_error);
    } catch (const std::exception &e) {
      manifest_error = e.what();
    }
    check(manifest_ok, spec.name + ": cache manifest parses: " + manifest_error);
    if (manifest_ok) {
      check(seen_keys.insert(manifest.cache_key).second && manifest.cache_key.size() == 64,
            spec.name + ": cache key is a distinct 64-hex content-addressed key");
      check(manifest.generated_files.size() == 6,
            spec.name + ": manifest inventories 6 generated assets (package 3 files, embeddings.bf16, tokenizer.json, conversion_report.json)");
      check(manifest.config.model_name == "embeddinggemma-2" && manifest.config.function_name == "embed_64" &&
                manifest.config.bucket_tokens == 64 && manifest.config.compute_units == "cpuAndNeuralEngine" &&
                manifest.config.profile == "fp16" && manifest.config.requested_quant == "original" &&
                manifest.config.source_dtype == spec.expected_dtype,
            spec.name + ": manifest config records model/function/bucket/profile/requested_quant/source_dtype");
      bool files_ok = manifest.source.files.size() == 3;
      for (const auto &digest : manifest.source.files) {
        if (digest.path == "config.json") files_ok = files_ok && digest.sha256 == spec.config_sha && digest.bytes == spec.config_bytes;
        else if (digest.path == "model.safetensors") files_ok = files_ok && digest.sha256 == spec.model_sha && digest.bytes == spec.model_bytes;
        else if (digest.path == "tokenizer.json") files_ok = files_ok && digest.sha256 == spec.tokenizer_sha && digest.bytes == spec.tokenizer_bytes;
        else files_ok = false;
      }
      check(files_ok, spec.name + ": manifest source inventory records read-only MLX config/model/tokenizer bytes and SHA-256");
      bool schema_ok = false;
      try {
        ghostane::CoreMlCacheConfig live_config = manifest.config;
        ghostane::CoreMlSourceFingerprint live_source;
        std::string fp_error;
        const bool fp_ok = ghostane::compute_gemma_mlx_source_fingerprint(spec.path, &live_source, &fp_error);
        const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths(cache, manifest.cache_key);
        std::string validation_reason;
        const ghostane::CoreMlCacheValidation valid =
            ghostane::validate_coreml_cache_entry(paths, live_source, live_config, &validation_reason);
        schema_ok = fp_ok && live_source.sha256 == manifest.source.sha256 &&
                    valid == ghostane::CoreMlCacheValidation::kHit;
      } catch (...) {
      }
      check(schema_ok, spec.name + ": cache entry validates against live MLX fingerprint and generated asset checksums");
    }
    check(fs::is_directory(entry_dir + "/EmbeddingGemma2Text.mlpackage") &&
              fs::is_regular_file(entry_dir + "/EmbeddingGemma2Text.mlpackage/Manifest.json") &&
              fs::is_regular_file(entry_dir + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel") &&
              fs::is_regular_file(entry_dir + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin"),
          spec.name + ": cache entry contains generated EmbeddingGemma2Text.mlpackage (Manifest/model.mlmodel/weight.bin)");
    check(fs::is_regular_file(entry_dir + "/embeddings.bf16") && fs::file_size(entry_dir + "/embeddings.bf16") == 268435456ULL,
          spec.name + ": cache entry contains external embeddings.bf16 with 262144x512x2 bytes");
    check(fs::is_regular_file(entry_dir + "/tokenizer.json") &&
              ghostane::sha256_file(entry_dir + "/tokenizer.json") == spec.tokenizer_sha,
          spec.name + ": cache entry carries tokenizer.json copied byte-for-byte from the read-only MLX source");
    check(fs::is_directory(entry_dir + "/EmbeddingGemma2Text.mlmodelc"), spec.name + ": cache entry contains compiled .mlmodelc");
    {
      ghostane::Json report_json;
      bool report_parsed = false;
      try {
        report_json = ghostane::Json::parse(read_file(entry_dir + "/conversion_report.json"));
        report_parsed = true;
      } catch (...) {
      }
      bool report_ok = false;
      if (report_parsed) {
        const ghostane::Json *weights = report_json.find("weights");
        const ghostane::Json *package = report_json.find("package");
        const ghostane::Json *source_doc = report_json.find("source");
        const ghostane::Json *table = report_json.find("embedding_table");
        const ghostane::Json *kind = report_json.find("source_kind");
        const ghostane::Json *dtype = report_json.find("source_dtype");
        bool table_ok = false;
        if (table != nullptr) {
          const std::string table_source_dtype = jstr(*table, "source_dtype");
          table_ok = jstr(*table, "dtype") == "bfloat16" && jint(*table, "nonfinite_count") == 0 &&
                     jint(*table, "bytes") == 268435456 && jstr(*table, "sha256").size() == 64;
          if (spec.disabled_modules.end() != std::find(spec.disabled_modules.begin(), spec.disabled_modules.end(),
                                                       std::string("language_model.embed_tokens.weight"))) {
            table_ok = table_ok && table_source_dtype == "BF16" &&
                       jstr(*table, "sha256") == sha256_source_tensor(header, spec.path + "/model.safetensors",
                                                                      "language_model.embed_tokens.weight");
          } else {
            table_ok = table_ok && table_source_dtype == "F32";
          }
        }
        report_ok = weights && package && source_doc && table && kind && dtype &&
                    kind->is_string() && kind->as_string() == "mlx-nvfp4-directory" &&
                    dtype->is_string() && dtype->as_string() == spec.expected_dtype &&
                    jint(*weights, "tensors") == 412 && jint(*weights, "elements") == 136784920 &&
                    jint(*weights, "overflow_count") == 0 && jint(*weights, "nonfinite_count") == 0 &&
                    jint(*package, "operations") == 4784 && jint(*package, "weight_blobs") == 401 &&
                    source_doc->find("fingerprint_sha256") != nullptr && table_ok;
      }
      check(report_ok, spec.name + ": conversion report records NVFP4 source kind mlx-nvfp4-directory/dtype, weights/table stats, package 4784 ops/401 blobs and embedding table hash");
      check(report_parsed && report_matches_modules(report_json, spec, reference),
            spec.name + ": conversion report source_details per-module mode/bits/group_size, U32 weight, U8 FP8 E4M3FN scales and optional scalar F32 global_scale (no biases) vs MXFP/affine overrides, model_tensors count and schemes match the MLX manifest");
    }
    test_props(cold.port, spec.expected_dtype, "original");
    std::vector<double> cold_first;
    if (cold_run.ready) {
      verify_embedding_against_reference(cold.port, reference, spec.name + "/cold", &cold_first);
      verify_mrl(cold.port, reference, spec.name + "/cold");
      const HttpResult too_long = http_request(cold.port, "POST", "/v1/embeddings",
                                               "{\"input\":" + ghostane::json::quote(std::string(600, 'a')) + "}");
      check(too_long.status == 400 && has(too_long.body, "77 tokens") && has(too_long.body, "exceeds") &&
                has(too_long.body, "64-token"),
            spec.name + ": input longer than 64 tokens is explicitly rejected with HTTP 400 (no truncation)");
    }
    check(stop_service(cold, cold_run), spec.name + ": cold service shuts down cleanly on SIGTERM");
    const double cold_ready_ms = cold_run.ready_ms;

    std::printf("\n[warm cache hit: no conversion, no Core ML compile]\n");
    const std::string manifest_before_warm = read_file(entry_dir + "/manifest.json");
    Service warm = start_service(exe, spec.path, cache, home);
    RunResult warm_run = wait_ready(warm, 900000);
    check(warm_run.ready, spec.name + ": warm cache entry becomes ready (/health 200 ok)");
    if (!warm_run.ready) {
      std::printf("warm log tail:\n%.4000s\n", warm_run.log.substr(warm_run.log.size() > 4000 ? warm_run.log.size() - 4000 : 0).c_str());
    }
    const std::string warm_cache_line = find_log_line(warm_run.log, "coreml cache decision=");
    check(has(warm_cache_line, "decision=hit") && has(warm_cache_line, "action=load") &&
              has(warm_cache_line, "compile_calls=0") && number_field(warm_cache_line, "compile_ms") == 0.0,
          spec.name + ": warm start hits validated cache and does not call compileModelAtURL");
    const std::string warm_convert_line = find_log_line(warm_run.log, "gemma mlx conversion decision=");
    check(has(warm_convert_line, "decision=cache-hit") && has(warm_convert_line, "calls=0") &&
              number_field(warm_convert_line, "conversion_ms") == 0.0,
          spec.name + ": warm start reuses generated package/table without re-converting MLX");
    check(read_file(entry_dir + "/manifest.json") == manifest_before_warm,
          spec.name + ": warm hit leaves the validated cache manifest untouched");
    if (warm_run.ready) {
      std::vector<double> warm_first;
      verify_embedding_against_reference(warm.port, reference, spec.name + "/warm", &warm_first);
      double max_diff = 0.0;
      if (warm_first.size() == cold_first.size() && !warm_first.empty()) {
        for (std::size_t i = 0; i < warm_first.size(); ++i) {
          max_diff = std::max(max_diff, std::fabs(warm_first[i] - cold_first[i]));
        }
      } else {
        max_diff = 1.0;
      }
      check(max_diff <= 1e-6, spec.name + ": warm output matches cold output (max abs diff " + std::to_string(max_diff) + ")");
    }
    check(stop_service(warm, warm_run), spec.name + ": warm service shuts down cleanly on SIGTERM");
    std::printf("  timing: %s cold ready %.1f ms, warm ready %.1f ms\n", spec.name.c_str(), cold_ready_ms, warm_run.ready_ms);

    const auto after = snapshot_tree(spec.path);
    bool unchanged = before.size() == after.size();
    if (unchanged) {
      for (const auto &[path, state] : before) {
        const auto it = after.find(path);
        if (it == after.end() || !(it->second == state)) unchanged = false;
      }
    }
    check(unchanged, spec.name + ": read-only MLX source directory inode/mtime/size/SHA-256 unchanged after cold+warm service runs");
  }
  check(seen_keys.size() == static_cast<std::size_t>(ran), "every tested MLX NVFP4 source has its own distinct cache key");
  if (ran > 0) {
    std::printf("\n[requested_quant isolation: same MLX source with --ane-quant fp16 selects a distinct cache entry]\n");
    const SourceSpec &first = specs.front();
    const RefSource &first_ref = references.at(first.name);
    const std::string manifest_orig_before = read_file(first_entry_dir + "/manifest.json");
    Service fp16 = start_service(exe, first.path, cache, home, {"--ane-quant", "fp16"});
    RunResult fp16_run = wait_ready(fp16, 900000);
    check(fp16_run.ready, first.name + "/fp16: model becomes ready with --ane-quant fp16");
    if (!fp16_run.ready) {
      std::printf("fp16 log tail:\n%.4000s\n", fp16_run.log.substr(fp16_run.log.size() > 4000 ? fp16_run.log.size() - 4000 : 0).c_str());
    }
    const std::string fp16_entry = find_new_entry(cache, known_entries);
    check(!fp16_entry.empty(), first.name + "/fp16: selects a new distinct content-addressed cache entry");
    known_entries.insert(fp16_entry);
    if (!fp16_entry.empty()) {
      ghostane::CoreMlCacheManifest fp16_manifest;
      std::string manifest_error;
      bool ok = false;
      try {
        ok = ghostane::coreml_manifest_from_json(ghostane::Json::parse(read_file(fp16_entry + "/manifest.json")),
                                                 &fp16_manifest, &manifest_error);
      } catch (...) {
      }
      check(ok && fp16_manifest.config.requested_quant == "fp16" &&
                fp16_manifest.config.source_dtype == first.expected_dtype &&
                fp16_manifest.config.profile == "fp16",
            first.name + "/fp16: manifest records requested_quant=fp16, source_dtype=" + first.expected_dtype + " and profile=fp16");
      if (ok) seen_keys.insert(fp16_manifest.cache_key);
    }
    if (fp16_run.ready) {
      test_props(fp16.port, first.expected_dtype, "fp16");
      verify_embedding_against_reference(fp16.port, first_ref, first.name + "/fp16", nullptr);
    }
    check(stop_service(fp16, fp16_run), first.name + "/fp16: service shuts down cleanly on SIGTERM");
    const std::string original_entry = first_entry_dir;
    check(!original_entry.empty() && read_file(original_entry + "/manifest.json") == manifest_orig_before,
          first.name + ": requested_quant=fp16 run leaves the original-mode cache manifest untouched");
  }
  if (ran > 0) {
    std::printf("\n[read-only source preservation after all runs]\n");
    for (const SourceSpec &spec : specs) {
      if (!fs::is_directory(spec.path)) continue;
      const auto state = snapshot_tree(spec.path);
      check(state.size() == 3 && state.count("config.json") && state.count("model.safetensors") && state.count("tokenizer.json"),
            spec.name + ": source still contains config.json/model.safetensors/tokenizer.json");
    }
    verify_rejection(exe, specs, temp + "/rejects", home);
    for (const SourceSpec &spec : specs) {
      if (!fs::is_directory(spec.path)) continue;
      const auto state = snapshot_tree(spec.path);
      check(state.size() == 3 && state.count("config.json") && state.count("model.safetensors") && state.count("tokenizer.json"),
            spec.name + ": source directory unchanged after rejection runs on derived copies");
    }
  }
  std::error_code cleanup_ec;
  fs::remove_all(temp, cleanup_ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
