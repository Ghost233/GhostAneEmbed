// Black-box acceptance tests for T53b2 WeMM MLX NVFP4 text-pack import:
// real ghost-ane-embed process, HTTP /props /v1/models /v1/embeddings,
// per-source same-source CPU FP32 dequantized references, manifest
// layout/quantization (mode/bits/group_size/global_scale) audit, source_dtype
// cache/IndexSignature isolation, warm cache reuse, read-only source
// preservation and derived rejection diagnostics for group scales, global
// scale and mixed overrides. Skipped (exit 77) when no NVFP4 sources manifest
// or reference vectors are available.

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
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "json_dom.h"
#include "model_metadata.h"
#include "wemm_weights.h"

extern char **environ;
namespace fs = std::filesystem;
using ghostane::Json;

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
  child.output_path = make_temp_path("ghostane-t27-log");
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

std::optional<Json> parse_json(const std::string &text, std::string *error) {
  try {
    return Json::parse(text);
  } catch (const std::exception &e) {
    if (error != nullptr) *error = e.what();
    return std::nullopt;
  }
}

std::string string_field(const Json &object, const char *key) {
  const Json *value = object.find(key);
  return value != nullptr && value->is_string() ? value->as_string() : std::string();
}

long long int_field(const Json &object, const char *key) {
  const Json *value = object.find(key);
  return value != nullptr && value->is_number() ? static_cast<long long>(value->as_number()) : -999999;
}

std::vector<double> number_array(const Json *value, bool *ok) {
  std::vector<double> out;
  *ok = value != nullptr && value->is_array();
  if (!*ok) return out;
  for (const Json &item : value->as_array()) {
    if (!item.is_number()) { *ok = false; return {}; }
    out.push_back(item.as_number());
  }
  return out;
}

double l2_norm(const std::vector<double> &values) {
  double sum = 0.0;
  for (double v : values) sum += v * v;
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
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}

bool all_finite(const std::vector<double> &values) {
  for (double v : values) if (!std::isfinite(v)) return false;
  return true;
}

struct RefCase {
  std::string id;
  std::string input;
  int token_count = 0;
  std::map<int, std::vector<double>> embeddings;
  std::map<int, double> official_cosines;
};

struct RefSource {
  std::string name;
  std::string source_dtype;
  int quantized_module_count = 0;
  std::vector<RefCase> cases;
};

struct ManifestSource {
  std::string name;
  std::string path;
  std::string expected_source_dtype;
  Json raw;
  std::map<std::string, std::string> file_sha;
};

const std::vector<int> kDimensions = {64, 128, 256, 512, 1024};

struct RunningEngine {
  Child child;
  std::uint16_t port = 0;
};

RunningEngine start_engine(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                           const std::vector<std::string> &extra_args, const std::string &home,
                           const std::string &tmpdir) {
  RunningEngine running;
  running.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                   std::to_string(running.port), "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  running.child = spawn_child(exe, args, build_env(home, tmpdir));
  return running;
}

bool wait_engine_ready(RunningEngine &running, int timeout_ms, int *loading_503, double *ready_ms) {
  const auto started = std::chrono::steady_clock::now();
  *loading_503 = 0;
  *ready_ms = 0.0;
  for (;;) {
    const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (elapsed > timeout_ms) return false;
    if (running.child.pid > 0) {
      int status = 0;
      const pid_t ended = ::waitpid(running.child.pid, &status, WNOHANG);
      if (ended == running.child.pid) {
        running.child.pid = -1;
        return false;
      }
    }
    const HttpResult reply = http_request(running.port, "GET", "/health", "");
    if (reply.connected && reply.status == 503) ++*loading_503;
    if (reply.connected && reply.status == 200 && has(reply.body, "ok")) {
      *ready_ms = elapsed;
      return true;
    }
    ::usleep(20 * 1000);
  }
}

std::string stop_engine(RunningEngine &running) {
  if (running.child.pid > 0) stop_child(running.child);
  return read_file(running.child.output_path);
}

std::string compact_json(const Json &value) { return value.dump(-1); }

std::string f32_payload(float value) {
  std::string out(sizeof(value), '\0');
  std::memcpy(out.data(), &value, sizeof(value));
  return out;
}

struct EmbeddingReply {
  int status = 0;
  bool connected = false;
  bool ok = false;
  std::string raw_preview;
  std::string error;
  std::vector<double> embedding;
  std::string model;
  std::string requested_quant;
  std::string source_dtype;
  std::string effective_profile;
  std::string profile;
  std::string index_signature;
  long long prompt_tokens = -1;
  long long echoed_dimensions = -1;
};

EmbeddingReply request_embedding(std::uint16_t port, const std::string &text, int dimensions) {
  EmbeddingReply reply;
  Json payload = Json::object();
  payload.set("input", Json(text));
  payload.set("encoding_format", Json("float"));
  if (dimensions > 0) payload.set("dimensions", Json(dimensions));
  const HttpResult http = http_request(port, "POST", "/v1/embeddings", compact_json(payload));
  reply.connected = http.connected;
  reply.status = http.status;
  reply.raw_preview = http.body.substr(0, 240);
  if (http.status != 200) {
    reply.error = reply.raw_preview;
    return reply;
  }
  std::string parse_error;
  const auto root = parse_json(http.body, &parse_error);
  if (!root || !root->is_object()) {
    reply.error = "invalid JSON: " + parse_error;
    return reply;
  }
  const Json *data = root->find("data");
  if (data == nullptr || !data->is_array() || data->as_array().empty()) {
    reply.error = "missing data[0]";
    return reply;
  }
  const Json &first = data->as_array().front();
  bool numbers_ok = false;
  reply.embedding = number_array(first.find("embedding"), &numbers_ok);
  if (!numbers_ok) {
    reply.error = "data[0].embedding is not a numeric array";
    return reply;
  }
  reply.model = string_field(*root, "model");
  reply.requested_quant = string_field(*root, "requested_quant");
  reply.source_dtype = string_field(*root, "source_dtype");
  reply.effective_profile = string_field(*root, "effective_profile");
  reply.profile = string_field(*root, "profile");
  reply.index_signature = string_field(*root, "index_signature");
  if (const Json *usage = root->find("usage"); usage != nullptr && usage->is_object()) {
    reply.prompt_tokens = int_field(*usage, "prompt_tokens");
  }
  if (const Json *echo = root->find("dimensions"); echo != nullptr && echo->is_number()) {
    reply.echoed_dimensions = static_cast<long long>(echo->as_number());
  }
  reply.ok = string_field(first, "object") == "embedding" && int_field(first, "index") == 0;
  return reply;
}

struct VectorCheck {
  bool pass = false;
  double cosine = -2.0;
  double l2_norm = 0.0;
  double max_abs_diff = 0.0;
  std::string failure;
};

VectorCheck evaluate_vector(const EmbeddingReply &reply, const std::vector<double> &reference, int dim,
                            int expected_tokens, const std::string &expected_source_dtype,
                            const std::string &expected_quant, const std::string &expected_signature) {
  VectorCheck out;
  if (!reply.connected || reply.status != 200 || !reply.ok) {
    out.failure = "HTTP/JSON failure: " + reply.error;
    return out;
  }
  if (static_cast<int>(reply.embedding.size()) != dim) {
    out.failure = "wrong vector length " + std::to_string(reply.embedding.size()) + " != " + std::to_string(dim);
    return out;
  }
  if (!all_finite(reply.embedding)) {
    out.failure = "non-finite embedding value";
    return out;
  }
  out.l2_norm = l2_norm(reply.embedding);
  out.cosine = cosine(reply.embedding, reference);
  for (std::size_t i = 0; i < reply.embedding.size(); ++i) {
    out.max_abs_diff = std::max(out.max_abs_diff, std::fabs(reply.embedding[i] - reference[i]));
  }
  if (std::fabs(out.l2_norm - 1.0) > 0.005) { out.failure = "L2 norm outside 0.005"; return out; }
  if (out.cosine < 0.995) { out.failure = "same-source CPU FP32 cosine < 0.995"; return out; }
  if (reply.prompt_tokens != expected_tokens) {
    out.failure = "token count " + std::to_string(reply.prompt_tokens) + " != " + std::to_string(expected_tokens);
    return out;
  }
  if (reply.source_dtype != expected_source_dtype || reply.requested_quant != expected_quant ||
      reply.effective_profile != "ane-fp16+cpu-fp32" || reply.profile != "ane-fp16+cpu-fp32") {
    out.failure = "reporting fields mismatch: source_dtype=" + reply.source_dtype + " requested_quant=" +
                  reply.requested_quant + " effective_profile=" + reply.effective_profile +
                  " profile=" + reply.profile;
    return out;
  }
  if (!expected_signature.empty() && reply.index_signature != expected_signature) {
    out.failure = "embedding index_signature mismatch";
    return out;
  }
  out.pass = true;
  return out;
}

bool load_reference(const std::string &path, std::map<std::string, RefSource> *out, std::string *error) {
  std::string parse_error;
  const auto root = parse_json(read_file(path), &parse_error);
  if (!root || !root->is_object()) { *error = "cannot parse reference: " + parse_error; return false; }
  const Json *sources = root->find("sources");
  if (sources == nullptr || !sources->is_array()) { *error = "reference has no sources"; return false; }
  for (const Json &entry : sources->as_array()) {
    RefSource source;
    source.name = string_field(entry, "name");
    source.source_dtype = string_field(entry, "source_dtype");
    source.quantized_module_count = static_cast<int>(int_field(entry, "quantized_module_count"));
    const Json *cases = entry.find("cases");
    if (cases == nullptr || !cases->is_array()) { *error = "source has no cases"; return false; }
    for (const Json &c : cases->as_array()) {
      RefCase ref;
      ref.id = string_field(c, "id");
      ref.input = string_field(c, "input");
      ref.token_count = static_cast<int>(int_field(c, "token_count"));
      const Json *embs = c.find("embeddings");
      if (embs != nullptr && embs->is_object()) {
        for (const auto &kv : embs->as_object()) {
          bool ok = false;
          const std::vector<double> values = number_array(&kv.second, &ok);
          if (!ok) { *error = "invalid reference vector " + ref.id + "/" + kv.first; return false; }
          ref.embeddings.emplace(std::atoi(kv.first.c_str()), values);
        }
      }
      if (const Json *oc = c.find("official_cosines"); oc != nullptr && oc->is_object()) {
        for (const auto &kv : oc->as_object()) {
          if (kv.second.is_number()) ref.official_cosines.emplace(std::atoi(kv.first.c_str()), kv.second.as_number());
        }
      }
      source.cases.push_back(std::move(ref));
    }
    (*out)[source.name] = std::move(source);
  }
  return true;
}

bool load_sources_manifest(const std::string &path, std::vector<ManifestSource> *out, std::string *error) {
  std::string parse_error;
  const auto root = parse_json(read_file(path), &parse_error);
  if (!root || !root->is_object()) { *error = "cannot parse sources manifest: " + parse_error; return false; }
  const Json *sources = root->find("sources");
  if (sources == nullptr || !sources->is_array()) { *error = "manifest has no sources"; return false; }
  for (const Json &entry : sources->as_array()) {
    ManifestSource source;
    source.raw = entry;
    source.name = string_field(entry, "name");
    source.path = string_field(entry, "path");
    source.expected_source_dtype = string_field(entry, "expected_source_dtype");
    if (const Json *files = entry.find("files"); files != nullptr && files->is_object()) {
      for (const auto &kv : files->as_object()) {
        if (kv.second.is_object()) source.file_sha[kv.first] = string_field(kv.second, "sha256");
      }
    }
    out->push_back(std::move(source));
  }
  return true;
}

struct EffectiveRule {
  bool quantized = true;
  int bits = 0;
  int group = 0;
  std::string mode;
  bool global_scale = false;
};

std::string effective_weight_conversion(const std::string &source_dtype) {
  if (source_dtype.rfind("mlx-mxfp", 0) == 0 || source_dtype.rfind("mlx-nvfp4", 0) == 0) {
    return source_dtype + "-dequant-to-cpu-fp32-then-ane-fp16";
  }
  return "mlx-affine-dequant-to-cpu-fp32-then-ane-fp16";
}

std::vector<std::string> quantizable_modules(const Json &config) {
  std::vector<std::string> modules = {"model.language_model.embed_tokens"};
  const Json *text = config.find("text_config");
  const Json *types = text != nullptr ? text->find("layer_types") : nullptr;
  if (types == nullptr || !types->is_array()) return {};
  int layer = 0;
  for (const Json &type_value : types->as_array()) {
    const std::string type = type_value.is_string() ? type_value.as_string() : std::string();
    const std::string base = "model.language_model.layers." + std::to_string(layer) + ".";
    std::vector<std::string> suffixes;
    if (type == "linear_attention") {
      suffixes = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b",
                  "linear_attn.in_proj_a", "linear_attn.out_proj"};
    } else if (type == "full_attention") {
      suffixes = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"};
    }
    for (const std::string &suffix : suffixes) modules.push_back(base + suffix);
    for (const char *suffix : {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) modules.push_back(base + suffix);
    ++layer;
  }
  return modules;
}

bool derive_effective_rules(const Json &config, std::map<std::string, EffectiveRule> *rules, int *default_bits,
                            int *default_group, std::string *default_mode, bool *default_global_scale,
                            std::string *why) {
  const Json *quant = config.find("quantization");
  if (quant == nullptr || !quant->is_object()) { *why = "config.quantization missing"; return false; }
  *default_bits = static_cast<int>(int_field(*quant, "bits"));
  *default_group = static_cast<int>(int_field(*quant, "group_size"));
  *default_mode = string_field(*quant, "mode");
  if (default_mode->empty()) *default_mode = "affine";
  const Json *default_gs = quant->find("global_scale");
  *default_global_scale = default_gs != nullptr && default_gs->is_bool() && default_gs->as_bool();
  const std::vector<std::string> modules = quantizable_modules(config);
  if (modules.size() != 187) { *why = "expected 187 quantizable modules from layer_types, got " + std::to_string(modules.size()); return false; }
  for (const std::string &module : modules) {
    (*rules)[module] = EffectiveRule{true, *default_bits, *default_group, *default_mode,
                                     *default_mode == "nvfp4" && *default_global_scale};
  }
  for (const auto &kv : quant->as_object()) {
    if (kv.first == "bits" || kv.first == "group_size" || kv.first == "mode" || kv.first == "global_scale" ||
        kv.first == "quant_method") continue;
    auto it = rules->find(kv.first);
    if (it == rules->end()) { *why = "unexpected override module " + kv.first; return false; }
    if (kv.second.is_bool()) {
      it->second.quantized = kv.second.as_bool();
      it->second.bits = it->second.quantized ? *default_bits : 0;
      it->second.group = it->second.quantized ? *default_group : 0;
      it->second.mode = it->second.quantized ? *default_mode : std::string();
      it->second.global_scale = it->second.quantized && *default_mode == "nvfp4" && *default_global_scale;
    } else if (kv.second.is_object()) {
      it->second.quantized = true;
      it->second.bits = static_cast<int>(int_field(kv.second, "bits"));
      it->second.group = static_cast<int>(int_field(kv.second, "group_size"));
      it->second.mode = string_field(kv.second, "mode");
      if (it->second.mode.empty()) it->second.mode = "affine";
      const Json *gs = kv.second.find("global_scale");
      it->second.global_scale = it->second.mode == "nvfp4" && gs != nullptr && gs->is_bool() && gs->as_bool();
    } else {
      *why = "invalid override for " + kv.first;
      return false;
    }
  }
  return true;
}

bool manifest_layout_matches(const Json &manifest, const Json &config, std::string *why) {
  std::map<std::string, EffectiveRule> rules;
  int default_bits = 0, default_group = 0;
  std::string default_mode;
  bool default_global_scale = false;
  if (!derive_effective_rules(config, &rules, &default_bits, &default_group, &default_mode, &default_global_scale, why)) return false;
  const Json *quant = manifest.find("quantization");
  if (quant == nullptr || !quant->is_object()) { *why = "manifest missing quantization object"; return false; }
  bool any_mxfp = false;
  bool any_nvfp4 = false;
  for (const auto &kv : rules) {
    if (kv.second.quantized && (kv.second.mode == "mxfp4" || kv.second.mode == "mxfp8")) any_mxfp = true;
    if (kv.second.quantized && kv.second.mode == "nvfp4") any_nvfp4 = true;
  }
  const std::string expected_format = any_nvfp4 ? "mlx-nvfp4" : (any_mxfp ? "mlx-mxfp" : "mlx-affine");
  if (string_field(*quant, "format") != expected_format ||
      string_field(*quant, "mode") != default_mode) {
    *why = "manifest quantization format/mode mismatch";
    return false;
  }
  if (static_cast<int>(int_field(*quant, "default_bits")) != default_bits ||
      static_cast<int>(int_field(*quant, "default_group_size")) != default_group) {
    *why = "manifest default rule mismatch";
    return false;
  }
  if (any_nvfp4) {
    const Json *manifest_default_gs = quant->find("default_global_scale");
    if (manifest_default_gs == nullptr || !manifest_default_gs->is_bool() ||
        manifest_default_gs->as_bool() != default_global_scale) {
      *why = "manifest default_global_scale mismatch";
      return false;
    }
  }
  auto rule_key = [](const std::string &mode, long long bits, long long group, bool global_scale) {
    return mode + "|" + std::to_string(bits) + "|" + std::to_string(group) + "|" +
           (mode == "nvfp4" ? (global_scale ? "global_scale" : "plain") : "no-global-scale");
  };
  std::map<std::string, std::string> expected_quantized;
  std::set<std::string> expected_high;
  for (const auto &kv : rules) {
    if (kv.second.quantized) expected_quantized[kv.first] = rule_key(kv.second.mode, kv.second.bits, kv.second.group, kv.second.global_scale);
    else expected_high.insert(kv.first);
  }
  const Json *modules = quant->find("modules");
  if (modules == nullptr || !modules->is_array() || modules->as_array().size() != expected_quantized.size()) {
    *why = "manifest quantized modules count mismatch";
    return false;
  }
  std::map<std::string, std::string> actual_quantized;
  for (const Json &item : modules->as_array()) {
    const std::string module = string_field(item, "module");
    if (!item.is_object() || module.empty()) { *why = "invalid manifest module entry"; return false; }
    const std::string mode = string_field(item, "mode");
    const Json *gs = item.find("global_scale");
    bool gs_value = gs != nullptr && gs->is_bool() && gs->as_bool();
    if (mode == "nvfp4" && (gs == nullptr || !gs->is_bool() || string_field(item, "scale_encoding") != "e4m3fn")) {
      *why = "manifest nvfp4 module missing global_scale/scale_encoding details";
      return false;
    }
    actual_quantized[module] = rule_key(mode, int_field(item, "bits"), int_field(item, "group_size"), gs_value);
  }
  if (actual_quantized != expected_quantized) {
    *why = "manifest per-module mode/bits/group_size/global_scale disagrees with config quantization/overrides";
    return false;
  }
  const Json *high = quant->find("high_precision_modules");
  if (high == nullptr || !high->is_array()) { *why = "manifest missing high_precision_modules"; return false; }
  std::set<std::string> actual_high;
  for (const Json &item : high->as_array()) if (item.is_string()) actual_high.insert(item.as_string());
  if (actual_high != expected_high) { *why = "manifest high_precision_modules disagrees with disabled overrides"; return false; }
  if (int_field(*quant, "quantized_modules") != static_cast<long long>(expected_quantized.size())) {
    *why = "manifest quantized_modules count field mismatch";
    return false;
  }
  return true;
}

std::string log_field(const std::string &log, const std::string &key) {
  const std::string needle = key + "=";
  const std::size_t pos = log.find(needle);
  if (pos == std::string::npos) return {};
  const std::size_t start = pos + needle.size();
  std::size_t end = start;
  while (end < log.size() && log[end] != ' ' && log[end] != '\n' && log[end] != '\r') ++end;
  return log.substr(start, end - start);
}

bool has_kernel_manifest(const std::string &dir, const Json &manifest, std::string *why) {
  const Json *kernels = manifest.find("kernels");
  if (kernels == nullptr || !kernels->is_array() || kernels->as_array().size() != 96) {
    *why = "manifest kernels count != 96";
    return false;
  }
  for (const Json &kernel : kernels->as_array()) {
    const std::string tag = string_field(kernel, "tag");
    const long long bytes = int_field(kernel, "bytes");
    std::error_code ec;
    const fs::path blob = fs::path(dir) / (tag + ".fp16");
    if (tag.empty() || bytes <= 0 || !fs::is_regular_file(blob, ec) ||
        static_cast<long long>(fs::file_size(blob, ec)) != bytes) {
      *why = "missing or wrong-size FP16 blob for kernel " + tag;
      return false;
    }
  }
  return true;
}

bool wait_log_contains(const RunningEngine &running, const std::string &needle, int timeout_ms) {
  const auto started = std::chrono::steady_clock::now();
  for (;;) {
    if (has(read_file(running.child.output_path), needle)) return true;
    if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count() > timeout_ms) return false;
    ::usleep(10 * 1000);
  }
}

std::string expected_preimage(const std::string &weight_source_sha, int dim, const std::string &source_dtype,
                              bool fp16_request) {
  std::string preimage = "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=" +
                         std::to_string(dim) + "|normalization=bf16_prefix|weight_source_sha256=" +
                         weight_source_sha + "|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU";
  if (source_dtype != "bf16-safetensors") preimage += "|source_dtype=" + source_dtype;
  if (fp16_request) preimage += "|requested_quant=fp16";
  return preimage;
}

struct WarmVectors {
  std::map<int, std::map<std::string, std::vector<double>>> values;
  std::map<int, double> min_cosines;
  std::map<int, bool> dim_pass;
  bool all_pass = true;
};

WarmVectors collect_vectors(std::uint16_t port, const ManifestSource &source, const RefSource &ref,
                            const std::map<int, std::string> &signatures, const std::string &label,
                            bool report_checks) {
  WarmVectors out;
  for (const int dim : kDimensions) {
    out.min_cosines[dim] = 1.0;
    out.dim_pass[dim] = true;
  }
  for (const RefCase &ref_case : ref.cases) {
    for (const int dim : kDimensions) {
      const auto ref_it = ref_case.embeddings.find(dim);
      EmbeddingReply reply = request_embedding(port, ref_case.input, dim);
      VectorCheck vc;
      if (ref_it == ref_case.embeddings.end()) {
        vc.failure = "reference missing vector for case " + ref_case.id;
      } else {
        const auto sig_it = signatures.find(dim);
        vc = evaluate_vector(reply, ref_it->second, dim, ref_case.token_count, source.expected_source_dtype,
                             "original", sig_it == signatures.end() ? std::string() : sig_it->second);
      }
      if (!vc.pass) {
        out.all_pass = false;
        out.dim_pass[dim] = false;
        if (report_checks) {
          std::printf("  vector failure %s/%s/d%d: %s (cos=%.9f norm=%.9f maxdiff=%.9g)\n", label.c_str(),
                      ref_case.id.c_str(), dim, vc.failure.c_str(), vc.cosine, vc.l2_norm, vc.max_abs_diff);
        }
      } else {
        out.min_cosines[dim] = std::min(out.min_cosines[dim], vc.cosine);
      }
      out.values[dim][ref_case.id] = reply.embedding;
    }
  }
  return out;
}

void test_source(const std::string &exe, const ManifestSource &source, const RefSource &ref,
                 const std::string &home, const std::string &tmpdir, const std::string &temp_root,
                 std::map<int, std::string> *first_fp16_signatures, std::string *first_source_name) {
  const std::string label = source.name;
  std::printf("\n[%s: %s]\n", label.c_str(), source.expected_source_dtype.c_str());
  const std::map<std::string, FileState> before = snapshot_tree(source.path);
  check(before.size() == 4, label + ": read-only source directory has four files before service runs");
  const auto config = parse_json(read_file(source.path + "/config.json"), nullptr);
  check(config && config->is_object(), label + ": source config.json parsed");
  if (!config) return;
  const std::string cache_dir = temp_root + "/cache-" + label;
  RunningEngine cold = start_engine(exe, source.path, cache_dir, {"--ane-quant", "original"}, home, tmpdir);
  int loading_cold = 0;
  double ready_cold = 0.0;
  const bool cold_ready = wait_engine_ready(cold, 600000, &loading_cold, &ready_cold);
  std::string cold_log = read_file(cold.child.output_path);
  check(cold_ready, label + ": cold real service ready (ready_ms=" + std::to_string(ready_cold) +
                        ", loading_503_samples=" + std::to_string(loading_cold) + ")");
  if (!cold_ready) {
    stop_engine(cold);
    std::printf("  cold start log tail: %.2500s\n", read_file(cold.child.output_path).c_str());
    return;
  }
  wait_log_contains(cold, "wemm ane quant:", 3000);
  cold_log = read_file(cold.child.output_path);
  check(has(cold_log, "wemm ANE trunk prepared:") && has(cold_log, "layers=24") &&
            has(cold_log, "kernels=96") && has(cold_log, "cache_hit=false") &&
            has(cold_log, "cache_status=miss") &&
            has(cold_log, "source_dtype=" + source.expected_source_dtype),
        label + ": cold preparation log records 24 layers / 96 real ANE kernels / cache miss / source_dtype=" +
            source.expected_source_dtype);
  check(has(cold_log, "wemm ane quant: requested_quant=original source_dtype=" + source.expected_source_dtype +
                          " effective_profile=ane-fp16+cpu-fp32 profile=ane-fp16+cpu-fp32 weight_conversion=" +
                          effective_weight_conversion(source.expected_source_dtype)),
        label + ": source_dtype and weight_conversion reported as " + source.expected_source_dtype + " -> " +
            effective_weight_conversion(source.expected_source_dtype));
  check(has(cold_log, "device=ane+cpu") && has(cold_log, "trunk_ane=24_layers_all_linear_mlp") &&
            has(cold_log, "formal_ane_success=true"),
        label + ": trunk executes on private ANE FP16 kernels with CPU FP32 auxiliary math");

  // /props, /v1/models and capability / IndexSignature contract.
  const HttpResult props_http = http_request(cold.port, "GET", "/props", "");
  std::string props_error;
  const auto props = parse_json(props_http.body, &props_error);
  bool props_ok = props_http.status == 200 && props && props->is_object();
  std::string weight_source_sha;
  std::map<int, std::string> signatures;
  std::string base_preimage_1024;
  if (props_ok) {
    std::string files_error;
    const Json *files = props->find("weight_source_files");
    std::vector<std::pair<std::string, std::string>> file_pairs;
    if (files != nullptr && files->is_object()) {
      for (const auto &kv : files->as_object()) {
        if (kv.second.is_string()) file_pairs.emplace_back(kv.first, kv.second.as_string());
      }
    }
    weight_source_sha = ghostane::compute_weight_source_sha256(file_pairs);
    auto file_sha = [&](const std::string &name) -> std::string {
      const auto it = source.file_sha.find(name);
      return it == source.file_sha.end() ? std::string() : it->second;
    };
    props_ok = props_ok && string_field(*props, "requested_quant") == "original" &&
               string_field(*props, "source_dtype") == source.expected_source_dtype &&
               string_field(*props, "effective_profile") == "ane-fp16+cpu-fp32" &&
               string_field(*props, "profile") == "ane-fp16+cpu-fp32" &&
               string_field(*props, "weight_conversion") == effective_weight_conversion(source.expected_source_dtype) &&
               string_field(*props, "normalization") == "bf16_prefix" &&
               string_field(*props, "pooling") == "last" &&
               string_field(*props, "model") == "wemm-embedding-omni-0.9b" &&
               int_field(*props, "output_dimensions") == 1024 &&
               string_field(*props, "weight_source_sha256") == weight_source_sha &&
               string_field(*props, "index_signature") == ghostane::sha256_bytes(
                   expected_preimage(weight_source_sha, 1024, source.expected_source_dtype, false)) &&
               string_field(*props, "index_signature_preimage") ==
                   expected_preimage(weight_source_sha, 1024, source.expected_source_dtype, false) &&
               string_field(*props, "weight_source_sha256") != std::string();
    const Json *mrl = props->find("mrl_dimensions");
    props_ok = props_ok && mrl != nullptr && mrl->is_array() && mrl->as_array().size() == 5;
    if (props_ok) {
      std::vector<int> dims;
      for (const Json &item : mrl->as_array()) dims.push_back(static_cast<int>(item.as_number()));
      props_ok = dims == kDimensions;
    }
    const Json *sigs = props->find("index_signatures");
    props_ok = props_ok && sigs != nullptr && sigs->is_object() && sigs->as_object().size() == 5;
    if (props_ok) {
      std::set<std::string> unique_sigs;
      for (const int dim : kDimensions) {
        const std::string sig = string_field(*sigs, std::to_string(dim).c_str());
        signatures[dim] = sig;
        const std::string pre = expected_preimage(weight_source_sha, dim, source.expected_source_dtype, false);
        props_ok = props_ok && sig == ghostane::sha256_bytes(pre) && sig != ghostane::sha256_bytes(
            expected_preimage(weight_source_sha, dim, "bf16-safetensors", false));
        unique_sigs.insert(sig);
      }
      props_ok = props_ok && unique_sigs.size() == 5;
    }
    const Json *wf = props->find("weight_source_files");
    if (wf != nullptr && wf->is_object()) {
      props_ok = props_ok && string_field(*wf, "config.json") == file_sha("config.json") &&
                 string_field(*wf, "model.safetensors") == file_sha("model.safetensors") &&
                 string_field(*wf, "tokenizer.json") == file_sha("tokenizer.json");
    } else {
      props_ok = false;
    }
  }
  check(props_ok, label + ": /props reports MLX source_dtype, ane-fp16+cpu-fp32 profile, bf16_prefix MRL set, "
                    "read-only source hashes and source_dtype-isolated IndexSignatures for all 5 dimensions" +
                        (props_ok ? std::string() : " (" + props_error + ")"));
  const HttpResult models_http = http_request(cold.port, "GET", "/v1/models", "");
  std::string models_error;
  const auto models = parse_json(models_http.body, &models_error);
  bool models_ok = models_http.status == 200 && models && models->is_object();
  if (models_ok) {
    const Json *data = models->find("data");
    models_ok = data != nullptr && data->is_array() && data->as_array().size() == 1;
    if (models_ok) {
      const Json &entry = data->as_array().front();
      models_ok = string_field(entry, "requested_quant") == "original" &&
                  string_field(entry, "source_dtype") == source.expected_source_dtype &&
                  string_field(entry, "effective_profile") == "ane-fp16+cpu-fp32" &&
                  string_field(entry, "profile") == "ane-fp16+cpu-fp32" &&
                  string_field(entry, "weight_conversion") == effective_weight_conversion(source.expected_source_dtype) &&
                  string_field(entry, "index_signature") == string_field(*props, "index_signature");
    }
  }
  check(models_ok, label + ": /v1/models data[0] carries the same source_dtype/profile/IndexSignature");

  // Cold embeddings against same-source CPU FP32 dequantized reference (3 cases x 5 dims).
  const WarmVectors cold_vectors = collect_vectors(cold.port, source, ref, signatures, label, true);
  for (const int dim : kDimensions) {
    check(cold_vectors.dim_pass.at(dim), label + ": cold all " + std::to_string(ref.cases.size()) + " cases at dimension " +
                                      std::to_string(dim) + " pass finite/L2/cosine>=0.995/tokens/fields" +
                                      " (min cosine=" + std::to_string(cold_vectors.min_cosines.at(dim)) + ")");
  }
  if (!ref.cases.empty()) {
    const RefCase &first_case = ref.cases.front();
    const EmbeddingReply omitted = request_embedding(cold.port, first_case.input, 0);
    const EmbeddingReply explicit_native = request_embedding(cold.port, first_case.input, 1024);
    bool omitted_ok = omitted.ok && explicit_native.ok && omitted.embedding.size() == 1024 &&
                      explicit_native.embedding.size() == 1024;
    double max_diff = 0.0;
    if (omitted_ok) {
      for (std::size_t i = 0; i < 1024; ++i) {
        max_diff = std::max(max_diff, std::fabs(omitted.embedding[i] - explicit_native.embedding[i]));
      }
    }
    check(omitted_ok && max_diff <= 1e-12,
          label + ": omitted dimensions returns the same native 1024-d vector as explicit dimensions=1024");
  }

  // Cache manifest/index audit and MLX per-layer layout.
  const std::string cache_key = log_field(cold_log, "cache_key");
  const std::string cache_root = cache_dir + "/wemm-ane-fp16";
  const std::string manifest_path = cache_root + "/" + cache_key + "/manifest.json";
  std::string manifest_error;
  const auto manifest = parse_json(read_file(manifest_path), &manifest_error);
  bool manifest_ok = cache_key.size() == 64 && manifest && manifest->is_object();
  std::string layout_why;
  if (manifest_ok) {
    const std::string config_sha = ghostane::sha256_file(source.path + "/config.json");
    manifest_ok = string_field(*manifest, "format_version") == "wemm-ane-fp16-repack-v3" &&
                  string_field(*manifest, "profile") == "ane-fp16" &&
                  string_field(*manifest, "requested_quant") == "original" &&
                  string_field(*manifest, "source_dtype") == source.expected_source_dtype &&
                  string_field(*manifest, "cache_key") == cache_key &&
                  string_field(*manifest, "config_sha256") == config_sha &&
                  string_field(*manifest, "weights_sha256") == source.file_sha.at("model.safetensors") &&
                  int_field(*manifest, "bucket_tokens") == 64 && int_field(*manifest, "kernel_count") == 96 &&
                  int_field(*manifest, "layers") == 24 && int_field(*manifest, "gdn_layers") == 18 &&
                  int_field(*manifest, "full_attention_layers") == 6 &&
                  manifest_layout_matches(*manifest, *config, &layout_why);
  }
  check(manifest_ok, label + ": cache manifest pins source_dtype/cache_key/config+weights SHA-256 and records " +
                         "per-module bits/group_size matching config defaults and overrides" +
                         (manifest_ok ? std::string() : " (" + manifest_error + layout_why + ")"));
  std::string blob_why;
  if (manifest_ok) manifest_ok = has_kernel_manifest(cache_root + "/" + cache_key, *manifest, &blob_why);
  check(manifest_ok, label + ": all 96 prepared FP16 weight blobs exist with manifest-declared sizes" +
                         (manifest_ok ? std::string() : " (" + blob_why + ")"));
  const std::string canonical = fs::weakly_canonical(source.path).string();
  const std::string index_identity = canonical + "\nrequested_quant=original\nsource_dtype=" +
                                     source.expected_source_dtype;
  const std::string index_path = cache_root + "/index-" + ghostane::sha256_bytes(index_identity) + ".json";
  std::string index_error;
  const auto index = parse_json(read_file(index_path), &index_error);
  const bool index_ok = index && index->is_object() &&
                        string_field(*index, "format_version") == "wemm-ane-fp16-repack-v3" &&
                        string_field(*index, "profile") == "ane-fp16" &&
                        string_field(*index, "requested_quant") == "original" &&
                        string_field(*index, "source_dtype") == source.expected_source_dtype &&
                        string_field(*index, "model_dir") == canonical &&
                        string_field(*index, "cache_key") == cache_key &&
                        string_field(*index, "weights_sha256") == source.file_sha.at("model.safetensors") &&
                        int_field(*index, "kernel_count") == 96;
  check(index_ok, label + ": cache index is keyed by model path + requested_quant + source_dtype and records " +
                       source.expected_source_dtype);

  const std::string manifest_before_warm = read_file(manifest_path);
  const std::string index_before_warm = read_file(index_path);
  const std::string cold_stop_log = stop_engine(cold);
  (void)cold_stop_log;

  // Warm cache restart: same cache root, source read-only, identical output.
  RunningEngine warm = start_engine(exe, source.path, cache_dir, {"--ane-quant", "original"}, home, tmpdir);
  int loading_warm = 0;
  double ready_warm = 0.0;
  const bool warm_ready = wait_engine_ready(warm, 300000, &loading_warm, &ready_warm);
  std::string warm_log = read_file(warm.child.output_path);
  check(warm_ready, label + ": warm real service ready (ready_ms=" + std::to_string(ready_warm) + ")");
  if (!warm_ready) {
    stop_engine(warm);
    std::printf("  warm start log tail: %.2500s\n", read_file(warm.child.output_path).c_str());
    return;
  }
  wait_log_contains(warm, "wemm ane quant:", 3000);
  warm_log = read_file(warm.child.output_path);
  check(has(warm_log, "cache_hit=true") && has(warm_log, "cache_status=hit") &&
            has(warm_log, "weights_hash_ms=0.0") && has(warm_log, "source_dtype=" + source.expected_source_dtype) &&
            has(warm_log, "cache_key=" + cache_key),
        label + ": warm start hits the same source_dtype-keyed prepared FP16 cache (no source rehash)");
  const WarmVectors warm_vectors = collect_vectors(warm.port, source, ref, signatures, label, true);
  double max_cold_warm = 0.0;
  for (const int dim : kDimensions) {
    for (const auto &kv : cold_vectors.values.at(dim)) {
      const auto &warm_vec = warm_vectors.values.at(dim).at(kv.first);
      for (std::size_t i = 0; i < kv.second.size() && i < warm_vec.size(); ++i) {
        max_cold_warm = std::max(max_cold_warm, std::fabs(kv.second[i] - warm_vec[i]));
      }
    }
  }
  check(warm_vectors.all_pass && max_cold_warm <= 1e-6,
        label + ": warm service reproduces all cold vectors from reference (max cold/warm diff=" +
            std::to_string(max_cold_warm) + ")");
  RunningEngine warm_stop = std::move(warm);
  stop_engine(warm_stop);
  check(read_file(manifest_path) == manifest_before_warm && read_file(index_path) == index_before_warm,
        label + ": warm start leaves manifest and index bytes unchanged");
  const std::map<std::string, FileState> after = snapshot_tree(source.path);
  check(after == before, label + ": read-only source inode/mtime/size/SHA-256 unchanged after cold+warm service runs");

  if (first_source_name != nullptr && first_source_name->empty()) {
    *first_source_name = label;
    *first_fp16_signatures = signatures;
    // Remember original cache key and vector in a small side file consumed by test_fp16_request_mode.
    write_file(temp_root + "/original-cache-key.txt", cache_key);
    write_file(temp_root + "/original-vector-1024.json", compact_json(Json([&] {
      Json array = Json::array();
      for (double v : cold_vectors.values.at(1024).at(ref.cases.front().id)) array.push(Json(v));
      return array;
    }())));
  }
}

void test_fp16_request_mode(const std::string &exe, const ManifestSource &source, const RefSource &ref,
                            const std::string &home, const std::string &tmpdir, const std::string &temp_root,
                            const std::string &original_source_name,
                            const std::map<int, std::string> &original_signatures) {
  if (original_source_name.empty() || ref.cases.empty()) return;
  const std::string label = source.name;
  std::printf("\n[%s: explicit --ane-quant fp16 isolation]\n", label.c_str());
  const auto props_orig = parse_json(http_request(0, "GET", "/", "").body, nullptr);
  (void)props_orig;
  const std::string cache_dir = temp_root + "/cache-" + label + "-fp16";
  RunningEngine fp16 = start_engine(exe, source.path, cache_dir, {"--ane-quant", "fp16"}, home, tmpdir);
  int loading = 0;
  double ready_ms = 0.0;
  const bool ready = wait_engine_ready(fp16, 600000, &loading, &ready_ms);
  check(ready, label + ": explicit fp16 service ready (ready_ms=" + std::to_string(ready_ms) + ")");
  if (!ready) {
    stop_engine(fp16);
    return;
  }
  wait_log_contains(fp16, "wemm ane quant:", 3000);
  const std::string log = read_file(fp16.child.output_path);
  const HttpResult props_http = http_request(fp16.port, "GET", "/props", "");
  const auto props = parse_json(props_http.body, nullptr);
  bool props_ok = props && props->is_object() && string_field(*props, "requested_quant") == "fp16" &&
                  string_field(*props, "source_dtype") == source.expected_source_dtype &&
                  string_field(*props, "effective_profile") == "ane-fp16+cpu-fp32" &&
                  string_field(*props, "profile") == "ane-fp16+cpu-fp32" &&
                  string_field(*props, "weight_conversion") == effective_weight_conversion(source.expected_source_dtype);
  std::string wsha;
  if (props_ok) {
    wsha = string_field(*props, "weight_source_sha256");
    const std::string expected = expected_preimage(wsha, 1024, source.expected_source_dtype, true);
    props_ok = string_field(*props, "index_signature_preimage") == expected &&
               string_field(*props, "index_signature") == ghostane::sha256_bytes(expected) &&
               string_field(*props, "index_signature") != original_signatures.at(1024);
  }
  check(props_ok, label + ": fp16 request keeps actual source_dtype/ane-fp16 profile and adds " +
                       "|requested_quant=fp16 to the source_dtype-isolated IndexSignature");
  const std::string fp16_key = log_field(log, "cache_key");
  const std::string original_key = read_file(temp_root + "/original-cache-key.txt");
  check(!fp16_key.empty() && fp16_key != original_key && has(log, "cache_hit=false") &&
            has(log, "source_dtype=" + source.expected_source_dtype),
        label + ": fp16 request uses an independent cache key/cache entry (source_dtype unchanged)");
  const auto manifest = parse_json(read_file(cache_dir + "/wemm-ane-fp16/" + fp16_key + "/manifest.json"), nullptr);
  check(manifest && string_field(*manifest, "requested_quant") == "fp16" &&
            string_field(*manifest, "source_dtype") == source.expected_source_dtype &&
            string_field(*manifest, "profile") == "ane-fp16",
        label + ": fp16 manifest records requested_quant=fp16, source_dtype=" +
            source.expected_source_dtype + ", profile=ane-fp16");
  const RefCase &first_case = ref.cases.front();
  const EmbeddingReply reply = request_embedding(fp16.port, first_case.input, 1024);
  VectorCheck vc = evaluate_vector(reply, first_case.embeddings.at(1024), 1024, first_case.token_count,
                                   source.expected_source_dtype, "fp16", string_field(*props, "index_signature"));
  double max_diff = 0.0;
  const auto original_vec = parse_json(read_file(temp_root + "/original-vector-1024.json"), nullptr);
  bool original_ok = original_vec && original_vec->is_array() && original_vec->as_array().size() == 1024;
  if (original_ok && reply.embedding.size() == 1024) {
    for (std::size_t i = 0; i < 1024; ++i) {
      max_diff = std::max(max_diff, std::fabs(reply.embedding[i] - original_vec->as_array()[i].as_number()));
    }
  }
  check(vc.pass && original_ok && max_diff <= 1e-6,
        label + ": fp16 request output matches original-mode vector and same-source reference (max diff=" +
            std::to_string(max_diff) + ")");
  stop_engine(fp16);
}

Json erase_json_key(const Json &object, const std::string &key) {
  Json rebuilt = Json::object();
  for (const auto &entry : object.as_object()) {
    if (entry.first == key) continue;
    rebuilt.set(entry.first, entry.second);
  }
  return rebuilt;
}

bool write_config_mutated(const Json &base, const std::string &path, const std::function<void(Json &)> &mutate) {
  Json config = base;
  const Json *quant_ptr = base.find("quantization");
  if (quant_ptr == nullptr || !quant_ptr->is_object()) return false;
  Json quant = *quant_ptr;
  mutate(quant);
  config.set("quantization", quant);
  config.set("quantization_config", quant);
  return write_file(path, config.dump(2) + "\n");
}

bool erase_header_tensor(Json &header, const std::string &name) {
  Json rebuilt = Json::object();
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

bool write_mutated_header_sparse(const std::string &source_model_path, const std::string &dest,
                                 const std::function<bool(Json &)> &mutate) {
  std::ifstream in(source_model_path, std::ios::binary);
  if (!in) return false;
  std::uint64_t header_len = 0;
  in.read(reinterpret_cast<char *>(&header_len), 8);
  if (!in || header_len == 0 || header_len > (1ull << 26)) return false;
  std::string text(static_cast<std::size_t>(header_len), '\0');
  in.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (!in) return false;
  std::error_code ec;
  const std::uint64_t original_size = static_cast<std::uint64_t>(fs::file_size(source_model_path, ec));
  if (ec || original_size < 8 + header_len) return false;
  const std::uint64_t payload_size = original_size - 8 - header_len;
  Json header;
  try {
    header = Json::parse(text);
  } catch (...) {
    return false;
  }
  if (!header.is_object() || !mutate(header)) return false;
  const std::string mutated = header.dump(-1);
  const std::uint64_t new_len = mutated.size();
  const int fd = ::open(dest.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  const bool ok = ::write(fd, &new_len, 8) == 8 &&
                  ::write(fd, mutated.data(), static_cast<ssize_t>(mutated.size())) == static_cast<ssize_t>(mutated.size()) &&
                  ::ftruncate(fd, static_cast<off_t>(8 + new_len + payload_size)) == 0;
  ::close(fd);
  return ok;
}

bool replace_header_tensor_shape(Json &header, const std::string &name, const std::vector<long long> &shape) {
  const Json *existing = header.find(name);
  if (existing == nullptr) return false;
  Json shape_json = Json::array();
  for (const long long dim : shape) shape_json.push(Json(dim));
  Json rebuilt = Json::object();
  for (const auto &entry : header.as_object()) {
    if (entry.first != name) {
      rebuilt.set(entry.first, entry.second);
      continue;
    }
    Json copy = entry.second;
    copy.set("shape", shape_json);
    rebuilt.set(name, std::move(copy));
  }
  header = std::move(rebuilt);
  return true;
}

bool replace_header_tensor_dtype(Json &header, const std::string &name, const std::string &dtype) {
  if (header.find(name) == nullptr) return false;
  Json rebuilt = Json::object();
  for (const auto &entry : header.as_object()) {
    if (entry.first != name) {
      rebuilt.set(entry.first, entry.second);
      continue;
    }
    Json copy = entry.second;
    copy.set("dtype", Json(dtype));
    rebuilt.set(name, std::move(copy));
  }
  header = std::move(rebuilt);
  return true;
}

void verify_rejection(const std::string &exe, const std::vector<ManifestSource> &manifest,
                      const std::string &scratch, const std::string &home, const std::string &tmpdir) {
  std::printf("\n[derived rejection diagnostics: NVFP4 mode rules, group_size/global_scale validation, mixed overrides, missing tensors, unexpected biases/global_scale, wrong shapes/dtypes, E4M3FN NaN group scales, invalid global_scale, non-text tensor]\n");
  const ManifestSource *plain = nullptr, *gscale = nullptr, *mixed = nullptr;
  for (const ManifestSource &source : manifest) {
    if (source.name == "uniform-nvfp4-g16") plain = &source;
    if (source.name == "uniform-nvfp4-g16-global-scale") gscale = &source;
    if (source.name == "mixed-overrides") mixed = &source;
  }
  check(plain != nullptr && gscale != nullptr && mixed != nullptr,
        "rejection bases present in manifest (uniform-nvfp4-g16, uniform-nvfp4-g16-global-scale, mixed-overrides)");
  if (plain == nullptr || gscale == nullptr || mixed == nullptr) return;
  const std::map<std::string, FileState> plain_before = snapshot_tree(plain->path);
  const std::map<std::string, FileState> gscale_before = snapshot_tree(gscale->path);
  const std::map<std::string, FileState> mixed_before = snapshot_tree(mixed->path);
  std::map<std::string, Json> configs;
  for (const ManifestSource *base : {plain, gscale, mixed}) {
    std::string error;
    const auto config = parse_json(read_file(base->path + "/config.json"), &error);
    check(config && config->is_object(), base->name + ": rejection base config readable from read-only source: " + error);
    if (!config || !config->is_object()) return;
    configs[base->name] = *config;
  }
  auto run_reject = [&](const std::string &dir, const std::vector<std::string> &needles, const std::string &label) {
    Child child = spawn_child(exe, {"--pack-only", "-m", dir, "--cache-dir", scratch + "/cache"},
                              build_env(home, tmpdir));
    const int status = wait_for_exit(child.pid, 90000);
    const std::string log = read_file(child.output_path);
    bool ok = exited_nonzero(status);
    for (const std::string &needle : needles) ok = ok && has(log, needle);
    check(ok, label + (ok ? std::string() : " [log: " + log.substr(0, 1600) + "]"));
  };
  auto make_dir = [&](const std::string &name, const ManifestSource &base, bool link_model) {
    const std::string dir = scratch + "/" + name;
    fs::create_directories(dir);
    fs::create_symlink(base.path + "/tokenizer.json", dir + "/tokenizer.json");
    fs::create_symlink(base.path + "/config_sentence_transformers.json", dir + "/config_sentence_transformers.json");
    if (link_model) fs::create_symlink(base.path + "/model.safetensors", dir + "/model.safetensors");
    return dir;
  };
  auto rule_json = [](int bits, int group, const std::string &mode) {
    Json rule = Json::object();
    rule.set("bits", Json(bits));
    rule.set("group_size", Json(group));
    rule.set("mode", Json(mode));
    return rule;
  };
  auto cfg_case = [&](const std::string &slug, const ManifestSource &base,
                      const std::function<void(Json &)> &mutate, const std::vector<std::string> &needles,
                      const std::string &label) {
    const std::string dir = make_dir(slug, base, true);
    check(write_config_mutated(configs.at(base.name), dir + "/config.json", mutate), slug + ": derived config written");
    run_reject(dir, needles, label);
  };
  const std::string gate = "model.language_model.layers.0.mlp.gate_proj";
  const std::string qproj = "model.language_model.layers.3.self_attn.q_proj";
  const std::string embed = "model.language_model.embed_tokens";

  // ---- Configuration-level rejection diagnostics (before any weight decode). ----
  cfg_case("mode-mxfp3", *plain, [](Json &q) { q.set("mode", Json("mxfp3")); },
           {"unsupported MLX quantization mode 'mxfp3'", "supported modes: affine, mxfp4, mxfp8, nvfp4"},
           "unknown mxfp3 mode rejected explicitly listing nvfp4 as supported");
  cfg_case("nvfp4-bits-8", *plain, [](Json &q) { q.set("bits", Json(8)); },
           {"nvfp4 requires bits=4", "got bits=8"}, "nvfp4 default bits=8 rejected");
  cfg_case("nvfp4-group-32", *plain, [](Json &q) { q.set("group_size", Json(32)); },
           {"nvfp4 requires group_size=16", "got group_size=32"}, "nvfp4 default group_size=32 rejected");
  cfg_case("nvfp4-group-64", *plain, [](Json &q) { q.set("group_size", Json(64)); },
           {"nvfp4 requires group_size=16", "got group_size=64"}, "nvfp4 default group_size=64 rejected");
  cfg_case("global-scale-non-boolean", *plain, [](Json &q) { q.set("global_scale", Json("yes")); },
           {"config.quantization.global_scale", "must be a boolean"},
           "non-boolean top-level global_scale rejected naming field");
  {
    const std::string dir = make_dir("override-nvfp4-bits-8", *mixed, true);
    check(write_config_mutated(configs.at(mixed->name), dir + "/config.json", [&](Json &q) {
      q.set(gate, rule_json(8, 16, "nvfp4"));
    }), "override-nvfp4-bits-8: derived config written");
    run_reject(dir, {gate, "nvfp4 requires bits=4", "got bits=8"},
               "per-module nvfp4 override bits=8 rejected naming module");
  }
  {
    const std::string dir = make_dir("override-nvfp4-group-32", *mixed, true);
    check(write_config_mutated(configs.at(mixed->name), dir + "/config.json", [&](Json &q) {
      q.set(qproj, rule_json(4, 32, "nvfp4"));
    }), "override-nvfp4-group-32: derived config written");
    run_reject(dir, {qproj, "nvfp4 requires group_size=16", "got group_size=32"},
               "per-module nvfp4 override group_size=32 rejected naming module");
  }
  {
    const std::string dir = make_dir("override-mxfp4-global-scale-true", *mixed, true);
    check(write_config_mutated(configs.at(mixed->name), dir + "/config.json", [&](Json &q) {
      Json rule = rule_json(4, 32, "mxfp4");
      rule.set("global_scale", Json(true));
      q.set(gate, rule);
    }), "override-mxfp4-global-scale-true: derived config written");
    run_reject(dir, {gate + ".global_scale", "only supported for MLX nvfp4", "mode is 'mxfp4'"},
               "per-module global_scale=true on mxfp4 override rejected naming module/field");
  }
  {
    const std::string dir = make_dir("override-affine-global-scale-true", *mixed, true);
    check(write_config_mutated(configs.at(mixed->name), dir + "/config.json", [&](Json &q) {
      Json rule = rule_json(4, 64, "affine");
      rule.set("global_scale", Json(true));
      q.set(gate, rule);
    }), "override-affine-global-scale-true: derived config written");
    run_reject(dir, {gate + ".global_scale", "only supported for MLX nvfp4", "mode is 'affine'"},
               "per-module global_scale=true on affine override rejected naming module/field");
  }
  {
    const std::string dir = make_dir("override-unknown-global-scale-field", *mixed, true);
    check(write_config_mutated(configs.at(mixed->name), dir + "/config.json", [&](Json &q) {
      Json rule = rule_json(4, 16, "nvfp4");
      rule.set("global_scale", Json(true));
      rule.set("scale_encoding", Json("e4m3fn"));
      q.set(gate, rule);
    }), "override-unknown-global-scale-field: derived config written");
    run_reject(dir, {gate, "unsupported field 'scale_encoding'", "expected bits, group_size, mode, global_scale"},
               "unknown field on nvfp4 override rejected listing expected fields");
  }
  {
    const std::string dir = make_dir("unknown-module", *mixed, true);
    check(write_config_mutated(configs.at(mixed->name), dir + "/config.json", [](Json &q) {
      q.set("model.language_model.layers.0.mlp.typo_proj", Json(false));
    }), "unknown-module: derived config written");
    run_reject(dir, {"typo_proj", "not a WeMM text-trunk quantizable module"},
               "unknown per-module override key rejected");
  }
  cfg_case("quant-method-bitsandbytes", *plain, [](Json &q) { q.set("quant_method", Json("bitsandbytes")); },
           {"quant_method", "must be \"mlx\" or \"affine\""}, "non-MLX quant_method=bitsandbytes rejected");
  {
    const std::string dir = make_dir("alias-disagree", *plain, true);
    Json config = configs.at(plain->name);
    Json quant = *config.find("quantization");
    Json alias = quant;
    alias.set("mode", Json("mxfp4"));
    config.set("quantization", quant);
    config.set("quantization_config", alias);
    check(write_file(dir + "/config.json", config.dump(2) + "\n"), "alias-disagree: derived config written");
    run_reject(dir, {"disagree"}, "quantization and quantization_config disagreement rejected");
  }
  {
    const std::string dir = make_dir("missing-quantization-settings", *plain, true);
    const Json config = erase_json_key(erase_json_key(configs.at(plain->name), "quantization"), "quantization_config");
    check(write_file(dir + "/config.json", config.dump(2) + "\n"),
          "missing-quantization-settings: derived config written");
    run_reject(dir, {"packed U32 dtype", "no MLX affine quantization settings"},
               "NVFP4 U32 tensors without MLX quantization settings rejected clearly");
  }
  cfg_case("stray-stats-disabled", *gscale,
           [&](Json &q) { q.set(embed, Json(false)); },
           {embed, "stray MLX NVFP4 stats", "not quantized by config.quantization"},
           "stray scales/global_scale for config-disabled NVFP4 module rejected");

  // ---- Payload/header-level rejection diagnostics on derived copies. ----
  auto tensor_offset = [](const ManifestSource &base, const std::string &tensor, long long *out) -> bool {
    std::ifstream in(base.path + "/model.safetensors", std::ios::binary);
    if (!in) return false;
    std::uint64_t header_len = 0;
    in.read(reinterpret_cast<char *>(&header_len), 8);
    if (!in || header_len == 0 || header_len > (1ull << 26)) return false;
    std::string text(static_cast<std::size_t>(header_len), '\0');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!in) return false;
    try {
      const Json header = Json::parse(text);
      const Json *entry = header.find(tensor);
      if (entry == nullptr || !entry->is_object()) return false;
      const Json *offsets = entry->find("data_offsets");
      if (offsets == nullptr || !offsets->is_array() || offsets->as_array().size() != 2) return false;
      *out = static_cast<long long>(offsets->as_array()[0].as_number());
      return true;
    } catch (...) {
      return false;
    }
  };
  auto collect_global_scale_patches = [&](const ManifestSource &base, float valid_value) {
    std::vector<std::pair<long long, std::string>> patches;
    std::ifstream in(base.path + "/model.safetensors", std::ios::binary);
    if (!in) return patches;
    std::uint64_t header_len = 0;
    in.read(reinterpret_cast<char *>(&header_len), 8);
    if (!in || header_len == 0 || header_len > (1ull << 26)) return patches;
    std::string text(static_cast<std::size_t>(header_len), '\0');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    if (!in) return patches;
    try {
      const Json header = Json::parse(text);
      for (const auto &kv : header.as_object()) {
        if (kv.first == "__metadata__" || !kv.second.is_object()) continue;
        if (!has(kv.first, ".global_scale")) continue;
        const Json *dtype = kv.second.find("dtype");
        const Json *shape = kv.second.find("shape");
        const Json *offsets = kv.second.find("data_offsets");
        if (dtype == nullptr || !dtype->is_string() || dtype->as_string() != "F32") continue;
        if (shape == nullptr || !shape->is_array() || !shape->as_array().empty()) continue;
        if (offsets == nullptr || !offsets->is_array() || offsets->as_array().size() != 2) continue;
        patches.emplace_back(static_cast<long long>(offsets->as_array()[0].as_number()), f32_payload(valid_value));
      }
    } catch (...) {
      patches.clear();
    }
    return patches;
  };
  const std::vector<std::pair<long long, std::string>> gscale_valid_patches = collect_global_scale_patches(*gscale, 1.0f);
  check(gscale_valid_patches.size() == 187, "collected 187 F32 global_scale payload offsets for derived gscale copies (got " +
                                               std::to_string(gscale_valid_patches.size()) + ")");
  auto write_sparse = [](const std::string &source_model, const std::string &dest,
                         const std::function<bool(Json &)> &mutate,
                         const std::vector<std::pair<long long, std::string>> &patches) -> bool {
    if (!write_mutated_header_sparse(source_model, dest, mutate)) return false;
    if (patches.empty()) return true;
    FILE *file = std::fopen(dest.c_str(), "rb");
    if (file == nullptr) return false;
    std::uint64_t header_len = 0;
    const bool header_ok = std::fread(&header_len, sizeof(header_len), 1, file) == 1;
    std::fclose(file);
    if (!header_ok) return false;
    FILE *out = std::fopen(dest.c_str(), "r+b");
    if (out == nullptr) return false;
    bool ok = true;
    for (const auto &patch : patches) {
      if (::fseeko(out, static_cast<off_t>(8 + header_len + patch.first), SEEK_SET) != 0 ||
          std::fwrite(patch.second.data(), 1, patch.second.size(), out) != patch.second.size()) {
        ok = false;
        break;
      }
    }
    std::fclose(out);
    return ok;
  };
  auto sparse_case = [&](const std::string &slug, const ManifestSource &base,
                         const std::function<bool(Json &)> &mutate, const std::vector<std::string> &needles,
                         const std::string &label,
                         const std::vector<std::pair<long long, std::string>> &patches = {}) {
    const std::string dir = make_dir(slug, base, false);
    check(write_config_mutated(configs.at(base.name), dir + "/config.json", [](Json &) {}),
          slug + ": derived config written");
    const std::function<bool(Json &)> identity = [](Json &) { return true; };
    const bool written = write_sparse(base.path + "/model.safetensors", dir + "/model.safetensors",
                                      mutate ? mutate : identity, patches);
    check(written, label + ": derived sparse safetensors written");
    if (written) run_reject(dir, needles, label);
  };

  sparse_case("missing-scales", *plain,
              [&](Json &h) { return erase_header_tensor(h, gate + ".scales"); },
              {gate + ".scales", "missing tensor", "U8 FP8 E4M3FN group scale bytes required"},
              "NVFP4 module missing .scales tensor rejected naming tensor/expected encoding");
  sparse_case("missing-weight", *plain,
              [&](Json &h) { return erase_header_tensor(h, qproj + ".weight"); },
              {qproj + ".weight", "missing tensor", "packed U32 weight required"},
              "NVFP4 module missing .weight tensor rejected naming tensor");
  sparse_case("unexpected-biases", *plain, [&](Json &h) {
                Json entry = Json::object();
                entry.set("dtype", Json("BF16"));
                entry.set("shape", Json::parse("[3584,64]"));
                entry.set("data_offsets", Json::parse("[0,0]"));
                h.set(gate + ".biases", entry);
                return true;
              },
              {gate + ".biases", "unexpected biases tensor", "nvfp4 mode carries no biases"},
              "unexpected .biases tensor on plain NVFP4 module rejected explicitly");
  sparse_case("unexpected-global-scale", *plain, [&](Json &h) {
                Json entry = Json::object();
                entry.set("dtype", Json("F32"));
                entry.set("shape", Json::parse("[]"));
                entry.set("data_offsets", Json::parse("[0,4]"));
                h.set(gate + ".global_scale", entry);
                return true;
              },
              {gate + ".global_scale", "unexpected global_scale tensor", "does not enable global_scale"},
              "unexpected .global_scale tensor on plain NVFP4 module rejected explicitly");
  sparse_case("missing-global-scale", *gscale,
              [&](Json &h) { return erase_header_tensor(h, gate + ".global_scale"); },
              {gate + ".global_scale", "missing tensor", "F32 scalar global_scale required"},
              "NVFP4 rule global_scale=true but scalar tensor missing rejected naming tensor",
              gscale_valid_patches);
  sparse_case("wrong-global-scale-dtype", *gscale,
              [&](Json &h) { return replace_header_tensor_dtype(h, gate + ".global_scale", "F16"); },
              {gate + ".global_scale", "has dtype 'F16'", "expected F32 scalar global_scale"},
              "NVFP4 global_scale dtype F16 rejected naming expected F32", gscale_valid_patches);
  sparse_case("wrong-global-scale-shape", *gscale,
              [&](Json &h) { return replace_header_tensor_shape(h, gate + ".global_scale", {1}); },
              {gate + ".global_scale", "has shape [1]", "expected [] scalar F32 (4 bytes)"},
              "NVFP4 global_scale non-scalar shape [1] rejected naming expected [] scalar F32",
              gscale_valid_patches);
  sparse_case("wrong-scales-shape-group-32", *plain,
              [&](Json &h) { return replace_header_tensor_shape(h, gate + ".scales", {3584, 32}); },
              {gate + ".scales", "has shape [3584, 32]", "expected [3584, 64]"},
              "NVFP4 group scales shaped for group_size=32 ([3584,32]) rejected with expected [3584,64]");
  sparse_case("wrong-scales-dtype", *plain,
              [&](Json &h) { return replace_header_tensor_dtype(h, gate + ".scales", "F32"); },
              {gate + ".scales", "has dtype 'F32'", "expected U8 FP8 E4M3FN group scale bytes"},
              "NVFP4 group scales dtype F32 rejected naming expected U8 FP8 E4M3FN bytes");
  sparse_case("wrong-weight-dtype", *plain,
              [&](Json &h) { return replace_header_tensor_dtype(h, gate + ".weight", "U16"); },
              {gate + ".weight", "has dtype 'U16'", "expected U32 packed uint32"},
              "NVFP4 weight dtype U16 rejected naming expected U32");
  sparse_case("wrong-weight-shape", *plain,
              [&](Json &h) { return replace_header_tensor_shape(h, gate + ".weight", {3584, 64}); },
              {gate + ".weight", "has shape [3584, 64]", "expected logical [3584, 1024]"},
              "NVFP4 packed weight shape inconsistent with canonical logical [3584,1024] rejected");
  sparse_case("missing-high-precision", *plain,
              [&](Json &h) { return erase_header_tensor(h, "model.language_model.layers.0.linear_attn.A_log"); },
              {"model.language_model.layers.0.linear_attn.A_log", "missing tensor"},
              "missing high-precision A_log tensor rejected naming tensor");
  sparse_case("non-text-tensor", *plain, [&](Json &h) {
                Json entry = Json::object();
                entry.set("dtype", Json("BF16"));
                entry.set("shape", Json::parse("[1]"));
                entry.set("data_offsets", Json::parse("[0,0]"));
                h.set("model.visual.blocks.0.attn.qkv.weight", entry);
                return true;
              },
              {"unsupported non-text tensor", "model.visual.blocks.0.attn.qkv.weight"},
              "non-text tensor in NVFP4 text package rejected with scope diagnostic");
  {
    long long scales_offset = 0;
    check(tensor_offset(*plain, gate + ".scales", &scales_offset),
          "NVFP4 group-scale payload offset resolved for E4M3FN NaN derived copies");
    sparse_case("invalid-e4m3fn-scale-nan-7f", *plain, nullptr,
                {gate + ".scales", "invalid E4M3FN NaN scale code 0x7F", "row 0 group 0"},
                "NVFP4 group scale E4M3FN NaN code 0x7F rejected locating row/group",
                {{scales_offset, std::string("\x7f", 1)}});
    sparse_case("invalid-e4m3fn-scale-nan-ff", *plain, nullptr,
                {gate + ".scales", "invalid E4M3FN NaN scale code 0xFF", "row 0 group 1"},
                "NVFP4 group scale E4M3FN NaN code 0xFF rejected locating row/group",
                {{scales_offset + 1, std::string("\xff", 1)}});
  }
  {
    long long gs_offset = 0;
    check(tensor_offset(*gscale, gate + ".global_scale", &gs_offset),
          "NVFP4 global_scale payload offset resolved for invalid scalar derived copies");
    struct BadGlobalScale {
      const char *slug;
      float value;
      const char *label;
    };
    const std::vector<BadGlobalScale> bad_values = {
        {"invalid-global-scale-zero", 0.0f, "NVFP4 global_scale zero rejected naming finite positive requirement"},
        {"invalid-global-scale-negative", -1.0f, "NVFP4 global_scale negative rejected naming finite positive requirement"},
        {"invalid-global-scale-nan", std::numeric_limits<float>::quiet_NaN(),
         "NVFP4 global_scale NaN rejected naming finite positive requirement"},
        {"invalid-global-scale-inf", std::numeric_limits<float>::infinity(),
         "NVFP4 global_scale +inf rejected naming finite positive requirement"},
    };
    for (const BadGlobalScale &bad : bad_values) {
      std::vector<std::pair<long long, std::string>> patches = gscale_valid_patches;
      patches.emplace_back(gs_offset, f32_payload(bad.value));
      sparse_case(bad.slug, *gscale, nullptr,
                  {gate + ".global_scale", "must be a finite positive float32 scalar"},
                  bad.label, patches);
    }
  }
  {
    const std::string dir = scratch + "/missing-tokenizer";
    fs::create_directories(dir);
    fs::create_symlink(plain->path + "/config.json", dir + "/config.json");
    fs::create_symlink(plain->path + "/model.safetensors", dir + "/model.safetensors");
    run_reject(dir, {"missing 'tokenizer.json'"}, "missing tokenizer.json rejected with diagnostic");
  }
  {
    const std::string dir = scratch + "/missing-model";
    fs::create_directories(dir);
    fs::create_symlink(plain->path + "/config.json", dir + "/config.json");
    fs::create_symlink(plain->path + "/tokenizer.json", dir + "/tokenizer.json");
    run_reject(dir, {"missing 'model.safetensors'"}, "missing model.safetensors rejected with diagnostic");
  }
  check(snapshot_tree(plain->path) == plain_before && snapshot_tree(gscale->path) == gscale_before &&
            snapshot_tree(mixed->path) == mixed_before,
        "all three read-only NVFP4 source directories keep inode/mtime/size/SHA-256 unchanged after derived rejection runs");
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <ghost-ane-embed> <wemm-mlx-nvfp4-sources-manifest.json> [reference.json] [--rejections-only]\n", argv[0]);
    return 2;
  }
  const std::string exe = argv[1];
  const std::string manifest_path = argv[2];
  const std::string reference_path = argc >= 4 && argv[3][0] != '-'
      ? argv[3]
      : "tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json";
  const bool rejections_only = argc >= 4 && std::string(argv[argc - 1]) == "--rejections-only";
  std::error_code ec;
  if (manifest_path.empty() || !fs::is_regular_file(manifest_path, ec)) {
    std::printf("SKIP  T53b2 WeMM MLX NVFP4 sources manifest not provided or missing: '%s'\n", manifest_path.c_str());
    return 77;
  }
  if (!rejections_only && !fs::is_regular_file(reference_path, ec)) {
    std::printf("SKIP  T53b2 same-source CPU FP32 NVFP4 reference missing: '%s'\n", reference_path.c_str());
    return 77;
  }
  std::vector<ManifestSource> manifest;
  std::string error;
  if (!load_sources_manifest(manifest_path, &manifest, &error)) {
    std::fprintf(stderr, "cannot load sources manifest: %s\n", error.c_str());
    return 1;
  }
  std::map<std::string, RefSource> references;
  if (!rejections_only && !load_reference(reference_path, &references, &error)) {
    std::fprintf(stderr, "cannot load reference vectors: %s\n", error.c_str());
    return 1;
  }
  const std::string temp_root = make_temp_dir("ghostane-t53b2-blackbox");
  const std::string home = temp_root + "/home";
  const std::string tmpdir = temp_root + "/tmp";
  fs::create_directories(home, ec);
  fs::create_directories(tmpdir, ec);
  ::setenv("TMPDIR", tmpdir.c_str(), 1);
  const std::string scratch = temp_root + "/rejects";
  fs::create_directories(scratch, ec);
  if (manifest.empty()) {
    std::fprintf(stderr, "sources manifest contains no sources\n");
    fs::remove_all(temp_root, ec);
    return 1;
  }
  std::string first_source_name;
  std::map<int, std::string> first_signatures;
  if (rejections_only) {
    verify_rejection(exe, manifest, scratch, home, tmpdir);
  } else {
    check(manifest.size() == 3, "sources manifest lists the 3 T53b2 NVFP4 WeMM text packs (plain nvfp4, nvfp4+global_scale, mixed overrides)");
    verify_rejection(exe, manifest, scratch, home, tmpdir);
    for (const ManifestSource &source : manifest) {
      const auto ref_it = references.find(source.name);
      if (ref_it == references.end()) {
        check(false, source.name + ": same-source reference present in " + reference_path);
        continue;
      }
      test_source(exe, source, ref_it->second, home, tmpdir, temp_root, &first_signatures, &first_source_name);
      if (first_source_name == source.name) {
        test_fp16_request_mode(exe, source, ref_it->second, home, tmpdir, temp_root, first_source_name, first_signatures);
      }
    }
  }
  fs::remove_all(temp_root, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
