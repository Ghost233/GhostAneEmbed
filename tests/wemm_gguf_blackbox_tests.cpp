// Black-box acceptance tests for T26 WeMM GGUF text-pack import: real
// ghost-ane-embed process over CLI/HTTP, per-source same-source CPU FP32
// dequantized references, tensor mapping/type audit in the prepared cache
// manifest, source_dtype cache/IndexSignature isolation across 5 bf16_prefix
// dimensions, warm cache hit, read-only source preservation, missing-media
// capability honesty, and read-only derived rejection diagnostics. Skipped
// (exit 77) when no WeMM GGUF sources manifest or reference JSON is available.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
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
  if (created == nullptr) { std::perror("mkdtemp"); std::exit(2); }
  return std::string(created);
}

std::string make_temp_path(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  const int fd = ::mkstemp(buffer.data());
  if (fd < 0) { std::perror("mkstemp"); std::exit(2); }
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

FileState stat_file(const std::string &path) {
  FileState state;
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return state;
  state.inode = static_cast<std::uint64_t>(st.st_ino);
  state.mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
  state.bytes = static_cast<std::uint64_t>(st.st_size);
  state.sha256 = ghostane::sha256_file(path);
  return state;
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
  child.output_path = make_temp_path("ghostane-t26-log");
  const int out_fd = ::open(child.output_path.c_str(), O_WRONLY | O_TRUNC);
  if (out_fd < 0) { std::perror("open"); std::exit(2); }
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
  const int status = wait_for_exit(child.pid, 30000);
  child.pid = -1;
  return status;
}

std::uint16_t reserve_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) { std::perror("bind"); std::exit(2); }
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
  timeval timeout{900, 0};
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
    char buffer[65536];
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
};

struct RefSource {
  std::string name;
  std::string source_dtype;
  std::map<std::string, int> tensor_type_counts;
  std::vector<RefCase> cases;
};

struct ManifestSource {
  std::string name;
  std::string path;
  std::string expected_source_dtype;
};

const std::vector<int> kDimensions = {64, 128, 256, 512, 1024};
const char *kWemmConversion = "gguf-per-tensor-source-dequant-to-cpu-fp32-then-ane-fp16";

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
    if (const Json *counts = entry.find("tensor_type_counts"); counts != nullptr && counts->is_object()) {
      for (const auto &kv : counts->as_object()) {
        if (kv.second.is_number()) source.tensor_type_counts[kv.first] = static_cast<int>(kv.second.as_number());
      }
    }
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
    source.name = string_field(entry, "name");
    source.path = string_field(entry, "path");
    source.expected_source_dtype = string_field(entry, "expected_source_dtype");
    out->push_back(std::move(source));
  }
  return true;
}

std::string path_basename(const std::string &path) {
  const std::size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string expected_preimage(const std::string &aggregate_sha, int dim, const std::string &source_dtype) {
  return "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=" + std::to_string(dim) +
         "|normalization=bf16_prefix|weight_source_sha256=" + aggregate_sha +
         "|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=" + source_dtype;
}

std::string log_field(const std::string &log, const std::string &key) {
  const std::size_t pos = log.find(key);
  if (pos == std::string::npos) return {};
  std::size_t start = pos + key.size();
  while (start < log.size() && log[start] == ' ') ++start;
  std::size_t end = start;
  while (end < log.size() && log[end] != ' ' && log[end] != '\r' && log[end] != '\n') ++end;
  return log.substr(start, end - start);
}

std::string compact_json(const Json &value) { return value.dump(-1); }

struct RunningEngine {
  Child child;
  std::uint16_t port = 0;
};

RunningEngine start_engine(const std::string &exe, const std::string &model_path, const std::string &cache_dir,
                           const std::vector<std::string> &extra_args, const std::string &home,
                           const std::string &tmpdir) {
  RunningEngine running;
  running.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_path, "--host", "127.0.0.1", "--port",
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
      if (ended == running.child.pid) { running.child.pid = -1; return false; }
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
  const int status = running.child.pid > 0 ? stop_child(running.child) : -1;
  std::string log = read_file(running.child.output_path);
  log += "\n__exit_status=" + std::to_string(status) + "\n";
  return log;
}

struct EmbeddingReply {
  int status = 0;
  bool connected = false;
  bool ok = false;
  std::string raw_preview;
  std::string error;
  std::vector<double> embedding;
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
  if (http.status != 200) { reply.error = reply.raw_preview; return reply; }
  std::string parse_error;
  const auto root = parse_json(http.body, &parse_error);
  if (!root || !root->is_object()) { reply.error = "invalid JSON: " + parse_error; return reply; }
  const Json *data = root->find("data");
  if (data == nullptr || !data->is_array() || data->as_array().empty()) { reply.error = "missing data[0]"; return reply; }
  const Json &first = data->as_array().front();
  bool numbers_ok = false;
  reply.embedding = number_array(first.find("embedding"), &numbers_ok);
  if (!numbers_ok) { reply.error = "data[0].embedding is not a numeric array"; return reply; }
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

using VectorMap = std::map<std::pair<std::string, int>, std::vector<double>>;

double collect_vectors(std::uint16_t port, const ManifestSource &source, const RefSource &ref,
                       const std::string &aggregate_sha, VectorMap *out, bool warm) {
  const bool high_precision = source.expected_source_dtype.rfind("f16", 0) == 0 ||
                              source.expected_source_dtype.rfind("bf16", 0) == 0 ||
                              source.expected_source_dtype.rfind("f32", 0) == 0;
  const double threshold = high_precision ? 0.999 : 0.995;
  double worst_cosine = 1.0;
  for (const RefCase &ref_case : ref.cases) {
    for (const int dim : kDimensions) {
      const auto ref_it = ref_case.embeddings.find(dim);
      if (ref_it == ref_case.embeddings.end()) {
        check(false, source.name + ": reference vector " + ref_case.id + "/" + std::to_string(dim) + " present");
        continue;
      }
      const EmbeddingReply reply = request_embedding(port, ref_case.input, dim);
      const std::string label = source.name + " " + (warm ? "warm " : "cold ") + ref_case.id + " dim=" + std::to_string(dim);
      check(reply.connected && reply.status == 200 && reply.ok, label + ": HTTP 200 and embedding[0]");
      if (!reply.ok) continue;
      check(static_cast<int>(reply.embedding.size()) == dim && all_finite(reply.embedding),
            label + ": finite output with width " + std::to_string(dim));
      const double norm = l2_norm(reply.embedding);
      const double c = cosine(reply.embedding, ref_it->second);
      worst_cosine = std::min(worst_cosine, c);
      check(std::fabs(norm - 1.0) <= 0.005, label + ": L2-normalized (norm=" + std::to_string(norm) + ")");
      check(c >= threshold, label + ": same-source CPU FP32 cosine " + std::to_string(c) + " >= " + std::to_string(threshold));
      check(reply.prompt_tokens == ref_case.token_count, label + ": usage prompt_tokens=" + std::to_string(reply.prompt_tokens) +
            " matches reference token count " + std::to_string(ref_case.token_count));
      check(reply.echoed_dimensions == dim, label + ": response dimensions echoed");
      check(reply.source_dtype == source.expected_source_dtype && reply.requested_quant == "original" &&
                reply.effective_profile == "ane-fp16+cpu-fp32" && reply.profile == "ane-fp16+cpu-fp32",
            label + ": response reports original/ane-fp16+cpu-fp32/source_dtype=" + source.expected_source_dtype);
      const std::string expected_sig = ghostane::sha256_bytes(expected_preimage(aggregate_sha, dim, source.expected_source_dtype));
      check(reply.index_signature == expected_sig, label + ": per-dimension GGUF IndexSignature matches expected preimage");
      (*out)[{ref_case.id, dim}] = reply.embedding;
    }
  }
  return worst_cosine;
}

void audit_props(const ManifestSource &source, const std::string &aggregate_sha, const std::string &file_sha,
                 std::uint16_t port, const std::string &label) {
  const HttpResult props = http_request(port, "GET", "/props", "");
  std::string parse_error;
  const auto root = parse_json(props.body, &parse_error);
  const bool root_ok = props.status == 200 && root && root->is_object();
  check(root_ok, label + ": GET /props 200 valid JSON");
  if (!root_ok) return;
  check(string_field(*root, "underlying_model") == "wemm-embedding-omni-0.9b" &&
            string_field(*root, "model") == "wemm-embedding-omni-0.9b", label + ": canonical WeMM model id");
  check(string_field(*root, "requested_quant") == "original" &&
            string_field(*root, "source_dtype") == source.expected_source_dtype &&
            string_field(*root, "effective_profile") == "ane-fp16+cpu-fp32" &&
            string_field(*root, "profile") == "ane-fp16+cpu-fp32" &&
            string_field(*root, "compute_units") == "privateANE+CPU",
        label + ": /props reports original, source_dtype=" + source.expected_source_dtype + ", ane-fp16+cpu-fp32, privateANE+CPU");
  check(string_field(*root, "weight_conversion") == kWemmConversion &&
            string_field(*root, "weight_precision") == "fp16" &&
            string_field(*root, "activation_precision") == "fp16",
        label + ": per-tensor GGUF conversion route and actual fp16/fp16 execution precision");
  check(string_field(*root, "normalization") == "bf16_prefix" && string_field(*root, "pooling") == "last" &&
            string_field(*root, "pooling_normalization") == "bf16_prefix" &&
            string_field(*root, "pooling_marker") == "<embedding>" &&
            int_field(*root, "pooling_marker_token_id") == 248077 &&
            int_field(*root, "output_dimensions") == 1024 && int_field(*root, "bucket_tokens") == 64 &&
            int_field(*root, "context_length") == 64,
        label + ": WeMM native last-token pooling over <embedding>, bf16_prefix, 1024-d, 64-token short bucket");
  bool dims_ok = false;
  const std::vector<double> dims = number_array(root->find("mrl_dimensions"), &dims_ok);
  std::vector<int> dims_i;
  for (double d : dims) dims_i.push_back(static_cast<int>(d));
  check(dims_ok && dims_i == kDimensions, label + ": MRL dimensions [64,128,256,512,1024]");
  bool text_only = false;
  const Json *mods = root->find("modalities");
  if (mods != nullptr && mods->is_array() && mods->as_array().size() == 1 && mods->as_array().front().is_string()) {
    text_only = mods->as_array().front().as_string() == "text";
  }
  check(text_only, label + ": modalities=[text] only (no media capability claimed)");
  const Json *towers = root->find("modality_towers");
  bool towers_honest = towers != nullptr && towers->is_object();
  if (towers_honest) {
    const Json *text = towers->find("text");
    const Json *vision = towers->find("vision");
    const Json *audio = towers->find("audio");
    auto tower_is = [](const Json *t, const char *state, bool available, bool loaded) {
      return t != nullptr && t->is_object() && string_field(*t, "state") == state &&
             t->find("available") != nullptr && t->find("available")->is_bool() && t->find("available")->as_bool() == available &&
             t->find("loaded") != nullptr && t->find("loaded")->is_bool() && t->find("loaded")->as_bool() == loaded;
    };
    towers_honest = tower_is(text, "loaded", true, true) && tower_is(vision, "unavailable", false, false) &&
                    tower_is(audio, "unavailable", false, false);
  }
  check(towers_honest, label + ": /props modality_towers text=loaded, vision/audio=unavailable (missing media not overclaimed)");
  const Json *files = root->find("weight_source_files");
  const std::string basename = path_basename(source.path);
  bool files_ok = files != nullptr && files->is_object() && files->as_object().size() == 1 &&
                  string_field(*files, basename.c_str()) == file_sha;
  check(files_ok, label + ": /props weight_source_files pins single read-only GGUF basename + SHA-256");
  const std::string aggregate = ghostane::compute_weight_source_sha256({{basename, file_sha}});
  check(aggregate == aggregate_sha && string_field(*root, "weight_source_sha256") == aggregate_sha,
        label + ": /props aggregate weight_source_sha256 matches single GGUF source hash");
  const Json *sigs = root->find("index_signatures");
  bool sigs_ok = sigs != nullptr && sigs->is_object();
  for (int dim : kDimensions) {
    const std::string key = std::to_string(dim);
    const std::string expected_sig = ghostane::sha256_bytes(expected_preimage(aggregate_sha, dim, source.expected_source_dtype));
    if (!sigs_ok || string_field(*sigs, key.c_str()) != expected_sig) sigs_ok = false;
  }
  check(sigs_ok, label + ": all 5 /props IndexSignatures append source_dtype=" + source.expected_source_dtype + " to their preimages");
  const HttpResult models = http_request(port, "GET", "/v1/models", "");
  const auto mroot = parse_json(models.body, &parse_error);
  const Json *mdata = mroot && mroot->is_object() ? mroot->find("data") : nullptr;
  const bool model_entry_ok = mdata != nullptr && mdata->is_array() && !mdata->as_array().empty() &&
                              mdata->as_array().front().is_object();
  check(models.status == 200 && model_entry_ok &&
            string_field(mdata->as_array().front(), "source_dtype") == source.expected_source_dtype &&
            string_field(mdata->as_array().front(), "weight_source_sha256") == aggregate_sha &&
            string_field(mdata->as_array().front(), "underlying_model") == "wemm-embedding-omni-0.9b",
        label + ": /v1/models data[0] mirrors source_dtype, source fingerprint and WeMM model id");
}

void audit_manifest_and_blobs(const std::string &cache_dir, const std::string &cold_log, const ManifestSource &source,
                              const RefSource &ref, const std::string &file_sha, std::uint64_t source_bytes,
                              const std::string &label, std::string *manifest_text, std::string *index_text) {
  const std::string cache_key = log_field(cold_log, "cache_key=");
  const std::string entry_dir = cache_dir + "/wemm-ane-fp16/" + cache_key;
  const std::string manifest_path = entry_dir + "/manifest.json";
  *manifest_text = read_file(manifest_path);
  std::string parse_error;
  const auto manifest = parse_json(*manifest_text, &parse_error);
  const bool parsed = !cache_key.empty() && manifest && manifest->is_object();
  check(parsed, label + ": cold cache manifest present and parseable at " + entry_dir + "/manifest.json");
  if (!parsed) return;
  check(string_field(*manifest, "format_version") == "wemm-ane-fp16-repack-v3" &&
            string_field(*manifest, "profile") == "ane-fp16" &&
            string_field(*manifest, "requested_quant") == "original" &&
            string_field(*manifest, "source_kind") == "gguf" &&
            string_field(*manifest, "source_dtype") == source.expected_source_dtype &&
            string_field(*manifest, "cache_key") == cache_key &&
            string_field(*manifest, "config_sha256") == file_sha &&
            string_field(*manifest, "weights_sha256") == file_sha,
        label + ": manifest pins format/profile/requested_quant/source_kind=gguf/source_dtype/config_sha256=weights_sha256=GGUF file SHA");
  check(int_field(*manifest, "weights_bytes") == static_cast<long long>(source_bytes) &&
            int_field(*manifest, "layers") == 24 && int_field(*manifest, "gdn_layers") == 18 &&
            int_field(*manifest, "full_attention_layers") == 6 && int_field(*manifest, "kernel_count") == 96 &&
            int_field(*manifest, "bucket_tokens") == 64,
        label + ": manifest records source bytes, 24 layers (18 GDN + 6 full attention) and 96 ANE kernels");
  const Json *gguf = manifest->find("gguf_source");
  bool gguf_ok = gguf != nullptr && gguf->is_object() && string_field(*gguf, "format") == "gguf" &&
                 string_field(*gguf, "general_architecture") == "qwen35" &&
                 string_field(*gguf, "source_dtype") == source.expected_source_dtype &&
                 int_field(*gguf, "tensor_count") == 320 && int_field(*gguf, "text_tensor_count") == 320;
  if (const Json *counts = gguf != nullptr ? gguf->find("tensor_type_counts") : nullptr; counts != nullptr && counts->is_object()) {
    std::map<std::string, int> actual;
    for (const auto &kv : counts->as_object()) if (kv.second.is_number()) actual[kv.first] = static_cast<int>(kv.second.as_number());
    gguf_ok = gguf_ok && actual == ref.tensor_type_counts;
  } else {
    gguf_ok = false;
  }
  check(gguf_ok, label + ": manifest gguf_source records qwen35, 320 text tensors and exact per-type counts");
  const Json *tensors = gguf != nullptr ? gguf->find("tensors") : nullptr;
  auto find_mapping = [&](const std::string &canonical) -> const Json * {
    if (tensors == nullptr || !tensors->is_array()) return nullptr;
    for (const Json &item : tensors->as_array()) {
      if (item.is_object() && string_field(item, "canonical") == canonical) return &item;
    }
    return nullptr;
  };
  const Json *ffn = find_mapping("model.language_model.layers.0.mlp.gate_proj.weight");
  const Json *norm = find_mapping("model.language_model.layers.0.input_layernorm.weight");
  const Json *ssm_a = find_mapping("model.language_model.layers.0.linear_attn.A_log");
  const Json *gdn_norm = find_mapping("model.language_model.layers.0.linear_attn.norm.weight");
  const Json *embed = find_mapping("model.language_model.embed_tokens.weight");
  check(tensors != nullptr && tensors->is_array() && tensors->as_array().size() == 320 &&
            ffn != nullptr && string_field(*ffn, "gguf") == "blk.0.ffn_gate.weight" &&
            string_field(*ffn, "transform") == "none" &&
            norm != nullptr && string_field(*norm, "gguf") == "blk.0.attn_norm.weight" &&
            string_field(*norm, "transform") == "plus_one_subtract" &&
            ssm_a != nullptr && string_field(*ssm_a, "gguf") == "blk.0.ssm_a" &&
            string_field(*ssm_a, "transform") == "neg_exp_a_log_to_log" &&
            gdn_norm != nullptr && string_field(*gdn_norm, "gguf") == "blk.0.ssm_norm.weight" &&
            string_field(*gdn_norm, "transform") == "none" &&
            embed != nullptr && string_field(*embed, "gguf") == "token_embd.weight",
        label + ": manifest contains full 320-entry canonical<->GGUF mapping with per-tensor transform names");
  const Json *kernels = manifest->find("kernels");
  bool kernels_ok = kernels != nullptr && kernels->is_array() && kernels->as_array().size() == 96;
  long long blob_total = 0;
  if (kernels_ok) {
    for (const Json &k : kernels->as_array()) {
      if (!k.is_object()) { kernels_ok = false; break; }
      const std::string tag = string_field(k, "tag");
      const long long in = int_field(k, "input_features");
      const long long out = int_field(k, "output_features");
      const long long bytes = int_field(k, "bytes");
      if (tag.empty() || in <= 0 || out <= 0 || bytes != in * out * 2) { kernels_ok = false; break; }
      struct stat st {};
      const std::string blob = entry_dir + "/" + tag + ".fp16";
      if (::stat(blob.c_str(), &st) != 0 || st.st_size != bytes) { kernels_ok = false; break; }
      if (string_field(k, "weight_precision") != "fp16") { kernels_ok = false; break; }
      blob_total += bytes;
    }
  }
  check(kernels_ok && blob_total == int_field(*manifest, "cached_weight_bytes") && int_field(*manifest, "kernel_count") == 96,
        label + ": 96 fp16 kernel blobs present with exact manifest sizes (24 layers * 4 real ANE kernels)");
  // Index file
  const std::string canonical = fs::weakly_canonical(source.path).string();
  const std::string identity = canonical + "\nrequested_quant=original\nsource_dtype=" + source.expected_source_dtype;
  const std::string index_path = cache_dir + "/wemm-ane-fp16/index-" + ghostane::sha256_bytes(identity) + ".json";
  *index_text = read_file(index_path);
  const auto index = parse_json(*index_text, &parse_error);
  check(index && index->is_object() && string_field(*index, "source_dtype") == source.expected_source_dtype &&
            string_field(*index, "source_kind") == "gguf" &&
            string_field(*index, "cache_key") == cache_key &&
            string_field(*index, "weights_sha256") == file_sha &&
            string_field(*index, "config_sha256") == file_sha &&
            string_field(*index, "model_dir") == canonical &&
            int_field(*index, "kernel_count") == 96,
        label + ": index keyed by canonical GGUF path + requested_quant + source_dtype records source_kind/gguf, SHA and cache_key");
}

void test_source(const std::string &exe, const ManifestSource &source, const RefSource &ref,
                 const std::string &home, const std::string &tmpdir, const std::string &run_root) {
  std::printf("\n[%s: %s]\n", source.name.c_str(), source.path.c_str());
  const FileState before = stat_file(source.path);
  check(before.bytes > 0 && before.sha256.size() == 64, source.name + ": read-only source snapshot before");
  const std::string aggregate_sha = ghostane::compute_weight_source_sha256({{path_basename(source.path), before.sha256}});
  const std::string cache_dir = run_root + "/" + source.name + "-cache";
  std::error_code ec;
  fs::create_directories(cache_dir, ec);

  // Cold preparation + service.
  RunningEngine cold = start_engine(exe, source.path, cache_dir, {}, home, tmpdir);
  int loading = 0;
  double ready_ms = 0.0;
  const bool ready_cold = wait_engine_ready(cold, 1800000, &loading, &ready_ms);
  check(ready_cold, source.name + ": cold service became ready over /health (" + std::to_string(ready_ms) + " ms)");
  VectorMap cold_vectors;
  std::string cold_log;
  std::string manifest_cold, index_cold;
  if (ready_cold) {
    audit_props(source, aggregate_sha, before.sha256, cold.port, source.name + " cold");
    const HttpResult orders = http_request(cold.port, "GET", "/v1/models", "");
    check(has(orders.body, "wemm-embedding-omni-0.9b"), source.name + ": /v1/models lists loaded WeMM model");
    const double worst_cosine = collect_vectors(cold.port, source, ref, aggregate_sha, &cold_vectors, false);
    std::printf("info %s cold worst same-source cosine = %.9f\n", source.name.c_str(), worst_cosine);
    cold_log = stop_engine(cold);
    check(has(cold_log, "__exit_status=0"), source.name + ": cold SIGTERM exit 0");
    check(has(cold_log, "wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96") &&
              has(cold_log, "cache_hit=false") && has(cold_log, "cache_status=miss_prepared") &&
              has(cold_log, "source_dtype=" + source.expected_source_dtype) &&
              has(cold_log, "source_weights_sha256=" + before.sha256) &&
              has(cold_log, "weight_conversion=" + std::string(kWemmConversion)) &&
              has(cold_log, "requested_quant=original source_dtype=" + source.expected_source_dtype +
                                " effective_profile=ane-fp16+cpu-fp32"),
          source.name + ": cold log records 24 layers/96 real ANE kernels, cache miss, source_dtype, conversion and GGUF SHA");
    std::size_t kernel_lines = 0;
    const std::string marker = "wemm kernel ";
    for (std::size_t pos = cold_log.find(marker); pos != std::string::npos; pos = cold_log.find(marker, pos + 1)) ++kernel_lines;
    check(kernel_lines == 96, source.name + ": cold log lists exactly 96 per-kernel ANE preparation lines (got " +
                                  std::to_string(kernel_lines) + ")");
    check(has(cold_log, "device=ane+cpu") && has(cold_log, "formal_ane_success=true") &&
              has(cold_log, "vision tower: state=unavailable available=no") &&
              has(cold_log, "audio tower: state=unavailable available=no"),
          source.name + ": cold log records real private ANE trunk and unavailable media towers");
    audit_manifest_and_blobs(cache_dir, cold_log, source, ref, before.sha256, before.bytes, source.name + " cold",
                             &manifest_cold, &index_cold);
  } else {
    cold_log = stop_engine(cold);
    std::printf("cold log tail: %.1500s\n", cold_log.c_str());
  }
  check(stat_file(source.path) == before, source.name + ": read-only source unchanged after cold preparation/load/requests");

  // Warm cache hit + deterministic vectors.
  if (ready_cold) {
    RunningEngine warm = start_engine(exe, source.path, cache_dir, {}, home, tmpdir);
    loading = 0;
    ready_ms = 0.0;
    const bool ready_warm = wait_engine_ready(warm, 600000, &loading, &ready_ms);
    check(ready_warm, source.name + ": warm service became ready (" + std::to_string(ready_ms) + " ms)");
    if (ready_warm) {
      audit_props(source, aggregate_sha, before.sha256, warm.port, source.name + " warm");
      VectorMap warm_vectors;
      const double worst_cosine = collect_vectors(warm.port, source, ref, aggregate_sha, &warm_vectors, true);
      std::printf("info %s warm worst same-source cosine = %.9f\n", source.name.c_str(), worst_cosine);
      const std::string warm_log = stop_engine(warm);
      check(has(warm_log, "__exit_status=0"), source.name + ": warm SIGTERM exit 0");
      check(has(warm_log, "wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96") &&
                has(warm_log, "cache_hit=true") && has(warm_log, "cache_status=hit") &&
                has(warm_log, "weights_hash_ms=0.0") &&
                has(warm_log, "source_dtype=" + source.expected_source_dtype),
            source.name + ": warm log records 24 layers/96 kernels, cache hit, no GGUF rehash, same source_dtype");
      double warm_max_diff = 0.0;
      bool all_equal = warm_vectors.size() == cold_vectors.size();
      for (const auto &entry : cold_vectors) {
        const auto it = warm_vectors.find(entry.first);
        if (it == warm_vectors.end()) { all_equal = false; break; }
        for (std::size_t i = 0; i < entry.second.size(); ++i) {
          warm_max_diff = std::max(warm_max_diff, std::fabs(entry.second[i] - it->second[i]));
        }
      }
      check(all_equal && warm_max_diff <= 1e-6, source.name + ": cold vs warm vectors consistent across all cases/dims (max_abs_diff=" +
                                                   std::to_string(warm_max_diff) + ")");
      std::string manifest_warm, index_warm;
      const std::string cache_key = log_field(cold_log, "cache_key=");
      const std::string dir = cache_dir + "/wemm-ane-fp16/" + cache_key;
      manifest_warm = read_file(dir + "/manifest.json");
      const std::string canonical = fs::weakly_canonical(source.path).string();
      const std::string identity = canonical + "\nrequested_quant=original\nsource_dtype=" + source.expected_source_dtype;
      index_warm = read_file(cache_dir + "/wemm-ane-fp16/index-" + ghostane::sha256_bytes(identity) + ".json");
      check(!manifest_cold.empty() && manifest_cold == manifest_warm && !index_cold.empty() && index_cold == index_warm,
            source.name + ": warm cache hit leaves manifest.json and index JSON byte-identical");
      check(stat_file(source.path) == before, source.name + ": read-only source unchanged after warm run");
    } else {
      stop_engine(warm);
    }
  }
}

// --- Sparse read-only GGUF derived rejection files (only header bytes written; payload holes are zero valid blocks) ---
struct Layout {
  std::vector<std::uint8_t> header;
  std::size_t metadata_end = 0;
  std::size_t info_end = 0;
  std::size_t data_start = 0;
  std::uint64_t tensor_count = 0;
  std::vector<std::pair<std::string, std::size_t>> tensor_type_offsets;
  std::uint64_t max_tensor_end = 0;
};

bool read_layout(const std::string &path, Layout *out, std::string *error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { *error = "cannot open layout source"; return false; }
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) { *error = "cannot stat layout source"; return false; }
  const std::size_t read_len = std::min<std::size_t>(static_cast<std::size_t>(st.st_size), 48ull << 20);
  out->header.resize(read_len);
  in.read(reinterpret_cast<char *>(out->header.data()), static_cast<std::streamsize>(read_len));
  if (!in) { *error = "cannot read layout header"; return false; }
  auto u32 = [&](std::size_t p) { return static_cast<std::uint32_t>(out->header[p]) | (static_cast<std::uint32_t>(out->header[p + 1]) << 8) | (static_cast<std::uint32_t>(out->header[p + 2]) << 16) | (static_cast<std::uint32_t>(out->header[p + 3]) << 24); };
  auto u64 = [&](std::size_t p) { std::uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(out->header[p + i]) << (8 * i); return v; };
  if (out->header.size() < 24 || std::memcmp(out->header.data(), "GGUF", 4) != 0) { *error = "bad layout source"; return false; }
  const std::uint64_t kv_count = u64(16);
  out->tensor_count = u64(8);
  std::size_t pos = 24;
  auto skip_string = [&](std::size_t p, std::string *s, std::size_t *next) { const std::uint64_t len = u64(p); if (s) s->assign(reinterpret_cast<const char *>(out->header.data() + p + 8), static_cast<std::size_t>(len)); *next = p + 8 + static_cast<std::size_t>(len); };
  for (std::uint64_t i = 0; i < kv_count; ++i) {
    std::size_t next = 0;
    skip_string(pos, nullptr, &next);
    pos = next;
    const std::uint32_t type = u32(pos);
    pos += 4;
    if (type == 4 || type == 5 || type == 6) pos += 4;
    else if (type == 0 || type == 1 || type == 7) pos += 1;
    else if (type == 2 || type == 3) pos += 2;
    else if (type == 10 || type == 11 || type == 12) pos += 8;
    else if (type == 8) { skip_string(pos, nullptr, &next); pos = next; }
    else if (type == 9) {
      const std::uint32_t et = u32(pos);
      const std::uint64_t count = u64(pos + 4);
      pos += 12;
      if (et == 8) { for (std::uint64_t j = 0; j < count; ++j) { skip_string(pos, nullptr, &next); pos = next; } }
      else {
        std::size_t sz = 0;
        if (et == 0 || et == 1 || et == 7) sz = 1;
        else if (et == 2 || et ==3) sz = 2;
        else if (et == 4 || et == 5 || et == 6) sz = 4;
        else if (et == 10 || et == 11 || et == 12) sz = 8;
        else { *error = "unsupported layout array type"; return false; }
        pos += static_cast<std::size_t>(count) * sz;
      }
    } else { *error = "unsupported layout metadata type"; return false; }
  }
  out->metadata_end = pos;
  out->tensor_type_offsets.clear();
  out->max_tensor_end = 0;
  for (std::uint64_t i = 0; i < out->tensor_count; ++i) {
    std::string name;
    std::size_t next = 0;
    skip_string(pos, &name, &next);
    pos = next;
    const std::uint32_t ndims = u32(pos);
    pos += 4;
    std::uint64_t elements = 1;
    std::vector<std::uint64_t> dims;
    for (std::uint32_t d = 0; d < ndims; ++d) { const std::uint64_t dim = u64(pos); pos += 8; dims.push_back(dim); elements *= dim; }
    const std::size_t type_off = pos;
    out->tensor_type_offsets.emplace_back(name, type_off);
    const std::uint32_t type = u32(pos);
    pos += 4;
    const std::uint64_t offset = u64(pos);
    pos += 8;
    std::uint64_t byte_size = 0;
    if (type == 0) byte_size = elements * 4;
    else if (type == 1 || type == 30) byte_size = elements * 2;
    else if (type == 8) byte_size = elements / 32 * 34;
    else if (type == 10) byte_size = elements / 256 * 84;
    else if (type == 11) byte_size = elements / 256 * 110;
    else if (type == 12) byte_size = elements / 256 * 144;
    else if (type == 13) byte_size = elements / 256 * 176;
    else if (type == 14) byte_size = elements / 256 * 210;
    else byte_size = 0;
    out->max_tensor_end = std::max(out->max_tensor_end, offset + byte_size);
  }
  out->info_end = pos;
  const std::size_t alignment = 32;
  out->data_start = (out->info_end + alignment - 1) / alignment * alignment;
  return true;
}

bool write_mutated_sparse(const std::string &source, const std::string &dest, const Layout &layout,
                          const std::function<void(std::vector<std::uint8_t> &)> &mutate) {
  std::vector<std::uint8_t> header(layout.header.begin(), layout.header.begin() + static_cast<std::ptrdiff_t>(layout.data_start));
  mutate(header);
  const std::size_t original_size = static_cast<std::size_t>(stat_file(source).bytes);
  const int fd = ::open(dest.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  std::size_t written = 0;
  bool ok = true;
  while (written < header.size()) {
    const ssize_t n = ::write(fd, header.data() + written, header.size() - written);
    if (n <= 0) { ok = false; break; }
    written += static_cast<std::size_t>(n);
  }
  if (ok) ok = ::ftruncate(fd, static_cast<off_t>(original_size)) == 0;
  ::close(fd);
  return ok;
}

void verify_rejections(const std::string &exe, const ManifestSource &source, const std::string &scratch,
                       const std::string &home, const std::string &tmpdir) {
  std::printf("\n[rejection diagnostics: illegal/missing/non-text GGUF rejected with exit 1 before ANE]\n");
  auto run_reject = [&](const std::string &path, const std::vector<std::string> &needles, const std::string &label) {
    Child child = spawn_child(exe, {"--pack-only", "-m", path, "--cache-dir", scratch + "/cache"},
                              build_env(home, tmpdir));
    const int status = wait_for_exit(child.pid, 60000);
    const std::string log = read_file(child.output_path);
    bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 1;
    for (const std::string &needle : needles) ok = ok && has(log, needle);
    check(ok, label);
    if (!ok) std::printf("  status=%d log: %.1400s\n", status, log.c_str());
  };
  run_reject(scratch + "/does-not-exist.gguf", {"cannot open", "does-not-exist.gguf"}, "nonexistent GGUF path rejected exit 1 naming path");
  const std::string not_gguf = scratch + "/not-gguf.gguf";
  check(write_file(not_gguf, "this is not a GGUF file\n"), "non-GGUF text file written");
  run_reject(not_gguf, {"not a GGUF", "bad magic"}, "non-GGUF file rejected exit 1 with GGUF diagnostic");

  Layout layout;
  std::string error;
  const bool layout_ok = read_layout(source.path, &layout, &error);
  check(layout_ok && layout.tensor_count == 320 && layout.data_start > 1000000, "official GGUF header layout readable for sparse derived rejections: " + error);
  if (!layout_ok) return;
  const std::string base = scratch + "/derived";
  fs::create_directories(base);

  auto reject_sparse = [&](const std::string &name, const std::function<void(std::vector<std::uint8_t> &)> &mutate,
                           const std::vector<std::string> &needles, const std::string &label) {
    const std::string path = base + "/" + name + ".gguf";
    const bool written = write_mutated_sparse(source.path, path, layout, mutate);
    check(written, label + ": sparse derived file written");
    if (written) run_reject(path, needles, label);
  };
  reject_sparse("bad-magic", [](std::vector<std::uint8_t> &h) { h[0] = 'X'; }, {"not a GGUF", "bad magic"},
                "bad GGUF magic rejected exit 1");
  {
    const std::string path = base + "/truncated.gguf";
    check(write_file(path, "GGUF\x03\x00\x00"), "truncated header file written");
    run_reject(path, {"unexpected end of file", "GGUF"}, "truncated GGUF header rejected exit 1");
  }
  reject_sparse("wrong-architecture", [](std::vector<std::uint8_t> &h) {
    const std::string needle = "qwen35";
    const auto it = std::search(h.begin(), h.begin() + static_cast<std::ptrdiff_t>(1000), needle.begin(), needle.end());
    if (it != h.begin() + 1000) std::memcpy(&*it, "qwen36", 6);
  }, {"qwen36", "architecture"}, "non-WeMM GGUF architecture rejected exit 1 naming architecture");
  reject_sparse("missing-wemm-key", [](std::vector<std::uint8_t> &h) {
    const std::string needle = "wemm.embedding_token_id";
    const auto it = std::search(h.begin(), h.end(), needle.begin(), needle.end());
    if (it != h.end()) (*it) = 'x';
  }, {"wemm.embedding_token_id", "missing"}, "WeMM GGUF missing wemm.embedding_token_id rejected exit 1 naming key");
  reject_sparse("missing-tensor", [](std::vector<std::uint8_t> &h) {
    const std::uint64_t count = 319;
    for (int i = 0; i < 8; ++i) h[8 + i] = static_cast<std::uint8_t>((count >> (8 * i)) & 0xffu);
  }, {"missing tensor", "blk.23.post_attention_norm.weight"},
      "WeMM GGUF with a missing text-trunk tensor rejected exit 1 naming the tensor");
  reject_sparse("unsupported-type", [&](std::vector<std::uint8_t> &h) {
    for (const auto &entry : layout.tensor_type_offsets) {
      if (entry.first == "blk.0.ssm_dt.bias") {
        const std::uint32_t type = 2;  // Q4_0: unsupported legacy quant type
        for (int i = 0; i < 4; ++i) h[entry.second + i] = static_cast<std::uint8_t>((type >> (8 * i)) & 0xffu);
      }
    }
  }, {"blk.0.ssm_dt.bias", "unsupported ggml type", "Q4_0"},
      "WeMM GGUF unsupported tensor type rejected exit 1 naming tensor and type");
  {
    // Extra vision/media tensor appended to a valid qwen35 WeMM pack.
    std::vector<std::uint8_t> prefix(layout.header.begin(), layout.header.begin() + static_cast<std::ptrdiff_t>(layout.info_end));
    const std::uint64_t count = layout.tensor_count + 1;
    for (int i = 0; i < 8; ++i) prefix[8 + i] = static_cast<std::uint8_t>((count >> (8 * i)) & 0xffu);
    const std::string extra_name = "model.visual.blocks.0.attn.qkv.weight";
    auto append_u32 = [](std::vector<std::uint8_t> &v, std::uint32_t x) { for (int i = 0; i < 4; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xffu)); };
    auto append_u64 = [](std::vector<std::uint8_t> &v, std::uint64_t x) { for (int i = 0; i < 8; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xffu)); };
    append_u64(prefix, extra_name.size());
    prefix.insert(prefix.end(), extra_name.begin(), extra_name.end());
    append_u32(prefix, 2);
    append_u64(prefix, 16);
    append_u64(prefix, 16);
    append_u32(prefix, 30);  // BF16
    const std::uint64_t extra_offset = (layout.max_tensor_end + 31) / 32 * 32;
    append_u64(prefix, extra_offset);
    while (prefix.size() % 32 != 0) prefix.push_back(0);
    const std::size_t new_data_start = prefix.size();
    const std::size_t payload_bytes = 16 * 16 * 2;
    const std::size_t new_size = new_data_start + static_cast<std::size_t>(extra_offset) + payload_bytes;
    std::vector<std::uint8_t> no_data;
    const std::string path = base + "/extra-non-text-tensor.gguf";
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    bool written = fd >= 0;
    if (written) {
      std::size_t off = 0;
      while (off < prefix.size()) {
        const ssize_t n = ::write(fd, prefix.data() + off, prefix.size() - off);
        if (n <= 0) { written = false; break; }
        off += static_cast<std::size_t>(n);
      }
      if (written) written = ::ftruncate(fd, static_cast<off_t>(new_size)) == 0;
      ::close(fd);
    }
    check(written, "extra vision/media tensor derived GGUF written sparsely");
    if (written) run_reject(path, {"model.visual.blocks.0.attn.qkv.weight", "non-text", "text-trunk"},
                            "WeMM GGUF with extra vision/media tensor rejected exit 1 as non-text");
  }
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <ghost-ane-embed> <wemm-gguf-sources-manifest.json> [reference.json] [--rejections-only]\n", argv[0]);
    return 2;
  }
  const std::string exe = argv[1];
  const std::string manifest_path = argv[2];
  const std::string reference_path = argc >= 4 && argv[3][0] != '-'
      ? argv[3]
      : "tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json";
  const bool rejections_only = argc >= 4 && std::string(argv[argc - 1]) == "--rejections-only";
  std::error_code ec;
  if (manifest_path.empty() || !fs::is_regular_file(manifest_path, ec)) {
    std::printf("SKIP  T26 WeMM GGUF sources manifest not provided or missing: '%s'\n", manifest_path.c_str());
    return 77;
  }
  if (!rejections_only && !fs::is_regular_file(reference_path, ec)) {
    std::printf("SKIP  T26 same-source CPU FP32 reference missing: '%s'\n", reference_path.c_str());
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
  const std::string temp_root = make_temp_dir("ghostane-t26-blackbox");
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
  // Rejections always run against the first formal source; they fail before any ANE work.
  verify_rejections(exe, manifest.front(), scratch, home, tmpdir);
  if (!rejections_only) {
    for (const ManifestSource &source : manifest) {
      const auto ref_it = references.find(source.name);
      if (ref_it == references.end()) {
        check(false, source.name + ": same-source reference present in " + reference_path);
        continue;
      }
      test_source(exe, source, ref_it->second, home, tmpdir, temp_root);
    }
  }
  fs::remove_all(temp_root, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
