// Black-box acceptance tests for T28: original vs explicit fp16 --ane-quant on
// both formal serving paths (EmbeddingGemma 2 Core ML and WeMM 0.9B private ANE).
// Drives the real ghost-ane-embed process through its public CLI and HTTP API,
// checks official-reference vectors, metadata/profile reporting, cache-key and
// manifest separation, cross-mode invalidation, read-only source discipline.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "ane_quant.h"
#include "ane_w8a8.h"
#include "wemm_npz.h"
#include "wemm_w8a8_calibration.h"
#include "wemm_weights.h"

extern char **environ;

namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_failures = 0;
std::string g_wemm_original_sig, g_wemm_fp16_sig, g_wemm_original_key, g_wemm_fp16_key;
std::map<std::string, std::string> g_wemm_original_sigs, g_wemm_fp16_sigs;
std::vector<std::vector<double>> g_wemm_original_vectors, g_wemm_fp16_vectors;

void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
}

std::string make_temp_dir(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *dir = ::mkdtemp(buffer.data());
  if (dir == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return std::string(dir);
}

void make_dirs(const std::string &path) {
  std::string current;
  for (const char c : path) {
    current.push_back(c);
    if (c == '/' && current.size() > 1) ::mkdir(current.c_str(), 0700);
  }
  ::mkdir(current.c_str(), 0700);
}

void remove_tree(const std::string &path) {
  std::error_code ec;
  fs::remove_all(path, ec);
}

std::vector<std::string> build_env(const std::string &home, const std::string &tmpdir) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("HOME=", 0) == 0 || entry.rfind("CFFIXED_USER_HOME=", 0) == 0 ||
        entry.rfind("TMPDIR=", 0) == 0 || entry.rfind("GHOST_ANE_EMBED_CACHE_DIR=", 0) == 0 ||
        entry.rfind("GHOSTANE_ANE_LIBRARY_PATH=", 0) == 0) {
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
  const std::string pattern = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") +
                              "/ghostane-t28-out-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  const int out_fd = ::mkstemp(buffer.data());
  if (out_fd < 0) {
    std::perror("mkstemp");
    std::exit(2);
  }
  child.output_path = buffer.data();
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
  const int status = wait_for_exit(child.pid, 15000);
  child.pid = -1;
  return status;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

struct Capture {
  int status = -1;
  bool timed_out = false;
  std::string output;
};

Capture run_capture(const std::string &exe, const std::vector<std::string> &args, int timeout_ms = 30000,
                    const std::string &home = "", const std::string &tmpdir = "") {
  std::vector<std::string> env;
  if (home.empty()) {
    for (char **item = environ; item != nullptr && *item != nullptr; ++item) env.push_back(*item);
  } else {
    env = build_env(home, tmpdir);
  }
  Child child = spawn_child(exe, args, env);
  const int status = wait_for_exit(child.pid, timeout_ms);
  child.pid = -1;
  Capture capture;
  capture.status = status;
  capture.timed_out = (status == -1) || (status == 9) || (timeout_ms <= 0);
  capture.output = read_file(child.output_path);
  ::unlink(child.output_path.c_str());
  return capture;
}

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
  timeval timeout{120, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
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
    char buffer[8192];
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

double l2_norm(const std::vector<double> &v) {
  double sum = 0.0;
  for (double x : v) sum += x * x;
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

double max_abs_diff(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size()) return 1e9;
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
  return worst;
}

bool all_finite(const std::vector<double> &v) {
  for (double x : v) if (!std::isfinite(x)) return false;
  return true;
}

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

std::string string_field(const ghostane::json::Value *root, const char *key) {
  if (root == nullptr) return "";
  const ghostane::json::Value *v = root->find(key);
  return string_is(v, "") ? "" : (v && v->type == ghostane::json::Value::Type::String ? v->string : "");
}

std::vector<double> number_array(const ghostane::json::Value *value) {
  std::vector<double> out;
  if (value == nullptr || value->type != ghostane::json::Value::Type::Array) return out;
  for (const auto &item : value->array) {
    if (item.type != ghostane::json::Value::Type::Number) return {};
    out.push_back(item.number);
  }
  return out;
}

std::string log_field(const std::string &line, const std::string &key) {
  const std::string needle = " " + key + "=";
  const std::size_t start = line.find(needle);
  if (start == std::string::npos) return "";
  std::size_t pos = start + needle.size();
  std::size_t end = pos;
  while (end < line.size() && line[end] != ' ') ++end;
  return line.substr(pos, end - pos);
}

std::string log_line_with(const std::string &log, const std::string &needle) {
  const std::size_t start = log.find(needle);
  if (start == std::string::npos) return "";
  const std::size_t line_start = log.rfind('\n', start);
  const std::size_t line_end = log.find('\n', start);
  return log.substr(line_start == std::string::npos ? 0 : line_start + 1,
                    (line_end == std::string::npos ? log.size() : line_end) -
                        (line_start == std::string::npos ? 0 : line_start + 1));
}

struct RefCase {
  std::string id;
  std::string input;
  std::vector<double> embedding;
};

struct ModelSpec {
  std::string label;
  std::string model_dir;
  std::string reference_dir;
  bool wemm = false;
  std::string expected_source_dtype;
  std::string expected_effective_profile;
  std::size_t expected_dimensions = 768;
  double norm_tolerance = 0.01;
  double cosine_threshold = 0.999;
};

bool load_reference(const ModelSpec &spec, std::vector<RefCase> *cases, std::string *error) {
  try {
    if (!spec.wemm) {
      const auto root = ghostane::json::parse(read_file(spec.reference_dir + "/cases.json"), error);
      if (!root.has_value()) return false;
      const auto *list = root->find("cases");
      if (list == nullptr || list->type != ghostane::json::Value::Type::Array) return false;
      for (const auto &item : list->array) {
        RefCase c;
        c.id = string_field(&item, "id");
        c.input = string_field(&item, "input");
        c.embedding = number_array(item.find("embedding"));
        if (c.id.empty() || c.input.empty() || c.embedding.size() != 768) return false;
        cases->push_back(std::move(c));
      }
      return !cases->empty();
    }
    const auto manifest = ghostane::json::parse(read_file(spec.reference_dir + "/manifest.json"), error);
    if (!manifest.has_value()) return false;
    const auto *list = manifest->find("cases");
    if (list == nullptr || list->type != ghostane::json::Value::Type::Array) return false;
    const auto vectors = ghostane::read_npz(spec.reference_dir + "/vectors.npz");
    for (const auto &item : list->array) {
      RefCase c;
      c.id = string_field(&item, "id");
      c.input = string_field(&item, "text");
      const auto it = vectors.find(c.id + "__1024");
      if (c.id.empty() || c.input.empty() || it == vectors.end() || it->second.values.size() != 1024) return false;
      for (const float v : it->second.values) c.embedding.push_back(static_cast<double>(v));
      cases->push_back(std::move(c));
    }
    return !cases->empty();
  } catch (const std::exception &e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

struct EmbedResult {
  int status = 0;
  bool json_ok = false;
  std::vector<double> values;
  std::string requested_quant;
  std::string source_dtype;
  std::string effective_profile;
  std::string profile;
  std::string weight_conversion;
  std::string weight_precision;
  std::string activation_precision;
  std::string weight_quantization;
  std::string weight_storage;
  std::string index_signature;
  std::string normalization;
  int64_t dimensions = -1;
};

EmbedResult request_embedding(std::uint16_t port, const std::string &text) {
  EmbedResult reply;
  const std::string body = "{\"input\":" + ghostane::json::quote(text) + "}";
  const HttpResult http = http_request(port, "POST", "/v1/embeddings", body);
  reply.status = http.status;
  if (http.status != 200) return reply;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root.has_value()) return reply;
  reply.json_ok = true;
  reply.requested_quant = string_field(&*root, "requested_quant");
  reply.source_dtype = string_field(&*root, "source_dtype");
  reply.effective_profile = string_field(&*root, "effective_profile");
  reply.profile = string_field(&*root, "profile");
  reply.weight_conversion = string_field(&*root, "weight_conversion");
  reply.weight_precision = string_field(&*root, "weight_precision");
  reply.activation_precision = string_field(&*root, "activation_precision");
  reply.weight_quantization = string_field(&*root, "weight_quantization");
  reply.weight_storage = string_field(&*root, "weight_storage");
  reply.index_signature = string_field(&*root, "index_signature");
  reply.normalization = string_field(&*root, "normalization");
  if (const auto *dims = root->find("dimensions"); dims && dims->type == ghostane::json::Value::Type::Number &&
                                                dims->number_is_integer) {
    reply.dimensions = dims->integer;
  }
  const auto *data = root->find("data");
  if (data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1) {
    reply.values = number_array(data->array[0].find("embedding"));
  }
  return reply;
}

struct Observation {
  bool ready = false;
  double ready_ms = 0.0;
  int exit_code = -1;
  std::string log;
  std::string port_error;
  int props_status = 0;
  int models_status = 0;
  std::string props_requested_quant, props_source_dtype, props_effective_profile, props_profile;
  std::string props_weight_conversion, props_index_signature, props_index_preimage;
  std::string props_weight_precision, props_activation_precision, props_weight_quantization, props_weight_storage;
  std::map<std::string, std::string> props_signatures;
  std::string models_requested_quant, models_source_dtype, models_effective_profile, models_profile;
  std::string models_weight_conversion, models_index_signature;
  std::string models_weight_precision, models_activation_precision, models_weight_quantization, models_weight_storage;
  std::map<std::string, std::string> models_signatures;
  std::vector<EmbedResult> embeds;
};

Observation observe_service(const std::string &exe, const ModelSpec &spec, const std::vector<RefCase> &cases,
                            const std::vector<std::string> &extra_args, const std::string &cache_dir,
                            const std::string &home, const std::string &tmpdir, int timeout_ms,
                            bool expect_saw_loading = false) {
  Observation obs;
  const std::uint16_t port = reserve_free_port();
  std::vector<std::string> args = {"-m", spec.model_dir, "--host", "127.0.0.1", "--port", std::to_string(port),
                                   "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  auto start = std::chrono::steady_clock::now();
  Child child = spawn_child(exe, args, build_env(home, tmpdir));
  const int wait_connect_ms = 30000;
  int waited = 0;
  while (!try_connect(port, 100)) {
    int status = 0;
    if (::waitpid(child.pid, &status, WNOHANG) == child.pid) {
      obs.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -2;
      child.pid = -1;
      obs.log = read_file(child.output_path);
      ::unlink(child.output_path.c_str());
      return obs;
    }
    if (waited >= wait_connect_ms) break;
    ::usleep(10000);
    waited += 10;
  }
  bool saw_loading = false;
  while (waited < timeout_ms) {
    const HttpResult health = http_request(port, "GET", "/health", "");
    if (health.status == 503 && has(health.body, "loading")) saw_loading = true;
    if (health.status == 200 && has(health.body, "ok")) {
      obs.ready = true;
      obs.ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      break;
    }
    int status = 0;
    if (::waitpid(child.pid, &status, WNOHANG) == child.pid) {
      obs.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -2;
      child.pid = -1;
      break;
    }
    ::usleep(20000);
    waited += 20;
  }
  if (expect_saw_loading) check(saw_loading, "service observed 503 loading before ready");
  if (obs.ready) {
    const HttpResult props = http_request(port, "GET", "/props", "");
    const HttpResult models = http_request(port, "GET", "/v1/models", "");
    obs.props_status = props.status;
    obs.models_status = models.status;
    std::string error;
    const auto props_root = ghostane::json::parse(props.body, &error);
    if (props_root.has_value()) {
      obs.props_requested_quant = string_field(&*props_root, "requested_quant");
      obs.props_source_dtype = string_field(&*props_root, "source_dtype");
      obs.props_effective_profile = string_field(&*props_root, "effective_profile");
      obs.props_profile = string_field(&*props_root, "profile");
      obs.props_weight_conversion = string_field(&*props_root, "weight_conversion");
      obs.props_weight_precision = string_field(&*props_root, "weight_precision");
      obs.props_activation_precision = string_field(&*props_root, "activation_precision");
      obs.props_weight_quantization = string_field(&*props_root, "weight_quantization");
      obs.props_weight_storage = string_field(&*props_root, "weight_storage");
      obs.props_index_signature = string_field(&*props_root, "index_signature");
      obs.props_index_preimage = string_field(&*props_root, "index_signature_preimage");
      if (const auto *sigs = props_root->find("index_signatures");
          sigs && sigs->type == ghostane::json::Value::Type::Object) {
        for (const auto &entry : sigs->object) {
          if (entry.second.type == ghostane::json::Value::Type::String) {
            obs.props_signatures[entry.first] = entry.second.string;
          }
        }
      }
    }
    const auto models_root = ghostane::json::parse(models.body, &error);
    if (models_root.has_value()) {
      if (const auto *data = models_root->find("data"); data && data->type == ghostane::json::Value::Type::Array &&
                                                          data->array.size() == 1) {
        const auto &entry = data->array[0];
        obs.models_requested_quant = string_field(&entry, "requested_quant");
        obs.models_source_dtype = string_field(&entry, "source_dtype");
        obs.models_effective_profile = string_field(&entry, "effective_profile");
        obs.models_profile = string_field(&entry, "profile");
        obs.models_weight_conversion = string_field(&entry, "weight_conversion");
        obs.models_weight_precision = string_field(&entry, "weight_precision");
        obs.models_activation_precision = string_field(&entry, "activation_precision");
        obs.models_weight_quantization = string_field(&entry, "weight_quantization");
        obs.models_weight_storage = string_field(&entry, "weight_storage");
        obs.models_index_signature = string_field(&entry, "index_signature");
        if (const auto *sigs = entry.find("index_signatures");
            sigs && sigs->type == ghostane::json::Value::Type::Object) {
          for (const auto &sig : sigs->object) {
            if (sig.second.type == ghostane::json::Value::Type::String) {
              obs.models_signatures[sig.first] = sig.second.string;
            }
          }
        }
      }
    }
    for (const RefCase &c : cases) obs.embeds.push_back(request_embedding(port, c.input));
  }
  if (child.pid > 0) {
    const int status = stop_child(child);
    obs.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? 128 + WTERMSIG(status) : -2);
  }
  obs.log = read_file(child.output_path);
  ::unlink(child.output_path.c_str());
  return obs;
}

std::string hex64_like(const std::string &value) {
  if (value.size() != 64) return "";
  for (const char c : value) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return "";
  }
  return value;
}

void check_quant_fields(const Observation &obs, const std::string &mode, const ModelSpec &spec,
                        const std::string &label) {
  check(obs.props_status == 200 && obs.props_requested_quant == mode &&
            obs.props_source_dtype == spec.expected_source_dtype &&
            obs.props_effective_profile == spec.expected_effective_profile &&
            obs.props_profile == spec.expected_effective_profile && !obs.props_weight_conversion.empty(),
        label + ": /props reports requested_quant=" + mode + ", source_dtype=" + spec.expected_source_dtype +
            ", effective_profile/profile=" + spec.expected_effective_profile + ", weight_conversion");
  check(obs.models_status == 200 && obs.models_requested_quant == mode &&
            obs.models_source_dtype == spec.expected_source_dtype &&
            obs.models_effective_profile == spec.expected_effective_profile &&
            obs.models_profile == spec.expected_effective_profile && !obs.models_weight_conversion.empty(),
        label + ": /v1/models data[0] reports the same requested_quant/source_dtype/effective_profile/profile");
  bool all_embeds_ok = !obs.embeds.empty();
  for (const EmbedResult &e : obs.embeds) {
    if (e.status != 200 || !e.json_ok || e.requested_quant != mode ||
        e.source_dtype != spec.expected_source_dtype || e.effective_profile != spec.expected_effective_profile ||
        e.profile != spec.expected_effective_profile || e.weight_conversion.empty() ||
        e.index_signature.empty()) {
      all_embeds_ok = false;
    }
  }
  check(all_embeds_ok, label + ": every /v1/embeddings response reports requested_quant/source_dtype/"
                          "effective_profile/profile and index_signature");
}

void check_vectors(const ModelSpec &spec, const Observation &obs, const std::vector<RefCase> &cases,
                   const std::string &mode, const std::string &label, std::vector<std::vector<double>> *out,
                   double *min_cosine) {
  const std::size_t count = std::min(obs.embeds.size(), cases.size());
  check(count == cases.size() && !cases.empty(), label + ": received one embedding response per official case");
  bool all_finite_ok = true, all_dims_ok = true, all_norm_ok = true, all_cos_ok = true;
  double worst_norm_error = 0.0;
  double minimum_cos = 1.0;
  std::vector<std::vector<double>> vectors;
  for (std::size_t i = 0; i < count; ++i) {
    const EmbedResult &e = obs.embeds[i];
    const std::vector<double> &ref = cases[i].embedding;
    const bool finite = all_finite(e.values);
    const bool dims_ok = e.values.size() == spec.expected_dimensions && e.dimensions ==
                                                                           static_cast<int64_t>(spec.expected_dimensions);
    const double norm = l2_norm(e.values);
    const double norm_err = std::fabs(norm - 1.0);
    const double cos = cosine(e.values, ref);
    all_finite_ok = all_finite_ok && finite;
    all_dims_ok = all_dims_ok && dims_ok;
    all_norm_ok = all_norm_ok && norm_err <= spec.norm_tolerance;
    all_cos_ok = all_cos_ok && cos >= spec.cosine_threshold;
    worst_norm_error = std::max(worst_norm_error, norm_err);
    minimum_cos = std::min(minimum_cos, cos);
    std::printf("  %s mode=%s case=%s status=%d dims=%zu finite=%s norm=%0.9f norm_err=%0.3e "
                "cosine_official=%0.12f max_abs_official=%0.9f\n",
                label.c_str(), mode.c_str(), cases[i].id.c_str(), e.status, e.values.size(), finite ? "true" : "false",
                norm, norm_err, cos, max_abs_diff(e.values, ref));
    vectors.push_back(e.values);
  }
  check(all_finite_ok, label + ": all vectors finite");
  check(all_dims_ok, label + ": all vectors have the expected dimension and response dimensions");
  check(all_norm_ok, label + ": all vectors are L2-normalized within tolerance (worst norm error " +
                          std::to_string(worst_norm_error) + ")");
  check(all_cos_ok, label + ": all vectors clear official reference cosine threshold " +
                          std::to_string(spec.cosine_threshold) + " (min " + std::to_string(minimum_cos) + ")");
  if (out != nullptr) *out = std::move(vectors);
  if (min_cosine != nullptr) *min_cosine = minimum_cos;
}

void check_readonly_snapshot_equal(const std::string &model_dir, const std::string &label,
                                   const std::map<std::string, std::pair<std::uintmax_t, long long>> &before) {
  std::map<std::string, std::pair<std::uintmax_t, long long>> after;
  std::error_code ec;
  for (fs::recursive_directory_iterator it(model_dir, fs::directory_options::none, ec), end;
       !ec && it != end; it.increment(ec)) {
    if (!fs::is_regular_file(it->path(), ec)) continue;
    struct stat st {};
    if (::stat(it->path().c_str(), &st) != 0) continue;
    after[fs::relative(it->path(), model_dir).generic_string()] = {
        static_cast<std::uintmax_t>(st.st_size),
        static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec};
  }
  check(after == before, label + ": read-only source files (size, mtime, inventory) are unchanged after all runs");
}

std::map<std::string, std::pair<std::uintmax_t, long long>> snapshot_tree(const std::string &root) {
  std::map<std::string, std::pair<std::uintmax_t, long long>> entries;
  std::error_code ec;
  for (fs::recursive_directory_iterator it(root, fs::directory_options::none, ec), end;
       !ec && it != end; it.increment(ec)) {
    if (!fs::is_regular_file(it->path(), ec)) continue;
    struct stat st {};
    if (::stat(it->path().c_str(), &st) != 0) continue;
    entries[fs::relative(it->path(), root).generic_string()] = {
        static_cast<std::uintmax_t>(st.st_size),
        static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec};
  }
  return entries;
}

void run_model_suite(const std::string &exe, const ModelSpec &spec, const std::string &temp_root) {
  std::printf("\n[%s: --ane-quant original vs explicit fp16]\n", spec.label.c_str());
  std::vector<RefCase> cases;
  std::string ref_error;
  const bool ref_ok = load_reference(spec, &cases, &ref_error);
  check(ref_ok, spec.label + ": loaded official reference cases" + (ref_ok ? "" : " (" + ref_error + ")"));
  if (!ref_ok) return;

  const auto source_before = snapshot_tree(spec.model_dir);
  const std::string home = temp_root + "/" + spec.label + "-home";
  const std::string tmpdir = temp_root + "/" + spec.label + "-tmp";
  const std::string cache_dir = temp_root + "/" + spec.label + "-cache";
  make_dirs(home + "/Library/Caches");
  make_dirs(tmpdir);
  make_dirs(cache_dir);

  double min_cos_original = 0.0, min_cos_fp16 = 0.0;
  Observation original_default, original_explicit, fp16_cold, fp16_warm;
  original_default = observe_service(exe, spec, cases, {}, cache_dir, home, tmpdir, 300000, true);
  check(original_default.ready, spec.label + ": default service (omitted --ane-quant, original) becomes ready in " +
                                    std::to_string(original_default.ready_ms) + " ms");
  if (!original_default.ready) {
    std::printf("----- default service log -----\n%s\n", original_default.log.substr(0, 6000).c_str());
    check_readonly_snapshot_equal(spec.model_dir, spec.label, source_before);
    return;
  }
  check_quant_fields(original_default, "original", spec, spec.label + " default-original");
  std::vector<std::vector<double>> original_vectors;
  check_vectors(spec, original_default, cases, "original", spec.label + " default-original", &original_vectors,
                &min_cos_original);
  check(!has(original_default.props_index_preimage, "requested_quant"),
        spec.label + " original: /props preimage keeps the v1 preimage without a requested_quant suffix");
  for (const auto &entry : original_default.props_signatures) {
    if (original_default.models_signatures.count(entry.first)) {
      check(original_default.models_signatures[entry.first] == entry.second,
            spec.label + " original: /v1/models index_signatures[" + entry.first + "] matches /props");
    }
  }
  check(!original_default.props_index_signature.empty() &&
            original_default.embeds[0].index_signature == original_default.props_index_signature,
        spec.label + " original: /v1/embeddings default-dimension index_signature matches /props");
  check(original_default.exit_code == 0, spec.label + " original: SIGTERM shut down cleanly (exit 0)");

  fp16_cold = observe_service(exe, spec, cases, {"--ane-quant", "fp16"}, cache_dir, home, tmpdir, 300000, true);
  check(fp16_cold.ready, spec.label + ": explicit --ane-quant fp16 service becomes ready in " +
                             std::to_string(fp16_cold.ready_ms) + " ms");
  if (!fp16_cold.ready) {
    std::printf("----- fp16 service log -----\n%s\n", fp16_cold.log.substr(0, 6000).c_str());
    check_readonly_snapshot_equal(spec.model_dir, spec.label, source_before);
    return;
  }
  check_quant_fields(fp16_cold, "fp16", spec, spec.label + " explicit-fp16");
  std::vector<std::vector<double>> fp16_vectors;
  check_vectors(spec, fp16_cold, cases, "fp16", spec.label + " explicit-fp16", &fp16_vectors, &min_cos_fp16);
  check(fp16_cold.props_index_preimage == original_default.props_index_preimage + "|requested_quant=fp16",
        spec.label + " fp16: /props preimage is the original preimage plus |requested_quant=fp16");
  check(fp16_cold.props_index_signature != original_default.props_index_signature &&
            fp16_cold.models_index_signature != original_default.models_index_signature &&
            fp16_cold.embeds[0].index_signature != original_default.embeds[0].index_signature &&
            fp16_cold.props_index_signature == fp16_cold.models_index_signature &&
            fp16_cold.props_index_signature == fp16_cold.embeds[0].index_signature,
        spec.label + " fp16: /props, /v1/models and /v1/embeddings carry the fp16 signature, distinct from original");
  bool all_dims_distinct = original_default.props_signatures.size() == fp16_cold.props_signatures.size();
  for (const auto &entry : original_default.props_signatures) {
    const auto it = fp16_cold.props_signatures.find(entry.first);
    if (it == fp16_cold.props_signatures.end() || it->second == entry.second) all_dims_distinct = false;
  }
  const bool expected_mrl_set =
      spec.wemm ? original_default.props_signatures.size() == 5 &&
                      original_default.props_signatures.count("64") == 1 &&
                      original_default.props_signatures.count("128") == 1 &&
                      original_default.props_signatures.count("256") == 1 &&
                      original_default.props_signatures.count("512") == 1 &&
                      original_default.props_signatures.count("1024") == 1
                : !original_default.props_signatures.empty();
  check(all_dims_distinct && expected_mrl_set,
        spec.label + " fp16: every per-dimension IndexSignature differs from original (WeMM exposes its 5 MRL dimensions)");
  check(fp16_cold.exit_code == 0, spec.label + " fp16: SIGTERM shut down cleanly (exit 0)");

  // Compare measured original vs explicit fp16 outputs on all official inputs.
  bool size_ok = original_vectors.size() == fp16_vectors.size();
  bool compare_finite = true;
  double worst_diff = 0.0, worst_cos = 1.0;
  if (size_ok) {
    for (std::size_t i = 0; i < original_vectors.size(); ++i) {
      const double diff = max_abs_diff(original_vectors[i], fp16_vectors[i]);
      const double cos = cosine(original_vectors[i], fp16_vectors[i]);
      worst_diff = std::max(worst_diff, diff);
      worst_cos = std::min(worst_cos, cos);
      compare_finite = compare_finite && all_finite(fp16_vectors[i]);
      std::printf("  %s original-vs-fp16 case=%s max_abs_diff=%0.9f cosine=%0.12f\n", spec.label.c_str(),
                  cases[i].id.c_str(), diff, cos);
    }
  }
  check(size_ok && compare_finite && worst_cos >= 0.99999 && worst_diff <= 1e-4,
        spec.label + ": original vs fp16 measured outputs are finite and agree (worst max_abs_diff " +
            std::to_string(worst_diff) + ", worst cosine " + std::to_string(worst_cos) + ")");

  // Cache separation: distinct keys/manifests on cold start, warm hits for each mode independently.
  const std::string cache_needle = spec.wemm ? "wemm ANE trunk prepared:" : "coreml cache decision=";
  const std::string original_cold_line = log_line_with(original_default.log, cache_needle);
  const std::string fp16_cold_line = log_line_with(fp16_cold.log, cache_needle);
  check(!original_cold_line.empty() && !fp16_cold_line.empty(),
        spec.label + ": startup logs expose cache decision/key fields for both modes");
  std::string original_key, fp16_key;
  if (spec.wemm) {
    original_key = hex64_like(log_field(original_cold_line, "cache_key"));
    fp16_key = hex64_like(log_field(fp16_cold_line, "cache_key"));
    check(log_field(original_cold_line, "cache_hit") == "false" &&
              has(log_field(original_cold_line, "cache_status"), "miss"),
          spec.label + " original: fresh cache cold start reports cache_hit=false cache_status=miss*");
    check(log_field(fp16_cold_line, "cache_hit") == "false" &&
              has(log_field(fp16_cold_line, "cache_status"), "miss"),
          spec.label + " fp16: fresh cache cold start reports cache_hit=false cache_status=miss*");
    check(log_field(original_cold_line, "profile") == "ane-fp16+cpu-fp32" &&
              log_field(fp16_cold_line, "profile") == "ane-fp16+cpu-fp32",
          spec.label + ": both modes record actual execution profile ane-fp16+cpu-fp32 in the preparation log");
  } else {
    original_key = hex64_like(log_field(original_cold_line, "key"));
    fp16_key = hex64_like(log_field(fp16_cold_line, "key"));
    check(log_field(original_cold_line, "decision") == "miss" && log_field(original_cold_line, "action") == "compile" &&
              log_field(original_cold_line, "compile_calls") == "1",
          spec.label + " original: fresh cache cold start is miss/compile with compile_calls=1");
    check(log_field(fp16_cold_line, "decision") == "miss" && log_field(fp16_cold_line, "action") == "compile" &&
              log_field(fp16_cold_line, "compile_calls") == "1",
          spec.label + " fp16: fresh cache cold start is miss/compile with compile_calls=1");
    check(log_field(original_cold_line, "profile") == "fp16" && log_field(fp16_cold_line, "profile") == "fp16" &&
              log_field(original_cold_line, "compute_units") == "cpuAndNeuralEngine" &&
              log_field(fp16_cold_line, "compute_units") == "cpuAndNeuralEngine",
          spec.label + ": both modes record actual Core ML profile fp16 on cpuAndNeuralEngine");
  }
  check(!original_key.empty() && !fp16_key.empty() && original_key != fp16_key,
        spec.label + ": original key (" + original_key.substr(0, 12) + "...) and fp16 key (" +
            fp16_key.substr(0, 12) + "...) are distinct content-addressed keys");

  // Read and validate the two manifests.
  std::string original_manifest_path, fp16_manifest_path;
  if (spec.wemm) {
    original_manifest_path = cache_dir + "/wemm-ane-fp16/" + original_key + "/manifest.json";
    fp16_manifest_path = cache_dir + "/wemm-ane-fp16/" + fp16_key + "/manifest.json";
  } else {
    original_manifest_path = log_field(original_cold_line, "manifest");
    fp16_manifest_path = log_field(fp16_cold_line, "manifest");
  }
  {
    std::string manifest_error;
    const auto orig_manifest = ghostane::json::parse(read_file(original_manifest_path), &manifest_error);
    const auto fp_manifest = ghostane::json::parse(read_file(fp16_manifest_path), &manifest_error);
    bool manifests_quant_ok = false;
    if (orig_manifest.has_value() && fp_manifest.has_value()) {
      if (spec.wemm) {
        manifests_quant_ok = string_is(orig_manifest->find("requested_quant"), "original") &&
                             string_is(fp_manifest->find("requested_quant"), "fp16") &&
                             string_is(orig_manifest->find("profile"), "ane-fp16") &&
                             string_is(fp_manifest->find("profile"), "ane-fp16");
      } else {
        const auto *orig_config = orig_manifest->find("config");
        const auto *fp_config = fp_manifest->find("config");
        manifests_quant_ok = orig_config && fp_config &&
                             string_is(orig_config->find("requested_quant"), "original") &&
                             string_is(fp_config->find("requested_quant"), "fp16");
      }
    }
    check(manifests_quant_ok,
          spec.label + ": cache manifests record requested_quant=original and requested_quant=fp16 independently");
    check(original_manifest_path != fp16_manifest_path && fs::is_regular_file(original_manifest_path) &&
              fs::is_regular_file(fp16_manifest_path),
          spec.label + ": both cache entries and manifests coexist under distinct paths");
    if (spec.wemm) {
      check(orig_manifest.has_value() && fp_manifest.has_value() &&
                orig_manifest->find("source_dtype") && fp_manifest->find("source_dtype") &&
                string_is(orig_manifest->find("source_dtype"), "bf16-safetensors") &&
                string_is(fp_manifest->find("source_dtype"), "bf16-safetensors"),
            spec.label + ": manifests record actual source_dtype=bf16-safetensors");
    } else {
      check(orig_manifest.has_value() && fp_manifest.has_value() &&
                orig_manifest->find("config")->find("profile") &&
                orig_manifest->find("config")->find("profile")->string == "fp16" &&
                fp_manifest->find("config")->find("profile")->string == "fp16",
            spec.label + ": both manifests record actual config.profile=fp16");
    }
  }

  // Warm explicit original: must hit original entry and match default-original behavior exactly.
  original_explicit = observe_service(exe, spec, cases, {"--ane-quant", "original"}, cache_dir, home, tmpdir, 300000);
  check(original_explicit.ready, spec.label + ": explicit --ane-quant original warm start becomes ready");
  if (original_explicit.ready) {
    const std::string line = log_line_with(original_explicit.log, cache_needle);
    const std::string key = spec.wemm ? hex64_like(log_field(line, "cache_key"))
                                      : hex64_like(log_field(line, "key"));
    const bool hit = spec.wemm ? (log_field(line, "cache_hit") == "true" &&
                                  log_field(line, "cache_status") == "hit")
                               : (log_field(line, "decision") == "hit" &&
                                  log_field(line, "action") == "load" &&
                                  log_field(line, "compile_calls") == "0");
    check(key == original_key && hit,
          spec.label + " explicit-original warm start reuses only the original cache entry (hit, key matches)");
    check_quant_fields(original_explicit, "original", spec, spec.label + " explicit-original-warm");
    check(original_explicit.props_index_signature == original_default.props_index_signature,
          spec.label + " explicit-original warm /props signature equals omitted default original");
    bool same = original_explicit.embeds.size() == original_default.embeds.size();
    double worst = 0.0;
    if (same) {
      for (std::size_t i = 0; i < original_explicit.embeds.size(); ++i) {
        worst = std::max(worst, max_abs_diff(original_explicit.embeds[i].values,
                                             original_default.embeds[i].values));
      }
    }
    check(same && worst <= 1e-6, spec.label + " explicit-original warm vectors match default original (max_abs_diff=" +
                                     std::to_string(worst) + ")");
  }

  // Warm fp16: must hit fp16 entry and match cold fp16 behavior.
  fp16_warm = observe_service(exe, spec, cases, {"--ane-quant", "fp16"}, cache_dir, home, tmpdir, 300000);
  check(fp16_warm.ready, spec.label + ": explicit --ane-quant fp16 warm start becomes ready");
  if (fp16_warm.ready) {
    const std::string line = log_line_with(fp16_warm.log, cache_needle);
    const std::string key = spec.wemm ? hex64_like(log_field(line, "cache_key"))
                                      : hex64_like(log_field(line, "key"));
    const bool hit = spec.wemm ? (log_field(line, "cache_hit") == "true" &&
                                  log_field(line, "cache_status") == "hit")
                               : (log_field(line, "decision") == "hit" &&
                                  log_field(line, "action") == "load" &&
                                  log_field(line, "compile_calls") == "0");
    check(key == fp16_key && key != original_key && hit,
          spec.label + " fp16 warm start reuses only the fp16 cache entry (hit, key matches)");
    check_quant_fields(fp16_warm, "fp16", spec, spec.label + " fp16-warm");
    check(fp16_warm.props_index_signature == fp16_cold.props_index_signature &&
              fp16_warm.props_index_signature != original_explicit.props_index_signature,
          spec.label + " fp16 warm signature equals cold fp16 and differs from original");
    bool same = fp16_warm.embeds.size() == fp16_cold.embeds.size();
    double worst = 0.0;
    if (same) {
      for (std::size_t i = 0; i < fp16_warm.embeds.size(); ++i) {
        worst = std::max(worst, max_abs_diff(fp16_warm.embeds[i].values, fp16_cold.embeds[i].values));
      }
    }
    check(same && worst <= 1e-6, spec.label + " fp16 warm vectors match cold fp16 (max_abs_diff=" +
                                     std::to_string(worst) + ")");
  }

  // Cross-mode manifest tamper: an original entry relabeled as fp16 must never be
  // trusted/reused as original; it must be rejected and rebuilt.
  {
    const std::string needle = "\"requested_quant\": \"original\"";
    std::string original_manifest = read_file(original_manifest_path);
    const std::size_t pos = original_manifest.find(needle);
    check(pos != std::string::npos, spec.label + ": original manifest contains requested_quant=original to cross-label");
    if (pos != std::string::npos) {
      std::string tampered = original_manifest;
      tampered.replace(pos, needle.size(), "\"requested_quant\": \"fp16\"");
      write_file(original_manifest_path, tampered);
      Observation recovered = observe_service(exe, spec, cases, {"--ane-quant", "original"}, cache_dir, home, tmpdir,
                                              300000);
      check(recovered.ready, spec.label + ": original recovers from a cross-mode manifest label");
      const std::string line = log_line_with(recovered.log, cache_needle);
      bool rejected = false;
      if (spec.wemm) {
        rejected = log_field(line, "cache_hit") == "false" &&
                   hex64_like(log_field(line, "cache_key")) == original_key &&
                   has(recovered.log, "requested_quant=original");
      } else {
        rejected = log_field(line, "decision") == "invalid" &&
                   log_field(line, "action") == "compile" &&
                   log_field(line, "compile_calls") == "1" &&
                   hex64_like(log_field(line, "key")) == original_key &&
                   has(log_line_with(recovered.log, "coreml cache decision="), "requested_quant");
      }
      check(rejected, spec.label + ": cross-mode fingerprint/manifest is rejected (never reused) and rebuilt");
      std::string restored = read_file(original_manifest_path);
      check(restored.find(needle) != std::string::npos && restored != tampered,
            spec.label + ": rebuilt original manifest restores requested_quant=original");
      check(recovered.ready && recovered.props_requested_quant == "original" &&
                recovered.embeds.size() == cases.size() &&
                recovered.embeds[0].values.size() == original_default.embeds[0].values.size(),
            spec.label + ": recovered original still reports requested_quant=original and serves vectors");
    }
  }

  check_readonly_snapshot_equal(spec.model_dir, spec.label, source_before);
  if (spec.wemm) {
    g_wemm_original_sig = original_default.props_index_signature;
    g_wemm_fp16_sig = fp16_cold.props_index_signature;
    g_wemm_original_sigs = original_default.props_signatures;
    g_wemm_fp16_sigs = fp16_cold.props_signatures;
    g_wemm_original_key = original_key;
    g_wemm_fp16_key = fp16_key;
    g_wemm_original_vectors = original_vectors;
    g_wemm_fp16_vectors = fp16_vectors;
  }
}

void check_w8_fields(const Observation &obs, const std::string &label) {
  const std::string precision = "int8-per-output-channel-symmetric";
  const std::string profile = "ane-w8a16+cpu-fp32";
  check(obs.props_status == 200 && obs.props_requested_quant == "w8a16" &&
            obs.props_source_dtype == "bf16-safetensors" && obs.props_effective_profile == profile &&
            obs.props_profile == profile && has(obs.props_weight_conversion, "w8a16") &&
            has(obs.props_weight_conversion, "int8") && has(obs.props_weight_conversion, "fp16") &&
            obs.props_weight_precision == precision && obs.props_activation_precision == "fp16" &&
            has(obs.props_weight_storage, "int8-qweight") && has(obs.props_weight_storage, "constexpr-affine-dequantize"),
        label + ": /props reports w8a16 requested_quant, profile ane-w8a16+cpu-fp32, int8 weight precision, fp16 activation precision and dequant storage");
  check(obs.models_status == 200 && obs.models_requested_quant == "w8a16" &&
            obs.models_source_dtype == "bf16-safetensors" && obs.models_effective_profile == profile &&
            obs.models_profile == profile && obs.models_weight_precision == precision &&
            obs.models_activation_precision == "fp16" && has(obs.models_weight_storage, "constexpr-affine-dequantize"),
        label + ": /v1/models data[0] reports the same w8a16 fields");
  bool all_embeds_ok = !obs.embeds.empty();
  for (const EmbedResult &e : obs.embeds) {
    if (e.status != 200 || !e.json_ok || e.requested_quant != "w8a16" ||
        e.source_dtype != "bf16-safetensors" || e.effective_profile != profile || e.profile != profile ||
        e.weight_precision != precision || e.activation_precision != "fp16" ||
        !has(e.weight_storage, "int8-qweight") || !has(e.weight_storage, "constexpr-affine-dequantize") ||
        !has(e.weight_conversion, "w8a16") || e.index_signature.empty()) {
      all_embeds_ok = false;
    }
  }
  check(all_embeds_ok, label + ": every /v1/embeddings response reports requested_quant=w8a16, actual profile, weight_precision, activation_precision and weight_storage");
}

void run_w8a16_suite(const std::string &exe, const ModelSpec &base_spec, const std::string &temp_root) {
  std::printf("\n[%s: --ane-quant w8a16 native private-ANE W8A16]\n", base_spec.label.c_str());
  ModelSpec spec = base_spec;
  spec.expected_effective_profile = "ane-w8a16+cpu-fp32";
  spec.cosine_threshold = 0.995;
  std::vector<RefCase> cases;
  std::string ref_error;
  const bool ref_ok = load_reference(spec, &cases, &ref_error);
  check(ref_ok, spec.label + ": loaded official reference cases for W8A16" + (ref_ok ? "" : " (" + ref_error + ")"));
  if (!ref_ok) return;
  const std::string home = temp_root + "/" + spec.label + "-home";
  const std::string tmpdir = temp_root + "/" + spec.label + "-tmp";
  const std::string cache_dir = temp_root + "/" + spec.label + "-cache";
  make_dirs(home + "/Library/Caches");
  make_dirs(tmpdir);
  make_dirs(cache_dir);
  const auto source_before = snapshot_tree(spec.model_dir);
  const std::vector<std::string> w8_args = {"--ane-quant", "w8a16"};
  Observation cold = observe_service(exe, spec, cases, w8_args, cache_dir, home, tmpdir, 1500000, true);
  check(cold.ready, spec.label + " w8a16: explicit --ane-quant w8a16 service becomes ready in " +
                         std::to_string(cold.ready_ms) + " ms");
  if (!cold.ready) {
    std::printf("----- w8a16 service log -----\n%s\n", cold.log.substr(0, 8000).c_str());
    check_readonly_snapshot_equal(spec.model_dir, spec.label + " w8a16", source_before);
    return;
  }
  check_w8_fields(cold, spec.label + " w8a16 cold");
  std::vector<std::vector<double>> w8_vectors;
  double min_cos_w8 = 0.0;
  check_vectors(spec, cold, cases, "w8a16", spec.label + " w8a16 cold", &w8_vectors, &min_cos_w8);
  check(cold.props_index_preimage.find("|requested_quant=w8a16") != std::string::npos &&
            has(cold.props_index_preimage, "|profile=ane-w8a16+cpu-fp32|") &&
            cold.props_index_signature != g_wemm_original_sig && cold.props_index_signature != g_wemm_fp16_sig &&
            cold.models_index_signature == cold.props_index_signature &&
            cold.embeds[0].index_signature == cold.props_index_signature,
        spec.label + " w8a16: preimage and /props, /v1/models, /v1/embeddings signature carry w8a16 profile and differ from original/fp16");
  bool all_dims_distinct = cold.props_signatures.size() == 5 && cold.props_signatures.count("64") == 1 &&
                           cold.props_signatures.count("128") == 1 && cold.props_signatures.count("256") == 1 &&
                           cold.props_signatures.count("512") == 1 && cold.props_signatures.count("1024") == 1 &&
                           g_wemm_original_sigs.size() == 5 && g_wemm_fp16_sigs.size() == 5;
  for (const auto &entry : cold.props_signatures) {
    const auto o = g_wemm_original_sigs.find(entry.first);
    const auto f = g_wemm_fp16_sigs.find(entry.first);
    if (o == g_wemm_original_sigs.end() || f == g_wemm_fp16_sigs.end() || o->second == entry.second ||
        f->second == entry.second) {
      all_dims_distinct = false;
    }
  }
  check(all_dims_distinct, spec.label + " w8a16: all five MRL dimension IndexSignatures differ from original and fp16");

  const std::string prepared_line = log_line_with(cold.log, "wemm ANE trunk prepared:");
  const std::string w8_key = hex64_like(log_field(prepared_line, "cache_key"));
  check(log_field(prepared_line, "cache_hit") == "false" && has(log_field(prepared_line, "cache_status"), "miss"),
        spec.label + " w8a16: fresh isolated cache cold start reports cache_hit=false cache_status=miss*");
  check(log_field(prepared_line, "profile") == "ane-w8a16+cpu-fp32" &&
            log_field(prepared_line, "weight_precision") == "int8-per-output-channel-symmetric" &&
            log_field(prepared_line, "activation_precision") == "fp16" &&
            log_field(prepared_line, "cached_weight_bytes") == "498416256" &&
            log_field(prepared_line, "fp16_equivalent_weight_bytes") == "995229696",
        spec.label + " w8a16: preparation log records actual profile, int8/fp16 precision and 498416256 vs 995229696 weight bytes");
  double reduction_ratio = 0.0;
  try {
    reduction_ratio = std::stod(log_field(prepared_line, "weight_blob_reduction_ratio"));
  } catch (...) {
    reduction_ratio = -1.0;
  }
  check(reduction_ratio > 0.499 && reduction_ratio < 0.501,
        spec.label + " w8a16: preparation log weight_blob_reduction_ratio is about 49.9% (" +
            std::to_string(reduction_ratio) + ")");
  check(!w8_key.empty() && w8_key != g_wemm_original_key && w8_key != g_wemm_fp16_key,
        spec.label + " w8a16: isolated cache key differs from original (" + g_wemm_original_key.substr(0, 12) +
            "...) and fp16 (" + g_wemm_fp16_key.substr(0, 12) + "...)");
  check(has(cold.log, "wemm ANE kernels: device=ane+cpu profile=ane-w8a16+cpu-fp32 trunk_ane=") &&
            has(cold.log, "formal_ane_success=true weight_precision=int8-per-output-channel-symmetric activation_precision=fp16"),
        spec.label + " w8a16: startup log confirms 24-layer private-ANE kernel set runs with int8 weights and fp16 activations");
  int w8_kernel_lines = 0;
  for (std::size_t pos = 0; (pos = cold.log.find("wemm kernel ", pos)) != std::string::npos;) {
    const std::size_t end = cold.log.find('\n', pos);
    const std::string line = cold.log.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    if (has(line, "weight_precision=int8-per-output-channel-symmetric") && has(line, "cached_weight_bytes=") &&
        has(line, "fp16_equivalent_weight_bytes=")) {
      ++w8_kernel_lines;
    }
    pos = end == std::string::npos ? cold.log.size() : end + 1;
  }
  check(w8_kernel_lines == 96, spec.label + " w8a16: all 96 private-ANE kernel records report int8 weight precision + blob size accounting (got " +
                                   std::to_string(w8_kernel_lines) + ")");

  const std::string w8_root = cache_dir + "/wemm-ane-w8a16";
  const std::string w8_entry = w8_root + "/" + w8_key;
  const std::string w8_manifest_path = w8_entry + "/manifest.json";
  std::string manifest_error;
  const auto manifest = ghostane::json::parse(read_file(w8_manifest_path), &manifest_error);
  check(manifest.has_value(), spec.label + " w8a16: isolated manifest exists and is strict JSON: " + manifest_error);
  if (manifest.has_value()) {
    const auto *kernels = manifest->find("kernels");
    const auto *ratio = manifest->find("weight_blob_reduction_ratio");
    check(string_is(manifest->find("format_version"), "wemm-ane-w8a16-repack-v1") &&
              string_is(manifest->find("profile"), "ane-w8a16") &&
              string_is(manifest->find("requested_quant"), "w8a16") &&
              string_is(manifest->find("source_dtype"), "bf16-safetensors") &&
              string_is(manifest->find("weight_precision"), "int8-per-output-channel-symmetric") &&
              string_is(manifest->find("activation_precision"), "fp16") &&
              manifest->find("cached_weight_bytes") &&
              manifest->find("cached_weight_bytes")->number_is_integer &&
              manifest->find("cached_weight_bytes")->integer == 498416256 &&
              manifest->find("fp16_equivalent_weight_bytes") &&
              manifest->find("fp16_equivalent_weight_bytes")->number_is_integer &&
              manifest->find("fp16_equivalent_weight_bytes")->integer == 995229696 && ratio &&
              ratio->type == ghostane::json::Value::Type::Number && ratio->number > 0.499 && ratio->number < 0.501,
          spec.label + " w8a16: manifest records w8a16 format/profile/precision and 498416256 vs 995229696 bytes (~49.9% reduction)");
    int verified_blobs = 0;
    long long sum_bytes = 0;
    long long sum_fp16_bytes = 0;
    if (kernels != nullptr && kernels->type == ghostane::json::Value::Type::Array && kernels->array.size() == 96) {
      for (const auto &entry : kernels->array) {
        const std::string tag = string_field(&entry, "tag");
        const auto *in = entry.find("input_features");
        const auto *out = entry.find("output_features");
        const auto *bytes = entry.find("bytes");
        const auto *fp16 = entry.find("fp16_equivalent_bytes");
        if (tag.empty() || !in || !out || !bytes || !fp16 || !in->number_is_integer || !out->number_is_integer ||
            !bytes->number_is_integer || !fp16->number_is_integer) {
          continue;
        }
        const long long expected = 16 + in->integer * out->integer + out->integer * 2;
        std::error_code ec;
        const auto size = fs::file_size(w8_entry + "/" + tag + ".w8a16", ec);
        if (!ec && bytes->integer == expected && static_cast<long long>(size) == expected &&
            fp16->integer == in->integer * out->integer * 2 &&
            string_is(entry.find("weight_precision"), "int8-per-output-channel-symmetric")) {
          ++verified_blobs;
        }
        sum_bytes += bytes->integer;
        sum_fp16_bytes += fp16->integer;
      }
    }
    check(verified_blobs == 96 && sum_bytes == 498416256 && sum_fp16_bytes == 995229696,
          spec.label + " w8a16: 96 .w8a16 kernel blobs on disk match 16 + out*in int8 + out fp16 scales each; total 498416256 vs fp16 995229696");
  }
  const std::string fp16_entry = cache_dir + "/wemm-ane-fp16/" + g_wemm_fp16_key;
  const std::string original_entry = cache_dir + "/wemm-ane-fp16/" + g_wemm_original_key;
  std::error_code ec;
  const auto fp16_manifest = ghostane::json::parse(read_file(fp16_entry + "/manifest.json"), &manifest_error);
  const auto original_manifest = ghostane::json::parse(read_file(original_entry + "/manifest.json"), &manifest_error);
  check(fs::is_directory(cache_dir + "/wemm-ane-fp16") && fs::is_directory(w8_root) &&
            fp16_manifest.has_value() && original_manifest.has_value() &&
            string_is(fp16_manifest->find("requested_quant"), "fp16") &&
            string_is(original_manifest->find("requested_quant"), "original") &&
            fs::exists(fp16_entry + "/layer00.gdn_in_proj.fp16", ec) &&
            fs::exists(original_entry + "/layer00.gdn_in_proj.fp16", ec) &&
            !fs::exists(w8_entry + "/layer00.gdn_in_proj.fp16", ec) &&
            fs::exists(w8_entry + "/layer00.gdn_in_proj.w8a16", ec),
        spec.label + " w8a16: same cache root keeps original/fp16 in wemm-ane-fp16 (.fp16) and w8a16 separately in wemm-ane-w8a16 (.w8a16), no cross-mode files");

  // W8A16 vs fp16/original measured output comparison.
  bool vectors_match = w8_vectors.size() == cases.size() && g_wemm_fp16_vectors.size() == cases.size() &&
                       g_wemm_original_vectors.size() == cases.size();
  double worst_cos_fp16 = 1.0, worst_diff_fp16 = 0.0, worst_cos_orig = 1.0;
  if (vectors_match) {
    for (std::size_t i = 0; i < cases.size(); ++i) {
      const double cos_fp16 = cosine(w8_vectors[i], g_wemm_fp16_vectors[i]);
      const double cos_orig = cosine(w8_vectors[i], g_wemm_original_vectors[i]);
      const double diff_fp16 = max_abs_diff(w8_vectors[i], g_wemm_fp16_vectors[i]);
      worst_cos_fp16 = std::min(worst_cos_fp16, cos_fp16);
      worst_cos_orig = std::min(worst_cos_orig, cos_orig);
      worst_diff_fp16 = std::max(worst_diff_fp16, diff_fp16);
      std::printf("  %s w8a16-vs-fp16 case=%s cosine=%0.12f max_abs_diff=%0.9f (w8-vs-original cosine=%0.12f)\n",
                  spec.label.c_str(), cases[i].id.c_str(), cos_fp16, diff_fp16, cos_orig);
    }
  }
  check(vectors_match && worst_cos_fp16 >= 0.99 && worst_cos_orig >= 0.99,
        spec.label + " w8a16: measured W8A16 outputs remain close to fp16/original on every official input (worst cosine vs fp16 " +
            std::to_string(worst_cos_fp16) + ", vs original " + std::to_string(worst_cos_orig) + ")");

  // Warm run must hit only its isolated w8a16 cache entry and match cold vectors.
  Observation warm = observe_service(exe, spec, cases, w8_args, cache_dir, home, tmpdir, 1500000);
  check(warm.ready, spec.label + " w8a16: warm start becomes ready in " + std::to_string(warm.ready_ms) + " ms");
  if (warm.ready) {
    const std::string line = log_line_with(warm.log, "wemm ANE trunk prepared:");
    check(log_field(line, "cache_hit") == "true" && log_field(line, "cache_status") == "hit" &&
              hex64_like(log_field(line, "cache_key")) == w8_key,
          spec.label + " w8a16: warm start hits only its w8a16 cache entry (hit, key matches)");
    check_w8_fields(warm, spec.label + " w8a16 warm");
    check(warm.props_index_signature == cold.props_index_signature &&
              warm.props_index_signature != g_wemm_original_sig && warm.props_index_signature != g_wemm_fp16_sig,
          spec.label + " w8a16: warm signature equals cold w8a16 and differs from original/fp16");
    bool same = warm.embeds.size() == cold.embeds.size();
    double worst = 0.0;
    if (same) {
      for (std::size_t i = 0; i < warm.embeds.size(); ++i) {
        worst = std::max(worst, max_abs_diff(warm.embeds[i].values, cold.embeds[i].values));
      }
    }
    check(same && worst <= 1e-6, spec.label + " w8a16: warm cached vectors match cold w8a16 (max_abs_diff=" +
                                     std::to_string(worst) + ")");
  }

  // Cross-mode tamper: relabel w8a16 manifest as fp16; w8a16 startup must reject and rebuild.
  {
    const std::string needle = "\"requested_quant\": \"w8a16\"";
    std::string text = read_file(w8_manifest_path);
    const std::size_t pos = text.find(needle);
    check(pos != std::string::npos, spec.label + " w8a16: manifest contains requested_quant=w8a16 to cross-label");
    if (pos != std::string::npos) {
      std::string tampered = text;
      tampered.replace(pos, needle.size(), "\"requested_quant\": \"fp16\"");
      write_file(w8_manifest_path, tampered);
      Observation recovered = observe_service(exe, spec, cases, w8_args, cache_dir, home, tmpdir, 1500000);
      check(recovered.ready, spec.label + " w8a16: service recovers from a cross-mode w8a16 manifest label");
      if (recovered.ready) {
        const std::string line = log_line_with(recovered.log, "wemm ANE trunk prepared:");
        check(log_field(line, "cache_hit") == "false" && hex64_like(log_field(line, "cache_key")) == w8_key &&
                  has(recovered.log, "requested_quant=w8a16") && has(recovered.log, "profile=ane-w8a16+cpu-fp32"),
              spec.label + " w8a16: relabeled cross-mode manifest is rejected (never reused) and rebuilt as w8a16");
        const std::string restored = read_file(w8_manifest_path);
        check(restored.find(needle) != std::string::npos && restored != tampered,
              spec.label + " w8a16: rebuilt manifest restores requested_quant=w8a16");
        check_w8_fields(recovered, spec.label + " w8a16 recovered");
        bool same = recovered.embeds.size() == cold.embeds.size();
        double worst = 0.0;
        if (same) {
          for (std::size_t i = 0; i < recovered.embeds.size(); ++i) {
            worst = std::max(worst, max_abs_diff(recovered.embeds[i].values, cold.embeds[i].values));
          }
        }
        check(same && worst <= 1e-6, spec.label + " w8a16: recovered w8a16 still serves matching vectors (max_abs_diff=" +
                                         std::to_string(worst) + ")");
      }
    }
  }
  check(cold.exit_code == 0 && warm.exit_code == 0, spec.label + " w8a16: SIGTERM shut down cleanly (exit 0)");
  check_readonly_snapshot_equal(spec.model_dir, spec.label + " w8a16", source_before);
}

void check_w8a8_fields(const Observation &obs, const std::string &label) {
  const std::string precision = ghostane::ane_w8a8::kWeightPrecision;
  const std::string act_precision = ghostane::ane_w8a8::kActivationPrecision;
  const std::string profile = ghostane::ane_w8a8::kEffectiveProfile;
  const std::string quantization = ghostane::ane_w8a8::kWeightQuantization;
  const std::string storage = ghostane::ane_w8a8::kWeightStorage;
  check(obs.props_status == 200 && obs.props_requested_quant == "w8a8" &&
            obs.props_source_dtype == "bf16-safetensors" && obs.props_effective_profile == profile &&
            obs.props_profile == profile && obs.props_weight_conversion == ghostane::kWemmW8A8WeightConversion &&
            obs.props_weight_precision == precision && obs.props_activation_precision == act_precision &&
            obs.props_weight_quantization == quantization && obs.props_weight_storage == storage &&
            has(obs.props_activation_precision, "int8") && obs.props_activation_precision != "fp16" &&
            has(obs.props_activation_precision, "per-input-channel") && has(obs.props_activation_precision, "calibrated") &&
            has(obs.props_weight_quantization, "constexpr_affine_dequantize") &&
            has(obs.props_weight_quantization, "mil-quantize-dequantize") &&
            has(obs.props_weight_storage, "int8-qweight") && has(obs.props_weight_storage, "constexpr-affine-dequantize"),
        label + ": /props reports w8a8 requested_quant, profile ane-w8a8+cpu-fp32, int8 weight precision, calibrated int8 activation precision, both quantization routes and weight storage separately");
  check(obs.models_status == 200 && obs.models_requested_quant == "w8a8" &&
            obs.models_source_dtype == "bf16-safetensors" && obs.models_effective_profile == profile &&
            obs.models_profile == profile && obs.models_weight_precision == precision &&
            obs.models_activation_precision == act_precision && obs.models_weight_quantization == quantization &&
            obs.models_weight_storage == storage,
        label + ": /v1/models data[0] reports the same w8a8 fields");
  bool all_embeds_ok = !obs.embeds.empty();
  for (const EmbedResult &e : obs.embeds) {
    if (e.status != 200 || !e.json_ok || e.requested_quant != "w8a8" ||
        e.source_dtype != "bf16-safetensors" || e.effective_profile != profile || e.profile != profile ||
        e.weight_precision != precision || e.activation_precision != act_precision ||
        e.weight_quantization != quantization || e.weight_storage != storage ||
        e.weight_conversion != ghostane::kWemmW8A8WeightConversion || e.index_signature.empty()) {
      all_embeds_ok = false;
    }
  }
  check(all_embeds_ok, label + ": every /v1/embeddings response reports requested_quant=w8a8, actual profile, separate weight/activation precision, weight_quantization and weight_storage");
}

void run_w8a8_suite(const std::string &exe, const ModelSpec &base_spec, const std::string &temp_root) {
  std::printf("\n[%s: --ane-quant w8a8 native private-ANE W8A8]\n", base_spec.label.c_str());
  ModelSpec spec = base_spec;
  spec.expected_effective_profile = ghostane::ane_w8a8::kEffectiveProfile;
  spec.cosine_threshold = 0.995;
  std::vector<RefCase> cases;
  std::string ref_error;
  const bool ref_ok = load_reference(spec, &cases, &ref_error);
  check(ref_ok, spec.label + ": loaded official reference cases for W8A8" + (ref_ok ? "" : " (" + ref_error + ")"));
  if (!ref_ok) return;
  const std::string home = temp_root + "/" + spec.label + "-w8a8-home";
  const std::string tmpdir = temp_root + "/" + spec.label + "-w8a8-tmp";
  const std::string cache_dir = temp_root + "/" + spec.label + "-w8a8-cache";
  make_dirs(home + "/Library/Caches");
  make_dirs(tmpdir);
  make_dirs(cache_dir);
  const auto source_before = snapshot_tree(spec.model_dir);
  const std::vector<std::string> w8_args = {"--ane-quant", "w8a8"};
  Observation cold = observe_service(exe, spec, cases, w8_args, cache_dir, home, tmpdir, 1500000, true);
  check(cold.ready, spec.label + " w8a8: explicit --ane-quant w8a8 service becomes ready in " +
                         std::to_string(cold.ready_ms) + " ms");
  if (!cold.ready) {
    std::printf("----- w8a8 service log -----\n%s\n", cold.log.substr(0, 12000).c_str());
    check_readonly_snapshot_equal(spec.model_dir, spec.label + " w8a8", source_before);
    return;
  }
  check_w8a8_fields(cold, spec.label + " w8a8 cold");
  std::vector<std::vector<double>> w8_vectors;
  double min_cos_w8 = 0.0;
  check_vectors(spec, cold, cases, "w8a8", spec.label + " w8a8 cold", &w8_vectors, &min_cos_w8);
  check(cold.props_index_preimage.find("|requested_quant=w8a8") != std::string::npos &&
            has(cold.props_index_preimage, "|profile=ane-w8a8+cpu-fp32|") &&
            cold.props_index_signature != g_wemm_original_sig && cold.props_index_signature != g_wemm_fp16_sig &&
            cold.models_index_signature == cold.props_index_signature &&
            cold.embeds[0].index_signature == cold.props_index_signature,
        spec.label + " w8a8: preimage and /props, /v1/models, /v1/embeddings signature carry w8a8 profile and differ from original/fp16");
  bool all_dims_distinct = cold.props_signatures.size() == 5 && cold.props_signatures.count("64") == 1 &&
                           cold.props_signatures.count("128") == 1 && cold.props_signatures.count("256") == 1 &&
                           cold.props_signatures.count("512") == 1 && cold.props_signatures.count("1024") == 1 &&
                           g_wemm_original_sigs.size() == 5 && g_wemm_fp16_sigs.size() == 5;
  for (const auto &entry : cold.props_signatures) {
    const auto o = g_wemm_original_sigs.find(entry.first);
    const auto f = g_wemm_fp16_sigs.find(entry.first);
    if (o == g_wemm_original_sigs.end() || f == g_wemm_fp16_sigs.end() || o->second == entry.second ||
        f->second == entry.second) {
      all_dims_distinct = false;
    }
  }
  check(all_dims_distinct, spec.label + " w8a8: all five MRL dimension IndexSignatures differ from original and fp16");

  const std::string prepared_line = log_line_with(cold.log, "wemm ANE trunk prepared:");
  const std::string w8_key = hex64_like(log_field(prepared_line, "cache_key"));
  check(log_field(prepared_line, "cache_hit") == "false" && has(log_field(prepared_line, "cache_status"), "miss"),
        spec.label + " w8a8: fresh isolated cache cold start reports cache_hit=false cache_status=miss*");
  check(log_field(prepared_line, "profile") == ghostane::ane_w8a8::kEffectiveProfile &&
            log_field(prepared_line, "weight_precision") == ghostane::ane_w8a8::kWeightPrecision &&
            log_field(prepared_line, "activation_precision") == ghostane::ane_w8a8::kActivationPrecision &&
            log_field(prepared_line, "weight_quantization") == ghostane::ane_w8a8::kWeightQuantization &&
            log_field(prepared_line, "activation_calibration") == ghostane::ane_w8a8::kWemmCalibrationId &&
            log_field(prepared_line, "activation_quant_kernels") == "3" &&
            log_field(prepared_line, "ane_models") == "99" &&
            log_field(prepared_line, "cached_weight_bytes") == "498417792" &&
            log_field(prepared_line, "fp16_equivalent_weight_bytes") == "995229696",
        spec.label + " w8a8: preparation log records actual profile, per-input-channel int8/fp16 precision, calibration id, 3 shared activation kernels / 99 resident ANE models and 498417792 vs 995229696 weight bytes");
  double reduction_ratio = 0.0;
  try {
    reduction_ratio = std::stod(log_field(prepared_line, "weight_blob_reduction_ratio"));
  } catch (...) {
    reduction_ratio = -1.0;
  }
  check(reduction_ratio > 0.499 && reduction_ratio < 0.501,
        spec.label + " w8a8: preparation log weight_blob_reduction_ratio is about 49.9% (" +
            std::to_string(reduction_ratio) + ")");
  check(!w8_key.empty() && w8_key != g_wemm_original_key && w8_key != g_wemm_fp16_key,
        spec.label + " w8a8: isolated cache key differs from original (" + g_wemm_original_key.substr(0, 12) +
            "...) and fp16 (" + g_wemm_fp16_key.substr(0, 12) + "...)");
  check(has(cold.log, "wemm ANE kernels: device=ane+cpu profile=ane-w8a8+cpu-fp32 trunk_ane=") &&
            has(cold.log, std::string("formal_ane_success=true weight_precision=int8-per-output-channel-symmetric activation_precision=") + ghostane::ane_w8a8::kActivationPrecision) &&
            has(cold.log, "wemm ane quant: requested_quant=w8a8") &&
            has(cold.log, std::string("weight_quantization=") + ghostane::ane_w8a8::kWeightQuantization) &&
            has(cold.log, std::string("activation_calibration=") + ghostane::ane_w8a8::kWemmCalibrationId),
        spec.label + " w8a8: startup log confirms calibrated int8 activation precision, quantize/dequantize route, weight int8 precision and calibration id");
  int w8_kernel_lines = 0;
  for (std::size_t pos = 0; (pos = cold.log.find("wemm kernel ", pos)) != std::string::npos;) {
    const std::size_t end = cold.log.find('\n', pos);
    const std::string line = cold.log.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    if (has(line, "weight_precision=int8-per-output-channel-symmetric") &&
        has(line, std::string("activation_precision=") + ghostane::ane_w8a8::kActivationPrecision) &&
        has(line, "private_models=1") && has(line, "activation_kernel=shared_unit_qdq_in") &&
        has(line, "activation_channels=") && has(line, "activation_scale_hash=0x") &&
        has(line, "cached_weight_bytes=") &&
        has(line, "fp16_equivalent_weight_bytes=")) {
      ++w8_kernel_lines;
    }
    pos = end == std::string::npos ? cold.log.size() : end + 1;
  }
  check(w8_kernel_lines == 96, spec.label + " w8a8: all 96 private-ANE conv kernel records report int8 weight + calibrated int8 activation precision, 1 conv model and shared activation kernel reference (got " +
                                   std::to_string(w8_kernel_lines) + ")");
  int activation_kernel_lines = 0;
  for (std::size_t pos = 0; (pos = cold.log.find("wemm activation kernel ", pos)) != std::string::npos;) {
    const std::size_t end = cold.log.find('\n', pos);
    const std::string line = cold.log.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    if (has(line, std::string("activation_precision=") + ghostane::ane_w8a8::kActivationPrecision) &&
        has(line, "scale_fp16_hex=0x3c00") && has(line, "zero_point=0") && has(line, "private_models=1")) {
      ++activation_kernel_lines;
    }
    pos = end == std::string::npos ? cold.log.size() : end + 1;
  }
  check(activation_kernel_lines == 3, spec.label + " w8a8: startup log lists 3 weightless unit-scale shared activation quantize/dequantize kernels (got " +
                                   std::to_string(activation_kernel_lines) + ")");

  const std::string w8_root = cache_dir + "/wemm-ane-w8a8";
  const std::string w8_entry = w8_root + "/" + w8_key;
  const std::string w8_manifest_path = w8_entry + "/manifest.json";
  std::string manifest_error;
  const auto manifest = ghostane::json::parse(read_file(w8_manifest_path), &manifest_error);
  check(manifest.has_value(), spec.label + " w8a8: isolated manifest exists and is strict JSON: " + manifest_error);
  if (manifest.has_value()) {
    const auto *kernels = manifest->find("kernels");
    const auto *ratio = manifest->find("weight_blob_reduction_ratio");
    check(string_is(manifest->find("format_version"), "wemm-ane-w8a8-repack-v2") &&
              string_is(manifest->find("profile"), "ane-w8a8") &&
              string_is(manifest->find("requested_quant"), "w8a8") &&
              string_is(manifest->find("source_dtype"), "bf16-safetensors") &&
              string_is(manifest->find("weight_precision"), ghostane::ane_w8a8::kWeightPrecision) &&
              string_is(manifest->find("activation_precision"), ghostane::ane_w8a8::kActivationPrecision) &&
              string_is(manifest->find("weight_quantization"), ghostane::ane_w8a8::kWeightQuantization) &&
              string_is(manifest->find("weight_storage"), ghostane::ane_w8a8::kWeightStorage) &&
              string_is(manifest->find("activation_calibration"), ghostane::ane_w8a8::kWemmCalibrationId) &&
              string_is(manifest->find("activation_scale_mode"), ghostane::ane_w8a8::kActivationScaleMode) &&
              manifest->find("activation_quant_kernel_count") &&
              manifest->find("activation_quant_kernel_count")->number_is_integer &&
              manifest->find("activation_quant_kernel_count")->integer == 3 &&
              manifest->find("ane_model_count") && manifest->find("ane_model_count")->number_is_integer &&
              manifest->find("ane_model_count")->integer == 99 &&
              string_is(manifest->find("activation_scale_folding"), ghostane::ane_w8a8::kActivationScaleFolding) &&
              manifest->find("activation_scale_channels_total") &&
              manifest->find("activation_scale_channels_total")->number_is_integer &&
              manifest->find("activation_scale_channels_total")->integer == 184320 &&
              manifest->find("activation_kernels") &&
              manifest->find("activation_kernels")->type == ghostane::json::Value::Type::Array &&
              manifest->find("activation_kernels")->array.size() == 3 &&
              manifest->find("cached_weight_bytes") && manifest->find("cached_weight_bytes")->number_is_integer &&
              manifest->find("cached_weight_bytes")->integer == 498417792 &&
              manifest->find("fp16_equivalent_weight_bytes") &&
              manifest->find("fp16_equivalent_weight_bytes")->number_is_integer &&
              manifest->find("fp16_equivalent_weight_bytes")->integer == 995229696 && ratio &&
              ratio->type == ghostane::json::Value::Type::Number && ratio->number > 0.499 && ratio->number < 0.501,
          spec.label + " w8a8: manifest records w8a8 v2 format/profile/per-input-channel precisions/quantization/storage/calibration/folding, 3 shared activation kernels, 99 resident ANE models and 498417792 vs 995229696 bytes (~49.9% weight reduction)");
    int verified_blobs = 0;
    long long sum_bytes = 0;
    long long sum_fp16_bytes = 0;
    if (kernels != nullptr && kernels->type == ghostane::json::Value::Type::Array &&
        kernels->array.size() == ghostane::ane_w8a8::kWemmOfficialActivationCalibrationCount) {
      for (std::size_t i = 0; i < kernels->array.size(); ++i) {
        const auto &entry = kernels->array[i];
        const auto &cal = ghostane::ane_w8a8::kWemmOfficialActivationCalibrationTable[i];
        const std::string tag = string_field(&entry, "tag");
        const auto *in = entry.find("input_features");
        const auto *out = entry.find("output_features");
        const auto *bytes = entry.find("bytes");
        const auto *fp16 = entry.find("fp16_equivalent_bytes");
        const auto *scale_count = entry.find("activation_scale_count");
        const auto *scale_hash = entry.find("activation_scale_hash_fnv1a64");
        const auto *act_zp = entry.find("activation_zero_point");
        const auto *models = entry.find("private_models");
        const auto *activation_kernel = entry.find("activation_kernel");
        if (tag != cal.tag || !in || !out || !bytes || !fp16 || !scale_count || !scale_hash || !act_zp || !models ||
            !activation_kernel) continue;
        char hash_hex[32];
        std::snprintf(hash_hex, sizeof(hash_hex), "0x%016llx",
                      static_cast<unsigned long long>(cal.scale_hash_fnv1a64));
        const long long expected = 32 + in->integer * out->integer + out->integer * 2;
        std::error_code ec;
        const auto size = fs::file_size(w8_entry + "/" + tag + ".w8a8", ec);
        if (!ec && static_cast<long long>(size) == expected && bytes->integer == expected &&
            fp16->integer == in->integer * out->integer * 2 &&
            string_is(entry.find("weight_precision"), ghostane::ane_w8a8::kWeightPrecision) &&
            string_is(entry.find("activation_precision"), ghostane::ane_w8a8::kActivationPrecision) &&
            scale_count->integer == static_cast<long long>(cal.input_features) &&
            string_is(scale_hash, hash_hex) && act_zp->integer == 0 &&
            models->integer == 1 && string_is(activation_kernel, "shared_unit_qdq_in" + std::to_string(in->integer))) {
          ++verified_blobs;
        }
        sum_bytes += bytes->integer;
        sum_fp16_bytes += fp16->integer;
      }
    }
    check(verified_blobs == 96 && sum_bytes == 498417792 && sum_fp16_bytes == 995229696,
          spec.label + " w8a8: 96 .w8a8 v2 kernel blobs on disk match 32 + out*in int8 + out fp16 scales each, calibration scale count/hash and shared activation kernel reference; total 498417792 vs fp16 995229696");
  }
  {
    std::string index_name;
    std::error_code ec;
    if (fs::is_directory(w8_root, ec)) {
      for (const auto &entry : fs::directory_iterator(w8_root, ec)) {
        const std::string name = entry.path().filename().generic_string();
        if (name.rfind("index-", 0) == 0 && name.size() == 6 + 64 + 5) index_name = name;
      }
    }
    const auto index = ghostane::json::parse(index_name.empty() ? std::string() : read_file(w8_root + "/" + index_name),
                                             &manifest_error);
    check(index.has_value() && string_is(index->find("format_version"), "wemm-ane-w8a8-repack-v2") &&
              string_is(index->find("profile"), "ane-w8a8") && string_is(index->find("requested_quant"), "w8a8") &&
              string_is(index->find("activation_calibration"), ghostane::ane_w8a8::kWemmCalibrationId) &&
              string_is(index->find("activation_scale_mode"), ghostane::ane_w8a8::kActivationScaleMode) &&
              string_is(index->find("activation_scale_folding"), ghostane::ane_w8a8::kActivationScaleFolding) &&
              index->find("activation_scale_channels_total") &&
              index->find("activation_scale_channels_total")->number_is_integer &&
              index->find("activation_scale_channels_total")->integer == 184320 &&
              string_is(index->find("activation_precision"), ghostane::ane_w8a8::kActivationPrecision) &&
              string_is(index->find("weight_precision"), ghostane::ane_w8a8::kWeightPrecision) &&
              string_is(index->find("weight_quantization"), ghostane::ane_w8a8::kWeightQuantization) &&
              index->find("activation_quant_kernel_count") &&
              index->find("activation_quant_kernel_count")->number_is_integer &&
              index->find("activation_quant_kernel_count")->integer == 3 &&
              index->find("ane_model_count") && index->find("ane_model_count")->number_is_integer &&
              index->find("ane_model_count")->integer == 99 &&
              string_is(index->find("cache_key"), w8_key),
          spec.label + " w8a8: isolated wemm-ane-w8a8/index-<sha256>.json records w8a8 format, calibration, int8 precisions and the same cache key");
  }
  {
    std::error_code ec;
    check(fs::is_directory(w8_root) && fs::exists(w8_entry + "/layer00.gdn_in_proj.w8a8", ec) &&
              !fs::exists(w8_entry + "/layer00.gdn_in_proj.fp16", ec) &&
              !fs::exists(w8_entry + "/layer00.gdn_in_proj.w8a16", ec) &&
              !fs::exists(cache_dir + "/wemm-ane-fp16", ec) && !fs::exists(cache_dir + "/wemm-ane-w8a16", ec),
          spec.label + " w8a8: fresh cache root contains only wemm-ane-w8a8/.w8a8 entries for w8a8 (no fp16/w8a16 cross-mode files)");
  }

  bool vectors_match = w8_vectors.size() == cases.size() && g_wemm_fp16_vectors.size() == cases.size() &&
                       g_wemm_original_vectors.size() == cases.size();
  double worst_cos_fp16 = 1.0, worst_diff_fp16 = 0.0, worst_cos_orig = 1.0;
  if (vectors_match) {
    for (std::size_t i = 0; i < cases.size(); ++i) {
      const double cos_fp16 = cosine(w8_vectors[i], g_wemm_fp16_vectors[i]);
      const double cos_orig = cosine(w8_vectors[i], g_wemm_original_vectors[i]);
      const double diff_fp16 = max_abs_diff(w8_vectors[i], g_wemm_fp16_vectors[i]);
      worst_cos_fp16 = std::min(worst_cos_fp16, cos_fp16);
      worst_cos_orig = std::min(worst_cos_orig, cos_orig);
      worst_diff_fp16 = std::max(worst_diff_fp16, diff_fp16);
      std::printf("  %s w8a8-vs-fp16 case=%s cosine=%0.12f max_abs_diff=%0.9f (w8-vs-original cosine=%0.12f)\n",
                  spec.label.c_str(), cases[i].id.c_str(), cos_fp16, diff_fp16, cos_orig);
    }
  }
  check(vectors_match && worst_cos_fp16 >= 0.99 && worst_cos_orig >= 0.99,
        spec.label + " w8a8: measured W8A8 outputs remain close to fp16/original on every official input (worst cosine vs fp16 " +
            std::to_string(worst_cos_fp16) + ", vs original " + std::to_string(worst_cos_orig) + ")");

  Observation warm = observe_service(exe, spec, cases, w8_args, cache_dir, home, tmpdir, 1500000);
  check(warm.ready, spec.label + " w8a8: warm start becomes ready in " + std::to_string(warm.ready_ms) + " ms");
  if (warm.ready) {
    const std::string line = log_line_with(warm.log, "wemm ANE trunk prepared:");
    check(log_field(line, "cache_hit") == "true" && log_field(line, "cache_status") == "hit" &&
              hex64_like(log_field(line, "cache_key")) == w8_key,
          spec.label + " w8a8: warm start hits only its w8a8 cache entry (hit, key matches)");
    check_w8a8_fields(warm, spec.label + " w8a8 warm");
    check(warm.props_index_signature == cold.props_index_signature &&
              warm.props_index_signature != g_wemm_original_sig && warm.props_index_signature != g_wemm_fp16_sig,
          spec.label + " w8a8: warm signature equals cold w8a8 and differs from original/fp16");
    bool same = warm.embeds.size() == cold.embeds.size();
    double worst = 0.0;
    if (same) {
      for (std::size_t i = 0; i < warm.embeds.size(); ++i) {
        worst = std::max(worst, max_abs_diff(warm.embeds[i].values, cold.embeds[i].values));
      }
    }
    check(same && worst <= 1e-6, spec.label + " w8a8: warm cached vectors match cold w8a8 (max_abs_diff=" +
                                     std::to_string(worst) + ")");
  }

  {
    const std::string needle = "\"requested_quant\": \"w8a8\"";
    std::string text = read_file(w8_manifest_path);
    const std::size_t pos = text.find(needle);
    check(pos != std::string::npos, spec.label + " w8a8: manifest contains requested_quant=w8a8 to cross-label");
    if (pos != std::string::npos) {
      std::string tampered = text;
      tampered.replace(pos, needle.size(), "\"requested_quant\": \"w8a16\"");
      write_file(w8_manifest_path, tampered);
      Observation recovered = observe_service(exe, spec, cases, w8_args, cache_dir, home, tmpdir, 1500000);
      check(recovered.ready, spec.label + " w8a8: service recovers from a cross-mode w8a8 manifest label");
      if (recovered.ready) {
        const std::string line = log_line_with(recovered.log, "wemm ANE trunk prepared:");
        check(log_field(line, "cache_hit") == "false" && hex64_like(log_field(line, "cache_key")) == w8_key &&
                  has(recovered.log, "requested_quant=w8a8") && has(recovered.log, "profile=ane-w8a8+cpu-fp32"),
              spec.label + " w8a8: relabeled cross-mode manifest is rejected (never reused) and rebuilt as w8a8");
        const std::string restored = read_file(w8_manifest_path);
        check(restored.find(needle) != std::string::npos && restored != tampered,
              spec.label + " w8a8: rebuilt manifest restores requested_quant=w8a8");
        check_w8a8_fields(recovered, spec.label + " w8a8 recovered");
        bool same = recovered.embeds.size() == cold.embeds.size();
        double worst = 0.0;
        if (same) {
          for (std::size_t i = 0; i < recovered.embeds.size(); ++i) {
            worst = std::max(worst, max_abs_diff(recovered.embeds[i].values, cold.embeds[i].values));
          }
        }
        check(same && worst <= 1e-6, spec.label + " w8a8: recovered w8a8 still serves matching vectors (max_abs_diff=" +
                                         std::to_string(worst) + ")");
      }
    }
  }
  check(cold.exit_code == 0 && warm.exit_code == 0, spec.label + " w8a8: SIGTERM shut down cleanly (exit 0)");
  check_readonly_snapshot_equal(spec.model_dir, spec.label + " w8a8", source_before);
}

void test_cli(const std::string &exe, const std::string &home, const std::string &tmpdir) {
  std::printf("\n[CLI --ane-quant on the real executable]\n");
  const Capture help = run_capture(exe, {"--help"}, 15000);
  check(exited_ok(help.status) && !help.timed_out, "--help exits 0");
  for (const char *needle : {"--ane-quant", "original", "fp16", "auto", "w8a16", "w8a8", "w4a16",
                             "'original', 'fp16', 'auto', 'w8a16', 'w8a8' and 'w4a16'", "--ane-quant-records", "requested_quant",
                             "source_dtype", "effective_profile", "quant_selection", "wemm-ane-w8a16",
                             "wemm-ane-w4a16", "wemm-ane-w8a8", "ane-w8a8+cpu-fp32",
                             "constexpr_affine_dequantize", "constexpr_blockwise_shift_scale",
                             "int4-per-output-channel-symmetric", "per-input-channel", "calibrat", "quantize",
                             "exit code 2"}) {
    check(has(help.output, needle), std::string("--help documents ") + needle);
  }
  if (false) for (const char *value : {"__none__"}) {
    const Capture r = run_capture(exe, {"--ane-quant", value}, 15000, home, tmpdir);
    check(!r.timed_out && r.status != 0 && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 1,
          std::string("--ane-quant ") + value + " exits non-zero (1) without starting a service");
    check(has(r.output, "--ane-quant") && has(r.output, value) &&
              has(r.output, "'original', 'fp16', 'auto', 'w8a16', 'w8a8' and 'w4a16'") &&
              has(r.output, "not implemented in this build") && has(r.output, "reserved but unsupported"),
          std::string("--ane-quant ") + value + " error names the value and implemented modes");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "w8a8", "--version"}, 15000, home, tmpdir);
    check(exited_ok(r.status) && has(r.output, "ghost-ane-embed"),
          "--ane-quant w8a8 parses as an implemented mode and --version exits 0");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "w8a8", "--self-check", "-m", "/nonexistent"}, 15000, home,
                                  tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "only valid in serving mode"),
          "--ane-quant w8a8 with --self-check is rejected as serving-only (exit 2)");
  }
  for (const char *value : {"bogus", "FP16", "auto2"}) {
    const Capture r = run_capture(exe, {"--ane-quant", value}, 15000, home, tmpdir);
    check(!r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "--ane-quant") &&
              has(r.output, "invalid value for '--ane-quant'") &&
              has(r.output, "'original', 'fp16', 'auto', 'w8a16', 'w8a8' or 'w4a16'"),
          std::string("--ane-quant ") + value + " is an unknown value and exits with code 2");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant"}, 15000, home, tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "requires a value"),
          "--ane-quant without a value exits with code 2 and names the missing value");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "fp16", "--self-check", "-m", "/nonexistent"}, 15000, home,
                                  tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "only valid in serving mode"),
          "--ane-quant with --self-check is rejected as serving-only (exit 2)");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "original", "--ane-quant", "fp16"}, 15000, home, tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "cannot be given more than once"),
          "duplicate --ane-quant is rejected (exit 2)");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "original", "--version"}, 15000, home, tmpdir);
    check(exited_ok(r.status) && has(r.output, "ghost-ane-embed"),
          "--ane-quant original with --version exits 0");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "w8a16", "--version"}, 15000, home, tmpdir);
    check(exited_ok(r.status) && has(r.output, "ghost-ane-embed"),
          "--ane-quant w8a16 parses and with --version exits 0");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "w4a16", "--version"}, 15000, home, tmpdir);
    check(exited_ok(r.status) && has(r.output, "ghost-ane-embed"),
          "--ane-quant w4a16 parses and with --version exits 0");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "w4a16", "--self-check", "-m", "/nonexistent"}, 15000, home,
                                  tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "only valid in serving mode"),
          "--ane-quant w4a16 with --self-check is rejected as serving-only (exit 2)");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "w8a16", "--self-check", "-m", "/nonexistent"}, 15000, home,
                                  tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "only valid in serving mode"),
          "--ane-quant w8a16 with --self-check is rejected as serving-only (exit 2)");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "auto", "--version"}, 15000, home, tmpdir);
    check(exited_ok(r.status) && has(r.output, "ghost-ane-embed"),
          "--ane-quant auto is accepted by the real executable (--version exits 0)");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "auto", "--ane-quant-records", "/tmp/nonexistent-t32.json",
                                        "--version"}, 15000, home, tmpdir);
    check(exited_ok(r.status) && has(r.output, "ghost-ane-embed"),
          "--ane-quant auto --ane-quant-records is accepted by CLI parsing (--version exits 0 without reading records)");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant-records", "/tmp/x", "--self-check", "-m", "/nonexistent"}, 15000, home,
                                  tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "only valid in serving mode"),
          "--ane-quant-records outside serving mode is rejected (exit 2)");
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 6) {
    std::fprintf(stderr,
                 "usage: ane_quant_blackbox_tests <ghost-ane-embed> <gemma-model-dir> <wemm-model-dir> "
                 "<gemma-reference-dir> <wemm-reference-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string gemma_dir = argv[2];
  const std::string wemm_dir = argv[3];
  const std::string gemma_ref = argv[4];
  const std::string wemm_ref = argv[5];
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  const bool gemma_available =
      !gemma_dir.empty() && ::access((gemma_dir + "/EmbeddingGemma2Text.mlpackage/Manifest.json").c_str(), R_OK) == 0 &&
      ::access((gemma_dir + "/embeddings.bf16").c_str(), R_OK) == 0;
  const bool wemm_available = !wemm_dir.empty() && ::access((wemm_dir + "/model.safetensors").c_str(), R_OK) == 0 &&
                              ::access((wemm_dir + "/config.json").c_str(), R_OK) == 0;

  const std::string temp_root = make_temp_dir("ghostane-t28-blackbox");
  const std::string cli_home = temp_root + "/cli-home";
  const std::string cli_tmp = temp_root + "/cli-tmp";
  make_dirs(cli_home);
  make_dirs(cli_tmp);
  test_cli(exe, cli_home, cli_tmp);
  if (!gemma_available) {
    std::printf("SKIP  EmbeddingGemma 2 Core ML package directory not provided or missing: '%s'\n", gemma_dir.c_str());
  }
  if (!wemm_available) {
    std::printf("SKIP  WeMM-Embedding-Omni-0.9B model directory not provided or missing: '%s'\n", wemm_dir.c_str());
  }
  if (!gemma_available && !wemm_available) {
    remove_tree(temp_root);
    return 77;
  }
  if (gemma_available) {
    ModelSpec spec;
    spec.label = "gemma-coreml";
    spec.model_dir = gemma_dir;
    spec.reference_dir = gemma_ref;
    spec.wemm = false;
    spec.expected_source_dtype = "fp16-mlprogram+bf16-embedding-table";
    spec.expected_effective_profile = "fp16";
    spec.expected_dimensions = 768;
    spec.norm_tolerance = 0.01;
    spec.cosine_threshold = 0.999;
    run_model_suite(exe, spec, temp_root);
  }
  if (wemm_available) {
    ModelSpec spec;
    spec.label = "wemm-0.9b";
    spec.model_dir = wemm_dir;
    spec.reference_dir = wemm_ref;
    spec.wemm = true;
    spec.expected_source_dtype = "bf16-safetensors";
    spec.expected_effective_profile = "ane-fp16+cpu-fp32";
    spec.expected_dimensions = 1024;
    spec.norm_tolerance = 0.005;
    spec.cosine_threshold = 0.999;
    run_model_suite(exe, spec, temp_root);
    run_w8a16_suite(exe, spec, temp_root);
    run_w8a8_suite(exe, spec, temp_root);
  }
  if (gemma_available) {
    std::printf("\n[EmbeddingGemma 2 Core ML explicitly rejects --ane-quant w8a16]\n");
    const std::string cache_dir = temp_root + "/gemma-w8-reject-cache";
    make_dirs(cache_dir);
    const Capture r = run_capture(exe,
                                  {"--pack-only", "-m", gemma_dir, "--ane-quant", "w8a16", "--cache-dir", cache_dir},
                                  30000, cli_home, cli_tmp);
    check(!r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 1,
          "Gemma Core ML + --ane-quant w8a16 exits non-zero (1) without preparing a cache or service");
    check(has(r.output, "--ane-quant w8a16") && has(r.output, "not supported for prebuilt Core ML package source") &&
              has(r.output, "W8A16 requires the read-only official high-precision EmbeddingGemma 2 safetensors directory"),
          "Gemma Core ML prebuilt package + --ane-quant w8a16 explicitly rejects the non-high-precision source (W8A16 is implemented for official raw safetensors only)");
    std::error_code ec;
    check(!fs::exists(cache_dir + "/coreml", ec), "Gemma Core ML + --ane-quant w8a16 never prepares a Core ML cache entry");
    const std::string w8a8_cache_dir = temp_root + "/gemma-w8a8-reject-cache";
    make_dirs(w8a8_cache_dir);
    const Capture w8a8_r = run_capture(
        exe, {"--pack-only", "-m", gemma_dir, "--ane-quant", "w8a8", "--cache-dir", w8a8_cache_dir},
        30000, cli_home, cli_tmp);
    check(!w8a8_r.timed_out && WIFEXITED(w8a8_r.status) && WEXITSTATUS(w8a8_r.status) == 1,
          "Gemma Core ML + --ane-quant w8a8 exits non-zero (1) without preparing a cache or service");
    check(has(w8a8_r.output, "--ane-quant w8a8") &&
              has(w8a8_r.output, "not supported by the EmbeddingGemma 2 Core ML backend") &&
              has(w8a8_r.output, "only on the WeMM private ANE backend") &&
              has(w8a8_r.output, "Gemma supports original, fp16, auto and w8a16"),
          "Gemma Core ML + --ane-quant w8a8 diagnostic explicitly rejects the backend/mode mismatch and never substitutes another mode");
    check(!fs::exists(w8a8_cache_dir + "/coreml", ec) && !fs::exists(w8a8_cache_dir + "/wemm-ane-w8a8", ec),
          "Gemma Core ML + --ane-quant w8a8 never prepares a Core ML or WeMM cache entry");
  }
  remove_tree(temp_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
