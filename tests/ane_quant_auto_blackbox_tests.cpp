// Black-box acceptance tests for T32: explicit --ane-quant auto on the real
// EmbeddingGemma 2 Core ML serving path. Drives the real ghost-ane-embed process
// through CLI and HTTP, verifies default original vs auto fallback/selection,
// replayable measurement records (zero/one/duplicate/adversarial candidates),
// official-reference vectors, auto metadata/cache/IndexSignature isolation and
// read-only source discipline. WeMM multi-profile real-backend auto evidence
// belongs to T53d; T32 pure unit tests cover WeMM policy/backend isolation.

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
#include "wemm_npz.h"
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
                              "/ghostane-t32-out-XXXXXX";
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
  std::string index_signature;
  std::string normalization;
  int64_t dimensions = -1;
  std::string raw_body;
  bool has_quant_selection = false;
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
  reply.raw_body = http.body;
  reply.has_quant_selection = root->find("quant_selection") != nullptr;
  reply.requested_quant = string_field(&*root, "requested_quant");
  reply.source_dtype = string_field(&*root, "source_dtype");
  reply.effective_profile = string_field(&*root, "effective_profile");
  reply.profile = string_field(&*root, "profile");
  reply.weight_conversion = string_field(&*root, "weight_conversion");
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
  std::map<std::string, std::string> props_signatures;
  std::string models_requested_quant, models_source_dtype, models_effective_profile, models_profile;
  std::string models_weight_conversion, models_index_signature;
  std::map<std::string, std::string> models_signatures;
  std::string props_body;
  std::string models_body;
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
    obs.props_body = props.body;
    obs.models_body = models.body;
    std::string error;
    const auto props_root = ghostane::json::parse(props.body, &error);
    if (props_root.has_value()) {
      obs.props_requested_quant = string_field(&*props_root, "requested_quant");
      obs.props_source_dtype = string_field(&*props_root, "source_dtype");
      obs.props_effective_profile = string_field(&*props_root, "effective_profile");
      obs.props_profile = string_field(&*props_root, "profile");
      obs.props_weight_conversion = string_field(&*props_root, "weight_conversion");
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

struct SelectionView {
  bool present = false;
  bool invalid = false;
  std::string decision;
  std::string reason;
  std::string detail;
  std::string input_version;
  bool selected_is_null = true;
  std::string selected_profile;
  bool records_source_is_null = true;
  std::string records_source;
  bool records_provided = false;
  long long records_total = -1;
  long long matching_records = -1;
  long long unique_profiles = -1;
  long long qualified_count = -1;
  long long rejected_count = -1;
  std::vector<std::string> qualified_profiles;
  long long first_record_count = -1;
  std::vector<std::string> first_request_names;
  double first_p50_latency_ms = -1.0;
  double first_throughput = -1.0;
  std::string first_rejected_profile;
  std::string first_rejected_reason;
};

long long int_field(const ghostane::json::Value *object, const char *key) {
  if (object == nullptr) return -1;
  const auto *value = object->find(key);
  if (value == nullptr || value->type != ghostane::json::Value::Type::Number || !value->number_is_integer) return -1;
  return static_cast<long long>(value->integer);
}

double number_field(const ghostane::json::Value *object, const char *key) {
  if (object == nullptr) return -1.0;
  const auto *value = object->find(key);
  if (value == nullptr || value->type != ghostane::json::Value::Type::Number) return -1.0;
  return value->number;
}

SelectionView parse_selection_view(const ghostane::json::Value *selection) {
  SelectionView view;
  if (selection == nullptr) return view;
  if (selection->type != ghostane::json::Value::Type::Object) { view.present = true; view.invalid = true; return view; }
  view.present = true;
  view.decision = string_field(selection, "decision");
  view.reason = string_field(selection, "reason");
  view.detail = string_field(selection, "detail");
  view.input_version = string_field(selection, "input_version");
  const auto *selected = selection->find("selected_profile");
  if (selected != nullptr && selected->type == ghostane::json::Value::Type::String) {
    view.selected_is_null = false;
    view.selected_profile = selected->string;
  } else if (selected == nullptr || selected->type != ghostane::json::Value::Type::Null) {
    view.selected_is_null = false; view.invalid = true;
  }
  const auto *source = selection->find("records_source");
  if (source != nullptr && source->type == ghostane::json::Value::Type::String) {
    view.records_source_is_null = false;
    view.records_source = source->string;
  } else if (source == nullptr || source->type != ghostane::json::Value::Type::Null) {
    view.records_source_is_null = false; view.invalid = true;
  }
  const auto *provided = selection->find("records_provided");
  if (provided != nullptr && provided->type == ghostane::json::Value::Type::Boolean) view.records_provided = provided->boolean;
  view.records_total = int_field(selection, "records_total");
  view.matching_records = int_field(selection, "matching_records");
  view.unique_profiles = int_field(selection, "unique_profiles");
  const auto *qualified = selection->find("qualified_candidates");
  if (qualified != nullptr && qualified->type == ghostane::json::Value::Type::Array) {
    view.qualified_count = static_cast<long long>(qualified->array.size());
    for (const auto &candidate : qualified->array) {
      view.qualified_profiles.push_back(string_field(&candidate, "effective_profile"));
    }
    if (!qualified->array.empty()) {
      const auto &first = qualified->array[0];
      view.first_record_count = int_field(&first, "record_count");
      view.first_p50_latency_ms = number_field(&first, "p50_latency_ms");
      view.first_throughput = number_field(&first, "throughput_vectors_per_second");
      if (const auto *names = first.find("request_names"); names && names->type == ghostane::json::Value::Type::Array) {
        for (const auto &name : names->array) if (name.type == ghostane::json::Value::Type::String) view.first_request_names.push_back(name.string);
      }
    }
  }
  const auto *rejected = selection->find("rejected");
  if (rejected != nullptr && rejected->type == ghostane::json::Value::Type::Array) {
    view.rejected_count = static_cast<long long>(rejected->array.size());
    if (!rejected->array.empty()) {
      view.first_rejected_profile = string_field(&rejected->array[0], "effective_profile");
      view.first_rejected_reason = string_field(&rejected->array[0], "reason");
    }
  }
  return view;
}

SelectionView props_selection(const std::string &props_body) {
  std::string error;
  const auto root = ghostane::json::parse(props_body, &error);
  if (!root.has_value()) return SelectionView{};
  return parse_selection_view(root->find("quant_selection"));
}

SelectionView models_selection(const std::string &models_body) {
  std::string error;
  const auto root = ghostane::json::parse(models_body, &error);
  if (!root.has_value()) return SelectionView{};
  const auto *data = root->find("data");
  if (data == nullptr || data->type != ghostane::json::Value::Type::Array || data->array.size() != 1) return SelectionView{};
  return parse_selection_view(data->array[0].find("quant_selection"));
}

SelectionView embed_selection(const std::string &body) {
  std::string error;
  const auto root = ghostane::json::parse(body, &error);
  if (!root.has_value()) return SelectionView{};
  return parse_selection_view(root->find("quant_selection"));
}

bool selection_same(const SelectionView &a, const SelectionView &b) {
  return a.present == b.present && a.decision == b.decision && a.reason == b.reason &&
         a.selected_is_null == b.selected_is_null && a.selected_profile == b.selected_profile &&
         a.records_source == b.records_source && a.records_total == b.records_total &&
         a.matching_records == b.matching_records && a.unique_profiles == b.unique_profiles &&
         a.qualified_count == b.qualified_count && a.rejected_count == b.rejected_count;
}

std::string cache_log_line(const std::string &log) {
  return log_line_with(log, "coreml cache decision=");
}

std::string make_record_json(const std::string &backend, const std::string &model, const std::string &input_version,
                             const std::string &requested, const std::string &actual, const std::string &reference,
                             double min_cosine, double p50_ms, double throughput) {
  char buffer[2048];
  std::snprintf(buffer, sizeof(buffer),
                "{\"backend\":\"%s\",\"model\":\"%s\",\"input_version\":\"%s\"," 
                "\"requested_quant\":\"%s\",\"effective_profile\":\"%s\",\"device\":\"Apple M5 Pro (test replay fixture)\"," 
                "\"accuracy\":{\"min_cosine\":%.9g,\"reference\":\"%s\",\"finite\":true,\"l2_normalized\":true,\"per_bucket_dimension_checked\":true}," 
                "\"performance\":{\"p50_latency_ms\":%.9g,\"throughput_vectors_per_second\":%.9g}}",
                backend.c_str(), model.c_str(), input_version.c_str(), requested.c_str(), actual.c_str(),
                min_cosine, reference.c_str(), p50_ms, throughput);
  return std::string(buffer);
}

std::string records_document(const std::vector<std::string> &records) {
  std::string out = "{\"format\":\"GhostAneEmbed|quant-selection-records-v1\",\"records\":[";
  for (std::size_t i = 0; i < records.size(); ++i) {
    if (i != 0) out += ",";
    out += records[i];
  }
  out += "]}";
  return out;
}

bool vectors_same(const std::vector<std::vector<double>> &baseline, const std::vector<std::vector<double>> &other,
                  double *worst_diff) {
  if (baseline.size() != other.size()) return false;
  double worst = 0.0;
  for (std::size_t i = 0; i < baseline.size(); ++i) {
    if (baseline[i].size() != other[i].size()) return false;
    for (std::size_t j = 0; j < baseline[i].size(); ++j) {
      if (!std::isfinite(other[i][j])) return false;
      worst = std::max(worst, std::fabs(baseline[i][j] - other[i][j]));
    }
  }
  if (worst_diff != nullptr) *worst_diff = worst;
  return worst <= 1e-6;
}

void test_cli_records_errors(const std::string &exe, const std::string &gemma_dir, const std::string &cache_dir,
                             const std::string &temp_root, const std::string &home, const std::string &tmpdir) {
  std::printf("\n[real executable: --ane-quant auto records errors and CLI rejection]\n");
  const std::string base = temp_root + "/cli-records";
  make_dirs(base);
  const std::string missing = base + "/missing.json";
  const std::string malformed = base + "/malformed.json";
  write_file(malformed, "{not json");
  const std::string bad_format = base + "/bad-format.json";
  write_file(bad_format, "{\"format\":\"other\",\"records\":[]}");
  const std::string missing_actual = base + "/missing-actual.json";
  write_file(missing_actual, records_document({
      "{\"backend\":\"gemma-coreml\",\"model\":\"embeddinggemma-2\",\"input_version\":\"" + std::string(64, 'a') +
      "\",\"device\":\"test\"}"}));
  struct BadCase { std::string path; std::string expected; };
  const std::vector<BadCase> bad_cases = {
      {missing, "cannot read quant records file"},
      {malformed, "invalid quant records JSON"},
      {bad_format, "format"},
      {missing_actual, "effective_profile"},
  };
  for (const BadCase &bad : bad_cases) {
    const Capture r = run_capture(exe,
        {"-m", gemma_dir, "--cache-dir", cache_dir, "--host", "127.0.0.1", "--port", "1",
         "--ane-quant", "auto", "--ane-quant-records", bad.path},
        30000, home, tmpdir);
    check(!r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 1 && has(r.output, bad.expected) &&
              !has(r.output, "listening on"),
          "auto with invalid/missing records file fails startup with exit 1 before listening (" + bad.expected + "): status=" +
              std::to_string(WIFEXITED(r.status) ? WEXITSTATUS(r.status) : -1));
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "auto2", "--version"}, 15000, home, tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "invalid value for '--ane-quant'"),
          "unknown --ane-quant auto2 is still exit 2 on the real executable");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "auto", "--ane-quant-records", "/tmp/a",
                                        "--ane-quant-records", "/tmp/b", "--version"}, 15000, home, tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "more than once"),
          "duplicate --ane-quant-records is rejected (exit 2)");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "auto", "--ane-quant-records", "x", "--self-check", "-m", gemma_dir},
                                  15000, home, tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 && has(r.output, "only valid in serving mode"),
          "--ane-quant-records with --self-check is rejected as serving-only (exit 2)");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "w8a8", "--version"}, 15000, home, tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 0 && has(r.output, "ghost-ane-embed"),
          "implemented --ane-quant w8a8 parses and exits 0 with --version");
  }
  {
    const Capture r = run_capture(exe, {"--ane-quant", "w4a16", "--version"}, 15000, home, tmpdir);
    check(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 1 && has(r.output, "reserved but unsupported"),
          "reserved --ane-quant w4a16 remains non-zero exit 1");
  }
}

void check_original_observation(const Observation &obs, const ModelSpec &spec, const std::vector<RefCase> &cases,
                                const std::map<std::string, std::string> &expected_signatures, const std::string &label,
                                std::vector<std::vector<double>> *vectors) {
  check(obs.ready, label + ": service ready in " + std::to_string(obs.ready_ms) + " ms");
  check(obs.props_status == 200 && obs.props_requested_quant == "original" &&
            obs.props_source_dtype == spec.expected_source_dtype && obs.props_effective_profile == "fp16" &&
            obs.props_profile == "fp16" && !obs.props_weight_conversion.empty(),
        label + ": /props reports requested_quant=original, actual effective_profile=fp16, source_dtype and weight_conversion");
  check(obs.models_status == 200 && obs.models_requested_quant == "original" &&
            obs.models_effective_profile == "fp16" && obs.models_profile == "fp16",
        label + ": /v1/models reports the same original/fp16 metadata");
  std::string error;
  const auto props = ghostane::json::parse(obs.props_body, &error);
  const auto models = ghostane::json::parse(obs.models_body, &error);
  check(props.has_value() && props->find("quant_selection") == nullptr &&
            models.has_value() && models->find("data") && models->find("data")->array.size() == 1 &&
            models->find("data")->array[0].find("quant_selection") == nullptr,
        label + ": explicit original has no auto quant_selection report object");
  bool embeds_ok = !obs.embeds.empty();
  for (const EmbedResult &e : obs.embeds) {
    if (e.status != 200 || !e.json_ok || e.requested_quant != "original" || e.effective_profile != "fp16" ||
        e.profile != "fp16" || e.index_signature != obs.props_index_signature || e.has_quant_selection) embeds_ok = false;
  }
  check(embeds_ok, label + ": all /v1/embeddings report original/fp16, matching IndexSignature and no quant_selection");
  if (!expected_signatures.empty()) {
    check(obs.props_signatures == expected_signatures,
          label + ": per-dimension IndexSignatures match the default original baseline");
  }
  check_vectors(spec, obs, cases, "original", label, vectors, nullptr);
}

SelectionView check_auto_common(const Observation &obs, const std::string &label) {
  check(obs.ready, label + ": service ready in " + std::to_string(obs.ready_ms) + " ms");
  check(obs.props_status == 200 && obs.props_requested_quant == "auto" &&
            obs.props_effective_profile == "fp16" && obs.props_profile == "fp16" &&
            obs.props_source_dtype == "fp16-mlprogram+bf16-embedding-table" &&
            obs.props_weight_conversion == "source-fp16-passthrough-no-requantization",
        label + ": /props reports requested_quant=auto with actual effective_profile/profile=fp16");
  check(obs.models_status == 200 && obs.models_requested_quant == "auto" &&
            obs.models_effective_profile == "fp16" && obs.models_profile == "fp16",
        label + ": /v1/models reports requested_quant=auto and actual fp16 profile");
  const SelectionView props = props_selection(obs.props_body);
  const SelectionView models = models_selection(obs.models_body);
  check(props.present && !props.invalid && models.present && selection_same(props, models) &&
            (props.decision == "selected" || props.decision == "fallback-original"),
        label + ": quant_selection is present, valid and identical in /props and /v1/models");
  check(hex64_like(props.input_version).size() == 64,
        label + ": quant_selection reports the 64-hex read-only input_version " + props.input_version);
  bool embeds_ok = !obs.embeds.empty();
  for (const EmbedResult &e : obs.embeds) {
    if (e.status != 200 || !e.json_ok || e.requested_quant != "auto" || e.effective_profile != "fp16" ||
        e.profile != "fp16" || e.index_signature != obs.props_index_signature || !e.has_quant_selection) embeds_ok = false;
  }
  check(embeds_ok, label + ": all /v1/embeddings report requested_quant=auto, actual fp16, quant_selection and matching IndexSignature");
  if (!obs.embeds.empty()) {
    const SelectionView embed = embed_selection(obs.embeds[0].raw_body);
    check(embed.present && selection_same(props, embed),
          label + ": /v1/embeddings quant_selection matches /props decision/reason/counts");
  }
  return props;
}

void run_gemma_auto_suite(const std::string &exe, const std::string &gemma_dir, const std::string &ref_dir,
                          const std::string &cache_dir, const std::string &temp_root, const std::string &home,
                          const std::string &tmpdir) {
  std::printf("\n[gemma-coreml: default original vs --ane-quant auto/public records]\n");
  ModelSpec spec;
  spec.label = "gemma-coreml";
  spec.model_dir = gemma_dir;
  spec.reference_dir = ref_dir;
  spec.wemm = false;
  spec.expected_source_dtype = "fp16-mlprogram+bf16-embedding-table";
  spec.expected_effective_profile = "fp16";
  spec.expected_dimensions = 768;
  spec.norm_tolerance = 0.01;
  spec.cosine_threshold = 0.999;
  std::vector<RefCase> cases;
  std::string ref_error;
  const bool ref_ok = load_reference(spec, &cases, &ref_error);
  check(ref_ok, "gemma-coreml: loaded official reference cases" + (ref_ok ? "" : " (" + ref_error + ")"));
  if (!ref_ok) return;
  const auto source_before = snapshot_tree(gemma_dir);

  std::printf("\n-- default original (no --ane-quant) --\n");
  std::vector<std::vector<double>> baseline_vectors;
  const Observation original = observe_service(exe, spec, cases, {}, cache_dir, home, tmpdir, 300000, true);
  check_original_observation(original, spec, cases, std::map<std::string, std::string>{}, "default-original",
                             &baseline_vectors);
  const std::string original_cache_line = cache_log_line(original.log);
  const std::string original_key = hex64_like(log_field(original_cache_line, "key"));
  const bool original_warm_hit = log_field(original_cache_line, "decision") == "hit" &&
                                 log_field(original_cache_line, "compile_calls") == "0";
  check(original_key.size() == 64 && original_cache_line.find("key=") != std::string::npos,
        "default-original: coreml cache decision=" + log_field(original_cache_line, "decision") +
            " key=" + original_key + " compile_calls=" + log_field(original_cache_line, "compile_calls") +
            (original_warm_hit ? " (warm cache clone hit)" : " (cold cache)"));
  const std::string original_manifest_path = cache_dir + "/coreml/" + original_key + "/manifest.json";
  std::string manifest_error;
  const auto original_manifest = ghostane::json::parse(read_file(original_manifest_path), &manifest_error);
  check(original_manifest.has_value() && original_manifest->find("config") &&
            string_field(original_manifest->find("config"), "requested_quant") == "original" &&
            string_field(original_manifest->find("config"), "profile") == "fp16",
        "default-original: cache manifest records requested_quant=original and actual profile=fp16");
  const std::string original_preimage = original.props_index_preimage;
  check(has(original_preimage, "|profile=fp16|compute_units=cpuAndNeuralEngine") &&
            !has(original_preimage, "|requested_quant="),
        "default-original: preimage stays the backward-compatible v1 original preimage without requested_quant suffix");

  std::printf("\n-- records fixtures (synthetic replay inputs, not new performance claims) --\n");
  // Public auto fallback first exposes input_version so records can be replayed.
  std::printf("\n-- auto with no records source --\n");
  const Observation auto_none = observe_service(exe, spec, cases, {"--ane-quant", "auto"}, cache_dir, home, tmpdir,
                                               300000, true);
  const SelectionView none_view = check_auto_common(auto_none, "auto-no-records");
  check(none_view.decision == "fallback-original" && none_view.reason == "no-records-source" &&
            none_view.selected_is_null && none_view.records_source_is_null && !none_view.records_provided &&
            none_view.records_total == 0 && none_view.matching_records == 0 && none_view.unique_profiles == 0 &&
            none_view.qualified_count == 0 && none_view.rejected_count == 0,
        "auto-no-records: reports fallback-original/no-records-source with null selected_profile/records_source and zero counts");
  check(has(auto_none.log, "requested_quant=auto") && has(auto_none.log, "effective_profile=fp16") &&
            has(auto_none.log, "decision=fallback-original") && has(auto_none.log, "reason=no-records-source"),
        "auto-no-records: startup log reports requested_quant=auto, actual fp16 and fallback reason");
  check(has(none_view.detail, "original"), "auto-no-records: fallback detail names the original fidelity path");
  const std::string input_version = none_view.input_version;
  double none_worst = -1.0;
  check(vectors_same(baseline_vectors, [&] {
          std::vector<std::vector<double>> v;
          for (const auto &e : auto_none.embeds) v.push_back(e.values);
          return v;
        }(), &none_worst) && none_worst <= 1e-6,
        "auto-no-records: all vectors match default original (worst max_abs_diff=" + std::to_string(none_worst) + ")");
  check_vectors(spec, auto_none, cases, "auto", "auto-no-records", nullptr, nullptr);
  const std::string auto_cache_line = cache_log_line(auto_none.log);
  const std::string auto_key = hex64_like(log_field(auto_cache_line, "key"));
  check(auto_key.size() == 64 && auto_key != original_key,
        "auto-no-records: auto Core ML cache key differs from default original (" + auto_key + " vs " + original_key + ")");
  check(has(auto_cache_line, "key=" + auto_key) && has(auto_cache_line, "profile=fp16") &&
            (log_field(auto_cache_line, "decision") == "miss" || log_field(auto_cache_line, "decision") == "hit"),
        "auto-no-records: coreml cache decision line records auto key=" + auto_key +
            " decision=" + log_field(auto_cache_line, "decision") +
            " compile_calls=" + log_field(auto_cache_line, "compile_calls"));
  const std::string auto_manifest_path = cache_dir + "/coreml/" + auto_key + "/manifest.json";
  const auto auto_manifest = ghostane::json::parse(read_file(auto_manifest_path), &manifest_error);
  check(auto_manifest.has_value() && auto_manifest->find("config") &&
            string_field(auto_manifest->find("config"), "requested_quant") == "auto" &&
            string_field(auto_manifest->find("config"), "profile") == "fp16" &&
            auto_manifest->find("source") && string_field(auto_manifest->find("source"), "sha256") == input_version,
        "auto-no-records: auto manifest has requested_quant=auto, profile=fp16 and source.sha256 == input_version");
  const std::string auto_preimage = auto_none.props_index_preimage;
  check(auto_preimage == original_preimage + "|requested_quant=auto",
        "auto-no-records: IndexSignature preimage equals original preimage + |requested_quant=auto");
  check(auto_none.props_index_signature != original.props_index_signature &&
            original.props_signatures.size() == auto_none.props_signatures.size() &&
            original.props_signatures.size() >= 4,
        "auto-no-records: default IndexSignature and per-dimension signature sets are both reported");
  bool every_dim_differs = original.props_signatures.size() == auto_none.props_signatures.size() &&
                           !original.props_signatures.empty();
  for (const auto &entry : original.props_signatures) {
    const auto it = auto_none.props_signatures.find(entry.first);
    if (it == auto_none.props_signatures.end() || it->second == entry.second) every_dim_differs = false;
  }
  check(every_dim_differs, "auto-no-records: every MRL dimension IndexSignature differs from default original");

  // Records use the publicly reported input_version and actual profile names.
  const std::string records_dir = temp_root + "/records";
  make_dirs(records_dir);
  const std::string selected_path = records_dir + "/selected-duplicate-actual.json";
  write_file(selected_path, records_document({
      make_record_json("gemma-coreml", "embeddinggemma-2", input_version, "original", "fp16",
                       "official-pytorch-fp32", 0.99995, 4.1, 240.1),
      make_record_json("gemma-coreml", "embeddinggemma-2", input_version, "fp16", "fp16",
                       "official-pytorch-bf16", 0.99990, 4.2, 230.0),
  }));
  const std::string accuracy_bad_path = records_dir + "/accuracy-fail.json";
  write_file(accuracy_bad_path, records_document({
      make_record_json("gemma-coreml", "embeddinggemma-2", input_version, "original", "fp16",
                       "official-pytorch-fp32", 0.998, 3.0, 400.0),
  }));
  const std::string unimplemented_path = records_dir + "/unimplemented-low-precision.json";
  write_file(unimplemented_path, records_document({
      make_record_json("gemma-coreml", "embeddinggemma-2", input_version, "w8a16", "w8a16",
                       "official-pytorch-fp32", 0.999, 1.0, 900.0),
  }));
  const std::string unrelated_path = records_dir + "/other-backend-and-version.json";
  write_file(unrelated_path, records_document({
      make_record_json("wemm-private-ane", "wemm-embedding-omni-0.9b", input_version, "original",
                       "ane-fp16+cpu-fp32", "official-pytorch-fp32", 0.9999, 20.0, 20.0),
      make_record_json("gemma-coreml", "embeddinggemma-2", std::string(64, 'c'), "original", "fp16",
                       "official-pytorch-fp32", 0.9999, 4.1, 240.1),
  }));

  std::printf("\n-- explicit original with records supplied (explicit selection precedence) --\n");
  const Observation explicit_original = observe_service(
      exe, spec, cases, {"--ane-quant", "original", "--ane-quant-records", selected_path},
      cache_dir, home, tmpdir, 300000, false);
  check(explicit_original.ready && explicit_original.props_requested_quant == "original",
        "explicit-original: requested_quant stays original even though a faster-qualified records file is supplied");
  check_original_observation(explicit_original, spec, cases, original.props_signatures, "explicit-original", nullptr);
  const std::string explicit_line = cache_log_line(explicit_original.log);
  check(log_field(explicit_line, "decision") == "hit" && log_field(explicit_line, "action") == "load" &&
            log_field(explicit_line, "compile_calls") == "0" &&
            hex64_like(log_field(explicit_line, "key")) == original_key,
        "explicit-original: reuses the default original cache entry (hit/load/compile_calls=0)");
  double explicit_worst = -1.0;
  check(vectors_same(baseline_vectors, [&] {
          std::vector<std::vector<double>> v;
          for (const auto &e : explicit_original.embeds) v.push_back(e.values);
          return v;
        }(), &explicit_worst), "explicit-original: vectors equal default original (worst diff " + std::to_string(explicit_worst) + ")");

  auto observe_auto = [&](const std::string &records_path, bool with_records) {
    std::vector<std::string> args = {"--ane-quant", "auto"};
    if (with_records) { args.push_back("--ane-quant-records"); args.push_back(records_path); }
    return observe_service(exe, spec, cases, args, cache_dir, home, tmpdir, 300000, false);
  };
  auto same_vectors = [&](const Observation &obs, const std::string &label) {
    std::vector<std::vector<double>> v;
    for (const auto &e : obs.embeds) v.push_back(e.values);
    double worst = -1.0;
    check(vectors_same(baseline_vectors, v, &worst),
          label + ": vectors match default original (worst max_abs_diff=" + std::to_string(worst) + ")");
  };
  auto hit_auto_cache = [&](const Observation &obs, const std::string &label) {
    const std::string line = cache_log_line(obs.log);
    check(log_field(line, "decision") == "hit" && log_field(line, "action") == "load" &&
              log_field(line, "compile_calls") == "0" &&
              hex64_like(log_field(line, "key")) == auto_key,
          label + ": reuses the auto cache entry (hit/load/compile_calls=0, key=" + auto_key + ")");
  };

  std::printf("\n-- auto with accuracy-failing record --\n");
  const Observation bad = observe_auto(accuracy_bad_path, true);
  const SelectionView bad_view = check_auto_common(bad, "auto-accuracy-fail");
  check(bad_view.decision == "fallback-original" && bad_view.reason == "no-qualified-profiles" &&
            bad_view.selected_is_null && !bad_view.records_source_is_null && bad_view.records_source == accuracy_bad_path &&
            bad_view.records_provided && bad_view.records_total == 1 && bad_view.matching_records == 1 &&
            bad_view.unique_profiles == 1 && bad_view.qualified_count == 0 && bad_view.rejected_count == 1 &&
            bad_view.first_rejected_profile == "fp16" &&
            bad_view.first_rejected_reason == "accuracy-below-threshold",
        "auto-accuracy-fail: rejects fp16 accuracy below 0.999 and falls back to original with rejected detail");
  check(has(bad_view.detail, "0.998") || has(bad_view.detail, "original"),
        "auto-accuracy-fail: fallback detail explains no qualified implemented profile");
  check(has(bad.log, "decision=fallback-original") && has(bad.log, "reason=no-qualified-profiles") &&
            has(bad.log, "fp16:accuracy-below-threshold") && has(bad.log, "selected_profile=none"),
        "auto-accuracy-fail: startup selection log reports fallback reason and rejected actual profile");
  hit_auto_cache(bad, "auto-accuracy-fail");
  same_vectors(bad, "auto-accuracy-fail");

  std::printf("\n-- auto with accuracy-qualified but unimplemented low-precision record --\n");
  const Observation unimpl = observe_auto(unimplemented_path, true);
  const SelectionView unimpl_view = check_auto_common(unimpl, "auto-unimplemented");
  check(unimpl_view.decision == "fallback-original" && unimpl_view.reason == "no-implemented-profiles" &&
            unimpl_view.selected_is_null && unimpl_view.records_total == 1 && unimpl_view.matching_records == 1 &&
            unimpl_view.unique_profiles == 1 && unimpl_view.qualified_count == 0 && unimpl_view.rejected_count == 1 &&
            unimpl_view.first_rejected_profile == "w8a16" &&
            unimpl_view.first_rejected_reason == "profile-not-implemented",
        "auto-unimplemented: qualified w8a16 record is excluded because this build implements only actual fp16; falls back to original");
  check(has(unimpl.log, "reason=no-implemented-profiles") && has(unimpl.log, "w8a16:profile-not-implemented"),
        "auto-unimplemented: startup log names no-implemented-profiles fallback and excluded w8a16");
  hit_auto_cache(unimpl, "auto-unimplemented");
  same_vectors(unimpl, "auto-unimplemented");

  std::printf("\n-- auto with records for another backend/input version --\n");
  const Observation unrelated = observe_auto(unrelated_path, true);
  const SelectionView unrelated_view = check_auto_common(unrelated, "auto-unrelated-records");
  check(unrelated_view.decision == "fallback-original" && unrelated_view.reason == "no-matching-records" &&
            unrelated_view.records_total == 2 && unrelated_view.matching_records == 0 &&
            unrelated_view.unique_profiles == 0 && unrelated_view.qualified_count == 0 &&
            unrelated_view.rejected_count == 0 && unrelated_view.selected_is_null &&
            unrelated_view.records_source == unrelated_path,
        "auto-unrelated-records: WeMM record and other-input-version record never qualify Gemma; fallback no-matching-records");
  check(has(unrelated.log, "reason=no-matching-records") && has(unrelated.log, "matching_records=0"),
        "auto-unrelated-records: startup log reports no-matching-records and matching_records=0");
  hit_auto_cache(unrelated, "auto-unrelated-records");
  same_vectors(unrelated, "auto-unrelated-records");

  std::printf("\n-- auto with one qualified actual profile recorded under original and fp16 --\n");
  const Observation selected = observe_auto(selected_path, true);
  const SelectionView selected_view = check_auto_common(selected, "auto-selected");
  check(selected_view.decision == "selected" && selected_view.reason == "fastest-qualified-profile" &&
            !selected_view.selected_is_null && selected_view.selected_profile == "fp16" &&
            selected_view.records_source == selected_path && selected_view.records_total == 2 &&
            selected_view.matching_records == 2 && selected_view.unique_profiles == 1 &&
            selected_view.qualified_count == 1 && selected_view.qualified_profiles.size() == 1 &&
            selected_view.qualified_profiles[0] == "fp16" && selected_view.rejected_count == 0,
        "auto-selected: duplicate original+fp16 records collapse to ONE actual fp16 candidate; selected fastest-qualified-profile");
  check(selected_view.first_record_count == 2 && selected_view.first_request_names.size() == 2 &&
            std::find(selected_view.first_request_names.begin(), selected_view.first_request_names.end(), "original") !=
                selected_view.first_request_names.end() &&
            std::find(selected_view.first_request_names.begin(), selected_view.first_request_names.end(), "fp16") !=
                selected_view.first_request_names.end(),
        "auto-selected: candidate records=2 with request names original/fp16 retained only as provenance");
  check(std::fabs(selected_view.first_p50_latency_ms - 4.2) < 1e-9 &&
            std::fabs(selected_view.first_throughput - 230.0) < 1e-9,
        "auto-selected: duplicate actual-profile metrics use conservative worst p50=4.2ms and lowest throughput=230 vectors/s");
  check(has(selected.log, "decision=selected") && has(selected.log, "reason=fastest-qualified-profile") &&
            has(selected.log, "selected_profile=fp16") && has(selected.log, "requested_quant=auto") &&
            has(selected.log, "effective_profile=fp16"),
        "auto-selected: startup log reports selected fp16 actual profile, reason and requested_quant=auto");
  hit_auto_cache(selected, "auto-selected");
  same_vectors(selected, "auto-selected");
  check_vectors(spec, selected, cases, "auto-selected", "auto-selected", nullptr, nullptr);
  check(selected.props_index_signature != original.props_index_signature &&
            selected.props_signatures == auto_none.props_signatures,
        "auto-selected: auto IndexSignature stays isolated from original and equals the auto fallback signature (same actual profile, same requested_quant)");

  test_cli_records_errors(exe, gemma_dir, cache_dir, temp_root, home, tmpdir);
  check_readonly_snapshot_equal(gemma_dir, "gemma-coreml", source_before);
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4 || argc > 5) {
    std::fprintf(stderr, "usage: ane_quant_auto_blackbox_tests <ghost-ane-embed> <gemma-model-dir> <gemma-reference-dir> [warm-cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string gemma_dir = argv[2];
  const std::string gemma_ref = argv[3];
  if (::access(exe.c_str(), X_OK) != 0) { std::fprintf(stderr, "not executable: %s\n", exe.c_str()); return 2; }
  const bool gemma_available = !gemma_dir.empty() &&
      ::access((gemma_dir + "/EmbeddingGemma2Text.mlpackage/Manifest.json").c_str(), R_OK) == 0 &&
      ::access((gemma_dir + "/embeddings.bf16").c_str(), R_OK) == 0;
  const std::string temp_root = make_temp_dir("ghostane-t32-blackbox");
  const std::string home = temp_root + "/home";
  const std::string tmpdir = temp_root + "/tmp";
  make_dirs(home + "/Library/Caches");
  make_dirs(tmpdir);
  std::string cache_dir;
  if (argc == 5 && argv[4] != nullptr && argv[4][0] != '\0') cache_dir = argv[4];
  else if (const char *env = std::getenv("GHOSTANE_T32_TEST_CACHE_DIR"); env != nullptr && env[0] != '\0') cache_dir = env;
  else cache_dir = temp_root + "/gemma-cache";
  make_dirs(cache_dir);
  std::printf("T32 blackbox: exe=%s model=%s cache=%s home=%s tmp=%s\n", exe.c_str(), gemma_dir.c_str(),
              cache_dir.c_str(), home.c_str(), tmpdir.c_str());
  if (!gemma_available) {
    std::printf("SKIP  EmbeddingGemma 2 Core ML package directory not provided or missing: '%s'\n", gemma_dir.c_str());
    remove_tree(temp_root);
    return 77;
  }
  run_gemma_auto_suite(exe, gemma_dir, gemma_ref, cache_dir, temp_root, home, tmpdir);
  remove_tree(temp_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
