// Black-box acceptance tests for T05b: native pooling constraints.
// Drives the real ghost-ane-embed process through public CLI and HTTP on both
// formal serving paths: EmbeddingGemma 2 Core ML (native mean pooling) and
// WeMM-Embedding-Omni-0.9B private ANE (native last pooling over the trailing
// <embedding> marker, bf16_prefix normalization). Verifies omitted vs matching
// --pooling equivalence, rejection of semantics-changing overrides/configs,
// /props and /v1/models pooling reporting, one vector per input and recovery.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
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
std::string g_evidence_dir;
std::vector<std::string> g_saved_logs;

struct EvidenceCase {
  std::string name;
  std::string input;
  std::string expected;
  std::string actual;
  bool passed = false;
};
std::vector<EvidenceCase> g_cases;

void check_case(const std::string &name, const std::string &input, const std::string &expected,
                const std::string &actual, bool passed) {
  EvidenceCase evidence{name, input, expected, actual, passed};
  g_cases.push_back(evidence);
  ++g_checks;
  if (passed) {
    std::printf("ok   %s\n     input:    %s\n     expected: %s\n     actual:   %s\n", name.c_str(), input.c_str(),
                expected.c_str(), actual.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n     input:    %s\n     expected: %s\n     actual:   %s\n", name.c_str(), input.c_str(),
                expected.c_str(), actual.c_str());
  }
}

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

std::string one_line(const std::string &text) {
  std::string out;
  for (const char c : text) {
    if (c == '\r') continue;
    if (c == '\n') {
      out += " | ";
    } else {
      out.push_back(c);
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  if (out.size() > 900) out = out.substr(0, 900) + "...<truncated>";
  return out;
}

std::string format_float(double value, int decimals) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.*f", decimals, value);
  return std::string(buffer);
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
}

void save_evidence_text(const std::string &name, const std::string &content) {
  if (g_evidence_dir.empty() || name.empty()) return;
  std::ofstream out(g_evidence_dir + "/" + name, std::ios::binary);
  out << content;
  if (!out) {
    std::fprintf(stderr, "warning: cannot write evidence file %s/%s\n", g_evidence_dir.c_str(), name.c_str());
    return;
  }
  if (std::find(g_saved_logs.begin(), g_saved_logs.end(), name) == g_saved_logs.end()) {
    g_saved_logs.push_back(name);
  }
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
  if (!current.empty()) ::mkdir(current.c_str(), 0700);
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
                              "/ghostane-t05b-out-XXXXXX";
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

struct Capture {
  int status = -1;
  bool timed_out = false;
  std::string output;
};

Capture run_capture(const std::string &exe, const std::vector<std::string> &args, int timeout_ms,
                    const std::string &home, const std::string &tmpdir) {
  std::vector<std::string> env = build_env(home, tmpdir);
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

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }
int exit_code(int status) {
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
  return -1;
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

bool all_finite(const std::vector<double> &v) {
  if (v.empty()) return false;
  for (double x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

std::string string_field(const ghostane::json::Value *root, const char *key) {
  if (root == nullptr) return "";
  const ghostane::json::Value *v = root->find(key);
  return v && v->type == ghostane::json::Value::Type::String ? v->string : "";
}

int64_t integer_field(const ghostane::json::Value *root, const char *key, int64_t fallback = -999999) {
  if (root == nullptr) return fallback;
  const ghostane::json::Value *v = root->find(key);
  if (v == nullptr || v->type != ghostane::json::Value::Type::Number || !v->number_is_integer) return fallback;
  return v->integer;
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

struct RefCase {
  std::string id;
  std::string input;
  std::vector<double> embedding;
};

bool load_reference(const std::string &reference_dir, bool wemm, std::vector<RefCase> *cases, std::string *error) {
  try {
    if (!wemm) {
      const auto root = ghostane::json::parse(read_file(reference_dir + "/cases.json"), error);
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
    const auto manifest = ghostane::json::parse(read_file(reference_dir + "/manifest.json"), error);
    if (!manifest.has_value()) return false;
    const auto *list = manifest->find("cases");
    if (list == nullptr || list->type != ghostane::json::Value::Type::Array) return false;
    const auto vectors = ghostane::read_npz(reference_dir + "/vectors.npz");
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

struct Service {
  pid_t pid = -1;
  std::uint16_t port = 0;
  std::string output_path;
  int exit_status = -1;
  bool reaped = false;
};

struct ModelSpec {
  std::string label;
  std::string model_id;
  std::string model_dir;
  bool wemm = false;
  std::string pooling;
  std::string normalization;
  std::string marker;
  int marker_id = -1;
  std::size_t dimensions = 768;
  double norm_tolerance = 0.01;
  double cosine_min = 0.999;
};

Service launch_service_impl(const std::string &exe, const std::string &model_dir,
                            const std::vector<std::string> &extra_args, const std::string &cache_dir,
                            const std::string &home, const std::string &tmpdir) {
  Service svc;
  svc.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(svc.port),
                                   "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  Child child = spawn_child(exe, args, build_env(home, tmpdir));
  svc.pid = child.pid;
  svc.output_path = child.output_path;
  return svc;
}

bool wait_service_ready(Service &svc, int timeout_ms, double *ready_ms) {
  const auto start = std::chrono::steady_clock::now();
  int waited = 0;
  while (waited < timeout_ms) {
    int status = 0;
    const pid_t reaped = ::waitpid(svc.pid, &status, WNOHANG);
    if (reaped == svc.pid) {
      svc.pid = -1;
      svc.reaped = true;
      svc.exit_status = status;
      return false;
    }
    const HttpResult health = http_request(svc.port, "GET", "/health", "");
    if (health.status == 200 && has(health.body, "ok")) {
      if (ready_ms != nullptr) {
        *ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      }
      return true;
    }
    ::usleep(20000);
    waited += 20;
  }
  return false;
}

int stop_service(Service &svc, std::string *log_out) {
  if (svc.pid > 0) {
    ::kill(svc.pid, SIGTERM);
    svc.exit_status = wait_for_exit(svc.pid, 30000);
    svc.pid = -1;
    svc.reaped = true;
  }
  std::string log = read_file(svc.output_path);
  ::unlink(svc.output_path.c_str());
  if (log_out != nullptr) *log_out = std::move(log);
  return svc.reaped ? exit_code(svc.exit_status) : -1;
}

// A positive-path startup can fail transiently when the shared host's ANE /
// Core ML resources are saturated by other concurrent jobs ("no ANE
// resources", ANE compiler failure, compute-plan construction failure).
// Retry only those explicitly transient environment diagnostics; deterministic
// failures (including any pooling/config rejection) fail immediately.
bool is_transient_ane_failure(const std::string &log) {
  return has(log, "no ANE resources") || has(log, "ANECCompile() FAILED") ||
         has(log, "Failed to construct compute plan") || has(log, "Program load failed") ||
         has(log, "compileWithQoS failed") || has(log, "loadWithQoS failed");
}

struct ReadyService {
  Service svc;
  bool ready = false;
  double ready_ms = 0.0;
  int attempts = 0;
  std::string final_log;
};

ReadyService launch_ready_service(const std::string &exe, const std::string &model_dir,
                                  const std::vector<std::string> &extra_args, const std::string &cache_dir,
                                  const std::string &home, const std::string &tmpdir) {
  ReadyService out;
  for (int attempt = 1; attempt <= 4; ++attempt) {
    out.svc = launch_service_impl(exe, model_dir, extra_args, cache_dir, home, tmpdir);
    out.attempts = attempt;
    double ready_ms = 0.0;
    if (wait_service_ready(out.svc, 300000, &ready_ms)) {
      out.ready = true;
      out.ready_ms = ready_ms;
      return out;
    }
    std::string log;
    stop_service(out.svc, &log);
    out.final_log = log;
    if (!is_transient_ane_failure(log)) return out;
    if (attempt < 4) ::sleep(static_cast<unsigned>(2 * attempt));
  }
  return out;
}

struct Capabilities {
  int props_status = 0;
  int models_status = 0;
  bool props_json_ok = false;
  bool models_json_ok = false;
  std::string props_body;
  std::string models_body;
  std::string props_pooling;
  std::string props_pooling_normalization;
  bool props_has_marker = false;
  std::string props_marker;
  int64_t props_marker_id = -999999;
  std::string models_pooling;
  std::string models_pooling_normalization;
  bool models_has_marker = false;
  std::string models_marker;
  int64_t models_marker_id = -999999;
  std::string models_id;
  int models_entries = 0;
};

Capabilities fetch_capabilities(std::uint16_t port) {
  Capabilities caps;
  const HttpResult props = http_request(port, "GET", "/props", "");
  const HttpResult models = http_request(port, "GET", "/v1/models", "");
  caps.props_status = props.status;
  caps.models_status = models.status;
  caps.props_body = props.body;
  caps.models_body = models.body;
  std::string error;
  const auto props_root = ghostane::json::parse(props.body, &error);
  if (props_root.has_value()) {
    caps.props_json_ok = true;
    caps.props_pooling = string_field(&*props_root, "pooling");
    caps.props_pooling_normalization = string_field(&*props_root, "pooling_normalization");
    caps.props_has_marker = props_root->find("pooling_marker") != nullptr;
    caps.props_marker = string_field(&*props_root, "pooling_marker");
    caps.props_marker_id = integer_field(&*props_root, "pooling_marker_token_id");
  }
  const auto models_root = ghostane::json::parse(models.body, &error);
  if (models_root.has_value()) {
    caps.models_json_ok = true;
    const auto *data = models_root->find("data");
    if (data && data->type == ghostane::json::Value::Type::Array) {
      caps.models_entries = static_cast<int>(data->array.size());
      if (!data->array.empty()) {
        const auto &entry = data->array[0];
        caps.models_id = string_field(&entry, "id");
        caps.models_pooling = string_field(&entry, "pooling");
        caps.models_pooling_normalization = string_field(&entry, "pooling_normalization");
        caps.models_has_marker = entry.find("pooling_marker") != nullptr;
        caps.models_marker = string_field(&entry, "pooling_marker");
        caps.models_marker_id = integer_field(&entry, "pooling_marker_token_id");
      }
    }
  }
  return caps;
}

struct EmbedResult {
  int status = 0;
  std::string body;
  bool json_ok = false;
  std::size_t data_entries = 0;
  bool index_zero = false;
  bool finite = false;
  std::vector<double> values;
  double norm = 0.0;
  double reference_cosine = -2.0;
  std::string error_text;
  int64_t prompt_tokens = -999999;
};

EmbedResult request_embedding(std::uint16_t port, const std::string &body, const RefCase *reference) {
  EmbedResult reply;
  const HttpResult http = http_request(port, "POST", "/v1/embeddings", body);
  reply.status = http.status;
  reply.body = http.body;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root.has_value() || root->type != ghostane::json::Value::Type::Object) return reply;
  reply.error_text = string_field(&*root, "error");
  if (const auto *usage = root->find("usage"); usage && usage->type == ghostane::json::Value::Type::Object) {
    reply.prompt_tokens = integer_field(usage, "prompt_tokens");
  }
  if (http.status != 200) return reply;
  reply.json_ok = true;
  const auto *data = root->find("data");
  if (data && data->type == ghostane::json::Value::Type::Array) {
    reply.data_entries = data->array.size();
    if (!data->array.empty()) {
      const auto &entry = data->array[0];
      const int64_t index = integer_field(&entry, "index");
      reply.index_zero = (index == 0);
      reply.values = number_array(entry.find("embedding"));
    }
  }
  reply.finite = all_finite(reply.values);
  reply.norm = l2_norm(reply.values);
  if (reference != nullptr) reply.reference_cosine = cosine(reply.values, reference->embedding);
  return reply;
}

std::string embed_body(const std::string &input, const std::string &pooling_override = "") {
  std::string body = "{\"input\":" + ghostane::json::quote(input) + ",\"encoding_format\":\"float\"";
  if (!pooling_override.empty()) body += ",\"pooling\":" + pooling_override;
  body += "}";
  return body;
}

std::string clauses_text(const std::vector<std::pair<std::string, bool>> &clauses) {
  std::string out;
  for (const auto &entry : clauses) {
    if (!out.empty()) out += "; ";
    out += entry.first + "=" + (entry.second ? "true" : "false");
  }
  return out;
}

std::map<std::string, std::pair<std::uintmax_t, long long>> snapshot_tree(const std::string &root) {
  std::map<std::string, std::pair<std::uintmax_t, long long>> entries;
  std::error_code ec;
  for (fs::recursive_directory_iterator it(root, fs::directory_options::none, ec), end; !ec && it != end;
       it.increment(ec)) {
    if (!fs::is_regular_file(it->path(), ec)) continue;
    struct stat st {};
    if (::stat(it->path().c_str(), &st) != 0) continue;
    entries[fs::relative(it->path(), root).generic_string()] = {
        static_cast<std::uintmax_t>(st.st_size),
        static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec};
  }
  return entries;
}

void run_live_suite(const std::string &exe, const ModelSpec &spec, const std::vector<RefCase> &cases,
                    const std::string &cache_dir, const std::string &home, const std::string &tmpdir,
                    const std::string &evidence_prefix) {
  std::printf("\n[%s live service: omitted vs explicit --pooling %s]\n", spec.label.c_str(), spec.pooling.c_str());
  const std::string native_quoted = "'" + spec.pooling + "'";
  const std::string model_native_line = "pooling constraint: model=" + spec.model_id + " native=" + spec.pooling +
                                        " normalization=" + spec.normalization;
  const std::string marker_clause =
      spec.wemm ? " marker=" + spec.marker + " marker_token_id=" + std::to_string(spec.marker_id) : "";

  // ---- Baseline: --pooling omitted ----
  const ReadyService omitted_ready_state = launch_ready_service(exe, spec.model_dir, {}, cache_dir, home, tmpdir);
  Service omitted = omitted_ready_state.svc;
  const double omitted_ready_ms = omitted_ready_state.ready_ms;
  const bool omitted_ready = omitted_ready_state.ready;
  check_case(spec.label + "-omitted-startup-ready",
             "ghost-ane-embed -m <" + spec.label + "> --cache-dir <warm-cache> (no --pooling)",
             "service becomes ready (GET /health 200 ok) within 300000 ms",
             omitted_ready ? "ready=true; ready_ms=" + format_float(omitted_ready_ms, 1)
                                   + "; attempts=" + std::to_string(omitted_ready_state.attempts)
                           : "ready=false; process_exited=" + std::string(omitted.reaped ? "true" : "false"),
             omitted_ready);
  if (!omitted_ready) {
    save_evidence_text("t05b-pooling-constraints.service-" + spec.label + "-omitted-failed.log",
                       omitted_ready_state.final_log);
    check_case(spec.label + "-omitted-failure-log", "stderr/stdout of failed start",
               "service ready log", "exit=" + std::to_string(omitted.reaped ? exit_code(omitted.exit_status) : -1) +
                                        "; log=" + one_line(omitted_ready_state.final_log.substr(0, 1500)),
               false);
    return;
  }
  std::string omitted_log_so_far = read_file(omitted.output_path);
  check_case(spec.label + "-omitted-startup-log", "--pooling omitted startup log",
             "log records " + model_native_line + " requested=omitted action=accepted-native" + marker_clause,
             "has_native_line=" + std::string(has(omitted_log_so_far, model_native_line +
                                                                    " requested=omitted action=accepted-native" + marker_clause)
                                                  ? "true"
                                                  : "false"),
             has(omitted_log_so_far, model_native_line + " requested=omitted action=accepted-native" + marker_clause));

  Capabilities caps = fetch_capabilities(omitted.port);
  const bool pooling_fields_ok = caps.props_status == 200 && caps.props_json_ok && caps.models_status == 200 &&
                                 caps.models_json_ok && caps.models_entries == 1 &&
                                 caps.props_pooling == spec.pooling && caps.models_pooling == spec.pooling &&
                                 caps.props_pooling_normalization == spec.normalization &&
                                 caps.models_pooling_normalization == spec.normalization;
  check_case(spec.label + "-props-pooling", "GET /props and GET /v1/models (omitted --pooling)",
             "HTTP 200 strict JSON; pooling=" + spec.pooling + "; pooling_normalization=" + spec.normalization +
                 " on both /props and /v1/models data[0]",
             "props_status=" + std::to_string(caps.props_status) + "; models_status=" +
                 std::to_string(caps.models_status) + "; models_entries=" + std::to_string(caps.models_entries) +
                 "; props.pooling=" + caps.props_pooling + "; props.pooling_normalization=" +
                 caps.props_pooling_normalization + "; models.pooling=" + caps.models_pooling +
                 "; models.pooling_normalization=" + caps.models_pooling_normalization,
             pooling_fields_ok);
  if (spec.wemm) {
    const bool marker_ok = caps.props_has_marker && caps.models_has_marker && caps.props_marker == spec.marker &&
                           caps.models_marker == spec.marker && caps.props_marker_id == spec.marker_id &&
                           caps.models_marker_id == spec.marker_id;
    check_case(spec.label + "-props-marker", "GET /props and GET /v1/models (WeMM marker fields)",
               "pooling_marker=<embedding>; pooling_marker_token_id=248077 on both /props and /v1/models data[0]",
               "props_marker=" + caps.props_marker + "; props_marker_token_id=" +
                   std::to_string(caps.props_marker_id) + "; models_marker=" + caps.models_marker +
                   "; models_marker_token_id=" + std::to_string(caps.models_marker_id),
               marker_ok);
  } else {
    const bool no_marker_ok = !caps.props_has_marker && !caps.models_has_marker;
    check_case(spec.label + "-props-no-marker", "GET /props and GET /v1/models (Gemma has no dedicated marker token)",
               "pooling_marker and pooling_marker_token_id absent",
               clauses_text({{"props_has_marker", caps.props_has_marker}, {"models_has_marker", caps.models_has_marker}}),
               no_marker_ok);
  }

  std::vector<std::string> baseline_bodies;
  bool all_vectors_ok = true;
  double worst_cos = 1.0, worst_norm_err = 0.0;
  for (const RefCase &c : cases) {
    const EmbedResult r = request_embedding(omitted.port, embed_body(c.input), &c);
    const double norm_err = std::fabs(r.norm - 1.0);
    const bool shape_ok = r.status == 200 && r.json_ok && r.data_entries == 1 && r.index_zero &&
                          r.values.size() == spec.dimensions && r.finite;
    const bool norm_ok = norm_err <= spec.norm_tolerance;
    const bool cosine_ok = r.reference_cosine >= spec.cosine_min;
    const bool ok = shape_ok && norm_ok && cosine_ok;
    all_vectors_ok = all_vectors_ok && ok;
    worst_cos = std::min(worst_cos, r.reference_cosine);
    worst_norm_err = std::max(worst_norm_err, norm_err);
    check_case(spec.label + "-omitted-" + c.id, "POST /v1/embeddings {\"input\":" + ghostane::json::quote(c.input) +
                                                   ",\"encoding_format\":\"float\"} (no pooling field)",
               "HTTP 200; exactly one vector index 0; dims=" + std::to_string(spec.dimensions) +
                   "; finite=true; |L2-1| <= " + format_float(spec.norm_tolerance, 3) +
                   "; official cosine >= " + format_float(spec.cosine_min, 3),
               "HTTP " + std::to_string(r.status) + "; data_entries=" + std::to_string(r.data_entries) +
                   "; index_zero=" + (r.index_zero ? "true" : "false") + "; dims=" + std::to_string(r.values.size()) +
                   "; finite=" + (r.finite ? "true" : "false") + "; norm=" + format_float(r.norm, 9) +
                   "; official_cosine=" + format_float(r.reference_cosine, 9) + "; prompt_tokens=" +
                   std::to_string(r.prompt_tokens),
               ok);
    baseline_bodies.push_back(r.body);
    const EmbedResult match =
        request_embedding(omitted.port, embed_body(c.input, ghostane::json::quote(spec.pooling)), &c);
    const bool identical = r.status == 200 && match.status == 200 && !r.body.empty() && match.body == r.body;
    check_case(spec.label + "-http-pooling-match-" + c.id,
               "POST /v1/embeddings with \"pooling\":\"" + spec.pooling + "\" for input " +
                   ghostane::json::quote(c.input),
               "HTTP 200; response body byte-identical to omitted-pooling request for the same input",
               "status=" + std::to_string(match.status) + "; byte_identical=" + (identical ? "true" : "false") +
                   "; body_bytes=" + std::to_string(match.body.size()),
               identical);
  }
  check_case(spec.label + "-omitted-reference-summary", std::to_string(cases.size()) + " official reference cases",
             "all vectors valid; worst official cosine >= " + format_float(spec.cosine_min, 3) +
                 "; worst |L2-1| <= " + format_float(spec.norm_tolerance, 3),
             "all_valid=" + std::string(all_vectors_ok ? "true" : "false") + "; worst_cosine=" +
                 format_float(worst_cos, 9) + "; worst_norm_error=" + format_float(worst_norm_err, 9),
             all_vectors_ok);

  // Semantics-changing HTTP pooling overrides.
  const std::vector<std::string> bad_values =
      spec.wemm ? std::vector<std::string>{"mean", "cls", "none", "rank", "bogus", "", "LAST"}
                : std::vector<std::string>{"last", "cls", "none", "rank", "bogus", "", "MEAN"};
  const std::string first_input = cases.front().input;
  for (const std::string &value : bad_values) {
    const EmbedResult r =
        request_embedding(omitted.port, embed_body(first_input, ghostane::json::quote(value)), nullptr);
    bool ok = r.status == 400 && !r.error_text.empty() && has(r.error_text, "pooling") &&
              has(r.error_text, "rejected") && has(r.error_text, "changes model pooling semantics") &&
              has(r.error_text, "native " + native_quoted);
    if (!value.empty()) ok = ok && has(r.error_text, value);
    if (spec.wemm) ok = ok && has(r.error_text, spec.marker) && has(r.error_text, std::to_string(spec.marker_id));
    const std::string label_value = value.empty() ? "empty" : value;
    check_case(spec.label + "-http-reject-pooling-" + label_value,
               "POST /v1/embeddings {\"input\":...,\"pooling\":" + ghostane::json::quote(value) + "}",
               "HTTP 400 JSON error naming pooling, the rejected value, native " + native_quoted +
                   " and semantics change" + (spec.wemm ? " plus final <embedding> token id 248077" : ""),
               "HTTP " + std::to_string(r.status) + "; error=" + ghostane::json::quote(r.error_text), ok);
  }
  for (const char *json_value : {"null", "1", "true", "false", "[]", "{}"}) {
    const std::string body = "{\"input\":" + ghostane::json::quote(first_input) + ",\"pooling\":" + json_value + "}";
    const EmbedResult r = request_embedding(omitted.port, body, nullptr);
    const bool ok = r.status == 400 && has(r.error_text, "'pooling' must be a string when present");
    check_case(spec.label + "-http-reject-pooling-nonstring-" + std::string(json_value),
               "POST /v1/embeddings with non-string \"pooling\":" + std::string(json_value),
               "HTTP 400 JSON error: 'pooling' must be a string when present",
               "HTTP " + std::to_string(r.status) + "; error=" + ghostane::json::quote(r.error_text), ok);
  }
  const RefCase &first_case = cases.front();
  const EmbedResult recovered = request_embedding(omitted.port, embed_body(first_input), &first_case);
  const bool recovered_ok = recovered.status == 200 && recovered.body == baseline_bodies.front() &&
                            recovered.data_entries == 1 && recovered.index_zero;
  check_case(spec.label + "-http-recovery-after-pooling-rejections",
             "POST /v1/embeddings valid request after all rejected pooling overrides",
             "HTTP 200; body byte-identical to pre-rejection baseline; still one vector",
             "HTTP " + std::to_string(recovered.status) + "; byte_identical=" +
                 (recovered.body == baseline_bodies.front() ? "true" : "false") + "; data_entries=" +
                 std::to_string(recovered.data_entries),
             recovered_ok);

  const int omitted_successes = static_cast<int>(cases.size() * 2 + 1);
  std::string omitted_log;
  const int omitted_exit = stop_service(omitted, &omitted_log);
  save_evidence_text(evidence_prefix + "service-" + spec.label + "-omitted.log", omitted_log);
  check_case(spec.label + "-omitted-clean-shutdown", "SIGTERM after omitted-pooling requests",
             "clean exit code 0", "exit code " + std::to_string(omitted_exit), omitted_exit == 0);
  if (spec.wemm) {
    const std::string marker_line = "wemm native pooling: strategy=last marker=<embedding> marker_token_id=248077 "
                                    "final_token_id=248077 final_token_matches=true normalization=bf16_prefix";
    int count = 0;
    std::size_t pos = 0;
    while ((pos = omitted_log.find(marker_line, pos)) != std::string::npos) {
      ++count;
      pos += marker_line.size();
    }
    check_case(spec.label + "-omitted-marker-log-count", "WeMM service log after " +
                                                               std::to_string(omitted_successes) + " successful requests",
               "each successful request logs strategy=last marker=<embedding> marker_token_id=248077 "
               "final_token_id=248077 final_token_matches=true normalization=bf16_prefix",
               "matching_lines=" + std::to_string(count) + "; expected=" + std::to_string(omitted_successes),
               count == omitted_successes);
    check_case(spec.label + "-omitted-no-marker-mismatch-log", "WeMM service log marker mismatch scan",
               "no final_token_matches=false line", "contains_false=" +
                                                        std::string(has(omitted_log, "final_token_matches=false") ? "true"
                                                                                                                   : "false"),
               !has(omitted_log, "final_token_matches=false"));
  }

  // ---- Explicit matching --pooling <native> ----
  const ReadyService explicit_ready_state =
      launch_ready_service(exe, spec.model_dir, {"--pooling", spec.pooling}, cache_dir, home, tmpdir);
  Service explicit_svc = explicit_ready_state.svc;
  const double explicit_ready_ms = explicit_ready_state.ready_ms;
  const bool explicit_ready = explicit_ready_state.ready;
  check_case(spec.label + "-explicit-startup-ready",
             "ghost-ane-embed -m <" + spec.label + "> --cache-dir <warm-cache> --pooling " + spec.pooling,
             "service becomes ready (GET /health 200 ok) within 300000 ms",
             explicit_ready ? "ready=true; ready_ms=" + format_float(explicit_ready_ms, 1)
                                    + "; attempts=" + std::to_string(explicit_ready_state.attempts)
                            : "ready=false; process_exited=" + std::string(explicit_svc.reaped ? "true" : "false"),
             explicit_ready);
  if (!explicit_ready) {
    save_evidence_text(evidence_prefix + "service-" + spec.label + "-explicit-failed.log",
                       explicit_ready_state.final_log);
    return;
  }
  const std::string explicit_log_so_far = read_file(explicit_svc.output_path);
  const std::string explicit_needle =
      model_native_line + " requested=" + spec.pooling + " action=accepted-explicit-native" + marker_clause;
  check_case(spec.label + "-explicit-startup-log", "--pooling " + spec.pooling + " startup log",
             "log records " + explicit_needle, "has_explicit_native_line=" +
                                                    std::string(has(explicit_log_so_far, explicit_needle) ? "true"
                                                                                                           : "false"),
             has(explicit_log_so_far, explicit_needle));
  Capabilities explicit_caps = fetch_capabilities(explicit_svc.port);
  const bool caps_identical = explicit_caps.props_body == caps.props_body &&
                              explicit_caps.models_body == caps.models_body &&
                              explicit_caps.props_pooling == spec.pooling &&
                              explicit_caps.props_pooling_normalization == spec.normalization;
  check_case(spec.label + "-explicit-capabilities-match-omitted",
             "GET /props and GET /v1/models with --pooling " + spec.pooling,
             "HTTP 200; capability documents byte-identical to omitted --pooling baseline; pooling fields intact",
             "props_byte_identical=" + std::string(explicit_caps.props_body == caps.props_body ? "true" : "false") +
                 "; models_byte_identical=" + std::string(explicit_caps.models_body == caps.models_body ? "true" : "false") +
                 "; props.pooling=" + explicit_caps.props_pooling,
             caps_identical);
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const RefCase &c = cases[i];
    const EmbedResult r = request_embedding(explicit_svc.port, embed_body(c.input), &c);
    const bool identical = r.status == 200 && r.json_ok && !r.body.empty() && r.body == baseline_bodies[i];
    check_case(spec.label + "-explicit-cli-matches-omitted-" + c.id,
               "POST /v1/embeddings input " + ghostane::json::quote(c.input) +
                   " against service started with --pooling " + spec.pooling,
               "HTTP 200; response body byte-identical to omitted --pooling baseline",
               "status=" + std::to_string(r.status) + "; byte_identical=" + (identical ? "true" : "false") +
                   "; body_bytes=" + std::to_string(r.body.size()) + "; finite=" +
                   (r.finite ? "true" : "false") + "; dims=" + std::to_string(r.values.size()) + "; norm=" +
                   format_float(r.norm, 9) + "; official_cosine=" + format_float(r.reference_cosine, 9),
               identical);
  }
  std::string explicit_log;
  const int explicit_exit = stop_service(explicit_svc, &explicit_log);
  save_evidence_text(evidence_prefix + "service-" + spec.label + "-pooling-" + spec.pooling + ".log", explicit_log);
  check_case(spec.label + "-explicit-clean-shutdown", "SIGTERM after explicit matching pooling requests",
             "clean exit code 0", "exit code " + std::to_string(explicit_exit), explicit_exit == 0);
  if (spec.wemm) {
    const std::string marker_line = "wemm native pooling: strategy=last marker=<embedding> marker_token_id=248077 "
                                    "final_token_id=248077 final_token_matches=true normalization=bf16_prefix";
    int count = 0;
    std::size_t pos = 0;
    while ((pos = explicit_log.find(marker_line, pos)) != std::string::npos) {
      ++count;
      pos += marker_line.size();
    }
    check_case(spec.label + "-explicit-marker-log-count", "WeMM --pooling last log after " +
                                                                 std::to_string(cases.size()) + " successful requests",
               "each successful request logs trailing marker check (final_token_id=248077, matches=true)",
               "matching_lines=" + std::to_string(count) + "; expected=" + std::to_string(cases.size()),
               count == static_cast<int>(cases.size()));
  }
}

std::string replace_once(const std::string &text, const std::string &from, const std::string &to, bool *ok) {
  const std::size_t pos = text.find(from);
  if (pos == std::string::npos) {
    *ok = false;
    return text;
  }
  std::string out = text;
  out.replace(pos, from.size(), to);
  return out;
}

void run_cli_suite(const std::string &exe, const std::string &gemma_dir, const std::string &wemm_dir,
                   bool gemma_available, bool wemm_available, const std::string &cache_dir,
                   const std::string &home, const std::string &tmpdir, const std::string &temp_root,
                   const std::string &evidence_prefix) {
  std::printf("\n[CLI and config startup pooling validation]\n");
  const Capture help = run_capture(exe, {"--help"}, 15000, home, tmpdir);
  bool help_ok = exited_ok(help.status) && !help.timed_out;
  for (const char *needle : {"--pooling", "none, mean, cls, last, rank", "EmbeddingGemma 2", "WeMM",
                             "<embedding>", "248077", "bf16_prefix", "exit code 1", "exit code 2", "request time",
                             "Pooling can never be overridden"}) {
    help_ok = help_ok && has(help.output, needle);
  }
  if (!g_evidence_dir.empty()) save_evidence_text(evidence_prefix + "help.txt", help.output);
  check_case("cli-help-documents-pooling", "ghost-ane-embed --help",
             "exit 0; help lists --pooling vocabulary, native mean/last constraints, <embedding> 248077, "
             "bf16_prefix and exit codes 1/2",
             "exit code " + std::to_string(exit_code(help.status)) + "; output=" + one_line(help.output), help_ok);

  for (const char *value : {"bogus", "MEAN", "average"}) {
    const Capture r = run_capture(exe, {"--pooling", value}, 15000, home, tmpdir);
    const bool ok = !r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 &&
                    has(r.output, "invalid value for '--pooling'") && has(r.output, value) &&
                    has(r.output, "none, mean, cls, last, rank");
    save_evidence_text(evidence_prefix + "startup-cli-invalid-" + value + ".log", r.output);
    check_case(std::string("cli-pooling-unknown-") + value, std::string("ghost-ane-embed --pooling ") + value,
               "exit code 2; invalid value names the value and valid vocabulary; no service started",
               "exit code " + std::to_string(exit_code(r.status)) + "; output=" + one_line(r.output), ok);
  }
  {
    const Capture r = run_capture(exe, {"--pooling"}, 15000, home, tmpdir);
    const bool ok = !r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 &&
                    has(r.output, "--pooling") && has(r.output, "requires a value");
    save_evidence_text(evidence_prefix + "startup-cli-missing-value.log", r.output);
    check_case("cli-pooling-missing-value", "ghost-ane-embed --pooling",
               "exit code 2; option requires a value", "exit code " + std::to_string(exit_code(r.status)) +
                                                           "; output=" + one_line(r.output), ok);
  }
  {
    const Capture r = run_capture(exe, {"--pooling", "mean", "--pooling", "mean"}, 15000, home, tmpdir);
    const bool ok = !r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 &&
                    has(r.output, "cannot be given more than once");
    save_evidence_text(evidence_prefix + "startup-cli-duplicate.log", r.output);
    check_case("cli-pooling-duplicate", "ghost-ane-embed --pooling mean --pooling mean",
               "exit code 2; duplicate option rejected", "exit code " + std::to_string(exit_code(r.status)) +
                                                              "; output=" + one_line(r.output), ok);
  }
  {
    const Capture r = run_capture(exe, {"--pooling", "mean", "--self-check", "-m", "/nonexistent"}, 15000, home,
                                  tmpdir);
    const bool ok = !r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 2 &&
                    has(r.output, "only valid in serving mode");
    save_evidence_text(evidence_prefix + "startup-cli-self-check.log", r.output);
    check_case("cli-pooling-rejected-in-self-check", "ghost-ane-embed --pooling mean --self-check -m /nonexistent",
               "exit code 2; serving-only diagnostic", "exit code " + std::to_string(exit_code(r.status)) +
                                                            "; output=" + one_line(r.output), ok);
  }
  {
    const Capture r = run_capture(exe, {"--pooling", "mean"}, 15000, home, tmpdir);
    const bool ok = !r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 1 &&
                    has(r.output, "option '--pooling' is only valid with a loaded embedding model directory") &&
                    !has(r.output, "listening on");
    save_evidence_text(evidence_prefix + "startup-cli-no-model.log", r.output);
    check_case("cli-pooling-without-model", "ghost-ane-embed --pooling mean (no -m)",
               "exit code 1; explicit message that --pooling requires a loaded embedding model directory; never listens",
               "exit code " + std::to_string(exit_code(r.status)) + "; output=" + one_line(r.output), ok);
  }
  {
    const Capture r = run_capture(exe, {"--pooling", "mean", "--version"}, 15000, home, tmpdir);
    const bool ok = exited_ok(r.status) && has(r.output, "ghost-ane-embed");
    check_case("cli-pooling-with-version", "ghost-ane-embed --pooling mean --version",
               "exit 0; version printed without starting service", "exit code " + std::to_string(exit_code(r.status)) +
                                                                       "; output=" + one_line(r.output), ok);
  }

  if (gemma_available) {
    for (const char *value : {"none", "cls", "last", "rank"}) {
      const int port = reserve_free_port();
      const Capture r = run_capture(exe, {"-m", gemma_dir, "--pooling", value, "--cache-dir", cache_dir, "--host",
                                          "127.0.0.1", "--port", std::to_string(port)},
                                    20000, home, tmpdir);
      const bool ok = !r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 1 &&
                      has(r.output, "--pooling") && has(r.output, value) && has(r.output, "embeddinggemma-2") &&
                      has(r.output, "native 'mean'") && has(r.output, "changes pooling semantics") &&
                      has(r.output, "(mean over all real sequence tokens)") && !has(r.output, "listening on") &&
                      !has(r.output, "embedding engine ready");
      save_evidence_text(evidence_prefix + "startup-gemma-reject-pooling-" + value + ".log", r.output);
      check_case(std::string("cli-gemma-reject-pooling-") + value,
                 std::string("ghost-ane-embed -m <gemma> --pooling ") + value + " (real executable)",
                 "exit code 1 before listening; diagnostic names --pooling, value, embeddinggemma-2, native 'mean', "
                 "semantics change and mean over all real sequence tokens",
                 "exit code " + std::to_string(exit_code(r.status)) + "; timed_out=" +
                     (r.timed_out ? "true" : "false") + "; output=" + one_line(r.output),
                 ok);
    }
  }
  if (wemm_available) {
    for (const char *value : {"none", "mean", "cls", "rank"}) {
      const int port = reserve_free_port();
      const Capture r = run_capture(exe, {"-m", wemm_dir, "--pooling", value, "--cache-dir", cache_dir, "--host",
                                          "127.0.0.1", "--port", std::to_string(port)},
                                    20000, home, tmpdir);
      const bool ok = !r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 1 &&
                      has(r.output, "--pooling") && has(r.output, value) &&
                      has(r.output, "wemm-embedding-omni-0.9b") && has(r.output, "native 'last'") &&
                      has(r.output, "final <embedding> token") && has(r.output, "248077") &&
                      has(r.output, "changes pooling semantics") && !has(r.output, "listening on") &&
                      !has(r.output, "embedding engine ready");
      save_evidence_text(evidence_prefix + "startup-wemm-reject-pooling-" + value + ".log", r.output);
      check_case(std::string("cli-wemm-reject-pooling-") + value,
                 std::string("ghost-ane-embed -m <wemm> --pooling ") + value + " (real executable)",
                 "exit code 1 before model preparation/listening; diagnostic names --pooling, value, "
                 "wemm-embedding-omni-0.9b, native 'last', final <embedding> token 248077 and semantics change",
                 "exit code " + std::to_string(exit_code(r.status)) + "; timed_out=" +
                     (r.timed_out ? "true" : "false") + "; output=" + one_line(r.output),
                 ok);
    }

    // Read-only config.json variants in a temp directory with symlinked large read-only files.
    const std::string official_config = read_file(wemm_dir + "/config.json");
    struct ConfigVariant {
      const char *name;
      bool remove_pooling_type;
      const char *from;
      const char *to;
      std::vector<std::string> needles;
      std::string expected_desc;
    };
    const std::string missing_line = "  \"pooling_type\": \"LAST\",\n";
    const std::vector<ConfigVariant> variants = {
        {"pooling-type-mean", false, "\"pooling_type\": \"LAST\"", "\"pooling_type\": \"MEAN\"",
         {"invalid WeMM model configuration", "unsupported pooling_type 'MEAN'", "expected LAST", "<embedding>"},
         "exit code 1 before listening; invalid WeMM model configuration: unsupported pooling_type 'MEAN' "
         "(expected LAST: final <embedding> token)"},
        {"pooling-type-lowercase-last", false, "\"pooling_type\": \"LAST\"", "\"pooling_type\": \"last\"",
         {"invalid WeMM model configuration", "unsupported pooling_type 'last'", "expected LAST"},
         "exit code 1 before listening; invalid WeMM model configuration: unsupported pooling_type 'last'"},
        {"pooling-type-missing", true, "", "",
         {"invalid WeMM model configuration", "missing pooling_type", "expected LAST", "<embedding>"},
         "exit code 1 before listening; invalid WeMM model configuration: missing pooling_type (expected LAST)"},
        {"pooling-normalization-incompatible", false, "\"pooling_normalization\": \"bf16_prefix\"",
         "\"pooling_normalization\": \"bf16_full_then_fp32_mrl\"",
         {"invalid WeMM model configuration", "unsupported pooling_normalization 'bf16_full_then_fp32_mrl'",
          "expected bf16_prefix"},
         "exit code 1 before listening; invalid WeMM model configuration: unsupported pooling_normalization "
         "'bf16_full_then_fp32_mrl' (expected bf16_prefix)"},
    };
    for (const ConfigVariant &variant : variants) {
      std::string mutated = official_config;
      bool mutated_ok = true;
      if (variant.remove_pooling_type) {
        const std::size_t pos = mutated.find(missing_line);
        if (pos == std::string::npos) {
          mutated_ok = false;
        } else {
          mutated.erase(pos, missing_line.size());
        }
      } else {
        mutated = replace_once(mutated, variant.from, variant.to, &mutated_ok);
      }
      const std::string variant_dir = temp_root + "/config-variants/" + variant.name;
      make_dirs(variant_dir);
      write_file(variant_dir + "/config.json", mutated);
      if (::symlink((wemm_dir + "/model.safetensors").c_str(), (variant_dir + "/model.safetensors").c_str()) != 0 ||
          ::symlink((wemm_dir + "/tokenizer.json").c_str(), (variant_dir + "/tokenizer.json").c_str()) != 0) {
        std::perror("symlink");
        std::exit(2);
      }
      const int port = reserve_free_port();
      const Capture r = run_capture(exe, {"-m", variant_dir, "--cache-dir", cache_dir, "--host", "127.0.0.1",
                                          "--port", std::to_string(port)},
                                    20000, home, tmpdir);
      bool ok = mutated_ok && !r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 1 &&
                !has(r.output, "listening on") && !has(r.output, "embedding engine ready");
      for (const std::string &needle : variant.needles) ok = ok && has(r.output, needle);
      save_evidence_text(evidence_prefix + "startup-wemm-config-" + variant.name + ".log", r.output);
      check_case(std::string("config-wemm-") + variant.name,
                 "ghost-ane-embed -m <temp symlink dir with mutated config.json: " + std::string(variant.name) + ">",
                 variant.expected_desc,
                 "mutated=" + std::string(mutated_ok ? "true" : "false") + "; exit code " +
                     std::to_string(exit_code(r.status)) + "; timed_out=" + (r.timed_out ? "true" : "false") +
                     "; output=" + one_line(r.output),
                 ok);
    }
  }
}

void write_report(const std::string &exe, const std::string &gemma_dir, const std::string &wemm_dir,
                  const std::string &gemma_ref, const std::string &wemm_ref, const std::string &cache_dir,
                  const std::string &home, const std::string &tmpdir, bool gemma_available, bool wemm_available) {
  if (g_evidence_dir.empty()) return;
  std::time_t now = std::time(nullptr);
  std::tm utc {};
  ::gmtime_r(&now, &utc);
  char generated_at[32] = "unknown";
  std::strftime(generated_at, sizeof(generated_at), "%Y-%m-%dT%H:%M:%SZ", &utc);
  utsname uts {};
  const bool uname_ok = ::uname(&uts) == 0;
  std::ofstream out(g_evidence_dir + "/t05b-pooling-constraints.json", std::ios::binary);
  out << "{\n";
  out << "  \"schema\": \"t05b-pooling-constraints.blackbox.v1\",\n";
  out << "  \"task\": \"GhostAneEmbed #6 [T05b] native pooling constraints\",\n";
  out << "  \"generated_by\": \"pooling_blackbox_tests\",\n";
  out << "  \"generated_at\": " << ghostane::json::quote(generated_at) << ",\n";
  out << "  \"binary\": " << ghostane::json::quote(exe) << ",\n";
  out << "  \"binary_sha256\": " << ghostane::json::quote(ghostane::sha256_file(exe)) << ",\n";
  out << "  \"host\": " << ghostane::json::quote(uname_ok ? std::string(uts.machine) + " / " + uts.sysname + " " +
                                                                           uts.release + " (" + uts.version + ")"
                                                             : "unknown") << ",\n";
  out << "  \"cache_dir\": " << ghostane::json::quote(cache_dir) << ",\n";
  out << "  \"test_home\": " << ghostane::json::quote(home) << ",\n";
  out << "  \"test_tmpdir\": " << ghostane::json::quote(tmpdir) << ",\n";
  out << "  \"gemma_model_dir\": " << ghostane::json::quote(gemma_dir) << ",\n";
  out << "  \"gemma_available\": " << (gemma_available ? "true" : "false") << ",\n";
  out << "  \"gemma_reference_dir\": " << ghostane::json::quote(gemma_ref) << ",\n";
  out << "  \"wemm_model_dir\": " << ghostane::json::quote(wemm_dir) << ",\n";
  out << "  \"wemm_available\": " << (wemm_available ? "true" : "false") << ",\n";
  out << "  \"wemm_reference_dir\": " << ghostane::json::quote(wemm_ref) << ",\n";
  out << "  \"checks\": " << g_checks << ",\n";
  out << "  \"failures\": " << g_failures << ",\n";
  out << "  \"all_passed\": " << (g_failures == 0 ? "true" : "false") << ",\n";
  out << "  \"evidence_logs\": [";
  for (std::size_t i = 0; i < g_saved_logs.size(); ++i) {
    if (i != 0) out << ", ";
    out << ghostane::json::quote(g_saved_logs[i]);
  }
  out << "],\n";
  out << "  \"cases\": [\n";
  for (std::size_t i = 0; i < g_cases.size(); ++i) {
    const auto &c = g_cases[i];
    out << "    {\"name\": " << ghostane::json::quote(c.name) << ", \"input\": " << ghostane::json::quote(c.input)
        << ", \"expected\": " << ghostane::json::quote(c.expected) << ", \"actual\": "
        << ghostane::json::quote(c.actual) << ", \"passed\": " << (c.passed ? "true" : "false") << "}";
    if (i + 1 < g_cases.size()) out << ",";
    out << "\n";
  }
  out << "  ]\n}\n";
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 6) {
    std::fprintf(stderr,
                 "usage: pooling_blackbox_tests <ghost-ane-embed> <gemma-model-dir> <wemm-model-dir> "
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
  if (const char *dir = std::getenv("GHOSTANE_T05B_EVIDENCE_DIR"); dir != nullptr && *dir != '\0') {
    g_evidence_dir = dir;
    std::error_code ec;
    fs::create_directories(g_evidence_dir, ec);
  }
  const bool gemma_available =
      !gemma_dir.empty() && ::access((gemma_dir + "/EmbeddingGemma2Text.mlpackage/Manifest.json").c_str(), R_OK) == 0 &&
      ::access((gemma_dir + "/embeddings.bf16").c_str(), R_OK) == 0;
  const bool wemm_available = !wemm_dir.empty() &&
                              ::access((wemm_dir + "/model.safetensors").c_str(), R_OK) == 0 &&
                              ::access((wemm_dir + "/config.json").c_str(), R_OK) == 0;
  if (!gemma_available) {
    std::printf("SKIP  EmbeddingGemma 2 Core ML package directory not provided or missing: '%s'\n", gemma_dir.c_str());
  }
  if (!wemm_available) {
    std::printf("SKIP  WeMM-Embedding-Omni-0.9B model directory not provided or missing: '%s'\n", wemm_dir.c_str());
  }
  if (!gemma_available && !wemm_available) return 77;

  const std::string temp_root = make_temp_dir("ghostane-t05b-blackbox");
  const char *env_home = std::getenv("GHOSTANE_TEST_HOME");
  const char *env_tmp = std::getenv("TMPDIR");
  const char *env_cache = std::getenv("GHOSTANE_TEST_CACHE_DIR");
  const std::string home = (env_home != nullptr && *env_home != '\0') ? env_home : temp_root + "/home";
  const std::string tmpdir = (env_tmp != nullptr && *env_tmp != '\0') ? env_tmp : temp_root + "/tmp";
  const std::string cache_dir = (env_cache != nullptr && *env_cache != '\0') ? env_cache : temp_root + "/cache";
  make_dirs(home + "/Library/Caches");
  make_dirs(tmpdir);
  make_dirs(cache_dir);
  std::printf("pooling blackbox: exe=%s home=%s tmpdir=%s cache_dir=%s evidence_dir=%s\n", exe.c_str(), home.c_str(),
              tmpdir.c_str(), cache_dir.c_str(), g_evidence_dir.empty() ? "<unset>" : g_evidence_dir.c_str());

  const std::map<std::string, std::pair<std::uintmax_t, long long>> gemma_before =
      gemma_available ? snapshot_tree(gemma_dir) : std::map<std::string, std::pair<std::uintmax_t, long long>>{};
  const std::map<std::string, std::pair<std::uintmax_t, long long>> wemm_before =
      wemm_available ? snapshot_tree(wemm_dir) : std::map<std::string, std::pair<std::uintmax_t, long long>>{};
  const std::string evidence_prefix = "t05b-pooling-constraints.";

  run_cli_suite(exe, gemma_dir, wemm_dir, gemma_available, wemm_available, cache_dir, home, tmpdir, temp_root,
                evidence_prefix);

  if (gemma_available) {
    std::vector<RefCase> cases;
    std::string error;
    const bool loaded = load_reference(gemma_ref, false, &cases, &error);
    check_case("reference-gemma-loaded", gemma_ref + "/cases.json",
               std::string("official google/embeddinggemma-2 reference cases load (9 x 768-d)") +
                   (loaded ? "" : "; error=" + error),
               "cases=" + std::to_string(cases.size()), loaded && cases.size() == 9);
    if (loaded) {
      ModelSpec spec;
      spec.label = "gemma";
      spec.model_id = "embeddinggemma-2";
      spec.model_dir = gemma_dir;
      spec.wemm = false;
      spec.pooling = "mean";
      spec.normalization = "l2";
      spec.dimensions = 768;
      spec.norm_tolerance = 0.01;
      spec.cosine_min = 0.999;
      run_live_suite(exe, spec, cases, cache_dir, home, tmpdir, evidence_prefix);
    }
  }
  if (wemm_available) {
    std::vector<RefCase> cases;
    std::string error;
    const bool loaded = load_reference(wemm_ref, true, &cases, &error);
    check_case("reference-wemm-loaded", wemm_ref + "/manifest.json + vectors.npz",
               "official tencent/WeMM-Embedding-Omni-0.9B reference cases load (3 x 1024-d)", 
               "cases=" + std::to_string(cases.size()), loaded && cases.size() == 3);
    if (loaded) {
      ModelSpec spec;
      spec.label = "wemm";
      spec.model_id = "wemm-embedding-omni-0.9b";
      spec.model_dir = wemm_dir;
      spec.wemm = true;
      spec.pooling = "last";
      spec.normalization = "bf16_prefix";
      spec.marker = "<embedding>";
      spec.marker_id = 248077;
      spec.dimensions = 1024;
      spec.norm_tolerance = 0.005;
      spec.cosine_min = 0.999;
      run_live_suite(exe, spec, cases, cache_dir, home, tmpdir, evidence_prefix);
    }
  }

  if (gemma_available) {
    const auto after = snapshot_tree(gemma_dir);
    check_case("gemma-readonly-source-unchanged", gemma_dir,
               "read-only source (file inventory, sizes, mtimes) unchanged after all CLI/HTTP runs",
               "unchanged=" + std::string(after == gemma_before ? "true" : "false"), after == gemma_before);
  }
  if (wemm_available) {
    const auto after = snapshot_tree(wemm_dir);
    check_case("wemm-readonly-source-unchanged", wemm_dir,
               "read-only source (file inventory, sizes, mtimes) unchanged after all CLI/HTTP/config runs",
               "unchanged=" + std::string(after == wemm_before ? "true" : "false"), after == wemm_before);
  }

  write_report(exe, gemma_dir, wemm_dir, gemma_ref, wemm_ref, cache_dir, home, tmpdir, gemma_available,
               wemm_available);
  remove_tree(temp_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
