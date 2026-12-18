// Black-box acceptance tests for T10 service authentication.
// The real ghost-ane-embed process is driven over its public CLI and HTTP
// interface against the read-only compatible EmbeddingGemma 2 Core ML package
// and the pinned official reference vectors. Covers: auth disabled, --api-key,
// --api-key-file, public GET/HEAD /health, 401 challenges, recovery, startup
// rejection diagnostics, and proof that logs/errors never echo key material.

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

#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

extern char **environ;

namespace {

int g_checks = 0;
int g_failures = 0;
std::string g_evidence_dir;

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

char ascii_lower(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool ascii_iequals(const std::string &a, const std::string &b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
  }
  return true;
}

std::string trim_ows(const std::string &value) {
  std::size_t begin = 0;
  std::size_t end = value.size();
  while (begin < end && (value[begin] == ' ' || value[begin] == '\t')) ++begin;
  while (end > begin && (value[end - 1] == ' ' || value[end - 1] == '\t')) --end;
  return value.substr(begin, end - begin);
}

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
  if (out.size() > 600) out = out.substr(0, 600) + "...<truncated>";
  return out;
}

std::string format_float(double value, int decimals) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.*f", decimals, value);
  return std::string(buffer);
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

std::string make_temp_path() {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t10-test-XXXXXX";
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

void make_dirs(const std::string &path) {
  std::string current;
  for (const char c : path) {
    current.push_back(c);
    if (c == '/' && current.size() > 1) ::mkdir(current.c_str(), 0700);
  }
  if (!current.empty()) ::mkdir(current.c_str(), 0700);
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_text_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary);
  out << content;
  if (!out) {
    std::perror("write_text_file");
    std::exit(2);
  }
}

void save_evidence_text(const std::string &name, const std::string &content) {
  if (g_evidence_dir.empty() || name.empty()) return;
  std::ofstream out(g_evidence_dir + "/" + name, std::ios::binary);
  out << content;
  if (!out) std::fprintf(stderr, "warning: cannot write evidence file %s/%s\n", g_evidence_dir.c_str(), name.c_str());
}

struct ScopedTempDir {
  std::string path;
  explicit ScopedTempDir(const std::string &prefix) : path(make_temp_dir(prefix)) {}
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct Child {
  pid_t pid = -1;
  std::string output_path;
};

std::vector<std::string> build_env(const std::string &home, const std::string &tmpdir) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("HOME=", 0) == 0 || entry.rfind("CFFIXED_USER_HOME=", 0) == 0 ||
        entry.rfind("TMPDIR=", 0) == 0) {
      continue;
    }
    env.push_back(entry);
  }
  env.push_back("HOME=" + home);
  env.push_back("CFFIXED_USER_HOME=" + home);
  env.push_back("TMPDIR=" + tmpdir);
  return env;
}

Child spawn_child(const std::string &exe, const std::vector<std::string> &args,
                  const std::vector<std::string> &env) {
  Child child;
  child.output_path = make_temp_path();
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
  const int status = wait_for_exit(child.pid, 15000);
  child.pid = -1;
  return status;
}

bool exited_with(int status, int code) { return WIFEXITED(status) && WEXITSTATUS(status) == code; }
bool exited_ok(int status) { return exited_with(status, 0); }

std::string status_summary(int status) {
  if (status < 0) return "no child status";
  if (WIFEXITED(status)) return "exit code " + std::to_string(WEXITSTATUS(status));
  if (WIFSIGNALED(status)) return std::string("terminated by signal ") + std::to_string(WTERMSIG(status));
  return "unknown wait status";
}

struct Capture {
  int status = -1;
  std::string output;
};

Capture run_capture(const std::string &exe, const std::vector<std::string> &args, int timeout_ms = 15000,
                    const std::string &evidence_name = "") {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) env.push_back(*item);
  Child child = spawn_child(exe, args, env);
  const int status = wait_for_exit(child.pid, timeout_ms);
  child.pid = -1;
  Capture capture{status, read_file(child.output_path)};
  save_evidence_text(evidence_name, capture.output);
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
  std::string headers;
  std::string body;
};

HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body,
                        const std::vector<std::pair<std::string, std::string>> &headers = {}) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{30, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    result.connected = true;
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    for (const auto &[name, value] : headers) request += name + ": " + value + "\r\n";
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
      const std::string status_line = raw.substr(0, raw.find("\r\n"));
      const std::size_t first_crlf = raw.find("\r\n");
      const std::size_t space = status_line.find(' ');
      if (status_line.rfind("HTTP/1.", 0) == 0 && space != std::string::npos) {
        result.status = std::atoi(status_line.c_str() + space + 1);
      }
      if (first_crlf != std::string::npos && header_end >= first_crlf + 2) {
        result.headers = raw.substr(first_crlf + 2, header_end - first_crlf - 2);
      }
      result.body = raw.substr(header_end + 4);
    }
  }
  ::close(fd);
  return result;
}

std::string response_header_value(const HttpResult &result, const std::string &name) {
  std::size_t start = 0;
  while (start < result.headers.size()) {
    const std::size_t end = result.headers.find("\r\n", start);
    const std::string line = result.headers.substr(start, end == std::string::npos ? std::string::npos : end - start);
    const std::size_t colon = line.find(':');
    if (colon != std::string::npos) {
      if (ascii_iequals(trim_ows(line.substr(0, colon)), name)) return trim_ows(line.substr(colon + 1));
    }
    if (end == std::string::npos) break;
    start = end + 2;
  }
  return "";
}

std::string summarize_http(const HttpResult &result) {
  if (!result.connected) return "connection failed";
  std::string summary = "HTTP " + std::to_string(result.status);
  const std::string www = response_header_value(result, "WWW-Authenticate");
  if (!www.empty()) summary += "; WWW-Authenticate: " + www;
  const std::string type = response_header_value(result, "Content-Type");
  if (!type.empty()) summary += "; Content-Type: " + type;
  if (!result.body.empty()) {
    if (result.body.size() <= 200) {
      summary += "; body=" + result.body;
    } else {
      summary += "; body_bytes=" + std::to_string(result.body.size());
    }
  }
  return summary;
}

bool is_unauthorized(const HttpResult &result) {
  if (!result.connected || result.status != 401) return false;
  if (!ascii_iequals(response_header_value(result, "WWW-Authenticate"), "Bearer")) return false;
  if (!has(response_header_value(result, "Content-Type"), "application/json")) return false;
  std::string error;
  const auto parsed = ghostane::json::parse(result.body, &error);
  if (!parsed || parsed->type != ghostane::json::Value::Type::Object) return false;
  const auto *value = parsed->find("error");
  return value != nullptr && value->type == ghostane::json::Value::Type::String && !value->string.empty();
}

bool parse_embedding(const HttpResult &result, std::vector<double> *embedding, std::string *error) {
  std::string parse_error;
  const auto root = ghostane::json::parse(result.body, &parse_error);
  if (!root.has_value() || root->type != ghostane::json::Value::Type::Object) {
    *error = "response JSON parse failed: " + parse_error;
    return false;
  }
  const auto *data = root->find("data");
  if (data == nullptr || data->type != ghostane::json::Value::Type::Array || data->array.size() != 1) {
    *error = "data must be an array with exactly one embedding";
    return false;
  }
  const auto &item = data->array[0];
  if (item.type != ghostane::json::Value::Type::Object) {
    *error = "data[0] is not an object";
    return false;
  }
  const auto *values = item.find("embedding");
  if (values == nullptr || values->type != ghostane::json::Value::Type::Array) {
    *error = "data[0].embedding is not an array";
    return false;
  }
  embedding->clear();
  for (const auto &value : values->array) {
    if (value.type != ghostane::json::Value::Type::Number || !std::isfinite(value.number)) {
      *error = "embedding contains a non-number or non-finite value";
      return false;
    }
    embedding->push_back(value.number);
  }
  if (embedding->empty()) {
    *error = "embedding is empty";
    return false;
  }
  return true;
}

double l2_norm(const std::vector<double> &v) {
  double sum = 0.0;
  for (const double x : v) sum += x * x;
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

struct ReferenceCase {
  std::string id;
  std::string input;
  std::vector<double> embedding;
};

struct Reference {
  std::vector<ReferenceCase> cases;
  std::string model_id;
  std::string revision;
  double cosine_min = 0.999;
};

bool load_reference(const std::string &reference_dir, Reference *out) {
  const std::string path = reference_dir + "/cases.json";
  std::string error;
  const auto root = ghostane::json::parse(read_file(path), &error);
  if (!root.has_value()) {
    std::printf("FAIL %s does not parse: %s\n", path.c_str(), error.c_str());
    return false;
  }
  const auto *model = root->find("model");
  const auto *ref = root->find("reference");
  const auto *cases = root->find("cases");
  if (model == nullptr || ref == nullptr || cases == nullptr ||
      cases->type != ghostane::json::Value::Type::Array) {
    return false;
  }
  out->model_id = model->find("id") ? model->find("id")->string : "";
  out->revision = model->find("revision") ? model->find("revision")->string : "";
  if (const auto *threshold = ref->find("cosine_min")) out->cosine_min = threshold->number;
  for (const auto &item : cases->array) {
    if (item.type != ghostane::json::Value::Type::Object) return false;
    ReferenceCase c;
    const auto *id = item.find("id");
    const auto *input = item.find("input");
    const auto *embedding = item.find("embedding");
    if (id == nullptr || input == nullptr || embedding == nullptr ||
        embedding->type != ghostane::json::Value::Type::Array) {
      return false;
    }
    c.id = id->string;
    c.input = input->string;
    for (const auto &value : embedding->array) {
      if (value.type != ghostane::json::Value::Type::Number || !std::isfinite(value.number)) return false;
      c.embedding.push_back(value.number);
    }
    out->cases.push_back(std::move(c));
  }
  return !out->cases.empty();
}

const ReferenceCase *find_reference_case(const Reference &reference, const std::string &id) {
  for (const auto &c : reference.cases) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

std::string default_cache_dir() {
  if (const char *dir = std::getenv("GHOSTANE_TEST_CACHE_DIR")) {
    if (*dir != '\0') return dir;
  }
  return make_temp_dir("ghostane-t10-cache");
}

struct Service {
  Child child;
  std::uint16_t port = 0;
  std::string model_dir;
  std::string cache_dir;
  std::string output;
};

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir,
                      const std::vector<std::string> &extra_args) {
  Service service;
  service.model_dir = model_dir;
  service.cache_dir = cache_dir;
  service.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(service.port),
                                   "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir));
  return service;
}

bool wait_ready(Service &service, int timeout_ms) {
  bool connected = false;
  while (!connected && timeout_ms > 0) {
    if (try_connect(service.port, 100)) {
      connected = true;
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(10 * 1000);
    timeout_ms -= 10;
  }
  if (!connected) return false;
  while (timeout_ms > 0) {
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    if (health.status == 200 && has(health.body, "ok")) return true;
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(20 * 1000);
    timeout_ms -= 20;
  }
  return false;
}

struct CleanupResult {
  int status = -1;
  bool clean = false;
  std::string log;
};

CleanupResult cleanup_service(Service &service, const std::string &evidence_log_name) {
  const int status = stop_child(service.child);
  const std::string log = read_file(service.child.output_path);
  service.output = log;
  save_evidence_text(evidence_log_name, log);
  ::unlink(service.child.output_path.c_str());
  return CleanupResult{status, exited_ok(status), log};
}

const char *const kEmbedBody = R"({"input":"hello world","encoding_format":"float"})";

void record_http_case(const std::string &name, const std::string &input, const std::string &expected,
                      const HttpResult &result, bool passed) {
  check_case(name, input, expected, summarize_http(result), passed);
}

void record_unauthorized(const std::string &name, const std::string &input, const HttpResult &result,
                         const std::vector<std::string> &forbidden_secrets) {
  bool no_secret = true;
  for (const auto &secret : forbidden_secrets) {
    if (!secret.empty() && (has(result.body, secret) || has(result.headers, secret))) no_secret = false;
  }
  const bool passed = is_unauthorized(result) && no_secret;
  std::string expected = "HTTP 401; WWW-Authenticate: Bearer; Content-Type: application/json; JSON error object; no key echo";
  check_case(name, input, expected, summarize_http(result) + "; key_echo=false:" + (no_secret ? "yes" : "no"), passed);
}

void record_embedding_shape(const std::string &name, const std::string &input, const HttpResult &result,
                            const std::vector<double> &embedding, bool parse_ok, const std::string &parse_error) {
  bool finite_ok = parse_ok && !embedding.empty();
  for (const double value : embedding) {
    if (!std::isfinite(value)) finite_ok = false;
  }
  const std::string actual = parse_ok ? ("HTTP " + std::to_string(result.status) + "; dimensions=" +
                                         std::to_string(embedding.size()) + "; finite=" + (finite_ok ? "true" : "false"))
                                      : ("parse failed: " + parse_error);
  check_case(name, input, "HTTP 200; JSON data[0].embedding has 768 finite float values",
             actual, result.status == 200 && parse_ok && embedding.size() == 768 && finite_ok);
}

void record_embedding_norm(const std::string &name, const std::string &input,
                           const std::vector<double> &embedding) {
  const double norm = l2_norm(embedding);
  check_case(name, input, "L2 norm within 0.01 of 1.0 (normalized embedding)",
             "L2 norm=" + format_float(norm, 9), !embedding.empty() && std::fabs(norm - 1.0) < 0.01);
}

void record_embedding_cosine(const std::string &name, const std::string &input,
                             const std::vector<double> &embedding, const ReferenceCase *reference,
                             double threshold) {
  const double value = reference == nullptr ? -2.0 : cosine(embedding, reference->embedding);
  check_case(name, input,
             "cosine against official google/embeddinggemma-2 reference >= " + format_float(threshold, 6),
             reference == nullptr ? "reference case missing" : "cosine=" + format_float(value, 9),
             reference != nullptr && value >= threshold);
}

void record_embedding_baseline(const std::string &name, const std::string &input, const HttpResult &result,
                               const std::string &baseline_body) {
  const bool identical = !baseline_body.empty() && result.body == baseline_body;
  check_case(name, input, "HTTP 200 response body is byte-identical to unauthenticated baseline",
             identical ? "byte_identical=true" : "byte_identical=false", identical);
}

void write_report(const std::string &exe, const std::string &model_dir, const std::string &reference_dir,
                  const Reference &reference, const std::string &cache_dir, const std::string &test_home) {
  if (g_evidence_dir.empty()) return;
  std::time_t now = std::time(nullptr);
  std::tm utc {};
  ::gmtime_r(&now, &utc);
  char generated_at[32] = "unknown";
  std::strftime(generated_at, sizeof(generated_at), "%Y-%m-%dT%H:%M:%SZ", &utc);
  std::ofstream out(g_evidence_dir + "/t10-service-auth.json", std::ios::binary);
  out << "{\n";
  out << "  \"schema\": \"t10-service-auth.blackbox.v1\",\n";
  out << "  \"task\": \"GhostAneEmbed #12 [T10] service authentication\",\n";
  out << "  \"generated_by\": \"http_auth_blackbox_tests\",\n";
  out << "  \"generated_at\": " << ghostane::json::quote(generated_at) << ",\n";
  out << "  \"test_keys\": \"synthetic fixtures only; plaintext keys redacted from this report, stdout, logs and diagnostics\",\n";
  out << "  \"binary\": " << ghostane::json::quote(exe) << ",\n";
  out << "  \"model_dir\": " << ghostane::json::quote(model_dir) << ",\n";
  out << "  \"cache_dir\": " << ghostane::json::quote(cache_dir) << ",\n";
  out << "  \"test_home\": " << ghostane::json::quote(test_home) << ",\n";
  out << "  \"reference_dir\": " << ghostane::json::quote(reference_dir) << ",\n";
  out << "  \"reference_model\": " << ghostane::json::quote(reference.model_id) << ",\n";
  out << "  \"reference_revision\": " << ghostane::json::quote(reference.revision) << ",\n";
  out << "  \"reference_cosine_min\": " << format_float(reference.cosine_min, 6) << ",\n";
  out << "  \"checks\": " << g_checks << ",\n";
  out << "  \"failures\": " << g_failures << ",\n";
  out << "  \"all_passed\": " << (g_failures == 0 ? "true" : "false") << ",\n";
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
  if (argc != 4) {
    std::fprintf(stderr, "usage: http_auth_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string reference_dir = argv[3];
  if (const char *dir = std::getenv("GHOSTANE_T10_EVIDENCE_DIR"); dir != nullptr && *dir != '\0') {
    g_evidence_dir = dir;
    std::error_code ec;
    std::filesystem::create_directories(g_evidence_dir, ec);
  }
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (model_dir.empty() || ::access(model_dir.c_str(), R_OK) != 0) {
    std::printf("SKIP  compatible EmbeddingGemma 2 Core ML package directory not provided or missing: '%s'\n",
                model_dir.c_str());
    std::printf("      pass -DGHOSTANE_GEMMA_COREML_DIR=<dir> or set GHOSTANE_GEMMA_COREML_DIR\n");
    return 77;
  }
  Reference reference;
  if (!load_reference(reference_dir, &reference)) {
    std::printf("FAIL cannot load reference vectors from %s\n", reference_dir.c_str());
    return 1;
  }

  // Synthetic fixture credentials (never real secrets). They are deliberately
  // absent from test stdout, evidence logs and error diagnostics.
  const std::string inline_key = "t10-inline-key-a1b2c3d4";
  const std::string file_primary = "t10-file-primary-key-9f3a2c";
  const std::string file_secondary = "t10-file-secondary-key-7b1d4e";
  const std::string wrong_key = "t10-wrong-key-0000000000";

  check_case("reference-pinned",
             "official reference dataset " + reference_dir + "/cases.json",
             "google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e; cosine_min >= 0.999",
             reference.model_id + " @ " + reference.revision + "; cosine_min=" +
                 format_float(reference.cosine_min, 6) + "; cases=" + std::to_string(reference.cases.size()),
             reference.model_id == "google/embeddinggemma-2" &&
                 reference.revision == "f9972ac22e696a105c482202646979e33e4b5a1e" && reference.cosine_min >= 0.999);
  const ReferenceCase *reference_short = find_reference_case(reference, "text-en-short");
  check_case("reference-case-present", "reference case id text-en-short (input hello world)",
             "case present with 768-d embedding",
             reference_short == nullptr ? "missing"
                                        : ("input=" + reference_short->input +
                                           "; embedding_dims=" + std::to_string(reference_short->embedding.size())),
             reference_short != nullptr && reference_short->input == "hello world" &&
                 reference_short->embedding.size() == 768);

  // CLI / --help / startup rejection behaviour (real process exit codes).
  {
    const Capture help = run_capture(exe, {"--help"}, 15000, "t10-service-auth.help.txt");
    const bool documents = exited_ok(help.status) && has(help.output, "--api-key <key>") &&
                           has(help.output, "--api-key-file <path>") &&
                           has(help.output, "Authorization: Bearer") &&
                           has(help.output, "WWW-Authenticate: Bearer") && has(help.output, "/health") &&
                           has(help.output, "public");
    check_case("cli-help-documents-auth", "ghost-ane-embed --help",
               "exit 0; help lists --api-key, --api-key-file, Authorization: Bearer, WWW-Authenticate: Bearer and public /health",
               status_summary(help.status) + "; documents_auth=" + (documents ? "true" : "false") +
                   "; output=" + one_line(help.output.substr(0, 220)),
               documents);
  }
  {
    const Capture capture = run_capture(exe, {"--api-key"}, 15000,
                                        "t10-service-auth.startup-inline-missing-value.log");
    const bool ok = exited_with(capture.status, 2) && has(capture.output, "--api-key") &&
                    has(capture.output, "value");
    check_case("startup-inline-key-missing-value", "ghost-ane-embed --api-key (no value)",
               "exit code 2; usage error names --api-key; no key echoed",
               status_summary(capture.status) + "; output=" + one_line(capture.output), ok);
  }
  {
    const Capture capture = run_capture(exe, {"--api-key", ""}, 15000,
                                        "t10-service-auth.startup-inline-empty-value.log");
    const bool ok = exited_with(capture.status, 2) && has(capture.output, "--api-key") &&
                    has(capture.output, "value");
    check_case("startup-inline-key-empty-value", "ghost-ane-embed --api-key ''",
               "exit code 2; usage error names --api-key; no key echoed",
               status_summary(capture.status) + "; output=" + one_line(capture.output), ok);
  }
  {
    const std::string invalid = "t10-bad secret-with-space";
    const Capture capture = run_capture(exe, {"--api-key", invalid}, 15000,
                                        "t10-service-auth.startup-inline-invalid-value.log");
    const bool no_echo = !has(capture.output, "t10-bad") && !has(capture.output, "secret-with-space");
    const bool ok = exited_with(capture.status, 2) && has(capture.output, "invalid value for '--api-key'") &&
                    no_echo;
    check_case("startup-inline-key-invalid-whitespace", "ghost-ane-embed --api-key '<synthetic key containing a space>'",
               "exit code 2; invalid value error; key material not echoed",
               status_summary(capture.status) + "; no_key_material=" + (no_echo ? "true" : "false") +
                   "; output=" + one_line(capture.output),
               ok);
  }
  {
    const Capture capture = run_capture(exe, {"--api-key-extra=t10-unknown-secret-value"}, 15000,
                                        "t10-service-auth.startup-unknown-api-option.log");
    const bool no_echo = !has(capture.output, "t10-unknown-secret-value");
    const bool ok = exited_with(capture.status, 2) && has(capture.output, "unknown option") && no_echo;
    check_case("startup-unknown-api-key-option-redacted",
               "ghost-ane-embed --api-key-extra=<synthetic secret>",
               "exit code 2; unknown option error; option value redacted from stderr",
               status_summary(capture.status) + "; no_key_material=" + (no_echo ? "true" : "false") +
                   "; output=" + one_line(capture.output),
               ok);
  }

  const std::string cache_dir = default_cache_dir();
  make_dirs(cache_dir);
  const ScopedTempDir fixtures("ghostane-t10-fixtures");
  auto startup_args = [&](const std::string &key_file) {
    return std::vector<std::string>{"-m", model_dir, "--cache-dir", cache_dir, "--api-key-file", key_file};
  };
  {
    const std::string missing = fixtures.path + "/missing-keys.txt";
    const Capture capture = run_capture(exe, startup_args(missing), 15000,
                                        "t10-service-auth.startup-missing-key-file.log");
    const bool ok = capture.status >= 0 && !exited_ok(capture.status) && WIFEXITED(capture.status) &&
                    has(capture.output, "cannot read API key file") && has(capture.output, missing) &&
                    !has(capture.output, "listening");
    check_case("startup-key-file-missing", "ghost-ane-embed ... --api-key-file " + missing,
               "non-zero exit (1); explicit cannot-read error naming the path; service never listens",
               status_summary(capture.status) + "; output=" + one_line(capture.output), ok);
  }
  {
    const std::string empty = fixtures.path + "/empty-keys.txt";
    write_text_file(empty, "");
    const Capture capture = run_capture(exe, startup_args(empty), 15000,
                                        "t10-service-auth.startup-empty-key-file.log");
    const bool ok = capture.status >= 0 && !exited_ok(capture.status) && WIFEXITED(capture.status) &&
                    has(capture.output, "no usable keys") && !has(capture.output, "listening");
    check_case("startup-key-file-empty", "ghost-ane-embed ... --api-key-file " + empty + " (0 bytes)",
               "non-zero exit (1); explicit empty key-file error; service never listens",
               status_summary(capture.status) + "; output=" + one_line(capture.output), ok);
  }
  {
    const std::string comments = fixtures.path + "/comments-only-keys.txt";
    write_text_file(comments, "# only comments\n\n   \n\t# indented comment\r\n");
    const Capture capture = run_capture(exe, startup_args(comments), 15000,
                                        "t10-service-auth.startup-comments-only-key-file.log");
    const bool ok = capture.status >= 0 && !exited_ok(capture.status) && WIFEXITED(capture.status) &&
                    has(capture.output, "no usable keys") && !has(capture.output, "listening");
    check_case("startup-key-file-comments-only", "ghost-ane-embed ... --api-key-file " + comments,
               "non-zero exit (1); file has no usable keys; service never listens",
               status_summary(capture.status) + "; output=" + one_line(capture.output), ok);
  }
  {
    const std::string invalid_file = fixtures.path + "/invalid-key-line.txt";
    write_text_file(invalid_file, "# T10 invalid fixture\nvalid-looking-key-t10-fixture\nbad key t10-never-print\n");
    const Capture capture = run_capture(exe, startup_args(invalid_file), 15000,
                                        "t10-service-auth.startup-invalid-key-line.log");
    const bool no_echo = !has(capture.output, "t10-never-print") && !has(capture.output, "valid-looking-key-t10-fixture") &&
                         !has(capture.output, "bad key");
    const bool ok = capture.status >= 0 && !exited_ok(capture.status) && WIFEXITED(capture.status) &&
                    has(capture.output, "line 3") && no_echo;
    check_case("startup-key-file-invalid-line", "ghost-ane-embed ... --api-key-file " + invalid_file +
                                                    " (line 3 contains a space inside synthetic key material)",
               "non-zero exit (1); error names line 3; no key material or other file keys echoed",
               status_summary(capture.status) + "; no_key_material=" + (no_echo ? "true" : "false") +
                   "; output=" + one_line(capture.output),
               ok);
  }

  // Isolated writable HOME/TMPDIR for real model services.
  const char *env_home = std::getenv("GHOSTANE_TEST_HOME");
  const bool own_home = env_home == nullptr || *env_home == '\0';
  const std::string test_home = own_home ? make_temp_dir("ghostane-t10-home") : std::string(env_home);
  const std::string test_tmp = test_home + "/tmp";
  make_dirs(test_home + "/Library/Caches");
  make_dirs(test_tmp);

  std::string baseline_body;
  std::vector<double> baseline_embedding;
  bool baseline_parse_ok = false;

  // 1. Authentication disabled: every endpoint behaves exactly as before.
  std::printf("\n[service: authentication disabled]\n");
  {
    Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {});
    const bool ready = wait_ready(service, 180000);
    check_case("disabled-service-ready", "ghost-ane-embed -m <gemma> --cache-dir <warm-cache> (no auth flags)",
               "service becomes ready (GET /health 200 ok)", ready ? "ready=true" : "ready=false", ready);
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    record_http_case("disabled-health-no-credentials", "GET /health with no Authorization header",
                     "HTTP 200 {\"status\":\"ok\"} (same as before T10)",
                     health, health.status == 200 && health.body == R"({"status":"ok"})");
    const HttpResult health_ignored =
        http_request(service.port, "GET", "/health", "", {{"Authorization", "Bearer " + wrong_key}});
    record_http_case("disabled-health-ignores-arbitrary-header",
                     "GET /health with arbitrary Authorization: Bearer <unconfigured-key>",
                     "HTTP 200 (auth disabled ignores credentials)",
                     health_ignored, health_ignored.status == 200 && health_ignored.body == R"({"status":"ok"})");
    const HttpResult embed = http_request(service.port, "POST", "/v1/embeddings", kEmbedBody);
    std::string error;
    baseline_parse_ok = embed.status == 200 && parse_embedding(embed, &baseline_embedding, &error);
    if (baseline_parse_ok) baseline_body = embed.body;
    record_http_case("disabled-embeddings-no-credentials", "POST /v1/embeddings body=" + std::string(kEmbedBody) +
                                                                " headers=none",
                     "HTTP 200 with JSON embedding (existing behavior preserved)",
                     embed, embed.status == 200 && baseline_parse_ok);
    record_embedding_shape("disabled-embeddings-shape", "POST /v1/embeddings (auth disabled)",
                           embed, baseline_embedding, baseline_parse_ok, error);
    record_embedding_norm("disabled-embeddings-l2", "POST /v1/embeddings (auth disabled)", baseline_embedding);
    record_embedding_cosine("disabled-embeddings-official-cosine", "POST /v1/embeddings input hello world (auth disabled)",
                            baseline_embedding, reference_short, reference.cosine_min);
    const HttpResult embed_ignored =
        http_request(service.port, "POST", "/v1/embeddings", kEmbedBody, {{"Authorization", "Bearer " + wrong_key}});
    record_http_case("disabled-embeddings-ignore-arbitrary-header",
                     "POST /v1/embeddings with arbitrary Authorization: Bearer <unconfigured-key>",
                     "HTTP 200 (auth disabled does not reject requests)",
                     embed_ignored, embed_ignored.status == 200 && embed_ignored.body == baseline_body && !baseline_body.empty());
    const HttpResult props = http_request(service.port, "GET", "/props", "");
    record_http_case("disabled-props-no-credentials", "GET /props with no Authorization header",
                     "HTTP 200 (existing behavior preserved)", props, props.status == 200 && has(props.body, "embeddinggemma-2"));
    const HttpResult models = http_request(service.port, "GET", "/v1/models", "");
    record_http_case("disabled-models-no-credentials", "GET /v1/models with no Authorization header",
                     "HTTP 200 (existing behavior preserved)", models, models.status == 200 && has(models.body, "embeddinggemma-2"));
    const HttpResult tokenize =
        http_request(service.port, "POST", "/tokenize", R"({"content":"hello world"})");
    record_http_case("disabled-tokenize-no-credentials", "POST /tokenize with no Authorization header",
                     "HTTP 200 with tokens (existing behavior preserved)", tokenize, tokenize.status == 200 && has(tokenize.body, "tokens"));
    const std::string live_log = read_file(service.child.output_path);
    check_case("disabled-log-no-auth-notice", "service stderr/stdout while running without auth flags",
               "log has no 'API key authentication enabled' notice",
               "contains_auth_notice=" + std::string(has(live_log, "HTTP API key authentication enabled") ? "true" : "false") +
                   "; log_bytes=" + std::to_string(live_log.size()),
               !has(live_log, "HTTP API key authentication enabled"));
    CleanupResult cleanup = cleanup_service(service, "t10-service-auth.service-disabled.log");
    check_case("disabled-service-clean-shutdown", "SIGTERM to service process after disabled-auth requests",
               "clean exit code 0", status_summary(cleanup.status), cleanup.clean && exited_ok(cleanup.status));
  }

  // 2. --api-key inline single key.
  const std::string inline_auth = "Authorization: Bearer <configured-inline-test-key>";
  std::printf("\n[service: --api-key]\n");
  {
    Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {"--api-key", inline_key});
    const bool ready = wait_ready(service, 180000);
    check_case("inline-service-ready", "ghost-ane-embed -m <gemma> ... --api-key <synthetic-inline-key>",
               "service becomes ready (public GET /health 200 ok while auth is enabled)",
               ready ? "ready=true" : "ready=false", ready);
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    record_http_case("inline-public-health-no-credentials", "GET /health with no Authorization header (auth enabled)",
                     "HTTP 200 {\"status\":\"ok\"} (llama-server compatible public probe)",
                     health, health.status == 200 && health.body == R"({"status":"ok"})");
    const HttpResult health_wrong =
        http_request(service.port, "GET", "/health", "", {{"Authorization", "Bearer " + wrong_key}});
    record_http_case("inline-public-health-wrong-credentials",
                     "GET /health with wrong Authorization: Bearer <wrong-key> (auth enabled)",
                     "HTTP 200 {\"status\":\"ok\"} (public probe ignores credentials)",
                     health_wrong, health_wrong.status == 200 && health_wrong.body == R"({"status":"ok"})");

    const HttpResult missing1 = http_request(service.port, "POST", "/v1/embeddings", kEmbedBody);
    record_unauthorized("inline-embeddings-missing-credentials",
                        "POST /v1/embeddings body=" + std::string(kEmbedBody) + " headers=none",
                        missing1, {inline_key, wrong_key});
    const HttpResult wrong =
        http_request(service.port, "POST", "/v1/embeddings", kEmbedBody, {{"Authorization", "Bearer " + wrong_key}});
    record_unauthorized("inline-embeddings-wrong-credentials",
                        "POST /v1/embeddings with Authorization: Bearer <wrong-test-key>",
                        wrong, {inline_key, wrong_key});
    const bool uniform_error = is_unauthorized(missing1) && is_unauthorized(wrong) && missing1.body == wrong.body;
    check_case("inline-401-uniform-error-body",
               "compare missing-credentials 401 body vs wrong-credentials 401 body",
               "both 401 responses carry the same JSON error body (no credential oracle)",
               is_unauthorized(missing1) ? summarize_http(missing1) : "first response was not 401",
               uniform_error);
    const HttpResult basic =
        http_request(service.port, "POST", "/v1/embeddings", kEmbedBody, {{"Authorization", "Basic d3Jvbmcta2V5"}});
    record_unauthorized("inline-embeddings-non-bearer-scheme",
                        "POST /v1/embeddings with Authorization: Basic <base64>", basic, {inline_key, wrong_key});
    const HttpResult empty_bearer =
        http_request(service.port, "POST", "/v1/embeddings", kEmbedBody, {{"Authorization", "Bearer "}});
    record_unauthorized("inline-embeddings-empty-bearer-token",
                        "POST /v1/embeddings with Authorization: Bearer <empty>", empty_bearer,
                        {inline_key, wrong_key});
    const HttpResult x_api_key =
        http_request(service.port, "POST", "/v1/embeddings", kEmbedBody, {{"x-api-key", inline_key}});
    record_unauthorized("inline-x-api-key-header-not-accepted",
                        "POST /v1/embeddings with x-api-key: <configured-inline-test-key> only",
                        x_api_key, {inline_key, wrong_key});

    const HttpResult props_missing = http_request(service.port, "GET", "/props", "");
    record_unauthorized("inline-props-missing-credentials", "GET /props headers=none", props_missing, {inline_key});
    const HttpResult models_missing = http_request(service.port, "GET", "/v1/models", "");
    record_unauthorized("inline-models-missing-credentials", "GET /v1/models headers=none", models_missing, {inline_key});
    const HttpResult tokenize_missing =
        http_request(service.port, "POST", "/tokenize", R"({"content":"hello world"})");
    record_unauthorized("inline-tokenize-missing-credentials", "POST /tokenize headers=none", tokenize_missing, {inline_key});
    const HttpResult detokenize_missing =
        http_request(service.port, "POST", "/detokenize", R"({"tokens":[2,3,4]})");
    record_unauthorized("inline-detokenize-missing-credentials", "POST /detokenize headers=none", detokenize_missing, {inline_key});
    const HttpResult unknown_missing = http_request(service.port, "GET", "/not-a-route", "");
    record_unauthorized("inline-unknown-route-missing-credentials", "GET /not-a-route headers=none", unknown_missing, {inline_key});
    const HttpResult post_health_missing = http_request(service.port, "POST", "/health", "{}");
    record_unauthorized("inline-post-health-missing-credentials",
                        "POST /health headers=none (only GET/HEAD /health is public)", post_health_missing, {inline_key});

    const HttpResult props_ok =
        http_request(service.port, "GET", "/props", "", {{"Authorization", "Bearer " + inline_key}});
    record_http_case("inline-props-valid-credentials", "GET /props with " + inline_auth,
                     "HTTP 200 with model metadata (Bearer grants access)", props_ok,
                     props_ok.status == 200 && has(props_ok.body, "embeddinggemma-2"));
    const HttpResult models_ok =
        http_request(service.port, "GET", "/v1/models", "", {{"Authorization", "Bearer " + inline_key}});
    record_http_case("inline-models-valid-credentials", "GET /v1/models with " + inline_auth,
                     "HTTP 200 with model list (Bearer grants access)", models_ok,
                     models_ok.status == 200 && has(models_ok.body, "embeddinggemma-2"));
    const HttpResult tokenize_ok =
        http_request(service.port, "POST", "/tokenize", R"({"content":"hello world"})",
                     {{"Authorization", "Bearer " + inline_key}});
    record_http_case("inline-tokenize-valid-credentials", "POST /tokenize with " + inline_auth,
                     "HTTP 200 with tokens (Bearer grants access)", tokenize_ok,
                     tokenize_ok.status == 200 && has(tokenize_ok.body, "tokens"));

    const HttpResult ok =
        http_request(service.port, "POST", "/v1/embeddings", kEmbedBody, {{"Authorization", "Bearer " + inline_key}});
    std::string error;
    std::vector<double> embedding;
    const bool inline_parse_ok = ok.status == 200 && parse_embedding(ok, &embedding, &error);
    record_http_case("inline-embeddings-valid-credentials", "POST /v1/embeddings body=" + std::string(kEmbedBody) +
                                                                 " with " + inline_auth,
                     "HTTP 200 after 401 rejections (correct credentials restore access)",
                     ok, ok.status == 200 && inline_parse_ok);
    if (baseline_body.empty() && inline_parse_ok) baseline_body = ok.body;
    record_embedding_shape("inline-embeddings-shape", "POST /v1/embeddings with " + inline_auth,
                           ok, embedding, inline_parse_ok, error);
    record_embedding_norm("inline-embeddings-l2", "POST /v1/embeddings with " + inline_auth, embedding);
    record_embedding_cosine("inline-embeddings-official-cosine", "POST /v1/embeddings input hello world with " + inline_auth,
                            embedding, reference_short, reference.cosine_min);
    record_embedding_baseline("inline-embeddings-matches-unauth-baseline",
                              "compare authenticated response with auth-disabled baseline for same input",
                              ok, baseline_body);
    const bool key_echo = has(ok.body, inline_key) || has(ok.headers, inline_key);
    check_case("inline-valid-response-no-key-echo", "search authenticated 200 response headers/body for the configured key",
               "configured key is never echoed in the response",
               std::string("key_echo=") + (key_echo ? "true" : "false"), !key_echo);

    const std::string live_log = read_file(service.child.output_path);
    const bool log_no_secret = !has(live_log, inline_key) && !has(live_log, wrong_key);
    check_case("inline-service-log-no-plaintext-key",
               "service stdout/stderr after startup and authenticated + rejected requests",
               "log contains auth-enabled notice; no plaintext configured or supplied key",
               "contains_auth_notice=" + std::string(has(live_log, "HTTP API key authentication enabled") ? "true" : "false") +
                   "; contains_inline_key=" + std::string(has(live_log, inline_key) ? "true" : "false") +
                   "; log_bytes=" + std::to_string(live_log.size()),
               has(live_log, "HTTP API key authentication enabled") && log_no_secret);
    CleanupResult cleanup = cleanup_service(service, "t10-service-auth.service-api-key.log");
    check_case("inline-service-clean-shutdown", "SIGTERM to --api-key service after requests",
               "clean exit code 0", status_summary(cleanup.status), cleanup.clean && exited_ok(cleanup.status));
    check_case("inline-shutdown-log-no-plaintext-key", "complete --api-key service log after shutdown",
               "no plaintext key anywhere in log",
               "contains_inline_key=" + std::string(has(cleanup.log, inline_key) ? "true" : "false") +
                   "; contains_wrong_key=" + std::string(has(cleanup.log, wrong_key) ? "true" : "false"),
               !has(cleanup.log, inline_key) && !has(cleanup.log, wrong_key));
  }

  // 3. --api-key-file with comments, blank lines, CRLF and surrounding whitespace.
  std::printf("\n[service: --api-key-file]\n");
  {
    const std::string key_file = fixtures.path + "/service-keys.txt";
    write_text_file(key_file, "# T10 synthetic key file (comments and blank lines are ignored)\n\n  " + file_primary +
                                  "  \r\n\n# second synthetic key\n" + file_secondary + "\n");
    Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {"--api-key-file", key_file});
    const bool ready = wait_ready(service, 180000);
    check_case("file-service-ready", "ghost-ane-embed -m <gemma> ... --api-key-file <file with 2 keys + comments>",
               "service becomes ready (public GET /health 200 ok while file-based auth is enabled)",
               ready ? "ready=true" : "ready=false", ready);
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    record_http_case("file-public-health-no-credentials", "GET /health with no Authorization header (file auth enabled)",
                     "HTTP 200 {\"status\":\"ok\"} (llama-server compatible public probe)",
                     health, health.status == 200 && health.body == R"({"status":"ok"})");
    const HttpResult missing = http_request(service.port, "POST", "/v1/embeddings", kEmbedBody);
    record_unauthorized("file-embeddings-missing-credentials",
                        "POST /v1/embeddings headers=none (file auth enabled)",
                        missing, {file_primary, file_secondary, wrong_key});
    const HttpResult wrong =
        http_request(service.port, "POST", "/v1/embeddings", kEmbedBody, {{"Authorization", "Bearer " + wrong_key}});
    record_unauthorized("file-embeddings-wrong-credentials",
                        "POST /v1/embeddings with Authorization: Bearer <wrong-test-key>",
                        wrong, {file_primary, file_secondary, wrong_key});
    const HttpResult props_missing = http_request(service.port, "GET", "/props", "");
    record_unauthorized("file-props-missing-credentials", "GET /props headers=none", props_missing,
                        {file_primary, file_secondary});
    const HttpResult primary =
        http_request(service.port, "POST", "/v1/embeddings", kEmbedBody,
                     {{"Authorization", "Bearer " + file_primary}});
    std::string error;
    std::vector<double> primary_embedding;
    const bool primary_parse_ok = primary.status == 200 && parse_embedding(primary, &primary_embedding, &error);
    record_http_case("file-embeddings-primary-valid-credentials",
                     "POST /v1/embeddings with Authorization: Bearer <file-primary-key> (after 401 rejections)",
                     "HTTP 200 (correct credentials restore access and encode)",
                     primary, primary.status == 200 && primary_parse_ok);
    record_embedding_shape("file-embeddings-primary-shape", "POST /v1/embeddings with <file-primary-key>",
                           primary, primary_embedding, primary_parse_ok, error);
    record_embedding_norm("file-embeddings-primary-l2", "POST /v1/embeddings with <file-primary-key>",
                          primary_embedding);
    record_embedding_cosine("file-embeddings-primary-official-cosine",
                            "POST /v1/embeddings input hello world with <file-primary-key>",
                            primary_embedding, reference_short, reference.cosine_min);
    record_embedding_baseline("file-embeddings-primary-matches-unauth-baseline",
                              "compare file-primary authenticated response with auth-disabled baseline",
                              primary, baseline_body);
    const HttpResult secondary =
        http_request(service.port, "POST", "/v1/embeddings", kEmbedBody,
                     {{"Authorization", "Bearer " + file_secondary}});
    std::vector<double> secondary_embedding;
    const bool secondary_parse_ok = secondary.status == 200 && parse_embedding(secondary, &secondary_embedding, &error);
    record_http_case("file-embeddings-secondary-valid-credentials",
                     "POST /v1/embeddings with Authorization: Bearer <file-secondary-key> (second line of key file)",
                     "HTTP 200 (every key line in the file is accepted)",
                     secondary, secondary.status == 200 && secondary_parse_ok);
    record_embedding_baseline("file-embeddings-secondary-matches-unauth-baseline",
                              "compare file-secondary authenticated response with auth-disabled baseline",
                              secondary, baseline_body);
    const HttpResult props_ok =
        http_request(service.port, "GET", "/props", "", {{"Authorization", "Bearer " + file_primary}});
    record_http_case("file-props-valid-credentials", "GET /props with Authorization: Bearer <file-primary-key>",
                     "HTTP 200 with model metadata (file-loaded key grants access)", props_ok,
                     props_ok.status == 200 && has(props_ok.body, "embeddinggemma-2"));
    const bool no_file_key_echo = !has(primary.body, file_primary) && !has(primary.body, file_secondary) &&
                                  !has(secondary.body, file_primary) && !has(secondary.body, file_secondary) &&
                                  !has(props_ok.body, file_primary);
    check_case("file-valid-responses-no-key-echo",
               "search all file-auth 200 response bodies for either configured key",
               "no configured key is echoed in responses",
               std::string("key_echo=") + (no_file_key_echo ? "false" : "true"), no_file_key_echo);
    const std::string live_log = read_file(service.child.output_path);
    const bool log_clean = !has(live_log, file_primary) && !has(live_log, file_secondary) && !has(live_log, wrong_key);
    check_case("file-service-log-no-plaintext-key",
               "service stdout/stderr after startup and primary/secondary/rejected requests",
               "log contains auth-enabled notice with 2 keys; no plaintext key material",
               "contains_auth_notice=" + std::string(has(live_log, "HTTP API key authentication enabled") ? "true" : "false") +
                   "; contains_2_keys_notice=" + std::string(has(live_log, "2 keys") ? "true" : "false") +
                   "; contains_file_primary=" + std::string(has(live_log, file_primary) ? "true" : "false") +
                   "; contains_file_secondary=" + std::string(has(live_log, file_secondary) ? "true" : "false") +
                   "; log_bytes=" + std::to_string(live_log.size()),
               has(live_log, "HTTP API key authentication enabled") && has(live_log, "2 keys") && log_clean);
    CleanupResult cleanup = cleanup_service(service, "t10-service-auth.service-api-key-file.log");
    check_case("file-service-clean-shutdown", "SIGTERM to --api-key-file service after requests",
               "clean exit code 0", status_summary(cleanup.status), cleanup.clean && exited_ok(cleanup.status));
    check_case("file-shutdown-log-no-plaintext-key", "complete --api-key-file service log after shutdown",
               "no plaintext primary/secondary key anywhere in log",
               "contains_file_primary=" + std::string(has(cleanup.log, file_primary) ? "true" : "false") +
                   "; contains_file_secondary=" + std::string(has(cleanup.log, file_secondary) ? "true" : "false"),
               !has(cleanup.log, file_primary) && !has(cleanup.log, file_secondary));
  }

  write_report(exe, model_dir, reference_dir, reference, cache_dir, test_home);

  if (own_home) {
    std::error_code ec;
    std::filesystem::remove_all(test_home, ec);
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
