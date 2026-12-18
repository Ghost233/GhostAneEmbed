// Black-box acceptance tests for T09b read/write timeouts and recovery.
//
// Drives the real ghost-ane-embed process over its public CLI and HTTP
// interface with -to 1 against the read-only EmbeddingGemma 2 Core ML package
// and a warm compiled cache. Covers CLI validation, a baseline embedding,
// slow-read header/body/trickle clients, a slow writer that never reads a
// large /tokenize response, and immediate normal /v1/embeddings recovery
// after every timeout. An optional --evidence <json> flag records structured
// input/expected/actual evidence for the work item.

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
#include <ctime>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "json_dom.h"

extern char **environ;

namespace {

// Minimal explicit-construction wrapper so evidence code can call set() with
// ordinary C++ scalars while still serializing through ghostane::Json.
class J {
 public:
  J() = default;
  J(const J &) = default;
  J(J &&) = default;
  J &operator=(const J &) = default;
  J &operator=(J &&) = default;
  explicit J(ghostane::Json value) : value_(std::move(value)) {}
  J(const std::string &value) : value_(ghostane::Json(value)) {}
  J(const char *value) : value_(ghostane::Json(value)) {}
  static J object() { return J(ghostane::Json::object()); }
  static J array() { return J(ghostane::Json::array()); }
  void set(const std::string &key, J value) { value_.set(key, std::move(value.value_)); }
  void set(const std::string &key, int value) { value_.set(key, ghostane::Json(value)); }
  void set(const std::string &key, long long value) { value_.set(key, ghostane::Json(value)); }
  void set(const std::string &key, double value) { value_.set(key, ghostane::Json(value)); }
  void set(const std::string &key, bool value) { value_.set(key, ghostane::Json(value)); }
  void set(const std::string &key, const std::string &value) { value_.set(key, ghostane::Json(value)); }
  void set(const std::string &key, const char *value) { value_.set(key, ghostane::Json(value)); }
  void push(J value) { value_.push(std::move(value.value_)); }
  std::string dump(int indent = 2) const { return value_.dump(indent); }

 private:
  ghostane::Json value_;
};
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

using Clock = std::chrono::steady_clock;

long long elapsed_ms(Clock::time_point since) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count();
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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t09b-test-XXXXXX";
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

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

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

struct Child {
  pid_t pid = -1;
  std::string output_path;
};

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
    ::usleep(20 * 1000);
    waited += 20;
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

int exit_code(int status) { return WIFEXITED(status) ? WEXITSTATUS(status) : -1; }

struct Capture {
  int status = -1;
  std::string output;
};

Capture run_capture(const std::string &exe, const std::vector<std::string> &args, int timeout_ms = 15000) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) env.push_back(*item);
  Child child = spawn_child(exe, args, env);
  const int status = wait_for_exit(child.pid, timeout_ms);
  child.pid = -1;
  Capture capture{status, read_file(child.output_path)};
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

int raw_connect(std::uint16_t port, bool small_receive_buffer, int receive_timeout_seconds) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  const int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
  if (small_receive_buffer) {
    const int size = 1024;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &size, sizeof(size));
  }
  timeval timeout{receive_timeout_seconds, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  timeval send_timeout{15, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send_timeout, sizeof(send_timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

bool send_text(int fd, const std::string &data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
    if (n > 0) {
      sent += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

struct HttpResult {
  bool connected = false;
  int status = 0;
  std::string body;
  std::string raw;
  long long elapsed_ms = 0;
};

HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body, int receive_timeout_seconds = 15) {
  HttpResult result;
  const auto started = Clock::now();
  const int fd = raw_connect(port, false, receive_timeout_seconds);
  if (fd < 0) return result;
  result.connected = true;
  std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (method == "POST") {
    request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  }
  request += "\r\n";
  request += body;
  send_text(fd, request);
  char buffer[16384];
  for (;;) {
    const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
    if (n > 0) {
      result.raw.append(buffer, static_cast<std::size_t>(n));
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    break;
  }
  result.elapsed_ms = elapsed_ms(started);
  ::close(fd);
  const std::size_t header_end = result.raw.find("\r\n\r\n");
  if (header_end != std::string::npos) {
    const std::string header = result.raw.substr(0, header_end);
    const std::size_t space = header.find(' ');
    if (header.rfind("HTTP/1.", 0) == 0 && space != std::string::npos) {
      result.status = std::atoi(header.c_str() + space + 1);
    }
    result.body = result.raw.substr(header_end + 4);
  }
  return result;
}

struct CloseObservation {
  bool closed = false;
  bool received_data = false;
  long long elapsed_ms = 0;
  long long bytes_received = 0;
};

CloseObservation wait_for_server_close(int fd, Clock::time_point started, int max_ms = 6000) {
  CloseObservation observation;
  char buffer[4096];
  for (;;) {
    const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
    if (n > 0) {
      observation.received_data = true;
      observation.bytes_received += n;
      continue;
    }
    if (n == 0) {
      observation.closed = true;
      observation.elapsed_ms = elapsed_ms(started);
      return observation;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      observation.elapsed_ms = elapsed_ms(started);
      if (observation.elapsed_ms > max_ms) return observation;
      continue;
    }
    observation.closed = true;
    observation.elapsed_ms = elapsed_ms(started);
    return observation;
  }
}

std::string line_containing(const std::string &log, const std::string &needle) {
  const std::size_t pos = log.find(needle);
  if (pos == std::string::npos) return "";
  const std::size_t begin = log.rfind('\n', pos);
  const std::size_t start = begin == std::string::npos ? 0 : begin + 1;
  const std::size_t end = log.find('\n', pos);
  return log.substr(start, end == std::string::npos ? std::string::npos : end - start);
}

std::string wait_log_line(const std::string &path, const std::string &needle, int timeout_ms,
                          long long *waited = nullptr) {
  const auto started = Clock::now();
  while (elapsed_ms(started) <= timeout_ms) {
    const std::string line = line_containing(read_file(path), needle);
    if (!line.empty()) {
      if (waited != nullptr) *waited = elapsed_ms(started);
      return line;
    }
    ::usleep(10 * 1000);
  }
  if (waited != nullptr) *waited = elapsed_ms(started);
  return "";
}

long long log_number(const std::string &line, const char *key) {
  const std::size_t pos = line.find(key);
  if (pos == std::string::npos) return -1;
  return std::atoll(line.c_str() + pos + std::strlen(key));
}

std::vector<std::string> log_lines_matching(const std::string &log, const std::string &needle) {
  std::vector<std::string> lines;
  std::size_t start = 0;
  while (start < log.size()) {
    const std::size_t end = log.find('\n', start);
    const std::string line = log.substr(start, end == std::string::npos ? std::string::npos : end - start);
    if (line.find(needle) != std::string::npos) lines.push_back(line);
    if (end == std::string::npos) break;
    start = end + 1;
  }
  return lines;
}

struct EmbeddingCheck {
  bool ok = false;
  int status = 0;
  int dimension = 0;
  bool finite = false;
  double l2_norm = 0.0;
  long long elapsed_ms = 0;
  long long body_bytes = 0;
  std::string model;
  std::string error;
  long long prompt_tokens = -1;
  std::vector<double> values;
};

EmbeddingCheck inspect_embedding(const HttpResult &response) {
  EmbeddingCheck result;
  result.status = response.status;
  result.elapsed_ms = response.elapsed_ms;
  result.body_bytes = static_cast<long long>(response.body.size());
  if (response.status != 200) {
    result.error = "unexpected HTTP status " + std::to_string(response.status) + ": " +
                   response.body.substr(0, 160);
    return result;
  }
  std::string parse_error;
  const auto parsed = ghostane::json::parse(response.body, &parse_error);
  if (!parsed.has_value()) {
    result.error = "invalid JSON: " + parse_error;
    return result;
  }
  const auto *model = parsed->find("model");
  if (model != nullptr && model->type == ghostane::json::Value::Type::String) result.model = model->string;
  const auto *usage = parsed->find("usage");
  if (usage != nullptr) {
    const auto *prompt = usage->find("prompt_tokens");
    if (prompt != nullptr && prompt->number_is_integer) result.prompt_tokens = prompt->integer;
  }
  const auto *data = parsed->find("data");
  if (data == nullptr || data->type != ghostane::json::Value::Type::Array || data->array.size() != 1) {
    result.error = "data must contain exactly one embedding";
    return result;
  }
  const auto &entry = data->array[0];
  const auto *embedding = entry.find("embedding");
  if (embedding == nullptr || embedding->type != ghostane::json::Value::Type::Array) {
    result.error = "embedding array is missing";
    return result;
  }
  result.dimension = static_cast<int>(embedding->array.size());
  double sum_squares = 0.0;
  bool finite = !embedding->array.empty();
  for (const auto &item : embedding->array) {
    if (item.type != ghostane::json::Value::Type::Number || !std::isfinite(item.number)) {
      finite = false;
      break;
    }
    result.values.push_back(item.number);
    sum_squares += item.number * item.number;
  }
  result.finite = finite;
  result.l2_norm = std::sqrt(sum_squares);
  result.ok = finite && result.dimension == 768 && std::fabs(result.l2_norm - 1.0) <= 1e-4;
  if (!result.ok && result.error.empty()) {
    result.error = "finite/dimension/norm validation failed";
  }
  return result;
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

J embedding_actual(const EmbeddingCheck &c, const HttpResult &r, const char *text) {
  J actual = J::object();
  actual.set("http_status", c.status);
  actual.set("connected", r.connected);
  actual.set("dimension", c.dimension);
  actual.set("all_finite", c.finite);
  actual.set("l2_norm", c.l2_norm);
  actual.set("model", c.model);
  actual.set("prompt_tokens", static_cast<long long>(c.prompt_tokens));
  actual.set("body_bytes", c.body_bytes);
  actual.set("elapsed_ms", static_cast<long long>(r.elapsed_ms));
  actual.set("input_text", text);
  if (!c.error.empty()) actual.set("error", c.error);
  return actual;
}

J embedding_expected() {
  J expected = J::object();
  expected.set("http_status", 200);
  expected.set("dimension", 768);
  expected.set("all_finite", true);
  expected.set("l2_norm_abs_error_max", 0.0001);
  expected.set("model", "embeddinggemma-2");
  return expected;
}

J make_case(const std::string &id, const std::string &kind, J input,
                         J expected, J actual, bool passed) {
  J entry = J::object();
  entry.set("id", id);
  entry.set("kind", kind);
  entry.set("input", std::move(input));
  entry.set("expected", std::move(expected));
  entry.set("actual", std::move(actual));
  entry.set("verdict", passed ? "PASS" : "FAIL");
  return entry;
}

std::string utc_now() {
  const std::time_t now = std::time(nullptr);
  std::tm tm{};
  gmtime_r(&now, &tm);
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buffer;
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: http_timeout_blackbox_tests <ghost-ane-embed> [model-dir] [cache-dir] [--evidence <json>]\n");
    return 2;
  }
  const std::string exe = argv[1];
  std::string model_dir = argc >= 3 ? argv[2] : "";
  if (model_dir.empty()) {
    const char *env = std::getenv("GHOSTANE_GEMMA_COREML_DIR");
    if (env != nullptr) model_dir = env;
  }
  std::string cache_dir = argc >= 4 ? argv[3] : "";
  if (cache_dir.empty()) {
    const char *env = std::getenv("GHOSTANE_TIMEOUT_TEST_CACHE_DIR");
    if (env != nullptr) cache_dir = env;
  }
  std::string evidence_path;
  for (int i = 4; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--evidence" && i + 1 < argc) {
      evidence_path = argv[++i];
    } else {
      std::fprintf(stderr, "http_timeout_blackbox_tests: unknown argument '%s'\n", argument.c_str());
      return 2;
    }
  }
  if (model_dir.empty()) {
    std::printf("SKIP http_timeout_blackbox_tests: no Core ML model directory (set GHOSTANE_GEMMA_COREML_DIR)\n");
    return 77;
  }

  J report = J::object();
  report.set("format", "ghostane-t09b-rw-timeout-evidence/1");
  report.set("issue", "GhostAneEmbed#11 [T09b] read/write timeout and recovery");
  report.set("generated_at_utc", utc_now());
  report.set("binary", exe);
  report.set("model_dir", model_dir);
  report.set("cache_dir", cache_dir);
  J cli_records = J::array();

  std::printf("\n[CLI validation: -to/--timeout]\n");
  struct CliCase {
    const char *id;
    std::vector<std::string> args;
    int expected_exit;
    std::vector<const char *> needles;
  };
  const std::vector<CliCase> cli_cases = {
      {"help", {"--help"}, 0, {"-to, --timeout", "default: 600", "1-86400", "exit code 2"}},
      {"timeout-zero", {"-to", "0"}, 2, {"invalid value for '--timeout'", "1-86400"}},
      {"timeout-negative", {"--timeout", "-1"}, 2, {"invalid value for '--timeout'", "1-86400"}},
      {"timeout-text", {"--timeout", "abc"}, 2, {"invalid value for '--timeout'", "1-86400"}},
      {"timeout-fractional", {"-to", "1.5"}, 2, {"invalid value for '--timeout'", "1-86400"}},
      {"timeout-above-range", {"--timeout", "86401"}, 2, {"invalid value for '--timeout'", "1-86400"}},
      {"timeout-missing-value", {"--timeout"}, 2, {"requires a value"}},
      {"timeout-duplicate", {"-to", "1", "--timeout", "2"}, 2, {"cannot be given more than once"}},
  };
  for (const CliCase &c : cli_cases) {
    const Capture capture = run_capture(exe, c.args);
    bool pass = exit_code(capture.status) == c.expected_exit;
    for (const char *needle : c.needles) pass = pass && has(capture.output, needle);
    J input = J::object();
    J args = J::array();
    for (const std::string &arg : c.args) args.push(J(arg));
    input.set("arguments", std::move(args));
    J expected = J::object();
    expected.set("exit_code", c.expected_exit);
    J needles = J::array();
    for (const char *needle : c.needles) needles.push(J(needle));
    expected.set("output_contains", std::move(needles));
    J actual = J::object();
    actual.set("exit_code", exit_code(capture.status));
    actual.set("output_bytes", static_cast<long long>(capture.output.size()));
    if (c.expected_exit != 0) {
      actual.set("output_head", capture.output.substr(0, 300));
    }
    J record = make_case(c.id, "cli", std::move(input), std::move(expected), std::move(actual), pass);
    cli_records.push(std::move(record));
    check(pass, std::string("CLI ") + c.id + " exits " + std::to_string(c.expected_exit) +
                     " with expected diagnostics");
  }
  report.set("cli_checks", std::move(cli_records));

  const std::uint16_t port = reserve_free_port();
  const std::string home = make_temp_dir("ghostane-t09b-home");
  const std::string tmpdir = home + "/tmp";
  ::mkdir(tmpdir.c_str(), 0700);
  const std::vector<std::string> env = build_env(home, tmpdir);
  std::vector<std::string> service_args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                           std::to_string(port), "-to", "1"};
  if (!cache_dir.empty()) {
    service_args.push_back("--cache-dir");
    service_args.push_back(cache_dir);
  }
  J args_json = J::array();
  for (const std::string &arg : service_args) args_json.push(J(arg));
  report.set("service_arguments", std::move(args_json));
  report.set("timeout_seconds", 1);

  std::printf("\n[real service: start with -to 1 and wait for /health 200]\n");
  Child service = spawn_child(exe, service_args, env);
  const auto start_time = Clock::now();
  bool ready = false;
  int health_status = 0;
  bool saw_loading = false;
  while (elapsed_ms(start_time) < 240000) {
    const HttpResult health = http_request(port, "GET", "/health", "", 4);
    if (health.connected) {
      health_status = health.status;
      if (health.status == 503) saw_loading = true;
      if (health.status == 200) {
        ready = true;
        break;
      }
    }
    ::usleep(150 * 1000);
  }
  const long long ready_ms = elapsed_ms(start_time);
  check(ready, "real service becomes ready (/health 200) with -to 1");
  if (!ready) {
    std::printf("FAIL service did not become ready (last health=%d); log:\n%s\n", health_status,
                read_file(service.output_path).c_str());
    stop_child(service);
    return 1;
  }
  std::printf("     ready after %lld ms (saw loading 503: %d)\n", ready_ms, saw_loading ? 1 : 0);
  report.set("service_ready_ms", static_cast<long long>(ready_ms));
  report.set("saw_loading_503", saw_loading);

  const HttpResult props_response = http_request(port, "GET", "/props", "");
  bool props_ok = props_response.status == 200;
  std::string profile;
  std::string compute_units;
  std::string requested_quant;
  std::string model_name;
  if (props_ok) {
    try {
      const ghostane::Json props = ghostane::Json::parse(props_response.body);
      report.set("props", J(props));
      const ghostane::Json *p = props.find("profile");
      if (p != nullptr && p->is_string()) profile = p->as_string();
      const ghostane::Json *cu = props.find("compute_units");
      if (cu != nullptr && cu->is_string()) compute_units = cu->as_string();
      const ghostane::Json *rq = props.find("requested_quant");
      if (rq != nullptr && rq->is_string()) requested_quant = rq->as_string();
      const ghostane::Json *m = props.find("model");
      if (m != nullptr && m->is_string()) model_name = m->as_string();
    } catch (const ghostane::JsonError &error) {
      props_ok = false;
      std::printf("FAIL /props JSON: %s\n", error.what());
    }
  }
  check(props_ok && profile == "fp16" && compute_units == "cpuAndNeuralEngine" &&
            requested_quant == "original",
        "/props reports actual profile=fp16, compute_units=cpuAndNeuralEngine, requested_quant=original");
  std::printf("     props: model=%s profile=%s compute_units=%s requested_quant=%s\n", model_name.c_str(),
              profile.c_str(), compute_units.c_str(), requested_quant.c_str());

  J cases = J::array();
  const std::string probe_text = "t09b timeout recovery probe";
  const std::string probe_body =
      "{\"input\":\"" + probe_text + "\",\"encoding_format\":\"float\"}";

  std::printf("\n[baseline normal /v1/embeddings]\n");
  const HttpResult baseline_http = http_request(port, "POST", "/v1/embeddings", probe_body);
  const EmbeddingCheck baseline = inspect_embedding(baseline_http);
  check(baseline.ok && baseline.model == "embeddinggemma-2" && baseline.prompt_tokens > 0,
        "baseline POST /v1/embeddings returns 200 with a finite 768-d L2-normalized vector");
  std::printf("     baseline: status=%d dim=%d finite=%d l2=%.9f elapsed_ms=%lld bytes=%lld tokens=%lld\n",
              baseline.status, baseline.dimension, baseline.finite ? 1 : 0, baseline.l2_norm,
              baseline.elapsed_ms, baseline.body_bytes, baseline.prompt_tokens);
  {
    J input = J::object();
    input.set("method", "POST");
    input.set("path", "/v1/embeddings");
    input.set("body", probe_body);
    cases.push(make_case("baseline-normal-embedding", "positive", std::move(input), embedding_expected(),
                         embedding_actual(baseline, baseline_http, probe_text.c_str()), baseline.ok));
  }

  auto recovery_case = [&](const std::string &id, const std::string &after_case) {
    const HttpResult response = http_request(port, "POST", "/v1/embeddings", probe_body);
    const EmbeddingCheck c = inspect_embedding(response);
    const double similarity = cosine(c.values, baseline.values);
    const bool pass = c.ok && similarity >= 0.9999 && response.elapsed_ms < 2000;
    J input = J::object();
    input.set("method", "POST");
    input.set("path", "/v1/embeddings");
    input.set("body", probe_body);
    input.set("after_case", after_case);
    J expected = embedding_expected();
    expected.set("cosine_vs_baseline_min", 0.9999);
    expected.set("response_elapsed_ms_max", 2000);
    J actual = embedding_actual(c, response, probe_text.c_str());
    actual.set("cosine_vs_baseline", similarity);
    check(pass, id + ": next normal /v1/embeddings returns 200 with valid vector (cosine=" +
                    std::to_string(similarity) + ", elapsed_ms=" + std::to_string(response.elapsed_ms) + ")");
    std::printf("     %s: status=%d dim=%d finite=%d l2=%.9f cosine=%.9f elapsed_ms=%lld\n", id.c_str(),
                c.status, c.dimension, c.finite ? 1 : 0, c.l2_norm, similarity, response.elapsed_ms);
    cases.push(make_case(id, "recovery", std::move(input), std::move(expected), std::move(actual), pass));
    return pass;
  };

  std::printf("\n[slow read: half header]\n");
  {
    const std::string partial =
        "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        "Content-Length: 64\r\n";
    const int fd = raw_connect(port, false, 5);
    check(fd >= 0, "slow-header client connected");
    const auto started = Clock::now();
    const bool sent = fd >= 0 && send_text(fd, partial);
    const CloseObservation observation = fd >= 0 ? wait_for_server_close(fd, started) : CloseObservation{};
    if (fd >= 0) ::close(fd);
    ::usleep(30 * 1000);
    const std::string log_line = wait_log_line(service.output_path, "phase=request_headers", 2000);
    const bool pass = sent && observation.closed && !observation.received_data &&
                      observation.elapsed_ms >= 700 && observation.elapsed_ms <= 2500 &&
                      has(log_line, "timeout_s=1") && log_number(log_line, "elapsed_ms=") >= 700;
    check(pass, "server closes a client that stops mid-header at the configured ~1s timeout");
    std::printf("     slow header: closed=%d elapsed_ms=%lld received_data=%d log=\"%s\"\n",
                observation.closed ? 1 : 0, observation.elapsed_ms, observation.received_data ? 1 : 0,
                log_line.c_str());
    J input = J::object();
    input.set("kind", "headers");
    input.set("bytes_sent", static_cast<long long>(partial.size()));
    input.set("detail", "complete request line and three headers without the terminating CRLF CRLF; then send nothing");
    J expected = J::object();
    expected.set("server_closes_connection", true);
    expected.set("elapsed_ms_min", 700);
    expected.set("elapsed_ms_max", 2500);
    expected.set("handler_response_bytes", 0);
    expected.set("server_log_phase", "request_headers");
    J actual = J::object();
    actual.set("peer_closed", observation.closed);
    actual.set("elapsed_ms", observation.elapsed_ms);
    actual.set("bytes_received", observation.bytes_received);
    actual.set("received_data", observation.received_data);
    actual.set("server_log_line", log_line);
    cases.push(make_case("slow-read-header", "timeout", std::move(input), std::move(expected),
                         std::move(actual), pass));
  }
  recovery_case("recover-after-slow-read-header", "slow-read-header");

  std::printf("\n[slow read: half body]\n");
  {
    const std::string partial =
        "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        "Content-Length: 128\r\n\r\n{\"input\":\"half";
    const int fd = raw_connect(port, false, 5);
    check(fd >= 0, "slow-body client connected");
    const auto started = Clock::now();
    const bool sent = fd >= 0 && send_text(fd, partial);
    const CloseObservation observation = fd >= 0 ? wait_for_server_close(fd, started) : CloseObservation{};
    if (fd >= 0) ::close(fd);
    ::usleep(30 * 1000);
    const std::string log_line = wait_log_line(service.output_path, "phase=request_body", 2000);
    const bool pass = sent && observation.closed && !observation.received_data &&
                      observation.elapsed_ms >= 700 && observation.elapsed_ms <= 2500 &&
                      has(log_line, "timeout_s=1") && log_number(log_line, "elapsed_ms=") >= 700;
    check(pass, "server closes a client that stops mid-body at the configured ~1s timeout");
    std::printf("     slow body: closed=%d elapsed_ms=%lld received_data=%d log=\"%s\"\n",
                observation.closed ? 1 : 0, observation.elapsed_ms, observation.received_data ? 1 : 0,
                log_line.c_str());
    J input = J::object();
    input.set("kind", "body");
    input.set("bytes_sent", static_cast<long long>(partial.size()));
    input.set("detail", "complete headers declaring Content-Length 128 and a 10-byte partial JSON body; then send nothing");
    J expected = J::object();
    expected.set("server_closes_connection", true);
    expected.set("elapsed_ms_min", 700);
    expected.set("elapsed_ms_max", 2500);
    expected.set("handler_response_bytes", 0);
    expected.set("server_log_phase", "request_body");
    J actual = J::object();
    actual.set("peer_closed", observation.closed);
    actual.set("elapsed_ms", observation.elapsed_ms);
    actual.set("bytes_received", observation.bytes_received);
    actual.set("received_data", observation.received_data);
    actual.set("server_log_line", log_line);
    cases.push(make_case("slow-read-body", "timeout", std::move(input), std::move(expected),
                         std::move(actual), pass));
  }
  recovery_case("recover-after-slow-read-body", "slow-read-body");

  std::printf("\n[slow read: bytes trickle in without an idle gap]\n");
  {
    const std::string prefix = "GET /health HTTP/1.1\r\nHost: x\r\nX-Pad: ";
    const int fd = raw_connect(port, false, 5);
    check(fd >= 0, "slow-trickle client connected");
    const auto started = Clock::now();
    bool closed = false;
    bool sent_prefix = false;
    long long bytes_sent = 0;
    if (fd >= 0) {
      ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
      sent_prefix = send_text(fd, prefix);
      bytes_sent = static_cast<long long>(prefix.size());
      for (int i = 0; i < 25 && !closed; ++i) {
        ::usleep(100 * 1000);
        char probe[256];
        const ssize_t n = ::recv(fd, probe, sizeof(probe), 0);
        if (n == 0) {
          closed = true;
          break;
        }
        if (n > 0) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
          closed = true;
          break;
        }
        const ssize_t sent = ::send(fd, "a", 1, 0);
        if (sent <= 0) {
          if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
          closed = true;
          break;
        }
        ++bytes_sent;
      }
      const long long elapsed = elapsed_ms(started);
      ::close(fd);
      const bool pass = sent_prefix && closed && elapsed >= 700 && elapsed <= 2500 &&
                        bytes_sent < static_cast<long long>(prefix.size()) + 15;
      check(pass, "trickling header is bounded by the absolute read deadline, not a per-recv idle timeout");
      std::printf("     slow trickle: closed=%d elapsed_ms=%lld bytes_sent=%lld\n", closed ? 1 : 0, elapsed,
                  bytes_sent);
      ::usleep(30 * 1000);
      const std::string log_line = wait_log_line(service.output_path, "phase=request_headers", 2000);
      J input = J::object();
      input.set("kind", "headers-trickle");
      input.set("prefix_bytes", static_cast<long long>(prefix.size()));
      input.set("trickle", "one additional byte found in the unfinished header every 100ms, never completing CRLF CRLF");
      J expected = J::object();
      expected.set("server_closes_connection", true);
      expected.set("elapsed_ms_min", 700);
      expected.set("elapsed_ms_max", 2500);
      expected.set("total_bytes_sent_max", static_cast<long long>(prefix.size()) + 15);
      J actual = J::object();
      actual.set("peer_closed", closed);
      actual.set("elapsed_ms", elapsed);
      actual.set("bytes_sent", bytes_sent);
      actual.set("server_log_line", log_line);
      cases.push(make_case("slow-read-trickle", "timeout", std::move(input), std::move(expected),
                           std::move(actual), pass));
    }
  }
  recovery_case("recover-after-slow-read-trickle", "slow-read-trickle");

  std::printf("\n[slow write: large /tokenize response is never read]\n");
  {
    std::string content;
    content.reserve(400000);
    while (content.size() < 400000) content += "a ";
    content.resize(400000);
    const std::string body = "{\"content\":\"" + content + "\"}";
    const std::string request =
        "POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    const int fd = raw_connect(port, true, 10);
    check(fd >= 0, "slow-writer client connected with SO_RCVBUF=1024 and does not read");
    const auto started = Clock::now();
    const bool sent = fd >= 0 && send_text(fd, request);
    long long log_wait_ms = -1;
    const std::string log_line =
        fd >= 0 ? wait_log_line(service.output_path, "phase=response_write", 30000, &log_wait_ms) : "";
    const long long total_to_log_ms = elapsed_ms(started);
    const long long write_elapsed_ms = log_number(log_line, "elapsed_ms=");
    const long long bytes_sent = log_number(log_line, "bytes_sent=");
    const long long bytes_total = log_number(log_line, "bytes_total=");
    const long long timeout_s = log_number(log_line, "timeout_s=");
    // The response write has already been aborted and logged; drain what the
    // kernel buffered for this non-reading client and observe the close.
    CloseObservation drain;
    std::string partial_response;
    if (fd >= 0) {
      timeval drain_timeout{2, 0};
      ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &drain_timeout, sizeof(drain_timeout));
      char buffer[16384];
      for (;;) {
        const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
        if (n > 0) {
          drain.bytes_received += n;
          partial_response.append(buffer, static_cast<std::size_t>(n));
          continue;
        }
        if (n == 0) {
          drain.closed = true;
          break;
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        drain.closed = true;
        break;
      }
      ::close(fd);
    }
    long long content_length = -1;
    const std::size_t cl_pos = partial_response.find("Content-Length: ");
    if (cl_pos != std::string::npos) content_length = std::atoll(partial_response.c_str() + cl_pos + 16);
    const bool pass = sent && !log_line.empty() && timeout_s == 1 && write_elapsed_ms >= 700 &&
                      write_elapsed_ms <= 2500 && bytes_sent > 0 && bytes_total > bytes_sent &&
                      bytes_total >= 500000 && drain.closed && drain.bytes_received > 0 &&
                      drain.bytes_received < bytes_total &&
                      (content_length < 0 || drain.bytes_received < content_length);
    check(pass, "server aborts the blocked large response write at the configured ~1s timeout");
    std::printf("     slow write: log_wait_ms=%lld total_to_log_ms=%lld write_elapsed_ms=%lld timeout_s=%lld "
                "bytes_sent=%lld bytes_total=%lld client_received=%lld client_closed=%d content_length=%lld\n",
                log_wait_ms, total_to_log_ms, write_elapsed_ms, timeout_s, bytes_sent, bytes_total,
                drain.bytes_received, drain.closed ? 1 : 0, content_length);
    std::printf("     slow write log=%s\n", log_line.c_str());
    J input = J::object();
    input.set("kind", "response-write");
    input.set("method", "POST");
    input.set("path", "/tokenize");
    input.set("request_body_bytes", static_cast<long long>(body.size()));
    input.set("detail", "400000-character content produces a multi-hundred-KiB JSON token array; client sets SO_RCVBUF=1024 and never reads");
    J expected = J::object();
    expected.set("server_aborts_write", true);
    expected.set("write_timeout_s", 1);
    expected.set("write_elapsed_ms_min", 700);
    expected.set("write_elapsed_ms_max", 2500);
    expected.set("server_log_phase", "response_write");
    expected.set("bytes_sent_less_than_bytes_total", true);
    expected.set("client_receives_only_truncated_prefix", true);
    J actual = J::object();
    actual.set("request_sent", sent);
    actual.set("log_wait_ms", log_wait_ms);
    actual.set("total_from_request_to_timeout_log_ms", total_to_log_ms);
    actual.set("write_elapsed_ms", write_elapsed_ms);
    actual.set("timeout_s", timeout_s);
    actual.set("bytes_sent", bytes_sent);
    actual.set("bytes_total", bytes_total);
    actual.set("client_received_bytes_before_close", static_cast<long long>(drain.bytes_received));
    actual.set("client_observed_close", drain.closed);
    actual.set("client_received_content_length_header", content_length);
    actual.set("server_log_line", log_line);
    cases.push(make_case("slow-write-large-response", "timeout", std::move(input), std::move(expected),
                         std::move(actual), pass));
  }
  recovery_case("recover-after-slow-write", "slow-write-large-response");

  const std::string final_log = read_file(service.output_path);
  J startup_lines = J::array();
  for (const char *needle : {"listening on", "coreml cache decision=", "embedding engine ready", "ane quant:"}) {
    for (const std::string &line : log_lines_matching(final_log, needle)) {
      startup_lines.push(J(line));
    }
  }
  J timeout_lines = J::array();
  for (const std::string &line : log_lines_matching(final_log, "http_server: connection timeout")) {
    timeout_lines.push(J(line));
  }
  report.set("startup_log_lines", std::move(startup_lines));
  report.set("timeout_log_lines", std::move(timeout_lines));
  report.set("service_log", final_log);
  report.set("cases", std::move(cases));

  const int status = stop_child(service);
  check(exited_ok(status), "service shuts down cleanly on SIGTERM after all timeouts");
  report.set("service_shutdown_exit_code", exited_ok(status) ? 0 : exit_code(status));
  ::unlink(service.output_path.c_str());

  auto finalize_report = [&] {
    report.set("checks_total", g_checks);
    report.set("checks_failed", g_failures);
    report.set("verdict", g_failures == 0 ? "PASS" : "FAIL");
    return report.dump(2) + "\n";
  };
  std::string serialized = finalize_report();
  if (!evidence_path.empty()) {
    {
      std::ofstream out(evidence_path, std::ios::binary | std::ios::trunc);
      out << serialized;
      const bool wrote = out.good();
      out.close();
      check(wrote, "evidence JSON written to " + evidence_path);
    }
    // The write check above is part of the final count, so serialize once more.
    serialized = finalize_report();
    std::ofstream out(evidence_path, std::ios::binary | std::ios::trunc);
    out << serialized;
    out.close();
  }
  std::printf("\nhttp_timeout_blackbox_tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
