// Black-box acceptance tests for T09a concurrency isolation (-np/--parallel).
//
// Drives the real ghost-ane-embed process over its public CLI and HTTP
// interface against a read-only EmbeddingGemma 2 Core ML package and a warm
// compiled cache. A serial baseline service (default -np 1) captures reference
// responses for text, MRL dimensions, local image+text, control endpoints and
// rejected requests. A parallel service (-np 2 --metrics -to 1) then receives
// the same requests concurrently and every response is compared with its
// serial baseline. Metrics scrapes during a saturated two-lane image burst
// verify real in-flight=2 / queue_depth=1 reporting, and slow readers verify
// timeouts plus immediate health replies. Optional --evidence <json> and
// --evidence-dir <dir> store structured input/expected/actual evidence.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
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
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <spawn.h>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "json.h"
#include "json_dom.h"

extern char **environ;

namespace {

using Clock = std::chrono::steady_clock;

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
std::vector<J> g_records;

long long elapsed_ms(Clock::time_point since) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count();
}
bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

bool check_record(const std::string &id, const std::string &kind, J input, J expected, J actual, bool pass) {
  ++g_checks;
  if (!pass) ++g_failures;
  std::printf("%s %s\n", pass ? "PASS" : "FAIL", id.c_str());
  std::fflush(stdout);
  J record = J::object();
  record.set("id", id);
  record.set("kind", kind);
  record.set("input", std::move(input));
  record.set("expected", std::move(expected));
  record.set("actual", std::move(actual));
  record.set("verdict", pass ? "PASS" : "FAIL");
  g_records.push_back(std::move(record));
  return pass;
}

void check_plain(bool condition, const std::string &what) {
  ++g_checks;
  if (!condition) ++g_failures;
  std::printf("%s %s\n", condition ? "PASS" : "FAIL", what.c_str());
  std::fflush(stdout);
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
}

void make_dirs(const std::string &path) {
  std::string current;
  for (std::size_t i = 0; i < path.size(); ++i) {
    current.push_back(path[i]);
    if (path[i] == '/' || i + 1 == path.size()) {
      if (!current.empty()) ::mkdir(current.c_str(), 0700);
    }
  }
}

std::string make_temp_dir(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  const std::string base = tmpdir != nullptr && *tmpdir != '\0' ? tmpdir : "/tmp";
  std::string pattern = base + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return std::string(created);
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

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }
int exit_code(int status) { return WIFEXITED(status) ? WEXITSTATUS(status) : -1; }

pid_t spawn_capture(const std::string &exe, const std::vector<std::string> &args,
                    const std::vector<std::string> &env, const std::string &output_path) {
  const int out_fd = ::open(output_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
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
  pid_t pid = -1;
  const int rc = posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  ::close(out_fd);
  if (rc != 0) {
    std::fprintf(stderr, "cannot spawn %s: %s\n", exe.c_str(), std::strerror(rc));
    std::exit(2);
  }
  return pid;
}

struct Capture {
  int status = -1;
  std::string output;
};

Capture run_capture(const std::string &exe, const std::vector<std::string> &args, int timeout_ms = 15000) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) env.push_back(*item);
  const char *tmpdir = std::getenv("TMPDIR");
  std::string path = std::string(tmpdir != nullptr ? tmpdir : "/tmp") + "/ghostane-t09a-cli-XXXXXX";
  std::vector<char> buffer(path.begin(), path.end());
  buffer.push_back('\0');
  const int fd = ::mkstemp(buffer.data());
  if (fd < 0) std::exit(2);
  ::close(fd);
  path = buffer.data();
  const pid_t pid = spawn_capture(exe, args, env, path);
  const int status = wait_for_exit(pid, timeout_ms);
  Capture capture{status, read_file(path)};
  ::unlink(path.c_str());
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

int raw_connect(std::uint16_t port, bool small_receive_buffer = false) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  const int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
  if (small_receive_buffer) {
    const int size = 1024;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &size, sizeof(size));
  }
  // First multimodal requests may lazily load Core ML vision/embed_512 models.
  // Under shared-host contention that can take minutes, so allow 300 seconds.
  timeval receive_timeout{300, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &receive_timeout, sizeof(receive_timeout));
  timeval send_timeout{30, 0};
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

bool send_all_fd(int fd, const std::string &data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
    if (n <= 0) return false;
    sent += static_cast<std::size_t>(n);
  }
  return true;
}

struct Reply {
  bool connected = false;
  int status = 0;
  std::string content_type;
  std::string body;
  long long elapsed_ms = 0;
  long long bytes = 0;
};

Reply http_request(std::uint16_t port, const std::string &method, const std::string &path,
                   const std::string &body = {}, const std::string &auth = {}) {
  Reply reply;
  const auto started = Clock::now();
  const int fd = raw_connect(port);
  if (fd < 0) return reply;
  reply.connected = true;
  std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (!auth.empty()) request += "Authorization: Bearer " + auth + "\r\n";
  if (!body.empty() || method == "POST") {
    request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  }
  request += "\r\n" + body;
  if (!send_all_fd(fd, request)) {
    ::close(fd);
    return reply;
  }
  std::string raw;
  char buffer[16384];
  for (;;) {
    const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
    if (n <= 0) break;
    raw.append(buffer, static_cast<std::size_t>(n));
  }
  ::close(fd);
  reply.elapsed_ms = elapsed_ms(started);
  reply.bytes = static_cast<long long>(raw.size());
  const std::size_t header_end = raw.find("\r\n\r\n");
  if (header_end != std::string::npos) {
    const std::string header = raw.substr(0, header_end);
    std::istringstream lines(header);
    std::string line;
    std::getline(lines, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind("HTTP/1.", 0) == 0) {
      const std::size_t space = line.find(' ');
      if (space != std::string::npos) reply.status = std::atoi(line.c_str() + space + 1);
    }
    while (std::getline(lines, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("Content-Type:", 0) == 0) {
        reply.content_type = line.substr(13);
        while (!reply.content_type.empty() && reply.content_type.front() == ' ') reply.content_type.erase(0, 1);
      }
    }
    reply.body = raw.substr(header_end + 4);
  }
  return reply;
}

struct CloseObservation {
  bool closed = false;
  long long elapsed_ms = 0;
  bool received_data = false;
  long long bytes_received = 0;
};
CloseObservation wait_for_close(int fd, int max_ms = 4000) {
  CloseObservation observation;
  const auto started = Clock::now();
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

struct EmbedInfo {
  bool parsed = false;
  std::string model;
  int dimension = -1;
  std::vector<double> values;
  bool all_finite = false;
  double l2_norm = 0.0;
  long long prompt_tokens = 0;
  long long total_tokens = 0;
};

EmbedInfo parse_embedding(const std::string &body) {
  EmbedInfo info;
  std::string error;
  const std::optional<ghostane::json::Value> root = ghostane::json::parse(body, &error);
  if (!root.has_value() || root->type != ghostane::json::Value::Type::Object) return info;
  if (const auto *model = root->find("model"); model != nullptr && model->type == ghostane::json::Value::Type::String) {
    info.model = model->string;
  }
  if (const auto *usage = root->find("usage"); usage != nullptr && usage->type == ghostane::json::Value::Type::Object) {
    if (const auto *p = usage->find("prompt_tokens"); p != nullptr) info.prompt_tokens = p->integer;
    if (const auto *t = usage->find("total_tokens"); t != nullptr) info.total_tokens = t->integer;
  }
  const auto *data = root->find("data");
  if (data == nullptr || data->type != ghostane::json::Value::Type::Array || data->array.empty()) return info;
  const auto *embedding = data->array[0].find("embedding");
  if (embedding == nullptr || embedding->type != ghostane::json::Value::Type::Array) return info;
  info.all_finite = true;
  info.dimension = static_cast<int>(embedding->array.size());
  double norm_squared = 0.0;
  for (const auto &entry : embedding->array) {
    if (entry.type != ghostane::json::Value::Type::Number || !std::isfinite(entry.number)) {
      info.all_finite = false;
      continue;
    }
    info.values.push_back(entry.number);
    norm_squared += entry.number * entry.number;
  }
  info.l2_norm = std::sqrt(norm_squared);
  info.parsed = true;
  return info;
}

double max_abs_diff(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size()) return 1e9;
  double max_diff = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double diff = std::fabs(a[i] - b[i]);
    if (diff > max_diff) max_diff = diff;
  }
  return max_diff;
}

std::string utc_now() {
  const std::time_t now = std::time(nullptr);
  std::tm tm{};
  gmtime_r(&now, &tm);
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return buffer;
}

double metric_value(const std::string &prometheus, const std::string &series) {
  std::istringstream lines(prometheus);
  std::string line;
  while (std::getline(lines, line)) {
    if (line.empty() || line[0] == '#') continue;
    if (line.rfind(series + " ", 0) == 0) {
      return std::atof(line.c_str() + series.size() + 1);
    }
  }
  return -1.0;
}

struct MetricsSnapshot {
  double emb_200 = -1, emb_400 = -1, prompt_tokens = -1, total_tokens = -1;
  double emb_hist_count = -1, emb_hist_inf = -1, emb_hist_sum = -1;
  double in_flight = -1, queue_depth = -1;
  double health_200 = -1, props_200 = -1, models_200 = -1, tokenize_200 = -1, detokenize_200 = -1;
  bool metrics_endpoint_absent = false;
};

MetricsSnapshot parse_metrics(const std::string &text) {
  MetricsSnapshot m;
  // Counter and histogram series are only exported after the first observed
  // request; an absent series in the ready baseline means zero, not unknown.
  auto series_or_zero = [&](const std::string &series) {
    const double value = metric_value(text, series);
    return value < 0.0 ? 0.0 : value;
  };
  m.emb_200 = series_or_zero("ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"}");
  m.emb_400 = series_or_zero("ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"400\"}");
  m.prompt_tokens = series_or_zero("ghostane_embedding_prompt_tokens_total");
  m.total_tokens = series_or_zero("ghostane_embedding_total_tokens_total");
  m.emb_hist_count = series_or_zero("ghostane_http_request_duration_seconds_count{endpoint=\"/v1/embeddings\"}");
  m.emb_hist_inf = series_or_zero("ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"+Inf\"}");
  m.emb_hist_sum = series_or_zero("ghostane_http_request_duration_seconds_sum{endpoint=\"/v1/embeddings\"}");
  m.in_flight = metric_value(text, "ghostane_requests_in_flight");
  m.queue_depth = metric_value(text, "ghostane_request_queue_depth");
  m.health_200 = series_or_zero("ghostane_http_requests_total{endpoint=\"/health\",method=\"GET\",status=\"200\"}");
  m.props_200 = series_or_zero("ghostane_http_requests_total{endpoint=\"/props\",method=\"GET\",status=\"200\"}");
  m.models_200 = series_or_zero("ghostane_http_requests_total{endpoint=\"/v1/models\",method=\"GET\",status=\"200\"}");
  m.tokenize_200 = series_or_zero("ghostane_http_requests_total{endpoint=\"/tokenize\",method=\"POST\",status=\"200\"}");
  m.detokenize_200 = series_or_zero("ghostane_http_requests_total{endpoint=\"/detokenize\",method=\"POST\",status=\"200\"}");
  m.metrics_endpoint_absent = !has(text, "endpoint=\"/metrics\"");
  return m;
}

struct Service {
  pid_t pid = -1;
  std::uint16_t port = 0;
  std::string log_path;
};

struct RuntimeEnv {
  std::string exe;
  std::string model_dir;
  std::string cache_dir;
  std::string home;
  std::string tmpdir;
  std::vector<std::string> env;
};

Service start_service(const RuntimeEnv &runtime, const std::vector<std::string> &extra_args,
                      const std::string &log_path, long long *ready_ms, bool *saw_loading) {
  Service service;
  service.port = reserve_free_port();
  service.log_path = log_path;
  std::vector<std::string> args = {"-m", runtime.model_dir, "--host", "127.0.0.1", "--port",
                                   std::to_string(service.port), "--metrics", "-to", "1"};
  if (!runtime.cache_dir.empty()) {
    args.push_back("--cache-dir");
    args.push_back(runtime.cache_dir);
  }
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.pid = spawn_capture(runtime.exe, args, runtime.env, log_path);
  const auto started = Clock::now();
  long long ready_timeout_ms = 480000;
  if (const char *env = std::getenv("GHOSTANE_TEST_READY_TIMEOUT_MS"); env != nullptr && *env != '\0') {
    ready_timeout_ms = std::atoll(env);
  }
  while (elapsed_ms(started) < ready_timeout_ms) {
    int status = 0;
    const pid_t wait_result = ::waitpid(service.pid, &status, WNOHANG);
    if (wait_result == service.pid) {
      service.pid = -1;
      *ready_ms = elapsed_ms(started);
      return service;
    }
    const Reply health = http_request(service.port, "GET", "/health");
    if (health.status == 503 && has(health.body, "loading")) *saw_loading = true;
    if (health.status == 200 && has(health.body, "\"ok\"")) {
      *ready_ms = elapsed_ms(started);
      return service;
    }
    ::usleep(50 * 1000);
  }
  *ready_ms = elapsed_ms(started);
  if (service.pid > 0) {
    ::kill(service.pid, SIGTERM);
    wait_for_exit(service.pid, 5000);
    service.pid = -1;
  }
  return service;
}

int stop_service(Service &service) {
  if (service.pid <= 0) return -1;
  ::kill(service.pid, SIGTERM);
  const int status = wait_for_exit(service.pid, 15000);
  service.pid = -1;
  return status;
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: concurrency_blackbox_tests <ghost-ane-embed> <model-dir> [cache-dir] [images-dir] "
                 "[--evidence <json>] [--evidence-dir <dir>]\n");
    return 2;
  }
  const std::string exe = argv[1];
  std::string model_dir = argc >= 3 ? argv[2] : "";
  std::string cache_dir = argc >= 4 && argv[3][0] != '-' ? argv[3] : "";
  std::string images_dir = argc >= 5 && argv[4][0] != '-' ? argv[4] : "tools/gemma_vision_reference/images";
  std::string evidence_path;
  std::string evidence_dir;
  for (int i = 3; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--evidence" && i + 1 < argc) {
      evidence_path = argv[++i];
    } else if (argument == "--evidence-dir" && i + 1 < argc) {
      evidence_dir = argv[++i];
    }
  }
  if (model_dir.empty()) {
    std::printf("SKIP concurrency_blackbox_tests: no Core ML model directory\n");
    return 77;
  }
  if (cache_dir.empty()) {
    const char *env = std::getenv("GHOSTANE_TEST_CACHE_DIR");
    if (env != nullptr) cache_dir = env;
  }
  const char *home_env = std::getenv("GHOSTANE_TEST_HOME");
  const std::string home = home_env != nullptr && *home_env != '\0' ? home_env : make_temp_dir("ghostane-t09a-home");
  const std::string tmpdir = std::getenv("TMPDIR") != nullptr ? std::getenv("TMPDIR") : (home + "/tmp");
  make_dirs(home);
  make_dirs(tmpdir);
  make_dirs(evidence_dir.empty() ? home : evidence_dir);
  const std::string evdir = evidence_dir.empty() ? home : evidence_dir;
  const RuntimeEnv runtime{exe, model_dir, cache_dir, home, tmpdir, build_env(home, tmpdir)};
  const std::string serial_log = evdir + "/t09a-concurrency-isolation.serial-service.log";
  const std::string parallel_log = evdir + "/t09a-concurrency-isolation.parallel-service.log";

  J report = J::object();
  report.set("format", "ghostane-t09a-concurrency-isolation-evidence/1");
  report.set("issue", "GhostAneEmbed#10 [T09a] concurrency isolation");
  report.set("generated_at_utc", utc_now());
  report.set("binary", exe);
  report.set("model_dir", model_dir);
  report.set("cache_dir", cache_dir);
  report.set("images_dir", images_dir);
  report.set("test_home", home);
  report.set("test_tmpdir", tmpdir);
  {
    struct utsname u {};
    if (::uname(&u) == 0) {
      report.set("runtime", std::string(u.sysname) + " " + u.release + " " + u.machine);
    }
  }

  std::printf("\n[CLI -np/--parallel validation]\n");
  {
    const Capture help = run_capture(exe, {"--help"});
    const bool pass = exit_code(help.status) == 0 && has(help.output, "-np, --parallel <n>") &&
                      has(help.output, "default: 1") && has(help.output, "1-64") &&
                      has(help.output, "exit code 2");
    J input = J::object(); input.set("arguments", "--help");
    J expected = J::object(); expected.set("exit_code", 0);
    expected.set("contains", "-np, --parallel <n>; default: 1; 1-64; exit code 2");
    J actual = J::object(); actual.set("exit_code", exit_code(help.status));
    actual.set("help_bytes", static_cast<long long>(help.output.size()));
    check_record("cli-help", "cli", input, expected, actual, pass);
  }
  struct CliCase {
    const char *id;
    std::vector<std::string> args;
    std::vector<const char *> needles;
  };
  for (const CliCase &c : std::vector<CliCase>{
           {"cli-np-zero", {"-np", "0"}, {"invalid value for '--parallel'", "1-64"}},
           {"cli-parallel-above-range", {"--parallel", "65"}, {"invalid value for '--parallel'", "1-64"}},
           {"cli-parallel-text", {"--parallel", "abc"}, {"invalid value for '--parallel'", "1-64"}},
           {"cli-parallel-fractional", {"--parallel", "1.5"}, {"invalid value for '--parallel'", "1-64"}},
           {"cli-np-missing-value", {"-np"}, {"requires a value"}},
           {"cli-parallel-duplicate", {"-np", "2", "--parallel", "3"}, {"cannot be given more than once"}},
       }) {
    const Capture capture = run_capture(exe, c.args);
    bool pass = exit_code(capture.status) == 2;
    for (const char *needle : c.needles) pass = pass && has(capture.output, needle);
    J input = J::object();
    J args = J::array(); for (const auto &a : c.args) args.push(J(a));
    input.set("arguments", std::move(args));
    J expected = J::object(); expected.set("exit_code", 2);
    J needles = J::array(); for (const char *needle : c.needles) needles.push(J(needle));
    expected.set("output_contains", std::move(needles));
    J actual = J::object(); actual.set("exit_code", exit_code(capture.status));
    actual.set("output_head", capture.output.substr(0, 300));
    check_record(c.id, "cli", input, expected, actual, pass);
  }

  const std::string image_path = images_dir + "/vision_gradient_96x96.png";
  struct stat image_stat {};
  const bool image_available = ::stat(image_path.c_str(), &image_stat) == 0;
  if (!image_available) {
    std::printf("SKIP image cases: missing %s\n", image_path.c_str());
  }
  auto image_body = [&](const std::string &text) {
    return std::string("{\"input\":{\"image\":") + ghostane::json::quote(image_path) + ",\"text\":" +
           ghostane::json::quote(text) + "}}";
  };
  struct EmbedCase {
    std::string id;
    std::string body;
    int dimensions;
  };
  std::vector<EmbedCase> cases = {
      {"text-hello-world", R"({"input":"hello world"})", 768},
      {"text-fox", R"({"input":"The quick brown fox jumps over the lazy dog."})", 768},
      {"text-unicode", "{\"input\":\"并发隔离 · 嵌入向量\"}", 768},
      {"mrl-128", R"({"input":"hello world","dimensions":128})", 128},
      {"mrl-256", R"({"input":"retrieval dimension isolation","dimensions":256})", 256},
      {"mrl-512", R"({"input":"alpha beta gamma delta","dimensions":512})", 512},
  };
  if (image_available) {
    cases.push_back({"image-gradient-a", image_body("a small gradient"), 768});
    cases.push_back({"image-gradient-b", image_body("a bright color gradient"), 768});
  }
  struct RejectCase {
    std::string id;
    std::string body;
    std::string expected_error_fragment;
  };
  const std::vector<RejectCase> rejections = {
      {"reject-unknown-field", R"({"input":"hello world","bogus":true})", "unknown field 'bogus'"},
      {"reject-model-mismatch", R"({"input":"hello world","model":"another-model"})", "only serves model"},
      {"reject-remote-image",
       R"({"input":{"image":"https://example.invalid/never-downloaded.png","text":"remote"}})",
       "remote image URL is not supported"},
  };
  const std::string tokenize_body = R"({"content":"hello world","add_special":true,"parse_special":true})";

  // ---------------------------------------------------------------------
  // Serial baseline service: default -np 1.
  // ---------------------------------------------------------------------
  std::printf("\n[serial baseline service: default parallelism 1]\n");
  long long serial_ready_ms = 0;
  bool serial_saw_loading = false;
  Service serial = start_service(runtime, {}, serial_log, &serial_ready_ms, &serial_saw_loading);
  if (serial.pid <= 0) {
    std::printf("FAIL serial service did not become ready (log %s)\n%s\n", serial_log.c_str(),
                read_file(serial_log).c_str());
    return 1;
  }
  report.set("serial_ready_ms", serial_ready_ms);
  report.set("serial_saw_loading_503", serial_saw_loading);
  const Reply serial_health = http_request(serial.port, "GET", "/health");
  const Reply serial_props = http_request(serial.port, "GET", "/props");
  const Reply serial_models = http_request(serial.port, "GET", "/v1/models");
  const Reply serial_tokenize = http_request(serial.port, "POST", "/tokenize", tokenize_body);
  std::string detokenize_body = R"({"tokens":[],"skip_special_tokens":true})";
  if (serial_tokenize.status == 200) {
    std::string parse_error;
    const auto parsed = ghostane::json::parse(serial_tokenize.body, &parse_error);
    if (parsed.has_value()) {
      if (const auto *tokens = parsed->find("tokens"); tokens != nullptr &&
          tokens->type == ghostane::json::Value::Type::Array) {
        std::string ids;
        for (std::size_t i = 0; i < tokens->array.size(); ++i) {
          if (i != 0) ids += ",";
          ids += std::to_string(tokens->array[i].integer);
        }
        detokenize_body = "{\"tokens\":[" + ids + "],\"skip_special_tokens\":true}";
      }
    }
  }
  const Reply serial_detokenize = http_request(serial.port, "POST", "/detokenize", detokenize_body);
  check_plain(serial_health.status == 200 && serial_props.status == 200 && serial_models.status == 200 &&
                  serial_tokenize.status == 200 && serial_detokenize.status == 200,
              "serial baseline control endpoints all answer HTTP 200");
  report.set("baseline_health", serial_health.body);
  report.set("baseline_props", serial_props.body);
  report.set("baseline_models", serial_models.body);
  report.set("baseline_tokenize_body", tokenize_body);
  report.set("baseline_tokenize", serial_tokenize.body);
  report.set("baseline_detokenize_body", detokenize_body);
  report.set("baseline_detokenize", serial_detokenize.body);
  write_file(evdir + "/t09a-concurrency-isolation.props.json", serial_props.body + "\n");
  write_file(evdir + "/t09a-concurrency-isolation.health.json", serial_health.body + "\n");

  std::map<std::string, Reply> serial_embed;
  std::map<std::string, EmbedInfo> serial_info;
  for (const EmbedCase &c : cases) {
    const Reply reply = http_request(serial.port, "POST", "/v1/embeddings", c.body);
    const EmbedInfo info = parse_embedding(reply.body);
    serial_embed[c.id] = reply;
    serial_info[c.id] = info;
    const bool pass = reply.status == 200 && info.parsed && info.dimension == c.dimensions &&
                      info.all_finite && std::fabs(info.l2_norm - 1.0) < 1e-4 && info.prompt_tokens > 0 &&
                      info.prompt_tokens == info.total_tokens;
    J input = J::object(); input.set("request_body", c.body);
    J expected = J::object(); expected.set("http_status", 200); expected.set("dimension", c.dimensions);
    expected.set("all_finite", true); expected.set("l2_norm_abs_error_max", 0.0001);
    expected.set("prompt_equals_total_tokens_and_positive", true);
    J actual = J::object(); actual.set("http_status", reply.status); actual.set("dimension", info.dimension);
    actual.set("all_finite", info.all_finite); actual.set("l2_norm", info.l2_norm);
    actual.set("prompt_tokens", info.prompt_tokens); actual.set("total_tokens", info.total_tokens);
    actual.set("elapsed_ms", reply.elapsed_ms);
    check_record("serial-" + c.id, "serial_baseline", input, expected, actual, pass);
    std::printf("     baseline %-18s status=%d dim=%d l2=%.9f tokens=%lld elapsed_ms=%lld\n", c.id.c_str(),
                reply.status, info.dimension, info.l2_norm, info.prompt_tokens, reply.elapsed_ms);
  }
  std::map<std::string, Reply> serial_reject;
  for (const RejectCase &c : rejections) {
    const Reply reply = http_request(serial.port, "POST", "/v1/embeddings", c.body);
    serial_reject[c.id] = reply;
    const bool pass = reply.status == 400 && has(reply.body, c.expected_error_fragment);
    J input = J::object(); input.set("request_body", c.body);
    J expected = J::object(); expected.set("http_status", 400);
    expected.set("error_contains", c.expected_error_fragment);
    J actual = J::object(); actual.set("http_status", reply.status); actual.set("body", reply.body);
    check_record("serial-" + c.id, "serial_rejection", input, expected, actual, pass);
  }
  {
    const int status = stop_service(serial);
    check_plain(exited_ok(status), "serial baseline service shuts down cleanly on SIGTERM (exit 0)");
    report.set("serial_shutdown_exit_code", exit_code(status));
  }

  // ---------------------------------------------------------------------
  // Parallel service: explicit -np 2 --metrics -to 1.
  // ---------------------------------------------------------------------
  std::printf("\n[parallel service: -np 2 --metrics -to 1]\n");
  long long parallel_ready_ms = 0;
  bool parallel_saw_loading = false;
  Service parallel = start_service(runtime, {"-np", "2"}, parallel_log, &parallel_ready_ms, &parallel_saw_loading);
  if (parallel.pid <= 0) {
    std::printf("FAIL parallel service did not become ready (log %s)\n%s\n", parallel_log.c_str(),
                read_file(parallel_log).c_str());
    return 1;
  }
  report.set("parallel_ready_ms", parallel_ready_ms);
  report.set("parallel_saw_loading_503", parallel_saw_loading);
  report.set("parallel_arguments", "-np 2 --metrics -to 1");
  check_plain(has(read_file(parallel_log), "parallelism=2"),
              "parallel service startup log reports parallelism=2");
  const Reply initial_metrics = http_request(parallel.port, "GET", "/metrics");
  const MetricsSnapshot m0 = parse_metrics(initial_metrics.body);
  write_file(evdir + "/t09a-concurrency-isolation.metrics-baseline.prom", initial_metrics.body);
  check_plain(initial_metrics.status == 200 && initial_metrics.content_type == "text/plain; version=0.0.4; charset=utf-8" &&
                  m0.in_flight == 0.0 && m0.queue_depth == 0.0,
              "ready baseline /metrics reports in_flight=0 and queue_depth=0");

  // Ledger for final metrics reconciliation of all traffic after M0.
  std::map<std::string, int> http_counts;
  long long ledger_prompt_tokens = 0;
  long long ledger_total_tokens = 0;
  auto account = [&](const std::string &method, const std::string &path, int status, const std::string &body) {
    std::string endpoint = path;
    if (endpoint != "/v1/embeddings" && endpoint != "/health" && endpoint != "/props" &&
        endpoint != "/v1/models" && endpoint != "/tokenize" && endpoint != "/detokenize") {
      endpoint = "other";
    }
    ++http_counts[endpoint + "|" + method + "|" + std::to_string(status)];
    if (endpoint == "/v1/embeddings" && method == "POST" && status == 200) {
      const EmbedInfo info = parse_embedding(body);
      ledger_prompt_tokens += info.prompt_tokens;
      ledger_total_tokens += info.total_tokens;
    }
  };

  // Mixed concurrent workload: text/MRL embeddings, controls and rejections.
  struct MixJob {
    std::string id;
    std::string kind;
    std::string case_id;
    std::string method;
    std::string path;
    std::string body;
    Reply reply;
  };
  std::vector<MixJob> jobs;
  for (const EmbedCase &c : cases) {
    if (c.id.rfind("image-", 0) == 0) continue;
    for (int round = 0; round < 3; ++round) {
      MixJob job; job.id = c.id + "-concurrent-" + std::to_string(round + 1); job.kind = "embedding";
      job.case_id = c.id; job.method = "POST"; job.path = "/v1/embeddings"; job.body = c.body;
      jobs.push_back(job);
    }
  }
  struct ControlSpec { const char *name; const char *method; const char *path; std::string body; };
  const std::vector<ControlSpec> controls = {
      {"health", "GET", "/health", ""}, {"props", "GET", "/props", ""},
      {"models", "GET", "/v1/models", ""}, {"tokenize", "POST", "/tokenize", tokenize_body},
      {"detokenize", "POST", "/detokenize", detokenize_body}};
  for (const ControlSpec &spec : controls) {
    for (int round = 0; round < 2; ++round) {
      MixJob job; job.id = std::string("control-") + spec.name + "-" + std::to_string(round + 1);
      job.kind = "control"; job.case_id = spec.name; job.method = spec.method; job.path = spec.path; job.body = spec.body;
      jobs.push_back(job);
    }
  }
  for (const RejectCase &c : rejections) {
    for (int round = 0; round < 2; ++round) {
      MixJob job; job.id = c.id + "-concurrent-" + std::to_string(round + 1); job.kind = "rejection";
      job.case_id = c.id; job.method = "POST"; job.path = "/v1/embeddings"; job.body = c.body;
      jobs.push_back(job);
    }
  }

  std::atomic<bool> go{false};
  std::atomic<bool> mixed_done{false};
  std::atomic<long long> mixed_scrapes{0};
  std::atomic<long long> mixed_max_in_flight{0};
  std::atomic<long long> mixed_max_queue_depth{0};
  std::atomic<long long> mixed_positive_samples{0};
  std::mutex scrape_mutex;
  std::vector<std::pair<long long, long long>> mixed_gauge_samples;
  std::thread scraper([&] {
    while (!go.load()) ::usleep(200);
    while (!mixed_done.load()) {
      const Reply metrics = http_request(parallel.port, "GET", "/metrics");
      if (metrics.status == 200) {
        const MetricsSnapshot snap = parse_metrics(metrics.body);
        const long long in_flight = static_cast<long long>(snap.in_flight);
        const long long queued = static_cast<long long>(snap.queue_depth);
        mixed_scrapes.fetch_add(1);
        long long prev = mixed_max_in_flight.load();
        while (in_flight > prev && !mixed_max_in_flight.compare_exchange_weak(prev, in_flight)) {}
        prev = mixed_max_queue_depth.load();
        while (queued > prev && !mixed_max_queue_depth.compare_exchange_weak(prev, queued)) {}
        if (in_flight > 0 || queued > 0) mixed_positive_samples.fetch_add(1);
        std::lock_guard<std::mutex> lock(scrape_mutex);
        if (mixed_gauge_samples.size() < 40) mixed_gauge_samples.emplace_back(in_flight, queued);
      }
      ::usleep(1000);
    }
  });
  std::vector<std::thread> clients;
  for (std::size_t idx = 0; idx < jobs.size(); ++idx) {
    MixJob *job_ptr = &jobs[idx];
    clients.emplace_back([&, job_ptr] {
      while (!go.load()) {}
      job_ptr->reply = http_request(parallel.port, job_ptr->method, job_ptr->path, job_ptr->body);
    });
  }
  go.store(true);
  for (std::thread &client : clients) client.join();
  mixed_done.store(true);
  scraper.join();
  std::printf("     mixed phase: %zu concurrent requests; %lld /metrics scrapes; max in_flight=%lld max queue_depth=%lld; "
              "non-idle gauge samples=%lld\n",
              jobs.size(), mixed_scrapes.load(), mixed_max_in_flight.load(), mixed_max_queue_depth.load(),
              mixed_positive_samples.load());

  for (MixJob &job : jobs) {
    account(job.method, job.path, job.reply.status, job.reply.body);
    if (job.kind == "embedding") {
      const Reply &baseline = serial_embed[job.case_id];
      const EmbedInfo info = parse_embedding(job.reply.body);
      const EmbedInfo expected_info = serial_info[job.case_id];
      const bool pass = job.reply.status == 200 && job.reply.body == baseline.body && info.parsed &&
                        info.dimension == expected_info.dimension && info.all_finite;
      J input = J::object(); input.set("request_body", job.body); input.set("case_id", job.case_id);
      J expected = J::object(); expected.set("http_status", 200);
      expected.set("response_body_equals_serial_baseline", true);
      expected.set("dimension", expected_info.dimension);
      J actual = J::object(); actual.set("http_status", job.reply.status);
      actual.set("response_body_equals_serial_baseline", job.reply.body == baseline.body);
      actual.set("dimension", info.dimension);
      actual.set("max_abs_diff_vs_serial", max_abs_diff(info.values, expected_info.values));
      actual.set("elapsed_ms", job.reply.elapsed_ms);
      check_record(job.id, "concurrent_embedding", input, expected, actual, pass);
    } else if (job.kind == "control") {
      Reply baseline = serial_health;
      if (job.case_id == "props") baseline = serial_props;
      else if (job.case_id == "models") baseline = serial_models;
      else if (job.case_id == "tokenize") baseline = serial_tokenize;
      else if (job.case_id == "detokenize") baseline = serial_detokenize;
      const bool pass = job.reply.status == 200 && job.reply.body == baseline.body;
      J input = J::object(); input.set("method", job.method); input.set("path", job.path);
      if (!job.body.empty()) input.set("request_body", job.body);
      J expected = J::object(); expected.set("http_status", 200);
      expected.set("response_body_equals_serial_baseline", true);
      J actual = J::object(); actual.set("http_status", job.reply.status);
      actual.set("response_body_equals_serial_baseline", job.reply.body == baseline.body);
      actual.set("elapsed_ms", job.reply.elapsed_ms);
      check_record(job.id, "concurrent_control", input, expected, actual, pass);
    } else {
      const Reply &baseline = serial_reject[job.case_id];
      const bool pass = job.reply.status == 400 && job.reply.body == baseline.body;
      J input = J::object(); input.set("request_body", job.body);
      J expected = J::object(); expected.set("http_status", 400);
      expected.set("response_body_equals_serial_rejection", true);
      J actual = J::object(); actual.set("http_status", job.reply.status);
      actual.set("response_body_equals_serial_rejection", job.reply.body == baseline.body);
      actual.set("body", job.reply.body);
      check_record(job.id, "concurrent_rejection", input, expected, actual, pass);
    }
  }
  check_plain(mixed_scrapes.load() > 0 && mixed_positive_samples.load() > 0,
              "mixed workload yielded live non-idle in-flight/queue-depth scrape observations");

  // Image peak phase: two image handlers occupy both lanes, one text request waits.
  struct PeakResult { Reply image_a; Reply image_b; Reply queued_text; };
  PeakResult peak;
  if (image_available) {
    std::printf("\n[peak phase: two image embeddings saturate both lanes, one text request waits]\n");
    std::atomic<bool> images_go{false};
    std::atomic<bool> images_done{false};
    std::atomic<long long> peak_scrapes{0};
    std::atomic<bool> saw_two_and_one{false};
    std::atomic<long long> peak_max_in_flight{0};
    std::atomic<long long> peak_max_queue_depth{0};
    std::mutex peak_mutex;
    std::vector<std::pair<long long, long long>> peak_gauge_samples;
    std::thread peak_scraper([&] {
      while (!images_go.load()) ::usleep(200);
      while (!images_done.load()) {
        const Reply metrics = http_request(parallel.port, "GET", "/metrics");
        if (metrics.status == 200) {
          const MetricsSnapshot snap = parse_metrics(metrics.body);
          const long long in_flight = static_cast<long long>(snap.in_flight);
          const long long queued = static_cast<long long>(snap.queue_depth);
          peak_scrapes.fetch_add(1);
          long long prev = peak_max_in_flight.load();
          while (in_flight > prev && !peak_max_in_flight.compare_exchange_weak(prev, in_flight)) {}
          prev = peak_max_queue_depth.load();
          while (queued > prev && !peak_max_queue_depth.compare_exchange_weak(prev, queued)) {}
          if (in_flight == 2 && queued == 1) saw_two_and_one.store(true);
          std::lock_guard<std::mutex> lock(peak_mutex);
          if (peak_gauge_samples.size() < 200) peak_gauge_samples.emplace_back(in_flight, queued);
        }
        ::usleep(10000);
      }
    });
    std::thread image_a([&] {
      while (!images_go.load()) {}
      peak.image_a = http_request(parallel.port, "POST", "/v1/embeddings", cases[6].body);
    });
    std::thread image_b([&] {
      while (!images_go.load()) {}
      peak.image_b = http_request(parallel.port, "POST", "/v1/embeddings", cases[7].body);
    });
    images_go.store(true);
    ::usleep(120 * 1000);
    std::thread queued_text([&] {
      peak.queued_text = http_request(parallel.port, "POST", "/v1/embeddings", cases[0].body);
    });
    image_a.join();
    image_b.join();
    queued_text.join();
    images_done.store(true);
    peak_scraper.join();
    std::printf("     peak phase: scrapes=%lld max_in_flight=%lld max_queue_depth=%lld saw(in_flight=2,queue=1)=%d\n",
                peak_scrapes.load(), peak_max_in_flight.load(), peak_max_queue_depth.load(),
                saw_two_and_one.load() ? 1 : 0);
    int printed_queued = 0;
    for (const auto &[in_flight, queued] : peak_gauge_samples) {
      if (queued > 0 && printed_queued < 6) {
        std::printf("     gauge sample: in_flight=%lld queue_depth=%lld\n", in_flight, queued);
        ++printed_queued;
      }
    }
    for (const auto &[which, reply, case_index] : std::vector<std::tuple<std::string, Reply, int>>{
             {"image-a", peak.image_a, 6}, {"image-b", peak.image_b, 7}, {"queued-text", peak.queued_text, 0}}) {
      account("POST", "/v1/embeddings", reply.status, reply.body);
      const EmbedCase &c = cases[static_cast<std::size_t>(case_index)];
      const Reply &baseline = serial_embed[c.id];
      const EmbedInfo info = parse_embedding(reply.body);
      const EmbedInfo expected_info = serial_info[c.id];
      const bool pass = reply.status == 200 && reply.body == baseline.body && info.parsed &&
                        info.dimension == expected_info.dimension && info.all_finite;
      J input = J::object(); input.set("request_body", c.body); input.set("case_id", c.id);
      J expected = J::object(); expected.set("http_status", 200);
      expected.set("response_body_equals_serial_baseline", true);
      expected.set("dimension", expected_info.dimension);
      J actual = J::object(); actual.set("http_status", reply.status);
      actual.set("response_body_equals_serial_baseline", reply.body == baseline.body);
      actual.set("dimension", info.dimension);
      actual.set("max_abs_diff_vs_serial", max_abs_diff(info.values, expected_info.values));
      actual.set("elapsed_ms", reply.elapsed_ms);
      check_record("peak-" + which, "concurrent_image_embedding", input, expected, actual, pass);
    }
    J peak_evidence = J::object();
    peak_evidence.set("scrapes", peak_scrapes.load());
    peak_evidence.set("max_in_flight", peak_max_in_flight.load());
    peak_evidence.set("max_queue_depth", peak_max_queue_depth.load());
    peak_evidence.set("saw_in_flight_2_queue_depth_1", saw_two_and_one.load());
    J samples = J::array();
    for (const auto &[in_flight, queued] : peak_gauge_samples) {
      J sample = J::object(); sample.set("in_flight", in_flight); sample.set("queue_depth", queued);
      samples.push(std::move(sample));
    }
    peak_evidence.set("samples", std::move(samples));
    report.set("peak_phase", std::move(peak_evidence));
    check_plain(saw_two_and_one.load(), "metrics scraped while saturated report real in_flight=2 and queue_depth=1");
    check_plain(peak_max_in_flight.load() == 2 && peak_max_queue_depth.load() == 1,
                "peak image phase never exceeds in_flight=2 or queue_depth=1");
  }

  // Timeout + concurrency: two slow readers stay out of the dispatch lanes.
  std::printf("\n[timeout phase: slow readers with -to 1 while health, props and recovery embeddings run]\n");
  const int slow_a = raw_connect(parallel.port);
  const int slow_b = raw_connect(parallel.port);
  check_plain(slow_a >= 0 && slow_b >= 0, "two slow-reader connections accepted");
  send_all_fd(slow_a, "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      "Content-Length: 64\r\n");
  send_all_fd(slow_b, "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      "Content-Length: 128\r\n\r\n{\"input\":\"half");
  ::usleep(120 * 1000);
  const Reply health_during = http_request(parallel.port, "GET", "/health");
  const Reply props_during = http_request(parallel.port, "GET", "/props");
  account("GET", "/health", health_during.status, health_during.body);
  account("GET", "/props", props_during.status, props_during.body);
  check_plain(health_during.status == 200 && health_during.body == serial_health.body && health_during.elapsed_ms < 600,
              "health succeeds immediately while two slow readers are attached (elapsed_ms=" +
                  std::to_string(health_during.elapsed_ms) + ")");
  check_plain(props_during.status == 200 && props_during.body == serial_props.body && props_during.elapsed_ms < 600,
              "props matches serial baseline immediately while slow readers are attached (elapsed_ms=" +
                  std::to_string(props_during.elapsed_ms) + ")");
  CloseObservation obs_a;
  CloseObservation obs_b;
  std::thread wait_a([&] { obs_a = wait_for_close(slow_a); });
  std::thread wait_b([&] { obs_b = wait_for_close(slow_b); });
  wait_a.join();
  wait_b.join();
  ::close(slow_a);
  ::close(slow_b);
  J slow_input = J::object(); slow_input.set("slow_a", "partial headers"); slow_input.set("slow_b", "partial body");
  J slow_expected = J::object(); slow_expected.set("closed_without_data", true);
  slow_expected.set("elapsed_ms_min", 700); slow_expected.set("elapsed_ms_max", 2800);
  J slow_actual = J::object();
  slow_actual.set("a_closed", obs_a.closed); slow_actual.set("a_elapsed_ms", obs_a.elapsed_ms);
  slow_actual.set("a_received_data", obs_a.received_data);
  slow_actual.set("b_closed", obs_b.closed); slow_actual.set("b_elapsed_ms", obs_b.elapsed_ms);
  slow_actual.set("b_received_data", obs_b.received_data);
  const bool slow_pass = obs_a.closed && obs_b.closed && !obs_a.received_data && !obs_b.received_data &&
                         obs_a.elapsed_ms >= 700 && obs_a.elapsed_ms <= 2800 && obs_b.elapsed_ms >= 700 &&
                         obs_b.elapsed_ms <= 2800;
  check_record("timeout-slow-readers-closed", "timeout", slow_input, slow_expected, slow_actual, slow_pass);
  const Reply recovery = http_request(parallel.port, "POST", "/v1/embeddings", cases[0].body);
  account("POST", "/v1/embeddings", recovery.status, recovery.body);
  const bool recovery_pass = recovery.status == 200 && recovery.body == serial_embed[cases[0].id].body;
  {
    J input = J::object(); input.set("request_body", cases[0].body);
    J expected = J::object(); expected.set("http_status", 200);
    expected.set("response_body_equals_serial_baseline", true);
    J actual = J::object(); actual.set("http_status", recovery.status);
    actual.set("response_body_equals_serial_baseline", recovery.body == serial_embed[cases[0].id].body);
    actual.set("elapsed_ms", recovery.elapsed_ms);
    check_record("timeout-recovery-embedding", "timeout_recovery", input, expected, actual, recovery_pass);
  }
  check_plain(health_during.elapsed_ms < 600 && props_during.elapsed_ms < 600,
              "slow readers did not block direct control requests");

  // Final metrics reconciliation.
  ::usleep(150 * 1000);
  const Reply final_metrics = http_request(parallel.port, "GET", "/metrics");
  const MetricsSnapshot m1 = parse_metrics(final_metrics.body);
  write_file(evdir + "/t09a-concurrency-isolation.metrics-final.prom", final_metrics.body);
  const std::string parallel_log_text = read_file(parallel_log);
  int slow_header_log_count = 0;
  int slow_body_log_count = 0;
  {
    std::istringstream lines(parallel_log_text);
    std::string line;
    while (std::getline(lines, line)) {
      if (line.find("http_server: connection timeout phase=request_headers timeout_s=1") != std::string::npos) {
        ++slow_header_log_count;
      } else if (line.find("http_server: connection timeout phase=request_body timeout_s=1") != std::string::npos) {
        ++slow_body_log_count;
      }
    }
  }
  check_plain(final_metrics.status == 200 && m1.metrics_endpoint_absent,
              "final /metrics is valid and excludes /metrics scrapes from request series");

  std::printf("\n[final metrics ledger reconciliation]\n");
  const int expected_emb_200 = 18 + (image_available ? 2 : 0) + 1 + 1;
  const int expected_emb_400 = 6;
  const int expected_emb_total = expected_emb_200 + expected_emb_400;
  auto delta = [](double a, double b) { return a - b; };
  const double d_emb200 = delta(m1.emb_200, m0.emb_200);
  const double d_emb400 = delta(m1.emb_400, m0.emb_400);
  const double d_prompt = delta(m1.prompt_tokens, m0.prompt_tokens);
  const double d_total = delta(m1.total_tokens, m0.total_tokens);
  const double d_hist_count = delta(m1.emb_hist_count, m0.emb_hist_count);
  const double d_hist_inf = delta(m1.emb_hist_inf, m0.emb_hist_inf);
  const double d_hist_sum = delta(m1.emb_hist_sum, m0.emb_hist_sum);
  const int emb200_in_ledger = http_counts["/v1/embeddings|POST|200"];
  const int emb400_in_ledger = http_counts["/v1/embeddings|POST|400"];
  const bool ledger_match = emb200_in_ledger == expected_emb_200 && emb400_in_ledger == expected_emb_400 &&
                            d_emb200 == static_cast<double>(expected_emb_200) &&
                            d_emb400 == static_cast<double>(expected_emb_400) &&
                            d_prompt == static_cast<double>(ledger_prompt_tokens) &&
                            d_total == static_cast<double>(ledger_total_tokens) &&
                            d_hist_count == static_cast<double>(expected_emb_total) &&
                            d_hist_inf == static_cast<double>(expected_emb_total) && d_hist_sum > 0.0;
  J expected_ledger = J::object();
  expected_ledger.set("embedding_200_count", expected_emb_200);
  expected_ledger.set("embedding_400_count", expected_emb_400);
  expected_ledger.set("embedding_histogram_count", expected_emb_total);
  expected_ledger.set("prompt_tokens", ledger_prompt_tokens);
  expected_ledger.set("total_tokens", ledger_total_tokens);
  expected_ledger.set("in_flight", 0); expected_ledger.set("queue_depth", 0);
  J actual_ledger = J::object();
  actual_ledger.set("embedding_200_delta", d_emb200);
  actual_ledger.set("embedding_400_delta", d_emb400);
  actual_ledger.set("embedding_histogram_count_delta", d_hist_count);
  actual_ledger.set("embedding_histogram_inf_delta", d_hist_inf);
  actual_ledger.set("embedding_histogram_sum_delta", d_hist_sum);
  actual_ledger.set("prompt_tokens_delta", d_prompt);
  actual_ledger.set("total_tokens_delta", d_total);
  actual_ledger.set("in_flight_final", m1.in_flight); actual_ledger.set("queue_depth_final", m1.queue_depth);
  actual_ledger.set("ledger_embedding_200", emb200_in_ledger);
  actual_ledger.set("ledger_embedding_400", emb400_in_ledger);
  check_record("final-metrics-embedding-ledger", "metrics_reconciliation", J::object(), expected_ledger,
               actual_ledger, ledger_match);
  std::printf("     ledger: emb200=%d emb400=%d hist_count=%.0f inf=%.0f sum_delta=%.9f prompt=%lld total=%lld "
              "in_flight=%.0f queue_depth=%.0f emb200_delta=%.0f emb400_delta=%.0f prompt_delta=%.0f total_delta=%.0f\n",
              emb200_in_ledger, emb400_in_ledger, d_hist_count, d_hist_inf, d_hist_sum, ledger_prompt_tokens,
              ledger_total_tokens, m1.in_flight, m1.queue_depth, d_emb200, d_emb400, d_prompt, d_total);
  const bool drained_match = m1.in_flight == 0.0 && m1.queue_depth == 0.0;
  check_plain(drained_match, "final metrics gauges drain to in_flight=0 and queue_depth=0");
  check_plain(m1.health_200 >= 3 && m1.props_200 >= 3 && m1.tokenize_200 >= 2 && m1.detokenize_200 >= 2,
              "control endpoint counters include concurrent and timeout-phase probes");
  check_plain(d_hist_inf == static_cast<double>(expected_emb_total) && d_hist_sum > 0.0,
              "embedding duration histogram count/+Inf/sum cover all concurrent and rejected requests");
  check_plain(slow_header_log_count == 1 && slow_body_log_count == 1,
              "parallel service log records one slow-header and one slow-body timeout closure (found " +
                  std::to_string(slow_header_log_count) + "/" + std::to_string(slow_body_log_count) + ")");

  {
    const int status = stop_service(parallel);
    check_plain(exited_ok(status), "parallel service shuts down cleanly on SIGTERM (exit 0)");
    report.set("parallel_shutdown_exit_code", exit_code(status));
  }
  int vision_lazy_load_log_count = 0;
  int bucket_lazy_load_log_count = 0;
  {
    const std::string finished_log = read_file(parallel_log);
    std::istringstream lines(finished_log);
    std::string line;
    while (std::getline(lines, line)) {
      if (line.find("gemma vision tower ready: state=lazy-loaded") != std::string::npos) {
        ++vision_lazy_load_log_count;
      } else if (line.find("gemma text bucket lazy-loaded: state=loaded") != std::string::npos) {
        ++bucket_lazy_load_log_count;
      }
    }
  }
  check_plain(vision_lazy_load_log_count == 1 && bucket_lazy_load_log_count == 1,
              "concurrent first image requests lazily loaded the vision tower and 512-token bucket exactly once");
  {
    J loads = J::object();
    loads.set("vision_tower_lazy_loads", vision_lazy_load_log_count);
    loads.set("text_bucket_lazy_loads", bucket_lazy_load_log_count);
    report.set("concurrent_first_use_lazy_loads", std::move(loads));
  }

  {
    // Build the complete record list explicitly.
    J records = J::array();
    for (const J &record : g_records) records.push(record);
    report.set("records", std::move(records));
  }
  {
    J baseline = J::object();
    for (const EmbedCase &c : cases) {
      J entry = J::object();
      entry.set("dimension", serial_info[c.id].dimension);
      entry.set("prompt_tokens", serial_info[c.id].prompt_tokens);
      entry.set("total_tokens", serial_info[c.id].total_tokens);
      entry.set("l2_norm", serial_info[c.id].l2_norm);
      entry.set("response_body", serial_embed[c.id].body);
      baseline.set(c.id, std::move(entry));
    }
    report.set("serial_baseline_embeddings", std::move(baseline));
  }
  {
    J mixed = J::object();
    mixed.set("requests", static_cast<long long>(jobs.size()));
    mixed.set("metrics_scrapes", mixed_scrapes.load());
    mixed.set("max_in_flight", mixed_max_in_flight.load());
    mixed.set("max_queue_depth", mixed_max_queue_depth.load());
    mixed.set("non_idle_samples", mixed_positive_samples.load());
    J samples = J::array();
    for (const auto &[in_flight, queued] : mixed_gauge_samples) {
      J s = J::object(); s.set("in_flight", in_flight); s.set("queue_depth", queued); samples.push(std::move(s));
    }
    mixed.set("samples", std::move(samples));
    report.set("mixed_phase", std::move(mixed));
  }
  {
    J ledger = J::object();
    J counts = J::object();
    for (const auto &[key, count] : http_counts) counts.set(key, count);
    ledger.set("expected_http_counts", std::move(counts));
    ledger.set("expected_prompt_tokens", ledger_prompt_tokens);
    ledger.set("expected_total_tokens", ledger_total_tokens);
    report.set("ledger", std::move(ledger));
  }
  {
    J m = J::object();
    m.set("m0_in_flight", m0.in_flight); m.set("m0_queue_depth", m0.queue_depth);
    m.set("m0_embedding_200", m0.emb_200); m.set("m0_embedding_400", m0.emb_400);
    m.set("final_embedding_200", m1.emb_200); m.set("final_embedding_400", m1.emb_400);
    m.set("final_prompt_tokens", m1.prompt_tokens); m.set("final_total_tokens", m1.total_tokens);
    m.set("final_in_flight", m1.in_flight); m.set("final_queue_depth", m1.queue_depth);
    m.set("final_histogram_count", m1.emb_hist_count); m.set("final_histogram_inf", m1.emb_hist_inf);
    m.set("final_histogram_sum", m1.emb_hist_sum);
    report.set("metrics_summary", std::move(m));
  }
  {
    J closures = J::object();
    closures.set("slow_header", slow_header_log_count);
    closures.set("slow_body", slow_body_log_count);
    report.set("slow_reader_log_closures", std::move(closures));
  }
  {
    J logs = J::object();
    logs.set("serial_service", serial_log);
    logs.set("parallel_service", parallel_log);
    report.set("service_logs", std::move(logs));
  }
  report.set("checks", g_checks);
  report.set("failures", g_failures);
  report.set("verdict", g_failures == 0 ? "PASS" : "FAIL");
  if (!evidence_path.empty()) {
    write_file(evidence_path, report.dump(2) + "\n");
    std::printf("\nwrote evidence JSON: %s\n", evidence_path.c_str());
  }
  std::printf("\nconcurrency_blackbox_tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
