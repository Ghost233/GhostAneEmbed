// Black-box acceptance tests for optional runtime metrics (T11 / issue #13).
// Drives the real ghost-ane-embed service process over its public CLI and HTTP
// interface against the read-only EmbeddingGemma 2 Core ML package, reusing a
// compiled Core ML cache directory when one is provided. Every assertion records
// input, expected and actual evidence; setting GHOSTANE_TEST_EVIDENCE_JSON and
// GHOSTANE_TEST_EVIDENCE_DIR stores machine-readable results, raw /metrics
// scrapes and service logs for docs/evidence/t11-optional-metrics.*.

#include <arpa/inet.h>
#include <fcntl.h>
#include <libproc.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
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
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "json_dom.h"

extern char **environ;

namespace {

int g_checks = 0;
int g_failures = 0;

struct Record {
  std::string id;
  std::string title;
  std::string input;
  std::string expected;
  std::string actual;
  bool pass = false;
};

std::vector<Record> g_records;

struct PsCompare {
  std::string stage;
  std::uint64_t metric_rss_bytes = 0;
  std::uint64_t metric_footprint_bytes = 0;
  std::uint64_t ps_rss_kib = 0;
  std::uint64_t ps_rss_bytes = 0;
  std::string external_source;
  std::uint64_t external_footprint_bytes = 0;
  double ratio = 0.0;
  double footprint_ratio = 0.0;
  bool pass = false;
};
std::vector<PsCompare> g_ps_compares;

std::string evidence_dir() {
  const char *dir = std::getenv("GHOSTANE_TEST_EVIDENCE_DIR");
  return dir != nullptr ? std::string(dir) : std::string();
}

void make_dirs(const std::string &path) {
  if (path.empty()) return;
  std::string current;
  for (const char c : path) {
    current.push_back(c);
    if (c == '/' && current.size() > 1) ::mkdir(current.c_str(), 0700);
  }
  ::mkdir(current.c_str(), 0700);
}

bool write_text(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  return static_cast<bool>(out);
}

bool save_evidence_file(const std::string &name, const std::string &content) {
  const std::string dir = evidence_dir();
  if (dir.empty()) return true;
  make_dirs(dir);
  return write_text(dir + "/" + name, content);
}

void expect(const std::string &id, const std::string &title, const std::string &input,
            const std::string &expected, const std::string &actual, bool pass) {
  ++g_checks;
  if (!pass) ++g_failures;
  std::printf("%s %-15s %s\n", pass ? "ok  " : "FAIL", id.c_str(), title.c_str());
  std::printf("     input:    %s\n     expected: %s\n     actual:   %s\n", input.c_str(), expected.c_str(),
              actual.c_str());
  g_records.push_back(Record{id, title, input, expected, actual, pass});
}

std::string fmt_double(double value, int precision = 6) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.*f", precision, value);
  return buffer;
}

std::string fmt_ratio(double value) { return fmt_double(value, 4); }

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-metrics-test-XXXXXX";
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

int stop_child(Child &child, int timeout_ms = 20000) {
  if (child.pid <= 0) return -1;
  ::kill(child.pid, SIGTERM);
  const int status = wait_for_exit(child.pid, timeout_ms);
  child.pid = -1;
  return status;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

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

struct HttpResult {
  bool connected = false;
  int status = 0;
  std::string content_type;
  std::string body;
};

HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{300, 0};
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
      std::size_t start = header.find("\r\n");
      while (start != std::string::npos) {
        start += 2;
        const std::size_t end = header.find("\r\n", start);
        const std::string line = header.substr(start, end == std::string::npos ? std::string::npos : end - start);
        const std::size_t colon = line.find(':');
        if (colon != std::string::npos) {
          std::string name = line.substr(0, colon);
          for (char &c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          if (name == "content-type") {
            std::string value = line.substr(colon + 1);
            while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) value.erase(value.begin());
            while (!value.empty() && (value.back() == ' ' || value.back() == '\r')) value.pop_back();
            result.content_type = value;
          }
        }
        if (end == std::string::npos) break;
        start = end;
      }
      result.body = raw.substr(header_end + 4);
    }
  }
  ::close(fd);
  return result;
}

HttpResult get(std::uint16_t port, const std::string &path) { return http_request(port, "GET", path, ""); }
HttpResult post_json(std::uint16_t port, const std::string &path, const std::string &body) {
  return http_request(port, "POST", path, body);
}

struct Service {
  Child child;
  std::uint16_t port = 0;
};

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir,
                      const std::vector<std::string> &extra_args) {
  Service service;
  service.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                   std::to_string(service.port), "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir));
  return service;
}

bool wait_ready(Service &service, int timeout_ms) {
  int remaining = timeout_ms;
  while (remaining > 0) {
    const HttpResult health = get(service.port, "/health");
    if (health.status == 200 && has(health.body, "ok")) return true;
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(20 * 1000);
    remaining -= 20;
  }
  return false;
}

bool cleanup_service(Service &service, const std::string &log_name, bool *clean_exit) {
  const std::string output = read_file(service.child.output_path);
  save_evidence_file(log_name, output);
  const int status = stop_child(service.child);
  if (clean_exit) *clean_exit = exited_ok(status);
  ::unlink(service.child.output_path.c_str());
  return exited_ok(status);
}

struct EmbedReply {
  int status = 0;
  std::string body;
  std::int64_t prompt_tokens = -1;
  std::int64_t total_tokens = -1;
  std::size_t dimensions = 0;
  bool finite = true;
  double l2_norm = 0.0;
};

EmbedReply embed(HttpResult http) {
  EmbedReply reply;
  reply.status = http.status;
  reply.body = http.body;
  if (http.status != 200) return reply;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root) return reply;
  const auto *usage = root->find("usage");
  if (usage != nullptr) {
    if (const auto *p = usage->find("prompt_tokens"); p && p->number_is_integer) reply.prompt_tokens = p->integer;
    if (const auto *t = usage->find("total_tokens"); t && t->number_is_integer) reply.total_tokens = t->integer;
  }
  const auto *data = root->find("data");
  if (data != nullptr && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1) {
    const auto *embedding = data->array[0].find("embedding");
    if (embedding != nullptr && embedding->type == ghostane::json::Value::Type::Array) {
      reply.dimensions = embedding->array.size();
      for (const auto &item : embedding->array) {
        if (item.type != ghostane::json::Value::Type::Number || !std::isfinite(item.number)) {
          reply.finite = false;
          continue;
        }
        reply.l2_norm += item.number * item.number;
      }
      reply.l2_norm = std::sqrt(reply.l2_norm);
    }
  }
  return reply;
}

std::string sample_token(const std::string &text, const std::string &sample) {
  const std::string prefix = sample + " ";
  std::size_t start = 0;
  while (start < text.size()) {
    std::size_t end = text.find('\n', start);
    if (end == std::string::npos) end = text.size();
    if (text.compare(start, prefix.size(), prefix) == 0) {
      return text.substr(start + prefix.size(), end - start - prefix.size());
    }
    start = end + 1;
  }
  return "";
}

double metric_or_zero(const std::string &text, const std::string &sample) {
  const std::string token = sample_token(text, sample);
  if (token.empty()) return 0.0;
  return std::strtod(token.c_str(), nullptr);
}

std::string sample_text(const std::string &text, const std::string &sample) {
  const std::string token = sample_token(text, sample);
  return token.empty() ? std::string("<absent>") : token;
}

struct EmbedMetrics {
  double req200 = 0.0;
  double req400 = 0.0;
  double req501 = 0.0;
  double req503 = 0.0;
  double hist_count = 0.0;
  double hist_sum = 0.0;
  double hist_inf = 0.0;
  double prompt_tokens = 0.0;
  double total_tokens = 0.0;
  double in_flight = 0.0;
  double queue_depth = 0.0;
};

EmbedMetrics parse_embed_metrics(const std::string &text) {
  EmbedMetrics m;
  m.req200 = metric_or_zero(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"}");
  m.req400 = metric_or_zero(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"400\"}");
  m.req501 = metric_or_zero(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"501\"}");
  m.req503 = metric_or_zero(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"503\"}");
  m.hist_count = metric_or_zero(text, "ghostane_http_request_duration_seconds_count{endpoint=\"/v1/embeddings\"}");
  m.hist_sum = metric_or_zero(text, "ghostane_http_request_duration_seconds_sum{endpoint=\"/v1/embeddings\"}");
  m.hist_inf = metric_or_zero(text, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"+Inf\"}");
  m.prompt_tokens = metric_or_zero(text, "ghostane_embedding_prompt_tokens_total");
  m.total_tokens = metric_or_zero(text, "ghostane_embedding_total_tokens_total");
  m.in_flight = metric_or_zero(text, "ghostane_requests_in_flight");
  m.queue_depth = metric_or_zero(text, "ghostane_request_queue_depth");
  return m;
}

bool scrape(Service &service, std::string *raw, HttpResult *result) {
  const HttpResult response = get(service.port, "/metrics");
  if (result) *result = response;
  if (raw) *raw = response.body;
  return response.connected;
}

bool external_ps_rss(pid_t pid, std::uint64_t *kib, std::uint64_t *bytes) {
  const std::string command = "( /bin/ps -o rss= -p " + std::to_string(static_cast<long long>(pid)) + " ) 2>/dev/null";
  FILE *pipe = ::popen(command.c_str(), "r");
  if (pipe == nullptr) return false;
  char buffer[128] = {0};
  const bool read = std::fgets(buffer, sizeof(buffer), pipe) != nullptr;
  const int status = ::pclose(pipe);
  if (!read || status != 0) return false;
  char *end = nullptr;
  const unsigned long long value = std::strtoull(buffer, &end, 10);
  if (end == buffer || value == 0) return false;
  *kib = value;
  *bytes = static_cast<std::uint64_t>(value) * 1024ull;
  return true;
}

bool rss_matches_ps(std::uint64_t metric, std::uint64_t external) {
  if (metric == 0 || external == 0) return false;
  const std::uint64_t diff = metric > external ? metric - external : external - metric;
  const std::uint64_t tolerance = std::max<std::uint64_t>(external / 4, 64ull << 20);
  return diff <= tolerance && metric >= external / 2 && metric <= external * 2;
}

struct ExternalMemory {
  bool rss_ok = false;
  std::uint64_t rss_kib = 0;
  std::uint64_t rss_bytes = 0;
  bool footprint_ok = false;
  std::uint64_t footprint_bytes = 0;
  std::string source;
};

// Independent host observation of the child process. The primary external
// observables are ps -o rss= and libproc proc_pid_rusage; ps is a setuid tool
// that some restricted sandboxes deny with EPERM, so the test falls back to
// libproc (kernel rusage for the child pid, still independent of the service's
// own mach_task_basic_info reading) and records which source was used.
ExternalMemory external_memory_observation(pid_t pid) {
  ExternalMemory memory;
  std::uint64_t kib = 0;
  std::uint64_t bytes = 0;
  if (external_ps_rss(pid, &kib, &bytes)) {
    memory.rss_ok = true;
    memory.rss_kib = kib;
    memory.rss_bytes = bytes;
    memory.source = "ps -o rss=";
  }
  rusage_info_v0 rusage{};
  if (::proc_pid_rusage(pid, RUSAGE_INFO_V0, reinterpret_cast<rusage_info_t *>(&rusage)) == 0) {
    if (!memory.rss_ok && rusage.ri_resident_size > 0) {
      memory.rss_ok = true;
      memory.rss_bytes = rusage.ri_resident_size;
      memory.rss_kib = rusage.ri_resident_size / 1024;
      memory.source = "libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)";
    }
    if (rusage.ri_phys_footprint > 0) {
      memory.footprint_ok = true;
      memory.footprint_bytes = rusage.ri_phys_footprint;
    }
  }
  return memory;
}

std::string filter_volatile_memory(const std::string &text) {
  std::string out;
  std::size_t start = 0;
  while (start < text.size()) {
    std::size_t end = text.find('\n', start);
    if (end == std::string::npos) end = text.size();
    const std::string line = text.substr(start, end - start);
    if (line.rfind("ghostane_process_resident_memory_bytes ", 0) != 0 &&
        line.rfind("ghostane_process_physical_footprint_bytes ", 0) != 0) {
      out += line;
      out.push_back('\n');
    }
    start = end + 1;
  }
  return out;
}

bool ps_cross_check(Service &service, const std::string &stage, const std::string &metrics,
                    const std::string &id) {
  const double metric_rss_d = metric_or_zero(metrics, "ghostane_process_resident_memory_bytes");
  const double footprint_d = metric_or_zero(metrics, "ghostane_process_physical_footprint_bytes");
  const std::uint64_t metric_rss = metric_rss_d > 0 ? static_cast<std::uint64_t>(metric_rss_d) : 0;
  const std::uint64_t metric_footprint = footprint_d > 0 ? static_cast<std::uint64_t>(footprint_d) : 0;
  const ExternalMemory external = external_memory_observation(service.child.pid);
  const double ratio = external.rss_ok && external.rss_bytes > 0
                           ? static_cast<double>(metric_rss) / static_cast<double>(external.rss_bytes)
                           : 0.0;
  const double footprint_ratio = external.footprint_ok && external.footprint_bytes > 0
                                     ? static_cast<double>(metric_footprint) /
                                           static_cast<double>(external.footprint_bytes)
                                     : 0.0;
  const bool pass = metric_rss > 0 && metric_footprint > 0 && external.rss_ok && external.footprint_ok &&
                    rss_matches_ps(metric_rss, external.rss_bytes) &&
                    rss_matches_ps(metric_footprint, external.footprint_bytes);
  PsCompare compare{stage, metric_rss, metric_footprint, external.rss_kib, external.rss_bytes, external.source,
                    external.footprint_bytes, ratio, footprint_ratio, pass};
  g_ps_compares.push_back(compare);
  const std::string actual = "metric ghostane_process_resident_memory_bytes=" + std::to_string(metric_rss) +
                             " bytes; physical_footprint=" + std::to_string(metric_footprint) +
                             " bytes; external source=" + (external.source.empty() ? "<failed>" : external.source) +
                             " rss=" + std::to_string(external.rss_kib) + " KiB (" +
                             std::to_string(external.rss_bytes) + " bytes), external_footprint=" +
                             std::to_string(external.footprint_bytes) + " bytes; rss_ratio=" + fmt_ratio(ratio) +
                             "; footprint_ratio=" + fmt_ratio(footprint_ratio);
  expect(id, "process RSS and footprint gauges match independent external OS observation (" + stage + ")",
         "real service pid " + std::to_string(service.child.pid) + " at " + stage +
             "; GET /metrics gauges vs external ps -o rss= (when permitted) and libproc proc_pid_rusage",
         "both > 0 and within max(25%, 64 MiB); same order of magnitude", actual, pass);
  return pass;
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 4) {
    std::fprintf(stderr, "usage: metrics_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <image-fixture-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string image_dir = argv[3];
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

  const std::string cache_dir_env = [] {
    const char *dir = std::getenv("GHOSTANE_TEST_CACHE_DIR");
    return (dir != nullptr && *dir != '\0') ? std::string(dir) : std::string();
  }();
  const std::string cache_dir = cache_dir_env.empty() ? make_temp_dir("ghostane-t11-cache") : cache_dir_env;
  make_dirs(cache_dir);
  const std::string home_env = [] {
    const char *dir = std::getenv("GHOSTANE_TEST_HOME");
    return (dir != nullptr && *dir != '\0') ? std::string(dir) : std::string();
  }();
  const std::string test_home = home_env.empty() ? make_temp_dir("ghostane-t11-home") : home_env;
  const std::string test_tmp = test_home + "/tmp";
  make_dirs(test_home + "/Library/Caches");
  make_dirs(test_tmp);
  const std::string image_path = image_dir + "/vision_gradient_96x96.png";
  const bool image_available = ::access(image_path.c_str(), R_OK) == 0;

  const Capture version = run_capture(exe, {"--version"});
  const std::string runtime_version = [&version] {
    std::string value = version.output;
    while (!value.empty() && (value.back() == '\n' || value.back() == '\r')) value.pop_back();
    return value;
  }();
  save_evidence_file("t11-optional-metrics.version.txt", version.output);

  std::printf("\n[CLI --metrics]\n");
  {
    const Capture help = run_capture(exe, {"--help"});
    save_evidence_file("t11-optional-metrics.help.txt", help.output);
    const bool pass = exited_ok(help.status) && has(help.output, "--metrics") && has(help.output, "Prometheus") &&
                      has(help.output, "GET /metrics") && has(help.output, "default: disabled") &&
                      has(help.output, "version=0.0.4");
    expect("T11-CLI-01", "--help documents --metrics, disabled default and Prometheus format",
           "ghost-ane-embed --help",
           "exit 0; contains --metrics, Prometheus, GET /metrics, default: disabled, version=0.0.4",
           "exit=" + std::to_string(help.status) + "; mentions --metrics=" + (has(help.output, "--metrics") ? "yes" : "no") +
               "; Prometheus=" + (has(help.output, "Prometheus") ? "yes" : "no") +
               "; version=0.0.4=" + (has(help.output, "version=0.0.4") ? "yes" : "no"),
           pass);
  }
  {
    const Capture captured = run_capture(exe, {"--metrics", "--self-check", "-m", model_dir});
    const bool pass = captured.status != -1 && WIFEXITED(captured.status) && WEXITSTATUS(captured.status) == 2 &&
                      has(captured.output, "--metrics") && has(captured.output, "serving mode");
    expect("T11-CLI-02", "--metrics rejected outside serving mode",
           "--metrics --self-check -m <model-dir>",
           "exit code 2; stderr names --metrics and serving mode",
           "exit=" + std::to_string(WIFEXITED(captured.status) ? WEXITSTATUS(captured.status) : -1) +
               "; output=" + captured.output.substr(0, 160),
           pass);
  }

  // -----------------------------------------------------------------------
  // Service without --metrics: /metrics is disabled (404) and inference works.
  // -----------------------------------------------------------------------
  std::printf("\n[service without --metrics]\n");
  {
    Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {});
    const bool ready = wait_ready(service, 240000);
    expect("T11-OFF-01", "service starts and becomes ready without --metrics",
           "ghost-ane-embed -m <dir> --cache-dir <dir> (no --metrics)", "GET /health returns 200 ok",
           ready ? "GET /health 200 ok" : "service did not become ready", ready);
    if (!ready) {
      bool clean = false;
      cleanup_service(service, "t11-optional-metrics.service-disabled.log", &clean);
      std::printf("\n%d checks, %d failures (aborted: disabled service not ready)\n", g_checks, g_failures);
      return 1;
    }
    const HttpResult metrics = get(service.port, "/metrics");
    save_evidence_file("t11-optional-metrics.metrics-disabled-404.txt",
                       "status=" + std::to_string(metrics.status) + "\ncontent-type=" + metrics.content_type +
                           "\nbody=" + metrics.body);
    const bool pass = metrics.status == 404 && has(metrics.body, "--metrics") && has(metrics.body, "disabled") &&
                      has(metrics.body, "\"error\"") && !has(metrics.body, "# HELP") && !has(metrics.body, "ghostane_");
    expect("T11-OFF-02", "GET /metrics is 404 and explains --metrics is disabled",
           "GET /metrics on service started WITHOUT --metrics",
           "HTTP 404, JSON error explicitly mentioning --metrics and disabled state; no metric samples", 
           "status=" + std::to_string(metrics.status) + "; content-type=" + metrics.content_type + "; body=" + metrics.body,
           pass);
    const EmbedReply reply = embed(post_json(service.port, "/v1/embeddings", "{\"input\":\"hello world\"}"));
    const bool embed_pass = reply.status == 200 && reply.dimensions == 768 && reply.finite &&
                           reply.prompt_tokens > 0 && reply.prompt_tokens == reply.total_tokens;
    expect("T11-OFF-03", "embedding inference remains available with metrics disabled",
           "POST /v1/embeddings {\"input\":\"hello world\"} on service without --metrics",
           "HTTP 200, 768 finite dimensions, positive equal prompt/total usage",
           "status=" + std::to_string(reply.status) + "; dimensions=" + std::to_string(reply.dimensions) +
               "; finite=" + std::string(reply.finite ? "yes" : "no") + "; prompt_tokens=" +
               std::to_string(reply.prompt_tokens) + "; total_tokens=" + std::to_string(reply.total_tokens),
           embed_pass);
    const HttpResult metrics_after = get(service.port, "/metrics");
    const bool still_disabled =
        metrics_after.status == 404 && has(metrics_after.body, "--metrics") && has(metrics_after.body, "disabled");
    expect("T11-OFF-04", "/metrics stays disabled after an embedding request",
           "GET /metrics after one real POST /v1/embeddings on service without --metrics",
           "HTTP 404 with --metrics diagnostic; never enabled implicitly by traffic",
           "status=" + std::to_string(metrics_after.status) + "; body=" + metrics_after.body, still_disabled);
    bool clean = false;
    cleanup_service(service, "t11-optional-metrics.service-disabled.log", &clean);
    expect("T11-OFF-05", "disabled-metrics service shuts down cleanly on SIGTERM", "SIGTERM to service without --metrics",
           "exit code 0 and service log saved", clean ? "exit 0" : "non-zero or signalled exit", clean);
  }

  // -----------------------------------------------------------------------
  // Service with --metrics: scrape, drive real requests, verify deltas.
  // -----------------------------------------------------------------------
  std::printf("\n[service with --metrics]\n");
  Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {"--metrics"});
  const bool ready = wait_ready(service, 240000);
  expect("T11-ON-01", "service starts and becomes ready with --metrics",
         "ghost-ane-embed -m <dir> --cache-dir <dir> --metrics", "GET /health returns 200 ok",
         ready ? "GET /health 200 ok" : "service did not become ready", ready);
  if (!ready) {
    bool clean = false;
    cleanup_service(service, "t11-optional-metrics.service-enabled.log", &clean);
    std::printf("\n%d checks, %d failures (aborted: enabled service not ready)\n", g_checks, g_failures);
    return 1;
  }

  const HttpResult props = get(service.port, "/props");
  ghostane::Json model_metadata = ghostane::Json::object();
  if (const auto parsed = ghostane::json::parse(props.body, nullptr); parsed.has_value()) {
    for (const char *key : {"model", "profile", "compute_units", "requested_quant", "source_dtype",
                            "effective_profile", "normalization", "weight_source_sha256", "context_length",
                            "output_dimensions"}) {
      const auto *value = parsed->find(key);
      if (value == nullptr) continue;
      if (value->type == ghostane::json::Value::Type::String) {
        model_metadata.set(key, ghostane::Json(value->string));
      } else if (value->type == ghostane::json::Value::Type::Number) {
        model_metadata.set(key, ghostane::Json(value->number));
      }
    }
    const auto *modalities = parsed->find("modalities");
    if (modalities != nullptr && modalities->type == ghostane::json::Value::Type::Array) {
      ghostane::Json list = ghostane::Json::array();
      for (const auto &entry : modalities->array) {
        if (entry.type == ghostane::json::Value::Type::String) list.push(ghostane::Json(entry.string));
      }
      model_metadata.set("modalities", list);
    }
  }
  const bool vision_declared = has(props.body, "\"image\"");

  // Baseline scrape.
  std::string baseline;
  HttpResult baseline_http;
  scrape(service, &baseline, &baseline_http);
  save_evidence_file("t11-optional-metrics.metrics-baseline.prom", baseline);
  {
    const bool pass = baseline_http.status == 200 &&
                      baseline_http.content_type == "text/plain; version=0.0.4; charset=utf-8" &&
                      !baseline.empty() && baseline.back() == '\n';
    expect("T11-ON-02", "enabled GET /metrics returns Prometheus 0.0.4 text format",
           "GET /metrics on ready service started WITH --metrics",
           "HTTP 200; Content-Type exactly text/plain; version=0.0.4; charset=utf-8; non-empty body ending in newline",
           "status=" + std::to_string(baseline_http.status) + "; content-type=" + baseline_http.content_type +
               "; bytes=" + std::to_string(baseline.size()) + "; trailing-newline=" +
               std::string(!baseline.empty() && baseline.back() == '\n' ? "yes" : "no"),
           pass);
  }
  {
    const std::vector<std::pair<std::string, std::string>> families = {
        {"ghostane_http_requests_total", "counter"},
        {"ghostane_http_request_duration_seconds", "histogram"},
        {"ghostane_embedding_prompt_tokens_total", "counter"},
        {"ghostane_embedding_total_tokens_total", "counter"},
        {"ghostane_requests_in_flight", "gauge"},
        {"ghostane_request_queue_depth", "gauge"},
        {"ghostane_process_resident_memory_bytes", "gauge"},
        {"ghostane_process_physical_footprint_bytes", "gauge"},
        {"ghostane_modality_tower_loaded", "gauge"},
        {"ghostane_modality_tower_info", "gauge"},
        {"ghostane_modality_tower_memory_bytes", "gauge"},
        {"ghostane_modality_tower_process_rss_bytes", "gauge"}};
    std::string missing;
    for (const auto &family : families) {
      if (!has(baseline, "# HELP " + family.first + " ") ||
          !has(baseline, "# TYPE " + family.first + " " + family.second + "\n")) {
        missing += family.first + " ";
      }
    }
    expect("T11-ON-03", "baseline exposition declares every required metric family",
           "GET /metrics baseline text",
           "HELP and TYPE lines present for 12 families (HTTP requests, duration histogram, prompt/total tokens, "
           "in-flight, queue depth, RSS, footprint, across 4 modality tower families)",
           missing.empty() ? "all 12 families present with HELP and TYPE" : "missing: " + missing, missing.empty());
  }
  const EmbedMetrics base = parse_embed_metrics(baseline);
  {
    const double baseline_count =
        metric_or_zero(baseline, "ghostane_http_request_duration_seconds_count{endpoint=\"/v1/embeddings\"}");
    const double baseline_inf =
        metric_or_zero(baseline, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"+Inf\"}");
    const bool pass = base.req200 == 0 && base.req400 == 0 && base.prompt_tokens == 0 && base.total_tokens == 0 &&
                      base.hist_count == 0 && base.hist_sum == 0 && base.hist_inf == 0 && base.in_flight == 0 &&
                      base.queue_depth == 0 && baseline_count == 0 && baseline_inf == 0;
    expect("T11-ON-04", "baseline runtime counters, histogram and queue gauges are zero before real traffic",
           "GET /metrics immediately after readiness, before any /v1/embeddings request",
           "embedding 200 count=0, 400 count=0, prompt tokens=0, total tokens=0, histogram count/sum/+Inf=0, "
           "in_flight=0, queue_depth=0",
           "200=" + fmt_double(base.req200, 0) + "; 400=" + fmt_double(base.req400, 0) + "; prompt=" +
               fmt_double(base.prompt_tokens, 0) + "; total=" + fmt_double(base.total_tokens, 0) + "; hist_count=" +
               fmt_double(base.hist_count, 0) + "; hist_sum=" + fmt_double(base.hist_sum, 9) + "; hist_inf=" +
               fmt_double(base.hist_inf, 0) + "; in_flight=" + fmt_double(base.in_flight, 0) + "; queue_depth=" +
               fmt_double(base.queue_depth, 0),
           pass);
  }
  {
    const double loaded = metric_or_zero(baseline, "ghostane_modality_tower_loaded{tower=\"text\"}");
    const std::string info_token = sample_text(baseline, "ghostane_modality_tower_info{tower=\"text\",state=\"loaded\",available=\"yes\"}");
    const double tower_rss = metric_or_zero(baseline, "ghostane_modality_tower_process_rss_bytes{tower=\"text\"}");
    const bool pass = loaded == 1 && info_token == "1" && tower_rss > 0;
    expect("T11-ON-05", "modality tower observation reports the loaded text tower and its process RSS sample",
           "GET /metrics baseline; startup log reports text tower loaded",
           "ghostane_modality_tower_loaded{tower=\"text\"}=1, info{tower=\"text\",state=\"loaded\",available=\"yes\"}=1, "
           "ghostane_modality_tower_process_rss_bytes{tower=\"text\"}>0",
           "loaded=" + fmt_double(loaded, 0) + "; info=" + info_token + "; tower_process_rss_bytes=" +
               std::to_string(static_cast<long long>(tower_rss)),
           pass);
  }
  ps_cross_check(service, "baseline (ready, before inference)", baseline, "T11-RSS-01");

  {
    // Second consecutive scrape must not self-record as application traffic.
    const HttpResult second_http = get(service.port, "/metrics");
    const std::string stable = filter_volatile_memory(second_http.body);
    const bool equal = stable == filter_volatile_memory(baseline);
    const bool no_metrics_endpoint = second_http.body.find("endpoint=\"/metrics\"") == std::string::npos;
    const bool pass = second_http.status == 200 && equal && no_metrics_endpoint;
    expect("T11-ON-06", "/metrics scraping is not counted as application traffic and counters are stable",
           "two consecutive GET /metrics scrapes with no application request between them",
           "identical exposition apart from live process memory gauges; no endpoint=\"/metrics\" series",
           std::string("status=") + std::to_string(second_http.status) + "; stable=" + (equal ? "yes" : "no") +
               "; endpoint_metrics_absent=" + (no_metrics_endpoint ? "yes" : "no"),
           pass);
  }
  EmbedMetrics previous = base;
  double expected_prompt_total = 0.0;
  double expected_total_tokens = 0.0;
  int expected_embedding_requests = 0;
  int expected_embedding_200 = 0;
  int expected_embedding_400 = 0;
  std::int64_t text1_prompt_tokens = 0;
  std::int64_t text2_prompt_tokens = 0;
  std::int64_t multimodal_prompt_tokens = 0;
  std::string last_scraped = baseline;

  auto after_scrape = [&](const std::string &name, std::string *raw) {
    HttpResult http;
    scrape(service, raw, &http);
    save_evidence_file(name, *raw);
    last_scraped = *raw;
    return http;
  };
  auto count_actual_status = [&](int status) {
    ++expected_embedding_requests;
    if (status == 200) ++expected_embedding_200;
    if (status == 400) ++expected_embedding_400;
  };

  // --- Real text request 1 -------------------------------------------------
  std::printf("\n[real text embedding requests]\n");
  const std::string text1 = "hello world";
  {
    const EmbedReply reply = embed(post_json(service.port, "/v1/embeddings",
                                             "{\"input\":" + ghostane::json::quote(text1) + "}"));
    const bool pass = reply.status == 200 && reply.dimensions == 768 && reply.finite &&
                      std::fabs(reply.l2_norm - 1.0) < 1e-3 && reply.prompt_tokens > 0 &&
                      reply.prompt_tokens == reply.total_tokens;
    expect("T11-TEXT-01", "real text embedding succeeds and reports actual encoded tokens",
           "POST /v1/embeddings {\"input\":\"hello world\"} against ready service WITH --metrics",
           "HTTP 200; 768 finite dimensions with L2 norm ~1; usage.prompt_tokens == usage.total_tokens > 0",
           "status=" + std::to_string(reply.status) + "; dimensions=" + std::to_string(reply.dimensions) +
               "; finite=" + (reply.finite ? "yes" : "no") + "; l2_norm=" + fmt_double(reply.l2_norm, 6) +
               "; usage.prompt_tokens=" + std::to_string(reply.prompt_tokens) + "; usage.total_tokens=" +
               std::to_string(reply.total_tokens),
           pass);
    count_actual_status(reply.status);
    text1_prompt_tokens = reply.prompt_tokens;
    if (reply.status == 200 && reply.prompt_tokens > 0 && reply.total_tokens > 0) {
      expected_prompt_total += static_cast<double>(reply.prompt_tokens);
      expected_total_tokens += static_cast<double>(reply.total_tokens);
    }
    std::string raw;
    after_scrape("t11-optional-metrics.metrics-after-text1.prom", &raw);
    const EmbedMetrics now = parse_embed_metrics(raw);
    const double delta200 = now.req200 - previous.req200;
    const double delta_count = now.hist_count - previous.hist_count;
    const double delta_sum = now.hist_sum - previous.hist_sum;
    const double delta_inf = now.hist_inf - previous.hist_inf;
    const double delta_prompt = now.prompt_tokens - previous.prompt_tokens;
    const double delta_total = now.total_tokens - previous.total_tokens;
    const std::string input = "GET /metrics baseline M0 -> 1 real text POST -> scrape M1";
    expect("T11-TEXT-02", "request counter and duration histogram advance by exactly one real request",
           input, "delta embedding POST status=200 = 1; delta histogram count = 1; delta +Inf = 1; delta sum > 0",
           "delta200=" + fmt_double(delta200, 0) + "; delta_count=" + fmt_double(delta_count, 0) +
               "; delta_inf=" + fmt_double(delta_inf, 0) + "; delta_sum=" + fmt_double(delta_sum, 9),
           delta200 == 1.0 && delta_count == 1.0 && delta_inf == 1.0 && delta_sum > 0.0);
    expect("T11-TEXT-03", "actual encoded prompt/total token counters advance by response usage",
           "usage.prompt_tokens=" + std::to_string(reply.prompt_tokens) + ", usage.total_tokens=" +
               std::to_string(reply.total_tokens) + "; M0 prompt/total=" + fmt_double(previous.prompt_tokens, 0) + "/" +
               fmt_double(previous.total_tokens, 0),
           "delta prompt = " + std::to_string(reply.prompt_tokens) + "; delta total = " +
               std::to_string(reply.total_tokens),
           "delta_prompt=" + fmt_double(delta_prompt, 0) + "; delta_total=" + fmt_double(delta_total, 0),
           delta_prompt == static_cast<double>(reply.prompt_tokens) &&
               delta_total == static_cast<double>(reply.total_tokens));
    expect("T11-TEXT-04", "in-flight and queue gauges are zero after request completion",
           "M1 GET /metrics", "ghostane_requests_in_flight=0 and ghostane_request_queue_depth=0",
           "in_flight=" + fmt_double(now.in_flight, 0) + "; queue_depth=" + fmt_double(now.queue_depth, 0),
           now.in_flight == 0.0 && now.queue_depth == 0.0);
    previous = now;
  }
  ps_cross_check(service, "after first real text embedding", last_scraped, "T11-RSS-02");

  // --- Real text request 2 -------------------------------------------------
  const std::string text2 = "The quick brown fox jumps over the lazy dog.";
  EmbedReply reply2;
  {
    reply2 = embed(post_json(service.port, "/v1/embeddings",
                             "{\"input\":" + ghostane::json::quote(text2) + "}"));
    const bool pass = reply2.status == 200 && reply2.dimensions == 768 && reply2.finite &&
                      reply2.prompt_tokens > 0 && reply2.prompt_tokens == reply2.total_tokens;
    expect("T11-TEXT-05", "second real text embedding succeeds with its own encoded token count",
           "POST /v1/embeddings {\"input\":\"The quick brown fox jumps over the lazy dog.\"}",
           "HTTP 200; 768 finite dimensions; usage.prompt_tokens == usage.total_tokens > 0",
           "status=" + std::to_string(reply2.status) + "; dimensions=" + std::to_string(reply2.dimensions) +
               "; finite=" + (reply2.finite ? "yes" : "no") + "; usage.prompt_tokens=" +
               std::to_string(reply2.prompt_tokens) + "; usage.total_tokens=" + std::to_string(reply2.total_tokens),
           pass);
    count_actual_status(reply2.status);
    text2_prompt_tokens = reply2.prompt_tokens;
    if (reply2.status == 200 && reply2.prompt_tokens > 0 && reply2.total_tokens > 0) {
      expected_prompt_total += static_cast<double>(reply2.prompt_tokens);
      expected_total_tokens += static_cast<double>(reply2.total_tokens);
    }
    std::string raw;
    after_scrape("t11-optional-metrics.metrics-after-text2.prom", &raw);
    const EmbedMetrics now = parse_embed_metrics(raw);
    const double delta200 = now.req200 - previous.req200;
    const double delta_count = now.hist_count - previous.hist_count;
    const double delta_sum = now.hist_sum - previous.hist_sum;
    const double delta_prompt = now.prompt_tokens - previous.prompt_tokens;
    const double delta_total = now.total_tokens - previous.total_tokens;
    expect("T11-TEXT-06", "second request's token count differs from the first and matches usage exactly",
           "response1 usage.prompt_tokens=" + std::to_string(text1_prompt_tokens) + "; response2 usage.prompt_tokens=" +
               std::to_string(reply2.prompt_tokens) + "; M1->M2 delta",
           "delta prompt = response2 usage.prompt_tokens = delta total; different input length yields different actual "
           "token count; delta status=200 = 1; delta histogram count = 1; delta sum > 0",
           "delta_prompt=" + fmt_double(delta_prompt, 0) + "; delta_total=" + fmt_double(delta_total, 0) +
               "; delta200=" + fmt_double(delta200, 0) + "; delta_count=" + fmt_double(delta_count, 0) +
               "; delta_sum=" + fmt_double(delta_sum, 9),
           reply2.prompt_tokens != text1_prompt_tokens &&
               delta_prompt == static_cast<double>(reply2.prompt_tokens) &&
               delta_total == static_cast<double>(reply2.total_tokens) && delta200 == 1.0 &&
               delta_count == 1.0 && delta_sum > 0.0);
    expect("T11-TEXT-07", "in-flight and queue gauges remain zero after second request",
           "M1->M2 delta", "in_flight=0 and queue_depth=0",
           "in_flight=" + fmt_double(now.in_flight, 0) + "; queue_depth=" + fmt_double(now.queue_depth, 0),
           now.in_flight == 0.0 && now.queue_depth == 0.0);
    previous = now;
  }
  // --- Rejected requests ---------------------------------------------------
  std::printf("\n[rejected requests]\n");
  {
    const HttpResult unknown =
        post_json(service.port, "/v1/embeddings", "{\"input\":\"hello world\",\"bogus\":true}");
    const bool pass = unknown.status == 400 && has(unknown.body, "\"error\"");
    expect("T11-REJ-01", "unknown request field is rejected with HTTP 400",
           "POST /v1/embeddings {\"input\":\"hello world\",\"bogus\":true}",
           "HTTP 400 JSON error; request never reaches backend encoding",
           "status=" + std::to_string(unknown.status) + "; body=" + unknown.body, pass);
    count_actual_status(unknown.status);
  }
  {
    const HttpResult remote = post_json(
        service.port, "/v1/embeddings",
        "{\"input\":{\"image\":\"https://example.invalid/never-downloaded.png\",\"text\":\"remote\"}}");
    const bool mentions = has(remote.body, "remote") || has(remote.body, "http") || has(remote.body, "local");
    const bool pass = remote.status == 400 && has(remote.body, "\"error\"") && mentions;
    expect("T11-REJ-02", "remote image URL is rejected with HTTP 400 and no media download",
           "POST /v1/embeddings {\"input\":{\"image\":\"https://example.invalid/never-downloaded.png\",\"text\":\"remote\"}}",
           "HTTP 400 JSON error naming the rejected remote/local media source constraint",
           "status=" + std::to_string(remote.status) + "; body=" + remote.body, pass);
    count_actual_status(remote.status);
  }
  {
    std::string raw;
    after_scrape("t11-optional-metrics.metrics-after-reject.prom", &raw);
    const EmbedMetrics now = parse_embed_metrics(raw);
    const double delta400 = now.req400 - previous.req400;
    const double delta_prompt = now.prompt_tokens - previous.prompt_tokens;
    const double delta_total = now.total_tokens - previous.total_tokens;
    const double delta_count = now.hist_count - previous.hist_count;
    const double delta_sum = now.hist_sum - previous.hist_sum;
    const double delta200 = now.req200 - previous.req200;
    expect("T11-REJ-03", "rejections increment status=400 counters but never token counters",
           "M2 -> two rejected POST /v1/embeddings (unknown field, remote image) -> M3",
           "delta status=400 = 2; delta status=200 = 0; delta prompt = 0; delta total = 0; histogram count delta = 2; "
           "sum delta > 0; in_flight=0; queue_depth=0",
           "delta400=" + fmt_double(delta400, 0) + "; delta200=" + fmt_double(delta200, 0) + "; delta_prompt=" +
               fmt_double(delta_prompt, 0) + "; delta_total=" + fmt_double(delta_total, 0) + "; delta_count=" +
               fmt_double(delta_count, 0) + "; delta_sum=" + fmt_double(delta_sum, 9) + "; in_flight=" +
               fmt_double(now.in_flight, 0) + "; queue_depth=" + fmt_double(now.queue_depth, 0),
           delta400 == 2.0 && delta200 == 0.0 && delta_prompt == 0.0 && delta_total == 0.0 && delta_count == 2.0 &&
               delta_sum > 0.0 && now.in_flight == 0.0 && now.queue_depth == 0.0);
    previous = now;
  }
  ps_cross_check(service, "after text and rejected requests", last_scraped, "T11-RSS-03");

  // --- Optional real multimodal request -----------------------------------
  std::printf("\n[optional multimodal embedding]\n");
  if (vision_declared && image_available) {
    const std::string body = "{\"input\":{\"image\":" + ghostane::json::quote(image_path) +
                             ",\"text\":\"a small gradient\"}}";
    const EmbedReply reply = embed(post_json(service.port, "/v1/embeddings", body));
    const bool pass = reply.status == 200 && reply.dimensions == 768 && reply.finite &&
                      std::fabs(reply.l2_norm - 1.0) < 1e-3 && reply.prompt_tokens > 0 &&
                      reply.prompt_tokens == reply.total_tokens;
    expect("T11-MM-01", "real image+text embedding succeeds against the vision-capable model",
           "POST /v1/embeddings {\"input\":{\"image\":\"" + image_path + "\",\"text\":\"a small gradient\"}}",
           "HTTP 200; 768 finite dimensions with L2 norm ~1; usage.prompt_tokens == usage.total_tokens > 0",
           "status=" + std::to_string(reply.status) + "; dimensions=" + std::to_string(reply.dimensions) +
               "; finite=" + (reply.finite ? "yes" : "no") + "; l2_norm=" + fmt_double(reply.l2_norm, 6) +
               "; usage.prompt_tokens=" + std::to_string(reply.prompt_tokens) + "; usage.total_tokens=" +
               std::to_string(reply.total_tokens),
           pass);
    count_actual_status(reply.status);
    multimodal_prompt_tokens = reply.prompt_tokens;
    if (reply.status == 200 && reply.prompt_tokens > 0 && reply.total_tokens > 0) {
      expected_prompt_total += static_cast<double>(reply.prompt_tokens);
      expected_total_tokens += static_cast<double>(reply.total_tokens);
    }
    std::string raw;
    after_scrape("t11-optional-metrics.metrics-after-multimodal.prom", &raw);
    const EmbedMetrics now = parse_embed_metrics(raw);
    const double delta200 = now.req200 - previous.req200;
    const double delta_count = now.hist_count - previous.hist_count;
    const double delta_sum = now.hist_sum - previous.hist_sum;
    const double delta_prompt = now.prompt_tokens - previous.prompt_tokens;
    const double delta_total = now.total_tokens - previous.total_tokens;
    expect("T11-MM-02", "multimodal request counter, histogram and actual token deltas match its usage",
           "M3 -> image+text POST /v1/embeddings -> M4; usage.prompt_tokens=" + std::to_string(reply.prompt_tokens) +
               ", usage.total_tokens=" + std::to_string(reply.total_tokens),
           "delta status=200 = 1; delta histogram count = 1; delta sum > 0; delta prompt/total = usage tokens; "
           "in_flight=0; queue_depth=0",
           "delta200=" + fmt_double(delta200, 0) + "; delta_count=" + fmt_double(delta_count, 0) +
               "; delta_sum=" + fmt_double(delta_sum, 9) + "; delta_prompt=" + fmt_double(delta_prompt, 0) +
               "; delta_total=" + fmt_double(delta_total, 0) + "; in_flight=" + fmt_double(now.in_flight, 0) +
               "; queue_depth=" + fmt_double(now.queue_depth, 0),
           delta200 == 1.0 && delta_count == 1.0 && delta_sum > 0.0 &&
               delta_prompt == static_cast<double>(reply.prompt_tokens) &&
               delta_total == static_cast<double>(reply.total_tokens) && now.in_flight == 0.0 &&
               now.queue_depth == 0.0);
    previous = now;
  } else {
    expect("T11-MM-01", "optional multimodal request skipped (model or image fixture unavailable)",
           "GET /props modalities and image fixture " + image_path,
           "if vision is declared and fixture readable, drive a real image+text embedding; otherwise skip",
           std::string("modalities include image=") + (vision_declared ? "yes" : "no") + "; image fixture readable=" +
               (image_available ? "yes" : "no"),
           true);
  }

  // --- Final scrape consistency --------------------------------------------
  std::string final_metrics;
  after_scrape("t11-optional-metrics.metrics-final.prom", &final_metrics);
  const EmbedMetrics final = parse_embed_metrics(final_metrics);
  {
    const double bucket_total = metric_or_zero(
        final_metrics, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"+Inf\"}");
    // Sum status counters for /v1/embeddings POST, including any status not individually tracked.
    double status_sum = 0.0;
    {
      std::size_t start = 0;
      const std::string prefix = "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"";
      while (start < final_metrics.size()) {
        std::size_t end = final_metrics.find('\n', start);
        if (end == std::string::npos) end = final_metrics.size();
        if (final_metrics.compare(start, prefix.size(), prefix) == 0) {
          const std::size_t value_start = final_metrics.find("} ", start);
          if (value_start != std::string::npos && value_start < end) {
            status_sum += std::strtod(final_metrics.c_str() + value_start + 2, nullptr);
          }
        }
        start = end + 1;
      }
    }
    const bool pass = final.req200 == static_cast<double>(expected_embedding_200) &&
                      final.req400 == static_cast<double>(expected_embedding_400) &&
                      final.prompt_tokens == expected_prompt_total && final.total_tokens == expected_total_tokens &&
                      final.hist_count == static_cast<double>(expected_embedding_requests) &&
                      bucket_total == final.hist_count && status_sum == final.hist_count && final.hist_sum > 0.0 &&
                      final.in_flight == 0.0 && final.queue_depth == 0.0;
    expect("T11-FINAL-01", "final counters reconcile exactly with all real responses and gauges drain to zero",
           "all real /v1/embeddings responses observed in this run; final GET /metrics",
           "status=200 count = " + std::to_string(expected_embedding_200) + "; status=400 count = " +
               std::to_string(expected_embedding_400) + "; prompt_tokens = " + fmt_double(expected_prompt_total, 0) +
               "; total_tokens = " + fmt_double(expected_total_tokens, 0) + "; histogram count = +Inf bucket = "
               "sum of embedding status counters = " + std::to_string(expected_embedding_requests) +
               "; histogram sum > 0; in_flight=0; queue_depth=0",
           "200=" + fmt_double(final.req200, 0) + "; 400=" + fmt_double(final.req400, 0) + "; prompt=" +
               fmt_double(final.prompt_tokens, 0) + "; total=" + fmt_double(final.total_tokens, 0) +
               "; hist_count=" + fmt_double(final.hist_count, 0) + "; hist_inf=" + fmt_double(bucket_total, 0) +
               "; status_sum=" + fmt_double(status_sum, 0) + "; hist_sum=" + fmt_double(final.hist_sum, 9) +
               "; in_flight=" + fmt_double(final.in_flight, 0) + "; queue_depth=" + fmt_double(final.queue_depth, 0),
           pass);
  }
  {
    // Histogram buckets must be monotonic and all values finite.
    bool monotonic = true;
    double last = 0.0;
    for (const double bound : {0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0}) {
      char label[64];
      std::snprintf(label, sizeof(label), "%.9g", bound);
      const std::string sample = std::string("ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"") +
                                 label + "\"}";
      const std::string token = sample_token(final_metrics, sample);
      if (token.empty()) {
        monotonic = false;
        last = -1.0;
        break;
      }
      const double value = std::strtod(token.c_str(), nullptr);
      if (!std::isfinite(value) || value < last) monotonic = false;
      last = value;
    }
    const double inf_value = metric_or_zero(
        final_metrics, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"+Inf\"}");
    const bool pass = monotonic && last <= inf_value;
    expect("T11-FINAL-02", "duration histogram cumulative buckets are present, monotonic and finite",
           "final /metrics histogram for endpoint /v1/embeddings",
           "12 finite cumulative buckets nondecreasing and <= +Inf bucket",
           std::string("monotonic_and_present=") + (monotonic ? "yes" : "no") + "; last_bucket=" + fmt_double(last, 0) +
               "; +Inf=" + fmt_double(inf_value, 0),
           pass);
  }
  {
    const double loaded = metric_or_zero(final_metrics, "ghostane_modality_tower_loaded{tower=\"text\"}");
    const double tower_rss = metric_or_zero(final_metrics, "ghostane_modality_tower_process_rss_bytes{tower=\"text\"}");
    const bool pass = loaded == 1 && tower_rss > 0;
    expect("T11-FINAL-03", "final modality tower observation still reports loaded text tower with RSS",
           "final /metrics after all real requests",
           "ghostane_modality_tower_loaded{tower=\"text\"}=1; ghostane_modality_tower_process_rss_bytes{tower=\"text\"}>0",
           "loaded=" + fmt_double(loaded, 0) + "; tower_process_rss_bytes=" +
               std::to_string(static_cast<long long>(tower_rss)),
           pass);
  }
  ps_cross_check(service, "final (after all real requests)", final_metrics, "T11-RSS-04");
  if (g_ps_compares.size() >= 2 && g_ps_compares[g_ps_compares.size() - 2].stage == "after text and rejected requests" &&
      g_ps_compares.back().stage == "final (after all real requests)") {
    g_ps_compares.erase(g_ps_compares.end() - 2);
  }

  bool clean_exit = false;
  cleanup_service(service, "t11-optional-metrics.service-enabled.log", &clean_exit);
  expect("T11-ON-07", "--metrics service shuts down cleanly on SIGTERM", "SIGTERM to service with --metrics",
         "exit code 0 and service log saved", clean_exit ? "exit 0" : "non-zero or signalled exit", clean_exit);

  // -----------------------------------------------------------------------
  // Machine-readable evidence report.
  // -----------------------------------------------------------------------
  const char *report_path_env = std::getenv("GHOSTANE_TEST_EVIDENCE_JSON");
  if (report_path_env != nullptr && *report_path_env != '\0') {
    std::time_t now = std::time(nullptr);
    char stamp[32] = {0};
    std::tm utc{};
    gmtime_r(&now, &utc);
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", &utc);
    utsname name{};
    ::uname(&name);
    auto S = [](const std::string &value) { return ghostane::Json(value); };
    auto I = [](long long value) { return ghostane::Json(value); };
    auto F = [](double value) { return ghostane::Json(value); };
    auto B = [](bool value) { return ghostane::Json(value); };
    ghostane::Json report = ghostane::Json::object();
    report.set("issue", S("Ghost233/GhostAneEmbed#13"));
    report.set("ticket", S("T11 optional runtime metrics"));
    report.set("generated_at_utc", S(stamp));
    report.set("runtime_version", S(runtime_version));
    report.set("host", S(std::string(name.sysname) + " " + name.release + " " + name.machine));
    ghostane::Json inputs = ghostane::Json::object();
    inputs.set("model_dir", S(model_dir));
    inputs.set("cache_dir", S(cache_dir));
    inputs.set("home", S(test_home));
    inputs.set("tmp", S(test_tmp));
    inputs.set("image_dir", S(image_dir));
    inputs.set("image_fixture", S(image_available ? image_path : std::string()));
    inputs.set("cli_enabled", S("--metrics"));
    report.set("inputs", inputs);
    report.set("model_metadata_at_ready", model_metadata);
    ghostane::Json ps = ghostane::Json::array();
    for (const PsCompare &entry : g_ps_compares) {
      ghostane::Json item = ghostane::Json::object();
      item.set("stage", S(entry.stage));
      item.set("metric_rss_bytes", I(static_cast<long long>(entry.metric_rss_bytes)));
      item.set("metric_physical_footprint_bytes", I(static_cast<long long>(entry.metric_footprint_bytes)));
      item.set("external_rss_kib", I(static_cast<long long>(entry.ps_rss_kib)));
      item.set("external_rss_bytes", I(static_cast<long long>(entry.ps_rss_bytes)));
      item.set("external_source", S(entry.external_source));
      item.set("external_footprint_bytes", I(static_cast<long long>(entry.external_footprint_bytes)));
      item.set("ratio_metric_to_external_rss", F(entry.ratio));
      item.set("ratio_metric_to_external_footprint", F(entry.footprint_ratio));
      item.set("pass", B(entry.pass));
      ps.push(item);
    }
    report.set("memory_cross_checks", ps);
    ghostane::Json opening = ghostane::Json::object();
    opening.set("baseline_embedding_200_requests", F(base.req200));
    opening.set("baseline_prompt_tokens", F(base.prompt_tokens));
    opening.set("baseline_total_tokens", F(base.total_tokens));
    opening.set("baseline_histogram_count", F(base.hist_count));
    opening.set("baseline_histogram_sum_seconds", F(base.hist_sum));
    opening.set("baseline_in_flight", F(base.in_flight));
    opening.set("baseline_queue_depth", F(base.queue_depth));
    opening.set("final_embedding_200_requests", F(final.req200));
    opening.set("final_embedding_400_requests", F(final.req400));
    opening.set("final_prompt_tokens", F(final.prompt_tokens));
    opening.set("final_total_tokens", F(final.total_tokens));
    opening.set("final_histogram_count", F(final.hist_count));
    opening.set("final_histogram_sum_seconds", F(final.hist_sum));
    opening.set("final_in_flight", F(final.in_flight));
    opening.set("final_queue_depth", F(final.queue_depth));
    opening.set("expected_embedding_requests", I(expected_embedding_requests));
    opening.set("expected_prompt_tokens", F(expected_prompt_total));
    opening.set("expected_total_tokens", F(expected_total_tokens));
    opening.set("text1_usage_prompt_tokens", I(text1_prompt_tokens));
    opening.set("text2_usage_prompt_tokens", I(text2_prompt_tokens));
    opening.set("multimodal_usage_prompt_tokens", I(multimodal_prompt_tokens));
    report.set("metrics_totals", opening);
    ghostane::Json records = ghostane::Json::array();
    for (const Record &record : g_records) {
      ghostane::Json item = ghostane::Json::object();
      item.set("id", S(record.id));
      item.set("title", S(record.title));
      item.set("input", S(record.input));
      item.set("expected", S(record.expected));
      item.set("actual", S(record.actual));
      item.set("pass", B(record.pass));
      records.push(item);
    }
    report.set("records", records);
    ghostane::Json summary = ghostane::Json::object();
    summary.set("checks", I(g_checks));
    summary.set("failures", I(g_failures));
    report.set("summary", summary);
    write_text(report_path_env, report.dump(2) + "\n");
  }

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
