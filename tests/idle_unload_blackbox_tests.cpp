// Black-box acceptance tests for T39b: idle unload and on-demand reload of
// EmbeddingGemma 2 media towers with --idle-unload-seconds. Drives the real
// ghost-ane-embed process over its public CLI/HTTP interfaces against
// read-only model sources and an isolated writable cache cloned from a warm
// cache. Observes /props and /metrics activation state, independent libproc
// memory, continuous text availability, release/reload log transitions,
// compile_calls=0 reloads, pre/post-release vector equivalence and concurrent
// requests racing the idle timer.

#include <arpa/inet.h>
#include <fcntl.h>
#include <libproc.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/resource.h>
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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "json_dom.h"

extern char **environ;
namespace fs = std::filesystem;
using namespace ghostane;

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

void expect(const std::string &id, const std::string &title, const std::string &input,
            const std::string &expected, const std::string &actual, bool pass) {
  ++g_checks;
  if (!pass) ++g_failures;
  std::printf("%s %-24s %s\n", pass ? "ok  " : "FAIL", id.c_str(), title.c_str());
  std::printf("     input:    %s\n     expected: %s\n     actual:   %s\n", input.c_str(), expected.c_str(),
              actual.c_str());
  g_records.push_back(Record{id, title, input, expected, actual, pass});
}

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

// Apple CoreML can transiently fail compute-plan construction with an internal
// failure when many unrelated engine processes compile/load models concurrently.
// Retry only that explicit transient startup diagnostic (never assertion failures
// or protocol errors), record the failed attempt log, and keep the successful log.
bool is_transient_coreml_failure(const std::string &log) {
  return has(log, "Failed to construct compute plan, internal failure") ||
         (has(log, "Core ML compute plan") && has(log, "internal failure"));
}

std::string fmt_double(double value, int precision = 6) {
  char buffer[96];
  std::snprintf(buffer, sizeof(buffer), "%.*f", precision, value);
  return buffer;
}

std::string evidence_dir() {
  const char *dir = std::getenv("GHOSTANE_TEST_EVIDENCE_DIR");
  return dir != nullptr ? std::string(dir) : std::string();
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool write_text(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  return static_cast<bool>(out);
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

bool save_evidence_file(const std::string &name, const std::string &content) {
  const std::string dir = evidence_dir();
  if (dir.empty()) return true;
  make_dirs(dir);
  std::string final_name = name;
  const char *prefix = std::getenv("GHOSTANE_TEST_EVIDENCE_PREFIX");
  const std::string old_prefix = "t39b-idle-unload.";
  if (prefix != nullptr && *prefix != '\0' && name.rfind(old_prefix, 0) == 0) {
    final_name = std::string(prefix) + name.substr(old_prefix.size());
  }
  return write_text(dir + "/" + final_name, content);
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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t39b-XXXXXX";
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
  const pid_t pid = child.pid;
  ::kill(pid, SIGTERM);
  const int status = wait_for_exit(pid, 30000);
  child.pid = -1;
  return status;
}

bool exited_ok(int status) { return status >= 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0; }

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
  if (fd < 0) std::exit(2);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) std::exit(2);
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
                        const std::string &body, int timeout_s = 900) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{timeout_s, 0};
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

HttpResult get(std::uint16_t port, const std::string &path, int timeout_s = 180) {
  return http_request(port, "GET", path, "", timeout_s);
}
HttpResult post_json(std::uint16_t port, const std::string &path, const std::string &body,
                     int timeout_s = 900) {
  return http_request(port, "POST", path, body, timeout_s);
}

struct Service {
  Child child;
  std::uint16_t port = 0;
  std::string model_dir;
  std::string cache_dir;
};

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir,
                      const std::vector<std::string> &extra_args) {
  Service service;
  service.model_dir = model_dir;
  service.cache_dir = cache_dir;
  service.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                   std::to_string(service.port), "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir));
  return service;
}

bool wait_ready(Service &service, int timeout_ms, bool *saw_loading) {
  if (saw_loading) *saw_loading = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  bool connected = false;
  while (!connected && std::chrono::steady_clock::now() < deadline) {
    if (try_connect(service.port, 100)) {
      connected = true;
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(10 * 1000);
  }
  if (!connected) return false;
  while (std::chrono::steady_clock::now() < deadline) {
    const HttpResult health = get(service.port, "/health", 3);
    if (health.status == 200 && has(health.body, "ok")) return true;
    if (health.status == 503 && has(health.body, "loading") && saw_loading) *saw_loading = true;
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(20 * 1000);
  }
  return false;
}

std::string scrape_metrics(const Service &service, int *status_out = nullptr) {
  const HttpResult http = get(service.port, "/metrics");
  if (status_out) *status_out = http.status;
  return http.body;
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

double tower_loaded(const std::string &prom, const std::string &tower) {
  return metric_or_zero(prom, "ghostane_modality_tower_loaded{tower=\"" + tower + "\"}");
}

std::string tower_info(const std::string &prom, const std::string &tower, const std::string &state,
                       bool available) {
  return sample_text(prom, "ghostane_modality_tower_info{tower=\"" + tower + "\",state=\"" + state +
                             "\",available=\"" + (available ? "yes" : "no") + "\"}");
}

bool tower_rss_positive(const std::string &prom, const std::string &tower) {
  return metric_or_zero(prom, "ghostane_modality_tower_process_rss_bytes{tower=\"" + tower + "\"}") > 0.0;
}

bool tower_memory_absent(const std::string &prom, const std::string &tower) {
  return prom.find("ghostane_modality_tower_memory_bytes{tower=\"" + tower + "\"}") == std::string::npos;
}

struct ExternalMemory {
  bool rss_ok = false;
  std::uint64_t rss_bytes = 0;
  bool footprint_ok = false;
  std::uint64_t footprint_bytes = 0;
  std::string source;
};

ExternalMemory external_memory_observation(pid_t pid) {
  ExternalMemory memory;
  rusage_info_v0 rusage{};
  if (::proc_pid_rusage(pid, RUSAGE_INFO_V0, reinterpret_cast<rusage_info_t *>(&rusage)) == 0) {
    if (rusage.ri_resident_size > 0) {
      memory.rss_ok = true;
      memory.rss_bytes = rusage.ri_resident_size;
    }
    if (rusage.ri_phys_footprint > 0) {
      memory.footprint_ok = true;
      memory.footprint_bytes = rusage.ri_phys_footprint;
    }
    memory.source = "libproc proc_pid_rusage(RUSAGE_INFO_V0) for child pid";
  }
  return memory;
}

bool memory_close(std::uint64_t metric, std::uint64_t external) {
  const std::uint64_t diff = metric > external ? metric - external : external - metric;
  const std::uint64_t slack = std::max<std::uint64_t>(external / 4, 64ull * 1024ull * 1024ull);
  return diff <= slack;
}

struct MemorySnapshot {
  std::uint64_t metric_rss = 0;
  std::uint64_t metric_footprint = 0;
  std::uint64_t external_rss = 0;
  std::uint64_t external_footprint = 0;
  double rss_ratio = 0.0;
  double footprint_ratio = 0.0;
  bool cross_check_ok = false;
  std::string external_source;
};

MemorySnapshot sample_memory(const Service &service, const std::string &prom) {
  MemorySnapshot snapshot;
  snapshot.metric_rss = static_cast<std::uint64_t>(metric_or_zero(prom, "ghostane_process_resident_memory_bytes"));
  snapshot.metric_footprint =
      static_cast<std::uint64_t>(metric_or_zero(prom, "ghostane_process_physical_footprint_bytes"));
  const ExternalMemory external = external_memory_observation(service.child.pid);
  snapshot.external_rss = external.rss_bytes;
  snapshot.external_footprint = external.footprint_bytes;
  snapshot.external_source = external.source;
  if (external.rss_ok && snapshot.metric_rss > 0) {
    snapshot.rss_ratio = static_cast<double>(snapshot.metric_rss) / static_cast<double>(external.rss_bytes);
  }
  if (external.footprint_ok && snapshot.metric_footprint > 0) {
    snapshot.footprint_ratio =
        static_cast<double>(snapshot.metric_footprint) / static_cast<double>(external.footprint_bytes);
  }
  snapshot.cross_check_ok = snapshot.metric_rss > 0 && snapshot.metric_footprint > 0 && external.rss_ok &&
                             external.footprint_ok && memory_close(snapshot.metric_rss, external.rss_bytes) &&
                             memory_close(snapshot.metric_footprint, external.footprint_bytes);
  return snapshot;
}

struct TowerProp {
  bool present = false;
  bool available = false;
  bool loaded = false;
  std::string state;
};

TowerProp props_tower(const std::string &props_body, const std::string &name) {
  TowerProp result;
  try {
    const ghostane::Json root = ghostane::Json::parse(props_body);
    const ghostane::Json *towers = root.find("modality_towers");
    const ghostane::Json *tower = towers != nullptr ? towers->find(name) : nullptr;
    if (tower == nullptr || !tower->is_object()) return result;
    const ghostane::Json *available = tower->find("available");
    const ghostane::Json *loaded = tower->find("loaded");
    const ghostane::Json *state = tower->find("state");
    if (available == nullptr || loaded == nullptr || state == nullptr) return result;
    result.present = true;
    result.available = available->is_bool() && available->as_bool();
    result.loaded = loaded->is_bool() && loaded->as_bool();
    result.state = state->is_string() ? state->as_string() : std::string();
  } catch (const std::exception &) {
    result.present = false;
  }
  return result;
}

struct EmbedReply {
  int status = 0;
  std::string body;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  std::size_t dimensions = 0;
  bool finite = true;
  double l2_norm = 0.0;
  std::vector<double> values;
};

EmbedReply embed(HttpResult http) {
  EmbedReply reply;
  reply.status = http.status;
  reply.body = http.body;
  if (http.status != 200) return reply;
  try {
    const ghostane::Json root = ghostane::Json::parse(http.body);
    const ghostane::Json *usage = root.find("usage");
    if (usage != nullptr) {
      if (const auto *p = usage->find("prompt_tokens"); p != nullptr && p->is_number()) {
        reply.prompt_tokens = static_cast<int64_t>(p->as_number());
      }
      if (const auto *t = usage->find("total_tokens"); t != nullptr && t->is_number()) {
        reply.total_tokens = static_cast<int64_t>(t->as_number());
      }
    }
    const ghostane::Json *data = root.find("data");
    if (data != nullptr && data->is_array() && data->as_array().size() == 1) {
      const ghostane::Json *embedding = data->as_array()[0].find("embedding");
      if (embedding != nullptr && embedding->is_array()) {
        reply.dimensions = embedding->as_array().size();
        for (const auto &item : embedding->as_array()) {
          if (!item.is_number() || !std::isfinite(item.as_number())) {
            reply.finite = false;
            continue;
          }
          reply.values.push_back(item.as_number());
          reply.l2_norm += item.as_number() * item.as_number();
        }
        reply.l2_norm = std::sqrt(reply.l2_norm);
      }
    }
  } catch (const std::exception &) {
  }
  return reply;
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
  if (a.size() != b.size() || a.empty()) return -1.0;
  double maximum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) maximum = std::max(maximum, std::fabs(a[i] - b[i]));
  return maximum;
}

std::vector<double> parse_number_vector(const ghostane::Json *value) {
  std::vector<double> out;
  if (value == nullptr || !value->is_array()) return out;
  for (const auto &item : value->as_array()) {
    if (!item.is_number() || !std::isfinite(item.as_number())) return {};
    out.push_back(item.as_number());
  }
  return out;
}

struct ReferenceVectors {
  std::string image_request;
  std::string image_path;
  std::vector<double> image;
  std::string audio_request;
  std::string audio_path;
  std::vector<double> audio;
};

bool load_references(const std::string &vision_ref_dir, const std::string &images_dir,
                     const std::string &audio_ref_dir, const std::string &audio_fixtures_dir,
                     ReferenceVectors *out) {
  try {
    const auto vision = ghostane::Json::parse(read_file(vision_ref_dir + "/vision_cases.json"));
    for (const auto &item : vision.at("cases").as_array()) {
      if (item.at("id").as_string() != "image-png-gradient-only") continue;
      const std::string image_path = images_dir + "/" + item.at("image_file").as_string();
      out->image_path = image_path;
      out->image_request = "{\"input\":{\"image\":" + ghostane::Json(image_path).dump(-1) + "}}";
      const ghostane::Json *mrl = item.find("mrl_embeddings");
      if (mrl != nullptr) out->image = parse_number_vector(mrl->find("768"));
      break;
    }
    const auto audio = ghostane::Json::parse(read_file(audio_ref_dir + "/audio_cases.json"));
    for (const auto &item : audio.at("cases").as_array()) {
      if (item.at("id").as_string() != "audio-tone440-only") continue;
      const std::string audio_path = audio_fixtures_dir + "/" + item.at("audio_file").as_string();
      out->audio_path = audio_path;
      out->audio_request = "{\"input\":{\"audio\":" + ghostane::Json(audio_path).dump(-1) + "}}";
      out->audio = parse_number_vector(item.find("embedding"));
      break;
    }
  } catch (const std::exception &error) {
    std::printf("cannot load reference vectors: %s\n", error.what());
    return false;
  }
  return out->image.size() == 768 && out->audio.size() == 768 && !out->image_request.empty() &&
         !out->audio_request.empty();
}

bool clone_regular_files(const fs::path &from, const fs::path &to) {
  std::error_code ec;
  fs::create_directories(to, ec);
  if (ec) return false;
  if (!fs::exists(from, ec)) return true;
  for (fs::recursive_directory_iterator it(from, ec), end; !ec && it != end; it.increment(ec)) {
    const fs::path relative = it->path().lexically_relative(from);
    const fs::path target = to / relative;
    if (fs::is_directory(it->symlink_status(ec))) {
      fs::create_directories(target, ec);
      if (ec) return false;
      continue;
    }
    if (!fs::is_regular_file(it->symlink_status(ec))) continue;
    fs::create_directories(target.parent_path(), ec);
    if (::link(it->path().c_str(), target.c_str()) != 0) {
      fs::copy_file(it->path(), target, fs::copy_options::overwrite_existing, ec);
      if (ec) return false;
    }
  }
  return !ec;
}

bool link_or_copy_file(const fs::path &source, const fs::path &target) {
  std::error_code ec;
  fs::create_directories(target.parent_path(), ec);
  if (ec) return false;
  if (::link(source.c_str(), target.c_str()) == 0) return true;
  return fs::copy_file(source, target, fs::copy_options::overwrite_existing, ec) && !ec;
}

bool copy_source_entry(const fs::path &source, const fs::path &target) {
  std::error_code ec;
  if (fs::is_directory(source, ec)) return clone_regular_files(source, target);
  if (fs::is_regular_file(source, ec)) return link_or_copy_file(source, target);
  return false;
}

bool build_model_farms(const std::string &vision_model_dir, const std::string &audio_model_dir,
                       const std::string &temp_root, std::string *text_only_dir, std::string *both_dir) {
  *text_only_dir = temp_root + "/model-text-only";
  *both_dir = temp_root + "/model-both";
  std::error_code ec;
  fs::create_directories(*text_only_dir, ec);
  fs::create_directories(*both_dir, ec);
  if (ec) return false;
  // The service fingerprints source packages with recursive_directory_iterator
  // and regular-file symlink_status, so the read-only-backed farm uses hard
  // links (same volume) or copies (cross-volume) rather than directory symlinks.
  const fs::path vision(vision_model_dir);
  const fs::path both(*both_dir);
  for (const std::string &entry :
       {"EmbeddingGemma2Text.mlpackage", "embeddings.bf16", "tokenizer.json", "EmbeddingGemma2Vision.mlpackage",
        "position_embeddings.f16"}) {
    if (!copy_source_entry(vision / entry, both / entry)) return false;
  }
  if (!copy_source_entry(fs::path(audio_model_dir) / "EmbeddingGemma2Audio.mlpackage",
                         both / "EmbeddingGemma2Audio.mlpackage")) {
    return false;
  }
  // Text-only farm shares the copied files from the already prepared both dir.
  const fs::path text_only(*text_only_dir);
  for (const std::string &entry : {"EmbeddingGemma2Text.mlpackage", "embeddings.bf16", "tokenizer.json"}) {
    if (!copy_source_entry(both / entry, text_only / entry)) return false;
  }
  return true;
}

bool seed_compiled_artifact(const std::string &model_dir, const std::string &cache_dir,
                                 const std::string &model_name, const std::string &function_name) {
  std::error_code ec;
  const fs::path root = fs::path(cache_dir) / "coreml";
  CoreMlCacheManifest source_manifest;
  bool found = false;
  if (fs::is_directory(root, ec)) {
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
      const fs::path manifest_path = it->path() / "manifest.json";
      if (!fs::is_regular_file(manifest_path, ec)) continue;
      try {
        CoreMlCacheManifest manifest;
        std::string error;
        if (coreml_manifest_from_json(ghostane::Json::parse(read_file(manifest_path.string())), &manifest, &error) &&
            manifest.config.model_name == model_name && manifest.config.function_name == function_name &&
            fs::is_directory(it->path() / "EmbeddingGemma2Text.mlmodelc", ec)) {
          source_manifest = manifest;
          found = true;
          break;
        }
      } catch (const std::exception &) {
        continue;
      }
    }
  }
  if (!found) return false;
  CoreMlSourceFingerprint source;
  std::string error;
  if (!ghostane::compute_coreml_source_fingerprint(model_dir, &source, &error)) return false;
  const std::string key = ghostane::compute_coreml_cache_key(source, source_manifest.config);
  const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths(cache_dir, key);
  if (fs::is_regular_file(paths.manifest_path, ec)) return true;
  const std::string source_key = source_manifest.cache_key;
  const fs::path source_artifact = root / source_key / ghostane::kCoreMlArtifactDirName;
  if (!fs::is_directory(source_artifact, ec)) return false;
  fs::create_directories(paths.entry_dir, ec);
  if (!clone_regular_files(source_artifact, paths.artifact_dir)) return false;
  CoreMlCacheManifest manifest;
  if (!ghostane::build_coreml_cache_manifest(source, source_manifest.config, paths.artifact_dir, &manifest, &error)) {
    return false;
  }
  return ghostane::write_coreml_manifest_atomic(paths.manifest_path, manifest, &error);
}

bool props_tower_is(const std::string &props, const std::string &name, bool available, bool loaded,
                    const std::string &state) {
  const TowerProp tower = props_tower(props, name);
  return tower.present && tower.available == available && tower.loaded == loaded && tower.state == state;
}

bool metrics_tower_is(const std::string &prom, const std::string &name, bool available, bool loaded,
                      const std::string &state) {
  const double loaded_value = tower_loaded(prom, name);
  const std::string expected_state = state;
  return loaded_value == (loaded ? 1.0 : 0.0) &&
         tower_info(prom, name, expected_state, available) == "1" && tower_memory_absent(prom, name) &&
         tower_rss_positive(prom, name);
}

std::size_t count_occurrences(const std::string &text, const std::string &needle) {
  if (needle.empty()) return 0;
  std::size_t count = 0;
  std::size_t position = 0;
  while ((position = text.find(needle, position)) != std::string::npos) {
    ++count;
    position += needle.size();
  }
  return count;
}

std::string tower_summary(const std::string &props) {
  return "text{" + [&]() {
    const TowerProp t = props_tower(props, "text");
    return std::string("available=") + (t.available ? "yes" : "no") + " loaded=" + (t.loaded ? "yes" : "no") +
           " state=" + t.state;
  }() + "}; vision{" + [&]() {
    const TowerProp t = props_tower(props, "vision");
    return std::string("available=") + (t.available ? "yes" : "no") + " loaded=" + (t.loaded ? "yes" : "no") +
           " state=" + t.state;
  }() + "}; audio{" + [&]() {
    const TowerProp t = props_tower(props, "audio");
    return std::string("available=") + (t.available ? "yes" : "no") + " loaded=" + (t.loaded ? "yes" : "no") +
           " state=" + t.state;
  }() + "}";
}

// Polls GET /props until vision/audio are both unloaded with text still loaded.
bool wait_for_idle_released(Service &service, int timeout_ms, std::string *last_props) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    const HttpResult props = get(service.port, "/props", 5);
    if (props.status == 200) {
      if (last_props) *last_props = props.body;
      if (props_tower_is(props.body, "text", true, true, "loaded") &&
          props_tower_is(props.body, "vision", true, false, "unloaded") &&
          props_tower_is(props.body, "audio", true, false, "unloaded")) {
        return true;
      }
    }
    ::usleep(60 * 1000);
  }
  return false;
}

double seconds_since(const std::chrono::steady_clock::time_point &start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

struct IdleRunResult {
  bool ready = false;
  int attempts = 0;
  double ready_ms = 0.0;
  std::string props_ready;
  std::string prom_ready;
  MemorySnapshot mem_ready;
  EmbedReply text_before;
  double text_ms = 0.0;
  std::string pre_image_delta;
  EmbedReply image_before;
  std::string pre_audio_delta;
  EmbedReply audio_before;
  MemorySnapshot mem_before_idle;
  double idle_observe_s = 0.0;
  std::string props_released;
  std::string prom_released;
  MemorySnapshot mem_after_release;
  int text_stream_count = 0;
  bool text_stream_all_ok = false;
  double text_stream_min_cos = 2.0;
  double text_stream_max_abs = -1.0;
  EmbedReply text_after_release;
  EmbedReply long_text_before;
  EmbedReply long_text_after_release;
  std::string long_text_reload_delta;
  double long_text_second_release_s = 0.0;
  std::string long_text_second_release_delta;
  std::string props_after_long_text_reload;
  EmbedReply mixed_before;
  EmbedReply mixed_after_reload;
  std::string image_reload_delta;
  EmbedReply image_reload;
  double image_reload_ms = 0.0;
  std::string props_after_image_reload;
  std::string prom_after_image_reload;
  std::string audio_reload_delta;
  EmbedReply audio_reload;
  double audio_reload_ms = 0.0;
  std::string props_after_audio_reload;
  std::string prom_after_audio_reload;
  MemorySnapshot mem_after_media_reload;
  int release_events_before_burst = 0;
  int release_events_after_burst = 0;
  int burst_count = 0;
  bool burst_all_ok = false;
  double burst_min_image_cos = 2.0;
  double burst_min_audio_cos = 2.0;
  double burst_max_abs = -1.0;
  double burst_elapsed_ms = 0.0;
  double final_observe_s = 0.0;
  std::string props_final_released;
  std::string prom_final_released;
  MemorySnapshot mem_final_release;
  int release_events_final = 0;
  EmbedReply text_final;
  std::string log_final;
  int exit_status = -1;
};

IdleRunResult run_idle_enabled_scenario(const std::string &exe, const std::string &model_dir,
                                        const std::string &cache_dir, const std::string &test_home,
                                        const std::string &test_tmp, const ReferenceVectors &references) {
  IdleRunResult result;
  Service service;
  bool saw_loading = false;
  const std::string image_body = references.image_request;
  const std::string audio_body = references.audio_request;
  const std::string text_body = R"({"input":"hello world"})";
  // T54d: 160 repeats of "hello world" tokenize into the 257..512 token band
  // (about 323 tokens), which routes pure text to the shared embed_512 bucket
  // under the media lease.
  std::string long_text;
  for (int i = 0; i < 160; ++i) long_text += "hello world ";
  const std::string long_text_body = "{\"input\":\"" + long_text + "\"}";
  const std::string mixed_body = "{\"input\":{\"image\":" + ghostane::Json(references.image_path).dump(-1) +
                                 ",\"audio\":" + ghostane::Json(references.audio_path).dump(-1) + "}}";
  for (;;) {
    ++result.attempts;
    const auto start = std::chrono::steady_clock::now();
    service = start_service(exe, model_dir, cache_dir, test_home, test_tmp,
                            {"--metrics", "--preload-all", "--idle-unload-seconds", "2", "-np", "4"});
    result.ready = wait_ready(service, 900000, &saw_loading);
    result.ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (result.ready || result.attempts >= 3) break;
    const std::string attempt_log = read_file(service.child.output_path);
    if (!is_transient_coreml_failure(attempt_log)) break;
    save_evidence_file("t39b-idle-unload.service-attempt" + std::to_string(result.attempts) +
                           "-transient-coreml.log",
                       attempt_log);
    stop_child(service.child);
    ::unlink(service.child.output_path.c_str());
  }

  auto finish_failure = [&]() {
    result.log_final = read_file(service.child.output_path);
    save_evidence_file("t39b-idle-unload.service.log", result.log_final);
    if (service.child.pid > 0) {
      result.exit_status = stop_child(service.child);
      ::unlink(service.child.output_path.c_str());
    }
    return result;
  };
  if (!result.ready) return finish_failure();

  const std::string startup_log = read_file(service.child.output_path);
  expect("T39B-STARTUP-CONFIG",
         "service logs enabled idle-unload window and real preload state before readiness",
         "--preload-all --idle-unload-seconds 2 --metrics -np 4 startup stderr before /health 200",
         "startup log contains timeout_seconds=2 enabled=yes and preloaded vision/audio/shared embed_512 with compile_calls=0",
         "attempts=" + std::to_string(result.attempts) + "; has_config=" +
             (has(startup_log, "modality idle unload: timeout_seconds=2 enabled=yes") ? "yes" : "no") +
             "; vision_preloaded=" +
             (has(startup_log, "gemma vision tower ready: state=preloaded") ? "yes" : "no") + "; audio_preloaded=" +
             (has(startup_log, "gemma audio tower ready: state=preloaded") ? "yes" : "no") + "; shared_preloaded=" +
             (has(startup_log, "gemma text bucket preloaded: state=loaded function=embed_512") ? "yes" : "no"),
         result.ready && saw_loading && has(startup_log, "modality idle unload: timeout_seconds=2 enabled=yes") &&
             has(startup_log, "gemma vision tower ready: state=preloaded") &&
             has(startup_log, "gemma audio tower ready: state=preloaded") &&
             has(startup_log, "gemma text bucket preloaded: state=loaded function=embed_512") &&
             !has(startup_log, "compile_calls=1"));

  result.props_ready = get(service.port, "/props").body;
  result.prom_ready = scrape_metrics(service);
  result.mem_ready = sample_memory(service, result.prom_ready);
  save_evidence_file("t39b-idle-unload.props-ready.json", result.props_ready);
  save_evidence_file("t39b-idle-unload.metrics-ready.prom", result.prom_ready);
  expect("T39B-READY-ACTIVATION",
         "preloaded baseline reports all three towers loaded while available and no invented tower memory",
         "GET /props and GET /metrics at ready before any traffic",
         "props text/vision/audio available=yes loaded=yes state=loaded; metrics loaded=1 state=loaded available=yes RSS>0 memory_bytes absent",
         "props " + tower_summary(result.props_ready) + "; metrics=" +
             std::string(metrics_tower_is(result.prom_ready, "text", true, true, "loaded") &&
                                 metrics_tower_is(result.prom_ready, "vision", true, true, "loaded") &&
                                 metrics_tower_is(result.prom_ready, "audio", true, true, "loaded")
                             ? "all_loaded_yes"
                             : "mismatch"),
         props_tower_is(result.props_ready, "text", true, true, "loaded") &&
             props_tower_is(result.props_ready, "vision", true, true, "loaded") &&
             props_tower_is(result.props_ready, "audio", true, true, "loaded") &&
             metrics_tower_is(result.prom_ready, "text", true, true, "loaded") &&
             metrics_tower_is(result.prom_ready, "vision", true, true, "loaded") &&
             metrics_tower_is(result.prom_ready, "audio", true, true, "loaded") &&
             result.mem_ready.cross_check_ok);
  expect("T39B-MEMORY-PRELOADED-BASELINE",
         "preloaded idle baseline memory gauges cross-check with independent libproc child observation",
         "GET /metrics process RSS/footprint gauges vs libproc proc_pid_rusage(pid) at ready with all towers loaded",
         "both metric and external RSS/footprint >0 and within max(25%, 64MiB)",
         "metric_rss=" + std::to_string(result.mem_ready.metric_rss) + " ext_rss=" +
             std::to_string(result.mem_ready.external_rss) + " ratio=" + fmt_double(result.mem_ready.rss_ratio, 4) +
             "; metric_footprint=" + std::to_string(result.mem_ready.metric_footprint) + " ext_footprint=" +
             std::to_string(result.mem_ready.external_footprint) + " ratio=" +
             fmt_double(result.mem_ready.footprint_ratio, 4),
         result.mem_ready.cross_check_ok);

  {
    const auto start = std::chrono::steady_clock::now();
    result.text_before = embed(post_json(service.port, "/v1/embeddings", text_body, 120));
    result.text_ms = seconds_since(start) * 1000.0;
  }
  expect("T39B-TEXT-BEFORE",
         "text trunk serves an embedding before any idle release",
         "POST /v1/embeddings {input:hello world} at ready",
         "HTTP 200, 768 finite L2 values, positive tokens",
         "status=" + std::to_string(result.text_before.status) + "; dims=" +
             std::to_string(result.text_before.dimensions) + "; finite=" +
             (result.text_before.finite ? "yes" : "no") + "; norm=" + fmt_double(result.text_before.l2_norm, 6) +
             "; tokens=" + std::to_string(result.text_before.prompt_tokens),
         result.text_before.status == 200 && result.text_before.dimensions == 768 && result.text_before.finite &&
             std::fabs(result.text_before.l2_norm - 1.0) <= 1e-4 && result.text_before.prompt_tokens > 0);
  save_evidence_file("t39b-idle-unload.text-pre-release.json", result.text_before.body);

  {
    std::size_t mark = read_file(service.child.output_path).size();
    result.image_before = embed(post_json(service.port, "/v1/embeddings", image_body, 240));
    result.pre_image_delta = read_file(service.child.output_path).substr(mark);
    save_evidence_file("t39b-idle-unload.image-pre-release.json", result.image_before.body);
  }
  expect("T39B-IMAGE-BEFORE-RELEASE",
         "preloaded image request succeeds against official reference without loading or compiling",
         "POST /v1/embeddings vision_gradient_96x96.png on preloaded ready service",
         "HTTP 200, 768 finite L2 values, official reference cosine >= 0.999; request stderr delta has no tower load/compile",
         "status=" + std::to_string(result.image_before.status) + "; dims=" +
             std::to_string(result.image_before.dimensions) + "; norm=" +
             fmt_double(result.image_before.l2_norm, 6) + "; tokens=" +
             std::to_string(result.image_before.prompt_tokens) + "; reference_cos=" +
             fmt_double(cosine(result.image_before.values, references.image), 9) + "; log_delta_bytes=" +
             std::to_string(result.pre_image_delta.size()),
         result.image_before.status == 200 && result.image_before.dimensions == 768 && result.image_before.finite &&
             std::fabs(result.image_before.l2_norm - 1.0) <= 1e-4 &&
             cosine(result.image_before.values, references.image) >= 0.999 && result.image_before.prompt_tokens > 0 &&
             !has(result.pre_image_delta, "lazy load requested") && !has(result.pre_image_delta, "compile_calls=1"));
  {
    std::size_t mark = read_file(service.child.output_path).size();
    result.audio_before = embed(post_json(service.port, "/v1/embeddings", audio_body, 240));
    result.pre_audio_delta = read_file(service.child.output_path).substr(mark);
    save_evidence_file("t39b-idle-unload.audio-pre-release.json", result.audio_before.body);
  }
  expect("T39B-AUDIO-BEFORE-RELEASE",
         "preloaded audio request succeeds against official reference without loading or compiling",
         "POST /v1/embeddings tone440_0.8s.wav on preloaded ready service",
         "HTTP 200, 768 finite L2 values, official reference cosine >= 0.999; request stderr delta has no tower load/compile",
         "status=" + std::to_string(result.audio_before.status) + "; dims=" +
             std::to_string(result.audio_before.dimensions) + "; norm=" +
             fmt_double(result.audio_before.l2_norm, 6) + "; tokens=" +
             std::to_string(result.audio_before.prompt_tokens) + "; reference_cos=" +
             fmt_double(cosine(result.audio_before.values, references.audio), 9) + "; log_delta_bytes=" +
             std::to_string(result.pre_audio_delta.size()),
         result.audio_before.status == 200 && result.audio_before.dimensions == 768 && result.audio_before.finite &&
             std::fabs(result.audio_before.l2_norm - 1.0) <= 1e-4 &&
             cosine(result.audio_before.values, references.audio) >= 0.999 && result.audio_before.prompt_tokens > 0 &&
             !has(result.pre_audio_delta, "lazy load requested") && !has(result.pre_audio_delta, "compile_calls=1"));
  {
    const std::size_t mark = read_file(service.child.output_path).size();
    result.long_text_before = embed(post_json(service.port, "/v1/embeddings", long_text_body, 240));
    const std::string delta = read_file(service.child.output_path).substr(mark);
    save_evidence_file("t39b-idle-unload.long-text-pre-release.json", result.long_text_before.body);
    expect("T54D-GEMMA-LONG-TEXT-BASELINE",
           "257..512-token pure text uses the shared embed_512 bucket while preloaded",
           "POST /v1/embeddings repeated hello world x90 on preloaded service with --idle-unload-seconds 2",
           "HTTP 200, 768 finite L2 values, prompt_tokens in (256, 512]; no lazy bucket/tower load",
           "status=" + std::to_string(result.long_text_before.status) + "; dims=" +
               std::to_string(result.long_text_before.dimensions) + "; tokens=" +
               std::to_string(result.long_text_before.prompt_tokens) + "; finite=" +
               (result.long_text_before.finite ? "yes" : "no") + "; norm=" +
               fmt_double(result.long_text_before.l2_norm, 6),
           result.long_text_before.status == 200 && result.long_text_before.dimensions == 768 &&
               result.long_text_before.finite && std::fabs(result.long_text_before.l2_norm - 1.0) <= 1e-4 &&
               result.long_text_before.prompt_tokens > 256 && result.long_text_before.prompt_tokens <= 512 &&
               !has(delta, "embed_512") && !has(delta, "lazy load requested"));
    result.mixed_before = embed(post_json(service.port, "/v1/embeddings", mixed_body, 300));
    save_evidence_file("t39b-idle-unload.mixed-pre-release.json", result.mixed_before.body);
    expect("T54D-GEMMA-MIXED-BASELINE",
           "mixed image+audio sample encodes against the preloaded towers before idle release",
           "POST /v1/embeddings {input:{image:vision_gradient_96x96.png,audio:tone440_0.8s.wav}}",
           "HTTP 200, 768 finite L2 values, positive tokens",
           "status=" + std::to_string(result.mixed_before.status) + "; dims=" +
               std::to_string(result.mixed_before.dimensions) + "; tokens=" +
               std::to_string(result.mixed_before.prompt_tokens) + "; finite=" +
               (result.mixed_before.finite ? "yes" : "no") + "; norm=" +
               fmt_double(result.mixed_before.l2_norm, 6),
           result.mixed_before.status == 200 && result.mixed_before.dimensions == 768 &&
               result.mixed_before.finite && std::fabs(result.mixed_before.l2_norm - 1.0) <= 1e-4 &&
               result.mixed_before.prompt_tokens > 0);
  }
  result.mem_before_idle = sample_memory(service, scrape_metrics(service));
  expect("T39B-MEMORY-MEDIA-LOADED",
         "memory observation after preloaded image and audio traffic cross-checks with libproc",
         "GET /metrics process memory vs independent libproc child observation after preloaded media requests",
         "both metric and external RSS/footprint >0 and close",
         "metric_rss=" + std::to_string(result.mem_before_idle.metric_rss) + " ext_rss=" +
             std::to_string(result.mem_before_idle.external_rss) + "; metric_footprint=" +
             std::to_string(result.mem_before_idle.metric_footprint) + " ext_footprint=" +
             std::to_string(result.mem_before_idle.external_footprint),
         result.mem_before_idle.cross_check_ok);

  // Continuous text traffic while the idle timer releases the media towers.
  std::atomic<bool> stop_text{false};
  std::mutex text_mutex;
  std::vector<EmbedReply> streamed_text;
  std::thread text_thread([&] {
    while (!stop_text.load()) {
      EmbedReply reply = embed(post_json(service.port, "/v1/embeddings", text_body, 120));
      {
        std::lock_guard<std::mutex> lock(text_mutex);
        streamed_text.push_back(std::move(reply));
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(70));
    }
  });
  const auto idle_start = std::chrono::steady_clock::now();
  const bool released = wait_for_idle_released(service, 20000, &result.props_released);
  result.idle_observe_s = seconds_since(idle_start);
  stop_text.store(true);
  text_thread.join();
  {
    std::lock_guard<std::mutex> lock(text_mutex);
    result.text_stream_count = static_cast<int>(streamed_text.size());
    result.text_stream_all_ok = !streamed_text.empty();
    for (const EmbedReply &reply : streamed_text) {
      if (reply.status != 200 || reply.dimensions != 768 || !reply.finite ||
          std::fabs(reply.l2_norm - 1.0) > 1e-4 || reply.prompt_tokens <= 0) {
        result.text_stream_all_ok = false;
        continue;
      }
      result.text_stream_min_cos =
          std::min(result.text_stream_min_cos, cosine(result.text_before.values, reply.values));
      result.text_stream_max_abs =
          std::max(result.text_stream_max_abs, max_abs_diff(result.text_before.values, reply.values));
    }
  }
  std::string released_log = read_file(service.child.output_path);
  const std::string release_marker = "modality idle unload: timeout_ms=2000 released=[vision,audio,embed_512]";
  for (int i = 0; i < 40 && count_occurrences(released_log, release_marker) == 0; ++i) {
    ::usleep(25 * 1000);
    released_log = read_file(service.child.output_path);
  }
  save_evidence_file("t39b-idle-unload.props-released.json", result.props_released);
  expect("T39B-IDLE-RELEASE-ACTIVATION",
         "idle timer releases the media towers without any media request and keeps text loaded",
         "wait more than --idle-unload-seconds 2 after preloaded ready/media requests; poll GET /props",
         "vision/audio available=yes loaded=false state=unloaded; text available=yes loaded=true state=loaded; no false unavailable",
         "observed_in_s=" + fmt_double(result.idle_observe_s, 2) + "; props " + tower_summary(result.props_released),
         released && props_tower_is(result.props_released, "text", true, true, "loaded") &&
             props_tower_is(result.props_released, "vision", true, false, "unloaded") &&
             props_tower_is(result.props_released, "audio", true, false, "unloaded"));
  expect("T39B-IDLE-RELEASE-LOG",
         "release log records unloading/unloaded transitions and release list while text trunk stays online",
         "service stderr produced by the idle timer after no media request for 2 seconds",
         "logs vision and audio loaded -> unloading -> unloaded, embed_512 loaded -> unloaded, and release summary with timeout_ms=2000",
         "marker_count=" + std::to_string(count_occurrences(released_log, release_marker)) + "; vision_transition=" +
             (has(released_log, "tower=vision state=loaded -> unloading") &&
                      has(released_log, "tower=vision state=unloading -> unloaded")
                  ? "yes"
                  : "no") +
             "; audio_transition=" +
             (has(released_log, "tower=audio state=loaded -> unloading") &&
                      has(released_log, "tower=audio state=unloading -> unloaded")
                  ? "yes"
                  : "no") +
             "; embed512=" + (has(released_log, "gemma text bucket embed_512: state=loaded -> unloaded") ? "yes" : "no"),
         count_occurrences(released_log, release_marker) >= 1 &&
             has(released_log, "tower=vision state=loaded -> unloading") &&
             has(released_log, "tower=vision state=unloading -> unloaded") &&
             has(released_log, "tower=audio state=loaded -> unloading") &&
             has(released_log, "tower=audio state=unloading -> unloaded") &&
             has(released_log, "gemma text bucket embed_512: state=loaded -> unloaded"));
  result.prom_released = scrape_metrics(service);
  save_evidence_file("t39b-idle-unload.metrics-released.prom", result.prom_released);
  expect("T39B-IDLE-RELEASE-METRICS",
         "/metrics reports released media towers as unloaded with loaded=0 and text still loaded=1",
         "GET /metrics after idle release observed in /props",
         "text loaded=1 state=loaded available=yes; vision/audio loaded=0 state=unloaded available=yes; RSS samples >0; no invented memory_bytes",
         "text_info=" + tower_info(result.prom_released, "text", "loaded", true) + "; vision_info=" +
             tower_info(result.prom_released, "vision", "unloaded", true) + "; audio_info=" +
             tower_info(result.prom_released, "audio", "unloaded", true) + "; vision_loaded=" +
             fmt_double(tower_loaded(result.prom_released, "vision"), 0),
         metrics_tower_is(result.prom_released, "text", true, true, "loaded") &&
             metrics_tower_is(result.prom_released, "vision", true, false, "unloaded") &&
             metrics_tower_is(result.prom_released, "audio", true, false, "unloaded"));
  result.mem_after_release = sample_memory(service, result.prom_released);
  save_evidence_file("t39b-idle-unload.metrics-released-after-memory.prom", scrape_metrics(service));
  expect("T39B-MEMORY-AFTER-RELEASE",
         "records independent libproc and /metrics memory observations after idle release without assuming a direction",
         "GET /metrics process memory gauges vs independent libproc child observation after idle release",
         "both metric and external values valid and cross-checked; deltas vs loaded baseline recorded for review",
         "after_release metric_rss=" + std::to_string(result.mem_after_release.metric_rss) + " ext_rss=" +
             std::to_string(result.mem_after_release.external_rss) + " (baseline ext_rss=" +
             std::to_string(result.mem_before_idle.external_rss) + "); ext_footprint=" +
             std::to_string(result.mem_after_release.external_footprint) + " (baseline ext_footprint=" +
             std::to_string(result.mem_before_idle.external_footprint) + "); delta_rss=" +
             std::to_string(static_cast<long long>(result.mem_after_release.external_rss) -
                            static_cast<long long>(result.mem_before_idle.external_rss)) +
             "; delta_footprint=" +
             std::to_string(static_cast<long long>(result.mem_after_release.external_footprint) -
                            static_cast<long long>(result.mem_before_idle.external_footprint)),
         result.mem_after_release.cross_check_ok);
  expect("T39B-TEXT-DURING-RELEASE",
         "text requests remain continuously available and identical while media towers are released",
         "background thread POST /v1/embeddings hello world every ~70ms across the idle release window, then one synchronous text request",
         "at least one streamed request, every streamed and post-release text response HTTP 200 768 finite L2 identical to baseline",
         "streamed_count=" + std::to_string(result.text_stream_count) + "; all_ok=" +
             (result.text_stream_all_ok ? "yes" : "no") + "; min_cosine_vs_baseline=" +
             fmt_double(result.text_stream_min_cos, 9) + "; max_abs_vs_baseline=" +
             fmt_double(result.text_stream_max_abs, 9),
         result.text_stream_all_ok && result.text_stream_count > 0 && result.text_stream_min_cos >= 0.999999 &&
             result.text_stream_max_abs >= 0.0 && result.text_stream_max_abs <= 1e-5);
  result.text_after_release = embed(post_json(service.port, "/v1/embeddings", text_body, 120));
  expect("T39B-TEXT-AFTER-RELEASE",
         "text embedding remains available and numerically unchanged immediately after idle release",
         "POST /v1/embeddings {input:hello world} after /props shows vision/audio unloaded",
         "HTTP 200, 768 finite L2 values, cosine and max_abs versus baseline within 1e-9/1e-5",
         "status=" + std::to_string(result.text_after_release.status) + "; dims=" +
             std::to_string(result.text_after_release.dimensions) + "; cosine=" +
             fmt_double(cosine(result.text_before.values, result.text_after_release.values), 9) + "; max_abs=" +
             fmt_double(max_abs_diff(result.text_before.values, result.text_after_release.values), 9),
         result.text_after_release.status == 200 && result.text_after_release.dimensions == 768 &&
             result.text_after_release.finite && result.text_after_release.prompt_tokens > 0 &&
             cosine(result.text_before.values, result.text_after_release.values) >= 0.999999 &&
             max_abs_diff(result.text_before.values, result.text_after_release.values) <= 1e-5);
  save_evidence_file("t39b-idle-unload.text-post-release.json", result.text_after_release.body);

  // T54d: pure text in the 257..512 token band reloads the shared embed_512
  // bucket after release, stays byte-identical, and is tracked for a later
  // idle release instead of leaking a permanently resident handle.
  {
    const std::size_t mark = read_file(service.child.output_path).size();
    result.long_text_after_release = embed(post_json(service.port, "/v1/embeddings", long_text_body, 300));
    result.long_text_reload_delta = read_file(service.child.output_path).substr(mark);
    save_evidence_file("t39b-idle-unload.long-text-post-reload.log", result.long_text_reload_delta);
    save_evidence_file("t39b-idle-unload.long-text-post-reload.json", result.long_text_after_release.body);
    expect("T54D-GEMMA-LONG-TEXT-RELOAD",
           "long pure text reloads shared embed_512 after idle release with identical vector and lease protection",
           "POST /v1/embeddings repeated hello world x90 after vision/audio/embed_512 idle release",
           "HTTP 200 768 finite L2, prompt_tokens in (256,512], body identical to baseline; log shows embed_512 lazy-loaded with compile_calls=0 and no tower reload; request completes during/after release without dangling handle",
           "status=" + std::to_string(result.long_text_after_release.status) + "; tokens=" +
               std::to_string(result.long_text_after_release.prompt_tokens) + "; identical=" +
               (result.long_text_after_release.body == result.long_text_before.body ? "yes" : "no") +
               "; embed512_reloaded=" +
               (has(result.long_text_reload_delta, "gemma text bucket lazy-loaded: state=loaded function=embed_512")
                    ? "yes"
                    : "no") +
               "; compile_calls_one=" + (has(result.long_text_reload_delta, "compile_calls=1") ? "yes" : "no"),
           result.long_text_after_release.status == 200 && result.long_text_after_release.dimensions == 768 &&
               result.long_text_after_release.finite && result.long_text_after_release.prompt_tokens > 256 &&
               result.long_text_after_release.prompt_tokens <= 512 &&
               result.long_text_after_release.body == result.long_text_before.body &&
               has(result.long_text_reload_delta, "gemma text bucket lazy-loaded: state=loaded function=embed_512") &&
               !has(result.long_text_reload_delta, "compile_calls=1") &&
               !has(result.long_text_reload_delta, "gemma vision tower ready") &&
               !has(result.long_text_reload_delta, "gemma audio tower ready"));
    const auto second_start = std::chrono::steady_clock::now();
    const std::string second_marker = "modality idle unload: timeout_ms=2000 released=[embed_512]";
    bool second_released = false;
    std::string second_log;
    for (int i = 0; i < 400; ++i) {
      second_log = read_file(service.child.output_path);
      if (count_occurrences(second_log, second_marker) >= 1) {
        second_released = true;
        break;
      }
      ::usleep(25 * 1000);
    }
    result.long_text_second_release_s = seconds_since(second_start);
    result.props_after_long_text_reload = get(service.port, "/props").body;
    save_evidence_file("t39b-idle-unload.props-after-long-text-release.json", result.props_after_long_text_reload);
    save_evidence_file("t39b-idle-unload.long-text-second-release.log", second_log);
    expect("T54D-GEMMA-LONG-TEXT-IDLE-TRACKING",
           "reloaded shared embed_512 is tracked by the idle controller and released again after a full idle window",
           "wait > 2s after long text reload; inspect stderr and GET /props",
           "second idle release released=[embed_512]; text trunk stays loaded; vision/audio remain available unloaded",
           "observed_in_s=" + fmt_double(result.long_text_second_release_s, 2) + "; second_release=" +
               (second_released ? "yes" : "no") + "; props " + tower_summary(result.props_after_long_text_reload),
           second_released &&
               props_tower_is(result.props_after_long_text_reload, "text", true, true, "loaded") &&
               props_tower_is(result.props_after_long_text_reload, "vision", true, false, "unloaded") &&
               props_tower_is(result.props_after_long_text_reload, "audio", true, false, "unloaded"));
  }

  // Reload image from the compiled cache after release.
  {
    const std::size_t mark = read_file(service.child.output_path).size();
    const auto start = std::chrono::steady_clock::now();
    result.image_reload = embed(post_json(service.port, "/v1/embeddings", image_body, 300));
    result.image_reload_ms = seconds_since(start) * 1000.0;
    result.image_reload_delta = read_file(service.child.output_path).substr(mark);
    save_evidence_file("t39b-idle-unload.image-post-reload.log", result.image_reload_delta);
    save_evidence_file("t39b-idle-unload.image-post-reload.json", result.image_reload.body);
  }
  result.props_after_image_reload = get(service.port, "/props").body;
  result.prom_after_image_reload = scrape_metrics(service);
  save_evidence_file("t39b-idle-unload.props-image-reload.json", result.props_after_image_reload);
  save_evidence_file("t39b-idle-unload.metrics-image-reload.prom", result.prom_after_image_reload);
  expect("T39B-IMAGE-RELOAD",
         "first media request after release reloads vision lazily from compiled cache with compile_calls=0",
         "POST /v1/embeddings vision_gradient_96x96.png after idle release",
         "HTTP 200 768 finite L2; vision log unloaded -> lazy-loaded cache hit action=load compile_calls=0; shared embed_512 lazy-loaded compile_calls=0; no compile_calls=1",
         "status=" + std::to_string(result.image_reload.status) + "; ms=" + fmt_double(result.image_reload_ms, 1) +
             "; vision_ready=" +
             (has(result.image_reload_delta, "gemma vision tower ready: state=lazy-loaded") ? "yes" : "no") +
             "; vision_requested=" +
             (has(result.image_reload_delta, "gemma vision tower lazy load requested: state=unloaded -> loading")
                  ? "yes"
                  : "no") +
             "; vision_compile_calls_zero=" +
             (has(result.image_reload_delta, "gemma vision tower ready: state=lazy-loaded") &&
                      has(result.image_reload_delta, "compile_calls=0")
                  ? "yes"
                  : "no") +
             "; embed512=" +
             (has(result.image_reload_delta, "gemma text bucket lazy-loaded: state=loaded function=embed_512") &&
                      has(result.image_reload_delta, "compile_calls=0")
                  ? "yes"
                  : "no") +
             "; compile_calls_one=" + (has(result.image_reload_delta, "compile_calls=1") ? "yes" : "no"),
         result.image_reload.status == 200 && result.image_reload.dimensions == 768 && result.image_reload.finite &&
             std::fabs(result.image_reload.l2_norm - 1.0) <= 1e-4 && result.image_reload.prompt_tokens > 0 &&
             has(result.image_reload_delta, "gemma vision tower lazy load requested: state=unloaded -> loading") &&
             has(result.image_reload_delta, "gemma vision tower ready: state=lazy-loaded") &&
             has(result.image_reload_delta, "cache_decision=hit") && has(result.image_reload_delta, "cache_action=load") &&
             has(result.image_reload_delta, "compile_calls=0") &&
             has(result.image_reload_delta, "gemma text bucket lazy-loaded: state=loaded function=embed_512") &&
             !has(result.image_reload_delta, "compile_calls=1") &&
             !has(result.image_reload_delta, "gemma audio tower ready"));
  expect("T39B-IMAGE-RELOAD-STATE",
         "after image reload /props and /metrics show vision loaded again while audio stays unloaded and text stays loaded",
         "GET /props and GET /metrics after post-release image request",
         "props text/vision available loaded, audio available unloaded; metrics vision loaded=1 audio=0 text=1",
         "props " + tower_summary(result.props_after_image_reload) + "; metrics vision_loaded=" +
             fmt_double(tower_loaded(result.prom_after_image_reload, "vision"), 0) + " audio_loaded=" +
             fmt_double(tower_loaded(result.prom_after_image_reload, "audio"), 0),
         props_tower_is(result.props_after_image_reload, "text", true, true, "loaded") &&
             props_tower_is(result.props_after_image_reload, "vision", true, true, "loaded") &&
             props_tower_is(result.props_after_image_reload, "audio", true, false, "unloaded") &&
             metrics_tower_is(result.prom_after_image_reload, "vision", true, true, "loaded") &&
             metrics_tower_is(result.prom_after_image_reload, "audio", true, false, "unloaded") &&
             metrics_tower_is(result.prom_after_image_reload, "text", true, true, "loaded"));
  expect("T39B-VECTOR-IMAGE-RELOAD",
         "image vector after idle release and reload is identical to the pre-release vector",
         "pre-release image response vs post-release reloaded image response for same input",
         "finite 768d; cosine >= 0.999999 and max_abs <= 1e-5; official reference cosine >= 0.999",
         "pre_vs_post_cosine=" +
             fmt_double(cosine(result.image_before.values, result.image_reload.values), 9) + "; max_abs=" +
             fmt_double(max_abs_diff(result.image_before.values, result.image_reload.values), 9) +
             "; post_reference_cosine=" + fmt_double(cosine(result.image_reload.values, references.image), 9),
         cosine(result.image_before.values, result.image_reload.values) >= 0.999999 &&
             max_abs_diff(result.image_before.values, result.image_reload.values) <= 1e-5 &&
             cosine(result.image_reload.values, references.image) >= 999.0 / 1000.0);

  // Reload audio from the compiled cache after release.
  {
    const std::size_t mark = read_file(service.child.output_path).size();
    const auto start = std::chrono::steady_clock::now();
    result.audio_reload = embed(post_json(service.port, "/v1/embeddings", audio_body, 300));
    result.audio_reload_ms = seconds_since(start) * 1000.0;
    result.audio_reload_delta = read_file(service.child.output_path).substr(mark);
    save_evidence_file("t39b-idle-unload.audio-post-reload.log", result.audio_reload_delta);
    save_evidence_file("t39b-idle-unload.audio-post-reload.json", result.audio_reload.body);
  }
  result.props_after_audio_reload = get(service.port, "/props").body;
  result.prom_after_audio_reload = scrape_metrics(service);
  save_evidence_file("t39b-idle-unload.props-audio-reload.json", result.props_after_audio_reload);
  save_evidence_file("t39b-idle-unload.metrics-audio-reload.prom", result.prom_after_audio_reload);
  expect("T39B-AUDIO-RELOAD",
         "audio request after release reloads the audio tower from compiled cache with compile_calls=0",
         "POST /v1/embeddings tone440_0.8s.wav after post-release image reload",
         "HTTP 200 768 finite L2; audio log unloaded -> lazy-loaded cache hit action=load compile_calls=0; no compile_calls=1 or vision reload",
         "status=" + std::to_string(result.audio_reload.status) + "; ms=" + fmt_double(result.audio_reload_ms, 1) +
             "; audio_ready=" +
             (has(result.audio_reload_delta, "gemma audio tower ready: state=lazy-loaded") ? "yes" : "no") +
             "; audio_requested=" +
             (has(result.audio_reload_delta, "gemma audio tower lazy load requested: state=unloaded -> loading")
                  ? "yes"
                  : "no") +
             "; compile_calls_one=" + (has(result.audio_reload_delta, "compile_calls=1") ? "yes" : "no"),
         result.audio_reload.status == 200 && result.audio_reload.dimensions == 768 && result.audio_reload.finite &&
             std::fabs(result.audio_reload.l2_norm - 1.0) <= 1e-4 && result.audio_reload.prompt_tokens > 0 &&
             has(result.audio_reload_delta, "gemma audio tower lazy load requested: state=unloaded -> loading") &&
             has(result.audio_reload_delta, "gemma audio tower ready: state=lazy-loaded") &&
             has(result.audio_reload_delta, "cache_decision=hit") && has(result.audio_reload_delta, "cache_action=load") &&
             has(result.audio_reload_delta, "compile_calls=0") &&
             !has(result.audio_reload_delta, "compile_calls=1") &&
             !has(result.audio_reload_delta, "gemma vision tower ready"));
  expect("T39B-AUDIO-RELOAD-STATE",
         "after audio reload /props and /metrics show all three towers loaded again",
         "GET /props and GET /metrics after post-release audio request",
         "props text/vision/audio available=yes loaded=yes state=loaded; metrics all loaded=1",
         "props " + tower_summary(result.props_after_audio_reload) + "; metrics all_loaded=" +
             std::string(metrics_tower_is(result.prom_after_audio_reload, "text", true, true, "loaded") &&
                                 metrics_tower_is(result.prom_after_audio_reload, "vision", true, true, "loaded") &&
                                 metrics_tower_is(result.prom_after_audio_reload, "audio", true, true, "loaded")
                             ? "yes"
                             : "no"),
         props_tower_is(result.props_after_audio_reload, "text", true, true, "loaded") &&
             props_tower_is(result.props_after_audio_reload, "vision", true, true, "loaded") &&
             props_tower_is(result.props_after_audio_reload, "audio", true, true, "loaded") &&
             metrics_tower_is(result.prom_after_audio_reload, "text", true, true, "loaded") &&
             metrics_tower_is(result.prom_after_audio_reload, "vision", true, true, "loaded") &&
             metrics_tower_is(result.prom_after_audio_reload, "audio", true, true, "loaded"));
  expect("T39B-VECTOR-AUDIO-RELOAD",
         "audio vector after idle release and reload is identical to the pre-release vector",
         "pre-release audio response vs post-release reloaded audio response for same input",
         "finite 768d; cosine >= 0.999999 and max_abs <= 1e-5; official reference cosine >= 0.999",
         "pre_vs_post_cosine=" +
             fmt_double(cosine(result.audio_before.values, result.audio_reload.values), 9) + "; max_abs=" +
             fmt_double(max_abs_diff(result.audio_before.values, result.audio_reload.values), 9) +
             "; post_reference_cosine=" + fmt_double(cosine(result.audio_reload.values, references.audio), 9),
         cosine(result.audio_before.values, result.audio_reload.values) >= 0.999999 &&
             max_abs_diff(result.audio_before.values, result.audio_reload.values) <= 1e-5 &&
             cosine(result.audio_reload.values, references.audio) >= 999.0 / 1000.0);
  result.mem_after_media_reload = sample_memory(service, result.prom_after_audio_reload);
  expect("T39B-MEMORY-RELOADED-MEDIA",
         "memory observation after post-release reloaded media traffic cross-checks with libproc",
         "GET /metrics process memory gauges vs independent libproc child observation after image+audio reloaded",
         "both metric and external RSS/footprint >0 and close; comparison with loaded baseline/after-release recorded",
         "metric_rss=" + std::to_string(result.mem_after_media_reload.metric_rss) + " ext_rss=" +
             std::to_string(result.mem_after_media_reload.external_rss) + "; ext_footprint=" +
             std::to_string(result.mem_after_media_reload.external_footprint),
         result.mem_after_media_reload.cross_check_ok);

  // Concurrent media requests racing the idle deadline (-np 4): all must succeed
  // with identical vectors whether they arrive just before or just after release.
  result.release_events_before_burst = static_cast<int>(count_occurrences(
      read_file(service.child.output_path), "modality idle unload: timeout_ms=2000 released=["));
  std::this_thread::sleep_for(std::chrono::milliseconds(1850));
  EmbedReply burst_replies[5];
  const auto burst_start = std::chrono::steady_clock::now();
  std::thread burst_threads[5];
  for (int i = 0; i < 5; ++i) {
    burst_threads[i] = std::thread([&, i] {
      const std::string &body = i == 4 ? mixed_body : ((i % 2 == 0) ? image_body : audio_body);
      burst_replies[i] = embed(post_json(service.port, "/v1/embeddings", body, 300));
    });
  }
  for (std::thread &thread : burst_threads) thread.join();
  result.burst_elapsed_ms = seconds_since(burst_start) * 1000.0;
  result.release_events_after_burst = static_cast<int>(count_occurrences(
      read_file(service.child.output_path), "modality idle unload: timeout_ms=2000 released=["));
  result.burst_count = 5;
  result.burst_all_ok = true;
  result.mixed_after_reload = burst_replies[4];
  for (int i = 0; i < 5; ++i) {
    const EmbedReply &reply = burst_replies[i];
    const EmbedReply &expected = i == 4 ? result.mixed_before : ((i % 2 == 0) ? result.image_before : result.audio_before);
    if (reply.status != 200 || reply.dimensions != 768 || !reply.finite ||
        std::fabs(reply.l2_norm - 1.0) > 1e-4 || reply.prompt_tokens <= 0) {
      result.burst_all_ok = false;
      continue;
    }
    const double cos = cosine(expected.values, reply.values);
    if (i == 4) {
      if (cos < 0.999999 || max_abs_diff(expected.values, reply.values) > 1e-5) result.burst_all_ok = false;
    } else if (i % 2 == 0) {
      result.burst_min_image_cos = std::min(result.burst_min_image_cos, cos);
    } else {
      result.burst_min_audio_cos = std::min(result.burst_min_audio_cos, cos);
    }
    result.burst_max_abs = std::max(result.burst_max_abs, max_abs_diff(expected.values, reply.values));
  }
  expect("T39B-CONCURRENT-REQUESTS-TIMER",
         "concurrent image/audio/mixed image+audio requests racing the idle deadline all succeed without dangling handles or crashes",
         "5 concurrent POST /v1/embeddings (2 image, 2 audio, 1 mixed image+audio) with -np 4 starting ~1.85s after reload activity began (timeout 2s)",
         "all 5 HTTP 200 768 finite L2; image/audio/mixed vectors identical to pre-release baselines; release timer may either wait for in-flight lease or release then reload within the burst",
         "release_events_before=" + std::to_string(result.release_events_before_burst) + "; after=" +
             std::to_string(result.release_events_after_burst) + "; elapsed_ms=" +
             fmt_double(result.burst_elapsed_ms, 1) + "; all_ok=" + (result.burst_all_ok ? "yes" : "no") +
             "; min_image_cos=" + fmt_double(result.burst_min_image_cos, 9) + "; min_audio_cos=" +
             fmt_double(result.burst_min_audio_cos, 9) + "; max_abs=" + fmt_double(result.burst_max_abs, 9),
         result.burst_all_ok && result.burst_min_image_cos >= 0.999999 && result.burst_min_audio_cos >= 0.999999 &&
             result.burst_max_abs >= 0.0 && result.burst_max_abs <= 1e-5);
  save_evidence_file("t39b-idle-unload.burst.log",
                     "release_events_before=" + std::to_string(result.release_events_before_burst) +
                         " release_events_after=" + std::to_string(result.release_events_after_burst) + "\n");
  for (int i = 0; i < 4; ++i) {
    save_evidence_file("t39b-idle-unload.burst-" + std::to_string(i) + ".json", burst_replies[i].body);
  }

  // Final idle release after the burst; record state, metrics, log and memory again.
  const auto final_start = std::chrono::steady_clock::now();
  const bool final_released = wait_for_idle_released(service, 20000, &result.props_final_released);
  result.final_observe_s = seconds_since(final_start);
  result.prom_final_released = scrape_metrics(service);
  result.mem_final_release = sample_memory(service, result.prom_final_released);
  result.log_final = read_file(service.child.output_path);
  // Count with the same release-summary prefix used for release_events_after_burst:
  // a post-burst release may legitimately cover only the shared embed_512 bucket.
  const std::string final_release_marker = "modality idle unload: timeout_ms=2000 released=[";
  for (int i = 0; i < 40 && static_cast<int>(count_occurrences(result.log_final, final_release_marker)) <=
                                result.release_events_after_burst;
       ++i) {
    ::usleep(25 * 1000);
    result.log_final = read_file(service.child.output_path);
  }
  result.release_events_final = static_cast<int>(count_occurrences(result.log_final, final_release_marker));
  save_evidence_file("t39b-idle-unload.props-final-release.json", result.props_final_released);
  save_evidence_file("t39b-idle-unload.metrics-final-release.prom", result.prom_final_released);
  expect("T39B-FINAL-IDLE-RELEASE",
         "after concurrent traffic stops the idle timer releases the media towers again and text stays loaded",
         "wait > --idle-unload-seconds 2 after last concurrent media request; poll /props, /metrics, stderr",
         "vision/audio unloaded available; text loaded; metrics loaded 0/0/1; new release log event after burst",
         "observed_in_s=" + fmt_double(result.final_observe_s, 2) + "; release_events=" +
             std::to_string(result.release_events_after_burst) + "->" + std::to_string(result.release_events_final) +
             "; props " + tower_summary(result.props_final_released),
         final_released && result.release_events_final > result.release_events_after_burst &&
             props_tower_is(result.props_final_released, "text", true, true, "loaded") &&
             props_tower_is(result.props_final_released, "vision", true, false, "unloaded") &&
             props_tower_is(result.props_final_released, "audio", true, false, "unloaded") &&
             metrics_tower_is(result.prom_final_released, "text", true, true, "loaded") &&
             metrics_tower_is(result.prom_final_released, "vision", true, false, "unloaded") &&
             metrics_tower_is(result.prom_final_released, "audio", true, false, "unloaded") &&
             result.mem_final_release.cross_check_ok);
  result.text_final = embed(post_json(service.port, "/v1/embeddings", text_body, 120));
  expect("T39B-TEXT-FINAL",
         "text requests remain available and identical after repeated media release/reload cycles",
         "POST /v1/embeddings hello world after final idle release",
         "HTTP 200 768 finite L2 identical to baseline",
         "status=" + std::to_string(result.text_final.status) + "; dims=" +
             std::to_string(result.text_final.dimensions) + "; cosine=" +
             fmt_double(cosine(result.text_before.values, result.text_final.values), 9) + "; max_abs=" +
             fmt_double(max_abs_diff(result.text_before.values, result.text_final.values), 9),
         result.text_final.status == 200 && result.text_final.dimensions == 768 && result.text_final.finite &&
             result.text_final.prompt_tokens > 0 &&
             cosine(result.text_before.values, result.text_final.values) >= 0.999999 &&
             max_abs_diff(result.text_before.values, result.text_final.values) <= 1e-5);
  save_evidence_file("t39b-idle-unload.text-final.json", result.text_final.body);
  result.exit_status = stop_child(service.child);
  result.log_final = read_file(service.child.output_path);
  save_evidence_file("t39b-idle-unload.service.log", result.log_final);
  ::unlink(service.child.output_path.c_str());
  expect("T39B-SHUTDOWN",
         "service exits cleanly with code 0 on SIGTERM to its exact child pid",
         "SIGTERM to exact ghost-ane-embed child pid",
         "WIFEXITED status 0",
         "exit=" + std::to_string(result.exit_status) + "; child_exit_code=" +
             std::to_string(exited_ok(result.exit_status) ? 0 : 1),
         exited_ok(result.exit_status));
  return result;
}

}  // namespace

int main(int argc, char **argv) {
  ::signal(SIGPIPE, SIG_IGN);
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 8) {
    std::fprintf(stderr,
                 "usage: idle_unload_blackbox_tests <ghost-ane-embed> <vision-model-dir> <audio-model-dir> "
                 "<vision-ref-dir> <vision-images-dir> <audio-ref-dir> <audio-fixtures-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string vision_model_dir = argv[2];
  const std::string audio_model_dir = argv[3];
  const std::string vision_ref_dir = argv[4];
  const std::string images_dir = argv[5];
  const std::string audio_ref_dir = argv[6];
  const std::string audio_fixtures_dir = argv[7];
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (vision_model_dir.empty() || ::access(vision_model_dir.c_str(), R_OK) != 0 || audio_model_dir.empty() ||
      ::access(audio_model_dir.c_str(), R_OK) != 0) {
    std::printf("SKIP  EmbeddingGemma 2 vision/audio model directories not provided or missing\n");
    std::printf("      pass -DGHOSTANE_GEMMA_COREML_DIR and -DGHOSTANE_GEMMA_AUDIO_MODEL_DIR or set env\n");
    return 77;
  }
  const std::string warm_cache_env = [] {
    const char *dir = std::getenv("GHOSTANE_TEST_CACHE_DIR");
    return (dir != nullptr && *dir != '\0') ? std::string(dir) : std::string();
  }();
  const std::string warm_audio_cache_env = [] {
    const char *dir = std::getenv("GHOSTANE_TEST_AUDIO_CACHE_DIR");
    return (dir != nullptr && *dir != '\0') ? std::string(dir) : std::string();
  }();
  if (warm_cache_env.empty() || warm_audio_cache_env.empty()) {
    std::printf("SKIP  GHOSTANE_TEST_CACHE_DIR / GHOSTANE_TEST_AUDIO_CACHE_DIR warm cache clones are required\n");
    return 77;
  }
  const std::string home_env = [] {
    const char *dir = std::getenv("GHOSTANE_TEST_HOME");
    return (dir != nullptr && *dir != '\0') ? std::string(dir) : std::string();
  }();
  const std::string temp_root = make_temp_dir("ghostane-t39b");
  const std::string test_home = home_env.empty() ? temp_root + "/home" : home_env;
  const std::string test_tmp = test_home + "/tmp";
  make_dirs(test_home + "/Library/Caches");
  make_dirs(test_tmp);

  const Capture version = run_capture(exe, {"--version"});
  save_evidence_file("t39b-idle-unload.version.txt", version.output);
  const Capture help = run_capture(exe, {"--help"});
  save_evidence_file("t39b-idle-unload.help.txt", help.output);
  expect("T39B-CLI-HELP",
         "--help documents --idle-unload-seconds default disable and reload semantics",
         "ghost-ane-embed --help",
         "exit 0; mentions --idle-unload-seconds, --modality-idle-timeout alias, disabled default, unloaded, compile_calls and serving mode",
         "exit=" + std::to_string(WEXITSTATUS(help.status)) + "; mentions=" +
             std::string(has(help.output, "--idle-unload-seconds") && has(help.output, "--modality-idle-timeout") &&
                                 has(help.output, "disabled") && has(help.output, "unloaded") &&
                                 has(help.output, "compile_calls") && has(help.output, "serving mode")
                             ? "yes"
                             : "no"),
         exited_ok(help.status) && has(help.output, "--idle-unload-seconds") &&
             has(help.output, "--modality-idle-timeout") && has(help.output, "disabled") &&
             has(help.output, "unloaded") && has(help.output, "compile_calls") && has(help.output, "serving mode"));
  const Capture rejected =
      run_capture(exe, {"-m", vision_model_dir, "--self-check", "--idle-unload-seconds", "2"});
  save_evidence_file("t39b-idle-unload.cli-reject.txt", rejected.output);
  const int rejected_exit = WIFEXITED(rejected.status) ? WEXITSTATUS(rejected.status) : -1;
  expect("T39B-CLI-REJECT",
         "--idle-unload-seconds rejected outside serving mode with exit 2",
         "ghost-ane-embed -m <dir> --self-check --idle-unload-seconds 2",
         "exit code 2; stderr names --idle-unload-seconds and serving mode",
         "exit=" + std::to_string(rejected_exit) + "; output=" + rejected.output.substr(0, 200),
         rejected_exit == 2 && has(rejected.output, "--idle-unload-seconds") &&
             has(rejected.output, "serving mode"));
  const Capture rejected_alias =
      run_capture(exe, {"-m", vision_model_dir, "--pack-only", "--modality-idle-timeout", "2"});
  save_evidence_file("t39b-idle-unload.cli-reject-alias.txt", rejected_alias.output);
  const int rejected_alias_exit =
      WIFEXITED(rejected_alias.status) ? WEXITSTATUS(rejected_alias.status) : -1;
  expect("T39B-CLI-REJECT-ALIAS",
         "alias --modality-idle-timeout also rejected outside serving mode with exit 2",
         "ghost-ane-embed -m <dir> --pack-only --modality-idle-timeout 2",
         "exit code 2; stderr names serving mode",
         "exit=" + std::to_string(rejected_alias_exit) + "; output=" + rejected_alias.output.substr(0, 200),
         rejected_alias_exit == 2 && has(rejected_alias.output, "serving mode"));
  const Capture invalid_value = run_capture(exe, {"-m", vision_model_dir, "--idle-unload-seconds", "-1"});
  const int invalid_exit = WIFEXITED(invalid_value.status) ? WEXITSTATUS(invalid_value.status) : -1;
  expect("T39B-CLI-INVALID",
         "negative idle-unload-seconds value is rejected as a usage error before serving",
         "ghost-ane-embed -m <dir> --idle-unload-seconds -1",
         "exit code 2; stderr names --idle-unload-seconds",
         "exit=" + std::to_string(invalid_exit) + "; output=" + invalid_value.output.substr(0, 200),
         invalid_exit == 2 && has(invalid_value.output, "--idle-unload-seconds"));

  ReferenceVectors references;
  if (!load_references(vision_ref_dir, images_dir, audio_ref_dir, audio_fixtures_dir, &references)) {
    std::fprintf(stderr, "cannot load official vision/audio reference vectors\n");
    return 2;
  }
  std::string text_only_dir;
  std::string both_dir;
  if (!build_model_farms(vision_model_dir, audio_model_dir, temp_root, &text_only_dir, &both_dir)) {
    std::fprintf(stderr, "cannot build isolated model copies under TMPDIR\n");
    return 2;
  }
  const std::string warm_cache = temp_root + "/cache-warm";
  make_dirs(warm_cache);
  if (!clone_regular_files(warm_cache_env, warm_cache)) {
    std::fprintf(stderr, "cannot clone warm cache from '%s'\n", warm_cache_env.c_str());
    return 2;
  }
  if (!clone_regular_files(fs::path(warm_audio_cache_env) / "coreml_audio", fs::path(warm_cache) / "coreml_audio")) {
    std::fprintf(stderr, "cannot clone warm audio cache from '%s'\n", warm_audio_cache_env.c_str());
    return 2;
  }
  if (!seed_compiled_artifact(both_dir, warm_cache, "embeddinggemma-2", "embed_64")) {
    std::fprintf(stderr, "cannot seed isolated text compiled cache artifact for temporary model farm\n");
    return 2;
  }

  std::printf("\n[real process: --preload-all --idle-unload-seconds 2 --metrics -np 4]\n");
  const IdleRunResult run =
      run_idle_enabled_scenario(exe, both_dir, warm_cache, test_home, test_tmp, references);

  if (const char *report_path = std::getenv("GHOSTANE_TEST_EVIDENCE_JSON");
      report_path != nullptr && *report_path != '\0') {
    char stamp[64];
    const std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    utsname name{};
    ::uname(&name);
    auto S = [](const std::string &value) { return ghostane::Json(value); };
    auto I = [](long long value) { return ghostane::Json(value); };
    auto F = [](double value) { return ghostane::Json(value); };
    auto B = [](bool value) { return ghostane::Json(value); };
    auto memory_json = [&](const MemorySnapshot &m) {
      ghostane::Json item = ghostane::Json::object();
      item.set("metric_rss_bytes", I(static_cast<long long>(m.metric_rss)));
      item.set("metric_physical_footprint_bytes", I(static_cast<long long>(m.metric_footprint)));
      item.set("external_rss_bytes", I(static_cast<long long>(m.external_rss)));
      item.set("external_footprint_bytes", I(static_cast<long long>(m.external_footprint)));
      item.set("rss_ratio", F(m.rss_ratio));
      item.set("footprint_ratio", F(m.footprint_ratio));
      item.set("external_source", S(m.external_source));
      item.set("cross_check_ok", B(m.cross_check_ok));
      return item;
    };
    ghostane::Json report = ghostane::Json::object();
    report.set("issue", S("Ghost233/GhostAneEmbed#52"));
    report.set("ticket", S("T39b idle unload and on-demand reload of modality towers"));
    report.set("generated_at_utc", S(stamp));
    report.set("runtime_version", S(version.output));
    report.set("host", S(std::string(name.sysname) + " " + name.release + " " + name.machine));
    ghostane::Json inputs = ghostane::Json::object();
    inputs.set("exe", S(exe));
    inputs.set("vision_model_dir_readonly", S(vision_model_dir));
    inputs.set("audio_model_dir_readonly", S(audio_model_dir));
    inputs.set("warm_cache_source_readonly", S(warm_cache_env));
    inputs.set("warm_audio_cache_source_readonly", S(warm_audio_cache_env));
    inputs.set("warm_cache_clone", S(warm_cache));
    inputs.set("temp_root", S(temp_root));
    inputs.set("home", S(test_home));
    inputs.set("tmp", S(test_tmp));
    inputs.set("vision_ref_dir", S(vision_ref_dir));
    inputs.set("audio_ref_dir", S(audio_ref_dir));
    inputs.set("audio_fixtures_dir", S(audio_fixtures_dir));
    inputs.set("isolated_model_dir", S(both_dir));
    inputs.set("cli_flags", S("--metrics --preload-all --idle-unload-seconds 2 -np 4"));
    report.set("inputs", inputs);
    ghostane::Json runs = ghostane::Json::object();
    ghostane::Json idle = ghostane::Json::object();
    idle.set("ready", B(run.ready));
    idle.set("attempts", I(run.attempts));
    idle.set("ready_ms", F(run.ready_ms));
    idle.set("text_before_status", I(run.text_before.status));
    idle.set("text_before_ms", F(run.text_ms));
    idle.set("image_before_status", I(run.image_before.status));
    idle.set("image_before_dimensions", I(static_cast<long long>(run.image_before.dimensions)));
    idle.set("image_before_reference_cosine", F(cosine(run.image_before.values, references.image)));
    idle.set("audio_before_status", I(run.audio_before.status));
    idle.set("audio_before_dimensions", I(static_cast<long long>(run.audio_before.dimensions)));
    idle.set("audio_before_reference_cosine", F(cosine(run.audio_before.values, references.audio)));
    idle.set("idle_release_observed_s", F(run.idle_observe_s));
    idle.set("text_stream_count_during_release", I(run.text_stream_count));
    idle.set("text_stream_all_ok", B(run.text_stream_all_ok));
    idle.set("text_stream_min_cosine_vs_baseline", F(run.text_stream_min_cos));
    idle.set("text_stream_max_abs_vs_baseline", F(run.text_stream_max_abs));
    idle.set("text_after_release_status", I(run.text_after_release.status));
    idle.set("image_reload_status", I(run.image_reload.status));
    idle.set("image_reload_ms", F(run.image_reload_ms));
    idle.set("image_reload_log", S(run.image_reload_delta));
    idle.set("audio_reload_status", I(run.audio_reload.status));
    idle.set("audio_reload_ms", F(run.audio_reload_ms));
    idle.set("audio_reload_log", S(run.audio_reload_delta));
    idle.set("image_pre_vs_post_cosine", F(cosine(run.image_before.values, run.image_reload.values)));
    idle.set("image_pre_vs_post_max_abs", F(max_abs_diff(run.image_before.values, run.image_reload.values)));
    idle.set("audio_pre_vs_post_cosine", F(cosine(run.audio_before.values, run.audio_reload.values)));
    idle.set("audio_pre_vs_post_max_abs", F(max_abs_diff(run.audio_before.values, run.audio_reload.values)));
    idle.set("burst_count", I(run.burst_count));
    idle.set("burst_all_ok", B(run.burst_all_ok));
    idle.set("burst_elapsed_ms", F(run.burst_elapsed_ms));
    idle.set("burst_min_image_cosine_vs_baseline", F(run.burst_min_image_cos));
    idle.set("burst_min_audio_cosine_vs_baseline", F(run.burst_min_audio_cos));
    idle.set("burst_max_abs_vs_baseline", F(run.burst_max_abs));
    idle.set("release_events_before_burst", I(run.release_events_before_burst));
    idle.set("release_events_after_burst", I(run.release_events_after_burst));
    idle.set("release_events_final", I(run.release_events_final));
    idle.set("final_idle_release_observed_s", F(run.final_observe_s));
    idle.set("text_final_status", I(run.text_final.status));
    idle.set("text_final_cosine_vs_baseline", F(cosine(run.text_before.values, run.text_final.values)));
    idle.set("text_final_max_abs_vs_baseline", F(max_abs_diff(run.text_before.values, run.text_final.values)));
    idle.set("t54d_long_text_tokens", I(static_cast<long long>(run.long_text_before.prompt_tokens)));
    idle.set("t54d_long_text_reload_status", I(run.long_text_after_release.status));
    idle.set("t54d_long_text_reload_body_identical",
             B(run.long_text_after_release.body == run.long_text_before.body && !run.long_text_before.body.empty()));
    idle.set("t54d_long_text_reload_log", S(run.long_text_reload_delta));
    idle.set("t54d_long_text_second_release_observed_s", F(run.long_text_second_release_s));
    idle.set("t54d_props_after_long_text_release", S(run.props_after_long_text_reload));
    idle.set("t54d_mixed_before_status", I(run.mixed_before.status));
    idle.set("t54d_mixed_after_status", I(run.mixed_after_reload.status));
    idle.set("t54d_mixed_pre_vs_post_cosine", F(cosine(run.mixed_before.values, run.mixed_after_reload.values)));
    idle.set("t54d_mixed_pre_vs_post_max_abs",
             F(max_abs_diff(run.mixed_before.values, run.mixed_after_reload.values)));
    idle.set("shutdown_exit_ok", B(exited_ok(run.exit_status)));
    idle.set("memory_preloaded_ready", memory_json(run.mem_ready));
    idle.set("memory_before_idle_release", memory_json(run.mem_before_idle));
    idle.set("memory_after_idle_release", memory_json(run.mem_after_release));
    idle.set("memory_after_media_reload", memory_json(run.mem_after_media_reload));
    idle.set("memory_final_idle_release", memory_json(run.mem_final_release));
    idle.set("props_ready", S(run.props_ready));
    idle.set("props_released", S(run.props_released));
    idle.set("props_after_image_reload", S(run.props_after_image_reload));
    idle.set("props_after_audio_reload", S(run.props_after_audio_reload));
    idle.set("props_final_released", S(run.props_final_released));
    runs.set("idle_enabled_preload_warm", idle);
    report.set("runs", runs);
    ghostane::Json memory = ghostane::Json::object();
    memory.set("external_rss_loaded_bytes", I(static_cast<long long>(run.mem_before_idle.external_rss)));
    memory.set("external_rss_after_release_bytes", I(static_cast<long long>(run.mem_after_release.external_rss)));
    memory.set("external_rss_delta_bytes",
               I(static_cast<long long>(run.mem_after_release.external_rss) -
                 static_cast<long long>(run.mem_before_idle.external_rss)));
    memory.set("external_footprint_loaded_bytes", I(static_cast<long long>(run.mem_before_idle.external_footprint)));
    memory.set("external_footprint_after_release_bytes",
               I(static_cast<long long>(run.mem_after_release.external_footprint)));
    memory.set("external_footprint_delta_bytes",
               I(static_cast<long long>(run.mem_after_release.external_footprint) -
                 static_cast<long long>(run.mem_before_idle.external_footprint)));
    memory.set("external_rss_after_reload_bytes", I(static_cast<long long>(run.mem_after_media_reload.external_rss)));
    memory.set("external_footprint_after_reload_bytes",
               I(static_cast<long long>(run.mem_after_media_reload.external_footprint)));
    memory.set("note", S("Real single-run observations incl. host competition/OS reclaim; no direction asserted."));
    report.set("memory", memory);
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
    write_text(report_path, report.dump(2) + "\n");
  }

  std::error_code cleanup_ec;
  fs::remove_all(temp_root, cleanup_ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
