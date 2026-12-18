// Black-box acceptance tests for T39a: preloading all available modality
// towers with --preload-all. Drives the real ghost-ane-embed process over its
// public CLI/HTTP interfaces against read-only model sources and isolated
// writable caches cloned from a warm cache. Compares default lazy startup with
// explicit --preload-all startup: memory, first media request, vectors,
// /metrics tower lifecycle fields and /props//v1/models modality_towers state.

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
#include <optional>
#include <string>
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
  return write_text(dir + "/" + name, content);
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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t39a-XXXXXX";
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
  std::vector<double> image;
  std::string audio_request;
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
      out->image_request = "{\"input\":{\"image\":" + ghostane::Json(image_path).dump(-1) + "}}";
      const ghostane::Json *mrl = item.find("mrl_embeddings");
      if (mrl != nullptr) out->image = parse_number_vector(mrl->find("768"));
      break;
    }
    const auto audio = ghostane::Json::parse(read_file(audio_ref_dir + "/audio_cases.json"));
    for (const auto &item : audio.at("cases").as_array()) {
      if (item.at("id").as_string() != "audio-tone440-only") continue;
      const std::string audio_path = audio_fixtures_dir + "/" + item.at("audio_file").as_string();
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

bool clear_media_cache_entries(const std::string &cache_dir) {
  std::error_code ec;
  const fs::path root = fs::path(cache_dir) / "coreml";
  if (fs::is_directory(root, ec)) {
    std::vector<fs::path> remove_paths;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
      const fs::path manifest_path = it->path() / "manifest.json";
      if (!fs::is_regular_file(manifest_path, ec)) continue;
      try {
        const ghostane::Json manifest = ghostane::Json::parse(read_file(manifest_path.string()));
        const ghostane::Json *config = manifest.find("config");
        const ghostane::Json *model = config != nullptr ? config->find("model_name") : nullptr;
        if (model != nullptr && model->is_string() && has(model->as_string(), "vision")) {
          remove_paths.push_back(it->path());
        }
      } catch (const std::exception &) {
        continue;
      }
    }
    for (const fs::path &path : remove_paths) fs::remove_all(path, ec);
  }
  fs::remove_all(fs::path(cache_dir) / "coreml_audio", ec);
  fs::remove_all(fs::path(cache_dir) / "raw_text512", ec);
  return true;
}

struct RunResult {
  std::string label;
  bool preload = false;
  bool ready = false;
  double ready_ms = 0.0;
  double image_ms = 0.0;
  double audio_ms = 0.0;
  EmbedReply image;
  EmbedReply audio;
  EmbedReply text;
  MemorySnapshot baseline_memory;
  MemorySnapshot after_image_memory;
  MemorySnapshot after_audio_memory;
  std::string log_final;
  std::string props_before;
  std::string props_after_image;
  std::string props_after_audio;
  std::string prom_before;
  std::string prom_after_image;
  std::string prom_after_audio;
};

std::string tower_actual(const std::string &props, const std::string &name) {
  const TowerProp tower = props_tower(props, name);
  if (!tower.present) return "<absent>";
  return std::string("available=") + (tower.available ? "yes" : "no") + " loaded=" +
         (tower.loaded ? "yes" : "no") + " state=" + tower.state;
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

RunResult run_media_scenario(const std::string &exe, const std::string &label, bool preload,
                             const std::string &model_dir, const std::string &cache_dir,
                             const std::string &test_home, const std::string &test_tmp,
                             const ReferenceVectors &references, bool expect_cold_media_compile = false) {
  RunResult result;
  result.label = label;
  result.preload = preload;
  std::vector<std::string> args = {"--metrics"};
  if (preload) args.push_back("--preload-all");
  Service service;
  bool saw_loading = false;
  int attempts = 0;
  for (;;) {
    ++attempts;
    const auto start = std::chrono::steady_clock::now();
    service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, args);
    result.ready = wait_ready(service, 900000, &saw_loading);
    result.ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (result.ready || attempts >= 3) break;
    const std::string attempt_log = read_file(service.child.output_path);
    if (!is_transient_coreml_failure(attempt_log)) break;
    save_evidence_file("t39a-preload-modality-towers.service-" + label + "-attempt" +
                           std::to_string(attempts) + "-transient-coreml.log",
                       attempt_log);
    stop_child(service.child);
    ::unlink(service.child.output_path.c_str());
  }
  expect("T39A-" + label + "-READY", "service becomes ready and reports loading while preparing towers",
         "ghost-ane-embed " + std::string(preload ? "--preload-all " : "(default lazy) ") +
             "--metrics -m <model> --cache-dir <isolated-cache>",
         "/health 200 ok; loading 503 observed during asynchronous startup; ready_ms measured; transient CoreML internal-failure startup retried up to 3 attempts",
         std::string(result.ready ? "ready=yes" : "ready=no") + "; saw_loading=" +
             (saw_loading ? "yes" : "no") + "; attempts=" + std::to_string(attempts) +
             "; ready_ms=" + fmt_double(result.ready_ms, 1),
         result.ready);
  if (!result.ready) {
    result.log_final = read_file(service.child.output_path);
    save_evidence_file("t39a-preload-modality-towers.service-" + label + ".log", result.log_final);
    stop_child(service.child);
    ::unlink(service.child.output_path.c_str());
    return result;
  }

  // Startup / ready baseline (no media traffic yet).
  result.prom_before = scrape_metrics(service);
  result.props_before = get(service.port, "/props").body;
  const std::string log_before = read_file(service.child.output_path);
  result.baseline_memory = sample_memory(service, result.prom_before);
  save_evidence_file("t39a-preload-modality-towers.metrics-" + label + "-before.prom", result.prom_before);
  save_evidence_file("t39a-preload-modality-towers.props-" + label + "-before.json", result.props_before);

  const std::string start_word = preload ? "preload requested" : "lazy-unloaded";
  const bool startup_ok = preload
                              ? has(log_before, "gemma vision tower preload requested: state=unloaded -> loading") &&
                                    has(log_before, "gemma vision tower ready: state=preloaded") &&
                                    has(log_before, "gemma audio tower preload requested: state=unloaded -> loading") &&
                                    has(log_before, "gemma audio tower ready: state=preloaded") &&
                                    has(log_before, "gemma text bucket preloaded: state=loaded function=embed_512") &&
                                    has(log_before, "preload-all: requested=yes") &&
                                    !has(log_before, "tower lazy load requested")
                              : has(log_before, "gemma vision tower: state=lazy-unloaded available=yes") &&
                                    has(log_before, "gemma audio tower: state=lazy-unloaded available=yes") &&
                                    !has(log_before, "gemma vision tower ready:") &&
                                    !has(log_before, "gemma audio tower ready:") &&
                                    !has(log_before, "tower preload requested") &&
                                    !has(log_before, "gemma text bucket lazy-loaded") &&
                                    !has(log_before, "preload-all: requested=yes");
  auto occurrences = [](const std::string &text, const std::string &needle) {
    std::size_t count = 0;
    for (std::size_t pos = 0; (pos = text.find(needle, pos)) != std::string::npos; pos += needle.size()) ++count;
    return count;
  };
  const bool cold_compile_ok =
      !expect_cold_media_compile ||
      (has(log_before, "gemma vision tower ready: state=preloaded") &&
       has(log_before, "gemma audio tower ready: state=preloaded") &&
       has(log_before, "gemma text bucket preloaded: state=loaded function=embed_512") &&
       occurrences(log_before, "cache_decision=miss") >= 2 && occurrences(log_before, "compile_calls=1") >= 2);
  const bool startup_mode_ok = startup_ok && cold_compile_ok;
  expect("T39A-" + label + "-STARTUP-MODE",
         preload ? "--preload-all compiles/loads vision, audio and shared multimodal text bucket before readiness"
                 : "default startup keeps vision/audio towers unloaded (lazy on demand)",
         "service startup log before any media request (" + start_word + ")",
         preload ? "vision+audio preload requested/ready state=preloaded, text bucket preloaded, preload-all summary, no lazy tower load"
                 : "vision+audio state=lazy-unloaded, no tower ready/preload/text-bucket lazy log before requests",
         std::string("preload_logs=") + (startup_ok ? "matched" : "missing-expected") + "; cold_compile_at_startup=" +
             (expect_cold_media_compile ? (cold_compile_ok ? "yes(miss>=2,compile_calls=1>=2)" : "no") : "not-required") +
             "; log_head=" + log_before.substr(0, std::min<std::size_t>(log_before.size(), 300)),
         startup_mode_ok);

  const bool props_before_ok =
      props_tower_is(result.props_before, "text", true, true, "loaded") &&
      props_tower_is(result.props_before, "vision", true, preload, preload ? "loaded" : "unloaded") &&
      props_tower_is(result.props_before, "audio", true, preload, preload ? "loaded" : "unloaded");
  expect("T39A-" + label + "-PROPS-BEFORE",
         preload ? "/props reports all three towers loaded before the first media request"
                 : "/props reports text loaded and vision/audio available but unloaded at startup",
         "GET /props at ready before traffic",
         preload ? "text/vision/audio available=yes loaded=yes state=loaded"
                 : "text available=yes loaded=yes state=loaded; vision/audio available=yes loaded=no state=unloaded",
         "text{" + tower_actual(result.props_before, "text") + "}; vision{" +
             tower_actual(result.props_before, "vision") + "}; audio{" +
             tower_actual(result.props_before, "audio") + "}",
         props_before_ok);

  const bool metrics_before_ok =
      metrics_tower_is(result.prom_before, "text", true, true, "loaded") &&
      metrics_tower_is(result.prom_before, "vision", true, preload, preload ? "loaded" : "unloaded") &&
      metrics_tower_is(result.prom_before, "audio", true, preload, preload ? "loaded" : "unloaded");
  expect("T39A-" + label + "-METRICS-BEFORE",
         preload ? "/metrics reports loaded/info/RSS for all towers before traffic; no invented tower memory gauge"
                 : "/metrics reports text loaded and vision/audio unloaded available before media traffic",
         "GET /metrics at ready before traffic",
         "loaded 1 only for actually loaded towers; info state matches; process RSS sample >0; memory_bytes omitted",
         "text{loaded=" + fmt_double(tower_loaded(result.prom_before, "text"), 0) + "," +
             sample_text(result.prom_before, "ghostane_modality_tower_info{tower=\"text\",state=\"loaded\",available=\"yes\"}") +
             "}; vision{loaded=" + fmt_double(tower_loaded(result.prom_before, "vision"), 0) + "}; audio{loaded=" +
             fmt_double(tower_loaded(result.prom_before, "audio"), 0) + "}",
         metrics_before_ok);

  const bool baseline_mem_ok = result.baseline_memory.cross_check_ok;
  expect("T39A-" + label + "-MEMORY-BASELINE",
         "baseline RSS/footprint gauges cross-check with independent libproc child observation",
         "GET /metrics memory gauges vs libproc proc_pid_rusage(pid) before media requests",
         "both metric and external RSS/footprint >0; difference within max(25%, 64MiB)",
         "metric_rss=" + std::to_string(result.baseline_memory.metric_rss) + " ext_rss=" +
             std::to_string(result.baseline_memory.external_rss) + " ratio=" +
             fmt_double(result.baseline_memory.rss_ratio, 4) + "; metric_footprint=" +
             std::to_string(result.baseline_memory.metric_footprint) + " ext_footprint=" +
             std::to_string(result.baseline_memory.external_footprint) + " ratio=" +
             fmt_double(result.baseline_memory.footprint_ratio, 4),
         baseline_mem_ok);

  // Pure text request remains on the short text trunk and loads no media tower.
  result.text = embed(post_json(service.port, "/v1/embeddings", "{\"input\":\"hello world\"}"));
  const std::string log_after_text = read_file(service.child.output_path);
  const bool text_ok = result.text.status == 200 && result.text.dimensions == 768 && result.text.finite &&
                       std::fabs(result.text.l2_norm - 1.0) < 1e-3 && result.text.prompt_tokens > 0;
  expect("T39A-" + label + "-TEXT-BEFORE-MEDIA",
         "text embedding works before/without media tower activation",
         "POST /v1/embeddings {input:hello world} before first media request",
         "HTTP 200, 768 finite L2 values, positive tokens",
         "status=" + std::to_string(result.text.status) + "; dims=" +
             std::to_string(result.text.dimensions) + "; norm=" + fmt_double(result.text.l2_norm, 6) + "; tokens=" +
             std::to_string(result.text.prompt_tokens),
         text_ok);

  // First image request.
  const auto image_start = std::chrono::steady_clock::now();
  result.image = embed(post_json(service.port, "/v1/embeddings", references.image_request));
  result.image_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - image_start).count();
  const std::string log_after_image = read_file(service.child.output_path);
  const std::string image_delta = log_after_image.substr(std::min(log_after_text.size(), log_after_image.size()));
  result.prom_after_image = scrape_metrics(service);
  result.props_after_image = get(service.port, "/props").body;
  result.after_image_memory = sample_memory(service, result.prom_after_image);
  save_evidence_file("t39a-preload-modality-towers.metrics-" + label + "-after-image.prom", result.prom_after_image);
  save_evidence_file("t39a-preload-modality-towers.props-" + label + "-after-image.json", result.props_after_image);
  const double image_reference_cos = cosine(result.image.values, references.image);
  const bool image_response_ok = result.image.status == 200 && result.image.dimensions == 768 &&
                                 result.image.finite && std::fabs(result.image.l2_norm - 1.0) < 1e-3 &&
                                 result.image.prompt_tokens > 0 && image_reference_cos >= 0.999;
  expect("T39A-" + label + "-IMAGE",
         "first image request succeeds against official reference vector",
         references.image_request,
         "HTTP 200, 768 finite L2 values, positive tokens, cosine vs official reference >= 0.999",
         "status=" + std::to_string(result.image.status) + "; dims=" +
             std::to_string(result.image.dimensions) + "; finite=" + (result.image.finite ? "yes" : "no") +
             "; norm=" + fmt_double(result.image.l2_norm, 6) + "; tokens=" +
             std::to_string(result.image.prompt_tokens) + "; reference_cos=" + fmt_double(image_reference_cos, 9) +
             "; first_request_ms=" + fmt_double(result.image_ms, 1),
         image_response_ok);

  const bool image_lazy_log_ok =
      preload ? !has(image_delta, "gemma vision tower") && !has(image_delta, "gemma audio tower") &&
                    !has(image_delta, "gemma text bucket") && !has(image_delta, "lazy load requested") &&
                    !has(image_delta, "compile_calls=1")
              : has(image_delta, "gemma vision tower lazy load requested: state=unloaded -> loading") &&
                    has(image_delta, "gemma vision tower ready: state=lazy-loaded function=vision_280") &&
                    has(image_delta, "gemma text bucket lazy-loaded: state=loaded function=embed_512") &&
                    !has(image_delta, "gemma audio tower ready:");
  expect("T39A-" + label + "-IMAGE-TRIGGER",
         preload ? "preloaded first image request performs no tower/text-bucket load or compile"
                 : "lazy first image request loads vision tower and shared embed_512 bucket, not audio",
         "service stderr delta produced while serving first image request",
         preload ? "no gemma vision/audio/text-bucket load/ready lines and no compile_calls=1"
                 : "vision lazy load requested + vision ready state=lazy-loaded + text bucket lazy-loaded; no audio ready",
         "delta_bytes=" + std::to_string(image_delta.size()) + "; delta_head=" +
             image_delta.substr(0, std::min<std::size_t>(image_delta.size(), 260)),
         image_lazy_log_ok);

  const bool props_after_image_ok =
      props_tower_is(result.props_after_image, "vision", true, true, "loaded") &&
      props_tower_is(result.props_after_image, "audio", true, preload, preload ? "loaded" : "unloaded") &&
      (!preload || result.props_after_image == result.props_before);
  expect("T39A-" + label + "-PROPS-AFTER-IMAGE",
         preload ? "/props remains identical after image request while all towers stay loaded"
                 : "/props updates vision tower to loaded after image request; audio remains unloaded",
         "GET /props after first image request",
         preload ? "byte-identical to ready /props; vision/audio loaded=yes state=loaded"
                 : "vision available=yes loaded=yes state=loaded; audio available=yes loaded=no state=unloaded",
         "vision{" + tower_actual(result.props_after_image, "vision") + "}; audio{" +
             tower_actual(result.props_after_image, "audio") + "}; identical_to_before=" +
             (result.props_before == result.props_after_image ? "yes" : "no"),
         props_after_image_ok);

  const bool metrics_after_image_ok =
      metrics_tower_is(result.prom_after_image, "vision", true, true, "loaded") &&
      metrics_tower_is(result.prom_after_image, "audio", true, preload, preload ? "loaded" : "unloaded");
  expect("T39A-" + label + "-METRICS-AFTER-IMAGE",
         "real vision tower lifecycle state is reflected in /metrics after image request",
         "GET /metrics after first image request",
         preload ? "vision loaded=1 state=loaded; audio still loaded=1 state=loaded"
                 : "vision loaded=1 info state=loaded available=yes; audio loaded=0 state=unloaded available=yes",
         "vision_loaded=" + fmt_double(tower_loaded(result.prom_after_image, "vision"), 0) + "; audio_loaded=" +
             fmt_double(tower_loaded(result.prom_after_image, "audio"), 0),
         metrics_after_image_ok);

  // First audio request.
  const auto audio_start = std::chrono::steady_clock::now();
  result.audio = embed(post_json(service.port, "/v1/embeddings", references.audio_request));
  result.audio_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - audio_start).count();
  const std::string log_after_audio = read_file(service.child.output_path);
  const std::string audio_delta = log_after_audio.substr(std::min(log_after_image.size(), log_after_audio.size()));
  result.prom_after_audio = scrape_metrics(service);
  result.props_after_audio = get(service.port, "/props").body;
  result.after_audio_memory = sample_memory(service, result.prom_after_audio);
  save_evidence_file("t39a-preload-modality-towers.metrics-" + label + "-after-audio.prom", result.prom_after_audio);
  save_evidence_file("t39a-preload-modality-towers.props-" + label + "-after-audio.json", result.props_after_audio);
  const double audio_reference_cos = cosine(result.audio.values, references.audio);
  const bool audio_response_ok = result.audio.status == 200 && result.audio.dimensions == 768 &&
                                 result.audio.finite && std::fabs(result.audio.l2_norm - 1.0) < 1e-3 &&
                                 result.audio.prompt_tokens > 0 && audio_reference_cos >= 0.999;
  expect("T39A-" + label + "-AUDIO",
         "first audio request succeeds against official reference vector",
         references.audio_request,
         "HTTP 200, 768 finite L2 values, positive tokens, cosine vs official reference >= 0.999",
         "status=" + std::to_string(result.audio.status) + "; dims=" +
             std::to_string(result.audio.dimensions) + "; finite=" + (result.audio.finite ? "yes" : "no") +
             "; norm=" + fmt_double(result.audio.l2_norm, 6) + "; tokens=" +
             std::to_string(result.audio.prompt_tokens) + "; reference_cos=" + fmt_double(audio_reference_cos, 9) +
             "; first_request_ms=" + fmt_double(result.audio_ms, 1),
         audio_response_ok);

  const bool audio_lazy_log_ok =
      preload ? !has(audio_delta, "gemma vision tower") && !has(audio_delta, "gemma audio tower") &&
                    !has(audio_delta, "gemma text bucket") && !has(audio_delta, "lazy load requested") &&
                    !has(audio_delta, "compile_calls=1")
              : has(audio_delta, "gemma audio tower lazy load requested: state=unloaded -> loading") &&
                    has(audio_delta, "gemma audio tower ready: state=lazy-loaded function=audio_512");
  expect("T39A-" + label + "-AUDIO-TRIGGER",
         preload ? "preloaded first audio request performs no tower/text-bucket load or compile"
                 : "lazy first audio request loads the audio tower on demand",
         "service stderr delta produced while serving first audio request",
         preload ? "no gemma vision/audio/text-bucket load/ready lines and no compile_calls=1"
                 : "audio lazy load requested + audio ready state=lazy-loaded",
         "delta_bytes=" + std::to_string(audio_delta.size()) + "; delta_head=" +
             audio_delta.substr(0, std::min<std::size_t>(audio_delta.size(), 260)),
         audio_lazy_log_ok);

  const bool props_after_audio_ok =
      props_tower_is(result.props_after_audio, "text", true, true, "loaded") &&
      props_tower_is(result.props_after_audio, "vision", true, true, "loaded") &&
      props_tower_is(result.props_after_audio, "audio", true, true, "loaded") &&
      (!preload || result.props_after_audio == result.props_before);
  expect("T39A-" + label + "-PROPS-AFTER-AUDIO",
         preload ? "/props stays byte-identical after both media requests"
                 : "/props reports all three towers loaded after both media requests",
         "GET /props after first audio request",
         preload ? "byte-identical to ready /props with all towers loaded"
                 : "text/vision/audio available=yes loaded=yes state=loaded",
         "text{" + tower_actual(result.props_after_audio, "text") + "}; vision{" +
             tower_actual(result.props_after_audio, "vision") + "}; audio{" +
             tower_actual(result.props_after_audio, "audio") + "}; identical_to_before=" +
             (result.props_before == result.props_after_audio ? "yes" : "no"),
         props_after_audio_ok);

  const bool metrics_after_audio_ok =
      metrics_tower_is(result.prom_after_audio, "text", true, true, "loaded") &&
      metrics_tower_is(result.prom_after_audio, "vision", true, true, "loaded") &&
      metrics_tower_is(result.prom_after_audio, "audio", true, true, "loaded");
  expect("T39A-" + label + "-METRICS-AFTER-AUDIO",
         "all loaded towers are observable in /metrics with real RSS samples and no fabricated memory",
         "GET /metrics after first audio request",
         "text/vision/audio loaded=1 state=loaded available=yes; process RSS sample per tower >0; memory_bytes omitted",
         "text_loaded=" + fmt_double(tower_loaded(result.prom_after_audio, "text"), 0) + "; vision_loaded=" +
             fmt_double(tower_loaded(result.prom_after_audio, "vision"), 0) + "; audio_loaded=" +
             fmt_double(tower_loaded(result.prom_after_audio, "audio"), 0),
         metrics_after_audio_ok);

  const bool after_mem_ok = result.after_audio_memory.cross_check_ok;
  expect("T39A-" + label + "-MEMORY-AFTER-MEDIA",
         "final RSS/footprint gauges cross-check with independent libproc child observation",
         "GET /metrics memory gauges vs libproc proc_pid_rusage(pid) after image+audio requests",
         "both metric and external RSS/footprint >0; difference within max(25%, 64MiB)",
         "metric_rss=" + std::to_string(result.after_audio_memory.metric_rss) + " ext_rss=" +
             std::to_string(result.after_audio_memory.external_rss) + " ratio=" +
             fmt_double(result.after_audio_memory.rss_ratio, 4) + "; metric_footprint=" +
             std::to_string(result.after_audio_memory.metric_footprint) + " ext_footprint=" +
             std::to_string(result.after_audio_memory.external_footprint) + " ratio=" +
             fmt_double(result.after_audio_memory.footprint_ratio, 4),
         after_mem_ok);

  result.log_final = read_file(service.child.output_path);
  save_evidence_file("t39a-preload-modality-towers.service-" + label + ".log", result.log_final);
  const pid_t service_pid = service.child.pid;
  const int status = stop_child(service.child);
  const bool clean = exited_ok(status);
  ::unlink(service.child.output_path.c_str());
  expect("T39A-" + label + "-SHUTDOWN", "service exits cleanly on SIGTERM (exact child pid)",
         "SIGTERM to child pid " + std::to_string(service_pid), "exit code 0",
         clean ? "exit 0" : "non-zero or signalled exit", clean);
  return result;
}

void run_text_only_scenario(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                            const std::string &test_home, const std::string &test_tmp,
                            const ReferenceVectors &references) {
  std::printf("\n[text-only + --preload-all: explicit unavailable semantics]\n");
  Service service;
  bool saw_loading = false;
  bool ready = false;
  int attempts = 0;
  for (;;) {
    ++attempts;
    service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {"--metrics", "--preload-all"});
    ready = wait_ready(service, 600000, &saw_loading);
    if (ready || attempts >= 3) break;
    const std::string attempt_log = read_file(service.child.output_path);
    if (!is_transient_coreml_failure(attempt_log)) break;
    save_evidence_file("t39a-preload-modality-towers.service-text-only-attempt" +
                           std::to_string(attempts) + "-transient-coreml.log",
                       attempt_log);
    stop_child(service.child);
    ::unlink(service.child.output_path.c_str());
  }
  expect("T39A-TEXTONLY-READY", "text-only model starts ready with --preload-all (no media tower to preload)",
         "ghost-ane-embed -m <text-only-dir> --cache-dir <cache> --metrics --preload-all",
         "/health 200 ok; transient CoreML internal-failure startup retried up to 3 attempts",
         std::string(ready ? "ready=yes" : "ready=no") + "; attempts=" + std::to_string(attempts), ready);
  if (!ready) {
    save_evidence_file("t39a-preload-modality-towers.service-text-only.log", read_file(service.child.output_path));
    stop_child(service.child);
    ::unlink(service.child.output_path.c_str());
    return;
  }
  const std::string log_before = read_file(service.child.output_path);
  const std::string props = get(service.port, "/props").body;
  const std::string models = get(service.port, "/v1/models").body;
  const std::string prom = scrape_metrics(service);
  save_evidence_file("t39a-preload-modality-towers.metrics-text-only-before.prom", prom);
  save_evidence_file("t39a-preload-modality-towers.props-text-only-before.json", props);
  const bool log_ok = has(log_before, "preload-all: requested=yes") &&
                      has(log_before, "preloaded_towers=[]") &&
                      has(log_before, "unavailable_towers=[vision,audio]") &&
                      has(log_before, "gemma vision tower: state=unavailable available=no") &&
                      has(log_before, "gemma audio tower: state=unavailable available=no") &&
                      !has(log_before, "vision tower preload requested") &&
                      !has(log_before, "audio tower preload requested");
  expect("T39A-TEXTONLY-LOG", "--preload-all logs empty preloaded set and explicit unavailable towers",
         "startup log for text-only model with --preload-all",
         "preload-all requested=yes preloaded_towers=[] unavailable_towers=[vision,audio]; no tower preload attempts",
         "log_matched=" + std::string(log_ok ? "yes" : "no"), log_ok);

  bool props_ok = false, models_ok = false;
  try {
    const ghostane::Json p = ghostane::Json::parse(props);
    const ghostane::Json *modalities = p.find("modalities");
    props_ok = modalities != nullptr && modalities->is_array() && modalities->as_array().size() == 1 &&
               modalities->as_array()[0].is_string() && modalities->as_array()[0].as_string() == "text" &&
               props_tower_is(props, "text", true, true, "loaded") &&
               props_tower_is(props, "vision", false, false, "unavailable") &&
               props_tower_is(props, "audio", false, false, "unavailable");
    const ghostane::Json m = ghostane::Json::parse(models);
    const ghostane::Json *data = m.find("data");
    const ghostane::Json *entry = data != nullptr && data->is_array() && data->as_array().size() == 1
                                      ? &data->as_array()[0]
                                      : nullptr;
    const ghostane::Json *mt = entry != nullptr ? entry->find("modality_towers") : nullptr;
    auto model_tower_is = [&](const char *name, bool available, bool loaded, const char *state) {
      const ghostane::Json *tower = mt != nullptr ? mt->find(name) : nullptr;
      if (tower == nullptr) return false;
      const ghostane::Json *a = tower->find("available");
      const ghostane::Json *l = tower->find("loaded");
      const ghostane::Json *s = tower->find("state");
      return a != nullptr && a->is_bool() && a->as_bool() == available && l != nullptr && l->is_bool() &&
             l->as_bool() == loaded && s != nullptr && s->is_string() && s->as_string() == state;
    };
    models_ok = mt != nullptr && model_tower_is("text", true, true, "loaded") &&
                model_tower_is("vision", false, false, "unavailable") &&
                model_tower_is("audio", false, false, "unavailable");
  } catch (const std::exception &) {
  }
  expect("T39A-TEXTONLY-PROPS", "text-only model reports unavailable vision/audio explicitly and never claims them loaded",
         "GET /props and GET /v1/models with no media towers",
         "modalities=[text]; text loaded; vision/audio available=no loaded=no state=unavailable",
         "props{" + tower_actual(props, "text") + "; vision " + tower_actual(props, "vision") + "; audio " +
             tower_actual(props, "audio") + "}; models_matched=" + (models_ok ? "yes" : "no"),
         props_ok && models_ok);

  const bool metrics_ok = metrics_tower_is(prom, "text", true, true, "loaded") &&
                          metrics_tower_is(prom, "vision", false, false, "unavailable") &&
                          metrics_tower_is(prom, "audio", false, false, "unavailable");
  expect("T39A-TEXTONLY-METRICS", "metrics explicitly report unavailable vision/audio with loaded=0 and no memory fabrication",
         "GET /metrics on text-only --preload-all service before traffic",
         "text loaded=1 state=loaded; vision/audio loaded=0 state=unavailable available=no; RSS samples >0; memory_bytes absent",
         "text_loaded=" + fmt_double(tower_loaded(prom, "text"), 0) + "; vision_loaded=" +
             fmt_double(tower_loaded(prom, "vision"), 0) + "; audio_loaded=" +
             fmt_double(tower_loaded(prom, "audio"), 0),
         metrics_ok);

  const EmbedReply image = embed(post_json(service.port, "/v1/embeddings", references.image_request));
  const EmbedReply audio = embed(post_json(service.port, "/v1/embeddings", references.audio_request));
  const EmbedReply text = embed(post_json(service.port, "/v1/embeddings", "{\"input\":\"hello world\"}"));
  const bool reject_ok = image.status == 501 && has(image.body, "not available") && audio.status == 501 &&
                         has(audio.body, "not available") && text.status == 200 && text.dimensions == 768 &&
                         text.finite;
  expect("T39A-TEXTONLY-REJECT-RECOVER", "missing image/audio towers reject 501 with clear diagnostic and text recovers",
         "POST image then audio then text on text-only --preload-all service",
         "image/audio HTTP 501 naming unavailable resources; text HTTP 200 768 finite; no false load claim",
         "image_status=" + std::to_string(image.status) + "; audio_status=" + std::to_string(audio.status) +
             "; text_status=" + std::to_string(text.status), reject_ok);
  const std::string prom_after = scrape_metrics(service);
  const std::string props_after = get(service.port, "/props").body;
  const bool unchanged = metrics_tower_is(prom_after, "vision", false, false, "unavailable") &&
                         metrics_tower_is(prom_after, "audio", false, false, "unavailable") &&
                         props_after == props;
  expect("T39A-TEXTONLY-NO-FALSE-LOAD", "rejected media requests never flip unavailable towers to loaded",
         "GET /metrics and /props after image/audio 501 rejections",
         "vision/audio remain unavailable/loaded=0; /props unchanged",
         "vision_loaded=" + fmt_double(tower_loaded(prom_after, "vision"), 0) + "; audio_loaded=" +
             fmt_double(tower_loaded(prom_after, "audio"), 0) + "; props_identical=" +
             (props_after == props ? "yes" : "no"),
         unchanged);
  const std::string log_final = read_file(service.child.output_path);
  save_evidence_file("t39a-preload-modality-towers.service-text-only.log", log_final);
  const int status = stop_child(service.child);
  const bool clean = exited_ok(status);
  ::unlink(service.child.output_path.c_str());
  expect("T39A-TEXTONLY-SHUTDOWN", "text-only service exits cleanly on SIGTERM", "SIGTERM to exact child pid",
         "exit code 0", clean ? "exit 0" : "non-zero or signalled exit", clean);
}


}  // namespace

int main(int argc, char **argv) {
  ::signal(SIGPIPE, SIG_IGN);
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 8) {
    std::fprintf(stderr,
                 "usage: preload_blackbox_tests <ghost-ane-embed> <vision-model-dir> <audio-model-dir> "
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
  if (vision_model_dir.empty() || ::access(vision_model_dir.c_str(), R_OK) != 0 ||
      audio_model_dir.empty() || ::access(audio_model_dir.c_str(), R_OK) != 0) {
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
  const std::string home_env = [] {
    const char *dir = std::getenv("GHOSTANE_TEST_HOME");
    return (dir != nullptr && *dir != '\0') ? std::string(dir) : std::string();
  }();
  const std::string temp_root = make_temp_dir("ghostane-t39a");
  const std::string test_home = home_env.empty() ? temp_root + "/home" : home_env;
  const std::string test_tmp = test_home + "/tmp";
  make_dirs(test_home + "/Library/Caches");
  make_dirs(test_tmp);

  const Capture help = run_capture(exe, {"--help"});
  save_evidence_file("t39a-preload-modality-towers.help.txt", help.output);
  expect("T39A-CLI-HELP", "--help documents --preload-all, default lazy and unavailable semantics",
         "ghost-ane-embed --help", "exit 0; mentions --preload-all, default, preloaded towers, unavailable",
         "exit=" + std::to_string(help.status) + "; mentions=" +
             std::string(has(help.output, "--preload-all") && has(help.output, "unavailable") ? "yes" : "no"),
         exited_ok(help.status) && has(help.output, "--preload-all") && has(help.output, "unavailable") &&
             has(help.output, "Default"));
  const Capture rejected = run_capture(
      exe, {"-m", vision_model_dir, "--self-check", "--preload-all"});
  save_evidence_file("t39a-preload-modality-towers.cli-reject.txt", rejected.output);
  const int rejected_exit = WIFEXITED(rejected.status) ? WEXITSTATUS(rejected.status) : -1;
  expect("T39A-CLI-REJECT", "--preload-all rejected outside serving mode with exit 2",
         "ghost-ane-embed -m <dir> --self-check --preload-all",
         "exit code 2; stderr names --preload-all and serving mode",
         "exit=" + std::to_string(rejected_exit) + "; output=" + rejected.output.substr(0, 180),
         rejected_exit == 2 && has(rejected.output, "--preload-all") && has(rejected.output, "serving mode"));

  ReferenceVectors references;
  if (!load_references(vision_ref_dir, images_dir, audio_ref_dir, audio_fixtures_dir, &references)) {
    std::fprintf(stderr, "cannot load official vision/audio reference vectors\n");
    return 2;
  }
  std::string text_only_dir;
  std::string both_dir;
  if (!build_model_farms(vision_model_dir, audio_model_dir, temp_root, &text_only_dir, &both_dir)) {
    std::fprintf(stderr, "cannot build read-only-backed model symlink farms\n");
    return 2;
  }
  const std::string warm_cache = temp_root + "/cache-warm";
  make_dirs(warm_cache);
  if (!warm_cache_env.empty()) {
    if (!clone_regular_files(warm_cache_env, warm_cache)) {
      std::fprintf(stderr, "cannot clone warm cache from '%s'\n", warm_cache_env.c_str());
      return 2;
    }
  }
  if (!warm_audio_cache_env.empty()) {
    if (!clone_regular_files(fs::path(warm_audio_cache_env) / "coreml_audio", fs::path(warm_cache) / "coreml_audio")) {
      std::fprintf(stderr, "cannot clone warm audio cache from '%s'\n", warm_audio_cache_env.c_str());
      return 2;
    }
  }
  seed_compiled_artifact(text_only_dir, warm_cache, "embeddinggemma-2", "embed_64");
  seed_compiled_artifact(both_dir, warm_cache, "embeddinggemma-2", "embed_64");
  const std::string cold_preload_cache = temp_root + "/cache-cold-preload";
  if (!clone_regular_files(warm_cache, cold_preload_cache)) {
    std::fprintf(stderr, "cannot create cold media cache clone\n");
    return 2;
  }
  clear_media_cache_entries(cold_preload_cache);

  std::printf("\n[text-only model with --preload-all]\n");
  run_text_only_scenario(exe, text_only_dir, warm_cache, test_home, test_tmp, references);

  std::printf("\n[warm cache: default lazy vs explicit --preload-all with available vision+audio]\n");
  const RunResult lazy_warm =
      run_media_scenario(exe, "lazy-warm", false, both_dir, warm_cache, test_home, test_tmp, references);
  const RunResult preload_warm =
      run_media_scenario(exe, "preload-warm", true, both_dir, warm_cache, test_home, test_tmp, references);

  std::printf("\n[cold media cache: explicit --preload-all compile placement before readiness]\n");
  const RunResult preload_cold = run_media_scenario(exe, "preload-cold", true, both_dir, cold_preload_cache,
                                                    test_home, test_tmp, references, true);

  // Cross-mode vector equality and comparison records.
  std::printf("\n[cross-mode comparison: memory, first request, vectors]\n");
  auto compare_vectors = [&](const std::string &id, const std::string &title, const RunResult &a, const RunResult &b) {
    const double image_cos = cosine(a.image.values, b.image.values);
    const double image_max = max_abs_diff(a.image.values, b.image.values);
    const double audio_cos = cosine(a.audio.values, b.audio.values);
    const double audio_max = max_abs_diff(a.audio.values, b.audio.values);
    const bool pass = image_cos >= 0.999999 && image_max >= 0.0 && image_max <= 1e-5 && audio_cos >= 0.999999 &&
                      audio_max >= 0.0 && audio_max <= 1e-5;
    expect(id, title, a.label + " vs " + b.label + " real HTTP embedding outputs",
           "cosine >= 0.999999 and max_abs <= 1e-5 for both image and audio vectors",
           "image_cos=" + fmt_double(image_cos, 9) + "; image_max_abs=" + fmt_double(image_max, 9) +
               "; audio_cos=" + fmt_double(audio_cos, 9) + "; audio_max_abs=" + fmt_double(audio_max, 9), pass);
  };
  compare_vectors("T39A-VECTOR-LAZY-VS-PRELOAD-WARM", "preloaded and lazy warm vectors are numerically equivalent",
                   lazy_warm, preload_warm);
  compare_vectors("T39A-VECTOR-LAZY-WARM-VS-PRELOAD-COLD",
                   "preloaded cold-compiled and default lazy warm vectors are numerically equivalent",
                   lazy_warm, preload_cold);

  // Memory comparison: record independent repeated/paired observations for both startup modes.
  // Do not assert a direction from a single sample under concurrent host load: macOS memory
  // pressure can reclaim/compress clean or purgeable pages between scrapes while RSS and
  // phys_footprint report different accounting quantities. Both per-stage observations must
  // be valid and cross-checked against the independent libproc child observation.
  const std::uint64_t lazy_baseline_rss = lazy_warm.baseline_memory.external_rss;
  const std::uint64_t preload_baseline_rss = preload_warm.baseline_memory.external_rss;
  const std::uint64_t lazy_final_rss = lazy_warm.after_audio_memory.external_rss;
  const std::uint64_t preload_final_rss = preload_warm.after_audio_memory.external_rss;
  const std::uint64_t lazy_baseline_footprint = lazy_warm.baseline_memory.external_footprint;
  const std::uint64_t preload_baseline_footprint = preload_warm.baseline_memory.external_footprint;
  const std::uint64_t lazy_final_footprint = lazy_warm.after_audio_memory.external_footprint;
  const std::uint64_t preload_final_footprint = preload_warm.after_audio_memory.external_footprint;
  auto signed_difference = [](std::uint64_t left, std::uint64_t right) {
    return static_cast<double>(static_cast<long long>(left) - static_cast<long long>(right));
  };
  const double baseline_relative_rss_delta =
      lazy_baseline_rss > 0 ? signed_difference(preload_baseline_rss, lazy_baseline_rss) /
                                  static_cast<double>(lazy_baseline_rss)
                            : 0.0;
  const double final_relative_rss_delta =
      lazy_final_rss > 0 ? signed_difference(preload_final_rss, lazy_final_rss) / static_cast<double>(lazy_final_rss)
                         : 0.0;
  const double convergence_ratio = lazy_final_footprint > 0
                                      ? std::fabs(signed_difference(preload_final_footprint, lazy_final_footprint)) /
                                            static_cast<double>(lazy_final_footprint)
                                      : 0.0;
  auto signed_delta = [](std::uint64_t preload_value, std::uint64_t lazy_value) {
    return static_cast<long long>(preload_value) - static_cast<long long>(lazy_value);
  };
  const bool baseline_memory_ok = lazy_warm.baseline_memory.cross_check_ok && preload_warm.baseline_memory.cross_check_ok &&
                                  lazy_baseline_rss > 0 && preload_baseline_rss > 0 && lazy_baseline_footprint > 0 &&
                                  preload_baseline_footprint > 0;
  expect("T39A-MEMORY-BASELINE-COMPARISON",
         "records both startup modes baseline RSS/physical footprint and deltas at ready before media traffic",
         "independent libproc proc_pid_rusage for lazy-warm and preload-warm at baseline; both cross-checked with /metrics",
         "both modes have valid non-zero RSS/footprint; comparative deltas recorded without assuming a direction under host memory pressure",
         "lazy{ext_rss=" + std::to_string(lazy_baseline_rss) + ",ext_footprint=" +
             std::to_string(lazy_baseline_footprint) + "}; preload{ext_rss=" + std::to_string(preload_baseline_rss) +
             ",ext_footprint=" + std::to_string(preload_baseline_footprint) + "}; preload_minus_lazy{rss=" +
             std::to_string(signed_delta(preload_baseline_rss, lazy_baseline_rss)) + ",footprint=" +
             std::to_string(signed_delta(preload_baseline_footprint, lazy_baseline_footprint)) + "}",
         baseline_memory_ok);
  const bool final_memory_ok = lazy_warm.after_audio_memory.cross_check_ok && preload_warm.after_audio_memory.cross_check_ok &&
                               lazy_final_rss > 0 && preload_final_rss > 0 && lazy_final_footprint > 0 &&
                               preload_final_footprint > 0;
  expect("T39A-MEMORY-AFTER-MEDIA-COMPARISON",
         "records both startup modes RSS/physical footprint and deltas after serving image and audio requests",
         "independent libproc proc_pid_rusage for lazy-warm and preload-warm after image+audio; both cross-checked with /metrics",
         "both modes have valid non-zero RSS/footprint; comparative deltas recorded; ratio is descriptive under host memory pressure",
         "lazy{ext_rss=" + std::to_string(lazy_final_rss) + ",ext_footprint=" + std::to_string(lazy_final_footprint) +
             "}; preload{ext_rss=" + std::to_string(preload_final_rss) + ",ext_footprint=" +
             std::to_string(preload_final_footprint) + "}; preload_minus_lazy{rss=" +
             std::to_string(signed_delta(preload_final_rss, lazy_final_rss)) + ",footprint=" +
             std::to_string(signed_delta(preload_final_footprint, lazy_final_footprint)) + "}; footprint_relative_delta=" +
             fmt_double(convergence_ratio, 4),
         final_memory_ok);

  // First-request timing comparison, warm and cold: preloading moves preparation before readiness.
  const bool warm_image_faster = preload_warm.image_ms < lazy_warm.image_ms;
  const bool warm_audio_faster = preload_warm.audio_ms < lazy_warm.audio_ms;
  expect("T39A-LATENCY-WARM-FIRST-IMAGE",
         "preloaded warm first image request is faster than lazy warm first image request",
         "time POST /v1/embeddings image on preload-warm vs lazy-warm",
         "preload first_image_ms < lazy first_image_ms; lazy log shows tower load while preload log shows none",
         "lazy_ms=" + fmt_double(lazy_warm.image_ms, 1) + "; preload_ms=" + fmt_double(preload_warm.image_ms, 1),
         warm_image_faster);
  expect("T39A-LATENCY-WARM-FIRST-AUDIO",
         "preloaded warm first audio request is faster than lazy warm first audio request",
         "time POST /v1/embeddings audio on preload-warm vs lazy-warm",
         "preload first_audio_ms < lazy first_audio_ms; lazy log shows tower load while preload log shows none",
         "lazy_ms=" + fmt_double(lazy_warm.audio_ms, 1) + "; preload_ms=" + fmt_double(preload_warm.audio_ms, 1),
         warm_audio_faster);
  const bool cold_startup_slower = preload_cold.ready_ms > lazy_warm.ready_ms;
  const bool cold_first_image_faster = preload_cold.image_ms < lazy_warm.image_ms;
  const bool cold_first_audio_faster = preload_cold.audio_ms < lazy_warm.audio_ms;
  expect("T39A-LATENCY-COLD-PRELOAD-VS-WARM-LAZY",
         "cold-media preload moves compile cost into startup before ready; first media requests have no cold compile",
         "ready_ms and first request latencies on lazy-warm vs cold-media preload-cold; cold preload startup logs show compile_calls=1",
         "cold preload ready_ms > warm lazy ready_ms; cold preload first image/audio ms < warm lazy first image/audio ms; cold preload first request logs show no tower/text-bucket compile/load",
         "ready_ms lazy_warm=" + fmt_double(lazy_warm.ready_ms, 1) + " preload_cold=" +
             fmt_double(preload_cold.ready_ms, 1) + "; image_ms lazy_warm=" + fmt_double(lazy_warm.image_ms, 1) +
             " preload_cold=" + fmt_double(preload_cold.image_ms, 1) + "; audio_ms lazy_warm=" +
             fmt_double(lazy_warm.audio_ms, 1) + " preload_cold=" + fmt_double(preload_cold.audio_ms, 1),
         cold_startup_slower && cold_first_image_faster && cold_first_audio_faster);

  // Save machine-readable evidence report.
  if (const char *report_path = std::getenv("GHOSTANE_TEST_EVIDENCE_JSON"); report_path != nullptr && *report_path != '\0') {
    char stamp[64];
    const std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    utsname name{};
    ::uname(&name);
    auto S = [](const std::string &value) { return ghostane::Json(value); };
    auto I = [](long long value) { return ghostane::Json(value); };
    auto F = [](double value) { return ghostane::Json(value); };
    auto B = [](bool value) { return ghostane::Json(value); };
    ghostane::Json report = ghostane::Json::object();
    report.set("issue", S("Ghost233/GhostAneEmbed#51"));
    report.set("ticket", S("T39a preload all available modality towers"));
    report.set("generated_at_utc", S(stamp));
    report.set("runtime_version", S("ghost-ane-embed 0.1.0"));
    report.set("host", S(std::string(name.sysname) + " " + name.release + " " + name.machine));
    ghostane::Json inputs = ghostane::Json::object();
    inputs.set("exe", S(exe));
    inputs.set("vision_model_dir_readonly", S(vision_model_dir));
    inputs.set("audio_model_dir_readonly", S(audio_model_dir));
    inputs.set("warm_cache_source", S(warm_cache_env));
    inputs.set("warm_audio_cache_source", S(warm_audio_cache_env));
    inputs.set("warm_cache_clone", S(warm_cache));
    inputs.set("temp_root", S(temp_root));
    inputs.set("home", S(test_home));
    inputs.set("tmp", S(test_tmp));
    inputs.set("vision_ref_dir", S(vision_ref_dir));
    inputs.set("audio_ref_dir", S(audio_ref_dir));
    inputs.set("audio_fixtures_dir", S(audio_fixtures_dir));
    report.set("inputs", inputs);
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
    auto run_json = [&](const RunResult &run) {
      ghostane::Json item = ghostane::Json::object();
      item.set("preload_all", B(run.preload));
      item.set("ready", B(run.ready));
      item.set("ready_ms", F(run.ready_ms));
      item.set("first_image_request_ms", F(run.image_ms));
      item.set("first_audio_request_ms", F(run.audio_ms));
      item.set("text_status", I(run.text.status));
      item.set("image_status", I(run.image.status));
      item.set("image_dimensions", I(static_cast<long long>(run.image.dimensions)));
      item.set("image_l2_norm", F(run.image.l2_norm));
      item.set("image_prompt_tokens", I(run.image.prompt_tokens));
      item.set("image_reference_cosine", F(cosine(run.image.values, references.image)));
      item.set("audio_status", I(run.audio.status));
      item.set("audio_dimensions", I(static_cast<long long>(run.audio.dimensions)));
      item.set("audio_l2_norm", F(run.audio.l2_norm));
      item.set("audio_prompt_tokens", I(run.audio.prompt_tokens));
      item.set("audio_reference_cosine", F(cosine(run.audio.values, references.audio)));
      item.set("baseline_memory", memory_json(run.baseline_memory));
      item.set("after_image_memory", memory_json(run.after_image_memory));
      item.set("after_audio_memory", memory_json(run.after_audio_memory));
      item.set("props_before_modality_towers", [&]() {
        try {
          const ghostane::Json p = ghostane::Json::parse(run.props_before);
          const ghostane::Json *t = p.find("modality_towers");
          return t != nullptr ? ghostane::Json(*t) : ghostane::Json::object();
        } catch (const std::exception &) {
          return ghostane::Json::object();
        }
      }());
      item.set("props_after_image_equals_before", B(run.props_after_image == run.props_before));
      item.set("props_after_audio_equals_before", B(run.props_after_audio == run.props_before));
      ghostane::Json metrics_towers = ghostane::Json::object();
      for (const char *tower : {"text", "vision", "audio"}) {
        ghostane::Json t = ghostane::Json::object();
        t.set("loaded_before", F(tower_loaded(run.prom_before, tower)));
        t.set("loaded_after_image", F(tower_loaded(run.prom_after_image, tower)));
        t.set("loaded_after_audio", F(tower_loaded(run.prom_after_audio, tower)));
        t.set("memory_bytes_gauge_absent", B(tower_memory_absent(run.prom_before, tower) &&
                                              tower_memory_absent(run.prom_after_image, tower) &&
                                              tower_memory_absent(run.prom_after_audio, tower)));
        metrics_towers.set(tower, t);
      }
      item.set("metrics_tower_loaded", metrics_towers);
      return item;
    };
    ghostane::Json runs = ghostane::Json::object();
    runs.set("lazy_warm", run_json(lazy_warm));
    runs.set("preload_warm", run_json(preload_warm));
    runs.set("preload_cold", run_json(preload_cold));
    report.set("runs", runs);
    ghostane::Json comparisons = ghostane::Json::object();
    comparisons.set("warm_preload_baseline_footprint_bytes", F(static_cast<double>(preload_baseline_footprint)));
    comparisons.set("warm_lazy_baseline_footprint_bytes", F(static_cast<double>(lazy_baseline_footprint)));
    comparisons.set("warm_lazy_final_footprint_bytes", F(static_cast<double>(lazy_final_footprint)));
    comparisons.set("warm_preload_final_footprint_bytes", F(static_cast<double>(preload_final_footprint)));
    comparisons.set("warm_lazy_baseline_rss_bytes", F(static_cast<double>(lazy_baseline_rss)));
    comparisons.set("warm_preload_baseline_rss_bytes", F(static_cast<double>(preload_baseline_rss)));
    comparisons.set("warm_lazy_final_rss_bytes", F(static_cast<double>(lazy_final_rss)));
    comparisons.set("warm_preload_final_rss_bytes", F(static_cast<double>(preload_final_rss)));
    comparisons.set("warm_baseline_rss_delta_bytes",
                    I(static_cast<long long>(preload_baseline_rss) - static_cast<long long>(lazy_baseline_rss)));
    comparisons.set("warm_baseline_footprint_delta_bytes",
                    I(static_cast<long long>(preload_baseline_footprint) - static_cast<long long>(lazy_baseline_footprint)));
    comparisons.set("warm_after_media_rss_delta_bytes",
                    I(static_cast<long long>(preload_final_rss) - static_cast<long long>(lazy_final_rss)));
    comparisons.set("warm_after_media_footprint_delta_bytes",
                    I(static_cast<long long>(preload_final_footprint) - static_cast<long long>(lazy_final_footprint)));
    comparisons.set("warm_baseline_rss_relative_delta", F(baseline_relative_rss_delta));
    comparisons.set("warm_after_media_rss_relative_delta", F(final_relative_rss_delta));
    comparisons.set("warm_after_media_footprint_relative_delta", F(convergence_ratio));
    comparisons.set("warm_image_vector_cosine", F(cosine(lazy_warm.image.values, preload_warm.image.values)));
    comparisons.set("warm_image_vector_max_abs", F(max_abs_diff(lazy_warm.image.values, preload_warm.image.values)));
    comparisons.set("warm_audio_vector_cosine", F(cosine(lazy_warm.audio.values, preload_warm.audio.values)));
    comparisons.set("warm_audio_vector_max_abs", F(max_abs_diff(lazy_warm.audio.values, preload_warm.audio.values)));
    comparisons.set("lazy_warm_vs_preload_cold_image_vector_cosine",
                    F(cosine(lazy_warm.image.values, preload_cold.image.values)));
    comparisons.set("lazy_warm_vs_preload_cold_audio_vector_cosine",
                    F(cosine(lazy_warm.audio.values, preload_cold.audio.values)));
    comparisons.set("cold_preload_ready_ms", F(preload_cold.ready_ms));
    comparisons.set("cold_preload_first_image_ms", F(preload_cold.image_ms));
    comparisons.set("cold_preload_first_audio_ms", F(preload_cold.audio_ms));
    report.set("comparisons", comparisons);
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

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}