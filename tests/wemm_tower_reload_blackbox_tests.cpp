// T54d cross-family modality tower reload acceptance for WeMM private ANE.
// Drives the real ghost-ane-embed process (CLI + HTTP only) through default
// lazy loading, explicit --preload-modalities, --modality-idle-timeout idle
// release, on-demand reload, mixed interleaved image+audio+text requests,
// concurrent requests racing the idle deadline, text trunk continuity and
// independent libproc memory observation before/after release.

#include <arpa/inet.h>
#include <fcntl.h>
#include <libproc.h>
#include <netinet/in.h>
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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "json_dom.h"
#include "wemm_npz.h"

extern char **environ;
namespace fs = std::filesystem;

namespace {
int g_checks = 0;
int g_failures = 0;
std::string g_prefix = "t54d-wemm";

struct Record {
  std::string id, title, input, expected, actual;
  bool pass = false;
};
std::vector<Record> g_records;

void expect(const std::string &id, const std::string &title, const std::string &input,
            const std::string &expected, const std::string &actual, bool pass) {
  ++g_checks;
  if (!pass) ++g_failures;
  std::printf("%s %-40s %s\n", pass ? "ok  " : "FAIL", id.c_str(), title.c_str());
  std::printf("     input:    %s\n     expected: %s\n     actual:   %s\n", input.c_str(), expected.c_str(),
              actual.c_str());
  g_records.push_back(Record{id, title, input, expected, actual, pass});
}
bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }
int count_occurrences(const std::string &text, const std::string &needle) {
  if (needle.empty()) return 0;
  int count = 0;
  for (std::size_t pos = 0; (pos = text.find(needle, pos)) != std::string::npos; pos += needle.size()) ++count;
  return count;
}
std::string fmt(double value, int precision = 6) {
  char buffer[96];
  std::snprintf(buffer, sizeof(buffer), "%.*f", precision, value);
  return buffer;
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
void save_evidence(const std::string &suffix, const std::string &content) {
  const char *dir = std::getenv("GHOSTANE_TEST_EVIDENCE_DIR");
  if (dir == nullptr || *dir == '\0') return;
  make_dirs(dir);
  write_text(std::string(dir) + "/" + g_prefix + "." + suffix, content);
}
std::string make_temp_dir(const std::string &name) {
  const char *tmp = std::getenv("TMPDIR");
  std::string pattern = std::string(tmp ? tmp : "/tmp") + "/" + name + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) { std::perror("mkdtemp"); std::exit(2); }
  return std::string(created);
}
void remove_tree(const std::string &path) { std::error_code ec; fs::remove_all(path, ec); }

double cosine(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
double l2_norm(const std::vector<double> &v) {
  double s = 0;
  for (double x : v) s += x * x;
  return std::sqrt(s);
}
double max_abs_diff(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size()) return -1.0;
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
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

struct HttpResult { int status = 0; std::string body; };
HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body, int timeout_seconds = 300) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{timeout_seconds, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (method == "POST") request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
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
      if (header.rfind("HTTP/1.", 0) == 0 && space != std::string::npos) result.status = std::atoi(header.c_str() + space + 1);
      result.body = raw.substr(header_end + 4);
    }
  }
  ::close(fd);
  return result;
}
HttpResult post_json(std::uint16_t port, const std::string &path, const std::string &body, int timeout_seconds = 300) {
  return http_request(port, "POST", path, body, timeout_seconds);
}

struct Service {
  pid_t pid = -1;
  std::uint16_t port = 0;
  std::string log_path;
  bool exited = false;
  int exit_status = -1;
};

std::vector<std::string> build_env(const std::string &home, const std::string &tmpdir) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("HOME=", 0) == 0 || entry.rfind("CFFIXED_USER_HOME=", 0) == 0 || entry.rfind("TMPDIR=", 0) == 0) continue;
    env.push_back(entry);
  }
  env.push_back("HOME=" + home);
  env.push_back("CFFIXED_USER_HOME=" + home);
  env.push_back("TMPDIR=" + tmpdir);
  return env;
}

Service spawn_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &work_dir, bool preload, int attempt) {
  Service s;
  s.port = reserve_free_port();
  const std::string home = work_dir + "/home-" + std::to_string(attempt);
  remove_tree(home);
  fs::create_directories(home);
  s.log_path = work_dir + "/service-" + std::to_string(attempt) + ".log";
  std::vector<std::string> args = {exe, "-m", model_dir, "--cache-dir", cache_dir, "--metrics",
                                   "--modality-idle-timeout", "2", "-np", "4", "--host", "127.0.0.1",
                                   "--port", std::to_string(s.port)};
  if (preload) args.push_back("--preload-modalities");
  std::vector<std::string> env = build_env(home, home);
  std::vector<char *> argv;
  for (std::string &a : args) argv.push_back(a.data());
  argv.push_back(nullptr);
  std::vector<char *> envp;
  for (std::string &e : env) envp.push_back(e.data());
  envp.push_back(nullptr);
  const int out_fd = ::open((work_dir + "/service-" + std::to_string(attempt) + ".out").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  const int err_fd = ::open(s.log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, err_fd, STDERR_FILENO);
  if (::posix_spawn(&s.pid, exe.c_str(), &actions, nullptr, argv.data(), envp.data()) != 0) {
    std::perror("posix_spawn");
    std::exit(2);
  }
  posix_spawn_file_actions_destroy(&actions);
  ::close(out_fd);
  ::close(err_fd);
  return s;
}

int stop_service(Service &s) {
  if (s.pid <= 0 || s.exited) return s.exit_status;
  ::kill(s.pid, SIGTERM);
  for (int i = 0; i < 300; ++i) {
    int status = 0;
    const pid_t r = ::waitpid(s.pid, &status, WNOHANG);
    if (r == s.pid) { s.exited = true; s.exit_status = status; return status; }
    ::usleep(50 * 1000);
  }
  ::kill(s.pid, SIGKILL);
  int status = 0;
  ::waitpid(s.pid, &status, 0);
  s.exited = true;
  s.exit_status = status;
  return status;
}
bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

bool wait_ready(Service &s, int timeout_seconds, bool *saw_loading) {
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    int status = 0;
    const pid_t r = ::waitpid(s.pid, &status, WNOHANG);
    if (r == s.pid) { s.exited = true; s.exit_status = status; return false; }
    const HttpResult health = http_request(s.port, "GET", "/health", "", 5);
    if (health.status == 503 && saw_loading != nullptr) *saw_loading = true;
    if (health.status == 200) return true;
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(timeout_seconds)) return false;
    ::usleep(50 * 1000);
  }
}

struct MemorySample {
  std::uint64_t metric_rss = 0, metric_footprint = 0, ext_rss = 0, ext_footprint = 0;
  bool cross_check_ok = false;
};
double metric_or_zero(const std::string &prom, const std::string &name) {
  // Match only a sample line, never the "# HELP <name> ..." text line.
  const std::string prefix = name + " ";
  std::size_t pos = prom.find(prefix);
  while (pos != std::string::npos) {
    const bool line_start = pos == 0 || prom[pos - 1] == '\n';
    if (line_start) return std::atof(prom.c_str() + pos + prefix.size());
    pos = prom.find(prefix, pos + 1);
  }
  return 0.0;
}
bool memory_close(std::uint64_t a, std::uint64_t b) {
  const std::uint64_t diff = a > b ? a - b : b - a;
  const std::uint64_t slack = std::max<std::uint64_t>(b / 4, 64ull * 1024ull * 1024ull);
  return diff <= slack;
}
MemorySample sample_memory(const Service &s) {
  MemorySample m;
  const std::string prom = http_request(s.port, "GET", "/metrics", "").body;
  m.metric_rss = static_cast<std::uint64_t>(metric_or_zero(prom, "ghostane_process_resident_memory_bytes"));
  m.metric_footprint = static_cast<std::uint64_t>(metric_or_zero(prom, "ghostane_process_physical_footprint_bytes"));
  rusage_info_v0 rusage{};
  if (::proc_pid_rusage(s.pid, RUSAGE_INFO_V0, reinterpret_cast<rusage_info_t *>(&rusage)) == 0) {
    m.ext_rss = rusage.ri_resident_size;
    m.ext_footprint = rusage.ri_phys_footprint;
  }
  m.cross_check_ok = m.metric_rss > 0 && m.metric_footprint > 0 && m.ext_rss > 0 && m.ext_footprint > 0 &&
                     memory_close(m.metric_rss, m.ext_rss) && memory_close(m.metric_footprint, m.ext_footprint);
  return m;
}

struct TowerProp { bool present = false, available = false, loaded = false; std::string state; };
TowerProp props_tower(const std::string &body, const std::string &name) {
  TowerProp result;
  try {
    const ghostane::Json root = ghostane::Json::parse(body);
    const ghostane::Json *towers = root.find("modality_towers");
    const ghostane::Json *tower = towers != nullptr ? towers->find(name) : nullptr;
    if (tower == nullptr || !tower->is_object()) return result;
    const auto *a = tower->find("available");
    const auto *l = tower->find("loaded");
    const auto *st = tower->find("state");
    if (a == nullptr || l == nullptr || st == nullptr) return result;
    result.present = true;
    result.available = a->is_bool() && a->as_bool();
    result.loaded = l->is_bool() && l->as_bool();
    result.state = st->is_string() ? st->as_string() : std::string();
  } catch (const std::exception &) { result.present = false; }
  return result;
}
bool props_tower_is(const std::string &body, const std::string &name, bool available, bool loaded,
                    const std::string &state) {
  const TowerProp t = props_tower(body, name);
  return t.present && t.available == available && t.loaded == loaded && t.state == state;
}
std::string tower_summary(const std::string &body) {
  std::string out;
  for (const char *name : {"text", "vision", "audio"}) {
    const TowerProp t = props_tower(body, name);
    if (!out.empty()) out += "; ";
    out += std::string(name) + "{available=" + (t.available ? "yes" : "no") + " loaded=" +
           (t.loaded ? "yes" : "no") + " state=" + t.state + "}";
  }
  return out;
}
bool metrics_tower_is(const std::string &prom, const std::string &tower, bool available, bool loaded,
                      const std::string &state) {
  const std::string loaded_needle = "ghostane_modality_tower_loaded{tower=\"" + tower + "\"} " + (loaded ? "1" : "0");
  const std::string info_needle = "ghostane_modality_tower_info{tower=\"" + tower + "\",state=\"" + state +
                                  "\",available=\"" + (available ? "yes" : "no") + "\"} 1";
  return has(prom, loaded_needle) && has(prom, info_needle);
}

struct EmbedReply {
  int status = 0;
  std::string body;
  int64_t prompt_tokens = -1;
  std::size_t dimensions = 0;
  bool finite = true;
  double norm = 0.0;
  std::vector<double> values;
};
EmbedReply embed(HttpResult http) {
  EmbedReply reply;
  reply.status = http.status;
  reply.body = http.body;
  if (http.status != 200) return reply;
  try {
    const ghostane::Json root = ghostane::Json::parse(http.body);
    if (const auto *usage = root.find("usage"); usage != nullptr) {
      if (const auto *p = usage->find("prompt_tokens"); p != nullptr && p->is_number()) reply.prompt_tokens = static_cast<int64_t>(p->as_number());
    }
    const ghostane::Json *data = root.find("data");
    if (data != nullptr && data->is_array() && data->as_array().size() == 1) {
      const ghostane::Json *embedding = data->as_array()[0].find("embedding");
      if (embedding != nullptr && embedding->is_array()) {
        reply.dimensions = embedding->as_array().size();
        for (const auto &item : embedding->as_array()) {
          if (!item.is_number() || !std::isfinite(item.as_number())) { reply.finite = false; continue; }
          reply.values.push_back(item.as_number());
        }
        reply.norm = l2_norm(reply.values);
      }
    }
  } catch (const std::exception &) { reply.status = -1; }
  return reply;
}
EmbedReply embed_body(uint16_t port, const std::string &body, int timeout_seconds = 300) {
  return embed(post_json(port, "/v1/embeddings", body, timeout_seconds));
}
bool valid_embedding(const EmbedReply &r) {
  return r.status == 200 && r.dimensions == 1024 && r.finite && r.prompt_tokens > 0 &&
         std::fabs(r.norm - 1.0) <= 0.02;
}
std::string json_string(const std::string &value) { return ghostane::Json(value).dump(-1); }
double reference_cosine(const EmbedReply &reply, const std::string &npz_path) {
  const auto npz = ghostane::read_npz(npz_path);
  const auto &ref_float = npz.at("final").values;
  std::vector<double> ref(ref_float.begin(), ref_float.end());
  return cosine(reply.values, ref);
}

struct ScenarioResult {
  bool ready = false;
  int attempts = 0;
  double ready_ms = 0.0;
  MemorySample mem_ready, mem_media_loaded, mem_after_release, mem_after_reload, mem_final_release;
  std::uint64_t peak_rss = 0, peak_footprint = 0;
  EmbedReply text_before, image_before, audio_before, mixed_before;
  EmbedReply text_after_release, image_reload, audio_reload, mixed_reload, text_final;
  double image_ref_cos = -2.0, audio_ref_cos = -2.0, mixed_ref_cos = -2.0;
  double image_pre_post_cos = -2.0, audio_pre_post_cos = -2.0, mixed_pre_post_cos = -2.0;
  double image_max_abs = -1.0, audio_max_abs = -1.0, mixed_max_abs = -1.0;
  double idle_observe_s = 0.0, final_observe_s = 0.0;
  int text_stream_count = 0;
  bool text_stream_all_ok = false;
  double text_stream_max_abs = -1.0;
  int burst_count = 0;
  bool burst_all_ok = false;
  double burst_elapsed_ms = 0.0;
  int release_events_before_burst = 0, release_events_after_burst = 0, release_events_final = 0;
  std::string props_ready, props_released, props_after_image, props_after_audio, props_final;
  std::string log_final;
  int exit_status = -1;
};

ScenarioResult run_scenario(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                            const std::string &refs_root, const std::string &work_dir, bool preload) {
  ScenarioResult result;
  const std::string tag = preload ? "preload" : "lazy";
  const std::string idp = "T54D-WEMM-" + std::string(preload ? "PRELOAD-" : "LAZY-");
  g_prefix = "t54d-wemm-" + tag;
  const std::string image_path = refs_root + "/wemm_vision_reference/images/square_gradient_96x96.png";
  const std::string audio_path = refs_root + "/wemm_audio_reference/audio/tone440_0.8s.wav";
  const std::string vision_npz = refs_root + "/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision/image-square-only.npz";
  const std::string audio_npz = refs_root + "/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio/audio-tone-short-only.npz";
  const std::string interleave_npz = refs_root + "/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave/interleave-image-text-audio.npz";
  const std::string text_body = R"({"input":"hello world"})";
  const std::string image_body = "{\"input\":{\"image\":" + json_string(image_path) + "}}";
  const std::string audio_body = "{\"input\":{\"audio\":" + json_string(audio_path) + "}}";
  const std::string mixed_body = "{\"input\":[{\"text\":\"before\"},{\"image\":" + json_string(image_path) +
                                 "},{\"text\":\"between\"},{\"audio\":" + json_string(audio_path) +
                                 "},{\"text\":\"after\"}]}";

  Service svc;
  bool saw_loading = false;
  for (;;) {
    ++result.attempts;
    const auto start = std::chrono::steady_clock::now();
    svc = spawn_service(exe, model_dir, cache_dir, work_dir, preload, result.attempts);
    result.ready = wait_ready(svc, 600, &saw_loading);
    result.ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (result.ready || result.attempts >= 3) break;
    const std::string log = read_file(svc.log_path);
    stop_service(svc);
    if (!has(log, "no ANE resources") && !has(log, "Failed to construct compute plan")) break;
    ::usleep(2 * 1000 * 1000);
  }
  if (!result.ready) {
    result.log_final = read_file(svc.log_path);
    save_evidence("service.log", result.log_final);
    if (!svc.exited) stop_service(svc);
    expect(idp + "READY", "real WeMM engine reaches /health 200", "spawn ghost-ane-embed with " + tag + " mode",
           "/health 200 ok", "attempts=" + std::to_string(result.attempts) + "; log_tail=" + result.log_final.substr(result.log_final.size() > 1200 ? result.log_final.size() - 1200 : 0), false);
    return result;
  }
  const auto update_peak = [&](const MemorySample &m) {
    result.peak_rss = std::max(result.peak_rss, m.ext_rss);
    result.peak_footprint = std::max(result.peak_footprint, m.ext_footprint);
  };
  std::string log = read_file(svc.log_path);
  const std::string idle_config = "modality idle unload: timeout_seconds=2 enabled=yes default=disabled towers=[vision,audio] shared_text_bucket=none text_trunk=always-online engine=wemm-private-ane";
  if (preload) {
    const bool ok = has(log, "preload-all: requested=yes preloaded_towers=[vision,audio] lazy_unloaded_towers=[]") &&
                    has(log, "wemm vision tower: preload requested: state=unloaded -> loading") &&
                    has(log, "wemm vision tower ready: state=preloaded") &&
                    has(log, "wemm audio tower: preload requested: state=unloaded -> loading") &&
                    has(log, "wemm audio tower ready: state=preloaded") && has(log, idle_config);
    expect(idp + "STARTUP-PRELOAD", "--preload-modalities prepares vision/audio towers and idle timer before readiness",
           "ghost-ane-embed -m <wemm> --preload-modalities --modality-idle-timeout 2 --metrics -np 4 (startup stderr)",
           "preload-all requested=yes preloaded_towers=[vision,audio]; both towers preload requested/ready state=preloaded; idle timeout_seconds=2 enabled=yes engine=wemm-private-ane",
           "preload_summary=" + std::string(has(log, "preload-all: requested=yes preloaded_towers=[vision,audio]") ? "yes" : "no") +
               "; vision_preloaded=" + (has(log, "wemm vision tower ready: state=preloaded") ? "yes" : "no") +
               "; audio_preloaded=" + (has(log, "wemm audio tower ready: state=preloaded") ? "yes" : "no") +
               "; idle_config=" + (has(log, idle_config) ? "yes" : "no"), ok);
  } else {
    const bool ok = has(log, "preload-all: requested=no preloaded_towers=[] lazy_unloaded_towers=[vision,audio]") &&
                    has(log, "wemm vision tower: state=lazy-unloaded available=yes") &&
                    has(log, "wemm audio tower: state=lazy-unloaded available=yes") &&
                    has(log, idle_config) && !has(log, "tower ready: state=preloaded");
    expect(idp + "STARTUP-LAZY", "default startup keeps WeMM vision/audio towers lazy and text trunk resident",
           "ghost-ane-embed -m <wemm> --modality-idle-timeout 2 --metrics -np 4 (startup stderr)",
           "preload-all requested=no preloaded_towers=[] lazy_unloaded_towers=[vision,audio]; both towers state=lazy-unloaded; idle timeout_seconds=2; no preloaded tower",
           "preload_summary=" + std::string(has(log, "preload-all: requested=no preloaded_towers=[] lazy_unloaded_towers=[vision,audio]") ? "yes" : "no") +
               "; vision_lazy=" + (has(log, "wemm vision tower: state=lazy-unloaded available=yes") ? "yes" : "no") +
               "; audio_lazy=" + (has(log, "wemm audio tower: state=lazy-unloaded available=yes") ? "yes" : "no") +
               "; idle_config=" + (has(log, idle_config) ? "yes" : "no"), ok);
  }
  result.props_ready = http_request(svc.port, "GET", "/props", "").body;
  save_evidence("props-ready.json", result.props_ready);
  const std::string prom_ready = http_request(svc.port, "GET", "/metrics", "").body;
  save_evidence("metrics-ready.prom", prom_ready);
  result.mem_ready = sample_memory(svc);
  update_peak(result.mem_ready);
  {
    const bool props_ok = preload
        ? props_tower_is(result.props_ready, "text", true, true, "loaded") &&
          props_tower_is(result.props_ready, "vision", true, true, "loaded") &&
          props_tower_is(result.props_ready, "audio", true, true, "loaded")
        : props_tower_is(result.props_ready, "text", true, true, "loaded") &&
          props_tower_is(result.props_ready, "vision", true, false, "unloaded") &&
          props_tower_is(result.props_ready, "audio", true, false, "unloaded");
    const bool metrics_ok = preload
        ? metrics_tower_is(prom_ready, "text", true, true, "loaded") &&
          metrics_tower_is(prom_ready, "vision", true, true, "loaded") &&
          metrics_tower_is(prom_ready, "audio", true, true, "loaded")
        : metrics_tower_is(prom_ready, "text", true, true, "loaded") &&
          metrics_tower_is(prom_ready, "vision", true, false, "unloaded") &&
          metrics_tower_is(prom_ready, "audio", true, false, "unloaded");
    expect(idp + "READY-TOWERS", preload ? "preloaded baseline reports all towers loaded" : "lazy baseline reports available unloaded media towers and loaded text trunk",
           "GET /props and GET /metrics before any request " + tag + " mode",
           preload ? "text/vision/audio available=yes loaded=yes state=loaded in both endpoints"
                   : "text loaded=yes; vision/audio available=yes loaded=no state=unloaded in both endpoints",
           "props " + tower_summary(result.props_ready) + "; metrics_ok=" + (metrics_ok ? "yes" : "no") +
               "; memory_cross_check=" + (result.mem_ready.cross_check_ok ? "yes" : "no"),
           props_ok && metrics_ok && result.mem_ready.cross_check_ok);
  }
  save_evidence("memory-ready.json", "{\"external_rss\":" + std::to_string(result.mem_ready.ext_rss) +
      ",\"external_footprint\":" + std::to_string(result.mem_ready.ext_footprint) + "}\n");

  // Text baseline: pure text never touches media towers.
  {
    const std::size_t mark = read_file(svc.log_path).size();
    result.text_before = embed_body(svc.port, text_body, 120);
    const std::string delta = read_file(svc.log_path).substr(mark);
    save_evidence("text-before.json", result.text_before.body);
    expect(idp + "TEXT-BASELINE", "text trunk serves 1024-d embedding without loading media towers",
           "POST /v1/embeddings {input:hello world} at ready",
           "HTTP 200, 1024 finite L2-ish bf16_prefix values, positive tokens; no wemm vision/audio tower lazy load in stderr delta",
           "status=" + std::to_string(result.text_before.status) + "; dims=" + std::to_string(result.text_before.dimensions) +
               "; norm=" + fmt(result.text_before.norm, 6) + "; tokens=" + std::to_string(result.text_before.prompt_tokens) +
               "; tower_load_in_delta=" + (has(delta, "tower: lazy load requested") ? "yes" : "no"),
           valid_embedding(result.text_before) && !has(delta, "wemm vision tower: lazy load requested") &&
               !has(delta, "wemm audio tower: lazy load requested"));
  }
  // Image baseline (loads vision lazily only in lazy mode).
  {
    const std::size_t mark = read_file(svc.log_path).size();
    result.image_before = embed_body(svc.port, image_body, 300);
    const std::string delta = read_file(svc.log_path).substr(mark);
    result.image_ref_cos = reference_cosine(result.image_before, vision_npz);
    save_evidence("image-before.json", result.image_before.body);
    save_evidence("image-before.log", delta);
    const bool lazy_ok = preload
        ? !has(delta, "wemm vision tower: lazy load requested") && !has(delta, "wemm vision tower ready: state=lazy-loaded")
        : has(delta, "wemm vision tower: lazy load requested: state=unloaded -> loading function=vision_280 device=cpu profile=cpu-fp32 compute_units=cpu") &&
          has(delta, "wemm vision tower ready: state=lazy-loaded") && !has(delta, "wemm audio tower: lazy load requested");
    expect(idp + "IMAGE", "image embedding succeeds against official reference; " + tag + " load behavior",
           "POST /v1/embeddings {input:{image:square_gradient_96x96.png}}",
           std::string("HTTP 200, 1024 finite values, cosine vs official CPU FP32 >= 0.999; ") +
               (preload ? "no lazy tower load/compile" : "vision lazy-loads, audio stays unloaded"),
           "status=" + std::to_string(result.image_before.status) + "; dims=" + std::to_string(result.image_before.dimensions) +
               "; norm=" + fmt(result.image_before.norm, 6) + "; tokens=" + std::to_string(result.image_before.prompt_tokens) +
               "; reference_cos=" + fmt(result.image_ref_cos, 9) + "; lazy_pattern_ok=" + (lazy_ok ? "yes" : "no"),
           valid_embedding(result.image_before) && result.image_ref_cos >= 0.999 && lazy_ok);
    const std::string props = http_request(svc.port, "GET", "/props", "").body;
    save_evidence("props-after-image.json", props);
    expect(idp + "IMAGE-STATE", "after image request vision is loaded; audio follows lazy-or-preloaded state",
           "GET /props after image request",
           preload ? "text/vision/audio loaded" : "text/vision loaded, audio available unloaded",
           tower_summary(props),
           props_tower_is(props, "text", true, true, "loaded") && props_tower_is(props, "vision", true, true, "loaded") &&
               props_tower_is(props, "audio", true, preload, preload ? "loaded" : "unloaded"));
  }
  // Audio baseline.
  {
    const std::size_t mark = read_file(svc.log_path).size();
    result.audio_before = embed_body(svc.port, audio_body, 300);
    const std::string delta = read_file(svc.log_path).substr(mark);
    result.audio_ref_cos = reference_cosine(result.audio_before, audio_npz);
    save_evidence("audio-before.json", result.audio_before.body);
    save_evidence("audio-before.log", delta);
    const bool lazy_ok = preload
        ? !has(delta, "wemm audio tower: lazy load requested") && !has(delta, "wemm audio tower ready: state=lazy-loaded")
        : has(delta, "wemm audio tower: lazy load requested: state=unloaded -> loading function=wemm_audio_whisper_qformer device=cpu profile=cpu-fp32 compute_units=cpu") &&
          has(delta, "wemm audio tower ready: state=lazy-loaded") && !has(delta, "wemm vision tower: lazy load requested");
    expect(idp + "AUDIO", "audio embedding succeeds against official reference; " + tag + " load behavior",
           "POST /v1/embeddings {input:{audio:tone440_0.8s.wav}}",
           std::string("HTTP 200, 1024 finite values, cosine vs official CPU FP32 >= 0.999; ") +
               (preload ? "no lazy tower load/compile" : "audio lazy-loads, no extra vision reload"),
           "status=" + std::to_string(result.audio_before.status) + "; dims=" + std::to_string(result.audio_before.dimensions) +
               "; norm=" + fmt(result.audio_before.norm, 6) + "; tokens=" + std::to_string(result.audio_before.prompt_tokens) +
               "; reference_cos=" + fmt(result.audio_ref_cos, 9) + "; lazy_pattern_ok=" + (lazy_ok ? "yes" : "no"),
           valid_embedding(result.audio_before) && result.audio_ref_cos >= 0.999 && lazy_ok);
    const std::string props = http_request(svc.port, "GET", "/props", "").body;
    expect(idp + "AUDIO-STATE", "after audio request all three towers are loaded",
           "GET /props after audio request", "text/vision/audio available=yes loaded=yes state=loaded",
           tower_summary(props),
           props_tower_is(props, "text", true, true, "loaded") && props_tower_is(props, "vision", true, true, "loaded") &&
               props_tower_is(props, "audio", true, true, "loaded"));
  }
  // Mixed interleaved image + audio + text baseline against official reference.
  {
    const std::size_t mark = read_file(svc.log_path).size();
    result.mixed_before = embed_body(svc.port, mixed_body, 300);
    const std::string delta = read_file(svc.log_path).substr(mark);
    result.mixed_ref_cos = reference_cosine(result.mixed_before, interleave_npz);
    save_evidence("mixed-before.json", result.mixed_before.body);
    expect(idp + "MIXED", "mixed interleaved image+audio+text sample matches official FP32 reference",
           "POST /v1/embeddings ordered parts: before <image square_gradient_96x96.png> between <audio tone440_0.8s.wav> after",
           "HTTP 200, 1024 finite values, prompt_tokens=226, cosine vs official CPU FP32 >= 0.999; no tower lazy load",
           "status=" + std::to_string(result.mixed_before.status) + "; dims=" + std::to_string(result.mixed_before.dimensions) +
               "; tokens=" + std::to_string(result.mixed_before.prompt_tokens) + "; reference_cos=" + fmt(result.mixed_ref_cos, 9) +
               "; lazy_load_in_delta=" + (has(delta, "tower: lazy load requested") ? "yes" : "no"),
           valid_embedding(result.mixed_before) && result.mixed_before.prompt_tokens == 226 &&
               result.mixed_ref_cos >= 0.999 && !has(delta, "tower: lazy load requested"));
  }
  result.mem_media_loaded = sample_memory(svc);
  update_peak(result.mem_media_loaded);
  save_evidence("memory-media-loaded.json", "{\"external_rss\":" + std::to_string(result.mem_media_loaded.ext_rss) +
      ",\"external_footprint\":" + std::to_string(result.mem_media_loaded.ext_footprint) + "}\n");
  expect(idp + "MEMORY-MEDIA-LOADED", "loaded-towers memory observation cross-checks with independent libproc",
         "GET /metrics process RSS/footprint vs libproc proc_pid_rusage(pid) with vision+audio loaded",
         "metric and external RSS/footprint >0 and within max(25%, 64MiB)",
         "metric_rss=" + std::to_string(result.mem_media_loaded.metric_rss) + " ext_rss=" +
             std::to_string(result.mem_media_loaded.ext_rss) + "; metric_footprint=" +
             std::to_string(result.mem_media_loaded.metric_footprint) + " ext_footprint=" +
             std::to_string(result.mem_media_loaded.ext_footprint),
         result.mem_media_loaded.cross_check_ok);

  // Continuous short text while waiting for the idle release.
  std::atomic<bool> stop_text{false};
  std::mutex text_mutex;
  std::vector<EmbedReply> streamed;
  std::thread text_thread([&] {
    while (!stop_text.load()) {
      EmbedReply reply = embed_body(svc.port, text_body, 120);
      { std::lock_guard<std::mutex> lock(text_mutex); streamed.push_back(std::move(reply)); }
      std::this_thread::sleep_for(std::chrono::milliseconds(70));
    }
  });
  const auto idle_start = std::chrono::steady_clock::now();
  std::string props_released;
  bool release_seen = false;
  for (int i = 0; i < 800; ++i) {
    props_released = http_request(svc.port, "GET", "/props", "").body;
    if (props_tower_is(props_released, "text", true, true, "loaded") &&
        props_tower_is(props_released, "vision", true, false, "unloaded") &&
        props_tower_is(props_released, "audio", true, false, "unloaded")) {
      release_seen = true;
      break;
    }
    ::usleep(25 * 1000);
  }
  result.idle_observe_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - idle_start).count();
  stop_text.store(true);
  text_thread.join();
  result.props_released = props_released;
  save_evidence("props-released.json", result.props_released);
  {
    std::lock_guard<std::mutex> lock(text_mutex);
    result.text_stream_count = static_cast<int>(streamed.size());
    result.text_stream_all_ok = !streamed.empty();
    for (const EmbedReply &reply : streamed) {
      if (!valid_embedding(reply)) { result.text_stream_all_ok = false; continue; }
      result.text_stream_max_abs = std::max(result.text_stream_max_abs, max_abs_diff(reply.values, result.text_before.values));
    }
  }
  log = read_file(svc.log_path);
  save_evidence("service-after-release.log", log);
  expect(idp + "IDLE-RELEASE", "idle timer releases vision and audio towers while text trunk stays loaded",
         "wait more than --modality-idle-timeout 2 after last media request; poll GET /props",
         "vision/audio available=yes loaded=false state=unloaded; text available=yes loaded=true state=loaded",
         "observed_in_s=" + fmt(result.idle_observe_s, 2) + "; props " + tower_summary(result.props_released),
         release_seen && result.idle_observe_s < 20.0);
  const bool release_log_ok = has(log, "tower=vision state=loaded -> unloading") &&
      has(log, "tower=vision state=unloading -> unloaded") &&
      has(log, "tower=audio state=loaded -> unloading") && has(log, "tower=audio state=unloading -> unloaded") &&
      has(log, "modality idle unload: timeout_ms=2000 released=[vision,audio]");
  expect(idp + "IDLE-RELEASE-LOG", "release log records unloading/unloaded transitions for both CPU towers",
         "service stderr after idle timer fires", "vision and audio loaded->unloading->unloaded and release summary released=[vision,audio]",
         "vision_transition=" + std::string(has(log, "tower=vision state=unloading -> unloaded") ? "yes" : "no") +
             "; audio_transition=" + (has(log, "tower=audio state=unloading -> unloaded") ? "yes" : "no") +
             "; summary=" + (has(log, "released=[vision,audio]") ? "yes" : "no"), release_log_ok);
  {
    const std::string prom = http_request(svc.port, "GET", "/metrics", "").body;
    save_evidence("metrics-released.prom", prom);
    result.mem_after_release = sample_memory(svc);
    update_peak(result.mem_after_release);
    save_evidence("memory-released.json", "{\"external_rss\":" + std::to_string(result.mem_after_release.ext_rss) +
        ",\"external_footprint\":" + std::to_string(result.mem_after_release.ext_footprint) +
        ",\"metric_rss\":" + std::to_string(result.mem_after_release.metric_rss) +
        ",\"metric_footprint\":" + std::to_string(result.mem_after_release.metric_footprint) + "}\n");
    expect(idp + "IDLE-RELEASE-METRICS-MEMORY", "released state, metrics and independent memory observations are recorded",
           "GET /metrics after idle release; libproc proc_pid_rusage(pid)",
           "text loaded=1; vision/audio loaded=0 state=unloaded available=yes; RSS samples >0; metric/external cross-check; deltas vs loaded recorded (no direction assumed)",
           "metrics_ok=" + std::string(metrics_tower_is(prom, "text", true, true, "loaded") &&
                                       metrics_tower_is(prom, "vision", true, false, "unloaded") &&
                                       metrics_tower_is(prom, "audio", true, false, "unloaded") ? "yes" : "no") +
               "; delta_ext_rss=" + std::to_string(static_cast<long long>(result.mem_after_release.ext_rss) -
                                                   static_cast<long long>(result.mem_media_loaded.ext_rss)) +
               "; delta_ext_footprint=" + std::to_string(static_cast<long long>(result.mem_after_release.ext_footprint) -
                                                          static_cast<long long>(result.mem_media_loaded.ext_footprint)) +
               "; cross_check=" + (result.mem_after_release.cross_check_ok ? "yes" : "no"),
           metrics_tower_is(prom, "text", true, true, "loaded") &&
               metrics_tower_is(prom, "vision", true, false, "unloaded") &&
               metrics_tower_is(prom, "audio", true, false, "unloaded") &&
               result.mem_after_release.cross_check_ok);
  }
  expect(idp + "TEXT-DURING-RELEASE", "text requests remain continuously available and identical across media release",
         "background thread POST /v1/embeddings {input:hello world} every ~70ms across idle window, then one synchronous request",
         "at least one streamed request; every streamed response HTTP 200 1024 finite values identical to baseline",
         "streamed_count=" + std::to_string(result.text_stream_count) + "; all_ok=" +
             (result.text_stream_all_ok ? "yes" : "no") + "; max_abs_vs_baseline=" +
             fmt(result.text_stream_max_abs, 9),
         result.text_stream_all_ok && result.text_stream_count > 0 && result.text_stream_max_abs >= 0.0 &&
             result.text_stream_max_abs <= 1e-5);
  {
    result.text_after_release = embed_body(svc.port, text_body, 120);
    save_evidence("text-after-release.json", result.text_after_release.body);
    expect(idp + "TEXT-AFTER-RELEASE", "text embedding immediately after release is byte-identical to baseline",
           "POST /v1/embeddings {input:hello world} after /props shows vision/audio unloaded",
           "HTTP 200 1024 finite; body identical to pre-release baseline",
           "status=" + std::to_string(result.text_after_release.status) + "; identical=" +
               (result.text_after_release.body == result.text_before.body ? "yes" : "no") +
               "; max_abs=" + fmt(max_abs_diff(result.text_after_release.values, result.text_before.values), 9),
           valid_embedding(result.text_after_release) && result.text_after_release.body == result.text_before.body);
  }
  // Image reload.
  {
    const std::size_t mark = read_file(svc.log_path).size();
    result.image_reload = embed_body(svc.port, image_body, 300);
    const std::string delta = read_file(svc.log_path).substr(mark);
    save_evidence("image-reload.log", delta);
    save_evidence("image-reload.json", result.image_reload.body);
    result.image_pre_post_cos = cosine(result.image_before.values, result.image_reload.values);
    result.image_max_abs = max_abs_diff(result.image_before.values, result.image_reload.values);
    result.props_after_image = http_request(svc.port, "GET", "/props", "").body;
    save_evidence("props-after-image-reload.json", result.props_after_image);
    const bool log_ok = has(delta, "wemm vision tower: lazy load requested: state=unloaded -> loading") &&
        has(delta, "wemm vision tower ready: state=lazy-loaded") && !has(delta, "wemm audio tower: lazy load requested");
    expect(idp + "IMAGE-RELOAD", "first image request after release transparently reloads vision and reproduces vector",
           "POST /v1/embeddings {input:{image:square_gradient_96x96.png}} after idle release",
           "HTTP 200 1024 finite; vision lazy-load log, no audio load; pre vs post cosine >=0.999999 max_abs <=1e-5; /props vision loaded audio unloaded",
           "status=" + std::to_string(result.image_reload.status) + "; pre_vs_post_cos=" + fmt(result.image_pre_post_cos, 9) +
               "; max_abs=" + fmt(result.image_max_abs, 9) + "; log_ok=" + (log_ok ? "yes" : "no") + "; props " +
               tower_summary(result.props_after_image),
           valid_embedding(result.image_reload) && log_ok && result.image_pre_post_cos >= 0.999999 &&
               result.image_max_abs <= 1e-5 &&
               props_tower_is(result.props_after_image, "vision", true, true, "loaded") &&
               props_tower_is(result.props_after_image, "audio", true, false, "unloaded") &&
               props_tower_is(result.props_after_image, "text", true, true, "loaded"));
  }
  // Audio reload.
  {
    const std::size_t mark = read_file(svc.log_path).size();
    result.audio_reload = embed_body(svc.port, audio_body, 300);
    const std::string delta = read_file(svc.log_path).substr(mark);
    save_evidence("audio-reload.log", delta);
    save_evidence("audio-reload.json", result.audio_reload.body);
    result.audio_pre_post_cos = cosine(result.audio_before.values, result.audio_reload.values);
    result.audio_max_abs = max_abs_diff(result.audio_before.values, result.audio_reload.values);
    result.props_after_audio = http_request(svc.port, "GET", "/props", "").body;
    save_evidence("props-after-audio-reload.json", result.props_after_audio);
    const bool log_ok = has(delta, "wemm audio tower: lazy load requested: state=unloaded -> loading") &&
        has(delta, "wemm audio tower ready: state=lazy-loaded") && !has(delta, "wemm vision tower: lazy load requested");
    expect(idp + "AUDIO-RELOAD", "first audio request after release transparently reloads audio and reproduces vector",
           "POST /v1/embeddings {input:{audio:tone440_0.8s.wav}} after image reload",
           "HTTP 200 1024 finite; audio lazy-load log, no vision reload; pre vs post cosine >=0.999999 max_abs <=1e-5; /props all loaded",
           "status=" + std::to_string(result.audio_reload.status) + "; pre_vs_post_cos=" + fmt(result.audio_pre_post_cos, 9) +
               "; max_abs=" + fmt(result.audio_max_abs, 9) + "; log_ok=" + (log_ok ? "yes" : "no") + "; props " +
               tower_summary(result.props_after_audio),
           valid_embedding(result.audio_reload) && log_ok && result.audio_pre_post_cos >= 0.999999 &&
               result.audio_max_abs <= 1e-5 &&
               props_tower_is(result.props_after_audio, "text", true, true, "loaded") &&
               props_tower_is(result.props_after_audio, "vision", true, true, "loaded") &&
               props_tower_is(result.props_after_audio, "audio", true, true, "loaded"));
  }
  // Mixed interleaved reload.
  {
    const std::size_t mark = read_file(svc.log_path).size();
    result.mixed_reload = embed_body(svc.port, mixed_body, 300);
    const std::string delta = read_file(svc.log_path).substr(mark);
    save_evidence("mixed-reload.log", delta);
    save_evidence("mixed-reload.json", result.mixed_reload.body);
    result.mixed_pre_post_cos = cosine(result.mixed_before.values, result.mixed_reload.values);
    result.mixed_max_abs = max_abs_diff(result.mixed_before.values, result.mixed_reload.values);
    expect(idp + "MIXED-RELOAD", "mixed interleaved sample after reload reproduces pre-release vector with zero state pollution",
           "POST /v1/embeddings ordered parts before/image/between/audio/after after both towers reloaded",
           "HTTP 200 1024 finite prompt_tokens=226; pre vs post cosine >=0.999999 max_abs <=1e-5; no tower reload in delta",
           "status=" + std::to_string(result.mixed_reload.status) + "; tokens=" + std::to_string(result.mixed_reload.prompt_tokens) +
               "; pre_vs_post_cos=" + fmt(result.mixed_pre_post_cos, 9) + "; max_abs=" + fmt(result.mixed_max_abs, 9) +
               "; body_identical=" + (result.mixed_reload.body == result.mixed_before.body ? "yes" : "no"),
           valid_embedding(result.mixed_reload) && result.mixed_reload.prompt_tokens == 226 &&
               result.mixed_pre_post_cos >= 0.999999 && result.mixed_max_abs <= 1e-5 &&
               !has(delta, "tower: lazy load requested") && result.mixed_reload.body == result.mixed_before.body);
  }
  result.mem_after_reload = sample_memory(svc);
  update_peak(result.mem_after_reload);
  save_evidence("memory-after-reload.json", "{\"external_rss\":" + std::to_string(result.mem_after_reload.ext_rss) +
      ",\"external_footprint\":" + std::to_string(result.mem_after_reload.ext_footprint) + "}\n");
  expect(idp + "MEMORY-RELOADED", "memory observation after reload cross-checks with libproc",
         "GET /metrics process RSS/footprint vs libproc after image+audio reloaded",
         "metric and external RSS/footprint >0 and close",
         "metric_rss=" + std::to_string(result.mem_after_reload.metric_rss) + " ext_rss=" +
             std::to_string(result.mem_after_reload.ext_rss), result.mem_after_reload.cross_check_ok);

  // Concurrent image/audio/mixed/text burst racing the idle deadline.
  result.release_events_before_burst = count_occurrences(read_file(svc.log_path), "modality idle unload: timeout_ms=2000 released=[vision,audio]");
  std::this_thread::sleep_for(std::chrono::milliseconds(1850));
  std::vector<std::string> burst_bodies = {image_body, audio_body, mixed_body, text_body, image_body};
  std::vector<EmbedReply> expected = {result.image_before, result.audio_before, result.mixed_before,
                                      result.text_before, result.image_before};
  std::vector<std::future<EmbedReply>> futures;
  const auto burst_start = std::chrono::steady_clock::now();
  const std::uint16_t port = svc.port;
  for (const std::string &body : burst_bodies) {
    futures.push_back(std::async(std::launch::async, [port, body] { return embed_body(port, body, 180); }));
  }
  result.burst_count = static_cast<int>(futures.size());
  result.burst_all_ok = true;
  std::string burst_summary;
  for (std::size_t i = 0; i < futures.size(); ++i) {
    if (futures[i].wait_for(std::chrono::seconds(180)) != std::future_status::ready) {
      result.burst_all_ok = false;
      burst_summary += "timeout@" + std::to_string(i) + ";";
      continue;
    }
    const EmbedReply reply = futures[i].get();
    const bool shape_ok = i == 3 ? valid_embedding(reply) : valid_embedding(reply);
    const double max_abs = max_abs_diff(reply.values, expected[i].values);
    const bool ok = shape_ok && max_abs <= 1e-5;
    if (!ok) result.burst_all_ok = false;
    burst_summary += "[" + std::to_string(i) + ":status=" + std::to_string(reply.status) + ",max_abs=" + fmt(max_abs, 9) + "]";
  }
  result.burst_elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - burst_start).count();
  result.release_events_after_burst = count_occurrences(read_file(svc.log_path), "modality idle unload: timeout_ms=2000 released=[vision,audio]");
  expect(idp + "CONCURRENT-BURST", "concurrent image/audio/mixed/text requests racing idle deadline all succeed without deadlock/dangling refs",
         "5 concurrent POST /v1/embeddings (image, audio, mixed interleaved, text, image) with -np 4 started ~1.85s after reload activity (timeout 2s)",
         "all 5 HTTP 200 1024 finite; each vector identical to its pre-release baseline (max_abs <=1e-5); no hang",
         "elapsed_ms=" + fmt(result.burst_elapsed_ms, 1) + "; release_events_before=" +
             std::to_string(result.release_events_before_burst) + "; after=" + std::to_string(result.release_events_after_burst) +
             "; " + burst_summary, result.burst_all_ok);

  // Final idle release and text continuity.
  std::string props_final;
  bool final_release_seen = false;
  const auto final_start = std::chrono::steady_clock::now();
  for (int i = 0; i < 800; ++i) {
    props_final = http_request(svc.port, "GET", "/props", "").body;
    if (props_tower_is(props_final, "text", true, true, "loaded") &&
        props_tower_is(props_final, "vision", true, false, "unloaded") &&
        props_tower_is(props_final, "audio", true, false, "unloaded")) {
      final_release_seen = true;
      break;
    }
    ::usleep(25 * 1000);
  }
  result.final_observe_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - final_start).count();
  result.props_final = props_final;
  log = read_file(svc.log_path);
  result.release_events_final = count_occurrences(log, "modality idle unload: timeout_ms=2000 released=[vision,audio]");
  save_evidence("props-final.json", result.props_final);
  expect(idp + "FINAL-IDLE-RELEASE", "after concurrent traffic stops the idle timer releases both media towers again and keeps text loaded",
         "wait > --modality-idle-timeout 2 after burst; GET /props and stderr release events",
         "vision/audio available unloaded, text loaded; release events count >=2",
         "observed_in_s=" + fmt(result.final_observe_s, 2) + "; release_events=" +
             std::to_string(result.release_events_final) + "; props " + tower_summary(result.props_final),
         final_release_seen && result.release_events_final >= 2);
  result.mem_final_release = sample_memory(svc);
  update_peak(result.mem_final_release);
  result.text_final = embed_body(svc.port, text_body, 120);
  save_evidence("text-final.json", result.text_final.body);
  expect(idp + "TEXT-FINAL", "text embedding remains byte-identical after repeated media release/reload cycles",
         "POST /v1/embeddings {input:hello world} after final idle release",
         "HTTP 200 1024 finite; body identical to baseline",
         "status=" + std::to_string(result.text_final.status) + "; identical=" +
             (result.text_final.body == result.text_before.body ? "yes" : "no"),
         valid_embedding(result.text_final) && result.text_final.body == result.text_before.body);
  result.exit_status = stop_service(svc);
  result.log_final = read_file(svc.log_path);
  save_evidence("service.log", result.log_final);
  expect(idp + "SHUTDOWN", "service exits cleanly with code 0 on SIGTERM to its exact child pid",
         "SIGTERM to exact ghost-ane-embed child pid", "WIFEXITED status 0",
         "exit=" + std::to_string(exited_ok(result.exit_status) ? 0 : 1), exited_ok(result.exit_status));
  return result;
}

std::string memory_json(const MemorySample &m) {
  return "{\"metric_rss\":" + std::to_string(m.metric_rss) + ",\"metric_footprint\":" + std::to_string(m.metric_footprint) +
         ",\"external_rss\":" + std::to_string(m.ext_rss) + ",\"external_footprint\":" + std::to_string(m.ext_footprint) +
         ",\"cross_check_ok\":" + (m.cross_check_ok ? "true" : "false") + "}";
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: wemm_tower_reload_blackbox_tests <ghost-ane-embed> <wemm-model-dir> <warm-cache-dir> <refs-root>\n");
    std::fprintf(stderr, "  refs_root is the repository tools/ directory\n");
    return 2;
  }
  const std::string exe = argv[1], model_dir = argv[2], cache_dir = argv[3], refs_root = argv[4];
  if (!fs::is_directory(model_dir) || !fs::is_directory(cache_dir) || !fs::is_directory(refs_root)) {
    std::fprintf(stderr, "SKIP: missing WeMM model dir, warm cache dir or references root\n");
    return 77;
  }
  const std::string work_root = make_temp_dir("ghostane-t54d-wemm");
  std::printf("\n[T54d WeMM private-ANE tower reload: lazy default + explicit preload]\n");
  ScenarioResult lazy = run_scenario(exe, model_dir, cache_dir, refs_root, work_root + "/lazy", false);
  ScenarioResult preload = run_scenario(exe, model_dir, cache_dir, refs_root, work_root + "/preload", true);

  if (const char *report_path = std::getenv("GHOSTANE_TEST_EVIDENCE_JSON"); report_path != nullptr && *report_path != '\0') {
    char stamp[64];
    const std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    utsname uts{};
    ::uname(&uts);
    auto S = [](const std::string &v) { return ghostane::Json(v); };
    auto I = [](long long v) { return ghostane::Json(v); };
    auto F = [](double v) { return ghostane::Json(v); };
    auto B = [](bool v) { return ghostane::Json(v); };
    ghostane::Json report = ghostane::Json::object();
    report.set("issue", S("Ghost233/GhostAneEmbed#82"));
    report.set("ticket", S("T54d modality tower reload cross-family acceptance (WeMM private ANE)"));
    report.set("generated_at_utc", S(stamp));
    report.set("host", S(std::string(uts.sysname) + " " + uts.release + " " + uts.machine));
    ghostane::Json inputs = ghostane::Json::object();
    inputs.set("exe", S(exe));
    inputs.set("wemm_model_dir_readonly", S(model_dir));
    inputs.set("warm_cache_dir", S(cache_dir));
    inputs.set("refs_root", S(refs_root));
    inputs.set("temp_root", S(work_root));
    inputs.set("lazy_cli_flags", S("--metrics --modality-idle-timeout 2 -np 4 (default lazy media towers)"));
    inputs.set("preload_cli_flags", S("--metrics --preload-modalities --modality-idle-timeout 2 -np 4"));
    report.set("inputs", inputs);
    auto scenario_json = [&](const ScenarioResult &r) {
      ghostane::Json j = ghostane::Json::object();
      j.set("ready", B(r.ready));
      j.set("attempts", I(r.attempts));
      j.set("ready_ms", F(r.ready_ms));
      j.set("idle_release_observed_s", F(r.idle_observe_s));
      j.set("final_idle_release_observed_s", F(r.final_observe_s));
      j.set("text_stream_count", I(r.text_stream_count));
      j.set("text_stream_all_ok", B(r.text_stream_all_ok));
      j.set("text_stream_max_abs", F(r.text_stream_max_abs));
      j.set("burst_count", I(r.burst_count));
      j.set("burst_all_ok", B(r.burst_all_ok));
      j.set("burst_elapsed_ms", F(r.burst_elapsed_ms));
      j.set("release_events_before_burst", I(r.release_events_before_burst));
      j.set("release_events_after_burst", I(r.release_events_after_burst));
      j.set("release_events_final", I(r.release_events_final));
      j.set("image_reference_cosine", F(r.image_ref_cos));
      j.set("audio_reference_cosine", F(r.audio_ref_cos));
      j.set("mixed_reference_cosine", F(r.mixed_ref_cos));
      j.set("image_pre_vs_post_cosine", F(r.image_pre_post_cos));
      j.set("image_pre_vs_post_max_abs", F(r.image_max_abs));
      j.set("audio_pre_vs_post_cosine", F(r.audio_pre_post_cos));
      j.set("audio_pre_vs_post_max_abs", F(r.audio_max_abs));
      j.set("mixed_pre_vs_post_cosine", F(r.mixed_pre_post_cos));
      j.set("mixed_pre_vs_post_max_abs", F(r.mixed_max_abs));
      j.set("peak_external_rss_bytes", I(static_cast<long long>(r.peak_rss)));
      j.set("peak_external_footprint_bytes", I(static_cast<long long>(r.peak_footprint)));
      j.set("memory_ready", S(memory_json(r.mem_ready)));
      j.set("memory_media_loaded", S(memory_json(r.mem_media_loaded)));
      j.set("memory_after_release", S(memory_json(r.mem_after_release)));
      j.set("memory_after_reload", S(memory_json(r.mem_after_reload)));
      j.set("memory_final_release", S(memory_json(r.mem_final_release)));
      j.set("shutdown_exit_ok", B(exited_ok(r.exit_status)));
      return j;
    };
    ghostane::Json runs = ghostane::Json::object();
    runs.set("lazy_default", scenario_json(lazy));
    runs.set("preload_alias", scenario_json(preload));
    report.set("runs", runs);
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
  remove_tree(work_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
