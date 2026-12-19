// Black-box acceptance tests for T23: WeMM-Embedding-Omni-0.9B formal text service.
//
// Drives the real ghost-ane-embed process through its public CLI and HTTP API:
//   ghost-ane-embed -m <WeMM-0.9B-dir> [--embedding|--embeddings]
// Covers automatic WeMM directory detection, /health 503 loading -> 200 ok,
// real short-text POST /v1/embeddings with the native user-turn template and
// trailing <embedding> (248077), native bf16_prefix 1024-d L2 normalization,
// finite/cosine checks against T19 official PyTorch FP32 vectors and T20 CPU
// FP32 self-check vectors (>= 0.999), explicit 400 rejections with recovery,
// CLI compatibility flags, read-only source discipline, and clear non-zero
// diagnostics without CPU fallback when the private ANE backend is unavailable.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <spawn.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "json.h"
#include "json_dom.h"
#include "wemm_npz.h"
#include "wemm_tokenizer.h"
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

void remove_tree(const std::string &path) {
  std::error_code ec;
  fs::remove_all(path, ec);
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

struct DirSnapshot {
  std::map<std::string, std::pair<std::uintmax_t, long long>> entries;
  bool operator==(const DirSnapshot &other) const { return entries == other.entries; }
};

DirSnapshot snapshot_dir(const std::string &path) {
  DirSnapshot snap;
  for (const auto &entry : fs::directory_iterator(path)) {
    struct stat st {};
    if (::stat(entry.path().c_str(), &st) == 0) {
      snap.entries[entry.path().filename().string()] = {
          static_cast<std::uintmax_t>(st.st_size),
          static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec};
    }
  }
  return snap;
}

struct RunResult {
  int exit_code = -1;
  bool timed_out = false;
  std::string stdout_text;
  std::string stderr_text;
};

RunResult run_process(const std::string &exe, const std::vector<std::string> &args,
                      const std::string &cwd, int timeout_ms,
                      const std::map<std::string, std::string> &env = {}) {
  RunResult result;
  const std::string out_dir = make_temp_dir("ghostane-t23-run");
  const std::string out_path = out_dir + "/stdout";
  const std::string err_path = out_dir + "/stderr";
  const pid_t pid = ::fork();
  if (pid < 0) {
    std::perror("fork");
    std::exit(2);
  }
  if (pid == 0) {
    if (!cwd.empty() && ::chdir(cwd.c_str()) != 0) ::_exit(126);
    ::unsetenv("GHOSTANE_ANE_LIBRARY_PATH");
    for (const auto &entry : env) ::setenv(entry.first.c_str(), entry.second.c_str(), 1);
    const int out_fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    const int err_fd = ::open(err_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (out_fd < 0 || err_fd < 0) ::_exit(126);
    ::dup2(out_fd, STDOUT_FILENO);
    ::dup2(err_fd, STDERR_FILENO);
    ::close(out_fd);
    ::close(err_fd);
    std::vector<std::string> storage;
    storage.push_back(exe);
    storage.insert(storage.end(), args.begin(), args.end());
    std::vector<char *> argv;
    for (std::string &value : storage) argv.push_back(value.data());
    argv.push_back(nullptr);
    ::execv(exe.c_str(), argv.data());
    ::_exit(127);
  }
  constexpr int kStepMs = 20;
  int waited = 0;
  int status = 0;
  for (;;) {
    const pid_t r = ::waitpid(pid, &status, WNOHANG);
    if (r == pid) break;
    if (r < 0 && errno != EINTR) {
      result.timed_out = true;
      break;
    }
    if (waited >= timeout_ms) {
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &status, 0);
      result.timed_out = true;
      break;
    }
    ::usleep(kStepMs * 1000);
    waited += kStepMs;
  }
  if (!result.timed_out) {
    if (WIFEXITED(status)) result.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) result.exit_code = 128 + WTERMSIG(status);
  }
  result.stdout_text = read_file(out_path);
  result.stderr_text = read_file(err_path);
  remove_tree(out_dir);
  return result;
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

HttpResult post_json(std::uint16_t port, const std::string &path, const std::string &body) {
  return http_request(port, "POST", path, body);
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
  if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
  return worst;
}

bool json_string_is(const ghostane::Json *value, const std::string &expected) {
  return value != nullptr && value->is_string() && value->as_string() == expected;
}

bool json_int_is(const ghostane::Json *value, int64_t expected) {
  return value != nullptr && value->is_number() && value->as_int64() == expected;
}

std::vector<double> json_numbers(const ghostane::Json &value, bool *ok) {
  std::vector<double> out;
  *ok = value.is_array();
  if (!*ok) return out;
  for (const ghostane::Json &item : value.as_array()) {
    if (!item.is_number()) {
      *ok = false;
      return {};
    }
    out.push_back(item.as_number());
  }
  return out;
}

struct ReferenceCase {
  std::string id;
  std::string text;
  std::vector<int64_t> token_ids;
  std::vector<double> embedding_1024;
  // T25b: official bf16_prefix MRL reference vectors keyed by dimension.
  std::map<int, std::vector<double>> mrl_embeddings;
};

struct Reference {
  std::vector<ReferenceCase> cases;
  std::string model_id;
  std::string revision;
};

bool load_reference(const std::string &reference_dir, Reference *out) {
  try {
    const ghostane::Json manifest = ghostane::Json::parse(read_file(reference_dir + "/manifest.json"));
    const ghostane::Json &model = manifest.at("model");
    out->model_id = model.at("id").as_string();
    out->revision = model.at("revision").as_string();
    const ghostane::Json &profile = manifest.at("profile");
    check(profile.at("embedding_token_id").as_int() == 248077, "manifest embedding_token_id is 248077");
    check(profile.at("hidden_size").as_int() == 1024 && profile.at("num_layers").as_int() == 24,
          "manifest profile has hidden_size 1024 and 24 layers");
    check(profile.at("output_dimension").as_int() == 1024, "manifest output_dimension is 1024");
    check(profile.at("pooling_normalization").as_string() == "bf16_prefix",
          "manifest pooling_normalization is native bf16_prefix");
    std::vector<int64_t> manifest_mrl;
    for (const ghostane::Json &item : profile.at("mrl_dimensions").as_array()) {
      manifest_mrl.push_back(item.as_int());
    }
    check(manifest_mrl == std::vector<int64_t>({64, 128, 256, 512, 1024}),
          "manifest MRL dimensions are [64, 128, 256, 512, 1024]");
    int linear = 0, full = 0;
    for (const ghostane::Json &item : profile.at("layer_types").as_array()) {
      if (item.as_string() == "linear_attention") ++linear;
      if (item.as_string() == "full_attention") ++full;
    }
    check(linear == 18 && full == 6, "manifest layer_types has 18 GDN + 6 gated full-attention layers");
    const auto vectors = ghostane::read_npz(reference_dir + "/vectors.npz");
    for (const ghostane::Json &c : manifest.at("cases").as_array()) {
      ReferenceCase rc;
      rc.id = c.at("id").as_string();
      rc.text = c.at("text").as_string();
      if (c.contains("sha256") && ghostane::sha256_bytes(rc.text) != c.at("sha256").as_string()) {
        std::printf("FAIL reference text sha256 mismatch for %s\n", rc.id.c_str());
        return false;
      }
      const auto npz = ghostane::read_npz(reference_dir + "/" + rc.id + ".npz");
      const auto ids_it = npz.find("tokenization/input_ids");
      if (ids_it == npz.end()) return false;
      for (const float v : ids_it->second.values) rc.token_ids.push_back(static_cast<int64_t>(std::llround(v)));
      for (const int dim : {64, 128, 256, 512, 1024}) {
        const auto vec_it = vectors.find(rc.id + "__" + std::to_string(dim));
        if (vec_it == vectors.end() || vec_it->second.values.size() != static_cast<std::size_t>(dim)) {
          return false;
        }
        std::vector<double> values;
        values.reserve(static_cast<std::size_t>(dim));
        for (const float v : vec_it->second.values) values.push_back(static_cast<double>(v));
        rc.mrl_embeddings[dim] = std::move(values);
      }
      rc.embedding_1024 = rc.mrl_embeddings.at(1024);
      out->cases.push_back(std::move(rc));
    }
  } catch (const std::exception &e) {
    std::printf("FAIL cannot load reference vectors: %s\n", e.what());
    return false;
  }
  return out->cases.size() == 3;
}

struct T20Reference {
  std::map<std::string, std::vector<double>> embedding_1024;
};

void run_t20_cpu_reference(const std::string &exe, const std::string &model_dir,
                           const std::string &reference_dir, const std::string &temp_root,
                           T20Reference *out) {
  std::printf("\n[T20 CPU FP32 reference vectors]\n");
  const std::string report_path = temp_root + "/t20-cpu-report.json";
  const RunResult r = run_process(
      exe, {"-m", model_dir, "--self-check", "--reference-dir", reference_dir,
            "--self-check-output", report_path}, "", 180000);
  check(!r.timed_out && r.exit_code == 0,
        "T20 CPU FP32 --self-check exits 0 (code " + std::to_string(r.exit_code) + ")");
  if (r.exit_code != 0) {
    std::printf("stderr:\n%s\n", r.stderr_text.substr(0, 3000).c_str());
    return;
  }
  try {
    const ghostane::Json report = ghostane::Json::parse(read_file(report_path));
    check(report.at("status").as_string() == "passed", "T20 report status is passed");
    check(report.at("profile").as_string() == "cpu-fp32-reference" && report.at("device").as_string() == "cpu" &&
              report.at("ane_used").is_bool() && !report.at("ane_used").as_bool(),
          "T20 report stays cpu-fp32-reference / device=cpu / ane_used=false");
    for (const ghostane::Json &entry : report.at("results").as_array()) {
      if (entry.at("dimension").as_int() != 1024) continue;
      bool ok = false;
      out->embedding_1024[entry.at("case").as_string()] = json_numbers(entry.at("embedding"), &ok);
      if (!ok) check(false, "T20 result embedding is numeric for " + entry.at("case").as_string());
    }
    check(out->embedding_1024.size() == 3, "T20 report provides 1024-d CPU FP32 vectors for all 3 official cases");
  } catch (const std::exception &e) {
    check(false, std::string("T20 report parses: ") + e.what());
  }
}

struct Service {
  pid_t pid = -1;
  std::uint16_t port = 0;
  std::string output_path;
};

Service spawn_service(const std::string &exe, const std::string &model_dir, const std::string &tmp_dir,
                      const std::vector<std::string> &extra_args,
                      const std::map<std::string, std::string> &extra_env = {},
                      const std::string &cache_dir = {}) {
  Service service;
  service.port = reserve_free_port();
  service.output_path = tmp_dir + "/service-" + std::to_string(service.port) + ".log";
  // T24 changed the default WeMM context to the model maximum (32768). This
  // T23/T25b/T25c regression suite pins its historical 64-token rejection
  // boundary explicitly so the short-bucket, MRL and batch contracts remain
  // exercised against the same token counts; T24 long-context is covered by
  // wemm_long_context_blackbox_tests.
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                   std::to_string(service.port), "--cache-dir",
                                   cache_dir.empty() ? tmp_dir + "/cache" : cache_dir, "-c", "64"};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  std::vector<std::string> env_storage;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("GHOSTANE_ANE_LIBRARY_PATH=", 0) == 0 || entry.rfind("TMPDIR=", 0) == 0) continue;
    env_storage.push_back(entry);
  }
  env_storage.push_back("TMPDIR=" + tmp_dir);
  for (const auto &entry : extra_env) env_storage.push_back(entry.first + "=" + entry.second);
  std::vector<std::string> storage;
  storage.push_back(exe);
  storage.insert(storage.end(), args.begin(), args.end());
  std::vector<char *> argv;
  for (std::string &value : storage) argv.push_back(value.data());
  argv.push_back(nullptr);
  std::vector<char *> envp;
  for (std::string &value : env_storage) envp.push_back(value.data());
  envp.push_back(nullptr);
  const int out_fd = ::open(service.output_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (out_fd < 0) {
    std::perror("open service log");
    std::exit(2);
  }
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDERR_FILENO);
  posix_spawn_file_actions_addclose(&actions, out_fd);
  const int rc =
      posix_spawn(&service.pid, exe.c_str(), &actions, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  ::close(out_fd);
  if (rc != 0) {
    std::fprintf(stderr, "cannot spawn %s: %s\n", exe.c_str(), std::strerror(rc));
    std::exit(2);
  }
  return service;
}

int stop_service(Service &service, int timeout_ms = 30000) {
  if (service.pid <= 0) return -1;
  ::kill(service.pid, SIGTERM);
  constexpr int kStepMs = 20;
  int waited = 0;
  int status = 0;
  for (;;) {
    const pid_t r = ::waitpid(service.pid, &status, WNOHANG);
    if (r == service.pid) break;
    if (r < 0 && errno != EINTR) break;
    if (waited >= timeout_ms) {
      ::kill(service.pid, SIGKILL);
      ::waitpid(service.pid, &status, 0);
      break;
    }
    ::usleep(kStepMs * 1000);
    waited += kStepMs;
  }
  service.pid = -1;
  return status;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

bool child_exited(Service &service) {
  if (service.pid <= 0) return true;
  int status = 0;
  const pid_t r = ::waitpid(service.pid, &status, WNOHANG);
  if (r == service.pid) {
    service.pid = -1;
    return true;
  }
  return false;
}

struct ReadyObservation {
  bool ready = false;
  int first_health_status = 0;
  std::string first_health_body;
  int loading_health_samples = 0;
  int loading_embedding_status = 0;
  std::string loading_embedding_body;
  int ready_health_status = 0;
  std::string ready_health_body;
  long long ready_ms = 0;
};

ReadyObservation wait_ready(Service &service, int timeout_ms) {
  ReadyObservation obs;
  auto start = std::chrono::steady_clock::now();
  bool connected = false;
  int waited = 0;
  while (waited < timeout_ms) {
    if (try_connect(service.port, 100)) {
      connected = true;
      break;
    }
    if (child_exited(service)) return obs;
    ::usleep(10 * 1000);
    waited += 10;
  }
  if (!connected) return obs;
  while (waited < timeout_ms) {
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    if (obs.first_health_status == 0 && health.connected) {
      obs.first_health_status = health.status;
      obs.first_health_body = health.body;
    }
    if (health.status == 503 && has(health.body, "loading")) {
      ++obs.loading_health_samples;
      if (obs.loading_embedding_status == 0) {
        const HttpResult embed = post_json(service.port, "/v1/embeddings", R"({"input":"hello world"})");
        obs.loading_embedding_status = embed.status;
        obs.loading_embedding_body = embed.body;
      }
    }
    if (health.status == 200 && has(health.body, "ok")) {
      obs.ready = true;
      obs.ready_health_status = health.status;
      obs.ready_health_body = health.body;
      obs.ready_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - start)
                         .count();
      return obs;
    }
    if (child_exited(service)) return obs;
    ::usleep(20 * 1000);
    waited += 20;
  }
  return obs;
}

struct EmbedReply {
  int status = 0;
  std::string raw;
  bool json_ok = false;
  std::string error;
  std::string model;
  std::string object;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  int64_t index = -1;
  std::string entry_object;
  std::string normalization;
  std::string index_signature;
  int64_t dimensions = -1;
  bool has_encoding_format_field = false;
  bool valid_shape = false;
  bool numeric = false;
  std::vector<double> embedding;
};

EmbedReply request_embedding(std::uint16_t port, const std::string &body, std::size_t expected_dimensions = 1024) {
  EmbedReply reply;
  const HttpResult http = post_json(port, "/v1/embeddings", body);
  reply.status = http.status;
  reply.raw = http.body;
  try {
    const ghostane::Json root = ghostane::Json::parse(http.body);
    reply.json_ok = true;
    if (http.status != 200) {
      if (const ghostane::Json *e = root.find("error"); e != nullptr && e->is_string()) reply.error = e->as_string();
      return reply;
    }
    if (!root.is_object()) return reply;
    const ghostane::Json *model = root.find("model");
    const ghostane::Json *object = root.find("object");
    const ghostane::Json *usage = root.find("usage");
    const ghostane::Json *data = root.find("data");
    if (model == nullptr || !model->is_string() || object == nullptr || !object->is_string() ||
        usage == nullptr || !usage->is_object() || data == nullptr || !data->is_array() ||
        data->as_array().size() != 1 || !data->as_array()[0].is_object()) {
      return reply;
    }
    reply.model = model->as_string();
    reply.object = object->as_string();
    if (const ghostane::Json *dims = root.find("dimensions"); dims != nullptr && dims->is_number()) {
      reply.dimensions = dims->as_int64();
    }
    if (const ghostane::Json *norm = root.find("normalization"); norm != nullptr && norm->is_string()) {
      reply.normalization = norm->as_string();
    }
    if (const ghostane::Json *signature = root.find("index_signature"); signature != nullptr && signature->is_string()) {
      reply.index_signature = signature->as_string();
    }
    if (const ghostane::Json *p = usage->find("prompt_tokens"); p != nullptr && p->is_number()) {
      reply.prompt_tokens = p->as_int64();
    }
    if (const ghostane::Json *t = usage->find("total_tokens"); t != nullptr && t->is_number()) {
      reply.total_tokens = t->as_int64();
    }
    const ghostane::Json &entry = data->as_array()[0];
    const ghostane::Json *index = entry.find("index");
    const ghostane::Json *entry_object = entry.find("object");
    const ghostane::Json *embedding = entry.find("embedding");
    if (index == nullptr || !index->is_number() || entry_object == nullptr || !entry_object->is_string() ||
        embedding == nullptr) {
      return reply;
    }
    reply.index = index->as_int64();
    reply.entry_object = entry_object->as_string();
    reply.has_encoding_format_field = entry.contains("encoding_format");
    bool ok = false;
    reply.embedding = json_numbers(*embedding, &ok);
    reply.numeric = ok;
    reply.valid_shape = ok && reply.embedding.size() == expected_dimensions;
  } catch (const std::exception &) {
    reply.json_ok = false;
  }
  return reply;
}

std::string embed_body(const std::string &input) {
  return "{\"input\":" + ghostane::json::quote(input) + "}";
}

std::string embed_body_dim(const std::string &input, int dimensions) {
  return "{\"input\":" + ghostane::json::quote(input) + ",\"dimensions\":" +
         std::to_string(dimensions) + "}";
}
struct BatchEmbedEntry {
  int64_t index = -1;
  std::string object;
  bool has_index = false;
  bool has_object = false;
  bool has_embedding = false;
  bool numeric = false;
  bool has_encoding_format_field = false;
  std::vector<double> embedding;
};

struct BatchEmbedReply {
  int status = 0;
  std::string raw;
  bool json_ok = false;
  std::string error;
  std::string model;
  std::string object;
  std::string normalization;
  std::string index_signature;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  int64_t dimensions = -1;
  bool has_usage = false;
  std::vector<BatchEmbedEntry> data;
};

// T25c: parses a string-array embedding response without assuming a fixed
// element count; callers verify indices, widths, values and usage per item.
BatchEmbedReply request_batch_embedding(std::uint16_t port, const std::string &body) {
  BatchEmbedReply reply;
  const HttpResult http = post_json(port, "/v1/embeddings", body);
  reply.status = http.status;
  reply.raw = http.body;
  try {
    const ghostane::Json root = ghostane::Json::parse(http.body);
    reply.json_ok = true;
    if (http.status != 200) {
      if (const ghostane::Json *e = root.find("error"); e != nullptr && e->is_string()) reply.error = e->as_string();
      return reply;
    }
    if (!root.is_object()) return reply;
    if (const ghostane::Json *v = root.find("model"); v != nullptr && v->is_string()) reply.model = v->as_string();
    if (const ghostane::Json *v = root.find("object"); v != nullptr && v->is_string()) reply.object = v->as_string();
    if (const ghostane::Json *v = root.find("normalization"); v != nullptr && v->is_string()) reply.normalization = v->as_string();
    if (const ghostane::Json *v = root.find("index_signature"); v != nullptr && v->is_string()) {
      reply.index_signature = v->as_string();
    }
    if (const ghostane::Json *v = root.find("dimensions"); v != nullptr && v->is_number()) reply.dimensions = v->as_int64();
    if (const ghostane::Json *usage = root.find("usage"); usage != nullptr && usage->is_object()) {
      reply.has_usage = true;
      if (const ghostane::Json *p = usage->find("prompt_tokens"); p != nullptr && p->is_number()) reply.prompt_tokens = p->as_int64();
      if (const ghostane::Json *t = usage->find("total_tokens"); t != nullptr && t->is_number()) reply.total_tokens = t->as_int64();
    }
    const ghostane::Json *data = root.find("data");
    if (data == nullptr || !data->is_array()) return reply;
    for (const ghostane::Json &entry : data->as_array()) {
      BatchEmbedEntry parsed;
      if (!entry.is_object()) {
        reply.data.push_back(parsed);
        continue;
      }
      if (const ghostane::Json *index = entry.find("index"); index != nullptr && index->is_number()) {
        parsed.index = index->as_int64();
        parsed.has_index = true;
      }
      if (const ghostane::Json *object = entry.find("object"); object != nullptr && object->is_string()) {
        parsed.object = object->as_string();
        parsed.has_object = true;
      }
      const ghostane::Json *embedding = entry.find("embedding");
      if (embedding != nullptr) {
        parsed.has_embedding = true;
        bool ok = false;
        parsed.embedding = json_numbers(*embedding, &ok);
        parsed.numeric = ok;
      }
      parsed.has_encoding_format_field = entry.contains("encoding_format");
      reply.data.push_back(std::move(parsed));
    }
  } catch (const std::exception &) {
    reply.json_ok = false;
  }
  return reply;
}

// T25c: builds {"input":[...]} with an optional MRL dimensions field.
std::string embed_batch_body(const std::vector<std::string> &inputs, int dimensions = 0) {
  std::string body = "{\"input\":[";
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (i != 0) body += ',';
    body += ghostane::json::quote(inputs[i]);
  }
  body += ']';
  if (dimensions > 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += '}';
  return body;
}


// T25b: independent expected WeMM IndexSignature computed from observed /props
// fields. The formula is the v1 preimage; original keeps no suffix while
// explicit fp16 appends |requested_quant=fp16.
std::string expected_wemm_signature(const std::string &weight_source_sha256,
                                    const std::string &profile, const std::string &compute_units,
                                    std::size_t dimensions, const std::string &requested_quant = "original") {
  std::string preimage = "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=" +
                        std::to_string(dimensions) + "|normalization=bf16_prefix|weight_source_sha256=" +
                        weight_source_sha256 + "|profile=" + profile + "|compute_units=" + compute_units;
  if (!requested_quant.empty() && requested_quant != "original") {
    preimage += "|requested_quant=" + requested_quant;
  }
  return ghostane::sha256_bytes(preimage);
}

// T25b: bf16_prefix pooling returns values exactly representable in bfloat16
// (the low 16 mantissa bits of the float32 value are zero).
bool bf16_representable(const std::vector<double> &values) {
  for (const double value : values) {
    const float f = static_cast<float>(value);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0xffffu) != 0) return false;
  }
  return values.empty() ? false : true;
}

bool all_finite(const std::vector<double> &v) {
  for (double x : v) if (!std::isfinite(x)) return false;
  return true;
}

void test_cli(const std::string &exe) {
  std::printf("\n[CLI: help and compatibility flags]\n");
  const RunResult help = run_process(exe, {"--help"}, "", 10000);
  check(!help.timed_out && help.exit_code == 0, "--help exits 0");
  for (const char *needle :
       {"-m, --model", "/v1/embeddings", "--embedding", "--embeddings", "embeddinggemma-2", "embed_64",
        "WeMM-Embedding-Omni-0.9B", "wemm-embedding-omni-0.9b", "248077", "bf16_prefix", "1024",
        "64, 128, 256, 512 and 1024", "truncated to the requested d first",
       "64-token", "96 persistent", "24 mixed layers", "18 GDN", "never falls back", "stage diagnostics",
        "not implemented for WeMM", "array of raw strings", "fresh zero-"}) {
    check(has(help.stdout_text, needle), std::string("--help mentions ") + needle);
  }
  const RunResult bad = run_process(exe, {"--embedding=yes"}, "", 10000);
  check(!bad.timed_out && bad.exit_code != 0, "--embedding=yes is rejected as an unknown option");
}

void verify_loading_ready(const Service &service, const ReadyObservation &obs, const std::string &label) {
  check(obs.ready, label + ": service becomes ready (200 ok), ready in " + std::to_string(obs.ready_ms) + " ms");
  check(obs.first_health_status == 503 && has(obs.first_health_body, "loading"),
        label + ": first /health observation is 503 loading");
  check(obs.loading_health_samples > 0,
        label + ": /health returned 503 loading while preparing (" + std::to_string(obs.loading_health_samples) +
            " samples)");
  check(obs.loading_embedding_status == 503 && has(obs.loading_embedding_body, "loading"),
        label + ": POST /v1/embeddings during loading is 503 with loading diagnostic");
  check(obs.ready_health_status == 200 && has(obs.ready_health_body, "ok"),
        label + ": ready /health is 200 ok");
  if (!obs.ready) {
    const std::string log = read_file(service.output_path);
    std::printf("----- service log -----\n%s\n-----------------------\n", log.substr(0, 6000).c_str());
  }
}

void cleanup_service(Service &service) {
  if (service.pid > 0) stop_service(service);
  ::unlink(service.output_path.c_str());
}

void test_full_service(const std::string &exe, const std::string &model_dir, const Reference &reference,
                       const T20Reference &t20, const ghostane::WemmTokenizer &tokenizer,
                       const std::string &temp_root) {
  std::printf("\n[live WeMM service: omitted flag, positive vectors, rejections, recovery]\n");
  const std::string service_tmp = temp_root + "/live-tmp";
  fs::create_directories(service_tmp);
  const std::string shared_cache = temp_root + "/cache";
  Service service = spawn_service(exe, model_dir, service_tmp, {}, {}, shared_cache);
  const ReadyObservation obs = wait_ready(service, 180000);
  verify_loading_ready(service, obs, "omitted-flag");
  if (!obs.ready) {
    cleanup_service(service);
    return;
  }

  double min_official_cos = 1.0, min_t20_cos = 1.0, worst_norm_error = 0.0;
  std::vector<double> baseline_embedding;
  std::map<std::string, std::vector<double>> native_embeddings;
  for (const ReferenceCase &c : reference.cases) {
    const EmbedReply reply = request_embedding(service.port, embed_body(c.text));
    check(reply.status == 200 && reply.json_ok, "case " + c.id + ": HTTP 200 with strict JSON");
    if (reply.status != 200 || !reply.json_ok) {
      std::printf("  body: %.400s\n", reply.raw.c_str());
      continue;
    }
    check(reply.valid_shape && reply.numeric, "case " + c.id + ": data[0].embedding has 1024 numeric values");
    const bool finite = all_finite(reply.embedding);
    const double norm = l2_norm(reply.embedding);
    const double norm_error = std::fabs(norm - 1.0);
    const double cos_official = cosine(reply.embedding, c.embedding_1024);
    const double cos_t20 = t20.embedding_1024.count(c.id) != 0
                               ? cosine(reply.embedding, t20.embedding_1024.at(c.id))
                               : -2.0;
    min_official_cos = std::min(min_official_cos, cos_official);
    min_t20_cos = std::min(min_t20_cos, cos_t20);
    worst_norm_error = std::max(worst_norm_error, norm_error);
    const int64_t expected_tokens = static_cast<int64_t>(c.token_ids.size());
    const bool usage_ok = reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens;
    const bool fields_ok = reply.index == 0 && reply.entry_object == "embedding" &&
                           reply.model == "wemm-embedding-omni-0.9b" && reply.object == "list" &&
                           !reply.has_encoding_format_field;
    check(fields_ok, "case " + c.id + ": model/object/index/embedding fields match default contract");
    check(usage_ok, "case " + c.id + ": usage reports real evaluated tokens " + std::to_string(expected_tokens) +
                        " (got " + std::to_string(reply.prompt_tokens) + ")");
    check(finite, "case " + c.id + ": embedding values are finite");
    check(norm_error <= 0.005, "case " + c.id + ": native bf16_prefix L2 norm within 0.005 (norm=" +
                                   std::to_string(norm) + ")");
    check(cos_official >= 0.999, "case " + c.id + ": cosine vs T19 official PyTorch FP32 >= 0.999 (got " +
                                     std::to_string(cos_official) + ")");
    check(cos_t20 >= 0.999, "case " + c.id + ": cosine vs T20 CPU FP32 >= 0.999 (got " +
                                std::to_string(cos_t20) + ", max_abs_diff=" +
                                std::to_string(t20.embedding_1024.count(c.id) != 0
                                                   ? max_abs_diff(reply.embedding, t20.embedding_1024.at(c.id))
                                                   : -1.0) +
                                ")");
    native_embeddings[c.id] = reply.embedding;
    if (baseline_embedding.empty()) baseline_embedding = reply.embedding;
  }
  check(min_official_cos >= 0.999, "all official cases clear the FP16-source cosine threshold 0.999 (min " +
                                       std::to_string(min_official_cos) + ")");
  check(min_t20_cos >= 0.999, "all cases match T20 CPU FP32 >= 0.999 (min " +
                                  std::to_string(min_t20_cos) + ")");
  check(worst_norm_error <= 0.005, "all native bf16_prefix vectors are L2-normalized within 0.005 (worst " +
                                       std::to_string(worst_norm_error) + ")");

  // ----------------------------------------------------------------- T25b
  // /props and /v1/models capability document: WeMM native 1024, supported
  // bf16_prefix MRL dimensions [64, 128, 256, 512, 1024], per-dimension
  // IndexSignatures over the pinned read-only weight source.
  const std::string expected_config_sha =
      "10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939";
  const std::string expected_weights_sha =
      "31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34";
  const std::string expected_tokenizer_sha =
      "40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0";
  const std::string expected_weight_aggregate =
      "047f7b43bf7face5fafb4e1843cf5cebea9424c4f7e2e2f3767afc51831b4557";
  std::map<int, std::string> per_dim_signatures;
  {
    const HttpResult props = http_request(service.port, "GET", "/props", "");
    const HttpResult models = http_request(service.port, "GET", "/v1/models", "");
    check(props.status == 200 && models.status == 200, "T25b GET /props and GET /v1/models return HTTP 200");
    ghostane::Json props_root, models_root;
    bool parsed = true;
    try {
      props_root = ghostane::Json::parse(props.body);
      models_root = ghostane::Json::parse(models.body);
    } catch (const std::exception &) {
      parsed = false;
    }
    check(parsed, "T25b /props and /v1/models bodies are strict JSON");
    if (parsed) {
      check(json_string_is(props_root.find("object"), "model") &&
                json_string_is(props_root.find("id"), "wemm-embedding-omni-0.9b") &&
                json_string_is(props_root.find("model"), "wemm-embedding-omni-0.9b") &&
                json_string_is(props_root.find("underlying_model"), "wemm-embedding-omni-0.9b"),
            "T25b /props identifies the single WeMM-Embedding-Omni-0.9B model");
      check(json_int_is(props_root.find("output_dimensions"), 1024) &&
                json_string_is(props_root.find("normalization"), "bf16_prefix") &&
                json_string_is(props_root.find("profile"), "ane-fp16+cpu-fp32") &&
                json_string_is(props_root.find("effective_profile"), "ane-fp16+cpu-fp32") &&
                json_string_is(props_root.find("compute_units"), "privateANE+CPU") &&
                json_string_is(props_root.find("requested_quant"), "original") &&
                json_string_is(props_root.find("source_dtype"), "bf16-safetensors"),
            "T25b /props reports native 1024, bf16_prefix normalization, original request and actual ANE/CPU profile");
      const ghostane::Json *dims = props_root.find("mrl_dimensions");
      bool dims_ok = dims != nullptr && dims->is_array() && dims->as_array().size() == 5;
      if (dims_ok) {
        const int64_t expected_dims[] = {64, 128, 256, 512, 1024};
        for (std::size_t i = 0; i < 5; ++i) {
          if (!json_int_is(&dims->as_array()[i], expected_dims[i])) dims_ok = false;
        }
      }
      check(dims_ok, "T25b /props mrl_dimensions is [64, 128, 256, 512, 1024]");
      const ghostane::Json *files = props_root.find("weight_source_files");
      check(json_string_is(props_root.find("weight_source_sha256"), expected_weight_aggregate) &&
                files != nullptr && json_string_is(files->find("config.json"), expected_config_sha) &&
                json_string_is(files->find("model.safetensors"), expected_weights_sha) &&
                json_string_is(files->find("tokenizer.json"), expected_tokenizer_sha),
            "T25b /props weight source aggregate and per-file SHA-256 match independently hashed pinned sources");
      const std::string expected_preimage_1024 =
          "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|"
          "normalization=bf16_prefix|weight_source_sha256=" + expected_weight_aggregate +
          "|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU";
      for (const int dim : {64, 128, 256, 512, 1024}) {
        per_dim_signatures[dim] = expected_wemm_signature(expected_weight_aggregate, "ane-fp16+cpu-fp32",
                                                          "privateANE+CPU", static_cast<std::size_t>(dim));
      }
      check(json_string_is(props_root.find("index_signature"), per_dim_signatures[1024]) &&
                json_string_is(props_root.find("index_signature_preimage"), expected_preimage_1024) &&
                json_string_is(props_root.find("index_signature_scheme"), "GhostAneEmbed|index-signature-v1") &&
                json_string_is(props_root.find("index_signature_algorithm"), "sha256"),
            "T25b /props default 1024 index_signature, preimage, scheme and algorithm match independent SHA-256");
      const ghostane::Json *signatures = props_root.find("index_signatures");
      bool signatures_ok = signatures != nullptr && signatures->is_object() &&
                           signatures->as_object().size() == 5;
      for (const int dim : {64, 128, 256, 512, 1024}) {
        if (!signatures || !json_string_is(signatures->find(std::to_string(dim)), per_dim_signatures[dim])) {
          signatures_ok = false;
        }
      }
      check(signatures_ok, "T25b /props index_signatures has independent SHA-256 fixtures for all five dimensions");
      check(models.body == "{\"object\":\"list\",\"data\":[" + props.body + "]}",
            "T25b /v1/models wraps the identical capability document (dimensions and signatures included)");
    }
  }

  // T25b: per-dimension live HTTP requests. For bf16_prefix each MRL vector is
  // produced by truncating the bf16 prefix to d first and L2-normalizing that
  // prefix in bf16 precision; all values must be bf16-representable, norm
  // within 0.005, and cosine >= 0.999 vs the official T19 MRL reference.
  std::map<std::string, std::vector<double>> mrl_baseline;
  std::map<int, double> min_cos_by_dim;
  std::map<int, double> max_norm_err_by_dim;
  for (const int dim : {64, 128, 256, 512, 1024}) {
    min_cos_by_dim[dim] = 1.0;
    max_norm_err_by_dim[dim] = 0.0;
  }
  bool all_mrl_finite = true, all_mrl_bf16 = true, all_mrl_shape = true, all_mrl_fields = true;
  bool all_mrl_signatures = true, all_mrl_usage = true, all_mrl_prefix_semantics = true;
  double worst_truncate_vs_renorm_gap = 0.0;
  for (const ReferenceCase &c : reference.cases) {
    for (const int dim : {64, 128, 256, 512, 1024}) {
      const std::string label = "T25b " + c.id + " dimensions=" + std::to_string(dim);
      const EmbedReply reply = request_embedding(service.port, embed_body_dim(c.text, dim),
                                                 static_cast<std::size_t>(dim));
      check(reply.status == 200 && reply.json_ok, label + ": HTTP 200 with strict JSON");
      if (reply.status != 200 || !reply.json_ok) continue;
      const bool shape_ok = reply.numeric && reply.valid_shape &&
                            reply.embedding.size() == static_cast<std::size_t>(dim);
      all_mrl_shape = all_mrl_shape && shape_ok;
      const bool finite = all_finite(reply.embedding);
      all_mrl_finite = all_mrl_finite && finite;
      const double norm = l2_norm(reply.embedding);
      const double norm_error = std::fabs(norm - 1.0);
      max_norm_err_by_dim[dim] = std::max(max_norm_err_by_dim[dim], norm_error);
      const bool bf16_ok = bf16_representable(reply.embedding);
      all_mrl_bf16 = all_mrl_bf16 && bf16_ok;
      const double cos = cosine(reply.embedding, c.mrl_embeddings.at(dim));
      min_cos_by_dim[dim] = std::min(min_cos_by_dim[dim], cos);
      const int64_t expected_tokens = static_cast<int64_t>(c.token_ids.size());
      const bool usage_ok = reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens;
      all_mrl_usage = all_mrl_usage && usage_ok;
      const bool fields_ok = reply.model == "wemm-embedding-omni-0.9b" && reply.object == "list" &&
                             reply.index == 0 && reply.entry_object == "embedding" &&
                             reply.dimensions == dim && reply.normalization == "bf16_prefix" &&
                             !reply.has_encoding_format_field;
      all_mrl_fields = all_mrl_fields && fields_ok;
      const bool signature_ok = reply.index_signature == per_dim_signatures[dim];
      all_mrl_signatures = all_mrl_signatures && signature_ok;
      check(shape_ok, label + ": data[0].embedding has exactly " + std::to_string(dim) + " numeric values");
      check(finite, label + ": embedding values are finite");
      check(norm_error <= 0.005, label + ": bf16_prefix L2 norm within 0.005 (norm=" + std::to_string(norm) + ")");
      check(bf16_ok, label + ": every returned value is exactly bf16-representable");
      check(cos >= 0.999, label + ": cosine vs T19 official bf16_prefix MRL reference >= 0.999 (got " +
                                  std::to_string(cos) + ")");
      check(fields_ok, label + ": response reports dimensions=" + std::to_string(dim) +
                            ", normalization=bf16_prefix, model/object/index fields");
      check(usage_ok, label + ": usage reports real evaluated tokens " + std::to_string(expected_tokens));
      check(signature_ok, label + ": response carries the independent dim-" + std::to_string(dim) +
                               " IndexSignature");
      if (dim == 1024) {
        check(reply.embedding == native_embeddings.at(c.id),
              label + ": explicit dimensions=1024 equals the omitted-dimensions native vector exactly");
      } else {
        // A wrong full-then-truncate implementation would just L2-renormalize the
        // leading d values of the returned native vector. The official bf16_prefix
        // protocol instead truncates the bf16 hidden prefix and normalizes in bf16,
        // so values are bf16-quantized and measurably differ from FP64 renorm.
        const std::vector<double> &native = native_embeddings.at(c.id);
        std::vector<double> renorm_prefix(native.begin(), native.begin() + dim);
        const double prefix_norm = l2_norm(renorm_prefix);
        for (double &v : renorm_prefix) v /= prefix_norm;
        const double gap = max_abs_diff(reply.embedding, renorm_prefix);
        worst_truncate_vs_renorm_gap = std::max(worst_truncate_vs_renorm_gap, gap);
        const bool prefix_ok = gap > 1e-4;
        all_mrl_prefix_semantics = all_mrl_prefix_semantics && prefix_ok;
        check(prefix_ok, label + ": differs from re-normalizing the full-width native prefix by " +
                               std::to_string(gap) + " (truncate-before-normalize)");
      }
      mrl_baseline[c.id + ":" + std::to_string(dim)] = reply.embedding;
    }
  }
  check(all_mrl_shape, "T25b all 15 MRL responses carry exactly the requested number of values");
  check(all_mrl_finite, "T25b all 15 MRL responses are finite");
  check(all_mrl_bf16, "T25b all MRL response components are bf16-representable (bf16_prefix pooling)");
  check(all_mrl_fields, "T25b all MRL responses report dimensions, bf16_prefix normalization and standard fields");
  check(all_mrl_usage, "T25b all MRL responses report the real evaluated token usage");
  check(all_mrl_signatures, "T25b all 15 MRL responses carry the correct per-dimension IndexSignature");
  check(all_mrl_prefix_semantics,
        "T25b every sub-native MRL vector follows truncate-then-normalize rather than full-then-renorm "
        "(worst gap " + std::to_string(worst_truncate_vs_renorm_gap) + ")");
  for (const int dim : {64, 128, 256, 512, 1024}) {
    check(min_cos_by_dim[dim] >= 0.999 && max_norm_err_by_dim[dim] <= 0.005,
          "T25b dimensions=" + std::to_string(dim) + ": all cases cos>=0.999 (min " +
              std::to_string(min_cos_by_dim[dim]) + ") and norm error<=0.005 (worst " +
              std::to_string(max_norm_err_by_dim[dim]) + ")");
  }

  // ----------------------------------------------------------------- T25c
  // WeMM string-array batches: independent per-item evaluation with fresh
  // 24-layer GDN/attention state, ordered indices, real summed usage, exact
  // equality with single requests, MRL dimension cooperation, whole-batch 400
  // rejection naming the failing index and immediate recovery.
  const std::string overflow_text =
      "word word word word word word word word word word word word word word word word "
      "word word word word word word word word word word word word word word word word "
      "word word word word word word word word word word word word word word word word "
      "word word word word word word word word word word word word word word word word "
      "word word word word word word word word word word word word word word word";
  std::vector<int> overflow_ids;
  std::string overflow_error;
  const bool overflow_tokenized = tokenizer.encode_prompt(overflow_text, &overflow_ids, &overflow_error);
  check(overflow_tokenized && overflow_ids.size() > 64,
        "T25c overflow input tokenizes to more than the 64-token bucket (" + std::to_string(overflow_ids.size()) +
            " tokens)");
  const int64_t overflow_tokens = static_cast<int64_t>(overflow_ids.size());

  auto verify_batch = [&](const std::string &label, const BatchEmbedReply &reply,
                          const std::vector<std::vector<double>> &expected, int dim, int64_t expected_tokens,
                          const std::string &expected_signature) {
    check(reply.status == 200 && reply.json_ok, label + ": HTTP 200 strict JSON");
    check(reply.data.size() == expected.size(), label + ": data length equals input count (" +
                                                      std::to_string(expected.size()) + ")");
    bool indices = true, fields = true, finite = true, bf16_ok = true, exact = true;
    double worst_diff = 0.0;
    if (reply.data.size() == expected.size()) {
      for (std::size_t i = 0; i < reply.data.size(); ++i) {
        const BatchEmbedEntry &entry = reply.data[i];
        if (!entry.has_index || entry.index != static_cast<int64_t>(i)) indices = false;
        if (!entry.has_object || entry.object != "embedding" || entry.has_encoding_format_field ||
            !entry.has_embedding || !entry.numeric || entry.embedding.size() != static_cast<std::size_t>(dim)) {
          fields = false;
          exact = false;
          continue;
        }
        if (!all_finite(entry.embedding)) finite = false;
        if (!bf16_representable(entry.embedding)) bf16_ok = false;
        const double diff = max_abs_diff(entry.embedding, expected[i]);
        worst_diff = std::max(worst_diff, diff);
        if (entry.embedding != expected[i]) exact = false;
      }
    } else {
      indices = fields = finite = bf16_ok = exact = false;
    }
    check(indices, label + ": data[i].index equals input position i");
    check(fields, label + ": every entry is an embedding object with exactly " + std::to_string(dim) +
                       " numeric values");
    check(finite, label + ": every value is finite");
    check(bf16_ok, label + ": every returned value is bf16-representable (native bf16_prefix pooling)");
    check(exact && worst_diff == 0.0, label + ": every vector equals its single-request baseline exactly (max_abs_diff=" +
                                         std::to_string(worst_diff) + ")");
    check(reply.model == "wemm-embedding-omni-0.9b" && reply.object == "list" && reply.dimensions == dim &&
              reply.normalization == "bf16_prefix" && reply.index_signature == expected_signature,
          label + ": response reports model/object/dimensions=" + std::to_string(dim) +
                       "/bf16_prefix/dimension signature");
    check(reply.has_usage && reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens,
          label + ": usage.prompt_tokens/total_tokens sum every element's real token count (" +
                       std::to_string(expected_tokens) + ")");
  };

  // Mixed token lengths (7/3..4/11/24/7) and a duplicate element, default 1024.
  const std::string short_text = "hi";
  std::vector<int> short_ids;
  std::string short_tokenize_error;
  const bool short_tokenized = tokenizer.encode_prompt(short_text, &short_ids, &short_tokenize_error);
  check(short_tokenized && !short_ids.empty() && short_ids.size() <= 64,
        "T25c short extra input tokenizes within the 64-token bucket (" + std::to_string(short_ids.size()) + " tokens)");
  const EmbedReply short_single = request_embedding(service.port, embed_body(short_text));
  check(short_single.status == 200 && short_single.json_ok && short_single.valid_shape,
        "T25c short input has a 200 single-request 1024-d baseline");
  const std::vector<std::string> mixed_inputs = {reference.cases[0].text, short_text, reference.cases[1].text,
                                                 reference.cases[2].text, reference.cases[0].text};
  const std::vector<std::vector<double>> mixed_baselines = {
      native_embeddings.at(reference.cases[0].id), short_single.embedding, native_embeddings.at(reference.cases[1].id),
      native_embeddings.at(reference.cases[2].id), native_embeddings.at(reference.cases[0].id)};
  const int64_t mixed_tokens = static_cast<int64_t>(reference.cases[0].token_ids.size()) +
                               static_cast<int64_t>(short_ids.size()) +
                               static_cast<int64_t>(reference.cases[1].token_ids.size()) +
                               static_cast<int64_t>(reference.cases[2].token_ids.size()) +
                               static_cast<int64_t>(reference.cases[0].token_ids.size());
  const BatchEmbedReply mixed_batch = request_batch_embedding(service.port, embed_batch_body(mixed_inputs));
  verify_batch("T25c mixed-length/duplicate default batch", mixed_batch, mixed_baselines, 1024, mixed_tokens,
               per_dim_signatures[1024]);
  check(mixed_batch.status == 200 && mixed_batch.data.size() == 5 && mixed_batch.data[0].embedding == mixed_batch.data[4].embedding,
        "T25c duplicate input at indices 0 and 4 returns identical vectors");

  // The three official texts form a compact mixed-length batch (7 + 11 + 24 = 42 tokens).
  const std::vector<std::string> official_inputs = {reference.cases[0].text, reference.cases[1].text,
                                                    reference.cases[2].text};
  const std::vector<std::vector<double>> official_baselines = {native_embeddings.at(reference.cases[0].id),
                                                               native_embeddings.at(reference.cases[1].id),
                                                               native_embeddings.at(reference.cases[2].id)};
  const int64_t official_tokens = static_cast<int64_t>(reference.cases[0].token_ids.size()) +
                                  static_cast<int64_t>(reference.cases[1].token_ids.size()) +
                                  static_cast<int64_t>(reference.cases[2].token_ids.size());
  const BatchEmbedReply official_batch = request_batch_embedding(service.port, embed_batch_body(official_inputs));
  verify_batch("T25c official mixed-length batch", official_batch, official_baselines, 1024, official_tokens,
               per_dim_signatures[1024]);

  // Reorder / replace / remove neighbours: each target keeps its exact single vector.
  const BatchEmbedReply neighbour_a = request_batch_embedding(
      service.port, embed_batch_body({reference.cases[1].text, reference.cases[0].text}));
  verify_batch("T25c target as last with replaced neighbour", neighbour_a,
               {native_embeddings.at(reference.cases[1].id), native_embeddings.at(reference.cases[0].id)}, 1024,
               static_cast<int64_t>(reference.cases[1].token_ids.size() + reference.cases[0].token_ids.size()),
               per_dim_signatures[1024]);
  const BatchEmbedReply neighbour_b = request_batch_embedding(
      service.port, embed_batch_body({reference.cases[2].text, reference.cases[0].text, reference.cases[1].text}));
  verify_batch("T25c target in the middle with mixed-length neighbours", neighbour_b,
               {native_embeddings.at(reference.cases[2].id), native_embeddings.at(reference.cases[0].id),
                native_embeddings.at(reference.cases[1].id)}, 1024,
               static_cast<int64_t>(reference.cases[2].token_ids.size() + reference.cases[0].token_ids.size() +
                                    reference.cases[1].token_ids.size()),
               per_dim_signatures[1024]);
  const BatchEmbedReply neighbour_c = request_batch_embedding(
      service.port, embed_batch_body({reference.cases[0].text, reference.cases[2].text}));
  verify_batch("T25c target as first with replaced long neighbour", neighbour_c,
               {native_embeddings.at(reference.cases[0].id), native_embeddings.at(reference.cases[2].id)}, 1024,
               static_cast<int64_t>(reference.cases[0].token_ids.size() + reference.cases[2].token_ids.size()),
               per_dim_signatures[1024]);

  // One-element string array is byte-identical to the equivalent single string.
  const EmbedReply single_en = request_embedding(service.port, embed_body(reference.cases[0].text));
  const BatchEmbedReply one_element = request_batch_embedding(service.port,
      embed_batch_body({reference.cases[0].text}));
  check(single_en.status == 200 && one_element.status == 200 && one_element.json_ok &&
            one_element.raw == single_en.raw,
        "T25c one-element string array response is byte-identical to the single-string request");

  // T25b cooperation: every supported MRL dimension batches natively at d.
  const int64_t dims_batch_tokens = static_cast<int64_t>(reference.cases[0].token_ids.size() * 2) +
                                    static_cast<int64_t>(reference.cases[1].token_ids.size()) +
                                    static_cast<int64_t>(reference.cases[2].token_ids.size());
  BatchEmbedReply explicit_1024_batch;
  for (const int dim : {64, 128, 256, 512, 1024}) {
    const std::vector<std::string> inputs = {reference.cases[0].text, reference.cases[1].text,
                                             reference.cases[2].text, reference.cases[0].text};
    const std::vector<std::vector<double>> expected = {
        mrl_baseline.at(reference.cases[0].id + ":" + std::to_string(dim)),
        mrl_baseline.at(reference.cases[1].id + ":" + std::to_string(dim)),
        mrl_baseline.at(reference.cases[2].id + ":" + std::to_string(dim)),
        mrl_baseline.at(reference.cases[0].id + ":" + std::to_string(dim))};
    const BatchEmbedReply reply = request_batch_embedding(service.port, embed_batch_body(inputs, dim));
    verify_batch("T25c dimensions=" + std::to_string(dim) + " batch", reply, expected, dim, dims_batch_tokens,
                 per_dim_signatures[dim]);
    if (dim == 1024) explicit_1024_batch = reply;
  }
  const BatchEmbedReply omitted_1024_batch = request_batch_embedding(service.port,
      embed_batch_body({reference.cases[0].text, reference.cases[1].text, reference.cases[2].text,
                        reference.cases[0].text}));
  check(explicit_1024_batch.status == 200 && omitted_1024_batch.status == 200 &&
            explicit_1024_batch.raw == omitted_1024_batch.raw,
        "T25c omitted-dimensions batch equals explicit dimensions=1024 byte-for-byte");

  // Whole-batch rejection: any overlong or malformed element -> HTTP 400 with its
  // index, no partial data, and the next valid batch recovers exactly.
  struct BatchRejectCase {
    std::string label;
    std::string body;
    std::vector<std::string> needles;
  };
  const std::string overflow_count = std::to_string(overflow_ids.size());
  const std::vector<BatchRejectCase> batch_rejects = {
      {"overlong at index 0", embed_batch_body({overflow_text}),
       {"batch element at index 0", "too long", overflow_count, "64"}},
      {"overlong at index 1 (default dimensions)",
       embed_batch_body({reference.cases[0].text, overflow_text, reference.cases[1].text}),
       {"batch element at index 1", "too long", overflow_count, "64"}},
      {"overlong at index 2 (default dimensions)",
       embed_batch_body({reference.cases[0].text, reference.cases[1].text, overflow_text}),
       {"batch element at index 2", "too long", overflow_count, "64"}},
      {"overlong at index 2 (dimensions=64)",
       embed_batch_body({reference.cases[0].text, reference.cases[1].text, overflow_text}, 64),
       {"batch element at index 2", "too long", overflow_count, "64"}},
      {"non-string number at index 1", R"({"input":["hello world",42]})",
       {"string batch element at index 1"}},
      {"null at index 2",
       R"({"input":["hello world","微信多模态嵌入模型",null]})",
       {"string batch element at index 2"}},
      {"object at index 3",
       R"({"input":["hello world","微信多模态嵌入模型","x",{}]})",
       {"string batch element at index 3"}},
      {"empty array", R"({"input":[]})", {"empty array"}},
      {"invalid batch dimensions=384",
       R"({"input":["hello world","微信多模态嵌入模型"],"dimensions":384})",
       {"dimensions", "[64, 128, 256, 512, 1024]"}},
      {"invalid batch input_type=bogus",
       R"({"input":["hello world","微信多模态嵌入模型"],"input_type":"bogus"})",
       {"input_type", "raw", "query", "document"}},
      {"invalid batch prompt_name",
       R"({"input":["hello world","微信多模态嵌入模型"],"prompt_name":"query"})",
       {"batch element at index 0", "prompt_name"}},
      {"invalid batch encoding_format=base64",
       R"({"input":["hello world"],"encoding_format":"base64"})", {"only 'float'"}},
      {"invalid JSON batch", R"({not json)", {"invalid JSON"}},
  };
  for (const BatchRejectCase &rc : batch_rejects) {
    const BatchEmbedReply reply = request_batch_embedding(service.port, rc.body);
    bool needles_ok = reply.error.find("batch element at index") != std::string::npos ||
                      rc.label.find("empty") != std::string::npos || rc.label.find("dimensions") != std::string::npos ||
                      rc.label.find("encoding_format") != std::string::npos || rc.label.find("JSON") != std::string::npos ||
                      rc.label.find("input_type") != std::string::npos;
    for (const std::string &needle : rc.needles) {
      if (reply.error.find(needle) == std::string::npos) needles_ok = false;
    }
    const bool no_partial = reply.raw.find("\"data\"") == std::string::npos;
    check(reply.status == 400 && reply.json_ok && needles_ok && no_partial,
          "T25c " + rc.label + " -> whole-request HTTP 400 JSON error with index/needle and no partial data (error: " +
              reply.error.substr(0, 160) + ")");
  }
  // Immediate recovery: default batch and dimensions=64 batch after the last
  // rejected request; both must equal their pre-rejection single baselines.
  const BatchEmbedReply recovered_default = request_batch_embedding(service.port,
      embed_batch_body({reference.cases[0].text, reference.cases[1].text, reference.cases[2].text}));
  verify_batch("T25c immediate recovery default batch after batch 400s", recovered_default, official_baselines, 1024,
               official_tokens, per_dim_signatures[1024]);
  const BatchEmbedReply recovered_dim64 = request_batch_embedding(service.port,
      embed_batch_body({reference.cases[0].text, reference.cases[1].text}, 64));
  verify_batch("T25c immediate recovery dimensions=64 batch after batch 400s", recovered_dim64,
               {mrl_baseline.at(reference.cases[0].id + ":64"), mrl_baseline.at(reference.cases[1].id + ":64")},
               64, static_cast<int64_t>(reference.cases[0].token_ids.size() + reference.cases[1].token_ids.size()),
               per_dim_signatures[64]);


  // Request options: explicit matching model, encoding_format=float, input_type=raw (T04).
  {
    const std::string body = "{\"input\":" + ghostane::json::quote(reference.cases[0].text) +
                             ",\"model\":\"wemm-embedding-omni-0.9b\",\"encoding_format\":\"float\",\"input_type\":\"raw\"}";
    const EmbedReply reply = request_embedding(service.port, body);
    check(reply.status == 200 && reply.valid_shape, "explicit matching model + encoding_format=float + input_type=raw returns 200");
    check(reply.model == "wemm-embedding-omni-0.9b", "explicit matching request model reports the instance model id");
    check(reply.embedding == baseline_embedding, "request options produce an identical vector to the default response");
    for (const std::string &type : {std::string("query"), std::string("document")}) {
      const EmbedReply typed = request_embedding(
          service.port, "{\"input\":\"hello world\",\"input_type\":\"" + type + "\"}");
      check(typed.status == 200 && typed.prompt_tokens == 7 && typed.total_tokens == 7 &&
                typed.embedding == baseline_embedding,
            "T25a: official prompts={} input_type=" + type +
                " returns the identical native raw vector and 7-token usage with no fabricated prefix");
    }
    {
      const EmbedReply unknown = request_embedding(service.port, R"({"input":"hi","prompt_name":"NoSuchTask"})");
      check(unknown.status == 400 && has(unknown.raw, "prompt_name") && has(unknown.raw, "NoSuchTask") &&
                has(unknown.raw, "no non-empty prompts"),
            "T25a: prompt_name on official prompts={} is rejected 400 naming value and empty catalog");
      const EmbedReply conflict =
          request_embedding(service.port, R"({"input":"hi","input_type":"query","prompt_name":"query"})");
      check(conflict.status == 400 && has(conflict.raw, "prompt_name") && has(conflict.raw, "cannot be combined"),
            "T25a: non-raw input_type + prompt_name conflict is rejected 400");
      const EmbedReply wrapped = request_embedding(
          service.port, embed_body("\n<|im_start|>user\nhello world<|im_end|>\n<embedding>"));
      check(wrapped.status == 200 && wrapped.embedding == baseline_embedding,
            "T25a: pre-rendered native user turn is unwrapped once and matches baseline without duplicate wrapper/marker");
      const EmbedReply malformed =
          request_embedding(service.port, embed_body("<|im_start|>user\nhello world"));
      check(malformed.status == 400 && has(malformed.raw, "Embedding chat requires one user turn without a generation prompt"),
            "T25a: malformed pre-rendered user turn is rejected 400 with official diagnostic");
    }
    const EmbedReply wrong = request_embedding(service.port, "{\"input\":\"hi\",\"model\":\"gemma-a\"}");
    check(wrong.status == 400 && wrong.raw.find("only serves") != std::string::npos &&
              wrong.raw.find("wemm-embedding-omni-0.9b") != std::string::npos,
          "mismatched model name is rejected with 400 instead of echoed or hot-switched");
  }

  // Rejections: every one must be explicit HTTP 400 JSON error, never silent.
  struct RejectCase {
    std::string body;
    std::string needle;
    std::string label;
  };
  const std::vector<RejectCase> rejects = {
      {R"({"input":[]})", "empty array", "empty array"},
      {R"({"input":"hi","encoding_format":"base64"})", "only 'float'", "base64 encoding_format"},
      {R"({"input":"hi","input_type":"clustering"})", "input_type", "unknown input_type"},
      {R"({"input":"hi","input_type":7})", "input_type", "non-string input_type"},
      {R"({"input":"hi","nope":1})", "unknown field", "unknown field"},
      {R"({not json)", "invalid JSON", "malformed JSON"},
      {R"({"model":"x"})", "input", "missing input"},
      {R"({"input":42})", "string", "numeric input"},
  };
  for (const RejectCase &rc : rejects) {
    const HttpResult http = post_json(service.port, "/v1/embeddings", rc.body);
    bool error_json = false;
    std::string error_text;
    try {
      const ghostane::Json root = ghostane::Json::parse(http.body);
      const ghostane::Json *e = root.find("error");
      if (e != nullptr && e->is_string()) {
        error_json = true;
        error_text = e->as_string();
      }
    } catch (const std::exception &) {
    }
    check(http.status == 400 && error_json && has(error_text, rc.needle),
          rc.label + " rejected with HTTP 400 JSON error mentioning '" + rc.needle + "'");
  }
  // T25b: illegal MRL dimensions are rejected with HTTP 400 naming dimensions
  // (and the supported set for unsupported integers); the backend never runs.
  {
    struct InvalidDimension {
      std::string literal;
      bool expect_supported_set;
    };
    const std::vector<InvalidDimension> invalid_dimensions = {
        {"0", true},          {"-1", true},          {"-64", true},        {"1", true},
        {"16", true},         {"32", true},         {"63", true},         {"65", true},
        {"127", true},        {"129", true},        {"255", true},        {"257", true},
        {"511", true},        {"513", true},        {"768", true},        {"2047", true},
        {"2048", true},       {"4096", true},       {"1024.0", false},    {"256.5", false},
        {"\"256\"", false}, {"true", false},      {"false", false},     {"null", false},
        {"[64]", false},      {"{\"value\":256}", false}, {"1e20", false},
        {"18446744073709551616", false},
    };
    for (const InvalidDimension &c : invalid_dimensions) {
      const std::string body = std::string(R"({"input":"hello world","dimensions":)") + c.literal + "}";
      const HttpResult http = post_json(service.port, "/v1/embeddings", body);
      bool error_json = false;
      std::string error_text;
      try {
        const ghostane::Json root = ghostane::Json::parse(http.body);
        if (const ghostane::Json *e = root.find("error"); e != nullptr && e->is_string()) {
          error_json = true;
          error_text = e->as_string();
        }
      } catch (const std::exception &) {
      }
      bool ok = http.status == 400 && error_json && has(error_text, "dimensions");
      if (c.expect_supported_set && !has(error_text, "[64, 128, 256, 512, 1024]")) ok = false;
      check(ok, "T25b invalid dimensions=" + c.literal + " is rejected with HTTP 400 naming dimensions" +
                    (c.expect_supported_set ? " and the supported set" : ""));
    }
  }
  {
    const HttpResult over = post_json(service.port, "/v1/embeddings", embed_body(overflow_text));
    std::string error_text;
    try {
      const ghostane::Json root = ghostane::Json::parse(over.body);
      if (const ghostane::Json *e = root.find("error"); e != nullptr && e->is_string()) error_text = e->as_string();
    } catch (const std::exception &) {
    }
    check(over.status == 400 && has(error_text, "too long") && has(error_text, "64") &&
              has(error_text, std::to_string(overflow_ids.size())),
          "overlong input rejected with HTTP 400 naming real token count " +
              std::to_string(overflow_ids.size()) + " and the 64-token limit (no silent truncation)");
    std::printf("  overlong response: %d %s\n", over.status, error_text.c_str());
  }
  {
    const HttpResult get = http_request(service.port, "GET", "/v1/embeddings", "");
    check(get.status == 405, "GET /v1/embeddings returns 405");
  }
  {
    const HttpResult tok = post_json(service.port, "/tokenize", R"({"content":"hello world"})");
    const HttpResult detok = post_json(service.port, "/detokenize", R"({"tokens":[1,2]})");
    check(tok.status == 501 && has(tok.body, "not implemented for WeMM"),
          "/tokenize is explicitly 501 for WeMM serving in this build");
    check(detok.status == 501 && has(detok.body, "not implemented for WeMM"),
          "/detokenize is explicitly 501 for WeMM serving in this build");
  }
  {
    const EmbedReply after = request_embedding(service.port, embed_body(reference.cases[0].text));
    check(after.status == 200 && after.json_ok && after.embedding == baseline_embedding &&
              after.dimensions == 1024 && after.normalization == "bf16_prefix" &&
              after.index_signature == per_dim_signatures[1024],
          "valid request after all rejections still succeeds with the identical baseline vector");
    const EmbedReply mrl_after =
        request_embedding(service.port, embed_body_dim(reference.cases[0].text, 64), 64);
    const std::string key = reference.cases[0].id + ":64";
    check(mrl_after.status == 200 && mrl_after.json_ok && mrl_after.dimensions == 64 &&
              mrl_after.normalization == "bf16_prefix" &&
              mrl_after.index_signature == per_dim_signatures[64] &&
              mrl_baseline.count(key) != 0 && mrl_after.embedding == mrl_baseline.at(key),
          "T25b valid dimensions=64 request recovers after illegal-dimension rejections with the identical vector");
  }

  const int status = stop_service(service);
  check(exited_ok(status), "omitted-flag service shuts down cleanly on SIGTERM (exit 0)");
  const std::string log = read_file(service.output_path);
  check(has(log, "loading WeMM-Embedding-Omni-0.9B private ANE trunk"),
        "startup log records WeMM private ANE loading lifecycle");
  check(has(log, "wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-fp16+cpu-fp32 "
                 "bucket=64 output_dim=1024"),
        "preparation log records 24 mixed layers, 96 ANE kernels, fp16 ANE + fp32 CPU profile, bucket 64, dim 1024");
  for (const char *metric : {"tokenizer_load_ms=", "weight_prepare_ms=", "ane_compile_ms=", "ane_load_ms=",
                             "total_prepare_ms=", "peak_rss_mb=", "cache_lookup_ms=", "weights_hash_ms=",
                             "cache_read_ms=", "cache_write_ms=", "source_weights_sha256="}) {
    check(has(log, metric), std::string("preparation log records ") + metric);
  }
  check(has(log, "cache_hit=false cache_enabled=1 cache_status=miss_prepared") &&
            has(log, "weights_hash_ms=") && !has(log, "weights_hash_ms=0.0"),
        "cold preparation hashes the read-only weights source and writes the prepared FP16 cache");
  check(has(log, "wemm kernel 001/096 layer00.gdn_in_proj      1024->8224 L=64"),
        "kernel log starts at layer00.gdn_in_proj 1024->8224 L=64");
  check(has(log, "wemm kernel 096/096 layer23.mlp_down") && has(log, "3584->1024 L=64"),
        "kernel log ends at layer23.mlp_down 3584->1024 L=64");
  check(has(log, "device=ane+cpu profile=ane-fp16+cpu-fp32 trunk_ane=24_layers_all_linear_mlp gdn_state_dtype=fp32"),
        "startup log records ANE trunk vs CPU auxiliary distribution and FP32 GDN state");
  check(has(log, "formal_ane_success=true"), "service logs formal ANE success only after real kernel preparation");
  check(has(log, "embedding engine ready: model=wemm-embedding-omni-0.9b compute_units=privateANE+CPU profile=ane-fp16+cpu-fp32 "
                 "bucket=64 tokens output_dim=1024 ane_trunk_layers=24 ane_kernels=96 (/health 200 ok)"),
        "ready log records the actual model, device split, bucket and output dimension");
  check(has(log, "wemm request ok: tokens=7 dim=1024 ane_layers=24 ane_kernels=96"),
        "request log records 7 tokens evaluated across 24 ANE layers / 96 kernel evaluations");
  check(has(log, "wemm request ok: tokens=11 dim=1024 ane_layers=24 ane_kernels=96") &&
            has(log, "wemm request ok: tokens=24 dim=1024 ane_layers=24 ane_kernels=96"),
        "request log records real token counts 11 and 24 for the zh/mixed official cases");
  for (const char *metric : {"tokenize_ms=", "forward_ms=", "total_ms=", "ane_eval_ms=", "ane_pack_ms=",
                             "ane_unpack_ms=", "cpu_aux_ms=", "embedding_lookup_ms=", "final_norm_pool_ms=",
                             "other_ms=", "peak_rss_mb="}) {
    check(has(log, metric), std::string("request log records execution breakdown ") + metric);
  }
  check(has(log, "wemm request rejected: tokens=" + std::to_string(overflow_ids.size()) + " limit=64"),
        "overlong rejection is logged with real token count and 64-token limit");
  check(has(log, "wemm MRL: normalization=bf16_prefix order=truncate_then_bf16_l2_normalize "
                 "supported_dimensions=[64, 128, 256, 512, 1024] default_dimension=1024"),
        "T25b startup log records bf16_prefix MRL protocol, order and supported dimensions");
  for (const int dim : {64, 128, 256, 512, 1024}) {
    check(has(log, "wemm request ok: tokens=7 dim=" + std::to_string(dim) + " "),
          "T25b request log records dim=" + std::to_string(dim) + " for MRL requests on the 7-token case");
  }
  // T25c: batch execution log evidence: each sample still executes its own
  // 24-layer / 96-kernel forward; the summary records sample count, summed real
  // tokens, width, and explicit fresh zero-state isolation per item.
  check(has(log, "wemm batch ok: samples=3 total_tokens=42 dim=1024"),
        "T25c batch log records three official samples summing 42 real tokens at dim=1024");
  check(has(log, "wemm batch ok: samples=5 total_tokens=" + std::to_string(mixed_tokens) + " dim=1024"),
        "T25c batch log records five mixed-length/duplicate samples summing real tokens=" + std::to_string(mixed_tokens));
  bool dims_batch_logged = true;
  for (const int dim : {64, 128, 256, 512, 1024}) {
    if (!has(log, "wemm batch ok: samples=4 total_tokens=49 dim=" + std::to_string(dim) + " ")) {
      dims_batch_logged = false;
    }
  }
  check(dims_batch_logged, "T25c batch log records all five MRL dimension batches with real summed tokens 49");
  check(has(log, "isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6"),
        "T25c batch log records per-item fresh zero-state isolation across 18 GDN + 6 attention layers");
  check(has(log, "wemm request ok: tokens=7 dim=64 ane_layers=24 ane_kernels=96") &&
            has(log, "wemm request ok: tokens=11 dim=512 ane_layers=24 ane_kernels=96") &&
            has(log, "wemm request ok: tokens=24 dim=1024 ane_layers=24 ane_kernels=96"),
        "T25c each batch sample logs its real token count across 24 ANE layers / 96 kernels at the requested width");
  check(has(log, "wemm batch rejected: index=2 tokens=" + std::to_string(overflow_ids.size()) + " limit=64"),
        "T25c rejected batch log records the failing index with its real token count and 64-token limit");
  check(has(log, "wemm batch rejected: index=1 tokens=" + std::to_string(overflow_ids.size()) + " limit=64"),
        "T25c rejected middle-index batch log records index 1 and the real token count");

  ::unlink(service.output_path.c_str());
}

void test_unavailable_ane(const std::string &exe, const std::string &model_dir, const std::string &temp_root) {
  std::printf("\n[private ANE unavailable: clear non-zero diagnostics, no CPU fallback]\n");
  {
    const std::string missing = temp_root + "/missing/AppleNeuralEngine.framework/AppleNeuralEngine";
    const RunResult r = run_process(
        exe, {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(reserve_free_port()),
              "--cache-dir", temp_root + "/neg-cache"},
        "", 60000, {{"GHOSTANE_ANE_LIBRARY_PATH", missing}});
    check(!r.timed_out && r.exit_code == 1,
          "missing private framework makes the service exit 1 without serving ready (code " +
              std::to_string(r.exit_code) + ")");
    check(has(r.stderr_text, "stage=dlopen"), "missing private framework diagnostic names stage=dlopen");
    check(has(r.stderr_text, missing), "missing private framework diagnostic names the library path");
    check(has(r.stderr_text, "never falls back to CPU"),
          "missing private framework diagnostic states the service never falls back to CPU");
    check(has(r.stderr_text, "failed to load embedding model from"), "loader reports failure to the operator");
    check(!has(r.stderr_text, "embedding engine ready"),
          "missing private framework never logs the ANE ready / formal success state");
  }
  {
    const RunResult r = run_process(
        exe, {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(reserve_free_port()),
              "--cache-dir", temp_root + "/neg-cache"},
        "", 60000, {{"GHOSTANE_ANE_LIBRARY_PATH", "/usr/lib/libSystem.B.dylib"}});
    check(!r.timed_out && r.exit_code == 1,
          "library without private ANE classes makes the service exit 1 (code " +
              std::to_string(r.exit_code) + ")");
    check(has(r.stderr_text, "stage=resolve_classes"), "missing classes diagnostic names stage=resolve_classes");
    check(has(r.stderr_text, "_ANEClient") && has(r.stderr_text, "_ANEInMemoryModel"),
          "missing classes diagnostic names required private classes");
    check(has(r.stderr_text, "never falls back to CPU"),
          "missing classes diagnostic states the service never falls back to CPU");
    check(!has(r.stderr_text, "embedding engine ready"), "missing classes never logs the ANE ready state");
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  ::signal(SIGPIPE, SIG_IGN);
  if (argc != 4) {
    std::fprintf(stderr, "usage: wemm_serving_tests <ghost-ane-embed> <wemm-model-dir> <reference-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string reference_dir = argv[3];
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (model_dir.empty() || ::access(model_dir.c_str(), R_OK) != 0 ||
      ::access((model_dir + "/model.safetensors").c_str(), R_OK) != 0) {
    std::printf("SKIP  WeMM-Embedding-Omni-0.9B model directory not provided or missing: '%s'\n",
                model_dir.c_str());
    std::printf("      pass -DWEMM_MODEL_DIR=<dir> or set WEMM_MODEL_DIR\n");
    return 77;
  }
  if (::access((reference_dir + "/manifest.json").c_str(), R_OK) != 0) {
    std::fprintf(stderr, "reference directory missing manifest.json: %s\n", reference_dir.c_str());
    return 2;
  }
  const std::string temp_root = make_temp_dir("ghostane-t23");
  const DirSnapshot before_snapshot = snapshot_dir(model_dir);

  test_cli(exe);

  std::printf("\n[reference profile and native tokenizer template]\n");
  Reference reference;
  if (!load_reference(reference_dir, &reference)) {
    std::printf("FAIL cannot load reference vectors from %s\n", reference_dir.c_str());
    remove_tree(temp_root);
    return 1;
  }
  check(reference.model_id == "tencent/WeMM-Embedding-Omni-0.9B",
        "reference is pinned to tencent/WeMM-Embedding-Omni-0.9B");
  ghostane::WemmTokenizer tokenizer;
  try {
    tokenizer = ghostane::WemmTokenizer::load(model_dir + "/tokenizer.json");
    check(tokenizer.embedding_token_id() == 248077, "native WeMM tokenizer trailing <embedding> id is 248077");
    for (const ReferenceCase &c : reference.cases) {
      std::vector<int> ids;
      std::string error;
      const bool ok = tokenizer.encode_prompt(c.text, &ids, &error);
      const bool equal = ok && ids.size() == c.token_ids.size() &&
                         std::equal(ids.begin(), ids.end(), c.token_ids.begin());
      check(equal, "case " + c.id + ": native user-turn template token ids match official reference exactly");
      check(!ids.empty() && ids.back() == 248077, "case " + c.id + ": final valid token is <embedding> 248077");
    }
  } catch (const std::exception &e) {
    check(false, std::string("native WeMM tokenizer loads: ") + e.what());
  }

  T20Reference t20;
  run_t20_cpu_reference(exe, model_dir, reference_dir, temp_root, &t20);

  test_full_service(exe, model_dir, reference, t20, tokenizer, temp_root);

  // Compare --embedding and --embeddings against each other and the official
  // vector; the full omitted-flag test already verified exact baseline equality
  // for request-option repeats and rejection recovery.
  const std::string flag_tmp = temp_root + "/flags";
  fs::create_directories(flag_tmp);
  std::vector<double> flag_embedding;
  for (const std::string &flag : {std::string("--embedding"), std::string("--embeddings")}) {
    std::printf("\n[live service: %s]\n", flag.c_str());
    const std::string service_tmp = flag_tmp + (flag == "--embedding" ? "/embedding" : "/embeddings");
    fs::create_directories(service_tmp);
    Service service = spawn_service(exe, model_dir, service_tmp, {flag}, {}, temp_root + "/cache");
    const ReadyObservation obs = wait_ready(service, 180000);
    verify_loading_ready(service, obs, flag);
    if (obs.ready) {
      const EmbedReply reply = request_embedding(service.port, embed_body(reference.cases[0].text));
      check(reply.status == 200 && reply.valid_shape, flag + ": POST /v1/embeddings returns 200 1024-d vector");
      check(reply.model == "wemm-embedding-omni-0.9b" && reply.prompt_tokens == 7 && reply.total_tokens == 7,
            flag + ": default model and real token usage match omitted mode");
      const double cos = cosine(reply.embedding, reference.cases[0].embedding_1024);
      check(cos >= 0.999, flag + ": vector matches T19 official >= 0.999 (got " + std::to_string(cos) + ")");
      if (flag_embedding.empty()) {
        flag_embedding = reply.embedding;
      } else {
        const double diff = max_abs_diff(reply.embedding, flag_embedding);
        check(diff <= 1e-6, "--embeddings vector matches --embedding baseline (max_abs_diff=" +
                                std::to_string(diff) + ")");
      }
    }
    const int status = stop_service(service);
    check(exited_ok(status), flag + ": service shuts down cleanly on SIGTERM (exit 0)");
    const std::string flag_log = read_file(service.output_path);
    check(has(flag_log, "cache_hit=true cache_enabled=1 cache_status=hit") &&
              has(flag_log, "cache_lookup_ms=") && has(flag_log, "cache_read_ms="),
          flag + ": warm startup reuses the prepared FP16 weight cache (cache_hit=true)");
    ::unlink(service.output_path.c_str());
  }

  test_unavailable_ane(exe, model_dir, temp_root);

  std::printf("\n[read-only model source]\n");
  const DirSnapshot after_snapshot = snapshot_dir(model_dir);
  check(before_snapshot == after_snapshot,
        "read-only WeMM source directory entries, sizes and mtimes are unchanged");

  remove_tree(temp_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
