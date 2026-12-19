// T25a black-box acceptance for WeMM input task semantics.
//
// Starts the real ghost-ane-embed process through its public CLI and drives
// POST /v1/embeddings. First the untouched official model directory exercises
// the official prompts={} catalog: raw/query/document all return the official
// PyTorch FP32 vector, with no fabricated prefix. A temporary read-only-weight
// symlink directory with a test prompts catalog then exercises configured
// query/document/prompt_name injection, idempotence, distinct vectors against
// independently generated official PyTorch FP32 references, real token budgets
// and rejection/recovery. Temporary configuration is never provider-official.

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
#include <utility>
#include <vector>

#include "json.h"
#include "json_dom.h"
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

int count_occurrences(const std::string &text, const std::string &needle) {
  if (needle.empty()) return 0;
  int count = 0;
  std::size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    ++count;
    pos += needle.size();
  }
  return count;
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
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

std::uint16_t reserve_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return 0;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return 0;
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

HttpResult post_json(std::uint16_t port, const std::string &body) {
  return http_request(port, "POST", "/v1/embeddings", body);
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

bool all_finite(const std::vector<double> &v) {
  for (double x : v) if (!std::isfinite(x)) return false;
  return true;
}

struct Reply {
  int status = 0;
  std::string raw;
  bool json_ok = false;
  std::string error;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  std::string model;
  std::string object;
  int64_t index = -1;
  std::string entry_object;
  std::vector<double> embedding;
};

Reply request_embed(std::uint16_t port, const std::string &input, const std::string &extra_fields = {}) {
  Reply reply;
  const std::string body = "{\"input\":" + ghostane::json::quote(input) +
                           (extra_fields.empty() ? std::string() : "," + extra_fields) + "}";
  const HttpResult http = post_json(port, body);
  reply.status = http.status;
  reply.raw = http.body;
  try {
    const ghostane::Json root = ghostane::Json::parse(http.body);
    reply.json_ok = true;
    if (http.status != 200) {
      if (const ghostane::Json *e = root.find("error"); e != nullptr && e->is_string()) reply.error = e->as_string();
      return reply;
    }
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
    if (const ghostane::Json *p = usage->find("prompt_tokens"); p != nullptr && p->is_number()) {
      reply.prompt_tokens = p->as_int64();
    }
    if (const ghostane::Json *t = usage->find("total_tokens"); t != nullptr && t->is_number()) {
      reply.total_tokens = t->as_int64();
    }
    const ghostane::Json &entry = data->as_array()[0];
    if (const ghostane::Json *index = entry.find("index"); index != nullptr && index->is_number()) {
      reply.index = index->as_int64();
    }
    if (const ghostane::Json *entry_object = entry.find("object");
        entry_object != nullptr && entry_object->is_string()) {
      reply.entry_object = entry_object->as_string();
    }
    if (const ghostane::Json *embedding = entry.find("embedding"); embedding != nullptr) {
      bool ok = false;
      reply.embedding = json_numbers(*embedding, &ok);
      if (!ok) reply.embedding.clear();
    }
  } catch (const std::exception &) {
    reply.json_ok = false;
  }
  return reply;
}

bool valid_ok(const Reply &reply, int64_t expected_tokens, const std::string &label) {
  const bool ok = reply.status == 200 && reply.json_ok && reply.model == "wemm-embedding-omni-0.9b" &&
                  reply.object == "list" && reply.index == 0 && reply.entry_object == "embedding" &&
                  reply.embedding.size() == 1024 && all_finite(reply.embedding) &&
                  std::fabs(l2_norm(reply.embedding) - 1.0) <= 0.005 &&
                  (expected_tokens < 0 || (reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens));
  if (!ok) std::printf("     %s: status=%d body=%.500s\n", label.c_str(), reply.status, reply.raw.c_str());
  return ok;
}

bool rejected(const Reply &reply, const std::vector<std::string> &needles, const std::string &label) {
  bool ok = reply.status == 400 && reply.json_ok && !reply.error.empty();
  for (const std::string &needle : needles) ok = ok && has(reply.error, needle);
  if (!ok) std::printf("     %s: status=%d body=%.500s\n", label.c_str(), reply.status, reply.raw.c_str());
  return ok;
}

struct Service {
  pid_t pid = -1;
  std::uint16_t port = 0;
  std::string output_path;

  Service() = default;
  Service(const Service &) = delete;
  Service &operator=(const Service &) = delete;
  Service(Service &&other) noexcept
      : pid(other.pid), port(other.port), output_path(std::move(other.output_path)) {
    other.pid = -1;
  }
  // Fail-safe: any early return or exception after spawn still stops exactly
  // this child PID. Normal paths call stop_service() first, which sets pid=-1.
  ~Service();
};

Service spawn_service(const std::string &exe, const std::string &model_dir, const std::string &tmp_dir,
                      const std::string &cache_dir, const std::string &label) {
  Service service;
  service.port = reserve_free_port();
  service.output_path = tmp_dir + "/service-" + label + "-" + std::to_string(service.port) + ".log";
  // T24 default is now the model maximum (32768); this T25a suite pins its
  // historical exact-64/boundary-66 token contract with explicit -c 64.
  const std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                         std::to_string(service.port), "--cache-dir", cache_dir,
                                         "-c", "64"};
  std::vector<std::string> env_storage;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("GHOSTANE_ANE_LIBRARY_PATH=", 0) == 0 || entry.rfind("TMPDIR=", 0) == 0) continue;
    env_storage.push_back(entry);
  }
  env_storage.push_back("TMPDIR=" + tmp_dir);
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
  const int rc = posix_spawn(&service.pid, exe.c_str(), &actions, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  ::close(out_fd);
  if (rc != 0) {
    std::fprintf(stderr, "cannot spawn %s: %s\n", exe.c_str(), std::strerror(rc));
    std::exit(2);
  }
  return service;
}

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

Service::~Service() {
  if (pid > 0) stop_service(*this);
}

bool wait_ready(Service &service, int timeout_ms, long long *ready_ms) {
  const auto start = std::chrono::steady_clock::now();
  int waited = 0;
  while (waited < timeout_ms) {
    if (try_connect(service.port, 100)) break;
    if (child_exited(service)) return false;
    ::usleep(10 * 1000);
    waited += 10;
  }
  while (waited < timeout_ms) {
    if (service.pid > 0) {
      const HttpResult health = http_request(service.port, "GET", "/health", "");
      if (health.status == 200 && has(health.body, "ok")) {
        *ready_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - start)
                        .count();
        return true;
      }
    }
    if (child_exited(service)) return false;
    ::usleep(20 * 1000);
    waited += 20;
  }
  return false;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

std::string build_boundary_text() {
  std::string text;
  for (int i = 0; i < 26; ++i) {
    if (i) text += ' ';
    text += "hello world";
  }
  return text;
}

bool check_task_success(const Reply &reply, const std::string &label, int64_t expected_tokens) {
  const bool ok = valid_ok(reply, expected_tokens, label);
  check(ok, label + ": HTTP 200 strict one-vector response, finite L2-normalized 1024-d, real usage " +
                std::to_string(expected_tokens) + " tokens");
  return ok;
}

}  // namespace

int run_t25a_blackbox(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  ::signal(SIGPIPE, SIG_IGN);
  if (argc < 5 || argc > 6) {
    std::fprintf(stderr, "usage: wemm_task_blackbox_tests <ghost-ane-embed> <wemm-model-dir> "
                         "<t19-reference-dir> <t25a-reference-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string t19_dir = argv[3];
  const std::string t25a_dir = argv[4];
  const std::string cache_arg = argc == 6 ? argv[5] : "";
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (::access((model_dir + "/model.safetensors").c_str(), R_OK) != 0 ||
      ::access((model_dir + "/config_sentence_transformers.json").c_str(), R_OK) != 0) {
    std::printf("SKIP official WeMM checkpoint/config_sentence_transformers.json not available\n");
    return 77;
  }
  if (::access((t19_dir + "/vectors.npz").c_str(), R_OK) != 0 ||
      ::access((t25a_dir + "/manifest.json").c_str(), R_OK) != 0) {
    std::fprintf(stderr, "reference vectors missing: %s or %s\n", t19_dir.c_str(), t25a_dir.c_str());
    return 2;
  }

  ghostane::Json t25a_manifest;
  std::map<std::string, std::vector<double>> t25a_vectors;
  std::map<std::string, int64_t> t25a_tokens;
  std::map<std::string, std::string> t25a_prompts;
  std::vector<double> official_raw;
  try {
    t25a_manifest = ghostane::Json::parse(read_file(t25a_dir + "/manifest.json"));
    for (const ghostane::Json &entry : t25a_manifest.at("cases").as_array()) {
      bool ok = false;
      t25a_vectors[entry.at("id").as_string()] = json_numbers(entry.at("embedding"), &ok);
      if (!ok || t25a_vectors[entry.at("id").as_string()].size() != 1024) throw std::runtime_error("bad vector");
      t25a_tokens[entry.at("id").as_string()] = entry.at("input_ids").as_array().size();
    }
    for (const ghostane::Json &entry : t25a_manifest.at("token_budget_cases").as_array()) {
      t25a_tokens[entry.at("id").as_string()] = entry.at("input_ids").as_array().size();
    }
    // Basic raw "hello world" official tokenization (same 7-token fixture as
    // the T25a unit fixture / T19 official text-en-basic reference).
    t25a_tokens["raw-hello"] = 7;
    for (const auto &entry : t25a_manifest.at("test_prompts").as_object()) {
      t25a_prompts[entry.first] = entry.second.as_string();
    }
    const auto npz = ghostane::read_npz(t19_dir + "/vectors.npz");
    const auto it = npz.find("text-en-basic__1024");
    if (it == npz.end()) throw std::runtime_error("missing text-en-basic__1024");
    for (const float value : it->second.values) official_raw.push_back(static_cast<double>(value));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "cannot load T25a reference data: %s\n", e.what());
    return 2;
  }
  const std::string query_prompt = t25a_prompts.at("query");
  const std::string document_prompt = t25a_prompts.at("document");
  const std::string classify_prompt = t25a_prompts.at("Classification");

  const std::string temp_root = make_temp_dir("ghostane-t25a-blackbox");
  const std::string service_tmp = temp_root + "/tmp";
  fs::create_directories(service_tmp);
  const std::string cache_dir = cache_arg.empty() ? temp_root + "/cache" : cache_arg;
  const std::string custom_model = temp_root + "/configured-model";
  const std::string boundary_text = build_boundary_text();
  const std::string overflow_text = boundary_text;
  const DirSnapshot before_snapshot = snapshot_dir(model_dir);
  const std::string original_prompt_sha =
      ghostane::sha256_file(model_dir + "/config_sentence_transformers.json");

  // -------------------------------------------------------------------------
  std::printf("\n[official prompts={} service: raw/query/document are native]\n");
  {
    Service service = spawn_service(exe, model_dir, service_tmp, cache_dir, "official");
    long long ready_ms = 0;
    const bool ready = wait_ready(service, 180000, &ready_ms);
    check(ready, "official service becomes ready (200 ok) in " + std::to_string(ready_ms) + " ms");
    if (!ready) {
      const std::string log = read_file(service.output_path);
      std::printf("----- service log -----\n%s\n-----------------------\n", log.substr(0, 6000).c_str());
      if (service.pid > 0) stop_service(service);
      ::unlink(service.output_path.c_str());
      remove_tree(temp_root);
      return 1;
    }
    int successful_requests = 0;
    const Reply raw = request_embed(service.port, "hello world");
    ++successful_requests;
    check_task_success(raw, "official raw(default)", t25a_tokens.at("raw-hello"));
    check(cosine(raw.embedding, official_raw) >= 0.999,
          "official raw(default): cosine vs T19 official PyTorch FP32 >= 0.999 (got " +
              std::to_string(cosine(raw.embedding, official_raw)) + ")");
    const std::vector<std::pair<std::string, std::string>> native_variants = {
        {"raw-explicit", R"("input_type":"raw")"},
        {"query", R"("input_type":"query")"},
        {"document", R"("input_type":"document")"},
    };
    for (const auto &variant : native_variants) {
      const Reply reply = request_embed(service.port, "hello world", variant.second);
      ++successful_requests;
      const bool ok = check_task_success(reply, "official " + variant.first, 7);
      check(ok && max_abs_diff(reply.embedding, raw.embedding) <= 1e-6 &&
                cosine(reply.embedding, official_raw) >= 0.999,
            "official " + variant.first +
                ": prompts={} adds no fabricated prefix; vector/usage equal native raw and official reference");
    }
    {
      const HttpResult http = post_json(service.port, R"({"input":{"text":"hello world","input_type":"query"}})");
      Reply reply;
      reply.status = http.status;
      reply.raw = http.body;
      try {
        const ghostane::Json root = ghostane::Json::parse(http.body);
        reply.json_ok = true;
        if (http.status == 200) {
          const ghostane::Json &entry = root.at("data").as_array()[0];
          bool ok = false;
          reply.embedding = json_numbers(entry.at("embedding"), &ok);
          reply.model = root.at("model").as_string();
          reply.object = root.at("object").as_string();
          reply.index = entry.at("index").as_int64();
          reply.entry_object = entry.at("object").as_string();
          reply.prompt_tokens = root.at("usage").at("prompt_tokens").as_int64();
          reply.total_tokens = root.at("usage").at("total_tokens").as_int64();
        } else if (const ghostane::Json *e = root.find("error"); e != nullptr && e->is_string()) {
          reply.error = e->as_string();
        }
      } catch (const std::exception &) {
        reply.json_ok = false;
      }
      ++successful_requests;
      const bool ok = check_task_success(reply, "official flat-object-query", 7);
      check(ok && max_abs_diff(reply.embedding, raw.embedding) <= 1e-6 &&
                cosine(reply.embedding, official_raw) >= 0.999,
            "official flat-object-query: flat text object routes input_type=query like raw under prompts={}");
    }
    for (const auto &wrapped : std::vector<std::pair<std::string, std::string>>{
             {"pre-rendered raw with <embedding>", "\n\n<|im_start|>user\nhello world<|im_end|>\n<embedding>"},
             {"pre-rendered raw without trailing marker", "<|im_start|>user\nhello world<|im_end|>\n"},
             {"pre-rendered raw closed without newline", "<|im_start|>user\nhello world<|im_end|>"}}) {
      const Reply reply = request_embed(service.port, wrapped.second);
      ++successful_requests;
      const bool ok = check_task_success(reply, "official " + wrapped.first, 7);
      check(ok && max_abs_diff(reply.embedding, raw.embedding) <= 1e-6,
            "official " + wrapped.first + ": official _plain_text unwrap avoids double wrapper/marker");
    }
    {
      const Reply reply = request_embed(service.port, "\n<|im_start|>user\nhello world<|im_end|>\n<embedding>",
                                        R"("input_type":"query")");
      ++successful_requests;
      const bool ok = check_task_success(reply, "official pre-rendered query", 7);
      check(ok && max_abs_diff(reply.embedding, raw.embedding) <= 1e-6,
            "official pre-rendered query: unwraps/re-renders exactly once and matches raw with prompts={}");
    }
    const std::vector<std::pair<std::string, std::string>> bad_wrappers = {
        {"missing <|im_end|>", "<|im_start|>user\nhello world"},
        {"generation text after close", "<|im_start|>user\nhello world<|im_end|>\nextra"},
        {"closing newline before marker only", "<|im_start|>user\nhello world<embedding>"},
    };
    for (const auto &bad : bad_wrappers) {
      const Reply reply = request_embed(service.port, bad.second);
      check(rejected(reply, {"Embedding chat requires one user turn without a generation prompt"}, "official " + bad.first),
            "official malformed pre-rendered input (" + bad.first + ") rejected 400 with official diagnostic");
    }
    for (const auto &bad_type : std::vector<std::pair<std::string, std::string>>{
             {"unknown string", R"("input_type":"clustering")"},
             {"wrong case", R"("input_type":"Query")"},
             {"number", R"("input_type":7)"},
             {"boolean", R"("input_type":true)"},
             {"array", R"("input_type":[])"},
             {"null", R"("input_type":null)"}}) {
      const Reply reply = request_embed(service.port, "hello world", bad_type.second);
      check(rejected(reply, {"input_type"}, "official invalid input_type " + bad_type.first),
            "official invalid input_type (" + bad_type.first + ") rejected 400 without backend evaluation");
    }
    check(rejected(request_embed(service.port, "hello world", R"("prompt_name":"NoSuchTask")"),
                   {"prompt_name", "NoSuchTask", "no non-empty prompts"}, "official unconfigured prompt_name"),
          "official prompts={} prompt_name rejected 400 naming value and empty catalog");
    check(rejected(request_embed(service.port, "hello world", R"("prompt_name":"")"),
                   {"prompt_name", "non-empty"}, "official empty prompt_name"),
          "empty prompt_name rejected 400 before backend evaluation");
    check(rejected(request_embed(service.port, "hello world", R"("input_type":"query","prompt_name":"query")"),
                   {"prompt_name", "input_type", "cannot be combined"}, "official conflict"),
          "official non-raw input_type + prompt_name conflict rejected 400");
    const Reply over_raw = request_embed(service.port, overflow_text);
    check(over_raw.status == 200, "official boundary raw text (57 official tokens) is accepted 200");
    if (over_raw.status == 200) ++successful_requests;
    const Reply after_reject = request_embed(service.port, "hello world");
    ++successful_requests;
    const bool recovered = check_task_success(after_reject, "official recovery after rejections", 7);
    check(recovered && max_abs_diff(after_reject.embedding, raw.embedding) <= 1e-6,
          "official valid request recovers after all 400 rejections with the exact baseline vector");
    const int status = stop_service(service);
    check(exited_ok(status), "official service shuts down cleanly on SIGTERM (exit 0)");
    const std::string log = read_file(service.output_path);
    check(count_occurrences(log, "wemm request ok:") == successful_requests,
          "official log has one wemm request ok per successful HTTP request (" +
              std::to_string(successful_requests) + ")");
    check(count_occurrences(log, "final_token_id=248077 final_token_matches=true") == successful_requests,
          "official log confirms final valid token <embedding> 248077 for every success, never duplicated manually");
    ::unlink(service.output_path.c_str());
  }

  // -------------------------------------------------------------------------
  std::printf("\n[configured test prompts service: data-driven task routing]\n");
  {
    fs::create_directories(custom_model);
    for (const char *name : {"config.json", "tokenizer.json", "model.safetensors"}) {
      fs::create_symlink(fs::absolute(model_dir) / name, fs::path(custom_model) / name);
    }
    ghostane::Json config = ghostane::Json::object();
    config.set("model_type", ghostane::Json("SentenceTransformer"));
    config.set("prompts", t25a_manifest.at("test_prompts"));
    write_file(custom_model + "/config_sentence_transformers.json", config.dump());

    Service service = spawn_service(exe, custom_model, service_tmp, cache_dir, "configured");
    long long ready_ms = 0;
    const bool ready = wait_ready(service, 180000, &ready_ms);
    check(ready, "configured-prompt service becomes ready (200 ok) in " + std::to_string(ready_ms) + " ms");
    if (!ready) {
      const std::string log = read_file(service.output_path);
      std::printf("----- service log -----\n%s\n-----------------------\n", log.substr(0, 6000).c_str());
      if (service.pid > 0) stop_service(service);
      ::unlink(service.output_path.c_str());
      remove_tree(temp_root);
      return 1;
    }
    int successful_requests = 0;
    const Reply raw = request_embed(service.port, "hello world");
    ++successful_requests;
    const bool raw_ok = check_task_success(raw, "configured raw(default)", 7);
    check(raw_ok && cosine(raw.embedding, official_raw) >= 0.999,
          "configured raw stays unprefixed and matches T19 official raw reference >= 0.999");

    const int64_t query_tokens = t25a_tokens.at("query-hello-configured");
    const Reply query = request_embed(service.port, "hello world", R"("input_type":"query")");
    ++successful_requests;
    const bool query_ok = check_task_success(query, "configured query", query_tokens);
    const double cos_query_ref = cosine(query.embedding, t25a_vectors.at("query-hello-configured"));
    const double cos_query_raw = cosine(query.embedding, raw.embedding);
    check(query_ok && cos_query_ref >= 0.999,
          "configured query matches official PyTorch FP32 processor(instruction=query) >= 0.999 (got " +
              std::to_string(cos_query_ref) + ")");
    check(query_ok && cos_query_raw < 0.99 && max_abs_diff(query.embedding, raw.embedding) > 0.05,
          "configured query is clearly distinct from raw (cosine " + std::to_string(cos_query_raw) + ")");

    const int64_t document_tokens = t25a_tokens.at("document-hello-configured");
    const Reply document =
        request_embed(service.port, "hello world", R"("input_type":"document")");
    ++successful_requests;
    const bool document_ok = check_task_success(document, "configured document", document_tokens);
    const double cos_doc_ref = cosine(document.embedding, t25a_vectors.at("document-hello-configured"));
    const double cos_doc_raw = cosine(document.embedding, raw.embedding);
    const double cos_doc_query = cosine(document.embedding, query.embedding);
    check(document_ok && cos_doc_ref >= 0.999, "configured document matches official PyTorch FP32 instruction >= 0.999 (got " +
                                                    std::to_string(cos_doc_ref) + ")");
    check(document_ok && cos_doc_raw < 0.99 && cos_doc_query < 0.99,
          "configured document is distinct from raw and query (cosines " + std::to_string(cos_doc_raw) + ", " +
              std::to_string(cos_doc_query) + ")");

    const int64_t class_tokens = t25a_tokens.at("classification-hello-configured");
    const Reply classification =
        request_embed(service.port, "hello world", R"("prompt_name":"Classification")");
    ++successful_requests;
    const bool class_ok = check_task_success(classification, "configured prompt_name Classification", class_tokens);
    const double cos_class_ref =
        cosine(classification.embedding, t25a_vectors.at("classification-hello-configured"));
    check(class_ok && cos_class_ref >= 0.999,
          "configured prompt_name Classification matches official PyTorch FP32 instruction >= 0.999 (got " +
              std::to_string(cos_class_ref) + ")");
    check(class_ok && cosine(classification.embedding, raw.embedding) < 0.99 &&
              cosine(classification.embedding, query.embedding) < 0.99 &&
              cosine(classification.embedding, document.embedding) < 0.99,
          "configured prompt_name Classification is distinct from raw/query/document");
    {
      const Reply explicit_raw =
          request_embed(service.port, "hello world", R"("input_type":"raw","prompt_name":"Classification")");
      ++successful_requests;
      check(valid_ok(explicit_raw, class_tokens, "explicit raw + Classification") &&
                max_abs_diff(explicit_raw.embedding, classification.embedding) <= 1e-6,
            "explicit input_type=raw + prompt_name Classification equals omitted input_type");
      const Reply prompt_query =
          request_embed(service.port, "hello world", R"("prompt_name":"query")");
      ++successful_requests;
      check(valid_ok(prompt_query, query_tokens, "prompt_name=query with raw") &&
                max_abs_diff(prompt_query.embedding, query.embedding) <= 1e-6 &&
                cosine(prompt_query.embedding, t25a_vectors.at("query-hello-configured")) >= 0.999,
            "prompt_name=query with raw/omitted input_type selects the same configured instruction as input_type=query");
    }
    {
      const std::string prefixed_query = query_prompt + "\nhello world";
      const Reply reply = request_embed(service.port, prefixed_query, R"("input_type":"query")");
      ++successful_requests;
      check(valid_ok(reply, query_tokens, "already-prefixed query") &&
                max_abs_diff(reply.embedding, query.embedding) <= 1e-6,
            "query content already starting with configured prompt is not duplicated; vector/usage equal single prefix");
      const std::string wrapped_prefixed =
          "\n\n<|im_start|>user\n" + prefixed_query + "<|im_end|>\n<embedding>";
      const Reply wrapped = request_embed(service.port, wrapped_prefixed, R"("input_type":"query")");
      ++successful_requests;
      check(valid_ok(wrapped, query_tokens, "pre-rendered already-prefixed query") &&
                max_abs_diff(wrapped.embedding, query.embedding) <= 1e-6,
            "pre-rendered already-prefixed query yields one wrapper, one prefix and one <embedding>");
      const Reply raw_with_prefix_text = request_embed(service.port, prefixed_query);
      ++successful_requests;
      check(valid_ok(raw_with_prefix_text, query_tokens, "raw with literal prefixed text"),
            "raw preserves text already containing prompt-like literal content without claiming task routing");
    }
    {
      const std::string prefixed_doc = document_prompt + "\nhello world";
      const Reply reply = request_embed(service.port, prefixed_doc, R"("input_type":"document")");
      ++successful_requests;
      check(valid_ok(reply, document_tokens, "already-prefixed document") &&
                max_abs_diff(reply.embedding, document.embedding) <= 1e-6,
            "document content already starting with configured prompt is not duplicated");
      const std::string prefixed_class = classify_prompt + "\nhello world";
      const Reply classified =
          request_embed(service.port, prefixed_class, R"("prompt_name":"Classification")");
      ++successful_requests;
      check(valid_ok(classified, class_tokens, "already-prefixed Classification") &&
                max_abs_diff(classified.embedding, classification.embedding) <= 1e-6,
            "prompt_name Classification content already starting with instruction is not duplicated");
    }
    check(rejected(request_embed(service.port, "hello world", R"("input_type":"query","prompt_name":"Classification")"),
                   {"prompt_name", "input_type", "cannot be combined", "query", "Classification"}, "configured conflict"),
          "configured non-raw input_type + prompt_name conflict rejected 400");
    check(rejected(request_embed(service.port, "hello world", R"("prompt_name":"NoSuchTask")"),
                   {"prompt_name", "NoSuchTask", "Classification", "query", "document"}, "configured unknown prompt"),
          "unknown prompt_name rejected 400 naming value and configured prompt keys");
    check(rejected(request_embed(service.port, "\n<|im_start|>user\nhello world", R"("input_type":"document")"),
                   {"Embedding chat requires one user turn without a generation prompt"}, "configured malformed wrapper"),
          "configured service malformed pre-rendered user turn rejected 400 before inference");

    const Reply boundary_raw = request_embed(service.port, boundary_text);
    ++successful_requests;
    check_task_success(boundary_raw, "configured boundary raw (official 57 tokens)", t25a_tokens.at("raw-boundary-57"));
    const Reply boundary_query =
        request_embed(service.port, boundary_text, R"("input_type":"query")");
    check(rejected(boundary_query,
                   {"too long", "64", std::to_string(t25a_tokens.at("query-boundary-66"))},
                   "configured query over boundary"),
          "configured query template is counted: official 66 tokens > 64-token bucket rejected 400 with real count");
    const Reply boundary_class =
        request_embed(service.port, boundary_text, R"("prompt_name":"Classification")");
    ++successful_requests;
    check_task_success(boundary_class, "configured Classification exact boundary",
                       t25a_tokens.at("classification-boundary-64"));
    check(boundary_class.status == 200 && boundary_class.prompt_tokens == 64,
          "configured Classification template is counted and exact 64-token boundary is accepted without truncation");
    const Reply recovered_query =
        request_embed(service.port, "hello world", R"("input_type":"query")");
    ++successful_requests;
    check(valid_ok(recovered_query, query_tokens, "configured query recovery") &&
              max_abs_diff(recovered_query.embedding, query.embedding) <= 1e-6,
          "configured query recovers after over-budget and malformed rejections with identical vector");

    const int status = stop_service(service);
    check(exited_ok(status), "configured-prompt service shuts down cleanly on SIGTERM (exit 0)");
    const std::string log = read_file(service.output_path);
    check(count_occurrences(log, "wemm request ok:") == successful_requests,
          "configured log has one wemm request ok per successful HTTP request (" +
              std::to_string(successful_requests) + ")");
    check(count_occurrences(log, "final_token_id=248077 final_token_matches=true") == successful_requests,
          "configured log confirms one final <embedding> 248077 per success after task routing");
    check(has(log, "wemm task prompts: source=config_sentence_transformers.json configured=3 mode=raw/query/document+prompt_name"),
          "configured service log reports three loaded prompts from config_sentence_transformers.json");
    ::unlink(service.output_path.c_str());
  }

  std::printf("\n[read-only source and cleanup]\n");
  const DirSnapshot after_snapshot = snapshot_dir(model_dir);
  check(before_snapshot == after_snapshot && original_prompt_sha ==
                                                   ghostane::sha256_file(model_dir + "/config_sentence_transformers.json"),
        "official read-only source entries, sizes, mtimes and config_sentence_transformers.json SHA-256 unchanged");
  remove_tree(temp_root);

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
  try {
    return run_t25a_blackbox(argc, argv);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL unexpected T25a blackbox exception: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "FAIL unexpected T25a blackbox exception\n");
    return 1;
  }
}
