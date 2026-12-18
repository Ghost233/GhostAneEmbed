// Black-box acceptance tests for T13a Gemma automatic compilation and cache.
// Drives the real ghost-ane-embed process over its public CLI/HTTP interface
// against a compatible EmbeddingGemma 2 Core ML package and the pinned
// official google/embeddinggemma-2 reference vectors.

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
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "json.h"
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

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool write_file(const std::string &path, const std::string &content) {
  std::error_code ec;
  fs::create_directories(fs::path(path).parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
  return static_cast<bool>(out);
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

std::string make_temp_path(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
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
  ::mkdir(current.c_str(), 0700);
}

struct FileState {
  std::uint64_t inode = 0;
  long long mtime_ns = 0;
  std::uint64_t bytes = 0;
  std::string sha256;
  bool operator==(const FileState &other) const {
    return inode == other.inode && mtime_ns == other.mtime_ns && bytes == other.bytes && sha256 == other.sha256;
  }
};

std::map<std::string, FileState> snapshot_tree(const std::string &root) {
  std::map<std::string, FileState> snapshot;
  std::error_code ec;
  const fs::path base(root);
  if (!fs::is_directory(base, ec)) return snapshot;
  for (fs::recursive_directory_iterator it(base, ec), end; !ec && it != end; it.increment(ec)) {
    const fs::file_status status = it->symlink_status(ec);
    if (ec || !fs::is_regular_file(status)) continue;
    const std::string relative = it->path().lexically_relative(base).generic_string();
    struct stat st {};
    if (::stat(it->path().c_str(), &st) != 0) continue;
    FileState state;
    state.inode = static_cast<std::uint64_t>(st.st_ino);
    state.mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
    state.bytes = static_cast<std::uint64_t>(st.st_size);
    try {
      state.sha256 = ghostane::sha256_file(it->path().string());
    } catch (...) {
      state.sha256 = "<unreadable>";
    }
    snapshot.emplace(relative, std::move(state));
  }
  return snapshot;
}

std::string snapshot_summary(const std::map<std::string, FileState> &snapshot) {
  std::uint64_t total = 0;
  for (const auto &[path, state] : snapshot) total += state.bytes;
  return std::to_string(snapshot.size()) + " files, " + std::to_string(total) + " bytes";
}

std::vector<std::string> build_env(const std::string &home, const std::string &tmpdir,
                                   const std::string &env_cache_dir, bool set_env_cache) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("HOME=", 0) == 0 || entry.rfind("CFFIXED_USER_HOME=", 0) == 0 ||
        entry.rfind("TMPDIR=", 0) == 0 || entry.rfind("GHOST_ANE_EMBED_CACHE_DIR=", 0) == 0) {
      continue;
    }
    env.push_back(entry);
  }
  env.push_back("HOME=" + home);
  env.push_back("CFFIXED_USER_HOME=" + home);
  env.push_back("TMPDIR=" + tmpdir);
  if (set_env_cache) env.push_back("GHOST_ANE_EMBED_CACHE_DIR=" + env_cache_dir);
  return env;
}

struct Child {
  pid_t pid = -1;
  std::string output_path;
};

Child spawn_child(const std::string &exe, const std::vector<std::string> &args,
                  const std::vector<std::string> &env) {
  Child child;
  child.output_path = make_temp_path("ghostane-t13a-log");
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
  const int status = wait_for_exit(child.pid, 20000);
  child.pid = -1;
  return status;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }
bool exited_nonzero(int status) { return WIFEXITED(status) && WEXITSTATUS(status) != 0; }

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
  timeval timeout{60, 0};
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

std::vector<double> json_numbers(const ghostane::json::Value &value, bool *ok) {
  std::vector<double> out;
  *ok = value.type == ghostane::json::Value::Type::Array;
  if (!*ok) return out;
  for (const auto &item : value.array) {
    if (item.type != ghostane::json::Value::Type::Number) {
      *ok = false;
      return {};
    }
    out.push_back(item.number);
  }
  return out;
}

double l2_norm(const std::vector<double> &values) {
  double sum = 0.0;
  for (double x : values) sum += x * x;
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
  double cosine_min = 0.999;
  std::string model_id;
  std::string revision;
};

bool load_reference(const std::string &reference_dir, Reference *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/cases.json"), &error);
  if (!root.has_value()) return false;
  const auto *model = root->find("model");
  const auto *ref = root->find("reference");
  const auto *cases = root->find("cases");
  if (!model || !ref || !cases) return false;
  if (const auto *id = model->find("id")) out->model_id = id->string;
  if (const auto *rev = model->find("revision")) out->revision = rev->string;
  if (const auto *threshold = ref->find("cosine_min")) out->cosine_min = threshold->number;
  for (const auto &item : cases->array) {
    ReferenceCase c;
    c.id = item.find("id")->string;
    c.input = item.find("input")->string;
    bool ok = false;
    c.embedding = json_numbers(*item.find("embedding"), &ok);
    if (!ok) return false;
    out->cases.push_back(std::move(c));
  }
  return !out->cases.empty();
}

struct EmbedReply {
  int status = 0;
  std::string raw;
  std::vector<double> embedding;
  std::string model;
  bool valid_shape = false;
};

EmbedReply request_embedding(std::uint16_t port, const std::string &input) {
  EmbedReply reply;
  const HttpResult http =
      http_request(port, "POST", "/v1/embeddings", "{\"input\":" + ghostane::json::quote(input) + "}");
  reply.status = http.status;
  reply.raw = http.body;
  if (http.status != 200) return reply;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root.has_value()) return reply;
  if (const auto *model = root->find("model")) reply.model = model->string;
  const auto *data = root->find("data");
  if (!data || data->array.size() != 1) return reply;
  const auto *embedding = data->array[0].find("embedding");
  if (!embedding) return reply;
  bool ok = false;
  reply.embedding = json_numbers(*embedding, &ok);
  reply.valid_shape = ok && reply.embedding.size() == 768;
  return reply;
}

struct Service {
  Child child;
  std::uint16_t port = 0;
};

struct RunResult {
  bool ready = false;
  bool saw_loading = false;
  bool exited_early = false;
  int exit_status = -1;
  double ready_ms = 0.0;
  std::string log;
};

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cli_cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir, const std::string &env_cache_dir,
                      bool set_env_cache) {
  Service service;
  service.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                   std::to_string(service.port)};
  if (!cli_cache_dir.empty()) {
    args.push_back("--cache-dir");
    args.push_back(cli_cache_dir);
  }
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir, env_cache_dir, set_env_cache));
  return service;
}

RunResult wait_ready(Service &service, int timeout_ms) {
  RunResult result;
  const auto started = std::chrono::steady_clock::now();
  bool connected = false;
  auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  };
  while (elapsed_ms() < timeout_ms) {
    if (try_connect(service.port, 50)) {
      connected = true;
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) {
      result.exited_early = true;
      result.exit_status = status;
      service.child.pid = -1;
      result.log = read_file(service.child.output_path);
      return result;
    }
    ::usleep(10000);
  }
  if (!connected) {
    result.log = read_file(service.child.output_path);
    return result;
  }
  while (elapsed_ms() < timeout_ms) {
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    if (health.status == 503 && has(health.body, "loading")) result.saw_loading = true;
    if (health.status == 200 && has(health.body, "ok")) {
      result.ready = true;
      result.ready_ms = elapsed_ms();
      result.log = read_file(service.child.output_path);
      return result;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) {
      result.exited_early = true;
      result.exit_status = status;
      service.child.pid = -1;
      result.log = read_file(service.child.output_path);
      return result;
    }
    ::usleep(20000);
  }
  result.log = read_file(service.child.output_path);
  return result;
}

void finish_service(Service &service, RunResult &run, const std::string &label, bool *clean_exit) {
  const int status = stop_child(service.child);
  run.exit_status = status;
  if (clean_exit != nullptr) *clean_exit = exited_ok(status);
  if (!clean_exit) check(exited_ok(status), label + ": service shuts down cleanly on SIGTERM (exit 0)");
  if (run.log.empty()) run.log = read_file(service.child.output_path);
  ::unlink(service.child.output_path.c_str());
}

std::string cache_line(const std::string &log) {
  std::size_t start = 0;
  while (start < log.size()) {
    std::size_t end = log.find('\n', start);
    if (end == std::string::npos) end = log.size();
    const std::string line = log.substr(start, end - start);
    if (has(line, "coreml cache decision=")) return line;
    start = end + 1;
  }
  return {};
}

std::string cache_field(const std::string &line, const std::string &key) {
  const std::string needle = " " + key + "=";
  const std::size_t position = line.find(needle);
  if (position == std::string::npos) return "";
  const std::size_t value_start = position + needle.size();
  const std::size_t value_end = line.find(' ', value_start);
  return line.substr(value_start, value_end == std::string::npos ? std::string::npos : value_end - value_start);
}

double cache_number(const std::string &line, const std::string &key) {
  const std::string value = cache_field(line, key);
  if (value.empty()) return -1.0;
  try {
    return std::stod(value);
  } catch (...) {
    return -1.0;
  }
}

bool read_manifest(const std::string &path, ghostane::CoreMlCacheManifest *out, std::string *error) {
  try {
    const ghostane::Json document = ghostane::Json::parse(read_file(path));
    return ghostane::coreml_manifest_from_json(document, out, error);
  } catch (const std::exception &exception) {
    if (error != nullptr) *error = exception.what();
    return false;
  }
}

bool verify_vectors(std::uint16_t port, const Reference &reference, const std::string &label,
                    std::vector<std::vector<double>> *vectors) {
  bool all_ok = true;
  double min_cosine = 1.0;
  bool all_finite = true;
  bool all_norm_ok = true;
  for (const ReferenceCase &c : reference.cases) {
    const EmbedReply reply = request_embedding(port, c.input);
    bool case_ok = reply.status == 200 && reply.valid_shape && reply.model == "embeddinggemma-2";
    if (!case_ok) {
      std::printf("  %s case %s failed: status=%d body=%.200s\n", label.c_str(), c.id.c_str(), reply.status,
                  reply.raw.c_str());
      all_ok = false;
      continue;
    }
    bool finite = true;
    for (double value : reply.embedding) {
      if (!std::isfinite(value)) finite = false;
    }
    const double norm = l2_norm(reply.embedding);
    const double cos = cosine(reply.embedding, c.embedding);
    min_cosine = std::min(min_cosine, cos);
    all_finite = all_finite && finite;
    all_norm_ok = all_norm_ok && std::fabs(norm - 1.0) <= 0.005;
    if (!(finite && std::fabs(norm - 1.0) <= 0.005 && cos >= reference.cosine_min)) case_ok = false;
    if (vectors != nullptr) vectors->push_back(reply.embedding);
    if (!case_ok) {
      std::printf("  %s case %s invalid: finite=%d norm=%.9f cosine=%.9f\n", label.c_str(), c.id.c_str(),
                  finite, norm, cos);
      all_ok = false;
    }
  }
  check(all_ok, label + ": all " + std::to_string(reference.cases.size()) +
                   " cases match official reference (finite, L2-normalized, cosine >= " +
                   std::to_string(reference.cosine_min) + ", min observed " + std::to_string(min_cosine) + ")");
  check(all_finite, label + ": all embedding values finite");
  check(all_norm_ok, label + ": all embeddings L2-normalized");
  return all_ok;
}

bool verify_first_case(std::uint16_t port, const Reference &reference, const std::string &label) {
  const ReferenceCase &c = reference.cases[0];
  const EmbedReply reply = request_embedding(port, c.input);
  bool finite = reply.valid_shape;
  for (double value : reply.embedding) {
    if (!std::isfinite(value)) finite = false;
  }
  const double norm = l2_norm(reply.embedding);
  const double cos = cosine(reply.embedding, c.embedding);
  const bool ok = reply.status == 200 && reply.valid_shape && finite && std::fabs(norm - 1.0) <= 0.005 &&
                   cos >= reference.cosine_min;
  check(ok, label + ": embedding matches official reference after cache event (cosine " +
                 std::to_string(cos) + ")");
  return ok;
}

std::string first_root_line(const std::string &log) {
  std::size_t start = 0;
  while (start < log.size()) {
    std::size_t end = log.find('\n', start);
    if (end == std::string::npos) end = log.size();
    const std::string line = log.substr(start, end - start);
    if (has(line, "Core ML cache root:")) return line;
    start = end + 1;
  }
  return {};
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 4) {
    std::fprintf(stderr, "usage: gemma_cache_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string reference_dir = argv[3];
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
  check(reference.model_id == "google/embeddinggemma-2" &&
            reference.revision == "f9972ac22e696a105c482202646979e33e4b5a1e",
        "reference is pinned to google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e");
  check(reference.cosine_min >= 0.999, "reference threshold is at least 0.999 for FP16 package output");

  const std::string temp_root = make_temp_dir("ghostane-gemma-cache-blackbox");
  struct Cleanup {
    std::string path;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  } cleanup{temp_root};
  const std::string home = temp_root + "/home";
  const std::string test_tmp = home + "/tmp";
  make_dirs(home + "/Library/Caches");
  make_dirs(test_tmp);
  const std::string cache_cli = temp_root + "/cache-cli";
  const std::string env_cache_fresh = temp_root + "/cache-env-fresh";
  const std::string default_cache = home + "/Library/Caches/GhostAneEmbed";

  // Read-only source snapshot before any engine run.
  const std::map<std::string, FileState> source_before = snapshot_tree(model_dir);
  check(!source_before.empty(), "source snapshot captured " + snapshot_summary(source_before));
  ghostane::CoreMlSourceFingerprint source_fp;
  std::string fingerprint_error;
  check(ghostane::compute_coreml_source_fingerprint(model_dir, &source_fp, &fingerprint_error),
        "source fingerprint computed before tests");

  std::printf("\n[CLI help: cache directory precedence]\n");
  {
    const Child help = spawn_child(exe, {"--help"}, build_env(home, test_tmp, "", false));
    const int help_status = wait_for_exit(help.pid, 15000);
    const std::string help_text = read_file(help.output_path);
    ::unlink(help.output_path.c_str());
    check(exited_ok(help_status), "--help exits 0");
    check(has(help_text, "--cache-dir") && has(help_text, "GHOST_ANE_EMBED_CACHE_DIR") &&
              has(help_text, "$HOME/Library/Caches/GhostAneEmbed"),
          "--help documents --cache-dir > GHOST_ANE_EMBED_CACHE_DIR > default user cache");
    check(has(help_text, "compileModelAtURL") && has(help_text, "manifest.json") && has(help_text, "content-addressed"),
          "--help documents compiled cache reuse and manifest validation");
  }

  std::printf("\n[cold start: miss, compile, publish manifest]\n");
  double cold_ready_ms = 0.0;
  std::string initial_key;
  std::string initial_manifest_path;
  std::string initial_artifact_path;
  std::map<std::string, FileState> entry_after_cold;
  std::vector<std::vector<double>> cold_vectors;
  {
    Service service = start_service(exe, model_dir, cache_cli, home, test_tmp, "", false);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "cold start becomes ready (200 ok)");
    check(run.saw_loading, "cold start reports 503 loading while compiling/loading");
    cold_ready_ms = run.ready_ms;
    std::printf("  cold ready_ms=%.1f\n", cold_ready_ms);
    if (run.ready) {
      const std::string line = cache_line(run.log);
      initial_key = cache_field(line, "key");
      initial_manifest_path = cache_field(line, "manifest");
      initial_artifact_path = cache_field(line, "artifact");
      const std::string expected_manifest = ghostane::coreml_cache_paths(cache_cli, initial_key).manifest_path;
      check(has(first_root_line(run.log), "(source=cli:--cache-dir)") && has(first_root_line(run.log), cache_cli),
            "cold start resolves cache root from --cache-dir");
      check(cache_field(line, "decision") == "miss" && cache_field(line, "action") == "compile" &&
                cache_field(line, "compile_calls") == "1" && cache_number(line, "compile_ms") > 0.0,
            "cold log records decision=miss action=compile compile_calls=1 with positive compile_ms");
      check(initial_key.size() == 64 && cache_field(line, "source_fingerprint") == source_fp.sha256,
            "cold cache key binds the read-only source fingerprint");
      check(cache_field(line, "profile") == "fp16" && cache_field(line, "compute_units") == "cpuAndNeuralEngine" &&
                cache_field(line, "bucket_tokens") == "64",
            "cold log records actual profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=64");
      check(initial_manifest_path == expected_manifest, "cold log names the content-addressed manifest path");
      ghostane::CoreMlCacheManifest manifest;
      std::string manifest_error;
      const bool parsed = read_manifest(initial_manifest_path, &manifest, &manifest_error);
      check(parsed, "cold cache manifest.json parses" + (parsed ? std::string() : " (" + manifest_error + ")"));
      check(parsed && manifest.cache_key == initial_key && manifest.source.sha256 == source_fp.sha256 &&
                manifest.source.files == source_fp.files && manifest.config.profile == "fp16" &&
                manifest.config.compute_units == "cpuAndNeuralEngine" && manifest.config.bucket_tokens == 64 &&
                manifest.config.function_name == "embed_64" && manifest.config.model_name == "embeddinggemma-2" &&
                !manifest.config.os_version.empty() && !manifest.artifact_files.empty() &&
                !manifest.created_at.empty(),
            "cold manifest records source hashes, config/profile/bucket/compute units/OS, artifact inventory and time");
      check(fs::is_directory(initial_artifact_path) && fs::is_regular_file(initial_manifest_path),
            "cold start published compiled artifact and manifest into the cache entry");
      entry_after_cold = snapshot_tree(ghostane::coreml_cache_paths(cache_cli, initial_key).entry_dir);
      check(verify_vectors(service.port, reference, "cold", &cold_vectors),
            "cold start serves official-reference embeddings");
    } else {
      std::printf("----- cold service log -----\n%s\n----------------------------\n", run.log.substr(0, 6000).c_str());
    }
    finish_service(service, run, "cold", nullptr);
  }

  std::printf("\n[warm start: cache hit, no compileModelAtURL, identical vectors]\n");
  double warm_ready_ms = 0.0;
  {
    Service service = start_service(exe, model_dir, cache_cli, home, test_tmp, "", false);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "warm start becomes ready (200 ok)");
    check(run.saw_loading, "warm start reports 503 loading while loading the cached model");
    warm_ready_ms = run.ready_ms;
    std::printf("  warm ready_ms=%.1f\n", warm_ready_ms);
    if (run.ready) {
      const std::string line = cache_line(run.log);
      check(cache_field(line, "decision") == "hit" && cache_field(line, "action") == "load" &&
                cache_field(line, "compile_calls") == "0" && cache_number(line, "compile_ms") == 0.0,
            "warm log records decision=hit action=load compile_calls=0 compile_ms=0");
      check(cache_field(line, "key") == initial_key && cache_field(line, "manifest") == initial_manifest_path &&
                cache_field(line, "source_fingerprint") == source_fp.sha256,
            "warm hit selects the same cache key, manifest and source fingerprint");
      check(cache_number(line, "load_ms") > 0.0 && cache_number(line, "validate_ms") > 0.0,
            "warm log records real manifest validation and model load timings");
      const std::map<std::string, FileState> entry_after_warm =
          snapshot_tree(ghostane::coreml_cache_paths(cache_cli, initial_key).entry_dir);
      bool same_entries = entry_after_warm.size() == entry_after_cold.size();
      for (const auto &[path, state] : entry_after_cold) {
        const auto found = entry_after_warm.find(path);
        if (found == entry_after_warm.end() || !(found->second == state)) same_entries = false;
      }
      check(same_entries,
            "warm start does not rewrite manifest or artifact (inode, mtime, size and SHA-256 unchanged)");
      check(warm_ready_ms < cold_ready_ms, "warm cache load is faster than cold compile+load (" +
                                                  std::to_string(warm_ready_ms) + " ms < " +
                                                  std::to_string(cold_ready_ms) + " ms)");
      std::vector<std::vector<double>> warm_vectors;
      verify_vectors(service.port, reference, "warm", &warm_vectors);
      check(warm_vectors == cold_vectors && !warm_vectors.empty(),
            "warm embeddings are bit-for-bit identical to cold embeddings for every reference case");
    } else {
      std::printf("----- warm service log -----\n%s\n----------------------------\n", run.log.substr(0, 4000).c_str());
    }
    finish_service(service, run, "warm", nullptr);
  }

  std::printf("\n[precedence: --cache-dir over GHOST_ANE_EMBED_CACHE_DIR over default]\n");
  {
    Service service = start_service(exe, model_dir, cache_cli, home, test_tmp, env_cache_fresh, true);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "CLI+env precedence run becomes ready");
    if (run.ready) {
      const std::string line = cache_line(run.log);
      check(has(first_root_line(run.log), "(source=cli:--cache-dir)") && has(first_root_line(run.log), cache_cli),
            "--cache-dir wins when GHOST_ANE_EMBED_CACHE_DIR is also set");
      check(cache_field(line, "decision") == "hit" && cache_field(line, "compile_calls") == "0",
            "--cache-dir precedence run reuses the already built cache entry");
      check(!fs::exists(fs::path(env_cache_fresh) / "coreml"),
            "GHOST_ANE_EMBED_CACHE_DIR directory is untouched when --cache-dir is provided");
    }
    finish_service(service, run, "cli-over-env", nullptr);
  }
  {
    Service service = start_service(exe, model_dir, "", home, test_tmp, cache_cli, true);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "env-only cache run becomes ready");
    if (run.ready) {
      const std::string line = cache_line(run.log);
      check(has(first_root_line(run.log), "(source=env:GHOST_ANE_EMBED_CACHE_DIR)") &&
                has(first_root_line(run.log), cache_cli),
            "GHOST_ANE_EMBED_CACHE_DIR is used when --cache-dir is absent and wins over the default");
      check(cache_field(line, "decision") == "hit" && cache_field(line, "compile_calls") == "0" &&
                cache_field(line, "manifest") == initial_manifest_path,
            "env cache root reuses the exact cache entry built through --cache-dir");
      check(!fs::exists(fs::path(default_cache) / "coreml"),
            "default user cache is untouched when GHOST_ANE_EMBED_CACHE_DIR is set");
    }
    finish_service(service, run, "env-over-default", nullptr);
  }
  {
    Service service = start_service(exe, model_dir, "", home, test_tmp, "", false);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "default-cache run becomes ready");
    if (run.ready) {
      const std::string line = cache_line(run.log);
      check(has(first_root_line(run.log), "(source=default:$HOME/Library/Caches/GhostAneEmbed)") &&
                first_root_line(run.log).find(default_cache) != std::string::npos,
            "default independent user cache is $HOME/Library/Caches/GhostAneEmbed when no override is set");
      check(cache_field(line, "decision") == "miss" && cache_field(line, "action") == "compile" &&
                cache_field(line, "compile_calls") == "1",
            "default cache cold-misses and compiles into the user cache directory");
      const std::string manifest_path = cache_field(line, "manifest");
      check(manifest_path.rfind(default_cache, 0) == 0 && fs::is_regular_file(manifest_path),
            "default cache manifest is written below HOME/Library/Caches/GhostAneEmbed");
      verify_first_case(service.port, reference, "default-cache");
    }
    finish_service(service, run, "default", nullptr);
  }

  std::printf("\n[source content change: new fingerprint, new key, recompile; old entry untouched]\n");
  {
    const std::string model_copy = temp_root + "/model-copy";
    std::error_code copy_ec;
    fs::copy(model_dir, model_copy, fs::copy_options::recursive, copy_ec);
    check(!copy_ec, "read-only source copied to a temporary writable location");
    ghostane::CoreMlSourceFingerprint copied_fp;
    std::string copied_error;
    check(ghostane::compute_coreml_source_fingerprint(model_copy, &copied_fp, &copied_error) &&
              copied_fp.sha256 == source_fp.sha256,
          "unmodified temporary source copy has the same fingerprint (path independent)");
    const std::string manifest_file = model_copy + "/EmbeddingGemma2Text.mlpackage/Manifest.json";
    const std::string original_manifest = read_file(manifest_file);
    check(write_file(manifest_file, original_manifest + "\n"), "temporary source package Manifest.json modified (whitespace)");
    ghostane::CoreMlSourceFingerprint changed_fp;
    std::string changed_error;
    check(ghostane::compute_coreml_source_fingerprint(model_copy, &changed_fp, &changed_error) &&
              changed_fp.sha256 != source_fp.sha256,
          "changing a read-only package structure file changes the source fingerprint");
    const std::string cached_old_entry = ghostane::coreml_cache_paths(cache_cli, initial_key).entry_dir;
    const std::map<std::string, FileState> old_entry_before = snapshot_tree(cached_old_entry);
    Service service = start_service(exe, model_copy, cache_cli, home, test_tmp, "", false);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "source-change run becomes ready after recompiling");
    if (run.ready) {
      const std::string line = cache_line(run.log);
      const std::string new_key = cache_field(line, "key");
      check(cache_field(line, "decision") == "miss" && cache_field(line, "action") == "compile" &&
                cache_field(line, "compile_calls") == "1" && cache_number(line, "compile_ms") > 0.0,
            "source change triggers a cold miss and real recompile (compileModelAtURL called once)");
      check(new_key.size() == 64 && new_key != initial_key,
            "source change selects a new content-addressed cache key (old " + initial_key.substr(0, 12) +
                "..., new " + new_key.substr(0, 12) + "...)");
      check(cache_field(line, "source_fingerprint") == changed_fp.sha256,
            "new cache entry binds the changed source fingerprint");
      const std::string new_manifest = cache_field(line, "manifest");
      check(new_manifest == ghostane::coreml_cache_paths(cache_cli, new_key).manifest_path &&
                fs::is_regular_file(new_manifest),
            "new cache entry has its own manifest.json");
      ghostane::CoreMlCacheManifest manifest;
      std::string manifest_error;
      const bool parsed = read_manifest(new_manifest, &manifest, &manifest_error);
      check(parsed && manifest.cache_key == new_key && manifest.source.sha256 == changed_fp.sha256,
            "new manifest records the new key and changed source inventory");
      const std::map<std::string, FileState> old_entry_after = snapshot_tree(cached_old_entry);
      check(old_entry_after.size() == old_entry_before.size(), "old cache entry still exists with same file count");
      bool old_untouched = old_entry_after.size() == old_entry_before.size();
      for (const auto &[path, state] : old_entry_before) {
        const auto found = old_entry_after.find(path);
        if (found == old_entry_after.end() || !(found->second == state)) old_untouched = false;
      }
      check(old_untouched, "old cache entry files and artifact were not overwritten or reused");
      verify_first_case(service.port, reference, "source-change");
    } else {
      std::printf("----- source-change service log -----\n%s\n----------------------------\n", run.log.substr(0, 5000).c_str());
    }
    finish_service(service, run, "source-change", nullptr);
  }

  std::printf("\n[manifest metadata mismatch: invalidate and rebuild]\n");
  std::map<std::string, FileState> entry_before_metadata;
  {
    const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths(cache_cli, initial_key);
    const std::string original_manifest = read_file(paths.manifest_path);
    const std::string needle = "\"profile\": \"fp16\"";
    const std::size_t position = original_manifest.find(needle);
    check(position != std::string::npos, "manifest contains the fp16 profile field to tamper with");
    std::string tampered = original_manifest;
    if (position != std::string::npos) tampered.replace(position, needle.size(), "\"profile\": \"w8a16\"");
    write_file(paths.manifest_path, tampered);
    entry_before_metadata = snapshot_tree(paths.entry_dir);
    Service service = start_service(exe, model_dir, cache_cli, home, test_tmp, "", false);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "metadata-mismatch run becomes ready after safe rebuild");
    if (run.ready) {
      const std::string line = cache_line(run.log);
      check(cache_field(line, "decision") == "invalid" && cache_field(line, "action") == "compile" &&
                cache_field(line, "compile_calls") == "1" && has(line, "manifest config mismatch") &&
                has(line, "profile"),
            "tampered manifest profile is rejected with a clear diagnostic and triggers recompile");
      ghostane::CoreMlCacheManifest manifest;
      std::string manifest_error;
      const bool parsed = read_manifest(paths.manifest_path, &manifest, &manifest_error);
      check(parsed && manifest.config.profile == "fp16" && manifest.cache_key == initial_key,
            "rebuilt manifest is restored with the expected profile and key");
      const std::map<std::string, FileState> entry_after = snapshot_tree(paths.entry_dir);
      const auto before_it = entry_before_metadata.find("EmbeddingGemma2Text.mlmodelc/coremldata.bin");
      const auto after_it = entry_after.find("EmbeddingGemma2Text.mlmodelc/coremldata.bin");
      check(before_it != entry_before_metadata.end() && after_it != entry_after.end() &&
                before_it->second.inode != after_it->second.inode,
            "metadata mismatch recompiled and replaced the artifact (new inode)");
      verify_first_case(service.port, reference, "metadata-mismatch");
    }
    finish_service(service, run, "metadata-mismatch", nullptr);
  }

  std::printf("\n[corrupt cache: malformed manifest and corrupt artifact safely rebuild]\n");
  {
    const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths(cache_cli, initial_key);
    write_file(paths.manifest_path, "{\"format\": " );
    Service service = start_service(exe, model_dir, cache_cli, home, test_tmp, "", false);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "corrupt-manifest run becomes ready after safe rebuild");
    if (run.ready) {
      const std::string line = cache_line(run.log);
      check(cache_field(line, "decision") == "invalid" && cache_field(line, "action") == "compile" &&
                cache_field(line, "compile_calls") == "1" && has(line, "not valid JSON"),
            "malformed manifest JSON is rejected with diagnostic and triggers recompile");
      ghostane::CoreMlCacheManifest manifest;
      std::string manifest_error;
      check(read_manifest(paths.manifest_path, &manifest, &manifest_error) && manifest.cache_key == initial_key,
            "manifest.json is valid again after rebuild");
      verify_first_case(service.port, reference, "corrupt-manifest");
    }
    finish_service(service, run, "corrupt-manifest", nullptr);
  }
  {
    const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths(cache_cli, initial_key);
    const std::string model_mil = paths.artifact_dir + "/model.mil";
    check(write_file(model_mil, "corrupted-cache-artifact"), "cached artifact model.mil corrupted on disk");
    Service service = start_service(exe, model_dir, cache_cli, home, test_tmp, "", false);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "corrupt-artifact run becomes ready after safe rebuild");
    if (run.ready) {
      const std::string line = cache_line(run.log);
      check(cache_field(line, "decision") == "invalid" && cache_field(line, "action") == "compile" &&
                cache_field(line, "compile_calls") == "1" && has(line, "artifact") && has(line, "mismatch"),
            "corrupt cached artifact is detected by manifest validation and triggers recompile");
      const std::map<std::string, FileState> entry_after = snapshot_tree(paths.entry_dir);
      const auto mil = entry_after.find("EmbeddingGemma2Text.mlmodelc/model.mil");
      check(mil != entry_after.end() && mil->second.bytes > 1000000, "artifact model.mil restored to full size");
      verify_first_case(service.port, reference, "corrupt-artifact");
    }
    finish_service(service, run, "corrupt-artifact", nullptr);
  }

  std::printf("\n[unwritable cache path: clear diagnostic and nonzero exit]\n");
  {
    const std::string blocking_file = temp_root + "/cache-path-blocking-file";
    write_file(blocking_file, "this regular file is not a cache directory\n");
    Service service = start_service(exe, model_dir, blocking_file, home, test_tmp, "", false);
    const int status = wait_for_exit(service.child.pid, 30000);
    service.child.pid = -1;
    const std::string log = read_file(service.child.output_path);
    ::unlink(service.child.output_path.c_str());
    check(exited_nonzero(status), "cache path pointing at a regular file exits nonzero");
    check(has(log, "cannot create Core ML cache directory") && has(log, "cache-path-blocking-file") &&
              has(log, "cache root"),
          "unwritable cache path prints a clear cache diagnostic naming the path");
  }
  {
    const std::string read_only_cache = temp_root + "/readonly-cache";
    fs::create_directories(read_only_cache);
    fs::permissions(read_only_cache, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace);
    Service service = start_service(exe, model_dir, read_only_cache, home, test_tmp, "", false);
    const int status = wait_for_exit(service.child.pid, 30000);
    service.child.pid = -1;
    const std::string log = read_file(service.child.output_path);
    ::unlink(service.child.output_path.c_str());
    fs::permissions(read_only_cache, fs::perms::owner_all, fs::perm_options::replace);
    check(exited_nonzero(status), "unwritable read-only cache directory exits nonzero");
    check(has(log, "cannot create Core ML cache directory") && has(log, read_only_cache) && has(log, "Permission denied"),
          "unwritable cache directory prints a clear permission diagnostic");
  }

  std::printf("\n[read-only source integrity after all cache runs]\n");
  {
    const std::map<std::string, FileState> source_after = snapshot_tree(model_dir);
    bool same = source_after.size() == source_before.size();
    for (const auto &[path, state] : source_before) {
      const auto found = source_after.find(path);
      if (found == source_after.end() || found->second.sha256 != state.sha256 || found->second.bytes != state.bytes) {
        same = false;
        std::printf("  changed source file: %s\n", path.c_str());
      }
    }
    check(same, "read-only model directory contents and SHA-256 unchanged before/after tests (" +
                   snapshot_summary(source_before) + ")");
    ghostane::CoreMlSourceFingerprint source_after_fp;
    std::string error;
    check(ghostane::compute_coreml_source_fingerprint(model_dir, &source_after_fp, &error) &&
              source_after_fp.sha256 == source_fp.sha256 && source_after_fp.files == source_fp.files,
          "read-only source fingerprint unchanged before/after tests");
  }

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
