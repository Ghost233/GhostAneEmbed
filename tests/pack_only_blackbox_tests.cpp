// Black-box acceptance tests for T13b independent offline pre-packaging.
// Drives the real ghost-ane-embed process through the public CLI/HTTP
// interface against a compatible EmbeddingGemma 2 Core ML package and the
// pinned official google/embeddinggemma-2 reference vectors.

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
#include <optional>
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

bool same_snapshot(const std::map<std::string, FileState> &before,
                   const std::map<std::string, FileState> &after) {
  if (before.size() != after.size()) return false;
  for (const auto &[path, state] : before) {
    const auto found = after.find(path);
    if (found == after.end() || !(found->second == state)) return false;
  }
  return true;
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
  std::string stdout_path;
  std::string stderr_path;
};

Child spawn_child(const std::string &exe, const std::vector<std::string> &args,
                  const std::vector<std::string> &env) {
  Child child;
  child.stdout_path = make_temp_path("ghostane-t13b-out");
  child.stderr_path = make_temp_path("ghostane-t13b-err");
  const int out_fd = ::open(child.stdout_path.c_str(), O_WRONLY | O_TRUNC);
  const int err_fd = ::open(child.stderr_path.c_str(), O_WRONLY | O_TRUNC);
  if (out_fd < 0 || err_fd < 0) {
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
  posix_spawn_file_actions_adddup2(&actions, err_fd, STDERR_FILENO);
  posix_spawn_file_actions_addclose(&actions, out_fd);
  posix_spawn_file_actions_addclose(&actions, err_fd);
  const int rc = posix_spawn(&child.pid, exe.c_str(), &actions, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  ::close(out_fd);
  ::close(err_fd);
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
    if (!case_ok) {
      std::printf("  %s case %s invalid: finite=%d norm=%.9f cosine=%.9f\n", label.c_str(), c.id.c_str(),
                  finite, norm, cos);
      all_ok = false;
    }
    if (vectors != nullptr) vectors->push_back(reply.embedding);
  }
  check(all_ok, label + ": all " + std::to_string(reference.cases.size()) +
                   " cases match official reference (finite, L2-normalized, cosine >= " +
                   std::to_string(reference.cosine_min) + ", min observed " + std::to_string(min_cosine) + ")");
  check(all_finite, label + ": all embedding values finite");
  check(all_norm_ok, label + ": all embeddings L2-normalized");
  return all_ok;
}

struct PackRun {
  bool timed_out = false;
  bool ever_connected = false;
  int status = -1;
  double elapsed_ms = 0.0;
  std::string out;
  std::string err;
};

PackRun run_pack_only(const std::string &exe, const std::vector<std::string> &args,
                      const std::vector<std::string> &env, int timeout_ms, std::uint16_t poll_port) {
  PackRun run;
  const auto started = std::chrono::steady_clock::now();
  Child child = spawn_child(exe, args, env);
  for (;;) {
    if (poll_port != 0 && try_connect(poll_port, 10)) run.ever_connected = true;
    int status = 0;
    const pid_t result = ::waitpid(child.pid, &status, WNOHANG);
    if (result == child.pid) {
      run.status = status;
      break;
    }
    if (result < 0 && errno != EINTR) {
      run.status = -1;
      break;
    }
    run.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (run.elapsed_ms >= timeout_ms) {
      run.timed_out = true;
      ::kill(child.pid, SIGKILL);
      ::waitpid(child.pid, &status, 0);
      run.status = status;
      break;
    }
    ::usleep(20000);
  }
  child.pid = -1;
  run.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  run.out = read_file(child.stdout_path);
  run.err = read_file(child.stderr_path);
  ::unlink(child.stdout_path.c_str());
  ::unlink(child.stderr_path.c_str());
  return run;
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
      result.log = read_file(service.child.stderr_path);
      return result;
    }
    ::usleep(10000);
  }
  if (!connected) {
    result.log = read_file(service.child.stderr_path);
    return result;
  }
  while (elapsed_ms() < timeout_ms) {
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    if (health.status == 503 && has(health.body, "loading")) result.saw_loading = true;
    if (health.status == 200 && has(health.body, "ok")) {
      result.ready = true;
      result.ready_ms = elapsed_ms();
      result.log = read_file(service.child.stderr_path);
      return result;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) {
      result.exited_early = true;
      result.exit_status = status;
      service.child.pid = -1;
      result.log = read_file(service.child.stderr_path);
      return result;
    }
    ::usleep(20000);
  }
  result.log = read_file(service.child.stderr_path);
  return result;
}

void finish_service(Service &service, RunResult &run, const std::string &label) {
  const int status = stop_child(service.child);
  run.exit_status = status;
  check(exited_ok(status), label + ": service shuts down cleanly on SIGTERM (exit 0)");
  if (run.log.empty()) run.log = read_file(service.child.stderr_path);
  ::unlink(service.child.stdout_path.c_str());
  ::unlink(service.child.stderr_path.c_str());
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

int count_manifests(const std::string &root) {
  std::error_code ec;
  if (!fs::is_directory(root, ec)) return 0;
  int count = 0;
  for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
    if (it->is_regular_file(ec) && it->path().filename() == "manifest.json") ++count;
  }
  return count;
}

int count_staging_dirs(const std::string &root) {
  std::error_code ec;
  if (!fs::is_directory(root, ec)) return 0;
  int count = 0;
  for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
    if (it->is_directory(ec) && it->path().filename().string().rfind(".staging-", 0) == 0) ++count;
  }
  return count;
}

std::optional<ghostane::json::Value> parse_report(const std::string &text, const std::string &label) {
  std::string error;
  auto parsed = ghostane::json::parse(text, &error);
  check(parsed.has_value(), label + ": stdout is one structured JSON report" +
                               (parsed.has_value() ? std::string() : " (" + error + ")"));
  return parsed;
}

std::string report_string(const ghostane::json::Value &root, const std::string &key) {
  const auto *value = root.find(key);
  if (value == nullptr || value->type != ghostane::json::Value::Type::String) return "";
  return value->string;
}

double report_number(const ghostane::json::Value &root, const std::string &key) {
  const auto *value = root.find(key);
  if (value == nullptr || value->type != ghostane::json::Value::Type::Number) return -1.0;
  return value->number;
}

bool report_bool(const ghostane::json::Value &root, const std::string &key) {
  const auto *value = root.find(key);
  return value != nullptr && value->type == ghostane::json::Value::Type::Boolean && value->boolean;
}

bool report_has_string(const ghostane::json::Value &root, const std::string &key, const std::string &needle) {
  return has(report_string(root, key), needle);
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 4) {
    std::fprintf(stderr, "usage: pack_only_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir>\n");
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

  const std::string temp_root = make_temp_dir("ghostane-pack-only-blackbox");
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

  const std::map<std::string, FileState> source_before = snapshot_tree(model_dir);
  check(!source_before.empty(), "source snapshot captured " + snapshot_summary(source_before));
  ghostane::CoreMlSourceFingerprint source_fp;
  std::string fingerprint_error;
  check(ghostane::compute_coreml_source_fingerprint(model_dir, &source_fp, &fingerprint_error),
        "source fingerprint computed before tests");

  std::printf("\n[CLI help: --pack-only offline preparation]\n");
  {
    const PackRun help = run_pack_only(exe, {"--help"}, build_env(home, test_tmp, "", false), 15000, 0);
    check(!help.timed_out && exited_ok(help.status), "--help exits 0");
    check(has(help.out, "--pack-only") && has(help.out, "without binding or listening") &&
              has(help.out, "cache root"),
          "--help documents --pack-only offline preparation and no listening");
  }

  std::printf("\n[cold --pack-only: prepare + verify without listening]\n");
  std::string pack_key;
  std::string pack_manifest_path;
  std::string pack_artifact_path;
  double cold_pack_ms = 0.0;
  std::map<std::string, FileState> entry_after_pack;
  {
    const std::uint16_t poll_port = reserve_free_port();
    const PackRun run = run_pack_only(
        exe,
        {"--pack-only", "-m", model_dir, "--cache-dir", cache_cli, "--host", "127.0.0.1", "--port",
         std::to_string(poll_port)},
        build_env(home, test_tmp, env_cache_fresh, true), 600000, poll_port);
    cold_pack_ms = run.elapsed_ms;
    check(!run.timed_out && exited_ok(run.status),
          "cold --pack-only exits 0 after offline preparation (elapsed " + std::to_string(run.elapsed_ms) + " ms)");
    check(!run.ever_connected, "cold --pack-only never accepts a TCP connection on its --port (no listener)");
    check(!has(run.err, "listening on http"), "cold --pack-only never logs a listening socket");
    check(!fs::exists(env_cache_fresh), "--pack-only honors --cache-dir precedence and leaves env cache untouched");
    const auto report = parse_report(run.out, "cold pack-only");
    if (report.has_value()) {
      const ghostane::json::Value &r = *report;
      pack_key = report_string(r, "cache_key");
      pack_manifest_path = report_string(r, "manifest_path");
      pack_artifact_path = report_string(r, "artifact_path");
      check(report_string(r, "mode") == "pack-only" && report_string(r, "status") == "ok",
            "report records mode=pack-only status=ok");
      check(report_bool(r, "valid") && report_bool(r, "pack_complete") && report_bool(r, "integrity_verified"),
            "report marks the prepared pack valid, complete and integrity-verified");
      check(report_string(r, "backend") == "coreml-gemma" && report_string(r, "model") == "embeddinggemma-2" &&
                report_string(r, "source_kind") == "compatible-package",
            "report identifies Gemma compatible-package backend/model/source kind");
      check(r.find("listened") != nullptr && !report_bool(r, "listened"),
            "report explicitly states no service port was bound/listened on");
      check(report_string(r, "cache_root") == cache_cli &&
                report_string(r, "cache_root_source") == "cli:--cache-dir",
            "report records resolved cache root and source");
      check(report_string(r, "cache_decision") == "miss" && report_string(r, "cache_action") == "compile" &&
                std::lround(report_number(r, "compile_calls")) == 1 && !report_bool(r, "reused"),
            "cold pack reports decision=miss action=compile compile_calls=1 reused=false");
      check(pack_key.size() == 64 && report_string(r, "source_fingerprint") == source_fp.sha256,
            "report cache key is content-addressed over the read-only source fingerprint");
      check(report_string(r, "function_name") == "embed_64" && std::lround(report_number(r, "bucket_tokens")) == 64 &&
                report_string(r, "compute_units") == "cpuAndNeuralEngine" && report_string(r, "profile") == "fp16" &&
                report_string(r, "requested_quant") == "original",
            "report records function=embed_64 bucket=64 compute_units=cpuAndNeuralEngine profile=fp16 requested_quant=original");
      check(report_has_string(r, "integrity_reason", "checksums verified"),
            "report includes post-preparation manifest/artifact checksum verification");
      check(r.find("compute_plan") != nullptr && r.find("timings_ms") != nullptr,
            "report includes compute plan and timings sections");
      const ghostane::CoreMlCachePaths expected = ghostane::coreml_cache_paths(cache_cli, pack_key);
      check(pack_manifest_path == expected.manifest_path && pack_artifact_path == expected.artifact_dir,
            "report manifest/artifact paths match the content-addressed cache entry");
      ghostane::CoreMlCacheManifest manifest;
      std::string manifest_error;
      const bool parsed = read_manifest(pack_manifest_path, &manifest, &manifest_error);
      check(parsed, "prepared cache manifest.json parses" +
                        (parsed ? std::string() : " (" + manifest_error + ")"));
      check(parsed && manifest.cache_key == pack_key && manifest.source.sha256 == source_fp.sha256 &&
                manifest.source.files == source_fp.files && manifest.config.profile == "fp16" &&
                manifest.config.compute_units == "cpuAndNeuralEngine" && manifest.config.bucket_tokens == 64 &&
                manifest.config.function_name == "embed_64" && manifest.config.model_name == "embeddinggemma-2" &&
                !manifest.artifact_files.empty() && !manifest.created_at.empty(),
            "manifest records source hashes, config/profile/bucket/units/OS, artifact inventory and creation time");
      std::string validation_error;
      ghostane::CoreMlCacheConfig validation_config = parsed ? manifest.config : ghostane::CoreMlCacheConfig{};
      const ghostane::CoreMlCacheValidation validation = ghostane::validate_coreml_cache_entry(
          expected, source_fp, validation_config, &validation_error);
      check(validation == ghostane::CoreMlCacheValidation::kHit && has(validation_error, "checksums verified"),
            "prepared entry independently validates as a complete hit (manifest + artifact + generated assets)");
      entry_after_pack = snapshot_tree(expected.entry_dir);
      check(!entry_after_pack.empty() && fs::is_directory(pack_artifact_path),
            "prepared entry contains compiled artifact and manifest " + snapshot_summary(entry_after_pack));
      check(count_staging_dirs(expected.entry_dir) == 0, "no staging directory remains in the prepared entry");
    } else {
      std::printf("----- cold pack stderr -----\n%s\n----------------------------\n", run.err.substr(0, 6000).c_str());
    }
  }

  std::printf("\n[reuse --pack-only: complete pack validates and is reused untouched]\n");
  {
    const std::uint16_t poll_port = reserve_free_port();
    const PackRun run = run_pack_only(
        exe,
        {"--pack-only", "-m", model_dir, "--cache-dir", cache_cli, "--host", "127.0.0.1", "--port",
         std::to_string(poll_port)},
        build_env(home, test_tmp, env_cache_fresh, true), 300000, poll_port);
    check(!run.timed_out && exited_ok(run.status), "reuse --pack-only exits 0 (elapsed " +
                                                   std::to_string(run.elapsed_ms) + " ms)");
    check(!run.ever_connected, "reuse --pack-only never accepts a TCP connection on its --port");
    const auto report = parse_report(run.out, "reuse pack-only");
    if (report.has_value()) {
      const ghostane::json::Value &r = *report;
      check(report_string(r, "status") == "ok" && report_bool(r, "valid") && report_bool(r, "integrity_verified"),
            "reuse report marks the complete pack valid and verified");
      double compile_ms = -1.0;
      if (const auto *timings = r.find("timings_ms");
          timings != nullptr && timings->type == ghostane::json::Value::Type::Object) {
        compile_ms = report_number(*timings, "compile");
      }
      check(report_string(r, "cache_decision") == "hit" && report_string(r, "cache_action") == "load" &&
                std::lround(report_number(r, "compile_calls")) == 0 && compile_ms == 0.0 &&
                report_bool(r, "reused"),
            "reuse reports decision=hit action=load compile_calls=0 compile_ms=0 reused=true");
      check(report_string(r, "cache_key") == pack_key && report_string(r, "manifest_path") == pack_manifest_path,
            "reuse selects the same content-addressed entry and manifest");
      const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths(cache_cli, pack_key);
      check(same_snapshot(entry_after_pack, snapshot_tree(paths.entry_dir)),
            "complete pack reuse does not rewrite manifest or artifact (inode/mtime/size/SHA-256 unchanged)");
    }
  }

  std::printf("\n[warm serving: prepacked complete cache is loaded directly without compilation]\n");
  {
    Service service = start_service(exe, model_dir, cache_cli, home, test_tmp, env_cache_fresh, true);
    RunResult run = wait_ready(service, 240000);
    check(run.ready, "warm service becomes ready (200 ok) after --pack-only (elapsed " +
                        std::to_string(run.ready_ms) + " ms)");
    if (run.ready) {
      const std::string line = cache_line(run.log);
      check(!line.empty() && cache_field(line, "decision") == "hit" && cache_field(line, "action") == "load" &&
                cache_field(line, "compile_calls") == "0" && cache_number(line, "compile_ms") == 0.0,
            "warm serving log records decision=hit action=load compile_calls=0 compile_ms=0");
      check(cache_field(line, "key") == pack_key && cache_field(line, "manifest") == pack_manifest_path &&
                cache_field(line, "artifact") == pack_artifact_path &&
                cache_field(line, "source_fingerprint") == source_fp.sha256,
            "warm serving reuses the exact prepacked key, manifest, artifact and source fingerprint");
      check(!has(run.log, "compileModelAtURL") && !has(run.log, "compilation failed"),
            "warm serving performs no compilation after --pack-only");
      check(run.ready_ms < cold_pack_ms || cold_pack_ms <= 0.0,
            "warm serving startup is faster than cold offline preparation (" + std::to_string(run.ready_ms) +
                " ms < " + std::to_string(cold_pack_ms) + " ms)");
      std::vector<std::vector<double>> vectors;
      verify_vectors(service.port, reference, "pack-only+warm-serving", &vectors);
      const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths(cache_cli, pack_key);
      check(same_snapshot(entry_after_pack, snapshot_tree(paths.entry_dir)),
            "warm serving reads the prepacked entry without rewriting manifest or artifact");
    } else {
      std::printf("----- warm service log -----\n%s\n----------------------------\n", run.log.substr(0, 6000).c_str());
    }
    finish_service(service, run, "warm-serving");
  }

  std::printf("\n[incomplete source package: explicit failure, no valid manifest]\n");
  {
    const std::string fixture = temp_root + "/incomplete-no-table";
    make_dirs(fixture);
    fs::create_symlink(model_dir + "/EmbeddingGemma2Text.mlpackage", fixture + "/EmbeddingGemma2Text.mlpackage");
    fs::create_symlink(model_dir + "/tokenizer.json", fixture + "/tokenizer.json");
    const std::string cache = temp_root + "/cache-incomplete-no-table";
    const PackRun run = run_pack_only(
        exe, {"--pack-only", "-m", fixture, "--cache-dir", cache},
        build_env(home, test_tmp, "", false), 120000, 0);
    check(!run.timed_out && exited_nonzero(run.status) && WIFEXITED(run.status) &&
              WEXITSTATUS(run.status) == 1,
          "incomplete package missing embeddings.bf16 exits 1 explicitly");
    const auto report = parse_report(run.out, "missing embeddings.bf16");
    if (report.has_value()) {
      const ghostane::json::Value &r = *report;
      check(report_string(r, "status") == "error" && r.find("valid") != nullptr && !report_bool(r, "valid") &&
                r.find("pack_complete") != nullptr && !report_bool(r, "pack_complete"),
            "incomplete source report is status=error valid=false pack_complete=false");
      check(report_has_string(r, "error", "embeddings.bf16") &&
                report_has_string(r, "error", "missing or has the wrong size"),
            "error names the missing embeddings.bf16 and reason");
    }
    check(has(run.err, "pack-only failed") && has(run.err, "embeddings.bf16"),
          "stderr diagnostic explains the incomplete source failure");
    check(count_manifests(cache) == 0, "incomplete source leaves no manifest.json marking any pack valid");
  }
  {
    const std::string fixture = temp_root + "/incomplete-no-weight";
    make_dirs(fixture + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights");
    fs::create_symlink(model_dir + "/EmbeddingGemma2Text.mlpackage/Manifest.json",
                       fixture + "/EmbeddingGemma2Text.mlpackage/Manifest.json");
    fs::create_symlink(model_dir + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
                       fixture + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel");
    fs::create_symlink(model_dir + "/embeddings.bf16", fixture + "/embeddings.bf16");
    fs::create_symlink(model_dir + "/tokenizer.json", fixture + "/tokenizer.json");
    const std::string cache = temp_root + "/cache-incomplete-no-weight";
    const PackRun run = run_pack_only(
        exe, {"--pack-only", "-m", fixture, "--cache-dir", cache},
        build_env(home, test_tmp, "", false), 120000, 0);
    check(!run.timed_out && exited_nonzero(run.status) && WIFEXITED(run.status) &&
              WEXITSTATUS(run.status) == 1,
          "incomplete Core ML package missing weight.bin exits 1 explicitly");
    const auto report = parse_report(run.out, "missing weight.bin");
    if (report.has_value()) {
      const ghostane::json::Value &r = *report;
      check(report_string(r, "status") == "error" && !report_bool(r, "valid") && !report_bool(r, "pack_complete"),
            "incomplete Core ML package report marks the pack invalid/incomplete");
      check(report_has_string(r, "error", "weights/weight.bin"),
            "error names the missing Core ML package file");
    }
    check(count_manifests(cache) == 0, "incomplete Core ML package leaves no valid cache manifest");
  }
  {
    const std::string fixture = temp_root + "/incomplete-media";
    make_dirs(fixture);
    fs::create_symlink(model_dir + "/EmbeddingGemma2Text.mlpackage", fixture + "/EmbeddingGemma2Text.mlpackage");
    fs::create_symlink(model_dir + "/embeddings.bf16", fixture + "/embeddings.bf16");
    fs::create_symlink(model_dir + "/tokenizer.json", fixture + "/tokenizer.json");
    if (fs::exists(model_dir + "/EmbeddingGemma2Vision.mlpackage")) {
      fs::create_symlink(model_dir + "/EmbeddingGemma2Vision.mlpackage",
                         fixture + "/EmbeddingGemma2Vision.mlpackage");
      const std::string cache = temp_root + "/cache-incomplete-media";
      const PackRun run = run_pack_only(
          exe, {"--pack-only", "-m", fixture, "--cache-dir", cache},
          build_env(home, test_tmp, "", false), 120000, 0);
      check(!run.timed_out && exited_nonzero(run.status) && WIFEXITED(run.status) &&
                WEXITSTATUS(run.status) == 1,
            "source with an incomplete media pack exits 1 explicitly");
      const auto report = parse_report(run.out, "incomplete media pack");
      if (report.has_value()) {
        check(report_string(*report, "status") == "error" && !report_bool(*report, "valid") &&
                  report_has_string(*report, "error", "incomplete vision resources"),
              "incomplete media report is invalid and names the incomplete vision resources");
      }
      check(count_manifests(cache) == 0, "incomplete media source leaves no valid cache manifest");
    }
  }
  {
    const std::string fixture = temp_root + "/uncompilable-package";
    make_dirs(fixture + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights");
    write_file(fixture + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
               "not a real Core ML program");
    write_file(fixture + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
               "not real weights");
    check(fs::copy_file(model_dir + "/EmbeddingGemma2Text.mlpackage/Manifest.json",
                        fixture + "/EmbeddingGemma2Text.mlpackage/Manifest.json",
                        fs::copy_options::overwrite_existing) &&
              fs::copy_file(model_dir + "/embeddings.bf16", fixture + "/embeddings.bf16",
                            fs::copy_options::overwrite_existing) &&
              fs::copy_file(model_dir + "/tokenizer.json", fixture + "/tokenizer.json",
                            fs::copy_options::overwrite_existing),
          "uncompilable fixture carries valid package manifest and real regular embeddings/tokenizer files");
    const std::string cache = temp_root + "/cache-uncompilable";
    const PackRun run = run_pack_only(
        exe, {"--pack-only", "-m", fixture, "--cache-dir", cache},
        build_env(home, test_tmp, "", false), 180000, 0);
    check(!run.timed_out && exited_nonzero(run.status) && WIFEXITED(run.status) &&
              WEXITSTATUS(run.status) == 1,
          "uncompilable source package exits 1 explicitly");
    const auto report = parse_report(run.out, "uncompilable package");
    if (report.has_value()) {
      check(report_string(*report, "status") == "error" && !report_bool(*report, "valid") &&
                !report_bool(*report, "pack_complete") &&
                report_has_string(*report, "error", "compilation failed"),
            "compile failure report is invalid and names the Core ML compilation failure");
    }
    check(count_manifests(cache) == 0, "failed compilation publishes no manifest.json marking the entry valid");
    check(count_staging_dirs(cache) == 0, "failed compilation discards its staging artifact directory");
  }

  const std::map<std::string, FileState> source_after = snapshot_tree(model_dir);
  check(same_snapshot(source_before, source_after),
        "read-only source directory unchanged after all pack-only and serving runs " +
            snapshot_summary(source_after));

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
