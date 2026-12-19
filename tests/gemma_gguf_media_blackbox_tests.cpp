// Black-box acceptance tests for T54c1 EmbeddingGemma 2 GGUF paired media
// import: real ghost-ane-embed process, CLI + HTTP entry points, read-only GGUF
// text packs paired with companion vision/audio Core ML media packages.
// Covers two-tower positive cases against independently generated official /
// same-source dequantized FP32 references (768d + 128/256/512 MRL), truthful
// modalities/source metadata, missing/wrong/corrupt/conflict diagnostics,
// read-only source preservation, cache key isolation and single-tower cache
// invalidation.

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
#include <cstdint>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "json_dom.h"
#include "wemm_weights.h"

extern char **environ;
namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_failures = 0;
int g_evidence = 0;
ghostane::Json *g_evidence_array = nullptr;

void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

void record(const std::string &id, const std::string &group, const std::string &input,
            const std::string &expected, const std::string &actual, bool verdict) {
  if (g_evidence_array == nullptr) return;
  ghostane::Json item = ghostane::Json::object();
  item.set("id", ghostane::Json(id));
  item.set("group", ghostane::Json(group));
  item.set("input", ghostane::Json(input));
  item.set("expected", ghostane::Json(expected));
  item.set("actual", ghostane::Json(actual));
  item.set("verdict", ghostane::Json(verdict ? "PASS" : "FAIL"));
  g_evidence_array->push(ghostane::Json(std::move(item)));
  ++g_evidence;
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string &path, const std::string &content) {
  std::error_code ec;
  fs::create_directories(fs::path(path).parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

std::string make_temp_dir(const std::string &prefix, const std::string &parent) {
  std::error_code ec;
  fs::create_directories(parent, ec);
  std::string pattern = parent + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return std::string(created);
}

std::string make_temp_path(const std::string &prefix, const std::string &parent) {
  std::error_code ec;
  fs::create_directories(parent, ec);
  std::string pattern = parent + "/" + prefix + "-XXXXXX";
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
  if (fs::is_regular_file(base, ec)) {
    struct stat st {};
    if (::stat(root.c_str(), &st) == 0) {
      FileState state;
      state.inode = static_cast<std::uint64_t>(st.st_ino);
      state.mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
      state.bytes = static_cast<std::uint64_t>(st.st_size);
      try { state.sha256 = ghostane::sha256_file(root); } catch (...) { state.sha256 = "<unreadable>"; }
      snapshot[base.filename().string()] = state;
    }
    return snapshot;
  }
  if (!fs::is_directory(base, ec)) return snapshot;
  for (fs::recursive_directory_iterator it(base, fs::directory_options::none, ec), end; !ec && it != end; it.increment(ec)) {
    const fs::file_status status = it->symlink_status(ec);
    if (ec || !fs::is_regular_file(status)) continue;
    const std::string relative = it->path().lexically_relative(base).generic_string();
    struct stat st {};
    if (::stat(it->path().c_str(), &st) != 0) continue;
    FileState state;
    state.inode = static_cast<std::uint64_t>(st.st_ino);
    state.mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
    state.bytes = static_cast<std::uint64_t>(st.st_size);
    try { state.sha256 = ghostane::sha256_file(it->path().string()); } catch (...) { state.sha256 = "<unreadable>"; }
    snapshot[relative] = state;
  }
  return snapshot;
}

bool snapshots_equal(const std::map<std::string, FileState> &a, const std::map<std::string, FileState> &b) {
  if (a.size() != b.size()) return false;
  for (const auto &entry : a) {
    auto it = b.find(entry.first);
    if (it == b.end() || !(it->second == entry.second)) return false;
  }
  return true;
}

bool tree_has_write_bits(const std::string &root) {
  std::error_code ec;
  const fs::path base(root);
  if (!fs::is_directory(base, ec)) return true;
  for (fs::recursive_directory_iterator it(base, fs::directory_options::none, ec), end; !ec && it != end; it.increment(ec)) {
    struct stat st {};
    if (::stat(it->path().c_str(), &st) != 0) return true;
    if ((st.st_mode & (S_IWUSR | S_IWGRP | S_IWOTH)) != 0) return true;
  }
  return false;
}

std::vector<std::string> build_env(const std::string &home, const std::string &tmpdir) {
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
  return env;
}

struct Child {
  pid_t pid = -1;
  std::string output_path;
  std::string log_text;
};

Child spawn_child(const std::string &exe, const std::vector<std::string> &args, const std::vector<std::string> &env,
                  const std::string &scratch) {
  Child child;
  child.output_path = make_temp_path("t54c1-log", scratch);
  const int out_fd = ::open(child.output_path.c_str(), O_WRONLY | O_TRUNC | O_CREAT, 0600);
  if (out_fd < 0) { std::perror("open"); std::exit(2); }
  std::vector<std::string> storage;
  storage.push_back(exe);
  storage.insert(storage.end(), args.begin(), args.end());
  std::vector<char *> argv;
  for (std::string &v : storage) argv.push_back(v.data());
  argv.push_back(nullptr);
  std::vector<std::string> env_storage = env;
  std::vector<char *> envp;
  for (std::string &v : env_storage) envp.push_back(v.data());
  envp.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDERR_FILENO);
  posix_spawn_file_actions_addclose(&actions, out_fd);
  const int rc = posix_spawn(&child.pid, exe.c_str(), &actions, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  ::close(out_fd);
  if (rc != 0) { std::fprintf(stderr, "cannot spawn %s: %s\n", exe.c_str(), std::strerror(rc)); std::exit(2); }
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
  child.log_text = read_file(child.output_path);
  return status;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }
int exit_code_of(int status) { return WIFEXITED(status) ? WEXITSTATUS(status) : -1; }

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
                        const std::string &body, int timeout_s = 30) {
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

std::vector<double> numbers(const ghostane::Json &value, bool *ok) {
  std::vector<double> out;
  *ok = value.is_array();
  if (!*ok) return out;
  for (const auto &item : value.as_array()) {
    if (!item.is_number() || !std::isfinite(item.as_number())) {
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

std::string log_field(const std::string &line, const std::string &key) {
  const std::string needle = key + "=";
  const std::size_t pos = line.find(needle);
  if (pos == std::string::npos) return "";
  std::size_t start = pos + needle.size();
  if (start < line.size() && line[start] == '"') {
    ++start;
    const std::size_t end = line.find('"', start);
    return end == std::string::npos ? line.substr(start) : line.substr(start, end - start);
  }
  std::size_t end = start;
  while (end < line.size() && line[end] != ' ' && line[end] != '\t' && line[end] != '\n' && line[end] != '"') ++end;
  return line.substr(start, end - start);
}

std::string find_log_line(const std::string &log, const std::string &needle) {
  std::size_t pos = 0;
  while (pos <= log.size()) {
    std::size_t end = log.find('\n', pos);
    if (end == std::string::npos) end = log.size();
    const std::string line = log.substr(pos, end - pos);
    if (line.find(needle) != std::string::npos) return line;
    if (end == log.size()) break;
    pos = end + 1;
  }
  return "";
}

struct MediaCase {
  std::string id;
  std::string modality;
  std::string text;
  bool has_text = false;
  std::string media_file;
  int token_count = 0;
  int soft_tokens = 0;
  std::map<int, std::vector<double>> mrl;
};

bool load_reference(const std::string &path, std::vector<MediaCase> *cases, std::string *error) {
  try {
    const ghostane::Json doc = ghostane::Json::parse(read_file(path));
    const ghostane::Json *list = doc.find("cases");
    if (list == nullptr || !list->is_array()) { *error = "missing cases array"; return false; }
    for (const ghostane::Json &item : list->as_array()) {
      MediaCase c;
      c.id = item.at("id").as_string();
      c.modality = item.at("modality").as_string();
      const ghostane::Json *text = item.find("text");
      if (text != nullptr && text->is_string()) { c.has_text = true; c.text = text->as_string(); }
      if (c.modality == "image") c.media_file = item.at("image_file").as_string();
      else c.media_file = item.at("audio_file").as_string();
      c.token_count = static_cast<int>(item.at("token_count").as_int64());
      c.soft_tokens = static_cast<int>(item.at("soft_tokens").as_int64());
      const ghostane::Json *mrl = item.find("mrl_embeddings");
      if (mrl != nullptr && mrl->is_object()) {
        for (const int dim : {128, 256, 512, 768}) {
          const ghostane::Json *vec = mrl->find(std::to_string(dim));
          if (vec == nullptr) continue;
          bool ok = false;
          std::vector<double> values = numbers(*vec, &ok);
          if (!ok) { *error = "invalid mrl vector for " + c.id; return false; }
          c.mrl[dim] = std::move(values);
        }
      }
      cases->push_back(std::move(c));
    }
    return true;
  } catch (const std::exception &exception) {
    *error = exception.what();
    return false;
  }
}

const MediaCase *find_case(const std::vector<MediaCase> &cases, const std::string &id) {
  for (const MediaCase &c : cases) if (c.id == id) return &c;
  return nullptr;
}

struct Service {
  Child child;
  std::uint16_t port = 0;
  std::string cache_dir;
};

Service start_service(const std::string &exe, const std::string &model, const std::string &cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir, const std::string &scratch,
                      const std::vector<std::string> &extra_args) {
  Service service;
  service.cache_dir = cache_dir;
  service.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model, "--host", "127.0.0.1", "--port", std::to_string(service.port),
                                   "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir), scratch);
  return service;
}

bool wait_ready(Service &service, int timeout_ms, bool *saw_loading_503) {
  if (saw_loading_503) *saw_loading_503 = false;
  int waited = 0;
  bool connected = false;
  while (!connected && waited < timeout_ms) {
    if (try_connect(service.port, 100)) { connected = true; break; }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) {
      service.child.pid = -1;
      return false;
    }
    ::usleep(10 * 1000);
    waited += 10;
  }
  if (!connected) return false;
  while (waited < timeout_ms) {
    const HttpResult health = http_request(service.port, "GET", "/health", "", 3);
    if (health.status == 200 && has(health.body, "ok")) return true;
    if (health.status == 503 && has(health.body, "loading") && saw_loading_503) *saw_loading_503 = true;
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) {
      service.child.pid = -1;
      return false;
    }
    ::usleep(20 * 1000);
    waited += 20;
  }
  return false;
}

struct EmbedReply {
  int status = 0;
  std::string body;
  bool parsed = false;
  std::vector<double> embedding;
  std::string function;
  int bucket_tokens = 0;
  int prompt_tokens = -1;
  int total_tokens = -1;
  bool truncated = true;
  std::string index_signature;
};

EmbedReply request_embedding(std::uint16_t port, const std::string &body, int timeout_s = 300) {
  EmbedReply reply;
  const HttpResult http = http_request(port, "POST", "/v1/embeddings", body, timeout_s);
  reply.status = http.status;
  reply.body = http.body;
  if (http.status != 200) return reply;
  try {
    const ghostane::Json root = ghostane::Json::parse(http.body);
    const ghostane::Json &data = root.at("data").as_array().front();
    bool ok = false;
    reply.embedding = numbers(data.at("embedding"), &ok);
    if (!ok) return reply;
    if (const ghostane::Json *v = root.find("function"); v != nullptr && v->is_string()) reply.function = v->as_string();
    if (const ghostane::Json *v = root.find("bucket_tokens"); v != nullptr && v->is_number()) reply.bucket_tokens = static_cast<int>(v->as_int64());
    if (const ghostane::Json *v = root.find("index_signature"); v != nullptr && v->is_string()) reply.index_signature = v->as_string();
    if (const ghostane::Json *usage = root.find("usage"); usage != nullptr) {
      if (const ghostane::Json *pt = usage->find("prompt_tokens"); pt != nullptr && pt->is_number()) reply.prompt_tokens = static_cast<int>(pt->as_int64());
      if (const ghostane::Json *tt = usage->find("total_tokens"); tt != nullptr && tt->is_number()) reply.total_tokens = static_cast<int>(tt->as_int64());
    }
    if (const ghostane::Json *v = root.find("truncated"); v != nullptr && v->is_bool()) reply.truncated = v->as_bool();
    reply.parsed = true;
  } catch (...) {
    reply.parsed = false;
  }
  return reply;
}

std::string media_request_body(const MediaCase &c, const std::string &media_dir, int dimensions) {
  const std::string media_path = media_dir + "/" + c.media_file;
  std::string input = "{\"" + c.modality + "\":" + ghostane::json::quote(media_path);
  if (c.has_text) input += ",\"text\":" + ghostane::json::quote(c.text);
  input += "}";
  std::string body = "{\"input\":" + input;
  if (dimensions != 768) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  return body;
}

std::string summarize_actual(const EmbedReply &r, std::size_t vec_size, bool finite, double cos, double norm) {
  char buffer[640];
  std::snprintf(buffer, sizeof(buffer),
                "HTTP %d dims=%zu finite=%s norm_err=%.3g cosine=%.9f function=%s bucket_tokens=%d prompt_tokens=%d truncated=%s index_signature=%.12s",
                r.status, vec_size, finite ? "yes" : "no", std::fabs(norm - 1.0), cos, r.function.c_str(),
                r.bucket_tokens, r.prompt_tokens, r.truncated ? "true" : "false", r.index_signature.c_str());
  return buffer;
}

std::string save_log_dir;
std::string scratch_dir;

void save_service_log(const std::string &name, Child &child) {
  child.log_text = read_file(child.output_path);
  if (!save_log_dir.empty()) write_file(save_log_dir + "/" + name, child.log_text);
  ::unlink(child.output_path.c_str());
}

struct PropsInfo {
  bool parsed = false;
  std::vector<std::string> modalities;
  std::map<std::string, bool> tower_available;
  std::map<std::string, bool> tower_loaded;
  std::map<std::string, std::string> tower_state;
  bool has_media_sources = false;
  std::map<std::string, bool> media_available;
  std::map<std::string, std::string> media_source;
  std::map<std::string, std::string> media_package;
  std::map<std::string, std::string> media_function;
  std::map<std::string, std::string> media_detail;
  std::string source_dtype;
  std::string requested_quant;
  std::string profile;
  std::string compute_units;
  std::string index_signature;
  std::string weight_source_sha256;
  std::map<std::string, std::string> weight_files;
};

bool parse_props(const std::string &body, PropsInfo *out, std::string *error) {
  try {
    const ghostane::Json root = ghostane::Json::parse(body);
    if (const ghostane::Json *mod = root.find("modalities"); mod != nullptr && mod->is_array()) {
      for (const ghostane::Json &m : mod->as_array()) out->modalities.push_back(m.as_string());
    }
    if (const ghostane::Json *towers = root.find("modality_towers"); towers != nullptr && towers->is_object()) {
      for (const auto &entry : towers->as_object()) {
        out->tower_available[entry.first] = entry.second.at("available").as_bool();
        out->tower_loaded[entry.first] = entry.second.at("loaded").as_bool();
        out->tower_state[entry.first] = entry.second.at("state").as_string();
      }
    }
    if (const ghostane::Json *media = root.find("media_sources"); media != nullptr && media->is_object()) {
      out->has_media_sources = true;
      for (const auto &entry : media->as_object()) {
        out->media_available[entry.first] = entry.second.at("available").as_bool();
        out->media_source[entry.first] = entry.second.at("source").as_string();
        out->media_package[entry.first] = entry.second.at("package").as_string();
        out->media_function[entry.first] = entry.second.at("function").as_string();
        out->media_detail[entry.first] = entry.second.at("detail").as_string();
      }
    }
    auto optional_string = [&](const char *key, std::string *dst) {
      if (const ghostane::Json *v = root.find(key); v != nullptr && v->is_string()) *dst = v->as_string();
    };
    optional_string("source_dtype", &out->source_dtype);
    optional_string("requested_quant", &out->requested_quant);
    optional_string("profile", &out->profile);
    optional_string("compute_units", &out->compute_units);
    optional_string("index_signature", &out->index_signature);
    optional_string("weight_source_sha256", &out->weight_source_sha256);
    if (const ghostane::Json *files = root.find("weight_source_files"); files != nullptr && files->is_object()) {
      for (const auto &entry : files->as_object()) {
        out->weight_files[entry.first] = entry.second.as_string();
      }
    }
    out->parsed = true;
    return true;
  } catch (const std::exception &exception) {
    *error = exception.what();
    return false;
  }
}

struct PositiveCacheKeys {
  std::string text_key;
  std::string embed512_key;
  std::string vision_key;
  std::string audio_key;
  std::string signature;
  std::string weight_source_sha256;
  std::map<std::string, std::string> weight_files;
};

bool run_positive_suite(const std::string &exe, const std::string &gguf, const std::string &gguf_label,
                        const std::string &expected_dtype, const std::string &media_dir,
                        const std::string &media_subdir, const std::string &cache, const std::string &home,
                        const std::string &tmp, const std::string &images_dir, const std::string &audio_dir,
                        const std::vector<MediaCase> &ref_cases, const std::vector<MediaCase> &official_cases,
                        double threshold, const std::string &log_name, bool expect_text_cold,
                        const PositiveCacheKeys *previous, PositiveCacheKeys *keys_out) {
  std::printf("\n[live service: %s GGUF paired with %s companion media]\n", gguf_label.c_str(), media_subdir.c_str());
  auto start = std::chrono::steady_clock::now();
  Service service = start_service(exe, gguf, cache, home, tmp, scratch_dir,
                                  {"--mmproj", media_dir + "/" + media_subdir});
  bool saw_loading = false;
  const bool ready = wait_ready(service, 900000, &saw_loading);
  const double ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  check(ready, gguf_label + " two-tower service becomes ready");
  std::printf("  timing: %s ready %.1f ms saw_loading_503=%s\n", gguf_label.c_str(), ready_ms, saw_loading ? "yes" : "no");
  record("T54C1-" + gguf_label + "-STARTUP", "performance", "-m " + gguf + " --mmproj " + media_dir + "/" + media_subdir,
         "service becomes ready after /health 503 loading then 200 ok; record ready_ms",
         "ready=" + std::string(ready ? "yes" : "no") + " ready_ms=" + std::to_string(static_cast<long long>(ready_ms)) +
             " saw_loading_503=" + (saw_loading ? "yes" : "no"),
         ready);
  if (!ready) {
    const std::string log = read_file(service.child.output_path);
    std::fprintf(stderr, "service log:\n%.6000s\n", log.c_str());
    stop_child(service.child);
    return false;
  }
  const auto props_http = http_request(service.port, "GET", "/props", "");
  PropsInfo props;
  std::string parse_error;
  const bool props_ok = props_http.status == 200 && parse_props(props_http.body, &props, &parse_error);
  const std::string expected_modalities = "text,image,video,audio";
  std::string modalities_joined;
  for (const std::string &m : props.modalities) { if (!modalities_joined.empty()) modalities_joined += ","; modalities_joined += m; }
  const bool modalities_ok = props_ok && modalities_joined == expected_modalities;
  const bool towers_ok = props_ok && props.tower_available["text"] && props.tower_loaded["text"] &&
                         props.tower_available["vision"] && !props.tower_loaded["vision"] &&
                         props.tower_state["vision"] == "unloaded" && props.tower_available["audio"] &&
                         !props.tower_loaded["audio"] && props.tower_state["audio"] == "unloaded";
  const bool media_sources_ok = props_ok && props.has_media_sources && props.media_available["vision"] &&
                                props.media_source["vision"] == "explicit" &&
                                props.media_function["vision"] == "vision_280" &&
                                props.media_package["vision"] == media_dir + "/" + media_subdir + "/EmbeddingGemma2Vision.mlpackage" &&
                                props.media_available["audio"] && props.media_source["audio"] == "explicit" &&
                                props.media_function["audio"] == "audio_512" &&
                                props.media_package["audio"] == media_dir + "/" + media_subdir + "/EmbeddingGemma2Audio.mlpackage";
  const bool common_fields_ok = props_ok && props.source_dtype == expected_dtype && props.requested_quant == "original" &&
                                props.profile == "fp16" && props.compute_units == "cpuAndNeuralEngine";
  check(modalities_ok, gguf_label + ": /props modalities=[text,image,video,audio] honestly reports both paired towers");
  check(towers_ok, gguf_label + ": text loaded, vision/audio available+unloaded at startup (lazy towers)");
  check(media_sources_ok, gguf_label + ": /props media_sources reports explicit vision/audio packages and functions");
  check(common_fields_ok, gguf_label + ": /props reports source_dtype=" + expected_dtype + " fp16/original/cpuAndNeuralEngine");
  const bool weight_files_ok = props_ok &&
      props.weight_files.count("media/vision/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin") == 1 &&
      props.weight_files.count("media/vision/position_embeddings.f16") == 1 &&
      props.weight_files.count("media/audio/EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/weights/weight.bin") == 1 &&
      props.weight_files.count("EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel") == 1;
  check(weight_files_ok, gguf_label + ": weight_source_files binds text trunk + both media towers into the signature");
  record("T54C1-" + gguf_label + "-PROPS", "metadata", "GET /props; -m " + gguf + " --mmproj " + media_dir + "/" + media_subdir,
         "modalities=[text,image,video,audio]; vision/audio available=true loaded=false; media_sources explicit packages; source_dtype=" + expected_dtype,
         "modalities=[" + modalities_joined + "] source_dtype=" + props.source_dtype + " signature=" + props.index_signature +
             " weight_source_sha256=" + props.weight_source_sha256 + " media_sources=" + (props.has_media_sources ? "present" : "absent"),
         modalities_ok && towers_ok && media_sources_ok && common_fields_ok && weight_files_ok);
  const auto models_http = http_request(service.port, "GET", "/v1/models", "");
  check(models_http.status == 200 && has(models_http.body, "\"modalities\":[\"text\",\"image\",\"video\",\"audio\"]") &&
            has(models_http.body, props.index_signature),
        gguf_label + ": /v1/models exposes the same modalities and IndexSignature as /props");

  const HttpResult text_before = http_request(service.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
  check(text_before.status == 200 && has(text_before.body, "\"prompt_tokens\":4"),
        gguf_label + ": plain text request works on the paired GGUF service");
  record("T54C1-" + gguf_label + "-TEXT", "positive", R"(POST /v1/embeddings {"input":"hello world"})",
         "HTTP 200, 768d finite L2-normalized text vector, prompt_tokens=4",
         "HTTP " + std::to_string(text_before.status) + " body_prefix=" + text_before.body.substr(0, 160),
         text_before.status == 200 && has(text_before.body, "\"prompt_tokens\":4"));

  int requests = 0;
  int case_passes = 0;
  double min_cos = 1.0;
  double min_cos_official = 1.0;
  std::vector<double> latencies_ms;
  std::string worst_case;
  std::string worst_dim;
  for (const MediaCase &c : ref_cases) {
    const std::string case_dir = c.modality == "image" ? images_dir : audio_dir;
    const MediaCase *official_case = find_case(official_cases, c.id);
    for (const int dim : {768, 128, 256, 512}) {
      const auto ref_it = c.mrl.find(dim);
      if (ref_it == c.mrl.end()) continue;
      ++requests;
      const auto req_start = std::chrono::steady_clock::now();
      const EmbedReply reply = request_embedding(service.port, media_request_body(c, case_dir, dim), 600);
      const double latency_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_start).count();
      latencies_ms.push_back(latency_ms);
      bool finite = reply.parsed && reply.embedding.size() == static_cast<std::size_t>(dim);
      for (double v : reply.embedding) finite = finite && std::isfinite(v);
      const double norm = finite ? l2_norm(reply.embedding) : 0.0;
      const double cos = finite ? cosine(reply.embedding, ref_it->second) : -2.0;
      double official_cos = cos;
      if (dim == 768 && official_case != nullptr) {
        const auto off_it = official_case->mrl.find(768);
        if (off_it != official_case->mrl.end()) official_cos = finite ? cosine(reply.embedding, off_it->second) : -2.0;
      }
      const bool layout_ok = reply.status == 200 && reply.parsed && reply.embedding.size() == static_cast<std::size_t>(dim) &&
                             reply.prompt_tokens == c.token_count && reply.total_tokens == c.token_count &&
                             !reply.truncated &&
                             reply.function == (c.token_count <= 64 ? "embed_64" : "embed_512") &&
                             reply.bucket_tokens == (c.token_count <= 64 ? 64 : 512);
      const bool ok = finite && std::fabs(norm - 1.0) <= 1e-5 && cos >= threshold && layout_ok &&
                      (dim != 768 || official_cos >= 0.995);
      if (cos < min_cos) { min_cos = cos; worst_case = c.id; worst_dim = std::to_string(dim); }
      if (dim == 768 && official_cos < min_cos_official) min_cos_official = official_cos;
      case_passes += ok ? 1 : 0;
      const std::string input_desc = "case=" + c.id + " modality=" + c.modality + " media=" + c.media_file +
          " prompt=" + ghostane::json::quote(c.has_text ? c.text : std::string("")) + " dimensions=" + std::to_string(dim);
      const std::string expected_desc = "HTTP 200 finite " + std::to_string(dim) + "d |norm-1|<=1e-5 cosine>=" +
          std::to_string(threshold) + " prompt_tokens=" + std::to_string(c.token_count) +
          " function=" + (c.token_count <= 64 ? std::string("embed_64") : std::string("embed_512")) +
          " bucket_tokens=" + std::to_string(c.token_count <= 64 ? 64 : 512) + " truncated=false";
      const std::string actual_desc = summarize_actual(reply, reply.embedding.size(), finite, cos, norm) +
          " latency_ms=" + std::to_string(static_cast<int>(latency_ms));
      record("T54C1-" + gguf_label + "-" + c.id + "-" + std::to_string(dim),
             dim == 768 ? "accuracy-native" : "accuracy-mrl", input_desc, expected_desc, actual_desc, ok);
      if (!ok) {
        std::printf("  FAIL %s dim=%d cos=%.9f official_cos=%.9f norm=%.9f prompt=%d/%d func=%s body=%.300s\n",
                    c.id.c_str(), dim, cos, official_cos, norm, reply.prompt_tokens, c.token_count, reply.function.c_str(),
                    reply.body.c_str());
      }
    }
  }
  check(case_passes == requests && requests == 52,
        gguf_label + ": all 13 media cases x 4 dimensions pass finite/L2/usage/layout/cosine thresholds (" +
            std::to_string(case_passes) + "/" + std::to_string(requests) + ", min cosine=" + std::to_string(min_cos) + ")");
  std::printf("  accuracy: %s min_cosine=%.9f worst=%s/%s min_official_768_cosine=%.9f\n", gguf_label.c_str(), min_cos,
              worst_case.c_str(), worst_dim.c_str(), min_cos_official);
  if (!latencies_ms.empty()) {
    std::vector<double> sorted_ms = latencies_ms;
    std::sort(sorted_ms.begin(), sorted_ms.end());
    auto pct = [&](double p) {
      const std::size_t idx = std::min(sorted_ms.size() - 1,
                                       static_cast<std::size_t>(p * static_cast<double>(sorted_ms.size() - 1)));
      return sorted_ms[idx];
    };
    const double total_ms = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
    char perf[512];
    std::snprintf(perf, sizeof(perf),
                  "requests=%zu all_http_200=%s min_ms=%.3f p50_ms=%.3f p95_ms=%.3f p99_ms=%.3f effective_throughput=%.3f vectors/s total_ms=%.3f",
                  latencies_ms.size(), case_passes == requests ? "yes" : "no", sorted_ms.front(), pct(0.50), pct(0.95),
                  pct(0.99), static_cast<double>(latencies_ms.size()) / (total_ms / 1000.0), total_ms);
    record("T54C1-" + gguf_label + "-LATENCY", "performance",
           "sequential 52 media HTTP requests (13 cases x 4 dims) after lazy tower + embed_512 load",
           "all HTTP 200; report min/p50/p95/p99 and effective vectors/s (descriptive, same process/warm tiers)",
           perf, case_passes == requests);
  }

  const HttpResult text_after = http_request(service.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
  check(text_after.status == 200 && text_after.body == text_before.body,
        gguf_label + ": text-only embedding unchanged before/after media tower loading");
  const HttpResult health = http_request(service.port, "GET", "/health", "");
  check(health.status == 200 && has(health.body, "ok"), gguf_label + ": service remains healthy after all media requests");

  const int status = stop_child(service.child);
  check(exited_ok(status), gguf_label + ": service shuts down cleanly on SIGTERM");
  save_service_log(log_name, service.child);
  const std::string &log = service.child.log_text;

  const std::string text_cache_line = find_log_line(log, "coreml cache decision=");
  const std::string text_convert_line = find_log_line(log, "gemma gguf conversion decision=");
  const std::string embed512_convert_line = find_log_line(log, "gemma gguf media text bucket conversion ready:");
  const std::string embed512_line = find_log_line(log, "gemma gguf media text bucket: decision=");
  const std::string vision_line = find_log_line(log, "gemma vision tower ready:");
  const std::string audio_line = find_log_line(log, "gemma audio tower ready:");
  PositiveCacheKeys keys;
  keys.text_key = log_field(text_cache_line, "key");
  keys.embed512_key = log_field(embed512_convert_line, "key");
  keys.vision_key = log_field(vision_line, "key");
  keys.audio_key = log_field(audio_line, "key");
  keys.signature = props.index_signature;
  keys.weight_source_sha256 = props.weight_source_sha256;
  keys.weight_files = props.weight_files;
  if (keys_out != nullptr) *keys_out = keys;

  const bool keys_present = !keys.text_key.empty() && !keys.embed512_key.empty() && !keys.vision_key.empty() && !keys.audio_key.empty();
  check(keys_present, gguf_label + ": logs expose content-addressed text/embed_512/vision/audio cache keys");
  check(has(text_cache_line, std::string("profile=fp16")) && has(text_cache_line, "action=compile") &&
            has(text_convert_line, "decision=generated") && has(embed512_convert_line, "decision=generated") &&
            has(embed512_line, "function=embed_512"),
        gguf_label + ": first run for this GGUF source generates GGUF text + embed_512 packages");
  if (previous == nullptr) {
    check(has(vision_line, "cache_decision=miss") && has(vision_line, "compile_calls=1") &&
              has(audio_line, "cache_decision=miss") && has(audio_line, "compile_calls=1"),
          gguf_label + ": cold media cache compiles vision and audio towers once each");
  } else {
    check(has(vision_line, "cache_decision=hit") && has(audio_line, "cache_decision=hit") &&
              has(vision_line, "compile_calls=0") && has(audio_line, "compile_calls=0"),
          gguf_label + ": warm media caches load vision and audio towers without recompiling");
  }
  check(has(log, "gemma vision tower: state=lazy-unloaded available=yes") && has(log, "gemma audio tower: state=lazy-unloaded available=yes") &&
            has(log, "source=explicit"),
        gguf_label + ": startup logs lazy explicit vision/audio towers for GGUF source");
  if (expect_text_cold) {
    check(!keys.text_key.empty() && !keys.embed512_key.empty(), gguf_label + ": cold text/embed512 keys recorded");
  }
  if (previous != nullptr) {
    const bool isolated = keys.text_key != previous->text_key && keys.embed512_key != previous->embed512_key;
    const bool media_reused = keys.vision_key == previous->vision_key && keys.audio_key == previous->audio_key;
    check(isolated, gguf_label + ": different GGUF content/dtype selects distinct text and embed_512 cache keys");
    check(media_reused && has(vision_line, "cache_decision=hit") && has(audio_line, "cache_decision=hit") &&
              has(vision_line, "compile_calls=0") && has(audio_line, "compile_calls=0"),
          gguf_label + ": unchanged media towers reuse their compiled cache entries (cross-dtype key isolation)");
    check(keys.signature != previous->signature && keys.weight_source_sha256 != previous->weight_source_sha256,
          gguf_label + ": GGUF dtype change produces a distinct IndexSignature");
    record("T54C1-" + gguf_label + "-CACHE-ISOLATION", "cache", "second GGUF dtype on same cache root",
           "text/embed_512 keys differ; unchanged vision/audio keys equal and cache_decision=hit compile_calls=0; IndexSignature differs",
           "text_key_diff=" + std::string(isolated ? "yes" : "no") + " vision_key_same=" + (keys.vision_key == previous->vision_key ? "yes" : "no") +
               " audio_key_same=" + (keys.audio_key == previous->audio_key ? "yes" : "no") + " media_hit=" +
               std::string(media_reused && has(vision_line, "compile_calls=0") && has(audio_line, "compile_calls=0") ? "yes" : "no"),
           isolated && media_reused);
  }
  record("T54C1-" + gguf_label + "-KEYS", "cache", "service log cache key fields",
         "text/embed_512/vision/audio keys present; cold run generates text+embed_512 and compiles both media towers",
         "text_key=" + keys.text_key + " embed512_key=" + keys.embed512_key + " vision_key=" + keys.vision_key + " audio_key=" + keys.audio_key,
         keys_present);
  return true;
}

void make_fake_package(const std::string &dir, const std::string &markers, bool valid_manifest, bool with_position) {
  const std::string manifest = valid_manifest ? "{\"fileFormatVersion\":\"1.0.0\",\"rootModelIdentifier\":\"fixture\"}\n" : "not-json\n";
  write_file(dir + "/Manifest.json", manifest);
  write_file(dir + "/Data/com.apple.CoreML/model.mlmodel", "fixture " + markers + "\n");
  write_file(dir + "/Data/com.apple.CoreML/weights/weight.bin", "fixture-weight\n");
  if (with_position) {
    std::ofstream out(dir + "/../position_embeddings.f16", std::ios::binary | std::ios::trunc);
    out.seekp(static_cast<std::streamoff>(3145728 - 1));
    out.put('\0');
  }
}

int run_reject(const std::string &exe, const std::vector<std::string> &args, const std::string &home,
               const std::string &tmp, int expected_exit, const std::vector<std::string> &needles,
               const std::string &id, const std::string &input_desc, const std::string &log_name) {
  Child child = spawn_child(exe, args, build_env(home, tmp), scratch_dir);
  const int status = wait_for_exit(child.pid, 120000);
  child.pid = -1;
  child.log_text = read_file(child.output_path);
  if (!save_log_dir.empty()) write_file(save_log_dir + "/" + log_name, child.log_text);
  ::unlink(child.output_path.c_str());
  const int code = exit_code_of(status);
  bool ok = code == expected_exit;
  for (const std::string &needle : needles) ok = ok && has(child.log_text, needle);
  std::string needles_text;
  for (const std::string &needle : needles) { if (!needles_text.empty()) needles_text += "; "; needles_text += needle; }
  check(ok, id + ": exit " + std::to_string(expected_exit) + " with explicit diagnostic");
  if (!ok) std::printf("  exit=%d log_tail=%.1500s\n", code, child.log_text.c_str());
  record(id, "reject", input_desc, "exit " + std::to_string(expected_exit) + " diagnostic contains: " + needles_text,
         "exit " + std::to_string(code) + " log_tail=" + child.log_text.substr(0, 500), ok);
  return code;
}

bool copy_tree(const std::string &src, const std::string &dst, std::string *error) {
  std::error_code ec;
  fs::remove_all(dst, ec);
  const fs::path source(src);
  const fs::path target(dst);
  fs::create_directories(target, ec);
  if (ec) { if (error) *error = ec.message(); return false; }
  for (fs::recursive_directory_iterator it(source, fs::directory_options::none, ec), end; !ec && it != end; it.increment(ec)) {
    const fs::path relative = it->path().lexically_relative(source);
    const fs::path destination = target / relative;
    if (it->is_directory(ec)) {
      fs::create_directories(destination, ec);
    } else if (it->is_regular_file(ec)) {
      fs::create_directories(destination.parent_path(), ec);
      fs::copy_file(it->path(), destination, fs::copy_options::overwrite_existing, ec);
      if (!ec) ::chmod(destination.c_str(), 0644);
    }
    if (ec) { if (error) *error = ec.message(); return false; }
  }
  if (ec) { if (error) *error = ec.message(); return false; }
  return true;
}

bool flip_first_byte(const std::string &path, std::string *error) {
  ::chmod(path.c_str(), 0644);
  std::fstream inout(path, std::ios::binary | std::ios::in | std::ios::out);
  if (!inout) { if (error) *error = "cannot open " + path; return false; }
  char byte = 0;
  inout.read(&byte, 1);
  if (!inout) { if (error) *error = "cannot read " + path; return false; }
  byte ^= 0x01;
  inout.seekp(0);
  inout.write(&byte, 1);
  if (!inout) { if (error) *error = "cannot write " + path; return false; }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 10) {
    std::fprintf(stderr,
                 "usage: %s <ghost-ane-embed> <BF16.gguf> <Q8_0.gguf> <media-dir> <vision-ref-dir> <audio-ref-dir> "
                 "<t54c1-ref-dir> <images-dir> <audio-dir>\n",
                 argv[0]);
    return 2;
  }
  const std::string exe = argv[1];
  const std::string bf16 = argv[2];
  const std::string q8 = argv[3];
  const std::string media_dir = argv[4];
  const std::string vision_ref_dir = argv[5];
  const std::string audio_ref_dir = argv[6];
  const std::string t54c1_ref_dir = argv[7];
  const std::string images_dir = argv[8];
  const std::string audio_dir = argv[9];
  if (::access(exe.c_str(), X_OK) != 0 || ::access(bf16.c_str(), R_OK) != 0 || ::access(q8.c_str(), R_OK) != 0) {
    std::printf("SKIP  missing executable or read-only GGUF sources\n");
    return 77;
  }
  const char *save_env = std::getenv("GHOSTANE_TEST_EVIDENCE_JSON");
  save_log_dir = std::getenv("GHOSTANE_TEST_LOG_DIR") ? std::getenv("GHOSTANE_TEST_LOG_DIR") : "";
  const std::string home = std::getenv("GHOSTANE_TEST_HOME") ? std::getenv("GHOSTANE_TEST_HOME") : "/tmp/ghostane-t54c1-home";
  const std::string tmp = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp/ghostane-t54c1-tmp";
  const std::string cache_base = std::getenv("GHOSTANE_TEST_CACHE_DIR") ? std::getenv("GHOSTANE_TEST_CACHE_DIR")
                                                                         : tmp + "/ghostane-t54c1-cache";
  const std::string work_base = std::getenv("GHOSTANE_TEST_WORK_DIR") ? std::getenv("GHOSTANE_TEST_WORK_DIR")
                                                                       : tmp + "/ghostane-t54c1-work";
  std::error_code ec;
  fs::create_directories(home, ec);
  fs::create_directories(tmp, ec);
  fs::create_directories(cache_base, ec);
  fs::create_directories(work_base, ec);
  if (!save_log_dir.empty()) fs::create_directories(save_log_dir, ec);
  const std::string scratch = make_temp_dir("t54c1-scratch", tmp);
  scratch_dir = scratch;
  const std::string cache = cache_base + "/t54c1-evidence-cache";
  fs::remove_all(cache, ec);
  fs::create_directories(cache, ec);

  ghostane::Json evidence_root = ghostane::Json::object();
  ghostane::Json evidence_array = ghostane::Json::array();
  g_evidence_array = &evidence_array;

  std::vector<MediaCase> official_cases;
  std::vector<MediaCase> q8_cases;
  std::string ref_error;
  const bool refs_ok = load_reference(t54c1_ref_dir + "/official_media_cases.json", &official_cases, &ref_error) &&
                       load_reference(t54c1_ref_dir + "/gguf_media_cases_q8_0.json", &q8_cases, &ref_error);
  check(refs_ok && official_cases.size() == 13 && q8_cases.size() == 13,
        "independent official + same-source Q8_0 dequant FP32 media references load (13 cases each): " + ref_error);
  if (!refs_ok) return 1;

  const auto media_before = snapshot_tree(media_dir);
  const auto bf16_before = snapshot_tree(bf16);
  const auto q8_before = snapshot_tree(q8);
  check(!media_before.empty() && !tree_has_write_bits(media_dir),
        "external companion media source tree is populated and read-only (no write permission bits)");
  record("T54C1-SOURCE-READONLY", "source", "chmod a-w companion media tree " + media_dir,
         "all regular files/dirs carry no write permission bits", "files=" + std::to_string(media_before.size()) +
         " write_bits=" + std::string(tree_has_write_bits(media_dir) ? "present" : "none"), !tree_has_write_bits(media_dir));

  // 1. BF16 high-precision GGUF + both companion towers (cold cache).
  PositiveCacheKeys bf16_keys;
  run_positive_suite(exe, bf16, "BF16", "bf16-gguf", media_dir, "both", cache, home, tmp, images_dir, audio_dir,
                     official_cases, official_cases, 0.999, "t54c1-bf16-both.service.log", true, nullptr, &bf16_keys);

  // 2. Q8_0 quantized GGUF + same companion towers (same cache root): distinct text keys, shared media caches.
  PositiveCacheKeys q8_keys;
  run_positive_suite(exe, q8, "Q8_0", "q8_0-gguf", media_dir, "both", cache, home, tmp, images_dir, audio_dir,
                     q8_cases, official_cases, 0.995, "t54c1-q8_0-both.service.log", true, &bf16_keys, &q8_keys);

  // Shared media caches are now warm from the positive suites.
  const std::string first_image = images_dir + "/vision_gradient_96x96.png";
  const std::string first_audio = audio_dir + "/tone440_0.8s.wav";

  // 3. Missing towers: bare GGUF text pack -> text only, honest 501 + recovery.
  {
    std::printf("\n[live service: bare GGUF text pack (missing companion media)]\n");
    Service svc = start_service(exe, bf16, cache, home, tmp, scratch, {});
    bool saw_loading = false;
    const bool ready = wait_ready(svc, 900000, &saw_loading);
    check(ready, "bare GGUF text pack service becomes ready (warm text cache)");
    if (ready) {
      const HttpResult props_http = http_request(svc.port, "GET", "/props", "");
      PropsInfo props;
      std::string err;
      const bool parsed = props_http.status == 200 && parse_props(props_http.body, &props, &err);
      std::string modalities;
      for (const std::string &m : props.modalities) { if (!modalities.empty()) modalities += ","; modalities += m; }
      const bool props_ok = parsed && modalities == "text" && !props.has_media_sources &&
                            !props.tower_available["vision"] && !props.tower_available["audio"] &&
                            props.tower_state["vision"] == "unavailable" && props.tower_state["audio"] == "unavailable" &&
                            props.tower_loaded["vision"] == false && props.tower_loaded["audio"] == false;
      check(props_ok, "bare GGUF /props reports modalities=[text] and unavailable vision/audio (no false media)");
      const HttpResult image = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":{\"image\":" + ghostane::json::quote(first_image) + "}}", 60);
      const HttpResult audio = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":{\"audio\":" + ghostane::json::quote(first_audio) + "}}", 60);
      check(image.status == 501 && has(image.body, "image input is not available") && has(image.body, "vision resources"),
            "bare GGUF image request returns explicit HTTP 501 vision-unavailable diagnostic");
      check(audio.status == 501 && has(audio.body, "audio input is not available") && has(audio.body, "no audio resources"),
            "bare GGUF audio request returns explicit HTTP 501 audio-unavailable diagnostic");
      const HttpResult text = http_request(svc.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
      check(text.status == 200 && has(text.body, "\"prompt_tokens\":4"), "bare GGUF text request recovers HTTP 200 after media rejections");
      stop_child(svc.child);
      save_service_log("t54c1-bf16-textonly.service.log", svc.child);
      const std::string &log = svc.child.log_text;
      check(has(log, "gemma vision tower: state=unavailable available=no") && has(log, "gemma audio tower: state=unavailable available=no") &&
                !has(log, "gemma vision tower ready:") && !has(log, "gemma audio tower ready:") && !has(log, "gemma gguf media text bucket"),
            "bare GGUF startup logs honest unavailable towers and never generates multimodal text bucket");
      check(has(log, "coreml cache decision=hit") && has(log, "compile_calls=0"),
            "bare GGUF warm text trunk reuses the BF16 text cache (decision=hit compile_calls=0)");
      record("T54C1-MISSING-TOWERS", "missing", "-m " + bf16 + " (no --mmproj, no sibling media packages)",
             "modalities=[text]; vision/audio unavailable; image+audio HTTP 501; text 200 recovery; no lazy media load",
             "modalities=[" + modalities + "] image_http=" + std::to_string(image.status) + " audio_http=" + std::to_string(audio.status) +
                 " text_http=" + std::to_string(text.status),
             props_ok && image.status == 501 && audio.status == 501 && text.status == 200);
    } else {
      stop_child(svc.child);
    }
  }

  // 4. Single-tower vision-only --mmproj.
  {
    std::printf("\n[live service: vision-only companion --mmproj]\n");
    Service svc = start_service(exe, bf16, cache, home, tmp, scratch, {"--mmproj", media_dir + "/vision"});
    const bool ready = wait_ready(svc, 900000, nullptr);
    check(ready, "GGUF + vision-only --mmproj service becomes ready");
    if (ready) {
      const HttpResult props_http = http_request(svc.port, "GET", "/props", "");
      PropsInfo props;
      std::string err;
      const bool parsed = props_http.status == 200 && parse_props(props_http.body, &props, &err);
      std::string modalities;
      for (const std::string &m : props.modalities) { if (!modalities.empty()) modalities += ","; modalities += m; }
      const bool props_ok = parsed && modalities == "text,image,video" && props.tower_available["vision"] &&
                            !props.tower_available["audio"] && props.tower_state["audio"] == "unavailable" &&
                            props.has_media_sources && props.media_available["vision"] && props.media_source["vision"] == "explicit" &&
                            !props.media_available["audio"] && props.media_source["audio"] == "unavailable" &&
                            !props.media_detail["audio"].empty();
      const MediaCase *image_case = find_case(official_cases, "image-text-png-circle");
      const EmbedReply image = request_embedding(svc.port, media_request_body(*image_case, images_dir, 768), 300);
      bool finite = image.parsed && image.embedding.size() == 768;
      for (double v : image.embedding) finite = finite && std::isfinite(v);
      const double image_cos = finite ? cosine(image.embedding, image_case->mrl.at(768)) : -2.0;
      const HttpResult audio = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":{\"audio\":" + ghostane::json::quote(first_audio) + "}}", 60);
      check(props_ok, "vision-only --mmproj reports modalities=[text,image,video], audio unavailable in towers/media_sources");
      check(image.status == 200 && finite && image_cos >= 0.999, "vision-only GGUF image+text request HTTP 200 cosine>=0.999");
      check(audio.status == 501 && has(audio.body, "audio input is not available"),
            "vision-only GGUF audio request returns HTTP 501 without loading audio");
      stop_child(svc.child);
      save_service_log("t54c1-bf16-visiononly.service.log", svc.child);
      record("T54C1-VISION-ONLY", "missing", "-m " + bf16 + " --mmproj " + media_dir + "/vision",
             "modalities=[text,image,video]; audio unavailable; image 200 cosine>=0.999; audio 501",
             "modalities=[" + modalities + "] image_http=" + std::to_string(image.status) + " image_cosine=" + std::to_string(image_cos) +
                 " audio_http=" + std::to_string(audio.status),
             props_ok && image.status == 200 && image_cos >= 0.999 && audio.status == 501);
    } else { stop_child(svc.child); }
  }

  // 5. Single-tower audio-only --mmproj.
  {
    std::printf("\n[live service: audio-only companion --mmproj]\n");
    Service svc = start_service(exe, bf16, cache, home, tmp, scratch, {"--mmproj", media_dir + "/audio"});
    const bool ready = wait_ready(svc, 900000, nullptr);
    check(ready, "GGUF + audio-only --mmproj service becomes ready");
    if (ready) {
      const HttpResult props_http = http_request(svc.port, "GET", "/props", "");
      PropsInfo props;
      std::string err;
      const bool parsed = props_http.status == 200 && parse_props(props_http.body, &props, &err);
      std::string modalities;
      for (const std::string &m : props.modalities) { if (!modalities.empty()) modalities += ","; modalities += m; }
      const bool props_ok = parsed && modalities == "text,audio" && props.tower_available["audio"] &&
                            !props.tower_available["vision"] && props.tower_state["vision"] == "unavailable" &&
                            props.has_media_sources && props.media_available["audio"] && props.media_source["audio"] == "explicit" &&
                            !props.media_available["vision"] && props.media_source["vision"] == "unavailable";
      const MediaCase *audio_case = find_case(official_cases, "audio-tone1k-text");
      const EmbedReply audio = request_embedding(svc.port, media_request_body(*audio_case, audio_dir, 768), 300);
      bool finite = audio.parsed && audio.embedding.size() == 768;
      for (double v : audio.embedding) finite = finite && std::isfinite(v);
      const double audio_cos = finite ? cosine(audio.embedding, audio_case->mrl.at(768)) : -2.0;
      const HttpResult image = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":{\"image\":" + ghostane::json::quote(first_image) + "}}", 60);
      check(props_ok, "audio-only --mmproj reports modalities=[text,audio], vision unavailable in towers/media_sources");
      check(audio.status == 200 && finite && audio_cos >= 0.999, "audio-only GGUF audio+text request HTTP 200 cosine>=0.999");
      check(image.status == 501 && has(image.body, "image input is not available"),
            "audio-only GGUF image request returns HTTP 501 without loading vision");
      stop_child(svc.child);
      save_service_log("t54c1-bf16-audioonly.service.log", svc.child);
      record("T54C1-AUDIO-ONLY", "missing", "-m " + bf16 + " --mmproj " + media_dir + "/audio",
             "modalities=[text,audio]; vision unavailable; audio 200 cosine>=0.999; image 501",
             "modalities=[" + modalities + "] audio_http=" + std::to_string(audio.status) + " audio_cosine=" + std::to_string(audio_cos) +
                 " image_http=" + std::to_string(image.status),
             props_ok && audio.status == 200 && audio_cos >= 0.999 && image.status == 501);
    } else { stop_child(svc.child); }
  }

  // 6. Mismatch / corruption / conflict diagnostics (CLI, rejected before
  //    preparing or loading any Core ML model).
  {
    std::printf("\n[CLI mismatch, corruption and conflict diagnostics]\n");
    const std::string fixtures = work_base + "/reject-fixtures";
    fs::remove_all(fixtures, ec);
    make_fake_package(fixtures + "/swapped-vision/EmbeddingGemma2Vision.mlpackage", "audio_512 audio_tokens", true, true);
    make_fake_package(fixtures + "/swapped-audio/EmbeddingGemma2Audio.mlpackage", "vision_140 vision_280", true, false);
    make_fake_package(fixtures + "/corrupt-manifest/EmbeddingGemma2Vision.mlpackage", "vision_140 vision_280", false, true);
    make_fake_package(fixtures + "/missing-position/EmbeddingGemma2Vision.mlpackage", "vision_140 vision_280", true, false);
    run_reject(exe, {"-m", bf16, "--mmproj", work_base + "/no-such-media"}, home, tmp, 1,
               {"--mmproj path", "does not exist"}, "T54C1-REJECT-MISSING-PATH",
               "-m " + bf16 + " --mmproj <nonexistent>", "t54c1-reject-missing-path.log");
    run_reject(exe, {"-m", bf16, "--mmproj", fixtures + "/swapped-vision"}, home, tmp, 1,
               {"vision_140", "wrong or corrupted companion media package"}, "T54C1-REJECT-SWAPPED-VISION",
               "-m " + bf16 + " --mmproj <audio package named as vision>", "t54c1-reject-swapped-vision.log");
    run_reject(exe, {"-m", bf16, "--mmproj", fixtures + "/swapped-audio"}, home, tmp, 1,
               {"audio_512", "wrong or corrupted companion media package"}, "T54C1-REJECT-SWAPPED-AUDIO",
               "-m " + bf16 + " --mmproj <vision package named as audio>", "t54c1-reject-swapped-audio.log");
    run_reject(exe, {"-m", bf16, "--mmproj", fixtures + "/corrupt-manifest"}, home, tmp, 1,
               {"invalid Manifest.json"}, "T54C1-REJECT-CORRUPT-MANIFEST",
               "-m " + bf16 + " --mmproj <corrupt Manifest.json>", "t54c1-reject-corrupt-manifest.log");
    run_reject(exe, {"-m", bf16, "--mmproj", fixtures + "/missing-position"}, home, tmp, 1,
               {"position_embeddings.f16"}, "T54C1-REJECT-MISSING-POSITION",
               "-m " + bf16 + " --mmproj <vision package missing position table>", "t54c1-reject-missing-position.log");
    run_reject(exe, {"-m", bf16, "--mmproj", media_dir + "/both", "--ane-quant", "w8a16"}, home, tmp, 1,
               {"--ane-quant w8a16", "not supported for GGUF source"}, "T54C1-REJECT-QUANT-CONFLICT",
               "-m " + bf16 + " --mmproj " + media_dir + "/both --ane-quant w8a16", "t54c1-reject-quant-conflict.log");
    run_reject(exe, {"-m", bf16, "--self-check", "--mmproj", media_dir + "/both"}, home, tmp, 2,
               {"serving mode"}, "T54C1-REJECT-SELFCHECK-MMPROJ",
               "-m " + bf16 + " --self-check --mmproj " + media_dir + "/both", "t54c1-reject-selfcheck-mmproj.log");
  }

  // 7. Auto-discovered mismatched companion package beside a GGUF file: not
  //    advertised as available, explicit reason in logs, text remains usable.
  {
    std::printf("\n[live service: auto-discovered wrong vision package beside GGUF]\n");
    const std::string autodir = work_base + "/auto-bad";
    fs::remove_all(autodir, ec);
    fs::create_directories(autodir, ec);
    fs::create_symlink(bf16, autodir + "/embeddinggemma-2-BF16.gguf", ec);
    make_fake_package(autodir + "/EmbeddingGemma2Vision.mlpackage", "audio_512", true, true);
    Service svc = start_service(exe, autodir + "/embeddinggemma-2-BF16.gguf", cache, home, tmp, scratch, {});
    const bool ready = wait_ready(svc, 900000, nullptr);
    check(ready, "GGUF with auto-discovered mismatched vision package still starts text-only");
    if (ready) {
      const HttpResult props_http = http_request(svc.port, "GET", "/props", "");
      PropsInfo props;
      std::string err;
      const bool parsed = props_http.status == 200 && parse_props(props_http.body, &props, &err);
      check(parsed && props.modalities.size() == 1 && props.modalities[0] == "text" && !props.has_media_sources &&
                !props.tower_available["vision"] && !props.tower_available["audio"],
            "auto-discovered wrong vision package is not advertised (modalities=[text], towers unavailable)");
      const HttpResult image = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":{\"image\":" + ghostane::json::quote(first_image) + "}}", 60);
      const HttpResult text = http_request(svc.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
      check(image.status == 501 && text.status == 200, "wrong auto vision package returns 501 for images while text stays 200");
      stop_child(svc.child);
      save_service_log("t54c1-autobad.service.log", svc.child);
      const std::string &log = svc.child.log_text;
      check(has(log, "state=unavailable") && has(log, "vision_140") && has(log, "wrong or corrupted companion media package"),
            "auto-discovered wrong vision package diagnostic names missing vision_140/vision_280 markers");
      record("T54C1-AUTO-MISMATCH", "reject", "GGUF symlink + sibling EmbeddingGemma2Vision.mlpackage carrying audio_512 marker",
             "text-only startup; modalities=[text]; vision unavailable with wrong-package diagnostic; image 501; text 200",
             "modalities=[" + std::string(parsed && !props.modalities.empty() ? props.modalities[0] : "") + "] image_http=" +
                 std::to_string(image.status) + " text_http=" + std::to_string(text.status),
             parsed && props.modalities.size() == 1 && image.status == 501 && text.status == 200 && has(log, "vision_140"));
    } else { stop_child(svc.child); }
  }

  // 8. Single-tower change invalidates that tower's cache key and the
  //    IndexSignature while the unchanged tower stays a cache hit.
  {
    std::printf("\n[single-tower change cache invalidation and signature isolation]\n");
    const std::string vision_variant = work_base + "/media-vision-changed";
    std::string copy_error;
    const bool vision_copied = copy_tree(media_dir + "/both", vision_variant, &copy_error);
    const bool vision_flipped = vision_copied && flip_first_byte(vision_variant + "/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin", &copy_error);
    check(vision_copied && vision_flipped, "vision-only changed media variant cloned from read-only source: " + copy_error);
    if (vision_copied && vision_flipped) {
      Service svc = start_service(exe, bf16, cache, home, tmp, scratch, {"--mmproj", vision_variant});
      const bool ready = wait_ready(svc, 900000, nullptr);
      check(ready, "vision-changed variant service becomes ready");
      if (ready) {
        const HttpResult props_http = http_request(svc.port, "GET", "/props", "");
        PropsInfo props;
        std::string err;
        const bool parsed = props_http.status == 200 && parse_props(props_http.body, &props, &err);
        const MediaCase *image_case = find_case(official_cases, "image-png-gradient-only");
        const MediaCase *audio_case = find_case(official_cases, "audio-tone440-only");
        const EmbedReply image = request_embedding(svc.port, media_request_body(*image_case, images_dir, 768), 600);
        const EmbedReply audio = request_embedding(svc.port, media_request_body(*audio_case, audio_dir, 768), 600);
        const HttpResult text = http_request(svc.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
        check(image.status == 200 && audio.status == 200 && text.status == 200,
              "vision-changed variant still serves image, audio and text HTTP 200");
        stop_child(svc.child);
        save_service_log("t54c1-vision-changed.service.log", svc.child);
        const std::string &log = svc.child.log_text;
        const std::string vision_line = find_log_line(log, "gemma vision tower ready:");
        const std::string audio_line = find_log_line(log, "gemma audio tower ready:");
        const std::string vision_key = log_field(vision_line, "key");
        const std::string audio_key = log_field(audio_line, "key");
        const std::string vision_weight_label = "media/vision/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin";
        const std::string audio_weight_label = "media/audio/EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/weights/weight.bin";
        const bool sig_changed = parsed && props.index_signature != bf16_keys.signature && props.weight_source_sha256 != bf16_keys.weight_source_sha256;
        const bool vision_binding_changed = parsed && props.weight_files[vision_weight_label] != bf16_keys.weight_files.at(vision_weight_label);
        const bool audio_binding_same = parsed && props.weight_files[audio_weight_label] == bf16_keys.weight_files.at(audio_weight_label);
        const bool vision_miss = !vision_key.empty() && vision_key != bf16_keys.vision_key && has(vision_line, "cache_decision=miss") && has(vision_line, "compile_calls=1");
        const bool audio_hit = !audio_key.empty() && audio_key == bf16_keys.audio_key && has(audio_line, "cache_decision=hit") && has(audio_line, "compile_calls=0");
        check(sig_changed && vision_binding_changed && audio_binding_same,
              "vision-only tower change changes IndexSignature and vision source digest; audio digest unchanged");
        check(vision_miss, "vision-only tower change invalidates vision compiled cache key (miss/compile)");
        check(audio_hit, "unchanged audio tower keeps its compiled cache key (hit/compile_calls=0)");
        record("T54C1-SINGLE-TOWER-VISION", "invalidation", "clone media/both; flip low bit in vision weight.bin; same cache root",
               "IndexSignature differs; vision weight digest/key differ and cache_decision=miss compile_calls=1; audio digest/key equal and cache_decision=hit compile_calls=0",
               "signature=" + (parsed ? props.index_signature : std::string("")) + " vision_key_changed=" + std::string(vision_key != bf16_keys.vision_key ? "yes" : "no") +
                   " audio_key_same=" + std::string(audio_key == bf16_keys.audio_key ? "yes" : "no") + " vision_line=" + vision_line.substr(0, 220) +
                   " audio_line=" + audio_line.substr(0, 220),
               sig_changed && vision_binding_changed && audio_binding_same && vision_miss && audio_hit);
      } else { stop_child(svc.child); }
      fs::remove_all(vision_variant, ec);
    }

    const std::string audio_variant = work_base + "/media-audio-changed";
    const bool audio_copied = copy_tree(media_dir + "/both", audio_variant, &copy_error);
    const bool audio_flipped = audio_copied && flip_first_byte(audio_variant + "/EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/weights/weight.bin", &copy_error);
    check(audio_copied && audio_flipped, "audio-only changed media variant cloned from read-only source: " + copy_error);
    if (audio_copied && audio_flipped) {
      Service svc = start_service(exe, bf16, cache, home, tmp, scratch, {"--mmproj", audio_variant});
      const bool ready = wait_ready(svc, 900000, nullptr);
      check(ready, "audio-changed variant service becomes ready");
      if (ready) {
        const HttpResult props_http = http_request(svc.port, "GET", "/props", "");
        PropsInfo props;
        std::string err;
        const bool parsed = props_http.status == 200 && parse_props(props_http.body, &props, &err);
        const MediaCase *image_case = find_case(official_cases, "image-png-gradient-only");
        const MediaCase *audio_case = find_case(official_cases, "audio-tone440-only");
        const EmbedReply image = request_embedding(svc.port, media_request_body(*image_case, images_dir, 768), 600);
        const EmbedReply audio = request_embedding(svc.port, media_request_body(*audio_case, audio_dir, 768), 600);
        const HttpResult text = http_request(svc.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
        check(image.status == 200 && audio.status == 200 && text.status == 200,
              "audio-changed variant still serves image, audio and text HTTP 200");
        stop_child(svc.child);
        save_service_log("t54c1-audio-changed.service.log", svc.child);
        const std::string &log = svc.child.log_text;
        const std::string vision_line = find_log_line(log, "gemma vision tower ready:");
        const std::string audio_line = find_log_line(log, "gemma audio tower ready:");
        const std::string vision_key = log_field(vision_line, "key");
        const std::string audio_key = log_field(audio_line, "key");
        const std::string vision_weight_label = "media/vision/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin";
        const std::string audio_weight_label = "media/audio/EmbeddingGemma2Audio.mlpackage/Data/com.apple.CoreML/weights/weight.bin";
        const bool sig_changed = parsed && props.index_signature != bf16_keys.signature && props.index_signature != q8_keys.signature &&
                                 props.weight_source_sha256 != bf16_keys.weight_source_sha256;
        const bool audio_binding_changed = parsed && props.weight_files[audio_weight_label] != bf16_keys.weight_files.at(audio_weight_label);
        const bool vision_binding_same = parsed && props.weight_files[vision_weight_label] == bf16_keys.weight_files.at(vision_weight_label);
        const bool audio_miss = !audio_key.empty() && audio_key != bf16_keys.audio_key && has(audio_line, "cache_decision=miss") && has(audio_line, "compile_calls=1");
        const bool vision_hit = !vision_key.empty() && vision_key == bf16_keys.vision_key && has(vision_line, "cache_decision=hit") && has(vision_line, "compile_calls=0");
        check(sig_changed && audio_binding_changed && vision_binding_same,
              "audio-only tower change changes IndexSignature and audio source digest; vision digest unchanged");
        check(audio_miss, "audio-only tower change invalidates audio compiled cache key (miss/compile)");
        check(vision_hit, "unchanged vision tower keeps its compiled cache key (hit/compile_calls=0)");
        record("T54C1-SINGLE-TOWER-AUDIO", "invalidation", "clone media/both; flip low bit in audio weight.bin; same cache root",
               "IndexSignature differs; audio weight digest/key differ and cache_decision=miss compile_calls=1; vision digest/key equal and cache_decision=hit compile_calls=0",
               "signature=" + (parsed ? props.index_signature : std::string("")) + " audio_key_changed=" + std::string(audio_key != bf16_keys.audio_key ? "yes" : "no") +
                   " vision_key_same=" + std::string(vision_key == bf16_keys.vision_key ? "yes" : "no") + " audio_line=" + audio_line.substr(0, 220) +
                   " vision_line=" + vision_line.substr(0, 220),
               sig_changed && audio_binding_changed && vision_binding_same && audio_miss && vision_hit);
      } else { stop_child(svc.child); }
      fs::remove_all(audio_variant, ec);
    }
  }

  // 9. Read-only sources unchanged across all runs.
  {
    std::printf("\n[read-only source preservation]\n");
    const auto media_after = snapshot_tree(media_dir);
    const auto bf16_after = snapshot_tree(bf16);
    const auto q8_after = snapshot_tree(q8);
    const bool media_same = snapshots_equal(media_before, media_after);
    const bool bf16_same = snapshots_equal(bf16_before, bf16_after);
    const bool q8_same = snapshots_equal(q8_before, q8_after);
    check(media_same, "companion media source tree inode/mtime/size/SHA-256 unchanged by all test runs");
    check(bf16_same && q8_same, "GGUF text sources (BF16/Q8_0) inode/mtime/size/SHA-256 unchanged by all test runs");
    record("T54C1-READONLY-UNCHANGED", "source", "snapshot before/after all positive, missing, reject and invalidation runs",
           "media tree + BF16/Q8_0 GGUF files keep identical inode/mtime/size/SHA-256",
           "media_same=" + std::string(media_same ? "yes" : "no") + " bf16_same=" + std::string(bf16_same ? "yes" : "no") +
               " q8_same=" + std::string(q8_same ? "yes" : "no"),
           media_same && bf16_same && q8_same);
  }

  evidence_root.set("format", ghostane::Json("ghostane-embed-t54c1-evidence/1"));
  evidence_root.set("checks_total", ghostane::Json(g_checks));
  evidence_root.set("checks_failed", ghostane::Json(g_failures));
  evidence_root.set("verdict", ghostane::Json(g_failures == 0 ? "PASS" : "FAIL"));
  evidence_root.set("evidence_items", ghostane::Json(g_evidence));
  {
    ghostane::Json environment = ghostane::Json::object();
    environment.set("bf16_gguf", ghostane::Json(bf16));
    environment.set("bf16_gguf_sha256", ghostane::Json(ghostane::sha256_file(bf16)));
    environment.set("q8_0_gguf", ghostane::Json(q8));
    environment.set("q8_0_gguf_sha256", ghostane::Json(ghostane::sha256_file(q8)));
    environment.set("media_dir", ghostane::Json(media_dir));
    environment.set("cache_root", ghostane::Json(cache));
    environment.set("home", ghostane::Json(home));
    environment.set("tmpdir", ghostane::Json(tmp));
    environment.set("official_media_reference_sha256",
                    ghostane::Json(ghostane::sha256_file(t54c1_ref_dir + "/official_media_cases.json")));
    environment.set("q8_0_dequant_reference_sha256",
                    ghostane::Json(ghostane::sha256_file(t54c1_ref_dir + "/gguf_media_cases_q8_0.json")));
    environment.set("vision_cases_sha256",
                    ghostane::Json(ghostane::sha256_file(vision_ref_dir + "/vision_cases.json")));
    environment.set("audio_cases_sha256",
                    ghostane::Json(ghostane::sha256_file(audio_ref_dir + "/audio_cases.json")));
    evidence_root.set("environment", std::move(environment));
  }
  evidence_root.set("evidence", std::move(evidence_array));
  if (save_env && *save_env) write_file(save_env, evidence_root.dump(2) + "\n");
  std::error_code cleanup_ec;
  fs::remove_all(scratch, cleanup_ec);
  fs::remove_all(work_base + "/reject-fixtures", cleanup_ec);
  fs::remove_all(work_base + "/auto-bad", cleanup_ec);
  fs::remove_all(work_base + "/media-vision-changed", cleanup_ec);
  fs::remove_all(work_base + "/media-audio-changed", cleanup_ec);
  std::printf("\n%d checks, %d failures, %d evidence items\n", g_checks, g_failures, g_evidence);
  return g_failures == 0 ? 0 : 1;
}
