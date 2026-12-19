// T25d black-box acceptance for WeMM task-aware batch retrieval.
//
// Starts the real ghost-ane-embed process through its public CLI and drives
// POST /v1/embeddings. First the untouched official model directory exercises
// prompts={} raw/query/document batches and rejects unconfigured prompt_name.
// A temporary read-only-weight symlink directory with the project test prompt
// catalog then exercises configured query/document/Classification batches
// across MRL dimensions, batch-vs-single equality, order/duplicate isolation,
// official PyTorch CPU FP32 retrieval Top-K agreement, whole-batch rejection
// before any ANE forward and immediate recovery. Independent official reference
// vectors live under tools/t25d_reference/references/WeMM-Embedding-Omni-0.9B-t25d.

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
#include <numeric>
#include <set>
#include <cstdint>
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
  const std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                         std::to_string(service.port), "--cache-dir", cache_dir};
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

// ---------------------------------------------------------------------------
// T25d task-aware batch retrieval helpers.

constexpr int kT25dDims[] = {64, 128, 256, 512, 1024};

struct T25dReference {
  std::map<std::string, std::map<int, std::vector<double>>> vectors;
  std::map<std::string, int64_t> tokens;
  std::map<std::string, std::string> prompts;
  std::vector<std::pair<std::string, std::string>> documents;
  std::vector<std::pair<std::string, std::string>> queries;
  std::vector<std::string> classification_ids;
  std::vector<std::string> rank_document_ids;
  std::vector<std::string> rank_query_ids;
};

bool load_t25d_reference(const std::string &dir, T25dReference *out, std::string *error) {
  try {
    const ghostane::Json manifest = ghostane::Json::parse(read_file(dir + "/manifest.json"));
    const ghostane::Json vectors = ghostane::Json::parse(read_file(dir + "/vectors.json"));
    for (const auto &entry : manifest.at("test_prompts").as_object()) {
      out->prompts[entry.first] = entry.second.as_string();
    }
    for (const auto &entry : vectors.as_object()) {
      std::map<int, std::vector<double>> dims;
      for (const int dim : kT25dDims) {
        const ghostane::Json *arr = entry.second.find(std::to_string(dim));
        if (arr == nullptr) throw std::runtime_error("missing dim " + std::to_string(dim) + " for " + entry.first);
        bool ok = false;
        std::vector<double> values = json_numbers(*arr, &ok);
        if (!ok || values.size() != static_cast<std::size_t>(dim)) {
          throw std::runtime_error("bad reference vector " + entry.first + " dim " + std::to_string(dim));
        }
        dims[dim] = std::move(values);
      }
      out->vectors[entry.first] = std::move(dims);
    }
    for (const auto &entry : manifest.at("cases").as_array()) {
      const std::string id = entry.at("id").as_string();
      out->tokens[id] = entry.at("token_count").as_int64();
      if (out->vectors.find(id) == out->vectors.end()) throw std::runtime_error("missing vectors for " + id);
    }
    for (const auto &entry : manifest.at("corpus").at("documents").as_array()) {
      out->documents.emplace_back(entry.at("id").as_string(), entry.at("text").as_string());
    }
    for (const auto &entry : manifest.at("corpus").at("queries").as_array()) {
      out->queries.emplace_back(entry.at("id").as_string(), entry.at("text").as_string());
    }
    for (const auto &entry : manifest.at("classification_document_ids").as_array()) {
      out->classification_ids.push_back(entry.as_string());
    }
    for (const auto &entry : manifest.at("retrieval").at("rank_documents").as_array()) {
      out->rank_document_ids.push_back(entry.as_string());
    }
    for (const auto &entry : manifest.at("retrieval").at("rank_queries").as_array()) {
      out->rank_query_ids.push_back(entry.as_string());
    }
    return true;
  } catch (const std::exception &e) {
    if (error != nullptr) *error = e.what();
    return false;
  }
}

const std::vector<double> &ref_vector(const T25dReference &refs, const std::string &case_id, int dim) {
  const auto outer = refs.vectors.find(case_id);
  if (outer == refs.vectors.end()) throw std::runtime_error("missing reference case " + case_id);
  const auto inner = outer->second.find(dim);
  if (inner == outer->second.end()) throw std::runtime_error("missing reference dim " + std::to_string(dim));
  return inner->second;
}

int64_t ref_tokens(const T25dReference &refs, const std::string &case_id) {
  const auto it = refs.tokens.find(case_id);
  if (it == refs.tokens.end()) throw std::runtime_error("missing reference tokens " + case_id);
  return it->second;
}

std::string weight_source_aggregate(const std::string &model_dir) {
  std::string preimage = "GhostAneEmbed|weight-source-v1";
  for (const char *name : {"config.json", "model.safetensors", "tokenizer.json"}) {
    preimage += std::string("|") + name + "=" + ghostane::sha256_file(model_dir + "/" + name);
  }
  return ghostane::sha256_bytes(preimage);
}

std::string expected_index_signature(const std::string &aggregate, int dim) {
  const std::string preimage =
      "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=" + std::to_string(dim) +
      "|normalization=bf16_prefix|weight_source_sha256=" + aggregate +
      "|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU";
  return ghostane::sha256_bytes(preimage);
}

bool bf16_representable(const std::vector<double> &values) {
  if (values.empty()) return false;
  for (const double value : values) {
    const float f = static_cast<float>(value);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0xFFFFu) != 0u) return false;
  }
  return true;
}

struct BatchEntry {
  int64_t index = -1;
  std::string object;
  std::vector<double> embedding;
};

struct BatchReply {
  int status = 0;
  bool json_ok = false;
  bool has_data = false;
  std::string raw;
  std::string error;
  std::string model;
  std::string object;
  std::string normalization;
  std::string index_signature;
  int64_t dimensions = -1;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  std::vector<BatchEntry> data;
};

BatchReply request_batch(std::uint16_t port, const std::string &body) {
  BatchReply reply;
  const HttpResult http = post_json(port, body);
  reply.status = http.status;
  reply.raw = http.body;
  try {
    const ghostane::Json root = ghostane::Json::parse(http.body);
    reply.json_ok = true;
    if (http.status == 200) {
      try {
        if (const ghostane::Json *m = root.find("model"); m != nullptr && m->is_string()) reply.model = m->as_string();
        if (const ghostane::Json *o = root.find("object"); o != nullptr && o->is_string()) reply.object = o->as_string();
        if (const ghostane::Json *d = root.find("dimensions"); d != nullptr && d->is_number()) reply.dimensions = d->as_int64();
        if (const ghostane::Json *n = root.find("normalization"); n != nullptr && n->is_string()) reply.normalization = n->as_string();
        if (const ghostane::Json *s = root.find("index_signature"); s != nullptr && s->is_string()) reply.index_signature = s->as_string();
        if (const ghostane::Json *u = root.find("usage"); u != nullptr && u->is_object()) {
          if (const ghostane::Json *p = u->find("prompt_tokens"); p != nullptr && p->is_number()) reply.prompt_tokens = p->as_int64();
          if (const ghostane::Json *t = u->find("total_tokens"); t != nullptr && t->is_number()) reply.total_tokens = t->as_int64();
        }
        if (const ghostane::Json *data = root.find("data"); data != nullptr && data->is_array()) {
          reply.has_data = true;
          for (const ghostane::Json &entry : data->as_array()) {
            BatchEntry item;
            if (!entry.is_object()) { reply.data.push_back(std::move(item)); continue; }
            if (const ghostane::Json *ix = entry.find("index"); ix != nullptr && ix->is_number()) item.index = ix->as_int64();
            if (const ghostane::Json *obj = entry.find("object"); obj != nullptr && obj->is_string()) item.object = obj->as_string();
            if (const ghostane::Json *emb = entry.find("embedding"); emb != nullptr && emb->is_array()) {
              bool ok = false;
              item.embedding = json_numbers(*emb, &ok);
              if (!ok) item.embedding.clear();
            }
            reply.data.push_back(std::move(item));
          }
        }
      } catch (const std::exception &) {
      }
    } else {
      if (const ghostane::Json *e = root.find("error"); e != nullptr && e->is_string()) reply.error = e->as_string();
    }
  } catch (const std::exception &) {
    reply.json_ok = false;
  }
  return reply;
}

std::string single_body(const std::string &text, const char *input_type, const std::string &prompt_name, int dim,
                        bool include_dimensions = true) {
  std::string body = "{\"input\":" + ghostane::json::quote(text);
  if (input_type != nullptr) body += std::string(",\"input_type\":\"") + input_type + "\"";
  if (!prompt_name.empty()) body += ",\"prompt_name\":" + ghostane::json::quote(prompt_name);
  if (include_dimensions) body += ",\"dimensions\":" + std::to_string(dim);
  body += "}";
  return body;
}

std::string string_batch_body(const std::vector<std::string> &texts, const char *input_type,
                              const std::string &prompt_name, int dim, bool include_dimensions = true) {
  std::string body = "{\"input\":[";
  for (std::size_t i = 0; i < texts.size(); ++i) {
    if (i != 0) body += ',';
    body += ghostane::json::quote(texts[i]);
  }
  body += "]";
  if (input_type != nullptr) body += std::string(",\"input_type\":\"") + input_type + "\"";
  if (!prompt_name.empty()) body += ",\"prompt_name\":" + ghostane::json::quote(prompt_name);
  if (include_dimensions) body += ",\"dimensions\":" + std::to_string(dim);
  body += "}";
  return body;
}

bool reply_shape_ok(const BatchReply &reply, const std::string &label, int dim, const std::string &signature,
                    int64_t expected_tokens, std::size_t expected_count) {
  bool ok = reply.status == 200 && reply.json_ok && reply.model == "wemm-embedding-omni-0.9b" &&
            reply.object == "list" && reply.dimensions == dim && reply.normalization == "bf16_prefix" &&
            reply.index_signature == signature && reply.prompt_tokens == expected_tokens &&
            reply.total_tokens == expected_tokens && reply.data.size() == expected_count;
  if (ok) {
    for (std::size_t i = 0; i < reply.data.size(); ++i) {
      const BatchEntry &entry = reply.data[i];
      if (entry.index != static_cast<int64_t>(i) || entry.object != "embedding" ||
          entry.embedding.size() != static_cast<std::size_t>(dim) || !all_finite(entry.embedding) ||
          !bf16_representable(entry.embedding) || std::fabs(l2_norm(entry.embedding) - 1.0) > 0.005) {
        ok = false;
        break;
      }
    }
  }
  if (!ok) {
    std::printf("     %s: status=%d data=%zu body=%.500s\n", label.c_str(), reply.status, reply.data.size(),
                reply.raw.c_str());
  }
  return ok;
}

bool reply_vectors_equal(const BatchReply &reply, const std::vector<std::vector<double>> &expected,
                         const std::string &label) {
  bool ok = reply.data.size() == expected.size();
  double worst = 0.0;
  if (ok) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const double diff = max_abs_diff(reply.data[i].embedding, expected[i]);
      worst = std::max(worst, diff);
      if (diff != 0.0) ok = false;
    }
  }
  if (!ok) std::printf("     %s: worst max_abs_diff=%g\n", label.c_str(), worst);
  return ok;
}

double min_official_cosine(const BatchReply &reply, const std::vector<std::string> &case_ids, int dim,
                           const T25dReference &refs) {
  double worst = 2.0;
  if (reply.data.size() != case_ids.size()) return -2.0;
  for (std::size_t i = 0; i < case_ids.size(); ++i) {
    worst = std::min(worst, cosine(reply.data[i].embedding, ref_vector(refs, case_ids[i], dim)));
  }
  return worst;
}

std::vector<std::string> rank_top_k(const std::vector<std::pair<std::string, std::vector<double>>> &documents,
                                    const std::vector<double> &query_vector, std::size_t k) {
  std::vector<std::size_t> order(documents.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return cosine(documents[a].second, query_vector) > cosine(documents[b].second, query_vector);
  });
  std::vector<std::string> ids;
  for (std::size_t i = 0; i < order.size() && i < k; ++i) ids.push_back(documents[order[i]].first);
  return ids;
}

std::string join_ids(const std::vector<std::string> &ids) {
  std::string out;
  for (const std::string &id : ids) {
    if (!out.empty()) out += ">";
    out += id;
  }
  return out;
}

int forward_log_count(const std::string &log_path) {
  return count_occurrences(read_file(log_path), "wemm request ok:");
}

bool rejected_batch(const BatchReply &reply, const std::vector<std::string> &needles, const std::string &label) {
  bool ok = reply.status == 400 && reply.json_ok && !reply.error.empty() && !reply.has_data &&
            reply.raw.find("\"data\"") == std::string::npos;
  for (const std::string &needle : needles) ok = ok && has(reply.error, needle);
  if (!ok) std::printf("     %s: status=%d body=%.500s\n", label.c_str(), reply.status, reply.raw.c_str());
  return ok;
}

std::vector<double> ref_raw_or_throw(const T25dReference &refs, const std::string &case_id, int dim) {
  return ref_vector(refs, case_id, dim);
}

int run_t25d_blackbox(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  ::signal(SIGPIPE, SIG_IGN);
  if (argc < 4 || argc > 5) {
    std::fprintf(stderr, "usage: wemm_retrieval_blackbox_tests <ghost-ane-embed> <wemm-model-dir> "
                         "<t25d-reference-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string reference_dir = argv[3];
  const std::string cache_arg = argc == 5 ? argv[4] : "";
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (::access((model_dir + "/model.safetensors").c_str(), R_OK) != 0 ||
      ::access((model_dir + "/config_sentence_transformers.json").c_str(), R_OK) != 0) {
    std::printf("SKIP official WeMM checkpoint/config_sentence_transformers.json not available\n");
    return 77;
  }
  if (::access((reference_dir + "/manifest.json").c_str(), R_OK) != 0 ||
      ::access((reference_dir + "/vectors.json").c_str(), R_OK) != 0) {
    std::fprintf(stderr, "T25d reference vectors missing under %s\n", reference_dir.c_str());
    return 2;
  }
  T25dReference refs;
  std::string reference_error;
  if (!load_t25d_reference(reference_dir, &refs, &reference_error)) {
    std::fprintf(stderr, "cannot load T25d reference data: %s\n", reference_error.c_str());
    return 2;
  }
  if (refs.prompts.count("query") == 0 || refs.prompts.count("document") == 0 ||
      refs.prompts.count("Classification") == 0) {
    std::fprintf(stderr, "T25d reference manifest lacks test prompts\n");
    return 2;
  }
  const std::string query_prompt = refs.prompts.at("query");
  const std::string document_prompt = refs.prompts.at("document");
  const std::string classification_prompt = refs.prompts.at("Classification");
  const std::string aggregate = weight_source_aggregate(model_dir);
  auto signature = [&](int dim) { return expected_index_signature(aggregate, dim); };

  std::vector<std::string> query_ids, query_texts, document_ids, document_texts;
  for (const auto &entry : refs.queries) {
    query_ids.push_back(entry.first);
    query_texts.push_back(entry.second);
  }
  for (const auto &entry : refs.documents) {
    document_ids.push_back(entry.first);
    document_texts.push_back(entry.second);
  }
  std::vector<std::string> classification_texts;
  for (const std::string &id : refs.classification_ids) {
    bool found = false;
    for (const auto &doc : refs.documents) {
      if (doc.first == id) {
        classification_texts.push_back(doc.second);
        found = true;
        break;
      }
    }
    if (!found) {
      std::fprintf(stderr, "T25d reference manifest classification id missing: %s\n", id.c_str());
      return 2;
    }
  }

  const std::string temp_root = make_temp_dir("ghostane-t25d-blackbox");
  const std::string service_tmp = temp_root + "/tmp";
  fs::create_directories(service_tmp);
  const std::string cache_dir = cache_arg.empty() ? temp_root + "/cache" : cache_arg;
  const std::string custom_model = temp_root + "/configured-model";
  const std::string boundary_text = build_boundary_text();  // raw 57, configured query 66, Classification 64
  const std::string overflow_text = [] {
    std::string text;
    for (int i = 0; i < 80; ++i) {
      if (i) text += ' ';
      text += "word";
    }
    return text;
  }();
  const DirSnapshot before_snapshot = snapshot_dir(model_dir);
  const std::string original_prompt_sha =
      ghostane::sha256_file(model_dir + "/config_sentence_transformers.json");

  // -------------------------------------------------------------------------
  std::printf("\n[T25d official prompts={} service: raw/query/document batches vs single + reference]\n");
  {
    Service service = spawn_service(exe, model_dir, service_tmp, cache_dir, "official-t25d");
    long long ready_ms = 0;
    const bool ready = wait_ready(service, 180000, &ready_ms);
    check(ready, "T25d official service becomes ready (200 ok) in " + std::to_string(ready_ms) + " ms");
    if (!ready) {
      const std::string log = read_file(service.output_path);
      std::printf("----- service log -----\n%s\n-----------------------\n", log.substr(0, 6000).c_str());
      if (service.pid > 0) stop_service(service);
      ::unlink(service.output_path.c_str());
      remove_tree(temp_root);
      return 1;
    }
    int successful_requests = 0;
    for (const int dim : kT25dDims) {
      const std::string label = "official dim=" + std::to_string(dim);
      std::vector<std::vector<double>> query_single, document_single;
      bool singles_shape = true;
      double single_cos_min = 2.0;
      for (std::size_t i = 0; i < query_ids.size(); ++i) {
        const BatchReply single = request_batch(service.port, single_body(query_texts[i], "query", "", dim));
        ++successful_requests;
        singles_shape = singles_shape &&
                        reply_shape_ok(single, label + " query single " + query_ids[i], dim, signature(dim),
                                       ref_tokens(refs, "raw:" + query_ids[i]), 1);
        if (single.data.size() == 1) {
          query_single.push_back(single.data[0].embedding);
          single_cos_min = std::min(single_cos_min, cosine(single.data[0].embedding, ref_vector(refs, "raw:" + query_ids[i], dim)));
        }
      }
      for (std::size_t i = 0; i < document_ids.size(); ++i) {
        const BatchReply single = request_batch(service.port, single_body(document_texts[i], "document", "", dim));
        ++successful_requests;
        singles_shape = singles_shape &&
                        reply_shape_ok(single, label + " document single " + document_ids[i], dim, signature(dim),
                                       ref_tokens(refs, "raw:" + document_ids[i]), 1);
        if (single.data.size() == 1) {
          document_single.push_back(single.data[0].embedding);
          single_cos_min = std::min(single_cos_min, cosine(single.data[0].embedding, ref_vector(refs, "raw:" + document_ids[i], dim)));
        }
      }
      check(singles_shape && query_single.size() == query_ids.size() && document_single.size() == document_ids.size(),
            label + ": official query/document single baselines return HTTP 200 with width/index/signature/normalization/usage");
      check(single_cos_min >= 0.999, label + ": official query/document singles match official PyTorch CPU FP32 raw reference cos>=0.999 (min " + std::to_string(single_cos_min) + ")");

      int64_t query_tokens = 0, document_tokens = 0;
      for (const std::string &id : query_ids) query_tokens += ref_tokens(refs, "raw:" + id);
      for (const std::string &id : document_ids) document_tokens += ref_tokens(refs, "raw:" + id);
      std::vector<std::string> query_cases, document_cases;
      for (const std::string &id : query_ids) query_cases.push_back("raw:" + id);
      for (const std::string &id : document_ids) document_cases.push_back("raw:" + id);

      const BatchReply query_batch =
          request_batch(service.port, string_batch_body(query_texts, "query", "", dim));
      successful_requests += static_cast<int>(query_texts.size());
      const std::string query_label = label + " official query batch";
      check(reply_shape_ok(query_batch, query_label, dim, signature(dim), query_tokens, query_texts.size()),
            query_label + ": HTTP 200, ordered index, d finite bf16 values, bf16_prefix normalization, signature and usage");
      check(query_batch.status == 200 && reply_vectors_equal(query_batch, query_single, query_label),
            query_label + ": every vector equals its same-dimension query single baseline exactly (max_abs_diff=0)");
      const double qcos = min_official_cosine(query_batch, query_cases, dim, refs);
      check(qcos >= 0.999, query_label + ": every vector matches official PyTorch FP32 raw reference cos>=0.999 (min " + std::to_string(qcos) + ")");

      const BatchReply doc_batch =
          request_batch(service.port, string_batch_body(document_texts, "document", "", dim));
      successful_requests += static_cast<int>(document_texts.size());
      const std::string doc_label = label + " official document batch";
      check(reply_shape_ok(doc_batch, doc_label, dim, signature(dim), document_tokens, document_texts.size()),
            doc_label + ": HTTP 200, ordered index, d finite bf16 values, bf16_prefix normalization, signature and usage");
      check(doc_batch.status == 200 && reply_vectors_equal(doc_batch, document_single, doc_label),
            doc_label + ": every vector equals its same-dimension document single baseline exactly (max_abs_diff=0)");
      const double dcos = min_official_cosine(doc_batch, document_cases, dim, refs);
      check(dcos >= 0.999, doc_label + ": every vector matches official PyTorch FP32 raw reference cos>=0.999 (min " + std::to_string(dcos) + ")");

      if (dim == 64 || dim == 1024) {
        const std::vector<std::size_t> chosen = {0, 1, 3};
        std::vector<std::string> raw_texts, raw_cases;
        std::vector<std::vector<double>> raw_singles;
        bool raw_single_ok = true;
        for (const std::size_t idx : chosen) {
          const BatchReply raw_single = request_batch(service.port, single_body(document_texts[idx], "raw", "", dim));
          ++successful_requests;
          raw_single_ok = raw_single_ok &&
                          reply_shape_ok(raw_single, label + " raw single " + document_ids[idx], dim, signature(dim),
                                         ref_tokens(refs, "raw:" + document_ids[idx]), 1);
          if (raw_single.data.size() == 1) raw_singles.push_back(raw_single.data[0].embedding);
          raw_texts.push_back(document_texts[idx]);
          raw_cases.push_back("raw:" + document_ids[idx]);
        }
        const BatchReply raw_batch = request_batch(service.port, string_batch_body(raw_texts, nullptr, "", dim));
        successful_requests += static_cast<int>(raw_texts.size());
        int64_t raw_tokens = 0;
        for (const std::string &id : raw_cases) raw_tokens += ref_tokens(refs, id);
        const std::string raw_label = label + " official raw batch";
        check(raw_single_ok && reply_shape_ok(raw_batch, raw_label, dim, signature(dim), raw_tokens, raw_texts.size()),
              raw_label + ": raw single/batch 200 with ordered index, signature, bf16_prefix normalization and usage");
        check(raw_batch.status == 200 && reply_vectors_equal(raw_batch, raw_singles, raw_label),
              raw_label + ": every raw batch vector equals its same-dimension raw single baseline exactly");
        check(min_official_cosine(raw_batch, raw_cases, dim, refs) >= 0.999,
              raw_label + ": vectors match official PyTorch FP32 raw reference cos>=0.999");
      }
    }
    const BatchReply query64 = request_batch(service.port, string_batch_body(query_texts, "query", "", 64));
    successful_requests += static_cast<int>(query_texts.size());
    const BatchReply doc64 = request_batch(service.port, string_batch_body(document_texts, "document", "", 64));
    successful_requests += static_cast<int>(document_texts.size());

    const int forwards_before = forward_log_count(service.output_path);
    const BatchReply unknown_prompt =
        request_batch(service.port, string_batch_body(document_texts, nullptr, "Classification", 64));
    check(rejected_batch(unknown_prompt, {"batch element at index 0", "prompt_name", "Classification", "no non-empty prompts"},
                         "official unknown prompt_name batch"),
          "T25d official prompts={} prompt_name batch rejects whole request 400 naming index/value/empty catalog, no data");
    check(forward_log_count(service.output_path) == forwards_before,
          "T25d official rejected prompt_name batch triggers zero ANE forwards");
    const BatchReply recovered_query = request_batch(service.port, string_batch_body(query_texts, "query", "", 64));
    successful_requests += static_cast<int>(query_texts.size());
    check(recovered_query.status == 200 && recovered_query.raw == query64.raw,
          "T25d official valid query batch recovers byte-identically after prompt_name rejection");
    const BatchReply recovered_doc = request_batch(service.port, string_batch_body(document_texts, "document", "", 64));
    successful_requests += static_cast<int>(document_texts.size());
    check(recovered_doc.status == 200 && recovered_doc.raw == doc64.raw,
          "T25d official valid document batch recovers byte-identically after prompt_name rejection");

    const int status = stop_service(service);
    check(exited_ok(status), "T25d official service shuts down cleanly on SIGTERM (exit 0)");
    const std::string log = read_file(service.output_path);
    check(count_occurrences(log, "wemm request ok:") == successful_requests,
          "T25d official log has one wemm request ok per evaluated item (" + std::to_string(successful_requests) + ")");
    check(has(log, "wemm batch ok:") && has(log, "tasks=raw") && has(log, "tasks=document") &&
              has(log, "tasks=query"),
          "T25d official batch summaries log raw/query/document task routing");
    check(has(log, "isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6"),
          "T25d official batch summaries confirm fresh zero-state per item across 18 GDN + 6 attention layers");
    ::unlink(service.output_path.c_str());
  }

  // -------------------------------------------------------------------------
  std::printf("\n[T25d configured test prompts service: task batches, MRL, retrieval, rejection/recovery]\n");
  std::string query64_baseline_raw, doc64_baseline_raw;
  {
    fs::create_directories(custom_model);
    for (const char *name : {"config.json", "tokenizer.json", "model.safetensors"}) {
      fs::create_symlink(fs::absolute(model_dir) / name, fs::path(custom_model) / name);
    }
    ghostane::Json config = ghostane::Json::object();
    config.set("model_type", ghostane::Json("SentenceTransformer"));
    ghostane::Json prompts = ghostane::Json::object();
    prompts.set("query", ghostane::Json(query_prompt));
    prompts.set("document", ghostane::Json(document_prompt));
    prompts.set("Classification", ghostane::Json(classification_prompt));
    config.set("prompts", prompts);
    write_file(custom_model + "/config_sentence_transformers.json", config.dump());

    Service service = spawn_service(exe, custom_model, service_tmp, cache_dir, "configured-t25d");
    long long ready_ms = 0;
    const bool ready = wait_ready(service, 180000, &ready_ms);
    check(ready, "T25d configured service becomes ready (200 ok) in " + std::to_string(ready_ms) + " ms");
    if (!ready) {
      const std::string log = read_file(service.output_path);
      std::printf("----- service log -----\n%s\n-----------------------\n", log.substr(0, 6000).c_str());
      if (service.pid > 0) stop_service(service);
      ::unlink(service.output_path.c_str());
      remove_tree(temp_root);
      return 1;
    }
    int successful_requests = 0;
    bool all_dims_ok = true, all_retrieval_ok = true, all_distinct_ok = true, all_single_ref_ok = true;
    double worst_cos = 1.0;
    std::vector<double> query64_single_q_ane;
    std::string single_q_ane64_raw;
    std::vector<std::vector<double>> query64_singles, doc64_singles, class64_singles;
    int64_t query64_tokens = 0;

    for (const int dim : kT25dDims) {
      const std::string label = "configured dim=" + std::to_string(dim);
      std::vector<std::vector<double>> query_single, document_single, class_single;
      std::vector<double> raw_single_ane, raw_single_eiffel;
      bool singles_shape = true;
      int64_t q_tokens = 0, d_tokens = 0, c_tokens = 0;
      for (std::size_t i = 0; i < query_ids.size(); ++i) {
        const BatchReply single = request_batch(service.port, single_body(query_texts[i], "query", "", dim));
        ++successful_requests;
        const std::string case_id = "query:" + query_ids[i];
        singles_shape = singles_shape && reply_shape_ok(single, label + " query single " + query_ids[i], dim, signature(dim),
                                                       ref_tokens(refs, case_id), 1);
        q_tokens += ref_tokens(refs, case_id);
        if (single.data.size() == 1) {
          query_single.push_back(single.data[0].embedding);
          const double c = cosine(single.data[0].embedding, ref_vector(refs, case_id, dim));
          all_single_ref_ok = all_single_ref_ok && c >= 0.999;
          worst_cos = std::min(worst_cos, c);
          if (dim == 64 && query_ids[i] == "q_ane") {
            query64_single_q_ane = single.data[0].embedding;
            single_q_ane64_raw = single.raw;
          }
        }
      }
      for (std::size_t i = 0; i < document_ids.size(); ++i) {
        const BatchReply single = request_batch(service.port, single_body(document_texts[i], "document", "", dim));
        ++successful_requests;
        const std::string case_id = "document:" + document_ids[i];
        singles_shape = singles_shape && reply_shape_ok(single, label + " document single " + document_ids[i], dim, signature(dim),
                                                       ref_tokens(refs, case_id), 1);
        d_tokens += ref_tokens(refs, case_id);
        if (single.data.size() == 1) {
          document_single.push_back(single.data[0].embedding);
          const double c = cosine(single.data[0].embedding, ref_vector(refs, case_id, dim));
          all_single_ref_ok = all_single_ref_ok && c >= 0.999;
          worst_cos = std::min(worst_cos, c);
        }
      }
      for (std::size_t i = 0; i < refs.classification_ids.size(); ++i) {
        const BatchReply single =
            request_batch(service.port, single_body(classification_texts[i], nullptr, "Classification", dim));
        ++successful_requests;
        const std::string case_id = "classification:" + refs.classification_ids[i];
        singles_shape = singles_shape && reply_shape_ok(single, label + " classification single " + refs.classification_ids[i],
                                                       dim, signature(dim), ref_tokens(refs, case_id), 1);
        c_tokens += ref_tokens(refs, case_id);
        if (single.data.size() == 1) {
          class_single.push_back(single.data[0].embedding);
          const double c = cosine(single.data[0].embedding, ref_vector(refs, case_id, dim));
          all_single_ref_ok = all_single_ref_ok && c >= 0.999;
          worst_cos = std::min(worst_cos, c);
        }
      }
      for (const std::string &id : {std::string("d_ane"), std::string("d_eiffel")}) {
        std::size_t doc_index = 0;
        for (std::size_t i = 0; i < document_ids.size(); ++i) if (document_ids[i] == id) doc_index = i;
        const BatchReply raw_single = request_batch(service.port, single_body(document_texts[doc_index], "raw", "", dim));
        ++successful_requests;
        singles_shape = singles_shape && reply_shape_ok(raw_single, label + " raw single " + id, dim, signature(dim),
                                                       ref_tokens(refs, "raw:" + id), 1);
        if (raw_single.data.size() == 1) {
          if (id == "d_ane") raw_single_ane = raw_single.data[0].embedding;
          else raw_single_eiffel = raw_single.data[0].embedding;
          const double c = cosine(raw_single.data[0].embedding, ref_vector(refs, "raw:" + id, dim));
          all_single_ref_ok = all_single_ref_ok && c >= 0.999;
          worst_cos = std::min(worst_cos, c);
        }
      }
      check(singles_shape && query_single.size() == query_ids.size() && document_single.size() == document_ids.size() &&
                class_single.size() == refs.classification_ids.size(),
            label + ": configured query/document/prompt_name single baselines return expected shape/fields/usage");

      const BatchReply query_batch = request_batch(service.port, string_batch_body(query_texts, "query", "", dim));
      successful_requests += static_cast<int>(query_texts.size());
      const std::string qlabel = label + " query batch";
      bool ok = reply_shape_ok(query_batch, qlabel, dim, signature(dim), q_tokens, query_texts.size());
      ok = ok && query_batch.status == 200 && reply_vectors_equal(query_batch, query_single, qlabel);
      std::vector<std::string> query_cases;
      for (const std::string &id : query_ids) query_cases.push_back("query:" + id);
      const double qcos = min_official_cosine(query_batch, query_cases, dim, refs);
      ok = ok && qcos >= 0.999;
      all_dims_ok = all_dims_ok && ok;
      worst_cos = std::min(worst_cos, qcos);
      check(ok, qlabel + ": ordered index/signature/bf16_prefix/usage, exact single equality, official query reference cos>=0.999 (min " + std::to_string(qcos) + ")");
      if (dim == 64) {
        query64_singles = query_single;
        query64_tokens = q_tokens;
        query64_baseline_raw = query_batch.raw;
      }

      const BatchReply doc_batch =
          request_batch(service.port, string_batch_body(document_texts, "document", "", dim));
      successful_requests += static_cast<int>(document_texts.size());
      const std::string dlabel = label + " document batch";
      ok = reply_shape_ok(doc_batch, dlabel, dim, signature(dim), d_tokens, document_texts.size());
      ok = ok && doc_batch.status == 200 && reply_vectors_equal(doc_batch, document_single, dlabel);
      std::vector<std::string> doc_cases;
      for (const std::string &id : document_ids) doc_cases.push_back("document:" + id);
      const double dcos = min_official_cosine(doc_batch, doc_cases, dim, refs);
      ok = ok && dcos >= 0.999;
      all_dims_ok = all_dims_ok && ok;
      worst_cos = std::min(worst_cos, dcos);
      check(ok, dlabel + ": ordered index/signature/bf16_prefix/usage, exact single equality, official document reference cos>=0.999 (min " + std::to_string(dcos) + ")");
      if (dim == 64) {
        doc64_singles = document_single;
        doc64_baseline_raw = doc_batch.raw;
      }

      const BatchReply class_batch =
          request_batch(service.port, string_batch_body(classification_texts, nullptr, "Classification", dim));
      successful_requests += static_cast<int>(classification_texts.size());
      const std::string clabel = label + " prompt_name Classification batch";
      ok = reply_shape_ok(class_batch, clabel, dim, signature(dim), c_tokens, classification_texts.size());
      ok = ok && class_batch.status == 200 && reply_vectors_equal(class_batch, class_single, clabel);
      std::vector<std::string> class_cases;
      for (const std::string &id : refs.classification_ids) class_cases.push_back("classification:" + id);
      const double ccos = min_official_cosine(class_batch, class_cases, dim, refs);
      ok = ok && ccos >= 0.999;
      all_dims_ok = all_dims_ok && ok;
      worst_cos = std::min(worst_cos, ccos);
      check(ok, clabel + ": ordered index/signature/bf16_prefix/usage, exact single equality, official Classification reference cos>=0.999 (min " + std::to_string(ccos) + ")");
      if (dim == 64) {
        class64_singles = class_single;
      }

      // Configured task vectors must differ from raw/document and from each other.
      if (query_batch.data.size() == query_texts.size() && document_single.size() == document_ids.size() &&
          class_batch.data.size() == classification_texts.size()) {
        const double q_vs_raw = cosine(query_batch.data[0].embedding, ref_vector(refs, "raw:q_ane", dim));
        const double d_vs_raw = cosine(document_single[0], ref_vector(refs, "raw:d_ane", dim));
        const double c_vs_raw = cosine(class_batch.data[0].embedding, ref_vector(refs, "raw:d_ane", dim));
        const double c_vs_doc = cosine(class_batch.data[0].embedding, document_single[0]);
        const bool distinct = q_vs_raw < 0.999 && d_vs_raw < 0.999 && c_vs_raw < 0.999 && c_vs_doc < 0.999;
        all_distinct_ok = all_distinct_ok && distinct;
        check(distinct, label + ": configured task vectors differ from raw/other-task vectors (q/raw=" + std::to_string(q_vs_raw) +
                             ", doc/raw=" + std::to_string(d_vs_raw) + ", class/raw=" + std::to_string(c_vs_raw) +
                             ", class/doc=" + std::to_string(c_vs_doc) + ")");
      } else {
        all_distinct_ok = false;
      }

      // Real retrieval Top-3: official FP32 reference ranking vs real engine query/document vectors.
      if (query_batch.data.size() == query_texts.size() && doc_batch.data.size() == document_texts.size()) {
        bool retrieval_ok = true;
        std::string comparison;
        for (const std::string &rank_qid : refs.rank_query_ids) {
          std::size_t qi = query_ids.size();
          for (std::size_t j = 0; j < query_ids.size(); ++j) if (query_ids[j] == rank_qid) qi = j;
          if (qi == query_ids.size()) { retrieval_ok = false; continue; }
          std::vector<std::pair<std::string, std::vector<double>>> official_docs, engine_docs;
          for (const std::string &doc_id : refs.rank_document_ids) {
            official_docs.emplace_back(doc_id, ref_vector(refs, "document:" + doc_id, dim));
            std::size_t di = document_ids.size();
            for (std::size_t j = 0; j < document_ids.size(); ++j) if (document_ids[j] == doc_id) di = j;
            if (di == document_ids.size()) { retrieval_ok = false; continue; }
            engine_docs.emplace_back(doc_id, doc_batch.data[di].embedding);
          }
          const std::vector<std::string> expected =
              rank_top_k(official_docs, ref_vector(refs, "query:" + rank_qid, dim), 3);
          const std::vector<std::string> actual = rank_top_k(engine_docs, query_batch.data[qi].embedding, 3);
          if (expected != actual) retrieval_ok = false;
          if (comparison.empty()) comparison = join_ids(expected) + " vs " + join_ids(actual);
        }
        all_retrieval_ok = all_retrieval_ok && retrieval_ok;
        check(retrieval_ok, label + ": retrieval Top-3 over the curated 5-document index for all 3 rank queries equals official PyTorch CPU FP32 ranking (q_ane " + comparison + ")");
      } else {
        all_retrieval_ok = false;
      }

      if (dim == 64 || dim == 1024) {
        // Mixed per-item input_type object batch: raw/query/document/raw routed independently.
        const std::string mixed_body =
            "{\"input\":[{\"text\":" + ghostane::json::quote(document_texts[0]) + ",\"input_type\":\"raw\"}," +
            "{\"text\":" + ghostane::json::quote(query_texts[0]) + ",\"input_type\":\"query\"}," +
            "{\"text\":" + ghostane::json::quote(document_texts[1]) + ",\"input_type\":\"document\"}," +
            "{\"text\":" + ghostane::json::quote(document_texts[7]) + ",\"input_type\":\"raw\"}],\"dimensions\":" +
            std::to_string(dim) + "}";
        const BatchReply mixed = request_batch(service.port, mixed_body);
        successful_requests += 4;
        const std::string mlabel = label + " mixed input_type object batch";
        const int64_t mtokens = ref_tokens(refs, "raw:d_ane") + ref_tokens(refs, "query:q_ane") +
                                ref_tokens(refs, "document:d_gdn") + ref_tokens(refs, "raw:d_eiffel");
        const std::vector<std::vector<double>> mexpected = {raw_single_ane, query_single[0], document_single[1],
                                                             raw_single_eiffel};
        check(reply_shape_ok(mixed, mlabel, dim, signature(dim), mtokens, 4) &&
                  reply_vectors_equal(mixed, mexpected, mlabel),
              mlabel + ": raw/query/document/raw items route independently in input order and equal their single baselines");
      }
    }
    check(all_dims_ok, "T25d configured query/document/prompt_name batches across all five MRL dimensions passed shape/single/reference checks");
    check(all_single_ref_ok && worst_cos >= 0.999, "T25d configured single baselines across all dimensions match official PyTorch CPU FP32 references (worst cos " + std::to_string(worst_cos) + ")");
    check(all_distinct_ok, "T25d configured query/document/Classification outputs are distinct from raw and other-task reference directions at every dimension");
    check(all_retrieval_ok, "T25d retrieval Top-3 over the curated 5-document index equals official PyTorch CPU FP32 reference ranking for every ranked query at every MRL dimension");

    // Object batch with top-level prompt_name routes every raw item through Classification.
    {
      const std::string prompt_obj_body =
          "{\"input\":[{\"text\":" + ghostane::json::quote(document_texts[0]) + "},{\"text\":" +
          ghostane::json::quote(document_texts[7]) + ",\"input_type\":\"raw\"}],\"prompt_name\":\"Classification\",\"dimensions\":64}";
      const BatchReply reply = request_batch(service.port, prompt_obj_body);
      successful_requests += 2;
      const std::vector<std::vector<double>> expected = {class64_singles[0], class64_singles[2]};
      const int64_t tokens = ref_tokens(refs, "classification:d_ane") + ref_tokens(refs, "classification:d_eiffel");
      check(reply_shape_ok(reply, "configured object prompt_name batch dim=64", 64, signature(64), tokens, 2) &&
                reply_vectors_equal(reply, expected, "configured object prompt_name batch dim=64"),
            "T25d object batch with top-level prompt_name Classification routes all raw items to their single baselines");
    }

    // Isolation at d=64: reorder, subset/replacement, duplicate with neighbours.
    check(!query64_singles.empty() && !doc64_singles.empty(),
          "T25d configured dim=64 baselines are available for isolation checks");
    if (!query64_singles.empty() && !doc64_singles.empty()) {
      std::vector<std::string> reversed_ids(query_ids.rbegin(), query_ids.rend());
      std::vector<std::string> reversed_texts(query_texts.rbegin(), query_texts.rend());
      const BatchReply reversed = request_batch(service.port, string_batch_body(reversed_texts, "query", "", 64));
      successful_requests += static_cast<int>(query_texts.size());
      std::vector<std::vector<double>> expected;
      for (std::size_t i = 0; i < query_ids.size(); ++i) {
        const std::size_t original = query_ids.size() - 1 - i;
        expected.push_back(query64_singles[original]);
      }
      check(reply_shape_ok(reversed, "configured reversed query batch dim=64", 64, signature(64), query64_tokens, query_texts.size()) &&
                reply_vectors_equal(reversed, expected, "configured reversed query batch dim=64"),
            "T25d reversed query batch keeps every vector equal to its own single baseline and index order");

      const std::vector<std::size_t> subset = {5, 0, 7};
      std::vector<std::string> subset_texts;
      std::vector<std::vector<double>> subset_expected;
      int64_t subset_tokens = 0;
      for (const std::size_t idx : subset) {
        subset_texts.push_back(document_texts[idx]);
        subset_expected.push_back(doc64_singles[idx]);
        subset_tokens += ref_tokens(refs, "document:" + document_ids[idx]);
      }
      const BatchReply subset_reply = request_batch(service.port, string_batch_body(subset_texts, "document", "", 64));
      successful_requests += static_cast<int>(subset_texts.size());
      check(reply_shape_ok(subset_reply, "configured subset document batch dim=64", 64, signature(64), subset_tokens, subset.size()) &&
                reply_vectors_equal(subset_reply, subset_expected, "configured subset document batch dim=64"),
            "T25d reordered/replaced document subset keeps every target equal to its single baseline");

      const std::string dup_body =
          "{\"input\":[" + ghostane::json::quote(query_texts[0]) + "," + ghostane::json::quote(query_texts[4]) + "," +
          ghostane::json::quote(query_texts[0]) + "],\"input_type\":\"query\",\"dimensions\":64}";
      const BatchReply dup = request_batch(service.port, dup_body);
      successful_requests += 3;
      const std::vector<std::vector<double>> dup_expected = {query64_singles[0], query64_singles[4], query64_singles[0]};
      const int64_t dup_tokens = ref_tokens(refs, "query:q_ane") * 2 + ref_tokens(refs, "query:q_zh");
      check(reply_shape_ok(dup, "configured duplicate query batch dim=64", 64, signature(64), dup_tokens, 3) &&
                reply_vectors_equal(dup, dup_expected, "configured duplicate query batch dim=64"),
            "T25d duplicate query at positions 0 and 2 returns identical vectors equal to the single baseline");
    }

    // Whole-batch rejection before any ANE forward, then immediate recovery.
    struct RejectCase {
      std::string label;
      std::string body;
      std::vector<std::string> needles;
      std::string recovery_raw;
      bool has_recovery;
    };
    const std::vector<RejectCase> rejects = {
        {"query task overlong (66 tokens) at index 1",
         string_batch_body({query_texts[0], boundary_text, query_texts[1]}, "query", "", 64),
         {"batch element at index 1", "too long", "66", "64"}, query64_baseline_raw, true},
        {"document task overlong at index 2",
         string_batch_body({document_texts[0], document_texts[1], overflow_text}, "document", "", 64),
         {"batch element at index 2", "too long", "64"}, doc64_baseline_raw, true},
        {"document task malformed pre-rendered at index 1",
         string_batch_body({document_texts[0], "<|im_start|>user\nhello world", document_texts[1]}, "document", "", 64),
         {"batch element at index 1", "Embedding chat requires one user turn without a generation prompt"},
         doc64_baseline_raw, true},
        {"query batch invalid dimensions=384",
         string_batch_body(query_texts, "query", "", 384),
         {"dimensions", "[64, 128, 256, 512, 1024]"}, query64_baseline_raw, true},
        {"query + prompt_name conflict batch",
         string_batch_body(query_texts, "query", "Classification", 64),
         {"prompt_name", "input_type", "cannot be combined"}, query64_baseline_raw, true},
        {"unknown prompt_name batch",
         string_batch_body(query_texts, nullptr, "NoSuchTask", 64),
         {"batch element at index 0", "prompt_name", "NoSuchTask", "configured prompt names"}, query64_baseline_raw, true},
        {"empty array", "{\"input\":[],\"input_type\":\"query\"}", {"empty array"}, "", false},
        {"non-string element at index 2", "{\"input\":[\"a\",\"b\",42],\"input_type\":\"query\"}", {"string batch element at index 2"}, "", false},
    };
    for (const RejectCase &rc : rejects) {
      const int before = forward_log_count(service.output_path);
      const BatchReply reply = request_batch(service.port, rc.body);
      const bool no_forward = forward_log_count(service.output_path) == before;
      check(rejected_batch(reply, rc.needles, rc.label) && no_forward,
            "T25d configured whole-batch rejection (" + rc.label + ") returns HTTP 400 with index/needles, no data and zero ANE forwards");
      if (rc.has_recovery) {
        const BatchReply recovered = rc.label.find("document") != std::string::npos
                                         ? request_batch(service.port, string_batch_body(document_texts, "document", "", 64))
                                         : request_batch(service.port, string_batch_body(query_texts, "query", "", 64));
        successful_requests += static_cast<int>(
            rc.label.find("document") != std::string::npos ? document_texts.size() : query_texts.size());
        check(recovered.status == 200 && recovered.raw == rc.recovery_raw,
              "T25d configured task batch recovers byte-identically after rejection (" + rc.label + ")");
      }
    }
    // Classification prompt boundary: configured Classification prompt + 26*"hello world" is exactly 64 tokens.
    {
      const BatchReply boundary = request_batch(service.port,
          "{\"input\":[" + ghostane::json::quote(document_texts[0]) + "," + ghostane::json::quote(boundary_text) +
          "],\"prompt_name\":\"Classification\",\"dimensions\":64}");
      successful_requests += 2;
      const int64_t expected_tokens = ref_tokens(refs, "classification:d_ane") + 64;
      bool ok = boundary.status == 200 && boundary.json_ok && boundary.data.size() == 2 &&
                boundary.prompt_tokens == expected_tokens && boundary.total_tokens == expected_tokens &&
                boundary.dimensions == 64 && boundary.normalization == "bf16_prefix" &&
                boundary.index_signature == signature(64);
      if (ok) {
        ok = reply_shape_ok(boundary, "configured Classification boundary batch", 64, signature(64), expected_tokens, 2) &&
             reply_vectors_equal(boundary, std::vector<std::vector<double>>({class64_singles[0], boundary.data[1].embedding}),
                                 "configured Classification boundary batch first item") &&
             std::fabs(l2_norm(boundary.data[1].embedding) - 1.0) <= 0.005;
      }
      if (!ok) std::printf("     Classification boundary body=%.500s\n", boundary.raw.c_str());
      check(ok, "T25d prompt_name Classification batch accepts an input filling exactly 64 configured tokens and reports summed usage");
    }
    const BatchReply final_query = request_batch(service.port, string_batch_body(query_texts, "query", "", 64));
    successful_requests += static_cast<int>(query_texts.size());
    check(final_query.status == 200 && final_query.raw == query64_baseline_raw,
          "T25d configured final query batch equals pre-rejection baseline after every rejection");
    const BatchReply final_single = request_batch(service.port, single_body(query_texts[0], "query", "", 64));
    ++successful_requests;
    check(final_single.status == 200 && final_single.raw == single_q_ane64_raw &&
              reply_vectors_equal(final_single, {query64_single_q_ane}, "final single recovery"),
          "T25d configured final single query equals its pre-rejection single baseline");

    const int status = stop_service(service);
    check(exited_ok(status), "T25d configured service shuts down cleanly on SIGTERM (exit 0)");
    const std::string log = read_file(service.output_path);
    check(count_occurrences(log, "wemm request ok:") == successful_requests,
          "T25d configured log has one wemm request ok per evaluated item (" + std::to_string(successful_requests) + ")");
    check(count_occurrences(log, "final_token_id=248077 final_token_matches=true") == successful_requests,
          "T25d configured log confirms final <embedding> token id 248077 for every evaluated item");
    check(count_occurrences(log, "ane_layers=24 ane_kernels=96") == successful_requests,
          "T25d configured every evaluated item ran the 24-layer ANE trunk (96 kernels)");
    check(has(log, "wemm task prompts: source=config_sentence_transformers.json configured=3 mode=raw/query/document+prompt_name"),
          "T25d configured log reports three loaded test prompts from config_sentence_transformers.json");
    check(has(log, "tasks=query+query") && has(log, "tasks=document+document") && has(log, "tasks=raw+Classification") &&
              has(log, "tasks=raw"),
          "T25d configured batch summaries log query/document/Classification/raw routing");
    check(has(log, "isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6"),
          "T25d configured batch summaries confirm fresh zero-state isolated execution");
    check(has(log, "wemm batch rejected: index=1 tokens=66 limit=64") &&
              has(log, "wemm batch rejected: index=2 tokens=") && has(log, "limit=64"),
          "T25d configured rejection logs retain failing index and real token counts above the 64-token limit");
    check(has(log, "reason=task_routing") && has(log, "index=1"),
          "T25d configured malformed pre-rendered task routing rejection is logged with its batch index");
    ::unlink(service.output_path.c_str());
  }

  // Source directory remained read-only and unchanged across both real services.
  const DirSnapshot after_snapshot = snapshot_dir(model_dir);
  check(before_snapshot == after_snapshot, "T25d official read-only model directory snapshot (entries/sizes/mtimes) unchanged after both services");
  check(ghostane::sha256_file(model_dir + "/config_sentence_transformers.json") == original_prompt_sha,
        "T25d official config_sentence_transformers.json SHA-256 unchanged after both services");
  remove_tree(temp_root);
  std::printf("\nT25D_CHECKS=%d T25D_FAILURES=%d\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
  return run_t25d_blackbox(argc, argv);
}
