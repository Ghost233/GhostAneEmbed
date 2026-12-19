// Black-box acceptance tests for T24: WeMM long-context text service.
//
// Drives the real ghost-ane-embed process through public CLI/HTTP only:
//   - -c/--ctx-size resolution (default 32768, explicit 5..32768) and
//     --allow-truncate default-reject / explicit-truncate policy
//   - exact native user-turn token boundaries 64/65/512/2048/8192/32768,
//     64-token stateful chunk continuation (GDN conv/recurrence + KV cache)
//   - MRL dimensions 64/128/256/512/1024 against external official PyTorch
//     long raw-text reference vectors (cosine >= 0.999, finite, bf16_prefix)
//   - last <embedding> (248077) pooling, per-request fresh zero state,
//     mixed-length batches and recovery after 400 rejections
//   - /props, /v1/models and /v1/embeddings context/truncation observability.
//
// Optional GHOSTANE_T24_EVIDENCE_DIR captures raw responses/logs for external
// independent verification by tools/t24_reference/build_evidence.py.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "json.h"
#include "json_dom.h"
#include "wemm_npz.h"

extern char **environ;

namespace {

int g_checks = 0;
int g_failures = 0;
std::string g_evidence_dir;
std::string g_records_path;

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
  std::filesystem::remove_all(path, ec);
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

// ---------------------------------------------------------------------------
// Reference vectors (external official PyTorch long raw-text references)
// ---------------------------------------------------------------------------
struct RefCase {
  std::string id;
  std::string text;
  int original_tokens = 0;
  int evaluated_tokens = 0;
  bool truncated = false;
  bool default_rejected = false;
  std::string vector_alias_of;
  std::map<int, std::vector<double>> vectors;
};

struct References {
  std::map<std::string, RefCase> cases;
  ghostane::Json manifest;
  ghostane::Json cases_payload;
};

bool load_references(const std::string &dir, References *out) {
  try {
    out->manifest = ghostane::Json::parse(read_file(dir + "/manifest.json"));
    const auto cases = ghostane::read_npz(dir + "/evaluated_inputs.npz");
    (void)cases;
    std::string inputs_file = out->manifest.at("inputs_file").as_string();
    if (!std::filesystem::exists(inputs_file)) {
      inputs_file = "tools/t24_reference/cases/long-text.json";
    }
    out->cases_payload = ghostane::Json::parse(read_file(inputs_file));
    std::map<std::string, std::string> texts;
    for (const auto &row : out->cases_payload.at("cases").as_array()) {
      texts[row.at("id").as_string()] = row.at("text").as_string();
    }
    const auto npz = ghostane::read_npz(dir + "/vectors.npz");
    for (const auto &row : out->manifest.at("cases").as_array()) {
      RefCase c;
      c.id = row.at("id").as_string();
      c.original_tokens = static_cast<int>(row.at("original_tokens").as_int());
      c.evaluated_tokens = static_cast<int>(row.at("evaluated_tokens").as_int());
      c.truncated = row.at("truncated").as_bool();
      if (row.contains("default_rejected")) c.default_rejected = row.at("default_rejected").as_bool();
      if (row.contains("vector_alias_of") && row.at("vector_alias_of").is_string()) {
        c.vector_alias_of = row.at("vector_alias_of").as_string();
      }
      c.text = texts.at(c.id);
      for (const int dim : {64, 128, 256, 512, 1024}) {
        const auto it = npz.find(c.id + "__" + std::to_string(dim));
        if (it == npz.end() || it->second.values.size() != static_cast<std::size_t>(dim)) return false;
        c.vectors[dim].assign(it->second.values.begin(), it->second.values.end());
      }
      out->cases[c.id] = std::move(c);
    }
  } catch (const std::exception &e) {
    std::printf("FAIL cannot load T24 references from %s: %s\n", dir.c_str(), e.what());
    return false;
  }
  return out->cases.size() == 10 && out->cases.count("text-64") &&
         out->cases.count("text-32768") && out->cases.count("text-32769-truncated-32768");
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

double l2_norm(const std::vector<double> &v) {
  double sum = 0.0;
  for (double x : v) sum += x * x;
  return std::sqrt(sum);
}

bool all_finite(const std::vector<double> &v) {
  for (double x : v) {
    if (!std::isfinite(x)) return false;
  }
  return !v.empty();
}

bool bf16_representable(const std::vector<double> &values) {
  for (double value : values) {
    const float f = static_cast<float>(value);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0xffffu) != 0) return false;
  }
  return !values.empty();
}

// ---------------------------------------------------------------------------
// Real process / HTTP helpers
// ---------------------------------------------------------------------------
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
  std::string body;
  std::string raw;
  double elapsed_ms = 0.0;
};

HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body) {
  HttpResult result;
  const auto start = std::chrono::steady_clock::now();
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{1800, 0};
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
    char buffer[16384];
    for (;;) {
      const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
      if (n <= 0) break;
      result.raw.append(buffer, static_cast<std::size_t>(n));
    }
    const std::size_t header_end = result.raw.find("\r\n\r\n");
    if (header_end != std::string::npos) {
      const std::string header = result.raw.substr(0, header_end);
      const std::size_t space = header.find(' ');
      if (header.rfind("HTTP/1.", 0) == 0 && space != std::string::npos) {
        result.status = std::atoi(header.c_str() + space + 1);
      }
      result.body = result.raw.substr(header_end + 4);
    }
  }
  ::close(fd);
  result.elapsed_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count();
  return result;
}

struct Service {
  pid_t pid = -1;
  std::uint16_t port = 0;
  std::string output_path;
};

Service spawn_service(const std::string &exe, const std::string &model_dir, const std::string &tmp_dir,
                      const std::string &cache_dir, const std::vector<std::string> &extra_args,
                      const std::string &label) {
  Service service;
  service.port = reserve_free_port();
  service.output_path = tmp_dir + "/service-" + label + "-" + std::to_string(service.port) + ".log";
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                   std::to_string(service.port), "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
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
  if (!g_evidence_dir.empty()) {
    write_file(g_evidence_dir + "/service-" + label + ".pid", std::to_string(service.pid) + "\n");
  }
  return service;
}

int stop_service(Service &service, int timeout_ms = 60000) {
  if (service.pid <= 0) return -1;
  ::kill(service.pid, SIGTERM);
  int status = 0;
  int waited = 0;
  for (;;) {
    const pid_t r = ::waitpid(service.pid, &status, WNOHANG);
    if (r == service.pid) break;
    if (r < 0 && errno != EINTR) break;
    if (waited >= timeout_ms) {
      ::kill(service.pid, SIGKILL);
      ::waitpid(service.pid, &status, 0);
      break;
    }
    ::usleep(20000);
    waited += 20;
  }
  service.pid = -1;
  return status;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

bool wait_ready(Service &service, int timeout_ms, long long *ready_ms) {
  const auto start = std::chrono::steady_clock::now();
  int waited = 0;
  while (waited < timeout_ms) {
    if (service.pid > 0) {
      int status = 0;
      const pid_t r = ::waitpid(service.pid, &status, WNOHANG);
      if (r == service.pid) {
        std::printf("FAIL service exited before ready (status=%d)\n", status);
        service.pid = -1;
        return false;
      }
    }
    const HttpResult h = http_request(service.port, "GET", "/health", "");
    if (h.status == 200 && has(h.body, "ok")) {
      *ready_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - start)
                      .count();
      return true;
    }
    ::usleep(50000);
    waited += 50;
  }
  return false;
}

void capture_service_log(const Service &service, const std::string &label) {
  if (g_evidence_dir.empty() || service.output_path.empty()) return;
  write_file(g_evidence_dir + "/service-" + label + ".log", read_file(service.output_path));
  write_file(g_evidence_dir + "/service-" + label + ".pid.txt", std::to_string(service.pid) + "\n");
}

void cleanup_service(Service &service) {
  if (service.pid > 0) stop_service(service);
  if (!service.output_path.empty()) ::unlink(service.output_path.c_str());
}

struct RecordMeta {
  std::string id;
  std::string request_body;
  std::string kind = "embedding";
  std::string reference_case;
  int dimension = 0;
  std::string expectation;
};

void capture_record(const RecordMeta &meta, const HttpResult &http) {
  if (g_evidence_dir.empty()) return;
  write_file(g_evidence_dir + "/" + meta.id + ".response.json", http.body);
  std::string line = "{\"id\":" + ghostane::json::quote(meta.id);
  line += ",\"kind\":" + ghostane::json::quote(meta.kind);
  line += ",\"request\":" + ghostane::json::quote(meta.request_body);
  line += ",\"reference_case\":" + ghostane::json::quote(meta.reference_case);
  line += ",\"dimension\":" + std::to_string(meta.dimension);
  line += ",\"expectation\":" + ghostane::json::quote(meta.expectation);
  line += ",\"http_status\":" + std::to_string(http.status);
  line += ",\"elapsed_ms\":" + std::to_string(http.elapsed_ms);
  line += ",\"response_file\":" + ghostane::json::quote(meta.id + ".response.json");
  line += "}\n";
  std::ofstream out(g_records_path, std::ios::binary | std::ios::app);
  out << line;
}

HttpResult request_http(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body, const RecordMeta *meta = nullptr) {
  const HttpResult http = http_request(port, method, path, body);
  if (meta != nullptr) capture_record(*meta, http);
  return http;
}

std::string single_body(const std::string &text, int dimensions = 0) {
  std::string body = "{\"input\":" + ghostane::json::quote(text);
  if (dimensions > 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  return body;
}

std::string batch_body(const std::vector<std::string> &texts, int dimensions = 0) {
  std::string body = "{\"input\":[";
  for (std::size_t i = 0; i < texts.size(); ++i) {
    if (i != 0) body += ',';
    body += ghostane::json::quote(texts[i]);
  }
  body += "]";
  if (dimensions > 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  return body;
}

// ---------------------------------------------------------------------------
// Response parsing
// ---------------------------------------------------------------------------
struct ItemReply {
  std::vector<double> embedding;
  int64_t index = -1;
  std::string object;
  bool truncated = false;
  bool has_truncated = false;
  int64_t original_tokens = -1;
  int64_t evaluated_tokens = -1;
  int64_t chunks = -1;
};

struct Reply {
  int status = -1;
  bool json_ok = false;
  bool has_error_field = false;
  std::string error;
  std::string raw_body;
  std::string model;
  std::string truncation_policy;
  std::string function;
  std::string normalization;
  bool allow_truncate = false;
  bool has_allow_truncate = false;
  bool truncated = false;
  bool has_truncated = false;
  int64_t context_length = -1;
  int64_t max_context_length = -1;
  int64_t dimensions = -1;
  int64_t bucket_tokens = -1;
  int64_t original_tokens = -1;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  std::vector<ItemReply> items;
};

int64_t int_field(const ghostane::Json *parent, const char *name, int64_t fallback = -1) {
  if (parent == nullptr) return fallback;
  const ghostane::Json *v = parent->find(name);
  if (v == nullptr || !v->is_number()) return fallback;
  const double number = v->as_number();
  if (!std::isfinite(number) || std::floor(number) != number) return fallback;
  return static_cast<int64_t>(number);
}

std::string string_field(const ghostane::Json *parent, const char *name) {
  if (parent == nullptr) return {};
  const ghostane::Json *v = parent->find(name);
  return v != nullptr && v->is_string() ? v->as_string() : std::string();
}

Reply parse_reply(const HttpResult &http) {
  Reply r;
  r.status = http.status;
  r.raw_body = http.body;
  try {
    const ghostane::Json root = ghostane::Json::parse(http.body);
    if (!root.is_object()) return r;
    r.json_ok = true;
    if (const ghostane::Json *e = root.find("error"); e != nullptr && e->is_string()) {
      r.has_error_field = true;
      r.error = e->as_string();
    }
    r.model = string_field(&root, "model");
    r.truncation_policy = string_field(&root, "truncation_policy");
    r.function = string_field(&root, "function");
    r.normalization = string_field(&root, "normalization");
    r.context_length = int_field(&root, "context_length");
    r.max_context_length = int_field(&root, "max_context_length");
    r.dimensions = int_field(&root, "dimensions");
    r.bucket_tokens = int_field(&root, "bucket_tokens");
    r.original_tokens = int_field(&root, "original_tokens");
    if (const ghostane::Json *v = root.find("allow_truncate"); v != nullptr && v->is_bool()) {
      r.has_allow_truncate = true;
      r.allow_truncate = v->as_bool();
    }
    if (const ghostane::Json *v = root.find("truncated"); v != nullptr && v->is_bool()) {
      r.has_truncated = true;
      r.truncated = v->as_bool();
    }
    if (const ghostane::Json *u = root.find("usage"); u != nullptr && u->is_object()) {
      r.prompt_tokens = int_field(u, "prompt_tokens");
      r.total_tokens = int_field(u, "total_tokens");
    }
    if (const ghostane::Json *d = root.find("data"); d != nullptr && d->is_array()) {
      for (const auto &entry : d->as_array()) {
        ItemReply item;
        item.index = int_field(&entry, "index");
        item.object = string_field(&entry, "object");
        item.original_tokens = int_field(&entry, "original_tokens");
        item.evaluated_tokens = int_field(&entry, "evaluated_tokens");
        item.chunks = int_field(&entry, "chunks");
        if (const ghostane::Json *v = entry.find("truncated"); v != nullptr && v->is_bool()) {
          item.has_truncated = true;
          item.truncated = v->as_bool();
        }
        if (const ghostane::Json *e = entry.find("embedding"); e != nullptr && e->is_array()) {
          for (const auto &x : e->as_array()) {
            if (!x.is_number()) {
              r.json_ok = false;
              break;
            }
            item.embedding.push_back(x.as_number());
          }
        }
        r.items.push_back(std::move(item));
      }
    }
  } catch (const std::exception &) {
    r.json_ok = false;
  }
  return r;
}

Reply embed_request(std::uint16_t port, const std::string &id, const std::string &body,
                    const std::string &reference_case, int dimension, const std::string &expectation) {
  RecordMeta meta;
  meta.id = id;
  meta.request_body = body;
  meta.reference_case = reference_case;
  meta.dimension = dimension;
  meta.expectation = expectation;
  const HttpResult http = request_http(port, "POST", "/v1/embeddings", body, &meta);
  return parse_reply(http);
}

void check_props_fields(const Reply &reply, int expected_context, bool expected_allow,
                        const std::string &label) {
  const std::string policy = expected_allow ? "explicit-truncate-to-context-limit" : "reject-overlong";
  check(reply.status == 200 && reply.json_ok, label + " /props is HTTP 200 strict JSON");
  check(reply.context_length == expected_context && reply.max_context_length == 32768 &&
            reply.has_allow_truncate && reply.allow_truncate == expected_allow &&
            reply.truncation_policy == policy && reply.bucket_tokens == 64 &&
            reply.function == "wemm_ane_24l_64" && reply.normalization == "bf16_prefix",
        label + " /props reports context_length=" + std::to_string(expected_context) +
            ", max_context_length=32768, allow_truncate=" + (expected_allow ? "true" : "false") +
            ", truncation_policy=" + policy + ", real 64-token chunks and bf16_prefix");
}

void check_single_embedding(const std::string &label, const Reply &reply, const RefCase &ref,
                            int dimension, int expected_context, int expected_max, bool expected_allow,
                            int expected_original, int expected_evaluated, bool expected_truncated,
                            int expected_chunks) {
  const std::string policy = expected_allow ? "explicit-truncate-to-context-limit" : "reject-overlong";
  check(reply.status == 200 && reply.json_ok && !reply.has_error_field,
        label + ": HTTP 200 strict JSON without error");
  if (reply.status != 200 || !reply.json_ok || reply.items.size() != 1) {
    std::printf("  body: %.500s\n", reply.raw_body.c_str());
    return;
  }
  const ItemReply &item = reply.items[0];
  const std::vector<double> &values = item.embedding;
  const double norm = l2_norm(values);
  const double cos = cosine(values, ref.vectors.at(dimension));
  check(values.size() == static_cast<std::size_t>(dimension) && all_finite(values),
        label + ": data[0].embedding has " + std::to_string(dimension) + " finite values");
  check(bf16_representable(values), label + ": embedding components follow bf16_prefix output");
  check(std::fabs(norm - 1.0) <= 0.005,
        label + ": bf16_prefix L2 norm within 0.005 (norm=" + std::to_string(norm) + ")");
  check(cos >= 0.999, label + ": cosine vs official PyTorch FP32 >= 0.999 (got " +
                          std::to_string(cos) + ")");
  check(item.index == 0 && item.object == "embedding" && reply.model == "wemm-embedding-omni-0.9b" &&
            reply.dimensions == dimension && reply.normalization == "bf16_prefix",
        label + ": model/object/index/dimension/normalization fields match");
  check(reply.context_length == expected_context && reply.max_context_length == expected_max &&
            reply.has_allow_truncate && reply.allow_truncate == expected_allow &&
            reply.truncation_policy == policy,
        label + ": response exposes context_limit/max_context/allow_truncate/truncation_policy");
  check(reply.function == "wemm_ane_24l_64" && reply.bucket_tokens == 64,
        label + ": response exposes the real 64-token chunk kernel contract");
  check(reply.prompt_tokens == expected_evaluated && reply.total_tokens == expected_evaluated,
        label + ": usage.prompt_tokens/total_tokens report actually evaluated tokens " +
            std::to_string(expected_evaluated));
  check(reply.has_truncated && reply.truncated == expected_truncated &&
            reply.original_tokens == expected_original,
        label + ": top-level truncated/original_tokens reflect the real token budget");
  check(item.has_truncated && item.truncated == expected_truncated &&
            item.original_tokens == expected_original && item.evaluated_tokens == expected_evaluated &&
            item.chunks == expected_chunks,
        label + ": data[0] exposes truncated/original_tokens/evaluated_tokens/chunks=" +
            std::to_string(expected_chunks));
  std::printf("  %s dim=%d tokens=%d/%d chunks=%d cosine=%.9f norm=%.6f\n", label.c_str(), dimension,
              expected_evaluated, expected_original, expected_chunks, cos, norm);
}

void check_batch_items(const std::string &label, const Reply &reply,
                       const std::vector<std::pair<const RefCase *, int>> &refs, int dimension,
                       int expected_context, int expected_max, bool expected_allow,
                       const std::vector<std::array<int, 4>> &expect) {
  // expect row: original, evaluated, truncated(bool), chunks
  const std::string policy = expected_allow ? "explicit-truncate-to-context-limit" : "reject-overlong";
  check(reply.status == 200 && reply.json_ok && !reply.has_error_field,
        label + ": HTTP 200 strict JSON without error");
  if (reply.status != 200 || !reply.json_ok) {
    std::printf("  body: %.500s\n", reply.raw_body.c_str());
    return;
  }
  check(reply.items.size() == refs.size(), label + ": response has one vector per input item");
  int64_t total = 0;
  for (const auto &e : expect) total += e[1];
  check(reply.context_length == expected_context && reply.max_context_length == expected_max &&
            reply.has_allow_truncate && reply.allow_truncate == expected_allow &&
            reply.truncation_policy == policy,
        label + ": batch response exposes context_limit/max_context/allow_truncate/policy");
  check(reply.prompt_tokens == total && reply.total_tokens == total,
        label + ": batch usage sums actually evaluated tokens (" + std::to_string(total) + ")");
  if (reply.items.size() != refs.size()) return;
  for (std::size_t i = 0; i < refs.size(); ++i) {
    const ItemReply &item = reply.items[i];
    const RefCase &ref = *refs[i].first;
    const int dim = refs[i].second;
    const auto &e = expect[i];
    const double cos = cosine(item.embedding, ref.vectors.at(dim));
    check(item.index == static_cast<int64_t>(i) && item.object == "embedding" &&
              item.embedding.size() == static_cast<std::size_t>(dimension) && all_finite(item.embedding),
          label + " item " + std::to_string(i) + ": ordered finite " + std::to_string(dimension) +
              "-d vector");
    check(cos >= 0.999, label + " item " + std::to_string(i) +
                            ": cosine vs official reference >= 0.999 (got " + std::to_string(cos) + ")");
    check(item.has_truncated && item.truncated == (e[2] != 0) &&
              item.original_tokens == e[0] && item.evaluated_tokens == e[1] && item.chunks == e[3] &&
              std::fabs(l2_norm(item.embedding) - 1.0) <= 0.005,
          label + " item " + std::to_string(i) +
              ": independent truncation/original/evaluated/chunks and bf16 norm metadata");
    std::printf("  %s item=%zu case=%s dim=%d evaluated=%d original=%d chunks=%d cosine=%.9f\n",
                label.c_str(), i, ref.id.c_str(), dim, e[1], e[0], e[3], cos);
  }
}

void check_baseline_identical(const std::string &label, std::uint16_t port,
                              const std::string &baseline_raw, int expected_context, bool allow_flag,
                              const std::string &id) {
  RecordMeta meta;
  meta.id = id;
  meta.request_body = single_body("hello world");
  meta.expectation = "same baseline response after long requests/rejections; no state contamination";
  const HttpResult http = request_http(port, "POST", "/v1/embeddings", meta.request_body, &meta);
  check(http.status == 200 && http.body == baseline_raw,
        label + ": valid short baseline request recovers byte-identical after long requests/rejections");
  (void)expected_context;
  (void)allow_flag;
}

// ---------------------------------------------------------------------------
// CLI / startup validation
// ---------------------------------------------------------------------------
struct RunResult {
  int exit_code = -1;
  bool timed_out = false;
  std::string stdout_text;
  std::string stderr_text;
};

RunResult run_process(const std::string &exe, const std::vector<std::string> &args, int timeout_ms) {
  RunResult result;
  const std::string dir = make_temp_dir("ghostane-t24-run");
  const std::string out_path = dir + "/out";
  const std::string err_path = dir + "/err";
  const pid_t pid = ::fork();
  if (pid == 0) {
    ::unsetenv("GHOSTANE_ANE_LIBRARY_PATH");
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
    std::vector<char *> av;
    for (auto &v : storage) av.push_back(v.data());
    av.push_back(nullptr);
    ::execv(exe.c_str(), av.data());
    ::_exit(127);
  }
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
    ::usleep(20000);
    waited += 20;
  }
  if (!result.timed_out) {
    if (WIFEXITED(status)) result.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) result.exit_code = 128 + WTERMSIG(status);
  }
  result.stdout_text = read_file(out_path);
  result.stderr_text = read_file(err_path);
  remove_tree(dir);
  return result;
}

void test_cli(const std::string &exe, const std::string &model_dir) {
  std::printf("\n[CLI: T24 long-context options and startup validation]\n");
  const RunResult help = run_process(exe, {"--help"}, 10000);
  check(help.exit_code == 0 && has(help.stdout_text, "32768") &&
            has(help.stdout_text, "64-token") && has(help.stdout_text, "chunks") &&
            has(help.stdout_text, "--allow-truncate"),
        "--help lists WeMM 32768 maximum, stateful 64-token chunks and truncation policy");
  const RunResult too_high = run_process(exe, {"-m", model_dir, "-c", "32769"}, 10000);
  check(too_high.exit_code == 2 && has(too_high.stderr_text, "ctx-size") &&
            has(too_high.stderr_text, "32768"),
        "-c 32769 is rejected as usage error 2 naming the 0-32768 range");
  const RunResult too_small = run_process(exe, {"-m", model_dir, "-c", "4"}, 30000);
  check(too_small.exit_code != 0 && has(too_small.stderr_text, "template") &&
            has(too_small.stderr_text, "minimum") && has(too_small.stderr_text, "5"),
        "-c 4 is rejected at WeMM load before serving, naming the 5-token native template minimum");
  const RunResult too_small_trunc = run_process(
      exe, {"-m", model_dir, "-c", "4", "--allow-truncate"}, 30000);
  check(too_small_trunc.exit_code != 0 && has(too_small_trunc.stderr_text, "template"),
        "-c 4 --allow-truncate still rejects: protected template tokens cannot be truncated");
  std::printf("  help exit=%d; -c32769 exit=%d; -c4 exit=%d; -c4+allow exit=%d\n", help.exit_code,
              too_high.exit_code, too_small.exit_code, too_small_trunc.exit_code);
}

void capture_props(std::uint16_t port, const std::string &id, const std::string &path,
                   std::string *out_body) {
  RecordMeta meta;
  meta.id = id;
  meta.kind = "props";
  meta.request_body = path;
  meta.expectation = "HTTP 200 JSON capability document with real WeMM long-context and truncation fields";
  const HttpResult http = request_http(port, "GET", path, "", &meta);
  if (out_body != nullptr) *out_body = http.body;
}

void test_default_service(const std::string &exe, const std::string &model_dir,
                          const std::string &tmp_dir, const std::string &cache_dir,
                          const References &refs) {
  std::printf("\n[Service A: default -c 0 -> 32768, reject-overlong; exact lengths x MRL, batches, rejections]\n");
  Service service = spawn_service(exe, model_dir, tmp_dir, cache_dir, {}, "A");
  long long ready_ms = 0;
  const bool ready = wait_ready(service, 180000, &ready_ms);
  check(ready, "Service A becomes ready on /health 200 ok");
  if (!ready) {
    cleanup_service(service);
    return;
  }
  std::printf("  ready_ms=%lld port=%u pid=%d\n", ready_ms, service.port, static_cast<int>(service.pid));

  std::string props_body, models_body;
  capture_props(service.port, "A-props", "/props", &props_body);
  capture_props(service.port, "A-models", "/v1/models", &models_body);
  check_props_fields(parse_reply(HttpResult{true, 200, props_body, props_body, 0.0}), 32768, false, "Service A");
  const HttpResult models_http = http_request(service.port, "GET", "/v1/models", "");
  check(models_http.status == 200 && models_http.body == "{\"object\":\"list\",\"data\":[" + props_body + "]}",
        "Service A /v1/models wraps the identical long-context capability document");

  const char *base_name = "hello world";
  RecordMeta base_meta;
  base_meta.id = "A-baseline-before";
  base_meta.request_body = single_body(base_name);
  base_meta.expectation = "valid short baseline before long-context requests";
  const HttpResult base_http = request_http(service.port, "POST", "/v1/embeddings",
                                            base_meta.request_body, &base_meta);
  const Reply baseline = parse_reply(base_http);
  check(baseline.status == 200 && baseline.json_ok && baseline.items.size() == 1 &&
            baseline.items[0].embedding.size() == 1024 && all_finite(baseline.items[0].embedding),
        "Service A short baseline hello world returns a finite 1024-d vector");
  const std::string baseline_raw = base_http.body;

  const std::vector<int> lengths = {64, 65, 512, 2048, 8192, 32768};
  for (const int length : lengths) {
    const std::string case_id = "text-" + std::to_string(length);
    const RefCase &ref = refs.cases.at(case_id);
    // Complete long-sequence x MRL cross-product: every length 64..32768 at
    // native 1024-d and all supported MRL prefixes 64/128/256/512.
    const std::vector<int> dims = {1024, 64, 128, 256, 512};
    for (const int dim : dims) {
      const int request_dim = dim == 1024 ? 0 : dim;
      const std::string id = "A-" + case_id + "-d" + std::to_string(dim);
      const Reply reply = embed_request(
          service.port, id, single_body(ref.text, request_dim), case_id, dim,
          "HTTP 200; evaluated=" + std::to_string(length) + ", chunks=" +
              std::to_string((length + 63) / 64) + ", cosine vs official >= 0.999");
      check_single_embedding("Service A " + case_id, reply, ref, dim, 32768, 32768, false,
                             length, length, false, (length + 63) / 64);
    }
    check_baseline_identical("Service A after " + case_id, service.port, baseline_raw, 32768, false,
                             "A-baseline-after-" + case_id);
  }

  // Mixed-length batch at MRL dimension 64: independent fresh state per item.
  {
    const std::vector<std::string> texts = {
        refs.cases.at("text-64").text, refs.cases.at("text-65").text,
        refs.cases.at("text-2048").text, refs.cases.at("text-65").text,
        refs.cases.at("text-512").text};
    const std::vector<std::pair<const RefCase *, int>> batch_refs = {
        {&refs.cases.at("text-64"), 64}, {&refs.cases.at("text-65"), 64},
        {&refs.cases.at("text-2048"), 64}, {&refs.cases.at("text-65"), 64},
        {&refs.cases.at("text-512"), 64}};
    const std::vector<std::array<int, 4>> expect = {{64, 64, 0, 1}, {65, 65, 0, 2},
                                                    {2048, 2048, 0, 32}, {65, 65, 0, 2},
                                                    {512, 512, 0, 8}};
    const std::string id = "A-batch-mixed-mrl64";
    const Reply reply = embed_request(service.port, id, batch_body(texts, 64), "", 64,
                                      "HTTP 200; ordered 5 independent vectors at MRL 64");
    check_batch_items("Service A mixed batch", reply, batch_refs, 64, 32768, 32768, false, expect);
    check_baseline_identical("Service A after mixed batch", service.port, baseline_raw, 32768, false,
                             "A-baseline-after-batch");
  }

  // Default reject-overlong: 32769 tokens > 32768; no partial or silent truncation.
  {
    const RefCase &over = refs.cases.at("text-32769-truncated-32768");
    const std::string id = "A-overlong-32769-single";
    const Reply reply = embed_request(service.port, id, single_body(over.text), "", 0,
                                      "HTTP 400 error naming tokens 32769, limit 32768, --allow-truncate; no data");
    check(reply.status == 400 && reply.json_ok && reply.has_error_field &&
              has(reply.error, "too long") && has(reply.error, "32769") &&
              has(reply.error, "32768") && has(reply.error, "--allow-truncate") &&
              !has(reply.raw_body, "\"data\""),
          "Service A overlong 32769 tokens rejected HTTP 400 naming real count, 32768 limit and --allow-truncate; no partial data");
    std::printf("  overlong error: %s\n", reply.error.c_str());
    const std::string batch_id = "A-overlong-32769-batch";
    const Reply batch = embed_request(
        service.port, batch_id, batch_body({refs.cases.at("text-64").text, over.text,
                                            refs.cases.at("text-65").text}), "", 0,
        "HTTP 400 batch element at index 1 naming 32769/32768/--allow-truncate; no partial data");
    check(batch.status == 400 && batch.json_ok && batch.has_error_field &&
              has(batch.error, "batch element at index 1") && has(batch.error, "too long") &&
              has(batch.error, "32769") && has(batch.error, "32768") &&
              has(batch.error, "--allow-truncate") && !has(batch.raw_body, "\"data\""),
          "Service A overlong batch element at index 1 rejects whole batch 400 with no partial data");
    check_baseline_identical("Service A after overlong rejections", service.port, baseline_raw, 32768,
                             false, "A-baseline-after-rejections");
  }

  capture_service_log(service, "A");
  const int status = stop_service(service);
  check(exited_ok(status), "Service A shuts down cleanly on SIGTERM (exit 0)");
  const std::string log = read_file(service.output_path);
  check(has(log, "wemm text context: context_length=32768 tokens max_context_length=32768 tokens "
                 "chunk_tokens=64 allow_truncate=false truncation_policy=reject-overlong"),
        "Service A startup log records context_length=32768 max_context_length=32768 allow_truncate=false");
  check(has(log, "chunks=512 truncated=false original_tokens=32768 context_limit=32768 chunk_tokens=64"),
        "Service A log records 512 stateful chunks for the 32768-token text request");
  check(has(log, "wemm request rejected: tokens=32769 limit=32768 allow_truncate=false"),
        "Service A log records overlong rejection with real 32769 count and 32768 limit");
  cleanup_service(service);
}

void test_truncate_512_service(const std::string &exe, const std::string &model_dir,
                               const std::string &tmp_dir, const std::string &cache_dir,
                               const References &refs) {
  std::printf("\n[Service B: explicit -c 512 --allow-truncate; exact vs truncated, MRL, batch]\n");
  Service service = spawn_service(exe, model_dir, tmp_dir, cache_dir, {"-c", "512", "--allow-truncate"}, "B");
  long long ready_ms = 0;
  const bool ready = wait_ready(service, 180000, &ready_ms);
  check(ready, "Service B (-c 512 --allow-truncate) becomes ready");
  if (!ready) {
    cleanup_service(service);
    return;
  }
  std::printf("  ready_ms=%lld port=%u pid=%d\n", ready_ms, service.port, static_cast<int>(service.pid));
  std::string props_body;
  capture_props(service.port, "B-props", "/props", &props_body);
  check_props_fields(parse_reply(HttpResult{true, 200, props_body, props_body, 0.0}), 512, true, "Service B");

  RecordMeta meta;
  meta.id = "B-baseline-before";
  meta.request_body = single_body("hello world");
  meta.expectation = "valid short baseline before truncating requests";
  const HttpResult base_http = request_http(service.port, "POST", "/v1/embeddings", meta.request_body, &meta);
  const std::string baseline_raw = base_http.body;

  {
    const RefCase &ref = refs.cases.at("text-512");
    const Reply r = embed_request(service.port, "B-text-512-d1024", single_body(ref.text), "text-512", 1024,
                                  "within context 512: unchanged truncated=false, 8 chunks");
    check_single_embedding("Service B text-512", r, ref, 1024, 512, 32768, true, 512, 512, false, 8);
  }
  {
    const RefCase &ref = refs.cases.at("text-2048-truncated-512");
    const RefCase &source = refs.cases.at("text-2048");
    const Reply r = embed_request(service.port, "B-text-2048-truncated-512-d1024", single_body(source.text),
                                  "text-2048-truncated-512", 1024,
                                  "original 2048 > 512: truncated=true, evaluated 512, 8 chunks");
    check_single_embedding("Service B text-2048->512", r, ref, 1024, 512, 32768, true, 2048, 512, true, 8);
    const Reply mrl = embed_request(service.port, "B-text-2048-truncated-512-d64", single_body(source.text, 64),
                                    "text-2048-truncated-512", 64,
                                    "MRL 64 of explicitly truncated text: original 2048/evaluated 512");
    check_single_embedding("Service B text-2048->512 MRL64", mrl, ref, 64, 512, 32768, true, 2048, 512, true, 8);
  }
  // Larger inputs share the deterministic prefix and truncate to the same
  // evaluated official token sequence (text-2048-truncated-512).
  for (const int original : {8192, 32768}) {
    const std::string source_id = "text-" + std::to_string(original);
    const RefCase &ref = refs.cases.at("text-2048-truncated-512");
    const Reply r = embed_request(service.port,
                                  "B-text-" + std::to_string(original) + "-truncated-512",
                                  single_body(refs.cases.at(source_id).text),
                                  "text-2048-truncated-512", 1024,
                                  "original " + std::to_string(original) +
                                      " > 512: truncated=true, evaluated 512, 8 chunks");
    check_single_embedding("Service B " + source_id + "->512", r, ref, 1024, 512, 32768, true,
                           original, 512, true, 8);
  }
  {
    const std::vector<std::string> texts = {
        refs.cases.at("text-65").text, refs.cases.at("text-2048").text,
        refs.cases.at("text-512").text, refs.cases.at("text-32768").text};
    const std::vector<std::pair<const RefCase *, int>> batch_refs = {
        {&refs.cases.at("text-65"), 1024},
        {&refs.cases.at("text-2048-truncated-512"), 1024},
        {&refs.cases.at("text-512"), 1024},
        {&refs.cases.at("text-2048-truncated-512"), 1024}};
    const std::vector<std::array<int, 4>> expect = {{65, 65, 0, 2}, {2048, 512, 1, 8},
                                                    {512, 512, 0, 8}, {32768, 512, 1, 8}};
    const Reply batch = embed_request(service.port, "B-batch-mixed-truncation",
                                      batch_body(texts), "", 1024,
                                      "HTTP 200; per-item truncation flags independent; usage sums evaluated only");
    check_batch_items("Service B mixed truncation batch", batch, batch_refs, 1024, 512, 32768, true,
                      expect);
    check_baseline_identical("Service B after truncating batch", service.port, baseline_raw, 512, true,
                             "B-baseline-after-batch");
  }
  capture_service_log(service, "B");
  const int status = stop_service(service);
  check(exited_ok(status), "Service B shuts down cleanly on SIGTERM (exit 0)");
  const std::string log = read_file(service.output_path);
  check(has(log, "wemm text context: context_length=512 tokens max_context_length=32768 tokens "
                 "chunk_tokens=64 allow_truncate=true truncation_policy=explicit-truncate-to-context-limit"),
        "Service B startup log records explicit 512 context and allow_truncate=true");
  check(has(log, "wemm request ok: tokens=512 dim=1024 ane_layers=24 ane_kernels=768 ") &&
            has(log, "chunks=8 truncated=true original_tokens=2048 context_limit=512 chunk_tokens=64"),
        "Service B log records truncated request metadata: evaluated 512, original 2048, chunks 8");
  cleanup_service(service);
}

void test_truncate_max_service(const std::string &exe, const std::string &model_dir,
                               const std::string &tmp_dir, const std::string &cache_dir,
                               const References &refs) {
  std::printf("\n[Service C: default -c 0 (32768) + --allow-truncate; overlong 32769 -> 32768]\n");
  Service service = spawn_service(exe, model_dir, tmp_dir, cache_dir, {"--allow-truncate"}, "C");
  long long ready_ms = 0;
  const bool ready = wait_ready(service, 180000, &ready_ms);
  check(ready, "Service C (default context 32768 + --allow-truncate) becomes ready");
  if (!ready) {
    cleanup_service(service);
    return;
  }
  std::printf("  ready_ms=%lld port=%u pid=%d\n", ready_ms, service.port, static_cast<int>(service.pid));
  std::string props_body;
  capture_props(service.port, "C-props", "/props", &props_body);
  check_props_fields(parse_reply(HttpResult{true, 200, props_body, props_body, 0.0}), 32768, true, "Service C");

  RecordMeta meta;
  meta.id = "C-baseline-before";
  meta.request_body = single_body("hello world");
  meta.expectation = "valid short baseline before max-context truncated request";
  const HttpResult base_http = request_http(service.port, "POST", "/v1/embeddings", meta.request_body, &meta);
  const std::string baseline_raw = base_http.body;

  {
    const RefCase &over = refs.cases.at("text-32769-truncated-32768");
    const RefCase &expected_ref = refs.cases.at("text-32768");
    const Reply r = embed_request(service.port, "C-text-32769-truncated-32768-d1024", single_body(over.text),
                                  "text-32769-truncated-32768", 1024,
                                  "original 32769 > 32768 with --allow-truncate: evaluated 32768, 512 chunks, official equivalence to text-32768");
    check_single_embedding("Service C text-32769->32768", r, expected_ref, 1024, 32768, 32768, true,
                           32769, 32768, true, 512);
    // Also verify the explicit alias vector equals the saved alias entry.
    check(cosine(r.items.empty() ? std::vector<double>{} : r.items[0].embedding,
                 over.vectors.at(1024)) >= 0.999,
          "Service C truncated-max vector matches the official vector alias for text-32769-truncated-32768");
  }
  {
    const RefCase &ref = refs.cases.at("text-65");
    const Reply r = embed_request(service.port, "C-text-65-d1024", single_body(ref.text), "text-65", 1024,
                                  "within context with --allow-truncate: unchanged truncated=false");
    check_single_embedding("Service C text-65 unchanged", r, ref, 1024, 32768, 32768, true, 65, 65, false, 2);
  }
  check_baseline_identical("Service C after max truncation", service.port, baseline_raw, 32768, true,
                           "C-baseline-after");
  capture_service_log(service, "C");
  const int status = stop_service(service);
  check(exited_ok(status), "Service C shuts down cleanly on SIGTERM (exit 0)");
  const std::string log = read_file(service.output_path);
  check(has(log, "wemm text context: context_length=32768 tokens max_context_length=32768 tokens "
                 "chunk_tokens=64 allow_truncate=true truncation_policy=explicit-truncate-to-context-limit"),
        "Service C startup log records default 32768 with allow_truncate=true");
  check(has(log, "chunks=512 truncated=true original_tokens=32769 context_limit=32768 chunk_tokens=64"),
        "Service C log records 32769->32768 truncation across 512 stateful chunks");
  cleanup_service(service);
}

void test_truncate_64_service(const std::string &exe, const std::string &model_dir,
                              const std::string &tmp_dir, const std::string &cache_dir,
                              const References &refs) {
  std::printf("\n[Service D: -c 64 --allow-truncate; 64-token chunk boundary truncation]\n");
  Service service = spawn_service(exe, model_dir, tmp_dir, cache_dir, {"-c", "64", "--allow-truncate"}, "D");
  long long ready_ms = 0;
  const bool ready = wait_ready(service, 180000, &ready_ms);
  check(ready, "Service D (-c 64 --allow-truncate) becomes ready");
  if (!ready) {
    cleanup_service(service);
    return;
  }
  std::printf("  ready_ms=%lld port=%u pid=%d\n", ready_ms, service.port, static_cast<int>(service.pid));
  std::string props_body;
  capture_props(service.port, "D-props", "/props", &props_body);
  check_props_fields(parse_reply(HttpResult{true, 200, props_body, props_body, 0.0}), 64, true, "Service D");
  {
    const RefCase &ref = refs.cases.at("text-65-truncated-64");
    const Reply r = embed_request(service.port, "D-text-65-truncated-64-d1024",
                                  single_body(refs.cases.at("text-65").text),
                                  "text-65-truncated-64", 1024,
                                  "original 65 > 64 with --allow-truncate: evaluated 64, 1 chunk, protected suffix");
    check_single_embedding("Service D text-65->64", r, ref, 1024, 64, 32768, true, 65, 64, true, 1);
  }
  {
    const RefCase &ref = refs.cases.at("text-64");
    const Reply r = embed_request(service.port, "D-text-64-exact-d1024", single_body(ref.text), "text-64", 1024,
                                  "exact 64 tokens unchanged: truncated=false, 1 chunk");
    check_single_embedding("Service D text-64 exact", r, ref, 1024, 64, 32768, true, 64, 64, false, 1);
    const std::vector<std::string> texts = {refs.cases.at("text-65").text, refs.cases.at("text-64").text};
    const std::vector<std::pair<const RefCase *, int>> batch_refs = {
        {&refs.cases.at("text-65-truncated-64"), 1024}, {&refs.cases.at("text-64"), 1024}};
    const std::vector<std::array<int, 4>> expect = {{65, 64, 1, 1}, {64, 64, 0, 1}};
    const Reply batch = embed_request(service.port, "D-batch-64-boundary", batch_body(texts), "", 1024,
                                      "64-token boundary batch: item0 truncated 65->64, item1 exact unchanged");
    check_batch_items("Service D boundary batch", batch, batch_refs, 1024, 64, 32768, true, expect);
  }
  capture_service_log(service, "D");
  const int status = stop_service(service);
  check(exited_ok(status), "Service D shuts down cleanly on SIGTERM (exit 0)");
  const std::string log = read_file(service.output_path);
  check(has(log, "wemm request ok: tokens=64 dim=1024 ane_layers=24 ane_kernels=96 ") &&
            has(log, "chunks=1 truncated=true original_tokens=65 context_limit=64 chunk_tokens=64"),
        "Service D log records 65->64 truncation in one short-bucket chunk (96 ANE evaluations)");
  cleanup_service(service);
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4) {
    std::fprintf(stderr, "usage: wemm_long_context_blackbox_tests <exe> <model-dir> <t24-reference-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string reference_dir = argv[3];
  const std::string cache_arg = argc > 4 ? argv[4] : "";
  if (const char *evidence = std::getenv("GHOSTANE_T24_EVIDENCE_DIR");
      evidence != nullptr && *evidence != '\0') {
    g_evidence_dir = evidence;
    std::error_code ec;
    std::filesystem::create_directories(g_evidence_dir, ec);
    g_records_path = g_evidence_dir + "/records.jsonl";
    std::ofstream clear(g_records_path, std::ios::binary | std::ios::trunc);
  }
  if (::access(exe.c_str(), X_OK) != 0 || ::access((model_dir + "/config.json").c_str(), R_OK) != 0 ||
      ::access((reference_dir + "/manifest.json").c_str(), R_OK) != 0) {
    std::printf("\nSKIP real-model T24 checks: exe/model/reference not found (%s, %s, %s)\n", exe.c_str(),
                model_dir.c_str(), reference_dir.c_str());
    return 77;
  }
  References refs;
  if (!load_references(reference_dir, &refs)) return 2;
  const std::string temp_root = make_temp_dir("ghostane-t24-blackbox");
  const std::string service_tmp = temp_root + "/tmp";
  std::filesystem::create_directories(service_tmp);
  const std::string cache_dir = cache_arg.empty() ? temp_root + "/cache" : cache_arg;

  test_cli(exe, model_dir);
  test_default_service(exe, model_dir, service_tmp, cache_dir, refs);
  test_truncate_512_service(exe, model_dir, service_tmp, cache_dir, refs);
  test_truncate_max_service(exe, model_dir, service_tmp, cache_dir, refs);
  test_truncate_64_service(exe, model_dir, service_tmp, cache_dir, refs);

  remove_tree(temp_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
