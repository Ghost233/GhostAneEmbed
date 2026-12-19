// Black-box acceptance tests for T33: ordered messages and nested message batches
// (text segments first). Drives the real ghost-ane-embed process over its public
// CLI and HTTP interface against the read-only EmbeddingGemma 2 Core ML package
// and pinned official google/embeddinggemma-2 PyTorch reference vectors.
// Every case records input, expected and actual results. Optional flags save the
// evidence JSON, raw service log and /metrics snapshots under docs/evidence/t33-*.
// The service is started with explicit -c 64 so the official 77-token overflow
// input exercises real backend rejection without relying on the default context.

#include <arpa/inet.h>
#include <fcntl.h>
#include <libproc.h>
#include <netinet/in.h>
#include <poll.h>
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
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "json.h"
#include "json_dom.h"

extern char **environ;

namespace {

using J = ghostane::Json;
using Clock = std::chrono::steady_clock;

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

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t08-test-XXXXXX";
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

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
  const bool ok = out.good();
  out.close();
  return ok;
}

void make_dirs(const std::string &path) {
  std::string current;
  for (const char c : path) {
    current.push_back(c);
    if (c == '/' && current.size() > 1) ::mkdir(current.c_str(), 0700);
  }
  ::mkdir(current.c_str(), 0700);
}

std::string iso8601_utc() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  ::gmtime_r(&now, &utc);
  char buffer[64];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return buffer;
}

struct Child {
  pid_t pid = -1;
  std::string output_path;
};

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
  std::vector<char *> envp;
  std::vector<std::string> env_storage = env;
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

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }
int exit_code(int status) { return WIFEXITED(status) ? WEXITSTATUS(status) : -1; }

int stop_child(Child &child) {
  if (child.pid <= 0) return -1;
  ::kill(child.pid, SIGTERM);
  const int status = wait_for_exit(child.pid, 15000);
  child.pid = -1;
  return status;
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
  timeval timeout{30, 0};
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
    char buffer[16384];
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
  if (a.size() != b.size()) return 1e300;
  double out = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) out = std::max(out, std::fabs(a[i] - b[i]));
  return out;
}

bool finite_values(const std::vector<double> &v) {
  for (double x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

struct ReferenceCase {
  std::string id;
  std::string input;
  std::vector<int64_t> token_ids;
  std::vector<double> embedding;
};

struct Reference {
  std::vector<ReferenceCase> cases;
  std::string model_id;
  std::string revision;
  std::string reference_profile;
  double cosine_min = 0.999;
  std::string overflow_input;
  int64_t overflow_token_count = -1;
};

bool load_reference(const std::string &reference_dir, Reference *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/cases.json"), &error);
  if (!root.has_value()) {
    std::printf("FAIL cases.json does not parse: %s\n", error.c_str());
    return false;
  }
  const auto *model = root->find("model");
  const auto *ref = root->find("reference");
  const auto *cases = root->find("cases");
  if (!model || !ref || !cases || cases->type != ghostane::json::Value::Type::Array) return false;
  out->model_id = model->find("id") ? model->find("id")->string : "";
  out->revision = model->find("revision") ? model->find("revision")->string : "";
  out->reference_profile = ref->find("profile") ? ref->find("profile")->string : "";
  if (const auto *th = ref->find("cosine_min")) out->cosine_min = th->number;
  if (const auto *overflow = root->find("overflow")) {
    if (const auto *input = overflow->find("input"); input && input->type == ghostane::json::Value::Type::String) {
      out->overflow_input = input->string;
    }
    if (const auto *count = overflow->find("token_count"); count && count->number_is_integer) {
      out->overflow_token_count = count->integer;
    }
  }
  for (const auto &item : cases->array) {
    ReferenceCase c;
    c.id = item.find("id")->string;
    c.input = item.find("input")->string;
    bool ok = false;
    c.embedding = json_numbers(*item.find("embedding"), &ok);
    if (!ok) return false;
    const auto *ids = item.find("token_ids");
    if (!ids || ids->type != ghostane::json::Value::Type::Array) return false;
    for (const auto &id : ids->array) {
      if (id.type != ghostane::json::Value::Type::Number || !id.number_is_integer) return false;
      c.token_ids.push_back(id.integer);
    }
    out->cases.push_back(std::move(c));
  }
  return !out->cases.empty();
}

struct EmbedEntry {
  bool valid = false;
  int64_t index = -1;
  std::string object;
  bool has_encoding_format_field = false;
  std::vector<double> embedding;
};

struct EmbedReply {
  int status = 0;
  std::string raw;
  bool json_ok = false;
  bool has_data_field = false;
  bool has_error_field = false;
  std::string error;
  std::string model;
  std::string object;
  std::string normalization;
  std::string index_signature;
  int64_t dimensions = -1;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  std::vector<EmbedEntry> entries;
};

EmbedReply parse_embedding_reply(const HttpResult &http) {
  EmbedReply reply;
  reply.status = http.status;
  reply.raw = http.body;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root.has_value()) return reply;
  reply.json_ok = true;
  if (const auto *e = root->find("error"); e && e->type == ghostane::json::Value::Type::String) {
    reply.has_error_field = true;
    reply.error = e->string;
  }
  if (const auto *model = root->find("model"); model && model->type == ghostane::json::Value::Type::String) {
    reply.model = model->string;
  }
  if (const auto *obj = root->find("object"); obj && obj->type == ghostane::json::Value::Type::String) {
    reply.object = obj->string;
  }
  if (const auto *n = root->find("normalization"); n && n->type == ghostane::json::Value::Type::String) {
    reply.normalization = n->string;
  }
  if (const auto *sig = root->find("index_signature"); sig && sig->type == ghostane::json::Value::Type::String) {
    reply.index_signature = sig->string;
  }
  if (const auto *dims = root->find("dimensions"); dims && dims->number_is_integer) reply.dimensions = dims->integer;
  if (const auto *usage = root->find("usage"); usage && usage->type == ghostane::json::Value::Type::Object) {
    if (const auto *p = usage->find("prompt_tokens"); p && p->number_is_integer) reply.prompt_tokens = p->integer;
    if (const auto *t = usage->find("total_tokens"); t && t->number_is_integer) reply.total_tokens = t->integer;
  }
  if (const auto *data = root->find("data"); data && data->type == ghostane::json::Value::Type::Array) {
    reply.has_data_field = true;
    for (const auto &entry : data->array) {
      EmbedEntry e;
      e.valid = entry.type == ghostane::json::Value::Type::Object;
      if (const auto *index = entry.find("index"); index && index->number_is_integer) e.index = index->integer;
      if (const auto *obj = entry.find("object"); obj && obj->type == ghostane::json::Value::Type::String) {
        e.object = obj->string;
      }
      e.has_encoding_format_field = entry.find("encoding_format") != nullptr;
      if (const auto *emb = entry.find("embedding"); emb) {
        bool numbers_ok = false;
        e.embedding = json_numbers(*emb, &numbers_ok);
        e.valid = e.valid && numbers_ok;
      } else {
        e.valid = false;
      }
      reply.entries.push_back(std::move(e));
    }
  }
  return reply;
}

EmbedReply request_embedding(std::uint16_t port, const std::string &body) {
  return parse_embedding_reply(post_json(port, "/v1/embeddings", body));
}

std::string batch_body(const std::vector<std::string> &inputs, int64_t dimensions = -1,
                       const std::string &extra = "") {
  std::string body = "{\"input\":[";
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (i != 0) body.push_back(',');
    body += ghostane::json::quote(inputs[i]);
  }
  body += "]";
  if (dimensions >= 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += extra + "}";
  return body;
}

std::string single_body(const std::string &input, int64_t dimensions = -1) {
  std::string body = "{\"input\":" + ghostane::json::quote(input);
  if (dimensions >= 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  return body;
}

constexpr const char *kSignature768 =
    "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403";
constexpr const char *kSignature128 =
    "93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283";

void record_case(J *cases, const std::string &id, J input, J expected, J actual, bool pass) {
  J entry = J::object();
  entry.set("id", J(id));
  entry.set("input", std::move(input));
  entry.set("expected", std::move(expected));
  entry.set("actual", std::move(actual));
  entry.set("verdict", J(pass ? "PASS" : "FAIL"));
  cases->push(std::move(entry));
  check(pass, id + " (input/expected/actual recorded in evidence)");
}

struct Service {
  Child child;
  std::uint16_t port = 0;
  std::string model_dir;
  std::string cache_dir;
  std::string home_dir;
  std::string tmp_dir;
};

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir) {
  Service service;
  service.model_dir = model_dir;
  service.cache_dir = cache_dir;
  service.home_dir = home_dir;
  service.tmp_dir = tmp_dir;
  service.port = reserve_free_port();
  const std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                         std::to_string(service.port), "--cache-dir", cache_dir, "-c", "64", "--metrics"};
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir));
  return service;
}

bool wait_ready(Service &service, int timeout_ms, bool *saw_loading, int *loading_batch_status,
                std::string *loading_batch_body, double *ready_after_ms) {
  *saw_loading = false;
  *loading_batch_status = 0;
  loading_batch_body->clear();
  const auto start = Clock::now();
  bool connected = false;
  int remaining = timeout_ms;
  while (!connected && remaining > 0) {
    if (try_connect(service.port, 100)) {
      connected = true;
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(10 * 1000);
    remaining -= 10;
  }
  if (!connected) return false;
  while (remaining > 0) {
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    if (health.status == 503 && has(health.body, "loading")) {
      *saw_loading = true;
      if (*loading_batch_status == 0) {
        const std::string probe_body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}]}";
        const HttpResult batch = post_json(service.port, "/v1/embeddings", probe_body);
        *loading_batch_status = batch.status;
        *loading_batch_body = batch.body;
      }
    }
    if (health.status == 200 && has(health.body, "ok")) {
      *ready_after_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      return true;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(20 * 1000);
    remaining -= 20;
  }
  return false;
}

double percentile(const std::vector<double> &sorted, double p) {
  if (sorted.empty()) return 0.0;
  const double position = p * static_cast<double>(sorted.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(position));
  const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
  const double weight = position - static_cast<double>(lo);
  return sorted[lo] * (1.0 - weight) + sorted[hi] * weight;
}

J latency_summary(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  double sum = 0.0;
  for (double x : samples) sum += x;
  J out = J::object();
  out.set("samples", J(static_cast<long long>(samples.size())));
  out.set("min_ms", J(samples.empty() ? 0.0 : samples.front()));
  out.set("p50_ms", J(percentile(samples, 0.50)));
  out.set("p95_ms", J(percentile(samples, 0.95)));
  out.set("p99_ms", J(percentile(samples, 0.99)));
  out.set("max_ms", J(samples.empty() ? 0.0 : samples.back()));
  out.set("mean_ms", J(samples.empty() ? 0.0 : sum / static_cast<double>(samples.size())));
  out.set("percentile_method", J("linear interpolation over sorted samples: position=p*(n-1)"));
  return out;
}

long long metric_line_value(const std::string &metrics, const std::string &prefix) {
  std::size_t start = 0;
  while (start < metrics.size()) {
    std::size_t end = metrics.find('\n', start);
    if (end == std::string::npos) end = metrics.size();
    const std::string line = metrics.substr(start, end - start);
    if (line.rfind(prefix, 0) == 0) {
      const std::string value = line.substr(prefix.size());
      return std::atoll(value.c_str());
    }
    start = end + 1;
  }
  return -1;
}

bool validate_vector(const std::vector<double> &v, std::size_t expected_dim, double *norm_out) {
  if (v.size() != expected_dim || !finite_values(v)) return false;
  const double norm = l2_norm(v);
  if (norm_out != nullptr) *norm_out = norm;
  return std::fabs(norm - 1.0) <= 0.005;
}

}  // namespace
int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: messages_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir> "
                 "[--evidence <json>] [--service-log <path>] [--metrics-before <path>] [--metrics-after <path>]\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string reference_dir = argv[3];
  std::string evidence_path;
  std::string service_log_path;
  std::string metrics_before_path;
  std::string metrics_after_path;
  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--evidence" && i + 1 < argc) evidence_path = argv[++i];
    else if (arg == "--service-log" && i + 1 < argc) service_log_path = argv[++i];
    else if (arg == "--metrics-before" && i + 1 < argc) metrics_before_path = argv[++i];
    else if (arg == "--metrics-after" && i + 1 < argc) metrics_after_path = argv[++i];
    else {
      std::fprintf(stderr, "unknown or incomplete argument: %s\n", arg.c_str());
      return 2;
    }
  }
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (model_dir.empty() || ::access(model_dir.c_str(), R_OK) != 0) {
    std::printf("SKIP  compatible EmbeddingGemma 2 Core ML package directory not provided or missing: '%s'\n",
                model_dir.c_str());
    return 77;
  }
  Reference reference;
  if (!load_reference(reference_dir, &reference)) {
    std::printf("FAIL cannot load reference vectors from %s\n", reference_dir.c_str());
    return 1;
  }
  if (reference.overflow_input.empty() || reference.overflow_token_count <= 64) {
    std::printf("FAIL official reference is missing the >64-token overflow input\n");
    return 1;
  }
  std::map<std::string, ReferenceCase> refs;
  for (const auto &c : reference.cases) refs[c.id] = c;
  for (const std::string &id : {std::string("text-en-short"), std::string("text-en-sentence"), std::string("text-zh-basic"),
                                std::string("text-code"), std::string("text-multilingual"), std::string("text-raw-literal"),
                                std::string("text-punctuation-whitespace"), std::string("text-near-bucket"),
                                std::string("text-at-bucket-64")}) {
    if (refs.count(id) == 0) {
      std::printf("FAIL official reference is missing required case '%s'\n", id.c_str());
      return 1;
    }
  }
  std::printf("reference: %s @ %s; %zu cases; overflow tokens=%lld; cosine_min=%.6f\n", reference.model_id.c_str(),
              reference.revision.c_str(), reference.cases.size(),
              static_cast<long long>(reference.overflow_token_count), reference.cosine_min);

  const char *env_cache = std::getenv("GHOSTANE_TEST_CACHE_DIR");
  const std::string cache_dir = (env_cache != nullptr && *env_cache != '\0') ? env_cache : make_temp_dir("ghostane-t33-cache");
  const char *env_home = std::getenv("GHOSTANE_TEST_HOME");
  const std::string home_dir = (env_home != nullptr && *env_home != '\0') ? env_home : make_temp_dir("ghostane-t33-home");
  const std::string tmp_dir = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : home_dir + "/tmp";
  make_dirs(home_dir + "/Library/Caches");
  make_dirs(tmp_dir);

  J report = J::object();
  report.set("format", J("ghostane-t33-ordered-messages-batch-evidence/1"));
  report.set("issue", J("GhostAneEmbed#45 [T33] ordered messages and batches (text segments)"));
  report.set("collected_at_utc", J(iso8601_utc()));
  {
    utsname uts{};
    ::uname(&uts);
    char host[256] = {0};
    ::gethostname(host, sizeof(host) - 1);
    struct stat st{};
    ::stat(exe.c_str(), &st);
    J env = J::object();
    env.set("machine", J(std::string(uts.machine)));
    env.set("os_release", J(std::string(uts.release)));
    env.set("os_version", J(std::string(uts.version)));
    env.set("hostname", J(std::string(host)));
    env.set("binary_path", J(exe));
    env.set("binary_size_bytes", J(static_cast<long long>(st.st_size)));
    env.set("model_dir", J(model_dir));
    env.set("cache_dir", J(cache_dir));
    env.set("reference_dir", J(reference_dir));
    env.set("home_dir", J(home_dir));
    env.set("tmp_dir", J(tmp_dir));
    env.set("runtime_dependency", J("native C++20/Objective-C++ engine process; zero Python dependency"));
    env.set("python_usage", J("none in engine or tests; official PyTorch reference vectors are pre-collected in cases.json"));
    report.set("environment", std::move(env));
  }
  {
    J ref = J::object();
    ref.set("model_id", J(reference.model_id));
    ref.set("revision", J(reference.revision));
    ref.set("reference_profile", J(reference.reference_profile));
    ref.set("cosine_min", J(reference.cosine_min));
    ref.set("cases", J(static_cast<long long>(reference.cases.size())));
    ref.set("overflow_token_count", J(static_cast<long long>(reference.overflow_token_count)));
    J case_list = J::array();
    for (const auto &c : reference.cases) {
      J item = J::object();
      item.set("id", J(c.id));
      item.set("input", J(c.input));
      item.set("token_count", J(static_cast<long long>(c.token_ids.size())));
      item.set("official_embedding_dimensions", J(static_cast<long long>(c.embedding.size())));
      case_list.push(std::move(item));
    }
    ref.set("reference_cases", std::move(case_list));
    report.set("reference", std::move(ref));
  }

  J cases = J::array();
  Service service = start_service(exe, model_dir, cache_dir, home_dir, tmp_dir);
  bool saw_loading = false;
  int loading_messages_status = 0;
  std::string loading_messages_body;
  double ready_after_ms = 0.0;
  check(wait_ready(service, 300000, &saw_loading, &loading_messages_status, &loading_messages_body, &ready_after_ms),
        "real ghost-ane-embed process becomes ready on /health");
  check(saw_loading && loading_messages_status == 503 && has(loading_messages_body, "loading"),
        "while loading, a POST /v1/embeddings messages request is explicitly rejected with 503 loading");
  std::printf("service ready: port=%u ready_after_ms=%.2f loading_messages=%d\n", service.port, ready_after_ms,
              loading_messages_status);

  J service_info = J::object();
  service_info.set("port", J(static_cast<long long>(service.port)));
  service_info.set("startup_health_loading_observed", J(saw_loading));
  service_info.set("startup_messages_http_status", J(static_cast<long long>(loading_messages_status)));
  service_info.set("startup_messages_body", J(loading_messages_body));
  service_info.set("ready_after_ms", J(ready_after_ms));
  service_info.set("cli_args", J("-m <read-only-model-dir> --host 127.0.0.1 --port <port> --cache-dir <cache-dir> -c 64 --metrics"));
  service_info.set("context_configuration", J("explicit -c 64 (T07) so the pinned 77-token overflow input exercises real backend rejection"));

  {
    const HttpResult props_http = http_request(service.port, "GET", "/props", "");
    std::string parse_error;
    const auto props = ghostane::json::parse(props_http.body, &parse_error);
    J props_json = J::object();
    const auto string_field = [&](const char *name) -> std::string {
      const auto *v = props ? props->find(name) : nullptr;
      return v && v->type == ghostane::json::Value::Type::String ? v->string : std::string();
    };
    const auto int_field = [&](const char *name) -> int64_t {
      const auto *v = props ? props->find(name) : nullptr;
      return v && v->number_is_integer ? v->integer : -1;
    };
    const auto bool_field = [&](const char *name) -> bool {
      const auto *v = props ? props->find(name) : nullptr;
      return v && v->type == ghostane::json::Value::Type::Boolean && v->boolean;
    };
    props_json.set("http_status", J(static_cast<long long>(props_http.status)));
    for (const char *name : {"model", "function", "profile", "requested_quant", "effective_profile", "source_dtype",
                             "compute_units", "normalization", "weight_conversion", "weight_source_sha256",
                             "index_signature", "pooling", "truncation_policy"}) {
      props_json.set(name, J(string_field(name)));
    }
    props_json.set("allow_truncate", J(bool_field("allow_truncate")));
    props_json.set("context_length", J(int_field("context_length")));
    props_json.set("max_context_length", J(int_field("max_context_length")));
    props_json.set("bucket_tokens", J(int_field("bucket_tokens")));
    check(props_http.status == 200 && string_field("model") == "embeddinggemma-2" &&
              string_field("profile") == "fp16" && string_field("requested_quant") == "original" &&
              string_field("effective_profile") == "fp16" && string_field("compute_units") == "cpuAndNeuralEngine" &&
              string_field("function") == "embed_64" && int_field("bucket_tokens") == 64 &&
              int_field("context_length") == 64,
          "/props reports actual EmbeddingGemma 2 fp16 / cpuAndNeuralEngine / embed_64 and the explicit -c 64 context");
    service_info.set("props", std::move(props_json));
  }

  auto make_group = [](const std::vector<std::string> &messages) {
    std::string out;
    for (std::size_t i = 0; i < messages.size(); ++i) {
      if (i != 0) out.push_back(',');
      out += messages[i];
    }
    return out;
  };
  auto text_message = [](const std::string &role, const std::string &content) {
    return std::string("{\"role\":") + ghostane::json::quote(role) + ",\"content\":" +
           ghostane::json::quote(content) + "}";
  };
  auto text_part = [](const std::string &text) {
    return std::string("{\"type\":\"text\",\"text\":") + ghostane::json::quote(text) + "}";
  };
  auto parts_message = [&](const std::string &role, const std::vector<std::string> &parts) {
    std::string content = "[";
    for (std::size_t i = 0; i < parts.size(); ++i) {
      if (i != 0) content.push_back(',');
      content += text_part(parts[i]);
    }
    content += "]";
    return std::string("{\"role\":") + ghostane::json::quote(role) + ",\"content\":" + content + "}";
  };
  auto messages_single_body = [](const std::string &group_json, const std::string &extra = "") {
    return std::string("{\"messages\":[") + group_json + "]" + extra + "}";
  };
  auto messages_batch_body = [](const std::vector<std::string> &group_jsons, const std::string &extra = "") {
    std::string body = "{\"messages\":[";
    for (std::size_t i = 0; i < group_jsons.size(); ++i) {
      if (i != 0) body.push_back(',');
      body += "[" + group_jsons[i] + "]";
    }
    body += "]" + extra + "}";
    return body;
  };

  const ReferenceCase &en_short = refs.at("text-en-short");
  const ReferenceCase &en_sentence = refs.at("text-en-sentence");
  const ReferenceCase &zh_basic = refs.at("text-zh-basic");

  // A. Single message group official-reference cases: every official input sent
  // as one user message must match both the raw input request and official cos.
  std::map<std::string, EmbedReply> raw768;
  std::map<std::string, double> raw_cos_min;
  std::printf("\n[A. single message groups vs official reference and raw input]\n");
  for (const auto &c : reference.cases) {
    const int64_t expected_tokens = static_cast<int64_t>(c.token_ids.size());
    const std::string raw_req = single_body(c.input, -1);
    const std::string msg_req = messages_single_body(make_group({text_message("user", c.input)}));
    const EmbedReply raw = request_embedding(service.port, raw_req);
    const EmbedReply msg = request_embedding(service.port, msg_req);
    raw768[c.id] = raw;
    const EmbedEntry raw_e = raw.entries.size() == 1 ? raw.entries[0] : EmbedEntry{};
    const EmbedEntry msg_e = msg.entries.size() == 1 ? msg.entries[0] : EmbedEntry{};
    double raw_norm = 0.0, msg_norm = 0.0;
    const bool raw_unit = validate_vector(raw_e.embedding, 768, &raw_norm);
    const bool msg_unit = validate_vector(msg_e.embedding, 768, &msg_norm);
    const double raw_cos = cosine(raw_e.embedding, c.embedding);
    const double msg_cos = cosine(msg_e.embedding, c.embedding);
    const double diff = max_abs_diff(msg_e.embedding, raw_e.embedding);
    const bool raw_ok = raw.status == 200 && raw.json_ok && raw.has_data_field && !raw.has_error_field &&
                        raw.entries.size() == 1 && raw_e.valid && raw_e.index == 0 && raw_e.object == "embedding" &&
                        !raw_e.has_encoding_format_field && raw.dimensions == 768 && raw.normalization == "l2" &&
                        raw.index_signature == kSignature768 && raw.prompt_tokens == expected_tokens &&
                        raw.total_tokens == expected_tokens && raw_unit && raw_cos >= reference.cosine_min;
    const bool msg_ok = msg.status == 200 && msg.json_ok && msg.has_data_field && !msg.has_error_field &&
                        msg.entries.size() == 1 && msg_e.valid && msg_e.index == 0 && msg_e.object == "embedding" &&
                        !msg_e.has_encoding_format_field && msg.dimensions == 768 && msg.normalization == "l2" &&
                        msg.index_signature == kSignature768 && msg.prompt_tokens == expected_tokens &&
                        msg.total_tokens == expected_tokens && msg_unit && msg_cos >= reference.cosine_min &&
                        diff == 0.0 && msg.raw == raw.raw;
    raw_cos_min[c.id] = raw_cos;
    J input = J::object();
    input.set("description", J("one user message whose content string is the official reference input"));
    input.set("request_body", J(msg_req));
    input.set("official_case_id", J(c.id));
    input.set("raw_input_request_body", J(raw_req));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("data_entries", J(1LL));
    expected.set("data_0_index", J(0LL));
    expected.set("prompt_tokens", J(expected_tokens));
    expected.set("total_tokens", J(expected_tokens));
    expected.set("dimensions", J(768LL));
    expected.set("normalization", J("l2"));
    expected.set("finite_and_unit_l2", J(true));
    expected.set("cosine_vs_official_at_least", J(reference.cosine_min));
    expected.set("byte_identical_to_raw_input_request", J(true));
    J actual = J::object();
    actual.set("raw_status", J(static_cast<long long>(raw.status)));
    actual.set("messages_status", J(static_cast<long long>(msg.status)));
    actual.set("messages_data_entries", J(static_cast<long long>(msg.entries.size())));
    actual.set("messages_data_0_index", J(static_cast<long long>(msg_e.index)));
    actual.set("messages_prompt_tokens", J(static_cast<long long>(msg.prompt_tokens)));
    actual.set("messages_total_tokens", J(static_cast<long long>(msg.total_tokens)));
    actual.set("dimensions", J(static_cast<long long>(msg.dimensions)));
    actual.set("finite", J(finite_values(msg_e.embedding)));
    actual.set("l2_norm_raw", J(raw_norm));
    actual.set("l2_norm_messages", J(msg_norm));
    actual.set("cosine_raw_vs_official", J(raw_cos));
    actual.set("cosine_messages_vs_official", J(msg_cos));
    actual.set("max_abs_diff_messages_vs_raw", J(diff));
    actual.set("byte_identical_to_raw_input_request", J(msg.raw == raw.raw));
    if (msg.status != 200 || raw.status != 200) {
      actual.set("error_or_raw", J(msg.has_error_field ? msg.error : msg.raw.substr(0, 300)));
    }
    record_case(&cases, "messages-single-official-" + c.id, std::move(input), std::move(expected), std::move(actual),
                raw_ok && msg_ok);
  }

  // Message groups used by ordered-segment and nested-batch cases.
  struct Group {
    std::string id;
    std::string json;
    std::string joined;
    std::string official_case_id;
  };
  std::vector<Group> groups = {
      {"G0", make_group({text_message("user", en_short.input)}), en_short.input, "text-en-short"},
      {"G1", make_group({text_message("user", "The quick brown"),
                         text_message("assistant", "fox jumps over the lazy dog.")}),
       en_sentence.input, "text-en-sentence"},
      {"G2", make_group({parts_message("user", {"hello", "world"})}), "hello world", "text-en-short"},
      {"G3", make_group({text_message("user", zh_basic.input)}), zh_basic.input, "text-zh-basic"},
      {"G4", make_group({text_message("system", "alpha"), text_message("user", "beta"),
                         text_message("assistant", "gamma")}),
       "alpha beta gamma", ""},
  };
  auto find_group = [&](const std::string &id) -> const Group & {
    for (const auto &g : groups) {
      if (g.id == id) return g;
    }
    std::printf("FAIL unknown group id %s\n", id.c_str());
    std::exit(2);
  };
  std::map<std::string, EmbedReply> single_msg;
  for (const auto &g : groups) {
    single_msg[g.id] = request_embedding(service.port, messages_single_body(g.json));
  }
  const EmbedReply raw_g4 = request_embedding(service.port, single_body("alpha beta gamma", -1));
  check(raw_g4.status == 200 && single_msg["G0"].status == 200 && single_msg["G1"].status == 200 &&
            single_msg["G2"].status == 200 && single_msg["G3"].status == 200 && single_msg["G4"].status == 200,
        "single-group message baselines G0..G4 and the raw G4 baseline all succeed");

  std::printf("\n[B. ordered text segments form one embedding sample, not one per segment]\n");
  auto record_single_vs_raw = [&](const std::string &case_id, const std::string &description,
                                  const std::string &req_body, int64_t expected_tokens, const EmbedReply &raw_base,
                                  const std::vector<double> *official, int64_t segments) {
    const EmbedReply reply = request_embedding(service.port, req_body);
    const EmbedEntry e = reply.entries.size() == 1 ? reply.entries[0] : EmbedEntry{};
    const EmbedEntry raw_e = raw_base.entries.empty() ? EmbedEntry{} : raw_base.entries[0];
    double norm = 0.0;
    const bool unit = validate_vector(e.embedding, 768, &norm);
    const double cos_raw = cosine(e.embedding, raw_e.embedding);
    const double cos_off = official != nullptr ? cosine(e.embedding, *official) : -2.0;
    const double diff = max_abs_diff(e.embedding, raw_e.embedding);
    const bool ok = reply.status == 200 && reply.json_ok && reply.has_data_field && !reply.has_error_field &&
                    reply.entries.size() == 1 && e.valid && e.index == 0 && e.object == "embedding" &&
                    !e.has_encoding_format_field && reply.dimensions == 768 && reply.normalization == "l2" &&
                    reply.index_signature == kSignature768 && reply.prompt_tokens == expected_tokens &&
                    reply.total_tokens == expected_tokens && unit && diff == 0.0 && reply.raw == raw_base.raw &&
                    (official == nullptr || cos_off >= reference.cosine_min);
    J input = J::object();
    input.set("description", J(description));
    input.set("request_body", J(req_body));
    input.set("text_segments", J(static_cast<long long>(segments)));
    input.set("expected_samples", J(1LL));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("data_entries", J(1LL));
    expected.set("indices", J("0"));
    expected.set("prompt_tokens", J(expected_tokens));
    expected.set("total_tokens", J(expected_tokens));
    expected.set("dimensions", J(768LL));
    expected.set("normalization", J("l2"));
    expected.set("byte_identical_to_raw_input_request", J(true));
    if (official != nullptr) expected.set("cosine_vs_official_at_least", J(reference.cosine_min));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(reply.status)));
    actual.set("data_entries", J(static_cast<long long>(reply.entries.size())));
    actual.set("prompt_tokens", J(static_cast<long long>(reply.prompt_tokens)));
    actual.set("total_tokens", J(static_cast<long long>(reply.total_tokens)));
    actual.set("dimensions", J(static_cast<long long>(reply.dimensions)));
    actual.set("finite", J(finite_values(e.embedding)));
    actual.set("l2_norm", J(norm));
    actual.set("max_abs_diff_vs_raw_baseline", J(diff));
    actual.set("cosine_vs_raw_baseline", J(cos_raw));
    actual.set("byte_identical_to_raw_baseline", J(reply.raw == raw_base.raw));
    if (official != nullptr) actual.set("cosine_vs_official_reference", J(cos_off));
    if (reply.status != 200) actual.set("error_or_raw", J(reply.has_error_field ? reply.error : reply.raw.substr(0, 300)));
    record_case(&cases, case_id, std::move(input), std::move(expected), std::move(actual), ok);
    return reply;
  };

  record_single_vs_raw("messages-single-two-messages-ordered",
                       "two messages (user then assistant) whose ordered text equals the official sentence",
                       messages_single_body(find_group("G1").json),
                       static_cast<int64_t>(en_sentence.token_ids.size()), raw768[en_sentence.id],
                       &en_sentence.embedding, 2);
  record_single_vs_raw("messages-single-content-parts-ordered",
                       "one message with two ordered type=text content parts joining to hello world",
                       messages_single_body(find_group("G2").json),
                       static_cast<int64_t>(en_short.token_ids.size()), raw768[en_short.id], &en_short.embedding, 2);
  {
    const std::string mixed_group = make_group({text_message("user", "hello"), parts_message("assistant", {"world"})});
    record_single_vs_raw("messages-single-message-plus-parts-ordered",
                         "one string-content message followed by one message with a text part, joining to hello world",
                         messages_single_body(mixed_group), static_cast<int64_t>(en_short.token_ids.size()),
                         raw768[en_short.id], &en_short.embedding, 2);
  }
  {
    const std::string sep_group = make_group({text_message("user", "alpha"), text_message("assistant", "beta")});
    const EmbedReply raw_sep = request_embedding(service.port, single_body("alpha beta", -1));
    check(raw_sep.status == 200, "raw baseline for alpha beta succeeds");
    record_single_vs_raw("messages-single-separator-raw-equivalence",
                         "two text segments alpha and beta join with a single space into alpha beta",
                         messages_single_body(sep_group), raw_sep.prompt_tokens, raw_sep, nullptr, 2);
  }
  {
    const std::string trailing_group = make_group({text_message("user", "hello "), text_message("assistant", "world")});
    record_single_vs_raw("messages-single-trailing-space-separator",
                         "a segment already ending in a space is not given a second separator before the next segment",
                         messages_single_body(trailing_group), static_cast<int64_t>(en_short.token_ids.size()),
                         raw768[en_short.id], &en_short.embedding, 2);
  }
  {
    record_single_vs_raw("messages-single-three-messages-roles",
                         "system, user and assistant messages join in order into alpha beta gamma as one sample",
                         messages_single_body(find_group("G4").json), raw_g4.prompt_tokens, raw_g4, nullptr, 3);
  }
  {
    J roles_actual = J::array();
    bool roles_ok = true;
    const std::string body_template =
        "{\"messages\":[{\"role\":\"<supported-role>\",\"content\":\"hello world\"}]}";
    for (const std::string &role : {std::string("system"), std::string("developer"), std::string("user"),
                                    std::string("assistant"), std::string("tool")}) {
      const EmbedReply r = request_embedding(
          service.port, messages_single_body(make_group({text_message(role, en_short.input)})));
      const bool ok = r.status == 200 && r.entries.size() == 1 && r.raw == raw768[en_short.id].raw;
      roles_ok = roles_ok && ok;
      J item = J::object();
      item.set("role", J(role));
      item.set("http_status", J(static_cast<long long>(r.status)));
      item.set("byte_identical_to_raw_input_request", J(r.status == 200 && r.raw == raw768[en_short.id].raw));
      roles_actual.push(std::move(item));
    }
    J input = J::object();
    input.set("description", J("each supported role transports the same ordered text without changing the embedding"));
    input.set("request_body_template", J(body_template));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("each_role_byte_identical_to_raw_input_request", J(true));
    expected.set("roles", J(5LL));
    J actual = J::object();
    actual.set("roles", std::move(roles_actual));
    record_case(&cases, "messages-single-supported-roles", std::move(input), std::move(expected), std::move(actual),
                roles_ok);
  }

  std::printf("\n[C. nested message-group batches: order, index, usage and isolation]\n");
  auto run_batch_case = [&](const std::string &case_id, const std::string &description,
                            const std::vector<std::string> &group_ids, const std::string &extra_options,
                            const std::string &note) {
    std::vector<std::string> group_jsons;
    int64_t expected_tokens = 0;
    bool has_official = false;
    for (const std::string &id : group_ids) {
      const Group &g = find_group(id);
      group_jsons.push_back(g.json);
      expected_tokens += single_msg.at(g.id).prompt_tokens;
      has_official = has_official || !g.official_case_id.empty();
    }
    const std::string req_body = messages_batch_body(group_jsons, extra_options);
    const EmbedReply reply = request_embedding(service.port, req_body);
    bool pass = reply.status == 200 && reply.json_ok && reply.has_data_field && !reply.has_error_field &&
                reply.entries.size() == group_ids.size() && reply.object == "list" &&
                reply.model == "embeddinggemma-2" && reply.dimensions == 768 && reply.normalization == "l2" &&
                reply.index_signature == kSignature768 && reply.prompt_tokens == expected_tokens &&
                reply.total_tokens == expected_tokens;
    J per_item = J::array();
    bool all_indices = reply.entries.size() == group_ids.size();
    bool all_exact = reply.entries.size() == group_ids.size();
    bool all_unit = reply.entries.size() == group_ids.size();
    bool all_official = true;
    double worst_diff = 0.0;
    double worst_cos_official = 1.0;
    for (std::size_t i = 0; i < reply.entries.size() && i < group_ids.size(); ++i) {
      const EmbedEntry &e = reply.entries[i];
      const Group &g = find_group(group_ids[i]);
      const EmbedReply &base = single_msg.at(g.id);
      const EmbedEntry be = base.entries.empty() ? EmbedEntry{} : base.entries[0];
      double norm = 0.0;
      const bool finite_unit = validate_vector(e.embedding, 768, &norm);
      const double diff = max_abs_diff(e.embedding, be.embedding);
      const double cos_single = cosine(e.embedding, be.embedding);
      const bool index_ok = e.valid && e.index == static_cast<int64_t>(i) && e.object == "embedding" &&
                            !e.has_encoding_format_field;
      const bool exact = diff == 0.0 && cos_single >= 0.999999999;
      bool official_ok = true;
      double cos_off = -2.0;
      const bool group_has_official = !g.official_case_id.empty();
      if (group_has_official) {
        cos_off = cosine(e.embedding, refs.at(g.official_case_id).embedding);
        official_ok = cos_off >= reference.cosine_min;
        worst_cos_official = std::min(worst_cos_official, cos_off);
      }
      all_indices = all_indices && index_ok;
      all_exact = all_exact && exact;
      all_unit = all_unit && finite_unit;
      all_official = all_official && official_ok;
      worst_diff = std::max(worst_diff, diff);
      J item = J::object();
      item.set("index", J(static_cast<long long>(e.index)));
      item.set("group_id", J(g.id));
      item.set("joined_text", J(g.joined));
      item.set("dimensions", J(static_cast<long long>(e.embedding.size())));
      item.set("finite", J(finite_values(e.embedding)));
      item.set("l2_norm", J(norm));
      item.set("max_abs_diff_vs_single_request", J(diff));
      item.set("cosine_vs_single_request", J(cos_single));
      if (group_has_official) {
        item.set("official_case_id", J(g.official_case_id));
        item.set("cosine_vs_official_reference", J(cos_off));
        item.set("official_cosine_ok", J(official_ok));
      }
      item.set("index_and_object_ok", J(index_ok));
      item.set("exact_single_match", J(exact));
      per_item.push(std::move(item));
    }
    pass = pass && all_indices && all_exact && all_unit && all_official;
    J input = J::object();
    input.set("description", J(description));
    input.set("request_body", J(req_body));
    J ids = J::array();
    for (const std::string &id : group_ids) ids.push(J(id));
    input.set("group_ids", std::move(ids));
    input.set("extra_options", J(extra_options));
    if (!note.empty()) input.set("note", J(note));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("data_entries", J(static_cast<long long>(group_ids.size())));
    expected.set("indices", J("0..N-1 in group order"));
    expected.set("prompt_tokens", J(expected_tokens));
    expected.set("total_tokens", J(expected_tokens));
    expected.set("dimensions", J(768LL));
    expected.set("normalization", J("l2"));
    expected.set("each_vector_exact_match_to_its_single_request", J(true));
    if (has_official) expected.set("each_official_cosine_at_least", J(reference.cosine_min));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(reply.status)));
    actual.set("data_entries", J(static_cast<long long>(reply.entries.size())));
    actual.set("prompt_tokens", J(static_cast<long long>(reply.prompt_tokens)));
    actual.set("total_tokens", J(static_cast<long long>(reply.total_tokens)));
    actual.set("max_abs_diff_vs_single_request", J(worst_diff));
    actual.set("min_cosine_vs_official_reference", J(worst_cos_official));
    actual.set("all_indices_ok", J(all_indices));
    actual.set("all_exact_single_match", J(all_exact));
    actual.set("all_finite_unit_vectors", J(all_unit));
    actual.set("per_item", std::move(per_item));
    if (reply.status != 200) {
      actual.set("error_or_raw", J(reply.has_error_field ? reply.error : reply.raw.substr(0, 300)));
    }
    record_case(&cases, case_id, std::move(input), std::move(expected), std::move(actual), pass);
  };

  run_batch_case("messages-nested-official-mix",
                 "nested batch of four groups: string content, two ordered messages, ordered text parts, and Chinese text",
                 {"G0", "G1", "G2", "G3"}, "", "");
  run_batch_case("messages-nested-duplicates",
                 "nested batch with a repeated group at indices 0 and 2; duplicates evaluate independently",
                 {"G0", "G3", "G0"}, "", "");
  run_batch_case("messages-nested-reversed",
                 "nested batch in reverse group order maps each vector to its new index",
                 {"G3", "G2", "G1", "G0"}, "", "");
  run_batch_case("messages-nested-six-groups-with-roles",
                 "nested batch of six groups including a three-message role-ordered group and a repeated group",
                 {"G0", "G1", "G2", "G3", "G4", "G1"}, "", "");
  {
    const EmbedReply one = request_embedding(service.port, messages_batch_body({find_group("G0").json}));
    const bool ok = one.status == 200 && one.raw == single_msg.at("G0").raw;
    J input = J::object();
    input.set("description", J("a one-group nested batch must equal the equivalent single-group request"));
    input.set("request_body", J(messages_batch_body({find_group("G0").json})));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("byte_identical_to_single_group_request", J(true));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(one.status)));
    actual.set("data_entries", J(static_cast<long long>(one.entries.size())));
    actual.set("byte_identical_to_single_group_request", J(one.raw == single_msg.at("G0").raw));
    record_case(&cases, "messages-nested-one-group-equals-single", std::move(input), std::move(expected),
                std::move(actual), ok);
  }

  // Isolation: companion replacement, moving the target, adjacent duplicates.
  run_batch_case("messages-isolation-companions-right",
                 "target G1 at index 1 with companions G0 (left) and G3 (right); all items must equal their single requests",
                 {"G0", "G1", "G3"}, "", "target group G1");
  run_batch_case("messages-isolation-companion-replaced",
                 "target G1 at index 1 while the right companion changes from G3 to G4; target must remain identical",
                 {"G0", "G1", "G4"}, "", "target group G1");
  run_batch_case("messages-isolation-target-moved",
                 "target G1 moved to the final index after G3, G0 and G4; target must remain identical",
                 {"G3", "G0", "G4", "G1"}, "", "target group G1 at index 3");
  run_batch_case("messages-isolation-adjacent-duplicates",
                 "two adjacent copies of target G1 in one batch; both must equal the single-request vector",
                 {"G1", "G1"}, "", "target group G1 at indices 0 and 1");

  std::printf("\n[D. nested batch MRL, task routing and input regression]\n");
  {
    std::map<std::string, EmbedReply> single128;
    for (const std::string &id : {std::string("G0"), std::string("G1")}) {
      single128[id] = request_embedding(service.port, messages_single_body(find_group(id).json, ",\"dimensions\":128"));
    }
    const EmbedReply batch =
        request_embedding(service.port, messages_batch_body({find_group("G0").json, find_group("G1").json},
                                                            ",\"dimensions\":128"));
    const int64_t expected_tokens = single128["G0"].prompt_tokens + single128["G1"].prompt_tokens;
    bool ok = batch.status == 200 && batch.json_ok && batch.has_data_field && !batch.has_error_field &&
              batch.entries.size() == 2 && batch.dimensions == 128 && batch.normalization == "l2" &&
              batch.index_signature == kSignature128 && batch.prompt_tokens == expected_tokens &&
              batch.total_tokens == expected_tokens;
    J per_item = J::array();
    double worst_diff = 0.0;
    for (std::size_t i = 0; i < batch.entries.size() && i < 2; ++i) {
      const std::string id = i == 0 ? "G0" : "G1";
      const EmbedEntry &e = batch.entries[i];
      const EmbedEntry se = single128[id].entries.size() == 1 ? single128[id].entries[0] : EmbedEntry{};
      double norm = 0.0;
      const bool unit128 = validate_vector(e.embedding, 128, &norm);
      const double diff = max_abs_diff(e.embedding, se.embedding);
      const bool item_ok = e.valid && e.index == static_cast<int64_t>(i) && e.object == "embedding" && unit128 &&
                           diff == 0.0;
      ok = ok && item_ok;
      worst_diff = std::max(worst_diff, diff);
      J item = J::object();
      item.set("index", J(static_cast<long long>(e.index)));
      item.set("group_id", J(id));
      item.set("dimensions", J(static_cast<long long>(e.embedding.size())));
      item.set("finite", J(finite_values(e.embedding)));
      item.set("l2_norm", J(norm));
      item.set("max_abs_diff_vs_single_128_request", J(diff));
      item.set("ok", J(item_ok));
      per_item.push(std::move(item));
    }
    J input = J::object();
    input.set("description", J("nested batch with dimensions=128 must match individual messages requests at 128-d"));
    input.set("request_body", J(messages_batch_body({find_group("G0").json, find_group("G1").json},
                                                    ",\"dimensions\":128")));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("data_entries", J(2LL));
    expected.set("dimensions", J(128LL));
    expected.set("index_signature", J(kSignature128));
    expected.set("prompt_tokens", J(expected_tokens));
    expected.set("total_tokens", J(expected_tokens));
    expected.set("each_vector_exact_match_to_single_128_request", J(true));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(batch.status)));
    actual.set("data_entries", J(static_cast<long long>(batch.entries.size())));
    actual.set("dimensions", J(static_cast<long long>(batch.dimensions)));
    actual.set("index_signature", J(batch.index_signature));
    actual.set("prompt_tokens", J(static_cast<long long>(batch.prompt_tokens)));
    actual.set("total_tokens", J(static_cast<long long>(batch.total_tokens)));
    actual.set("max_abs_diff_vs_single_128_request", J(worst_diff));
    actual.set("per_item", std::move(per_item));
    if (batch.status != 200) actual.set("error_or_raw", J(batch.has_error_field ? batch.error : batch.raw.substr(0, 300)));
    record_case(&cases, "messages-nested-mrl-128", std::move(input), std::move(expected), std::move(actual), ok);
  }
  {
    const std::string raw_query_body =
        std::string("{\"input\":") + ghostane::json::quote(en_short.input) + ",\"input_type\":\"query\"}";
    const EmbedReply raw_query = request_embedding(service.port, raw_query_body);
    const EmbedReply msg_query = request_embedding(service.port, messages_single_body(find_group("G0").json, ",\"input_type\":\"query\""));
    const bool ok = raw_query.status == 200 && msg_query.status == 200 && raw_query.raw == msg_query.raw &&
                    msg_query.entries.size() == 1;
    J input = J::object();
    input.set("description", J("single message group with top-level input_type=query equals the raw query request"));
    input.set("request_body", J(messages_single_body(find_group("G0").json, ",\"input_type\":\"query\"")));
    input.set("raw_query_request_body", J(raw_query_body));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("byte_identical_to_raw_query_request", J(true));
    J actual = J::object();
    actual.set("messages_status", J(static_cast<long long>(msg_query.status)));
    actual.set("raw_query_status", J(static_cast<long long>(raw_query.status)));
    actual.set("messages_prompt_tokens", J(static_cast<long long>(msg_query.prompt_tokens)));
    actual.set("raw_query_prompt_tokens", J(static_cast<long long>(raw_query.prompt_tokens)));
    actual.set("byte_identical_to_raw_query_request", J(raw_query.raw == msg_query.raw));
    record_case(&cases, "messages-single-query-equals-raw-query", std::move(input), std::move(expected),
                std::move(actual), ok);
  }
  {
    const std::string raw_doc_g0 =
        std::string("{\"input\":") + ghostane::json::quote(en_short.input) + ",\"input_type\":\"document\"}";
    const std::string raw_doc_g1 =
        std::string("{\"input\":") + ghostane::json::quote(en_sentence.input) + ",\"input_type\":\"document\"}";
    const EmbedReply base0 = request_embedding(service.port, raw_doc_g0);
    const EmbedReply base1 = request_embedding(service.port, raw_doc_g1);
    const EmbedReply batch = request_embedding(
        service.port, messages_batch_body({find_group("G0").json, find_group("G1").json}, ",\"input_type\":\"document\""));
    const int64_t expected_tokens = base0.prompt_tokens + base1.prompt_tokens;
    bool ok = base0.status == 200 && base1.status == 200 && batch.status == 200 && batch.entries.size() == 2 &&
              batch.prompt_tokens == expected_tokens && batch.total_tokens == expected_tokens &&
              batch.dimensions == 768 && batch.index_signature == kSignature768;
    const EmbedEntry b0 = base0.entries.size() == 1 ? base0.entries[0] : EmbedEntry{};
    const EmbedEntry b1 = base1.entries.size() == 1 ? base1.entries[0] : EmbedEntry{};
    double worst_diff = 0.0;
    if (batch.entries.size() == 2) {
      const double d0 = max_abs_diff(batch.entries[0].embedding, b0.embedding);
      const double d1 = max_abs_diff(batch.entries[1].embedding, b1.embedding);
      worst_diff = std::max(d0, d1);
      ok = ok && batch.entries[0].index == 0 && batch.entries[1].index == 1 && d0 == 0.0 && d1 == 0.0 &&
           finite_values(batch.entries[0].embedding) && finite_values(batch.entries[1].embedding);
    } else {
      ok = false;
    }
    J input = J::object();
    input.set("description", J("nested batch with top-level input_type=document routes every group and matches raw document baselines"));
    input.set("request_body", J(messages_batch_body({find_group("G0").json, find_group("G1").json}, ",\"input_type\":\"document\"")));
    input.set("raw_document_baseline_bodies", J("[\"" + std::string("hello world") + "\",\"" + std::string("The quick brown fox jumps over the lazy dog.") + "\"]"));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("data_entries", J(2LL));
    expected.set("prompt_tokens", J(expected_tokens));
    expected.set("total_tokens", J(expected_tokens));
    expected.set("each_vector_exact_match_to_raw_document_request", J(true));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(batch.status)));
    actual.set("data_entries", J(static_cast<long long>(batch.entries.size())));
    actual.set("prompt_tokens", J(static_cast<long long>(batch.prompt_tokens)));
    actual.set("total_tokens", J(static_cast<long long>(batch.total_tokens)));
    actual.set("max_abs_diff_vs_raw_document_baseline", J(worst_diff));
    if (batch.status != 200) actual.set("error_or_raw", J(batch.has_error_field ? batch.error : batch.raw.substr(0, 300)));
    record_case(&cases, "messages-nested-document-matches-raw-document", std::move(input), std::move(expected),
                std::move(actual), ok);
  }
  {
    const EmbedReply raw_array = request_embedding(service.port, batch_body({en_short.input, zh_basic.input}));
    const EmbedReply raw_object = request_embedding(service.port, R"({"input":{"text":"hello world"}})");
    bool ok = raw_array.status == 200 && raw_array.entries.size() == 2 &&
              raw_array.prompt_tokens == static_cast<int64_t>(en_short.token_ids.size() + zh_basic.token_ids.size()) &&
              max_abs_diff(raw_array.entries[0].embedding, raw768.at(en_short.id).entries[0].embedding) == 0.0 &&
              max_abs_diff(raw_array.entries[1].embedding, raw768.at(zh_basic.id).entries[0].embedding) == 0.0 &&
              raw_object.status == 200 && raw_object.raw == raw768.at(en_short.id).raw;
    J input = J::object();
    input.set("description", J("existing input string array and flat text object remain unchanged after messages support"));
    input.set("request_bodies", J("[\"{\\\"input\\\":[\\\"hello world\\\",\\\"北京今天的天气怎么样？\\\"]}\",\"{\\\"input\\\":{\\\"text\\\":\\\"hello world\\\"}}\"]"));
    J expected = J::object();
    expected.set("string_array_http_status", J(200LL));
    expected.set("string_array_entries", J(2LL));
    expected.set("string_array_prompt_tokens", J(12LL));
    expected.set("flat_text_object_byte_identical_to_string_input", J(true));
    J actual = J::object();
    actual.set("string_array_http_status", J(static_cast<long long>(raw_array.status)));
    actual.set("string_array_entries", J(static_cast<long long>(raw_array.entries.size())));
    actual.set("string_array_prompt_tokens", J(static_cast<long long>(raw_array.prompt_tokens)));
    actual.set("flat_text_object_status", J(static_cast<long long>(raw_object.status)));
    actual.set("flat_text_object_byte_identical_to_string_input",
               J(raw_object.status == 200 && raw_object.raw == raw768.at(en_short.id).raw));
    record_case(&cases, "input-contract-regression-after-messages", std::move(input), std::move(expected),
                std::move(actual), ok);
  }

  std::printf("\n[E. malformed messages, unsupported media parts, whole-request rejection and recovery]\n");
  const std::string baseline_req = messages_single_body(find_group("G0").json);
  const std::string &baseline_raw = single_msg.at("G0").raw;
  struct RejectCase {
    std::string id;
    std::string body;
    std::vector<std::string> needles;
  };
  const std::string overflow_count = std::to_string(reference.overflow_token_count);
  const std::string overflow_group = make_group({text_message("user", reference.overflow_input)});
  std::vector<RejectCase> reject_cases = {
      {"both-input-and-messages", "{\"input\":\"hello world\",\"messages\":[" + find_group("G0").json + "]}",
       {"mutually exclusive", "input", "messages"}},
      {"neither-input-nor-messages", R"({"model":"embeddinggemma-2"})", {"mutually exclusive", "input", "messages"}},
      {"messages-null", R"({"messages":null})", {"messages"}},
      {"messages-empty-array", R"({"messages":[]})", {"messages", "empty"}},
      {"messages-not-array", R"({"messages":{"role":"user","content":"hi"}})", {"messages"}},
      {"single-group-mixed-with-nested",
       R"({"messages":[{"role":"user","content":"hi"},[{"role":"user","content":"x"}]]})", {"mix"}},
      {"nested-group-empty", R"({"messages":[[]]})", {"group 0", "empty"}},
      {"triple-nested", R"({"messages":[[[{"role":"user","content":"hi"}]]]})", {"group 0", "object"}},
      {"missing-role", R"({"messages":[{"content":"hi"}]})", {"role"}},
      {"unknown-role", R"({"messages":[{"role":"wizard","content":"hi"}]})", {"role", "wizard"}},
      {"missing-content", R"({"messages":[{"role":"user"}]})", {"content"}},
      {"content-empty-array", R"({"messages":[{"role":"user","content":[]}]})", {"content", "empty"}},
      {"text-part-missing-type", R"({"messages":[{"role":"user","content":[{"text":"hi"}]}]})", {"type"}},
      {"text-part-missing-text", R"({"messages":[{"role":"user","content":[{"type":"text"}]}]})", {"'text'"}},
      {"text-part-unknown-field",
       R"({"messages":[{"role":"user","content":[{"type":"text","text":"hi","bogus":1}]}]})", {"unknown field", "bogus"}},
      {"empty-text-content", R"({"messages":[{"role":"user","content":""}]})", {"non-empty text"}},
      {"media-image-part",
       messages_single_body(R"({"role":"user","content":[{"type":"text","text":"before"},{"type":"image","image":"/tmp/a.png"},{"type":"text","text":"after"}]})"),
       {"unsupported content part type 'image'", "text parts only"}},
      {"media-audio-part",
       messages_single_body(R"({"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"}]})"),
       {"unsupported content part type 'audio'", "text parts only"}},
      {"media-video-part",
       messages_single_body(R"({"role":"user","content":[{"type":"video","video":"/tmp/a.mp4"}]})"),
       {"unsupported content part type 'video'", "text parts only"}},
      {"media-image-url-remote",
       messages_single_body(R"({"role":"user","content":[{"type":"image_url","image_url":{"url":"http://example.com/a.png"}}]})"),
       {"unsupported content part type 'image_url'", "text parts only"}},
      {"unknown-top-level-field", R"({"messages":[{"role":"user","content":"hi"}],"bogus":1})", {"unknown field", "bogus"}},
      {"unsupported-dimensions", R"({"messages":[{"role":"user","content":"hi"}],"dimensions":384})", {"dimensions", "384"}},
      {"base64-encoding", R"({"messages":[{"role":"user","content":"hi"}],"encoding_format":"base64"})", {"only 'float'"}},
      {"prompt-name-conflict",
       R"({"messages":[{"role":"user","content":"hi"}],"input_type":"query","prompt_name":"STS"})", {"prompt_name", "input_type"}},
      {"nested-invalid-trailing-group",
       messages_batch_body({find_group("G0").json, make_group({text_message("user", "")})}), {"group 1", "non-empty text"}},
      {"overlong-single-group", messages_single_body(overflow_group), {"too long", overflow_count, "64"}},
      {"overlong-nested-batch", messages_batch_body({find_group("G0").json, overflow_group, find_group("G3").json}),
       {"batch element at index 1", "too long", overflow_count, "64"}},
      {"malformed-json", "{\"messages\":[{\"role\":\"user\"", {"invalid JSON"}},
  };
  for (const RejectCase &rc : reject_cases) {
    const EmbedReply reply = request_embedding(service.port, rc.body);
    bool needles_ok = reply.status == 400 && reply.json_ok && reply.has_error_field;
    for (const std::string &needle : rc.needles) needles_ok = needles_ok && has(reply.error, needle);
    const bool no_data = !reply.has_data_field && reply.raw.find("\"data\"") == std::string::npos;
    const EmbedReply rec = request_embedding(service.port, baseline_req);
    const bool rec_ok = rec.status == 200 && rec.raw == baseline_raw;
    J input = J::object();
    input.set("request_body", J(rc.body));
    input.set("expected_samples", J("none (request rejected as a whole)"));
    if (rc.id.rfind("overlong-", 0) == 0) {
      input.set("overflow_input", J(reference.overflow_input));
      input.set("overflow_token_count", J(static_cast<long long>(reference.overflow_token_count)));
    }
    J expected = J::object();
    expected.set("http_status", J(400LL));
    expected.set("json_error_object", J(true));
    J needles_json = J::array();
    for (const std::string &needle : rc.needles) needles_json.push(J(needle));
    expected.set("error_mentions", std::move(needles_json));
    expected.set("no_data_field", J(true));
    expected.set("recovery_http_status", J(200LL));
    expected.set("recovery_byte_identical_to_valid_baseline", J(true));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(reply.status)));
    actual.set("error", J(reply.has_error_field ? reply.error : reply.raw.substr(0, 300)));
    actual.set("no_data_field", J(no_data));
    actual.set("recovery_http_status", J(static_cast<long long>(rec.status)));
    actual.set("recovery_byte_identical_to_valid_baseline", J(rec.status == 200 && rec.raw == baseline_raw));
    record_case(&cases, "messages-reject-" + rc.id, std::move(input), std::move(expected), std::move(actual),
                needles_ok && no_data && rec_ok);
  }

  std::printf("\n[F. descriptive latency, throughput, metrics reconciliation and memory]\n");
  const std::string single_perf_body = messages_single_body(find_group("G0").json);
  const std::string batch_perf_body = messages_batch_body(
      {find_group("G0").json, find_group("G1").json, find_group("G2").json, find_group("G3").json});
  for (int i = 0; i < 10; ++i) {
    const HttpResult h = post_json(service.port, "/v1/embeddings", single_perf_body);
    if (h.status != 200) check(false, "messages single performance warmup succeeds");
  }
  for (int i = 0; i < 5; ++i) {
    const HttpResult h = post_json(service.port, "/v1/embeddings", batch_perf_body);
    if (h.status != 200) check(false, "messages nested batch performance warmup succeeds");
  }
  struct MemorySummary {
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> peak_rss{0};
    std::atomic<std::uint64_t> peak_footprint{0};
    std::atomic<std::uint64_t> samples{0};
  };
  MemorySummary memory;
  std::thread sampler([&] {
    while (!memory.stop.load()) {
      rusage_info_v0 rusage{};
      if (::proc_pid_rusage(service.child.pid, RUSAGE_INFO_V0, reinterpret_cast<rusage_info_t *>(&rusage)) == 0) {
        const std::uint64_t rss = static_cast<std::uint64_t>(rusage.ri_resident_size);
        const std::uint64_t footprint = static_cast<std::uint64_t>(rusage.ri_phys_footprint);
        std::uint64_t prev = memory.peak_rss.load();
        while (rss > prev && !memory.peak_rss.compare_exchange_weak(prev, rss)) {}
        prev = memory.peak_footprint.load();
        while (footprint > prev && !memory.peak_footprint.compare_exchange_weak(prev, footprint)) {}
        memory.samples.fetch_add(1);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });
  const HttpResult metrics_before_http = http_request(service.port, "GET", "/metrics", "");
  const std::string metrics_before = metrics_before_http.body;
  if (!metrics_before_path.empty()) {
    check(write_file(metrics_before_path, metrics_before), "metrics baseline written to " + metrics_before_path);
  }
  const long long before_200 = metric_line_value(
      metrics_before, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"} ");
  const long long before_prompt = metric_line_value(metrics_before, "ghostane_embedding_prompt_tokens_total ");
  const long long before_total = metric_line_value(metrics_before, "ghostane_embedding_total_tokens_total ");

  auto timed_post = [&](const std::string &body, double *ms_out) {
    const auto start = Clock::now();
    HttpResult h = post_json(service.port, "/v1/embeddings", body);
    const auto end = Clock::now();
    *ms_out = std::chrono::duration<double, std::milli>(end - start).count();
    return h;
  };
  J perf_scenarios = J::array();
  // Scenario 1: 100 single message-group requests (4 tokens, 1 vector each).
  {
    std::vector<double> latencies;
    int64_t ok_count = 0, tokens = 0;
    const auto wall_start = Clock::now();
    for (int i = 0; i < 100; ++i) {
      double ms = 0.0;
      const HttpResult h = timed_post(single_perf_body, &ms);
      const EmbedReply r = parse_embedding_reply(h);
      latencies.push_back(ms);
      if (r.status == 200 && r.entries.size() == 1 && r.entries[0].valid) {
        ++ok_count;
        tokens += r.prompt_tokens;
      }
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count();
    const double seconds = wall_ms / 1000.0;
    J s = J::object();
    s.set("id", J("messages-single-hello-world"));
    s.set("request_body", J(single_perf_body));
    s.set("requests", J(100LL));
    s.set("vectors_expected", J(100LL));
    s.set("tokens_expected", J(400LL));
    s.set("requests_ok", J(static_cast<long long>(ok_count)));
    s.set("vectors_actual", J(static_cast<long long>(ok_count)));
    s.set("tokens_actual", J(static_cast<long long>(tokens)));
    s.set("latency", latency_summary(latencies));
    s.set("scenario_wall_ms", J(wall_ms));
    s.set("effective_vectors_per_s", J(ok_count > 0 ? static_cast<double>(ok_count) / seconds : 0.0));
    s.set("effective_tokens_per_s", J(ok_count > 0 ? static_cast<double>(tokens) / seconds : 0.0));
    check(ok_count == 100 && tokens == 400, "performance scenario 1: 100 single message requests return 100 vectors and 400 tokens");
    perf_scenarios.push(std::move(s));
  }
  // Scenario 2: 50 nested batch requests of 4 groups each (28 tokens, 4 vectors each).
  {
    std::vector<double> latencies;
    int64_t ok_count = 0, tokens = 0, vectors = 0;
    const auto wall_start = Clock::now();
    for (int i = 0; i < 50; ++i) {
      double ms = 0.0;
      const HttpResult h = timed_post(batch_perf_body, &ms);
      const EmbedReply r = parse_embedding_reply(h);
      latencies.push_back(ms);
      if (r.status == 200 && r.entries.size() == 4) {
        bool all_valid = true;
        for (const auto &e : r.entries) all_valid = all_valid && e.valid && e.index >= 0;
        if (all_valid) {
          ++ok_count;
          vectors += static_cast<int64_t>(r.entries.size());
          tokens += r.prompt_tokens;
        }
      }
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count();
    const double seconds = wall_ms / 1000.0;
    J s = J::object();
    s.set("id", J("messages-nested-batch-four-groups"));
    s.set("request_body", J(batch_perf_body));
    s.set("requests", J(50LL));
    s.set("vectors_expected", J(200LL));
    s.set("tokens_expected", J(1400LL));
    s.set("requests_ok", J(static_cast<long long>(ok_count)));
    s.set("vectors_actual", J(static_cast<long long>(vectors)));
    s.set("tokens_actual", J(static_cast<long long>(tokens)));
    s.set("latency", latency_summary(latencies));
    s.set("scenario_wall_ms", J(wall_ms));
    s.set("effective_vectors_per_s", J(ok_count > 0 ? static_cast<double>(vectors) / seconds : 0.0));
    s.set("effective_tokens_per_s", J(ok_count > 0 ? static_cast<double>(tokens) / seconds : 0.0));
    check(ok_count == 50 && vectors == 200 && tokens == 1400,
          "performance scenario 2: 50 four-group nested batches return 200 vectors and 1400 tokens");
    perf_scenarios.push(std::move(s));
  }
  // Scenario 3: 50 rounds of the same four groups as independent single-group requests.
  {
    const std::vector<std::string> bodies = {
        messages_single_body(find_group("G0").json), messages_single_body(find_group("G1").json),
        messages_single_body(find_group("G2").json), messages_single_body(find_group("G3").json)};
    std::vector<double> latencies;
    std::vector<double> round_latencies;
    int64_t ok_count = 0, tokens = 0, vectors = 0;
    const auto wall_start = Clock::now();
    for (int round = 0; round < 50; ++round) {
      const auto round_start = Clock::now();
      for (const std::string &body : bodies) {
        double ms = 0.0;
        const HttpResult h = timed_post(body, &ms);
        const EmbedReply r = parse_embedding_reply(h);
        latencies.push_back(ms);
        if (r.status == 200 && r.entries.size() == 1 && r.entries[0].valid) {
          ++ok_count;
          ++vectors;
          tokens += r.prompt_tokens;
        }
      }
      round_latencies.push_back(
          std::chrono::duration<double, std::milli>(Clock::now() - round_start).count());
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count();
    const double seconds = wall_ms / 1000.0;
    J s = J::object();
    s.set("id", J("messages-independent-single-group-rounds"));
    s.set("rounds", J(50LL));
    s.set("groups_per_round", J(4LL));
    s.set("requests", J(200LL));
    s.set("vectors_expected", J(200LL));
    s.set("tokens_expected", J(1400LL));
    s.set("requests_ok", J(static_cast<long long>(ok_count)));
    s.set("vectors_actual", J(static_cast<long long>(vectors)));
    s.set("tokens_actual", J(static_cast<long long>(tokens)));
    s.set("request_latency", latency_summary(latencies));
    s.set("round_latency", latency_summary(round_latencies));
    s.set("scenario_wall_ms", J(wall_ms));
    s.set("effective_vectors_per_s", J(ok_count > 0 ? static_cast<double>(vectors) / seconds : 0.0));
    s.set("effective_tokens_per_s", J(ok_count > 0 ? static_cast<double>(tokens) / seconds : 0.0));
    check(ok_count == 200 && vectors == 200 && tokens == 1400,
          "performance scenario 3: 50 rounds of four independent single-group requests return 200 vectors and 1400 tokens");
    perf_scenarios.push(std::move(s));
  }
  const HttpResult metrics_after_http = http_request(service.port, "GET", "/metrics", "");
  const std::string metrics_after = metrics_after_http.body;
  if (!metrics_after_path.empty()) {
    check(write_file(metrics_after_path, metrics_after), "metrics after-snapshot written to " + metrics_after_path);
  }
  memory.stop.store(true);
  sampler.join();
  const long long after_200 = metric_line_value(
      metrics_after, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"} ");
  const long long after_prompt = metric_line_value(metrics_after, "ghostane_embedding_prompt_tokens_total ");
  const long long after_total = metric_line_value(metrics_after, "ghostane_embedding_total_tokens_total ");
  const long long delta_200 = after_200 - before_200;
  const long long delta_prompt = after_prompt - before_prompt;
  const long long delta_total = after_total - before_total;
  check(delta_200 == 350 && delta_prompt == 3200 && delta_total == 3200,
        "metrics deltas reconcile exactly: 350 HTTP 200 embedding requests and 3200 prompt/total tokens");
  {
    J perf = J::object();
    perf.set("conditions", J("single hot-cache ghost-ane-embed process on the same host; sequential HTTP/1.1 client, one fresh connection per request, no pipelining; latency is full HTTP round-trip excluding client JSON parsing; percentiles use linear interpolation position=p*(n-1); descriptive single-run observations, not an absolute ceiling"));
    perf.set("scenarios", std::move(perf_scenarios));
    J rec = J::object();
    rec.set("before_http_200", J(before_200));
    rec.set("after_http_200", J(after_200));
    rec.set("delta_http_200", J(delta_200));
    rec.set("expected_delta_http_200", J(350LL));
    rec.set("before_prompt_tokens", J(before_prompt));
    rec.set("after_prompt_tokens", J(after_prompt));
    rec.set("delta_prompt_tokens", J(delta_prompt));
    rec.set("expected_delta_prompt_tokens", J(3200LL));
    rec.set("delta_total_tokens", J(delta_total));
    rec.set("expected_delta_total_tokens", J(3200LL));
    rec.set("metrics_before_path", J(metrics_before_path));
    rec.set("metrics_after_path", J(metrics_after_path));
    perf.set("metrics_reconciliation", std::move(rec));
    report.set("performance", std::move(perf));
    J m = J::object();
    m.set("method", J("external libproc proc_pid_rusage(RUSAGE_INFO_V0), sampled every 10 ms while the timed workload ran"));
    m.set("samples", J(static_cast<long long>(memory.samples.load())));
    m.set("peak_rss_bytes", J(static_cast<long long>(memory.peak_rss.load())));
    m.set("peak_physical_footprint_bytes", J(static_cast<long long>(memory.peak_footprint.load())));
    m.set("note", J("observed sampled peak for the child process; not a hard bound"));
    report.set("memory_observation", std::move(m));
  }

  const int service_status = stop_child(service.child);
  const bool clean_shutdown = exited_ok(service_status);
  check(clean_shutdown, "service shuts down cleanly with exit code 0 on SIGTERM");
  const std::string service_log = read_file(service.child.output_path);
  if (!service_log_path.empty()) {
    check(write_file(service_log_path, service_log), "raw service log written to " + service_log_path);
  }
  ::unlink(service.child.output_path.c_str());
  J startup_lines = J::array();
  std::size_t log_start = 0;
  while (log_start < service_log.size()) {
    std::size_t log_end = service_log.find('\n', log_start);
    if (log_end == std::string::npos) log_end = service_log.size();
    const std::string line = service_log.substr(log_start, log_end - log_start);
    for (const char *needle : {"listening on", "coreml cache decision=", "compute plan:", "gemma text context:",
                               "gemma vision tower:", "embedding engine ready", "ane quant:"}) {
      if (line.find(needle) != std::string::npos) {
        startup_lines.push(J(line));
        break;
      }
    }
    log_start = log_end + 1;
  }
  service_info.set("startup_log_lines", std::move(startup_lines));
  service_info.set("service_log_lines", J(static_cast<long long>(std::count(service_log.begin(), service_log.end(), '\n'))));
  service_info.set("shutdown_exit_code", J(clean_shutdown ? 0LL : static_cast<long long>(exit_code(service_status))));
  report.set("service", std::move(service_info));
  report.set("cases", std::move(cases));

  auto finalize_report = [&] {
    report.set("checks_total", J(static_cast<long long>(g_checks)));
    report.set("checks_failed", J(static_cast<long long>(g_failures)));
    report.set("verdict", J(g_failures == 0 ? "PASS" : "FAIL"));
    return report.dump(2) + "\n";
  };
  std::string serialized = finalize_report();
  if (!evidence_path.empty()) {
    {
      const bool wrote = write_file(evidence_path, serialized);
      check(wrote, "evidence JSON written to " + evidence_path);
    }
    serialized = finalize_report();
    write_file(evidence_path, serialized);
  }
  std::printf("\nT33 messages_blackbox_tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
