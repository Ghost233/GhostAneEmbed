// Black-box acceptance tests for T08: batch text embeddings and sample isolation.
// Drives the real ghost-ane-embed process over its public CLI and HTTP interface
// against the read-only EmbeddingGemma 2 Core ML package and pinned official
// google/embeddinggemma-2 PyTorch reference vectors. Every case records input,
// expected and actual results. Optional flags save the evidence JSON, raw service
// log and /metrics snapshots for docs/evidence/t08-batch-text-isolation.*.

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
                                         std::to_string(service.port), "--cache-dir", cache_dir, "--metrics"};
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
        const std::vector<std::string> probe = {"hello world", "北京今天的天气怎么样？"};
        const HttpResult batch = post_json(service.port, "/v1/embeddings", batch_body(probe));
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
                 "usage: batch_text_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir> "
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
    std::printf("      pass -DGHOSTANE_GEMMA_COREML_DIR=<dir> or set GHOSTANE_GEMMA_COREML_DIR\n");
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
  int64_t reference_token_sum = 0;
  for (const auto &c : reference.cases) reference_token_sum += static_cast<int64_t>(c.token_ids.size());
  std::printf("reference: %s @ %s; %zu cases; token sum=%lld; overflow tokens=%lld\n",
              reference.model_id.c_str(), reference.revision.c_str(), reference.cases.size(),
              static_cast<long long>(reference_token_sum), static_cast<long long>(reference.overflow_token_count));

  const char *env_cache = std::getenv("GHOSTANE_TEST_CACHE_DIR");
  const std::string cache_dir = (env_cache != nullptr && *env_cache != '\0') ? env_cache : make_temp_dir("ghostane-t08-cache");
  const char *env_home = std::getenv("GHOSTANE_TEST_HOME");
  const std::string home_dir = (env_home != nullptr && *env_home != '\0') ? env_home : make_temp_dir("ghostane-t08-home");
  const std::string tmp_dir = home_dir + "/tmp";
  make_dirs(home_dir + "/Library/Caches");
  make_dirs(tmp_dir);

  J report = J::object();
  report.set("format", J("ghostane-t08-batch-text-isolation-evidence/1"));
  report.set("issue", J("GhostAneEmbed#9 [T08] batch text and isolation"));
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
    env.set("python_usage", J("none in test or engine; official PyTorch reference vectors are pre-collected in cases.json"));
    report.set("environment", std::move(env));
  }
  {
    J ref = J::object();
    ref.set("model_id", J(reference.model_id));
    ref.set("revision", J(reference.revision));
    ref.set("reference_profile", J(reference.reference_profile));
    ref.set("cosine_min", J(reference.cosine_min));
    ref.set("cases", J(static_cast<long long>(reference.cases.size())));
    ref.set("token_sum", J(reference_token_sum));
    ref.set("overflow_token_count", J(reference.overflow_token_count));
    ref.set("overflow_input_sha256_note", J("overflow input is embedded verbatim in rejection inputs; unprefixed and not truncated"));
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
  int loading_batch_status = 0;
  std::string loading_batch_body;
  double ready_after_ms = 0.0;
  check(wait_ready(service, 300000, &saw_loading, &loading_batch_status, &loading_batch_body, &ready_after_ms),
        "real ghost-ane-embed process becomes ready on /health");
  check(saw_loading && loading_batch_status == 503 && has(loading_batch_body, "loading"),
        "while loading, a batch POST /v1/embeddings is explicitly rejected with 503 loading");
  std::printf("service ready: port=%u ready_after_ms=%.2f loading_batch=%d\n", service.port, ready_after_ms,
              loading_batch_status);

  J service_info = J::object();
  service_info.set("port", J(static_cast<long long>(service.port)));
  service_info.set("startup_health_loading_observed", J(saw_loading));
  service_info.set("startup_batch_http_status", J(static_cast<long long>(loading_batch_status)));
  service_info.set("startup_batch_body", J(loading_batch_body));
  service_info.set("ready_after_ms", J(ready_after_ms));
  service_info.set("cli_args", J("-m <model-dir> --host 127.0.0.1 --port <port> --cache-dir <cache-dir> --metrics"));

  // Actual runtime profile and model identity from /props.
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
    props_json.set("http_status", J(static_cast<long long>(props_http.status)));
    props_json.set("model", J(string_field("model")));
    props_json.set("context_length", J(int_field("context_length")));
    props_json.set("function", J(string_field("function")));
    props_json.set("bucket_tokens", J(int_field("bucket_tokens")));
    props_json.set("profile", J(string_field("profile")));
    props_json.set("requested_quant", J(string_field("requested_quant")));
    props_json.set("effective_profile", J(string_field("effective_profile")));
    props_json.set("source_dtype", J(string_field("source_dtype")));
    props_json.set("compute_units", J(string_field("compute_units")));
    props_json.set("normalization", J(string_field("normalization")));
    props_json.set("weight_conversion", J(string_field("weight_conversion")));
    props_json.set("weight_source_sha256", J(string_field("weight_source_sha256")));
    props_json.set("index_signature", J(string_field("index_signature")));
    check(props_http.status == 200 && string_field("model") == "embeddinggemma-2" &&
              string_field("profile") == "fp16" && string_field("requested_quant") == "original" &&
              string_field("effective_profile") == "fp16" && string_field("compute_units") == "cpuAndNeuralEngine" &&
              string_field("function") == "embed_64" && int_field("bucket_tokens") == 64,
          "/props reports actual EmbeddingGemma 2 fp16 / cpuAndNeuralEngine / embed_64 64-token profile");
    service_info.set("props", std::move(props_json));
  }

  std::map<std::string, EmbedReply> single768;
  std::map<std::string, EmbedReply> single128;
  J baseline_cases = J::array();
  auto single_for = [&](const ReferenceCase &c, int64_t dimensions) -> EmbedReply {
    return request_embedding(service.port, single_body(c.input, dimensions));
  };
  std::printf("\n[single-request baselines vs official reference]\n");
  for (const auto &c : reference.cases) {
    const EmbedReply reply = single_for(c, -1);
    const auto &entry = reply.entries.size() == 1 ? reply.entries[0] : EmbedEntry{};
    const double norm = l2_norm(entry.embedding);
    const double cos_official = cosine(entry.embedding, c.embedding);
    const int64_t expected_tokens = static_cast<int64_t>(c.token_ids.size());
    const bool shape_ok = reply.status == 200 && reply.json_ok && reply.entries.size() == 1 && entry.valid &&
                          entry.index == 0 && entry.object == "embedding" && !entry.has_encoding_format_field &&
                          entry.embedding.size() == 768 && finite_values(entry.embedding) &&
                          std::fabs(norm - 1.0) <= 0.005;
    const bool fields_ok = reply.has_data_field && !reply.has_error_field && reply.model == "embeddinggemma-2" &&
                           reply.object == "list" && reply.dimensions == 768 && reply.normalization == "l2" &&
                           reply.index_signature == kSignature768;
    const bool usage_ok = reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens;
    const bool cosine_ok = cos_official >= reference.cosine_min;
    check(shape_ok && fields_ok && usage_ok && cosine_ok,
          "single baseline " + c.id + ": 768 finite unit vector, token usage " +
              std::to_string(expected_tokens) + ", official cosine " + std::to_string(cos_official));
    J item = J::object();
    item.set("id", J(c.id));
    item.set("input", J(c.input));
    item.set("expected_token_count", J(expected_tokens));
    item.set("actual_prompt_tokens", J(reply.prompt_tokens));
    item.set("actual_total_tokens", J(reply.total_tokens));
    item.set("expected_cosine_min", J(reference.cosine_min));
    item.set("actual_cosine_official", J(cos_official));
    item.set("l2_norm", J(norm));
    item.set("finite", J(finite_values(entry.embedding)));
    item.set("shape_and_fields_ok", J(shape_ok && fields_ok));
    item.set("verdict", J(shape_ok && fields_ok && usage_ok && cosine_ok ? "PASS" : "FAIL"));
    baseline_cases.push(std::move(item));
    single768[c.id] = reply;
  }
  report.set("single_baselines_768", std::move(baseline_cases));

  // Helper to validate one positive batch against recorded single baselines.
  auto record_batch_match = [&](const std::string &case_id, const std::string &description,
                                const std::vector<std::string> &case_ids, int64_t dimensions,
                                const std::string &extra_options, const std::vector<int64_t> target_indices,
                                const std::vector<std::string> &target_case_ids) {
    std::vector<std::string> inputs;
    int64_t expected_tokens = 0;
    for (const std::string &id : case_ids) {
      for (const auto &c : reference.cases) {
        if (c.id == id) {
          inputs.push_back(c.input);
          expected_tokens += static_cast<int64_t>(c.token_ids.size());
        }
      }
    }
    const EmbedReply reply = request_embedding(service.port, batch_body(inputs, dimensions, extra_options));
    bool pass = reply.status == 200 && reply.json_ok && reply.has_data_field && !reply.has_error_field &&
                reply.entries.size() == case_ids.size() && reply.model == "embeddinggemma-2" &&
                reply.object == "list" && reply.dimensions == dimensions && reply.normalization == "l2" &&
                reply.index_signature == (dimensions == 128 ? kSignature128 : kSignature768) &&
                reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens;
    J per_item = J::array();
    bool all_indices = true;
    bool all_exact = true;
    bool all_finite_unit = true;
    bool all_cosine_ref = true;
    double worst_diff = 0.0;
    double worst_cos_ref = 1.0;
    for (std::size_t i = 0; i < reply.entries.size(); ++i) {
      const auto &entry = reply.entries[i];
      const std::string &id = case_ids[i];
      const auto &base_reply = dimensions == 128 ? single128[id] : single768[id];
      const auto &base_entry = base_reply.entries.size() == 1 ? base_reply.entries[0] : EmbedEntry{};
      const double norm = l2_norm(entry.embedding);
      const double diff_single = max_abs_diff(entry.embedding, base_entry.embedding);
      const double cos_single = cosine(entry.embedding, base_entry.embedding);
      double cos_official = -2.0;
      if (dimensions == 768) {
        for (const auto &c : reference.cases) {
          if (c.id == id) cos_official = cosine(entry.embedding, c.embedding);
        }
      }
      const bool index_ok = entry.valid && entry.index == static_cast<int64_t>(i) && entry.object == "embedding" &&
                            !entry.has_encoding_format_field;
      const bool finite_unit = validate_vector(entry.embedding, static_cast<std::size_t>(dimensions), nullptr);
      const bool exact = diff_single == 0.0 && cos_single >= 0.999999999;
      const bool ref_ok = dimensions != 768 || cos_official >= reference.cosine_min;
      all_indices = all_indices && index_ok;
      all_exact = all_exact && exact;
      all_finite_unit = all_finite_unit && finite_unit;
      all_cosine_ref = all_cosine_ref && ref_ok;
      worst_diff = std::max(worst_diff, diff_single);
      if (dimensions == 768) worst_cos_ref = std::min(worst_cos_ref, cos_official);
      J item = J::object();
      item.set("index", J(entry.index));
      item.set("case_id", J(id));
      item.set("dimensions", J(static_cast<long long>(entry.embedding.size())));
      item.set("finite", J(finite_values(entry.embedding)));
      item.set("l2_norm", J(norm));
      item.set("max_abs_diff_vs_single", J(diff_single));
      item.set("cosine_vs_single", J(cos_single));
      if (dimensions == 768) {
        item.set("cosine_vs_official_reference", J(cos_official));
        item.set("official_cosine_ok", J(ref_ok));
      }
      item.set("index_and_object_ok", J(index_ok));
      item.set("exact_single_match", J(exact));
      per_item.push(std::move(item));
    }
    pass = pass && all_indices && all_exact && all_finite_unit && all_cosine_ref;
    if (!target_indices.empty()) {
      bool all_targets = target_indices.size() == target_case_ids.size();
      for (std::size_t t = 0; t < target_indices.size() && t < target_case_ids.size(); ++t) {
        const int64_t idx = target_indices[t];
        if (idx < 0 || static_cast<std::size_t>(idx) >= reply.entries.size()) {
          all_targets = false;
          break;
        }
        const auto &base_reply = dimensions == 128 ? single128[target_case_ids[t]] : single768[target_case_ids[t]];
        const auto &base_entry = base_reply.entries.size() == 1 ? base_reply.entries[0] : EmbedEntry{};
        all_targets = all_targets && max_abs_diff(reply.entries[static_cast<std::size_t>(idx)].embedding, base_entry.embedding) == 0.0;
      }
      pass = pass && all_targets;
    }
    J input = J::object();
    J input_ids = J::array();
    J input_texts = J::array();
    for (std::size_t i = 0; i < case_ids.size(); ++i) {
      input_ids.push(J(case_ids[i]));
      input_texts.push(J(inputs[i]));
    }
    input.set("description", J(description));
    input.set("case_ids", std::move(input_ids));
    input.set("texts", std::move(input_texts));
    input.set("dimensions", J(dimensions));
    input.set("extra_options", J(extra_options));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("data_entries", J(static_cast<long long>(case_ids.size())));
    expected.set("indices", J("0..N-1 in input order"));
    expected.set("prompt_tokens", J(expected_tokens));
    expected.set("total_tokens", J(expected_tokens));
    expected.set("dimensions", J(dimensions));
    expected.set("normalization", J("l2"));
    expected.set("each_vector_exact_match_to_single", J(true));
    if (dimensions == 768) expected.set("each_cosine_vs_official_at_least", J(reference.cosine_min));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(reply.status)));
    actual.set("data_entries", J(static_cast<long long>(reply.entries.size())));
    actual.set("prompt_tokens", J(reply.prompt_tokens));
    actual.set("total_tokens", J(reply.total_tokens));
    actual.set("max_abs_diff_vs_single", J(worst_diff));
    if (dimensions == 768) actual.set("min_cosine_vs_official", J(worst_cos_ref));
    actual.set("all_indices_ok", J(all_indices));
    actual.set("all_exact_single_match", J(all_exact));
    actual.set("all_finite_unit_vectors", J(all_finite_unit));
    actual.set("per_item", std::move(per_item));
    if (reply.status != 200) actual.set("error_or_raw", J(reply.has_error_field ? reply.error : reply.raw.substr(0, 300)));
    record_case(&cases, case_id, std::move(input), std::move(expected), std::move(actual), pass);
  };

  // Collect 128-dimension single baselines needed by the MRL batch case.
  bool baseline128_ok = true;
  for (const std::string &id : {std::string("text-en-short"), std::string("text-at-bucket-64")}) {
    for (const auto &c : reference.cases) {
      if (c.id != id) continue;
      const EmbedReply reply = single_for(c, 128);
      const auto &entry = reply.entries.size() == 1 ? reply.entries[0] : EmbedEntry{};
      const bool ok = reply.status == 200 && entry.valid && entry.embedding.size() == 128 &&
                      finite_values(entry.embedding) && std::fabs(l2_norm(entry.embedding) - 1.0) <= 1e-5 &&
                      reply.dimensions == 128 && reply.normalization == "l2" &&
                      reply.index_signature == kSignature128 &&
                      reply.prompt_tokens == static_cast<int64_t>(c.token_ids.size()) &&
                      reply.total_tokens == reply.prompt_tokens;
      baseline128_ok = baseline128_ok && ok;
      single128[id] = reply;
    }
  }
  check(baseline128_ok, "single-request 128-dimension baselines succeed for the MRL batch inputs");

  std::printf("\n[positive batches: order, duplicates, mixed lengths, isolation, MRL]\n");
  std::vector<std::string> all_ids;
  for (const auto &c : reference.cases) all_ids.push_back(c.id);
  record_batch_match("batch-official-9-order-index-usage",
                     "all nine official inputs in official order (4..64 tokens per item)", all_ids, 768, "", {}, {});
  record_batch_match("batch-single-element-array", "one-element string array matches the single-string request",
                     {std::string("text-en-short")}, 768, "", {}, {});
  {
    const std::vector<std::string> dup_ids = {"text-en-short", "text-zh-basic", "text-en-short",
                                               "text-multilingual", "text-en-short"};
    record_batch_match("batch-duplicates-mixed-lengths",
                       "duplicates at indices 0/2/4 plus 4-, 8- and 22-token companions", dup_ids, 768, "",
                       std::vector<int64_t>{0, 1, 2, 3, 4},
                       {"text-en-short", "text-zh-basic", "text-en-short", "text-multilingual", "text-en-short"});
  }
  {
    const std::vector<std::string> rev_ids(all_ids.rbegin(), all_ids.rend());
    record_batch_match("batch-reverse-official-9", "same nine samples in reverse order; index i maps to reversed input i",
                       rev_ids, 768, "", {}, {});
  }
  {
    const std::vector<std::string> mrl_ids = {"text-at-bucket-64", "text-en-short", "text-at-bucket-64"};
    record_batch_match("batch-mrl-128-duplicate-bucket-boundary",
                       "64-token boundary, 4-token short and duplicate 64-token sample with dimensions=128", mrl_ids, 128,
                       "", std::vector<int64_t>{0, 1, 2},
                       {"text-at-bucket-64", "text-en-short", "text-at-bucket-64"});
  }
  {
    std::printf("\n[isolation: replacing/reordering companions]\n");
    struct Variant {
      std::string id;
      std::vector<std::string> case_ids;
      std::vector<int64_t> target_indices;
    };
    const std::vector<Variant> variants = {
        {"isolation-baseline-companions", {"text-en-short", "text-en-sentence", "text-zh-basic"}, {1}},
        {"isolation-replace-companion-with-64-token", {"text-en-short", "text-en-sentence", "text-at-bucket-64"}, {1}},
        {"isolation-target-moves-to-last", {"text-at-bucket-64", "text-code", "text-en-sentence"}, {2}},
        {"isolation-adjacent-duplicate-target", {"text-en-sentence", "text-en-sentence"}, {0, 1}},
    };
    const std::string target_id = "text-en-sentence";
    double worst_target_diff = 0.0;
    bool all_variants_ok = true;
    J variant_details = J::array();
    for (const auto &v : variants) {
      std::vector<std::string> texts;
      int64_t expected_tokens = 0;
      for (const std::string &id : v.case_ids) {
        for (const auto &c : reference.cases) {
          if (c.id == id) {
            texts.push_back(c.input);
            expected_tokens += static_cast<int64_t>(c.token_ids.size());
          }
        }
      }
      const EmbedReply reply = request_embedding(service.port, batch_body(texts));
      bool variant_ok = reply.status == 200 && reply.entries.size() == v.case_ids.size() &&
                        reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens;
      for (int64_t idx : v.target_indices) {
        if (idx < 0 || static_cast<std::size_t>(idx) >= reply.entries.size()) {
          variant_ok = false;
          continue;
        }
        const double diff = max_abs_diff(reply.entries[static_cast<std::size_t>(idx)].embedding,
                                         single768[target_id].entries[0].embedding);
        worst_target_diff = std::max(worst_target_diff, diff);
        variant_ok = variant_ok && diff == 0.0;
      }
      all_variants_ok = all_variants_ok && variant_ok;
      J d = J::object();
      d.set("variant", J(v.id));
      J ids_json = J::array();
      J texts_json = J::array();
      for (std::size_t i = 0; i < v.case_ids.size(); ++i) {
        ids_json.push(J(v.case_ids[i]));
        texts_json.push(J(texts[i]));
      }
      d.set("case_ids", std::move(ids_json));
      d.set("texts", std::move(texts_json));
      J target_idx_json = J::array();
      for (int64_t idx : v.target_indices) target_idx_json.push(J(idx));
      d.set("target_indices", std::move(target_idx_json));
      d.set("expected_prompt_tokens", J(expected_tokens));
      d.set("actual_prompt_tokens", J(reply.prompt_tokens));
      d.set("actual_total_tokens", J(reply.total_tokens));
      d.set("target_equals_single_exactly", J(variant_ok));
      variant_details.push(std::move(d));
    }
    J input = J::object();
    input.set("target_case_id", J(target_id));
    input.set("variants", std::move(variant_details));
    J expected = J::object();
    expected.set("each_variant_http_status", J(200LL));
    expected.set("target_vector_equals_single_exactly", J(true));
    expected.set("usage_equals_sum_of_member_tokens", J(true));
    J actual = J::object();
    actual.set("all_variants_ok", J(all_variants_ok));
    actual.set("max_abs_diff_target_vs_single", J(worst_target_diff));
    record_case(&cases, "isolation-companion-replacement-and-reordering", std::move(input), std::move(expected),
                std::move(actual), all_variants_ok);
  }

  // Rejections: each one must return a whole-request 400 error and the next valid batch must recover.
  std::printf("\n[whole-request rejections and recovery]\n");
  struct RejectSpec {
    std::string id;
    std::string body;
    std::vector<std::string> needles;
  };
  const std::string &overflow = reference.overflow_input;
  const std::string short_input = reference.cases[0].input;
  const std::string zh_input = reference.cases[2].input;
  const std::vector<RejectSpec> rejects = {
      {"reject-empty-array", R"({"input":[]})", {"empty", "input"}},
      {"reject-nonstring-number-at-index-1", "{\"input\":[" + ghostane::json::quote(short_input) + ",42]}",
       {"index 1", "string"}},
      {"reject-nonstring-null-at-index-1", "{\"input\":[" + ghostane::json::quote(short_input) + ",null]}",
       {"index 1", "string"}},
      {"reject-nonstring-object-at-index-1", "{\"input\":[" + ghostane::json::quote(short_input) +
                                              ",{\"text\":\"beta\"}]}",
       {"index 1", "string"}},
      {"reject-nonstring-single-element", R"({"input":[42]})", {"input"}},
      {"reject-overlong-at-middle-index-1", "{\"input\":[" + ghostane::json::quote(short_input) + "," +
                                                ghostane::json::quote(overflow) + "," + ghostane::json::quote(zh_input) + "]}",
       {"index 1", "too long", std::to_string(reference.overflow_token_count), "64"}},
      {"reject-overlong-at-last-index-2", "{\"input\":[" + ghostane::json::quote(short_input) + "," +
                                             ghostane::json::quote(zh_input) + "," + ghostane::json::quote(overflow) + "]}",
       {"index 2", "too long", std::to_string(reference.overflow_token_count), "64"}},
      {"reject-batch-unsupported-dimensions", "{\"input\":[" + ghostane::json::quote(short_input) +
                                                 "],\"dimensions\":384}", {"dimensions"}},
      {"reject-batch-unknown-input-type", "{\"input\":[" + ghostane::json::quote(short_input) +
                                            "],\"input_type\":\"unknown\"}", {"raw"}},
      {"reject-batch-base64-encoding", "{\"input\":[" + ghostane::json::quote(short_input) +
                                           "],\"encoding_format\":\"base64\"}", {"only 'float'"}},
  };
  const std::vector<std::string> recovery_inputs = {short_input, zh_input};
  const int64_t recovery_expected_tokens = 4 + 8;
  for (const RejectSpec &spec : rejects) {
    const EmbedReply reply = request_embedding(service.port, spec.body);
    bool needles_ok = reply.has_error_field;
    for (const std::string &needle : spec.needles) needles_ok = needles_ok && has(reply.error, needle);
    const bool rejection_ok = reply.status == 400 && reply.has_error_field && !reply.has_data_field && needles_ok;
    const EmbedReply recovered = request_embedding(service.port, batch_body(recovery_inputs));
    bool recovered_exact = recovered.status == 200 && recovered.entries.size() == 2 &&
                           recovered.prompt_tokens == recovery_expected_tokens &&
                           recovered.total_tokens == recovery_expected_tokens;
    if (recovered_exact) {
      recovered_exact = max_abs_diff(recovered.entries[0].embedding, single768["text-en-short"].entries[0].embedding) == 0.0 &&
                         max_abs_diff(recovered.entries[1].embedding, single768["text-zh-basic"].entries[0].embedding) == 0.0;
    }
    const bool pass = rejection_ok && recovered_exact;
    check(pass, spec.id + ": whole-request 400 with required diagnostics, no partial data, and exact next-batch recovery");
    J input = J::object();
    input.set("request_body", J(spec.body));
    input.set("member_token_counts_if_valid", J("overflow input has 77 evaluated tokens; batch includes valid 4- and 8-token items"));
    J expected = J::object();
    expected.set("http_status", J(400LL));
    expected.set("error_field_contains_all", J("see expected_needles"));
    J needles_json = J::array();
    for (const std::string &n : spec.needles) needles_json.push(J(n));
    expected.set("expected_needles", std::move(needles_json));
    expected.set("partial_data_field_absent", J(true));
    expected.set("next_valid_batch_http_status", J(200LL));
    expected.set("next_valid_batch_exact_single_match", J(true));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(reply.status)));
    actual.set("error", J(reply.error));
    actual.set("has_data_field", J(reply.has_data_field));
    actual.set("recovery_http_status", J(static_cast<long long>(recovered.status)));
    actual.set("recovery_prompt_tokens", J(recovered.prompt_tokens));
    actual.set("recovery_total_tokens", J(recovered.total_tokens));
    actual.set("recovery_exact_single_match", J(recovered_exact));
    record_case(&cases, spec.id, std::move(input), std::move(expected), std::move(actual), pass);
  }

  // Performance: same-process warm service, --metrics enabled, sequential client.
  std::printf("\n[performance: latency distribution and effective throughput]\n");
  const std::string perf_single_body = single_body("hello world");
  std::vector<std::string> official_inputs;
  for (const auto &c : reference.cases) official_inputs.push_back(c.input);
  const std::string perf_batch9_body = batch_body(official_inputs);
  const int64_t single_short_tokens = 4;
  const int64_t batch9_tokens = reference_token_sum;

  // Warm up the model, tokenizer, HTTP path and Core ML runtime; these are not counted.
  bool warmup_ok = true;
  for (int i = 0; i < 10; ++i) {
    const HttpResult r = post_json(service.port, "/v1/embeddings", perf_single_body);
    warmup_ok = warmup_ok && r.status == 200;
  }
  for (int i = 0; i < 5; ++i) {
    const HttpResult r = post_json(service.port, "/v1/embeddings", perf_batch9_body);
    warmup_ok = warmup_ok && r.status == 200;
  }
  check(warmup_ok, "performance warmup requests succeed before metrics baseline");

  // Host-independent memory sampler of the real child process while timed work runs.
  struct MemorySummary {
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> peak_rss{0};
    std::atomic<std::uint64_t> peak_footprint{0};
    std::atomic<long long> samples{0};
    std::string source = "libproc proc_pid_rusage(RUSAGE_INFO_V0), sampled every 10 ms";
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
  const long long before_embeddings_200 = metric_line_value(
      metrics_before, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"} ");
  const long long before_prompt_tokens = metric_line_value(metrics_before, "ghostane_embedding_prompt_tokens_total ");
  const long long before_total_tokens = metric_line_value(metrics_before, "ghostane_embedding_total_tokens_total ");

  J perf_scenarios = J::array();

  // Scenario 1: 200 separate single-string requests for one 4-token text.
  {
    constexpr int kIterations = 200;
    std::vector<double> latencies;
    latencies.reserve(kIterations);
    int status_ok = 0;
    const auto wall_start = Clock::now();
    HttpResult last;
    for (int i = 0; i < kIterations; ++i) {
      const auto t0 = Clock::now();
      last = post_json(service.port, "/v1/embeddings", perf_single_body);
      const auto t1 = Clock::now();
      latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      if (last.status == 200) ++status_ok;
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count();
    const EmbedReply last_reply = parse_embedding_reply(last);
    const bool valid_last = last_reply.status == 200 && last_reply.entries.size() == 1 &&
                            validate_vector(last_reply.entries[0].embedding, 768, nullptr) &&
                            last_reply.prompt_tokens == single_short_tokens && last_reply.total_tokens == single_short_tokens;
    const int64_t total_vectors = kIterations;
    const int64_t total_tokens = kIterations * single_short_tokens;
    const bool pass = status_ok == kIterations && valid_last;
    check(pass, "single-short performance scenario: all 200 requests return 200 and a valid 768-dim vector");
    J input = J::object();
    input.set("workload", J("single-short-768"));
    input.set("http", J("sequential client; one fresh HTTP/1.1 POST per request; no pipelining"));
    input.set("input", J("hello world"));
    input.set("input_tokens", J(single_short_tokens));
    input.set("requests", J(static_cast<long long>(kIterations)));
    input.set("vectors_per_request", J(1LL));
    input.set("warmup_requests", J(10LL));
    J expected = J::object();
    expected.set("http_status_200_count", J(static_cast<long long>(kIterations)));
    expected.set("total_vectors", J(total_vectors));
    expected.set("total_tokens", J(total_tokens));
    expected.set("latency_samples", J(static_cast<long long>(kIterations)));
    J actual = J::object();
    actual.set("http_status_200_count", J(static_cast<long long>(status_ok)));
    actual.set("last_response_valid_768_unit_vector", J(valid_last));
    actual.set("total_vectors", J(total_vectors));
    actual.set("total_tokens", J(total_tokens));
    actual.set("wall_ms", J(wall_ms));
    actual.set("latency", latency_summary(latencies));
    actual.set("effective_vectors_per_s", J(static_cast<double>(total_vectors) / (wall_ms / 1000.0)));
    actual.set("effective_tokens_per_s", J(static_cast<double>(total_tokens) / (wall_ms / 1000.0)));
    perf_scenarios.push(std::move(actual));
    // Store the scenario in the evidence cases with same input/expected/actual fields.
    J perf_case_actual = perf_scenarios.as_array().back();
    record_case(&cases, "perf-single-short-768", std::move(input), std::move(expected), std::move(perf_case_actual), pass);
  }

  // Scenario 2: 100 batch requests, each carrying all nine official samples (213 tokens).
  {
    constexpr int kIterations = 100;
    std::vector<double> latencies;
    latencies.reserve(kIterations);
    int status_ok = 0;
    const auto wall_start = Clock::now();
    HttpResult last;
    for (int i = 0; i < kIterations; ++i) {
      const auto t0 = Clock::now();
      last = post_json(service.port, "/v1/embeddings", perf_batch9_body);
      const auto t1 = Clock::now();
      latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      if (last.status == 200) ++status_ok;
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count();
    const EmbedReply last_reply = parse_embedding_reply(last);
    bool valid_last = last_reply.status == 200 && last_reply.entries.size() == 9 &&
                      last_reply.prompt_tokens == batch9_tokens && last_reply.total_tokens == batch9_tokens;
    if (valid_last) {
      for (std::size_t i = 0; i < 9; ++i) {
        valid_last = valid_last && last_reply.entries[i].index == static_cast<int64_t>(i) &&
                     validate_vector(last_reply.entries[i].embedding, 768, nullptr);
      }
    }
    const int64_t total_vectors = kIterations * 9;
    const int64_t total_tokens = kIterations * batch9_tokens;
    const bool pass = status_ok == kIterations && valid_last;
    check(pass, "batch-official-9 performance scenario: all 100 responses return 200 with 9 valid vectors and usage 213");
    J input = J::object();
    input.set("workload", J("batch-official-9-768"));
    input.set("http", J("sequential client; one fresh HTTP/1.1 POST per batch; no pipelining"));
    input.set("input", J("all 9 official reference inputs in order"));
    J token_counts = J::array();
    for (const auto &c : reference.cases) token_counts.push(J(static_cast<long long>(c.token_ids.size())));
    input.set("member_token_counts", std::move(token_counts));
    input.set("batch_input_tokens", J(batch9_tokens));
    input.set("requests", J(static_cast<long long>(kIterations)));
    input.set("vectors_per_request", J(9LL));
    input.set("warmup_requests", J(5LL));
    J expected = J::object();
    expected.set("http_status_200_count", J(static_cast<long long>(kIterations)));
    expected.set("total_vectors", J(total_vectors));
    expected.set("total_tokens", J(total_tokens));
    expected.set("latency_samples", J(static_cast<long long>(kIterations)));
    expected.set("each_response_data_entries", J(9LL));
    expected.set("each_response_prompt_tokens", J(batch9_tokens));
    J actual = J::object();
    actual.set("http_status_200_count", J(static_cast<long long>(status_ok)));
    actual.set("last_response_valid_27_order_usage", J(valid_last));
    actual.set("total_vectors", J(total_vectors));
    actual.set("total_tokens", J(total_tokens));
    actual.set("wall_ms", J(wall_ms));
    actual.set("latency", latency_summary(latencies));
    actual.set("effective_vectors_per_s", J(static_cast<double>(total_vectors) / (wall_ms / 1000.0)));
    actual.set("effective_tokens_per_s", J(static_cast<double>(total_tokens) / (wall_ms / 1000.0)));
    perf_scenarios.push(std::move(actual));
    J perf_case_actual = perf_scenarios.as_array().back();
    record_case(&cases, "perf-batch-official-9-768", std::move(input), std::move(expected), std::move(perf_case_actual), pass);
  }

  // Scenario 3: same 9-input workload sent as 9 separate single requests per round.
  {
    constexpr int kRounds = 20;
    constexpr int kPerRound = 9;
    std::vector<double> request_latencies;
    std::vector<double> round_latencies;
    request_latencies.reserve(kRounds * kPerRound);
    round_latencies.reserve(kRounds);
    std::vector<std::string> bodies;
    for (const auto &c : reference.cases) bodies.push_back(single_body(c.input));
    int status_ok = 0;
    const auto wall_start = Clock::now();
    for (int round = 0; round < kRounds; ++round) {
      const auto r0 = Clock::now();
      for (int item = 0; item < kPerRound; ++item) {
        const auto t0 = Clock::now();
        const HttpResult r = post_json(service.port, "/v1/embeddings", bodies[static_cast<std::size_t>(item)]);
        const auto t1 = Clock::now();
        request_latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        if (r.status == 200) ++status_ok;
      }
      const auto r1 = Clock::now();
      round_latencies.push_back(std::chrono::duration<double, std::milli>(r1 - r0).count());
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - wall_start).count();
    const int64_t total_requests = kRounds * kPerRound;
    const int64_t total_vectors = total_requests;
    const int64_t total_tokens = kRounds * batch9_tokens;
    const bool pass = status_ok == total_requests;
    check(pass, "single-request equivalent series: all 180 requests return HTTP 200");
    J input = J::object();
    input.set("workload", J("sequential-single-requests-official-9-768"));
    input.set("http", J("sequential client; 9 fresh HTTP/1.1 POSTs per round; no pipelining"));
    input.set("inputs", J("all 9 official reference inputs, one string per request"));
    input.set("rounds", J(static_cast<long long>(kRounds)));
    input.set("requests_per_round", J(static_cast<long long>(kPerRound)));
    input.set("total_requests", J(total_requests));
    J expected = J::object();
    expected.set("http_status_200_count", J(total_requests));
    expected.set("total_vectors", J(total_vectors));
    expected.set("total_tokens", J(total_tokens));
    expected.set("request_latency_samples", J(total_requests));
    expected.set("round_latency_samples", J(static_cast<long long>(kRounds)));
    J actual = J::object();
    actual.set("http_status_200_count", J(static_cast<long long>(status_ok)));
    actual.set("total_vectors", J(total_vectors));
    actual.set("total_tokens", J(total_tokens));
    actual.set("wall_ms", J(wall_ms));
    actual.set("request_latency", latency_summary(request_latencies));
    actual.set("round9_latency", latency_summary(round_latencies));
    actual.set("effective_vectors_per_s", J(static_cast<double>(total_vectors) / (wall_ms / 1000.0)));
    actual.set("effective_tokens_per_s", J(static_cast<double>(total_tokens) / (wall_ms / 1000.0)));
    perf_scenarios.push(std::move(actual));
    J perf_case_actual = perf_scenarios.as_array().back();
    record_case(&cases, "perf-single-request-series-equivalent-9", std::move(input), std::move(expected),
                std::move(perf_case_actual), pass);
  }

  const HttpResult metrics_after_http = http_request(service.port, "GET", "/metrics", "");
  const std::string metrics_after = metrics_after_http.body;
  if (!metrics_after_path.empty()) {
    check(write_file(metrics_after_path, metrics_after), "metrics after-snapshot written to " + metrics_after_path);
  }
  memory.stop.store(true);
  sampler.join();
  const long long after_embeddings_200 = metric_line_value(
      metrics_after, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"} ");
  const long long after_prompt_tokens = metric_line_value(metrics_after, "ghostane_embedding_prompt_tokens_total ");
  const long long after_total_tokens = metric_line_value(metrics_after, "ghostane_embedding_total_tokens_total ");
  const long long expected_perf_requests = 200 + 100 + 180;
  const long long expected_perf_tokens = 200 * single_short_tokens + 100 * batch9_tokens + 20 * batch9_tokens;
  const long long delta_requests = after_embeddings_200 - before_embeddings_200;
  const long long delta_prompt = after_prompt_tokens - before_prompt_tokens;
  const long long delta_total = after_total_tokens - before_total_tokens;
  const bool metrics_match = before_embeddings_200 >= 0 && after_embeddings_200 >= 0 && before_prompt_tokens >= 0 &&
                            after_prompt_tokens >= 0 && before_total_tokens >= 0 && after_total_tokens >= 0 &&
                            delta_requests == expected_perf_requests && delta_prompt == expected_perf_tokens &&
                            delta_total == expected_perf_tokens;
  check(metrics_match, "metrics deltas match performance workload (480 HTTP 200 requests, 26360 summed tokens)");

  {
    J input = J::object();
    input.set("snapshot", J("Prometheus /metrics before timed performance workload (after warmup)"));
    input.set("before_path", J(metrics_before_path));
    input.set("after_path", J(metrics_after_path));
    J expected = J::object();
    expected.set("embedding_200_request_delta", J(expected_perf_requests));
    expected.set("prompt_token_delta", J(expected_perf_tokens));
    expected.set("total_token_delta", J(expected_perf_tokens));
    J actual = J::object();
    actual.set("before_embedding_200_requests", J(before_embeddings_200));
    actual.set("after_embedding_200_requests", J(after_embeddings_200));
    actual.set("embedding_200_request_delta", J(delta_requests));
    actual.set("before_prompt_tokens", J(before_prompt_tokens));
    actual.set("after_prompt_tokens", J(after_prompt_tokens));
    actual.set("prompt_token_delta", J(delta_prompt));
    actual.set("before_total_tokens", J(before_total_tokens));
    actual.set("after_total_tokens", J(after_total_tokens));
    actual.set("total_token_delta", J(delta_total));
    record_case(&cases, "metrics-deltas-match-timed-workload", std::move(input), std::move(expected), std::move(actual),
                metrics_match);
  }

  {
    const double batch_throughput = perf_scenarios.as_array()[1].at("effective_vectors_per_s").as_number();
    const double single_series_throughput = perf_scenarios.as_array()[2].at("effective_vectors_per_s").as_number();
    J perf = J::object();
    perf.set("protocol", J("single process, warm cache, warm runtime, sequential HTTP/1.1 client, no pipelining; "
                           "latency includes TCP connect + send + full response receive; percentiles are descriptive "
                           "single-host observations, not an absolute performance bound"));
    perf.set("single_short_iterations", J(200LL));
    perf.set("batch_official9_iterations", J(100LL));
    perf.set("single_series_rounds", J(20LL));
    perf.set("warmup_single_requests", J(10LL));
    perf.set("warmup_batch_requests", J(5LL));
    perf.set("scenarios", perf_scenarios);
    perf.set("batch_vs_single_series_effective_vectors_ratio",
             J(single_series_throughput > 0.0 ? batch_throughput / single_series_throughput : 0.0));
    report.set("performance", std::move(perf));
  }

  {
    J m = J::object();
    m.set("source", J(memory.source));
    m.set("sample_count", J(memory.samples.load()));
    m.set("peak_rss_bytes", J(static_cast<long long>(memory.peak_rss.load())));
    m.set("peak_rss_mib", J(static_cast<double>(memory.peak_rss.load()) / (1024.0 * 1024.0)));
    m.set("peak_physical_footprint_bytes", J(static_cast<long long>(memory.peak_footprint.load())));
    m.set("peak_physical_footprint_mib", J(static_cast<double>(memory.peak_footprint.load()) / (1024.0 * 1024.0)));
    m.set("note", J("external kernel rusage sampled from the child pid while the timed workload ran; not a hard peak guarantee"));
    report.set("memory_observation", std::move(m));
  }

  // Stop the service, preserve its raw log and attach startup profile lines to evidence.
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
    for (const char *needle : {"listening on", "coreml cache decision=", "compute plan:", "gemma vision tower:",
                               "embedding engine ready", "ane quant:"}) {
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
  std::printf("\nT08 batch_text_blackbox_tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
