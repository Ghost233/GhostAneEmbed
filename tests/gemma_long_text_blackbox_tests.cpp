// Black-box acceptance tests for T07 EmbeddingGemma 2 long-text length buckets,
// -c/--ctx-size and explicit --allow-truncate, driven through the real engine
// process CLI/HTTP interface against independently generated official PyTorch
// reference vectors (long_cases.json).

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
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

extern char **environ;

namespace {

int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }
int count_of(const std::string &text, const std::string &needle) {
  if (needle.empty()) return 0;
  int count = 0;
  for (std::size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + needle.size())) ++count;
  return count;
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
std::string make_temp_path() {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t07-test-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back(0);
  const int fd = ::mkstemp(buffer.data());
  if (fd < 0) { std::perror("mkstemp"); std::exit(2); }
  ::close(fd);
  return std::string(buffer.data());
}
std::string make_temp_dir(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back(0);
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) { std::perror("mkdtemp"); std::exit(2); }
  return std::string(created);
}
void make_dirs(const std::string &path) {
  std::string current;
  for (const char c : path) {
    current.push_back(c);
    if (c == '/' && current.size() > 1) ::mkdir(current.c_str(), 0700);
  }
  ::mkdir(current.c_str(), 0700);
}

struct Child { pid_t pid = -1; std::string output_path; };
std::vector<std::string> build_env(const std::string &home, const std::string &tmpdir) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("HOME=", 0) == 0 || entry.rfind("CFFIXED_USER_HOME=", 0) == 0 ||
        entry.rfind("TMPDIR=", 0) == 0) continue;
    env.push_back(entry);
  }
  env.push_back("HOME=" + home);
  env.push_back("CFFIXED_USER_HOME=" + home);
  env.push_back("TMPDIR=" + tmpdir);
  return env;
}
Child spawn_child(const std::string &exe, const std::vector<std::string> &args, const std::vector<std::string> &env) {
  Child child;
  child.output_path = make_temp_path();
  const int out_fd = ::open(child.output_path.c_str(), O_WRONLY | O_TRUNC);
  if (out_fd < 0) { std::perror("open"); std::exit(2); }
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
  if (rc != 0) { std::fprintf(stderr, "cannot spawn %s: %s\n", exe.c_str(), std::strerror(rc)); std::exit(2); }
  return child;
}
int wait_for_exit(pid_t pid, int timeout_ms) {
  constexpr int kStepMs = 20;
  int waited = 0, status = 0;
  for (;;) {
    const pid_t result = ::waitpid(pid, &status, WNOHANG);
    if (result == pid) return status;
    if (result < 0 && errno != EINTR) return -1;
    if (waited >= timeout_ms) { ::kill(pid, SIGKILL); ::waitpid(pid, &status, 0); return status; }
    ::usleep(kStepMs * 1000);
    waited += kStepMs;
  }
}
int stop_child(Child &child) {
  if (child.pid <= 0) return -1;
  ::kill(child.pid, SIGTERM);
  const int status = wait_for_exit(child.pid, 30000);
  child.pid = -1;
  return status;
}
bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }
struct Capture { int status = -1; std::string output; };
Capture run_capture(const std::string &exe, const std::vector<std::string> &args, int timeout_ms = 15000) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) env.push_back(*item);
  Child child = spawn_child(exe, args, env);
  const int status = wait_for_exit(child.pid, timeout_ms);
  child.pid = -1;
  Capture capture{status, read_file(child.output_path)};
  ::unlink(child.output_path.c_str());
  return capture;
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
bool try_connect(std::uint16_t port, int timeout_ms) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;
  ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  bool connected = false;
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) connected = true;
  else if (errno == EINPROGRESS) {
    pollfd descriptor{fd, POLLOUT, 0};
    if (::poll(&descriptor, 1, timeout_ms) > 0) {
      int error = 0; socklen_t length = sizeof(error);
      ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &length);
      connected = error == 0;
    }
  }
  ::close(fd);
  return connected;
}
struct HttpResult { bool connected = false; int status = 0; std::string body; };
HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body, int timeout_s = 900) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{timeout_s, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET; addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    result.connected = true;
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (method == "POST") request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    request += "\r\n" + body;
    std::size_t sent = 0;
    while (sent < request.size()) {
      const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, 0);
      if (n <= 0) break;
      sent += static_cast<std::size_t>(n);
    }
    std::string raw; char buffer[16384];
    for (;;) { const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0); if (n <= 0) break; raw.append(buffer, static_cast<std::size_t>(n)); }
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
HttpResult post_json(std::uint16_t port, const std::string &path, const std::string &body, int timeout_s = 900) {
  return http_request(port, "POST", path, body, timeout_s);
}

std::vector<double> json_numbers(const ghostane::json::Value &value, bool *ok) {
  std::vector<double> out;
  *ok = value.type == ghostane::json::Value::Type::Array;
  if (!*ok) return out;
  for (const auto &item : value.array) {
    if (item.type != ghostane::json::Value::Type::Number) { *ok = false; return {}; }
    out.push_back(item.number);
  }
  return out;
}
double l2_norm(const std::vector<double> &v) { double s = 0.0; for (double x : v) s += x * x; return std::sqrt(s); }
double cosine(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  if (na <= 0.0 || nb <= 0.0) return -2.0;
  return dot / std::sqrt(na * nb);
}

struct LongCase {
  std::string id;
  std::string input;
  std::size_t token_count = 0;
  std::string function;
  std::size_t bucket_tokens = 0;
  std::string boundary;
  std::vector<double> embedding;
};
struct LongReference {
  std::vector<LongCase> cases;
  std::vector<std::pair<std::string, std::size_t>> buckets;
  double cosine_min = 0.999;
  std::string overflow_input;
  std::size_t overflow_token_count = 0;
  std::vector<double> truncated_embedding;
  std::size_t truncation_limit = 8192;
  std::string model_id, revision;
};
bool load_reference(const std::string &reference_dir, LongReference *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/long_cases.json"), &error);
  if (!root.has_value()) { std::printf("FAIL long_cases.json does not parse: %s\n", error.c_str()); return false; }
  if (const auto *model = root->find("model")) {
    if (const auto *v = model->find("id")) out->model_id = v->string;
    if (const auto *v = model->find("revision")) out->revision = v->string;
  }
  if (const auto *ref = root->find("reference")) { if (const auto *v = ref->find("cosine_min")) out->cosine_min = v->number; }
  if (const auto *buckets = root->find("buckets"); buckets && buckets->type == ghostane::json::Value::Type::Array) {
    for (const auto &b : buckets->array) out->buckets.emplace_back(b.find("function")->string, b.find("tokens")->integer);
  }
  const auto *cases = root->find("cases");
  if (!cases || cases->type != ghostane::json::Value::Type::Array) return false;
  for (const auto &item : cases->array) {
    LongCase c;
    c.id = item.find("id")->string;
    c.input = item.find("input")->string;
    c.token_count = static_cast<std::size_t>(item.find("token_count")->integer);
    c.function = item.find("bucket_function")->string;
    c.bucket_tokens = static_cast<std::size_t>(item.find("bucket_tokens")->integer);
    if (const auto *v = item.find("boundary")) c.boundary = v->string;
    bool ok = false;
    c.embedding = json_numbers(*item.find("embedding"), &ok);
    if (!ok || c.embedding.size() != 768) return false;
    out->cases.push_back(std::move(c));
  }
  const auto *overflow = root->find("overflow");
  if (overflow) {
    if (const auto *v = overflow->find("input")) out->overflow_input = v->string;
    if (const auto *v = overflow->find("token_count")) out->overflow_token_count = static_cast<std::size_t>(v->integer);
    const auto *trunc = overflow->find("truncation");
    if (trunc) {
      if (const auto *v = trunc->find("limit")) out->truncation_limit = static_cast<std::size_t>(v->integer);
      bool ok = false;
      out->truncated_embedding = json_numbers(*trunc->find("embedding"), &ok);
      if (!ok || out->truncated_embedding.size() != 768) return false;
    }
  }
  return !out->cases.empty() && out->overflow_token_count > 0 && !out->truncated_embedding.empty();
}

struct Reply {
  int status = 0;
  std::string raw;
  std::vector<double> embedding;
  std::string function;
  std::string error;
  int64_t bucket_tokens = -1;
  int64_t original_tokens = -1;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  bool truncated = false;
  bool has_truncated = false;
};
Reply request_embedding(std::uint16_t port, const std::string &input, int timeout_s = 900) {
  Reply reply;
  const HttpResult http = post_json(port, "/v1/embeddings", "{\"input\":" + ghostane::json::quote(input) + "}", timeout_s);
  reply.status = http.status; reply.raw = http.body;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root.has_value()) return reply;
  if (const auto *v = root->find("error"); v && v->type == ghostane::json::Value::Type::String) reply.error = v->string;
  if (const auto *v = root->find("function"); v && v->type == ghostane::json::Value::Type::String) reply.function = v->string;
  if (const auto *v = root->find("bucket_tokens"); v && v->number_is_integer) reply.bucket_tokens = v->integer;
  if (const auto *v = root->find("original_tokens"); v && v->number_is_integer) reply.original_tokens = v->integer;
  if (const auto *v = root->find("truncated"); v && v->type == ghostane::json::Value::Type::Boolean) { reply.has_truncated = true; reply.truncated = v->boolean; }
  if (const auto *usage = root->find("usage")) {
    if (const auto *v = usage->find("prompt_tokens"); v && v->number_is_integer) reply.prompt_tokens = v->integer;
    if (const auto *v = usage->find("total_tokens"); v && v->number_is_integer) reply.total_tokens = v->integer;
  }
  if (http.status == 200) {
    const auto *data = root->find("data");
    if (data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1) {
      const auto *embedding = data->array[0].find("embedding");
      if (embedding) { bool ok = false; reply.embedding = json_numbers(*embedding, &ok); if (!ok) reply.embedding.clear(); }
    }
  }
  return reply;
}

struct Service { Child child; std::uint16_t port = 0; };
Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir, const std::vector<std::string> &extra_args) {
  Service service;
  service.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(service.port),
                                   "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir));
  return service;
}
bool wait_ready(Service &service, int timeout_ms) {
  while (timeout_ms > 0) {
    if (try_connect(service.port, 100)) {
      const HttpResult health = http_request(service.port, "GET", "/health", "", 10);
      if (health.status == 200 && has(health.body, "\"status\":\"ok\"")) return true;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(50 * 1000);
    timeout_ms -= 50;
  }
  return false;
}
void cleanup_service(Service &service, bool *clean_exit) {
  const int status = stop_child(service.child);
  if (clean_exit) *clean_exit = exited_ok(status);
  ::unlink(service.child.output_path.c_str());
}

bool vector_valid(const std::vector<double> &v, std::size_t dim, double *norm_out) {
  if (v.size() != dim) return false;
  for (double x : v) if (!std::isfinite(x)) return false;
  const double norm = l2_norm(v);
  if (norm_out) *norm_out = norm;
  return std::fabs(norm - 1.0) <= 0.005;
}

void test_cli(const std::string &exe) {
  std::printf("\n[T07 CLI: help and invalid context sizes]\n");
  const Capture help = run_capture(exe, {"--help"});
  check(exited_ok(help.status), "--help exits 0");
  check(has(help.output, "-c, --ctx-size") && has(help.output, "--allow-truncate"),
        "--help lists -c/--ctx-size and --allow-truncate");
  check(has(help.output, "8192") && has(help.output, "reject") && has(help.output, "evaluated"),
        "--help explains 8192 bound, default rejection and evaluated usage under explicit truncation");
  for (const std::string &bad : {std::string("8193"), std::string("-1"), std::string("abc"), std::string("1.5")}) {
    const Capture capture = run_capture(exe, {"-c", bad});
    check(WIFEXITED(capture.status) && WEXITSTATUS(capture.status) == 2 && has(capture.output, "ctx-size"),
          "real process rejects -c " + bad + " with exit code 2 and ctx-size diagnostic");
  }
  const Capture missing = run_capture(exe, {"--ctx-size"});
  check(WIFEXITED(missing.status) && WEXITSTATUS(missing.status) == 2, "--ctx-size without value exits 2");
}

void verify_default_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                            const std::string &home, const std::string &tmp, const LongReference &reference) {
  std::printf("\n[T07 service A: default -c 0 -> 8192, all 26 bucket boundaries, overlong 400]\n");
  Service service = start_service(exe, model_dir, cache_dir, home, tmp, {});
  check(wait_ready(service, 600000), "default-context service becomes ready");
  if (service.child.pid < 0) return;
  const HttpResult props = http_request(service.port, "GET", "/props", "", 30);
  check(props.status == 200, "/props returns 200");
  {
    std::string error;
    const auto root = ghostane::json::parse(props.body, &error);
    check(root.has_value(), "/props is strict JSON: " + error);
    if (root.has_value()) {
      auto int_field = [&](const char *key) -> int64_t { const auto *v = root->find(key); return v && v->number_is_integer ? v->integer : -1; };
      auto str_field = [&](const char *key) -> std::string { const auto *v = root->find(key); return v && v->type == ghostane::json::Value::Type::String ? v->string : ""; };
      check(int_field("context_length") == 8192, "-c 0 reports model default context_length=8192");
      check(int_field("max_context_length") == 8192, "/props reports max_context_length=8192");
      check(str_field("function") == "embed_64" && int_field("bucket_tokens") == 64,
            "startup primary function/bucket remains embed_64/64");
      check(root->find("allow_truncate") && root->find("allow_truncate")->type == ghostane::json::Value::Type::Boolean &&
                !root->find("allow_truncate")->boolean && str_field("truncation_policy") == "reject-overlong",
            "default serving declares allow_truncate=false and reject-overlong policy");
      check(str_field("profile") == "fp16" && str_field("compute_units") == "cpuAndNeuralEngine",
            "/props reports actual fp16 profile and cpuAndNeuralEngine compute units");
      const auto *buckets = root->find("length_buckets");
      bool buckets_ok = buckets && buckets->type == ghostane::json::Value::Type::Array &&
                        buckets->array.size() == reference.buckets.size();
      if (buckets_ok) {
        for (std::size_t i = 0; i < reference.buckets.size(); ++i) {
          const auto &b = buckets->array[i];
          const auto *fn = b.find("function"); const auto *tok = b.find("tokens");
          if (!fn || fn->string != reference.buckets[i].first || !tok || !tok->number_is_integer ||
              tok->integer != static_cast<int64_t>(reference.buckets[i].second)) { buckets_ok = false; break; }
        }
      }
      check(buckets_ok, "/props length_buckets lists all 13 functions and token sizes in ascending order");
    }
  }
  const std::string initial_log = read_file(service.child.output_path);
  check(has(initial_log, "embedding model loaded: model=embeddinggemma-2 function=embed_64 bucket=64 tokens") &&
            has(initial_log, "compute plan: function=embed_64") && has(initial_log, "neural_engine"),
        "startup loads only primary embed_64 and logs its neural_engine compute plan");
  check(!has(initial_log, "gemma text bucket lazy-loaded:"), "no longer bucket is loaded before its first request");
  check(has(initial_log, "gemma text context: context_length=8192 tokens max_context_length=8192 tokens") &&
            has(initial_log, "allow_truncate=false truncation_policy=reject-overlong"),
        "startup log records effective context, max context and truncation policy");

  std::map<std::string, double> min_cosine_by_function;
  std::map<std::string, double> max_norm_error_by_function;
  bool all_valid = true, all_usage = true, all_function = true;
  for (const LongCase &c : reference.cases) {
    const Reply reply = request_embedding(service.port, c.input);
    const std::string label = c.id + " [" + c.boundary + "]";
    const bool status_ok = reply.status == 200;
    check(status_ok, label + ": HTTP 200 (function=" + c.function + ", tokens=" + std::to_string(c.token_count) + ")");
    if (!status_ok) {
      std::printf("      response: %s\n", reply.raw.substr(0, 300).c_str());
      all_valid = false; continue;
    }
    double norm = 0.0;
    const bool finite_norm = vector_valid(reply.embedding, 768, &norm);
    all_valid = all_valid && finite_norm;
    const bool usage_ok = reply.prompt_tokens == static_cast<int64_t>(c.token_count) &&
                          reply.total_tokens == static_cast<int64_t>(c.token_count);
    all_usage = all_usage && usage_ok;
    const bool function_ok = reply.function == c.function && reply.bucket_tokens == static_cast<int64_t>(c.bucket_tokens) &&
                             reply.has_truncated && !reply.truncated &&
                             reply.original_tokens == static_cast<int64_t>(c.token_count);
    all_function = all_function && function_ok;
    const double cos = cosine(reply.embedding, c.embedding);
    if (min_cosine_by_function.find(c.function) == min_cosine_by_function.end()) min_cosine_by_function[c.function] = cos;
    else min_cosine_by_function[c.function] = std::min(min_cosine_by_function[c.function], cos);
    const double norm_error = std::fabs(norm - 1.0);
    if (max_norm_error_by_function.find(c.function) == max_norm_error_by_function.end()) max_norm_error_by_function[c.function] = norm_error;
    else max_norm_error_by_function[c.function] = std::max(max_norm_error_by_function[c.function], norm_error);
    check(finite_norm, label + ": 768 finite values, L2 norm within 0.005 of 1 (norm=" + std::to_string(norm) + ")");
    check(usage_ok, label + ": usage reports real evaluated tokens " + std::to_string(c.token_count));
    check(function_ok, label + ": response names executed function/bucket, truncated=false, original_tokens=" + std::to_string(c.token_count));
    check(cos >= reference.cosine_min, label + ": cosine vs official PyTorch FP32 reference >= 0.999 (actual " + std::to_string(cos) + ")");
  }
  check(all_valid, "all 26 boundary vectors are 768-d finite and L2-normalized");
  check(all_usage, "all 26 boundary responses report actual usage equal to boundary token count");
  check(all_function, "all 26 boundary responses report the selected bucket function/bucket and no truncation");
  for (const auto &entry : min_cosine_by_function) std::printf("  min_cosine %-16s %.9f\n", entry.first.c_str(), entry.second);

  // Every function beyond startup embed_64 was lazily loaded exactly once on first use.
  const std::string loaded_log = read_file(service.child.output_path);
  bool lazy_ok = true;
  for (const auto &bucket : reference.buckets) {
    const std::string marker = "gemma text bucket lazy-loaded: state=loaded function=" + bucket.first;
    if (bucket.first == "embed_64") {
      if (has(loaded_log, marker + " ")) lazy_ok = false;
    } else {
      if (count_of(loaded_log, marker + " ") != 1 ||
          !has(loaded_log, marker + " profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=" + std::to_string(bucket.second))) {
        lazy_ok = false;
      }
    }
  }
  check(lazy_ok, "each of the 12 longer bucket functions is lazily loaded exactly once from the shared compiled artifact");

  // Overlong by default: HTTP 400 with real token count, context limit and truncation hint.
  const HttpResult tokenize = post_json(service.port, "/tokenize", "{\"content\":" + ghostane::json::quote(reference.overflow_input) + "}", 60);
  {
    std::string error;
    const auto root = ghostane::json::parse(tokenize.body, &error);
    const auto *tokens = root ? root->find("tokens") : nullptr;
    check(tokenize.status == 200 && tokens && tokens->type == ghostane::json::Value::Type::Array &&
              tokens->array.size() == reference.overflow_token_count,
          "/tokenize independently reports the real overflow token count " + std::to_string(reference.overflow_token_count));
  }
  const Reply over = request_embedding(service.port, reference.overflow_input);
  std::printf("  overflow default response: %d %.240s\n", over.status, over.raw.c_str());
  check(over.status == 400 && has(over.raw, "too long") && has(over.raw, std::to_string(reference.overflow_token_count)) &&
            has(over.raw, "8192") && has(over.raw, "64") == false && has(over.raw, "--allow-truncate"),
        "default overlong 8302 tokens returns HTTP 400 naming real count, 8192-token context limit and --allow-truncate");
  check(has(over.raw, "8192-token"), "overlong diagnostic names the 8192-token configured context limit");
  const Reply recovery = request_embedding(service.port, "hello world");
  check(recovery.status == 200 && recovery.function == "embed_64" && recovery.prompt_tokens == 4,
        "valid request recovers after overlong rejection with the cached embed_64 path");
  bool clean = false;
  cleanup_service(service, &clean);
  check(clean, "default-context service shuts down cleanly on SIGTERM");
}

void verify_truncate_default_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                                     const std::string &home, const std::string &tmp, const LongReference &reference) {
  std::printf("\n[T07 service B: default context 8192 + --allow-truncate]\n");
  Service service = start_service(exe, model_dir, cache_dir, home, tmp, {"--allow-truncate"});
  check(wait_ready(service, 600000), "--allow-truncate service becomes ready");
  if (service.child.pid < 0) return;
  const HttpResult props = http_request(service.port, "GET", "/props", "", 30);
  check(props.status == 200 && has(props.body, "\"context_length\":8192") && has(props.body, "\"allow_truncate\":true") &&
            has(props.body, "\"truncation_policy\":\"explicit-truncate-to-context-limit\""),
        "/props reports context 8192, allow_truncate=true and explicit-truncate-to-context-limit policy");
  const Reply over = request_embedding(service.port, reference.overflow_input);
  std::printf("  truncated response: status=%d function=%s bucket=%lld usage=%lld original=%lld truncated=%d cosine=%.9f\n",
              over.status, over.function.c_str(), static_cast<long long>(over.bucket_tokens),
              static_cast<long long>(over.prompt_tokens), static_cast<long long>(over.original_tokens),
              over.truncated ? 1 : 0, cosine(over.embedding, reference.truncated_embedding));
  check(over.status == 200, "8302-token input with --allow-truncate returns HTTP 200");
  double norm = 0.0;
  check(vector_valid(over.embedding, 768, &norm), "truncated response has 768 finite L2-normalized values");
  check(over.function == "winl8192_b512" && over.bucket_tokens == 8192,
        "truncated 8192 evaluated tokens select winl8192_b512");
  check(over.prompt_tokens == 8192 && over.total_tokens == 8192,
        "usage.prompt_tokens/total_tokens report actual evaluated count 8192 (not original 8302)");
  check(over.has_truncated && over.truncated && over.original_tokens == static_cast<int64_t>(reference.overflow_token_count),
        "response explicitly marks truncated=true and original_tokens=8302");
  const double cos = cosine(over.embedding, reference.truncated_embedding);
  check(cos >= reference.cosine_min, "truncated response cosine vs official reference of the explicitly truncated [bos]+8190 prefix+[eos] sequence >= 0.999 (actual " + std::to_string(cos) + ")");
  const Reply within = request_embedding(service.port, "Hello world. ");
  check(within.status == 200 && within.has_truncated && !within.truncated && within.original_tokens == within.prompt_tokens &&
            within.function == "embed_64",
        "--allow-truncate leaves an input already within context untouched (truncated=false)");
  bool clean = false;
  cleanup_service(service, &clean);
  check(clean, "--allow-truncate service shuts down cleanly on SIGTERM");
}

void verify_explicit_context_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                                     const std::string &home, const std::string &tmp, const LongReference &reference) {
  std::printf("\n[T07 service C: explicit -c 128 without truncation]\n");
  Service service = start_service(exe, model_dir, cache_dir, home, tmp, {"--ctx-size", "128"});
  check(wait_ready(service, 600000), "-c 128 service becomes ready");
  if (service.child.pid < 0) return;
  const HttpResult props = http_request(service.port, "GET", "/props", "", 30);
  check(props.status == 200 && has(props.body, "\"context_length\":128") && has(props.body, "\"max_context_length\":8192") &&
            has(props.body, "\"allow_truncate\":false"),
        "-c 128 /props reports effective context 128, model max 8192, allow_truncate=false");
  const auto find_case = [&](const std::string &id) -> const LongCase & {
    for (const auto &c : reference.cases) if (c.id == id) return c;
    return reference.cases.front();
  };
  const LongCase &upper128 = find_case("embed_128-upper-128");
  const Reply ok = request_embedding(service.port, upper128.input);
  check(ok.status == 200 && ok.function == "embed_128" && ok.bucket_tokens == 128 && ok.prompt_tokens == 128 &&
            !ok.truncated && cosine(ok.embedding, upper128.embedding) >= reference.cosine_min,
        "-c 128 accepts exactly 128 tokens using embed_128 with official cosine >= 0.999");
  const LongCase &lower129 = find_case("embed_256-lower-129");
  const Reply over = request_embedding(service.port, lower129.input);
  std::printf("  -c 128 overflow response: %d %.240s\n", over.status, over.raw.c_str());
  check(over.status == 400 && has(over.raw, "too long") && has(over.raw, "129 tokens") && has(over.raw, "128-token") &&
            has(over.raw, "--allow-truncate"),
        "-c 128 rejects 129 tokens with HTTP 400 naming real 129-token count, 128-token limit and --allow-truncate");
  const Reply recovery = request_embedding(service.port, "hello world");
  check(recovery.status == 200 && recovery.function == "embed_64" && recovery.prompt_tokens == 4,
        "-c 128 service recovers after rejection and uses embed_64 for a short input");
  bool clean = false;
  cleanup_service(service, &clean);
  check(clean, "-c 128 service shuts down cleanly on SIGTERM");

  std::printf("\n[T07 service D: explicit -c 128 + --allow-truncate]\n");
  Service trunc = start_service(exe, model_dir, cache_dir, home, tmp, {"-c", "128", "--allow-truncate"});
  check(wait_ready(trunc, 600000), "-c 128 --allow-truncate service becomes ready");
  if (trunc.child.pid < 0) return;
  // 200-token input (bos + 198 content + eos): explicit truncation to 128 yields
  // bos + first 126 content tokens + eos, the same token sequence as upper128.
  std::string input_200;
  for (int i = 0; i < 198; ++i) input_200 += " cat";
  const Reply clipped = request_embedding(trunc.port, input_200);
  const double cos = cosine(clipped.embedding, upper128.embedding);
  std::printf("  -c 128 truncated: status=%d function=%s bucket=%lld usage=%lld original=%lld truncated=%d cosine=%.9f\n",
              clipped.status, clipped.function.c_str(), static_cast<long long>(clipped.bucket_tokens),
              static_cast<long long>(clipped.prompt_tokens), static_cast<long long>(clipped.original_tokens),
              clipped.truncated ? 1 : 0, cos);
  double norm = 0.0;
  check(clipped.status == 200 && vector_valid(clipped.embedding, 768, &norm),
        "-c 128 --allow-truncate truncates a 200-token input and returns a valid 200 response");
  check(clipped.function == "embed_128" && clipped.bucket_tokens == 128, "truncated input selects embed_128 bucket 128");
  check(clipped.prompt_tokens == 128 && clipped.total_tokens == 128 && clipped.original_tokens == 200 && clipped.truncated,
        "explicit truncation reports actual evaluated usage 128, original_tokens=200 and truncated=true");
  check(cos >= reference.cosine_min, "-c 128 truncated vector matches official reference of [bos]+126 prefix+[eos] (cosine " + std::to_string(cos) + ")");
  bool clean2 = false;
  cleanup_service(trunc, &clean2);
  check(clean2, "-c 128 --allow-truncate service shuts down cleanly on SIGTERM");
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 4) {
    std::fprintf(stderr, "usage: gemma_long_text_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir>\n");
    return 2;
  }
  const std::string exe = argv[1], model_dir = argv[2], reference_dir = argv[3];
  if (::access(exe.c_str(), X_OK) != 0) { std::fprintf(stderr, "not executable: %s\n", exe.c_str()); return 2; }
  if (model_dir.empty() || ::access(model_dir.c_str(), R_OK) != 0) {
    std::printf("SKIP  compatible EmbeddingGemma 2 Core ML package directory not provided or missing: '%s'\n", model_dir.c_str());
    return 77;
  }
  LongReference reference;
  if (!load_reference(reference_dir, &reference)) { std::printf("FAIL cannot load long_cases.json from %s\n", reference_dir.c_str()); return 1; }
  check(reference.model_id == "google/embeddinggemma-2" && reference.revision == "f9972ac22e696a105c482202646979e33e4b5a1e",
        "long reference pinned to google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e");
  check(reference.cosine_min >= 0.999, "reference threshold is at least 0.999");
  check(reference.cases.size() == 26 && reference.buckets.size() == 13, "long reference has 26 boundary cases across 13 buckets");
  check(reference.overflow_token_count > 8192 && reference.truncation_limit == 8192, "reference defines an overlong >8192 input and explicit 8192 truncation limit");

  test_cli(exe);
  std::string cache_dir;
  if (const char *env = std::getenv("GHOSTANE_TEST_CACHE_DIR"); env != nullptr && *env != '\0') cache_dir = env;
  else cache_dir = make_temp_dir("ghostane-t07-cache");
  make_dirs(cache_dir);
  const char *env_home = std::getenv("GHOSTANE_TEST_HOME");
  const std::string home = (env_home != nullptr && *env_home != '\0') ? env_home : make_temp_dir("ghostane-t07-home");
  const std::string tmp = home + "/tmp";
  make_dirs(home + "/Library/Caches");
  make_dirs(tmp);
  verify_default_service(exe, model_dir, cache_dir, home, tmp, reference);
  verify_truncate_default_service(exe, model_dir, cache_dir, home, tmp, reference);
  verify_explicit_context_service(exe, model_dir, cache_dir, home, tmp, reference);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
