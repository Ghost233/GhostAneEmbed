// Black-box acceptance tests for Gemma single-text embeddings (T03).
// The real service process is driven over its public CLI and HTTP interface
// against a compatible EmbeddingGemma 2 Core ML package and the pinned
// official google/embeddinggemma-2 PyTorch reference vectors.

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

#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-emb-test-XXXXXX";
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

int stop_child(Child &child) {
  if (child.pid <= 0) return -1;
  ::kill(child.pid, SIGTERM);
  const int status = wait_for_exit(child.pid, 15000);
  child.pid = -1;
  return status;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

struct Capture {
  int status = -1;
  std::string output;
};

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

std::vector<int64_t> json_ints(const ghostane::json::Value &value, bool *ok) {
  std::vector<int64_t> out;
  *ok = value.type == ghostane::json::Value::Type::Array;
  if (!*ok) return out;
  for (const auto &item : value.array) {
    if (item.type != ghostane::json::Value::Type::Number || !item.number_is_integer) {
      *ok = false;
      return {};
    }
    out.push_back(item.integer);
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
  if (!model || !ref || !cases) return false;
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
    bool ints_ok = false;
    c.token_ids = json_ints(*item.find("token_ids"), &ints_ok);
    if (!ints_ok) return false;
    out->cases.push_back(std::move(c));
  }
  return !out->cases.empty();
}

std::string default_cache_dir() {
  if (const char *dir = std::getenv("GHOSTANE_TEST_CACHE_DIR")) {
    if (*dir != '\0') return dir;
  }
  return make_temp_dir("ghostane-emb-cache");
}

struct Service {
  Child child;
  std::uint16_t port = 0;
  std::string model_dir;
  std::string cache_dir;
  std::string home_dir;
  std::string tmp_dir;
};

void make_dirs(const std::string &path) {
  std::string current;
  for (const char c : path) {
    current.push_back(c);
    if (c == '/' && current.size() > 1) ::mkdir(current.c_str(), 0700);
  }
  ::mkdir(current.c_str(), 0700);
}

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir,
                      const std::vector<std::string> &extra_args) {
  Service service;
  service.model_dir = model_dir;
  service.cache_dir = cache_dir;
  service.home_dir = home_dir;
  service.tmp_dir = tmp_dir;
  service.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(service.port),
                                   "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, args, build_env(service.home_dir, service.tmp_dir));
  return service;
}

// Waits until /health returns 200, asserting that the loading phase is 503 loading.
bool wait_ready_and_observe_loading(Service &service, int timeout_ms, bool *saw_loading_503,
                                    std::string *first_body) {
  *saw_loading_503 = false;
  const int start_ms = timeout_ms;
  bool connected = false;
  while (!connected && timeout_ms > 0) {
    if (try_connect(service.port, 100)) {
      connected = true;
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(10 * 1000);
    timeout_ms -= 10;
  }
  if (!connected) return false;
  while (timeout_ms > 0) {
    const HttpResult health = http_request(service.port, "GET", "/health", "");
    if (health.status == 503 && has(health.body, "loading")) {
      if (!*saw_loading_503 && first_body) *first_body = health.body;
      *saw_loading_503 = true;
    }
    if (health.status == 200 && has(health.body, "ok")) return true;
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(20 * 1000);
    timeout_ms -= 20;
  }
  (void)start_ms;
  return false;
}

void cleanup_service(Service &service, bool *clean_exit) {
  if (clean_exit) {
    *clean_exit = exited_ok(stop_child(service.child));
  } else {
    stop_child(service.child);
  }
  ::unlink(service.child.output_path.c_str());
}

struct EmbedReply {
  int status = 0;
  std::string raw;
  std::vector<double> embedding;
  std::string model;
  int64_t index = -1;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  bool valid_shape = false;
  bool has_encoding_format_field = false;
  std::string object;
};

EmbedReply request_embedding(std::uint16_t port, const std::string &body) {
  EmbedReply reply;
  const HttpResult http = post_json(port, "/v1/embeddings", body);
  reply.status = http.status;
  reply.raw = http.body;
  if (http.status != 200) return reply;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root.has_value()) return reply;
  bool ok = true;
  const auto *model = root->find("model");
  const auto *object = root->find("object");
  const auto *usage = root->find("usage");
  const auto *data = root->find("data");
  if (!model || !object || !usage || !data || model->type != ghostane::json::Value::Type::String ||
      object->string != "list" || data->array.size() != 1) return reply;
  reply.model = model->string;
  reply.object = object->string;
  if (const auto *p = usage->find("prompt_tokens"); p && p->number_is_integer) reply.prompt_tokens = p->integer;
  if (const auto *t = usage->find("total_tokens"); t && t->number_is_integer) reply.total_tokens = t->integer;
  const auto &entry = data->array[0];
  const auto *index = entry.find("index");
  const auto *obj = entry.find("object");
  const auto *emb = entry.find("embedding");
  if (!index || !index->number_is_integer || !obj || !emb) return reply;
  reply.index = index->integer;
  reply.object = obj->string;
  reply.has_encoding_format_field = entry.find("encoding_format") != nullptr;
  reply.embedding = json_numbers(*emb, &ok);
  reply.valid_shape = ok && reply.embedding.size() == 768;
  return reply;
}

std::string embedding_body(const std::string &input) {
  return "{\"input\":" + ghostane::json::quote(input) + "}";
}

void test_cli(const std::string &exe) {
  std::printf("\n[CLI: embedding flags and help]\n");
  const Capture help = run_capture(exe, {"--help"});
  check(exited_ok(help.status), "--help exits 0");
  for (const char *needle : {"-m", "--model", "/v1/embeddings", "--embedding", "--embeddings", "encoding_format",
                            "embeddinggemma-2", "--cache-dir", "embed_64", "64"}) {
    check(help.output.find(needle) != std::string::npos, std::string("--help mentions ") + needle);
  }
  const Capture bad_flag = run_capture(exe, {"--embedding=yes"});
  check(!exited_ok(bad_flag.status), "--embedding=yes is rejected as an unknown option");
}

void verify_ready_service(Service &service, const Reference &reference,
                          bool *saw_loading, const std::string &label, bool check_full_suite) {
  std::string first_body;
  const bool ready = wait_ready_and_observe_loading(service, 360000, saw_loading, &first_body);
  check(ready, label + ": service becomes ready (200 ok)");
  if (!ready) {
    const std::string log = read_file(service.child.output_path);
    std::printf("----- service log -----\n%s\n-----------------------\n", log.substr(0, 4000).c_str());
    cleanup_service(service, nullptr);
    return;
  }
  if (saw_loading) {
    check(*saw_loading && first_body.find("loading") != std::string::npos,
          label + ": /health returned 503 loading while the model was loading");
  }
  const HttpResult health = http_request(service.port, "GET", "/health", "");
  check(health.status == 200 && health.body.find("\"status\":\"ok\"") != std::string::npos,
        label + ": ready /health is 200 ok");
  if (!check_full_suite) {
    const auto reply = request_embedding(service.port, embedding_body(reference.cases[0].input));
    check(reply.status == 200 && reply.valid_shape, label + ": embedding still succeeds");
    return;
  }

  // /tokenize in directory mode must use tokenizer.json and match the raw ids.
  for (const ReferenceCase &c : reference.cases) {
    const HttpResult tok = post_json(service.port, "/tokenize",
                                     "{\"content\":" + ghostane::json::quote(c.input) + "}");
    std::string error;
    const auto parsed = ghostane::json::parse(tok.body, &error);
    bool ok = false;
    std::vector<int64_t> ids;
    if (tok.status == 200 && parsed && parsed->find("tokens")) ids = json_ints(*parsed->find("tokens"), &ok);
    check(ok && ids == c.token_ids, "tokenizer.json token ids match reference for " + c.id);
  }

  double min_cos = 1.0;
  bool all_finite = true;
  bool all_norm_ok = true;
  bool all_usage_ok = true;
  std::vector<double> baseline_embedding;
  for (const ReferenceCase &c : reference.cases) {
    const auto reply = request_embedding(service.port, embedding_body(c.input));
    check(reply.status == 200, "case " + c.id + ": HTTP 200");
    if (reply.status != 200) {
      std::printf("  body: %.300s\n", reply.raw.c_str());
      continue;
    }
    check(reply.valid_shape, "case " + c.id + ": data[0].embedding has 768 numbers");
    bool finite = true;
    for (double v : reply.embedding) if (!std::isfinite(v)) finite = false;
    all_finite = all_finite && finite;
    const double norm = l2_norm(reply.embedding);
    all_norm_ok = all_norm_ok && std::fabs(norm - 1.0) <= 0.005;
    const double cos = cosine(reply.embedding, c.embedding);
    min_cos = std::min(min_cos, cos);
    const int64_t expected_tokens = static_cast<int64_t>(c.token_ids.size());
    const bool usage_ok = reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens;
    all_usage_ok = all_usage_ok && usage_ok;
    const bool fields_ok = reply.index == 0 && reply.object == "embedding" && reply.model == "embeddinggemma-2" &&
                           !reply.has_encoding_format_field;
    check(fields_ok, "case " + c.id + ": model/object/index/embedding fields match");
    check(usage_ok, "case " + c.id + ": usage reports real tokens " + std::to_string(expected_tokens));
    check(finite, "case " + c.id + ": embedding values are finite");
    check(std::fabs(norm - 1.0) <= 0.005, "case " + c.id + ": embedding is L2-normalized (norm=" +
                                                 std::to_string(norm) + ")");
    check(cos >= reference.cosine_min, "case " + c.id + ": cosine vs official reference >= " +
                                             std::to_string(reference.cosine_min) + " (got " +
                                             std::to_string(cos) + ")");
    if (baseline_embedding.empty()) baseline_embedding = reply.embedding;
  }
  check(all_finite, "all reference cases produced finite vectors");
  check(all_norm_ok, "all reference cases are L2-normalized");
  check(all_usage_ok, "all reference cases reported real usage");

  // encoding_format=float and explicit model echo.
  {
    const ReferenceCase &c = reference.cases[0];
    const std::string body = "{\"input\":" + ghostane::json::quote(c.input) +
                             ",\"model\":\"my-embedding-index\",\"encoding_format\":\"float\"}";
    const auto reply = request_embedding(service.port, body);
    check(reply.status == 200 && reply.valid_shape, "explicit model + encoding_format=float returns 200");
    check(reply.model == "my-embedding-index", "explicit request model is echoed");
    check(reply.embedding == baseline_embedding, "float encoding is deterministic and matches the default response");
  }

  // Rejections must be explicit and must not poison later requests.
  {
    const auto base64 = post_json(service.port, "/v1/embeddings",
                                  "{\"input\":\"hi\",\"encoding_format\":\"base64\"}");
    check(base64.status == 400 && has(base64.body, "float"), "encoding_format=base64 is rejected with 400");
    const auto array = post_json(service.port, "/v1/embeddings", "{\"input\":[\"a\",\"b\"]}");
    check(array.status == 400 && has(array.body, "single string"), "batch input array is rejected in T03");
    const auto missing = post_json(service.port, "/v1/embeddings", "{\"model\":\"x\"}");
    check(missing.status == 400 && has(missing.body, "input"), "missing input is rejected with 400");
    const auto dims = post_json(service.port, "/v1/embeddings", "{\"input\":\"hi\",\"dimensions\":256}");
    check(dims.status == 400 && has(dims.body, "dimensions"), "dimensions (MRL) is rejected in T03");
    const auto unknown = post_json(service.port, "/v1/embeddings", "{\"input\":\"hi\",\"nope\":1}");
    check(unknown.status == 400 && has(unknown.body, "unknown field"), "unknown fields are rejected with 400");
    const auto bad_type = post_json(service.port, "/v1/embeddings", "{\"input\":\"hi\",\"input_type\":\"query\"}");
    check(bad_type.status == 400 && has(bad_type.body, "raw"), "non-raw input_type is rejected in T03");
    const std::string too_long = reference.overflow_input;
    const auto over = post_json(service.port, "/v1/embeddings",
                                "{\"input\":\"" + too_long + "\"}");
    std::printf("  too-long response: %d %.200s\n", over.status, over.body.c_str());
    check(!too_long.empty() && reference.overflow_token_count > 64,
          "reference defines an overflow input above the 64-token bucket");
    check(over.status == 400 && has(over.body, "too long") && has(over.body, "64") &&
              has(over.body, std::to_string(reference.overflow_token_count)),
          "input longer than the 64-token short bucket is rejected with 400 and the real token count");
    const auto after = request_embedding(service.port, embedding_body(reference.cases[0].input));
    check(after.status == 200 && after.embedding == baseline_embedding,
          "valid request still succeeds after rejections");
  }

  const std::string log = read_file(service.child.output_path);
  check(has(log, "compute plan") && has(log, "neural_engine"),
        "startup log records the Core ML compute plan with neural_engine preference");
  check(has(log, "embed_64"), "startup log names the loaded embed_64 function");
  check(has(log, "embeddinggemma-2"), "startup log names the model id");
  check(has(log, "loading") || has(log, "loaded"), "startup log records the loading lifecycle");
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 4) {
    std::fprintf(stderr, "usage: embedding_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir>\n");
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

  test_cli(exe);
  const std::string cache_dir = default_cache_dir();
  make_dirs(cache_dir);
  const char *env_home = std::getenv("GHOSTANE_TEST_HOME");
  const std::string test_home = (env_home != nullptr && *env_home != '\0') ? env_home : make_temp_dir("ghostane-emb-home");
  const std::string test_tmp = test_home + "/tmp";
  make_dirs(test_home + "/Library/Caches");
  make_dirs(test_tmp);

  std::printf("\n[live service: omitted flag]\n");
  {
    Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {});
    bool saw_loading = false;
    verify_ready_service(service, reference, &saw_loading, "omitted-flag", true);
    bool clean = false;
    cleanup_service(service, &clean);
    check(clean, "omitted-flag service shuts down cleanly on SIGTERM");
  }
  std::printf("\n[live service: --embedding]\n");
  {
    Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {"--embedding"});
    bool saw_loading = false;
    verify_ready_service(service, reference, &saw_loading, "--embedding", false);
    bool clean = false;
    cleanup_service(service, &clean);
    check(clean, "--embedding service shuts down cleanly on SIGTERM");
  }
  std::printf("\n[live service: --embeddings]\n");
  {
    Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {"--embeddings"});
    bool saw_loading = false;
    verify_ready_service(service, reference, &saw_loading, "--embeddings", false);
    bool clean = false;
    cleanup_service(service, &clean);
    check(clean, "--embeddings service shuts down cleanly on SIGTERM");
  }

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}