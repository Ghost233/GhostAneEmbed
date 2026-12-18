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

#include <algorithm>
#include <cerrno>
#include <array>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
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

struct MrlReferenceCase {
  std::string id;
  std::string input;
  std::vector<int64_t> token_ids;
  std::map<int64_t, std::vector<double>> embeddings;
};

struct MrlReference {
  std::vector<MrlReferenceCase> cases;
  std::vector<int64_t> dimensions;
  double cosine_min = 0.999;
  std::string model_id;
  std::string revision;
};

bool load_mrl_reference(const std::string &reference_dir, MrlReference *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/mrl_cases.json"), &error);
  if (!root.has_value()) {
    std::printf("FAIL mrl_cases.json does not parse: %s\n", error.c_str());
    return false;
  }
  const auto *model = root->find("model");
  const auto *ref = root->find("reference");
  const auto *cases = root->find("cases");
  if (!model || !ref || !cases) return false;
  out->model_id = model->find("id") ? model->find("id")->string : "";
  out->revision = model->find("revision") ? model->find("revision")->string : "";
  if (const auto *th = ref->find("cosine_min")) out->cosine_min = th->number;
  const auto *dims = ref->find("dimensions");
  if (!dims || dims->type != ghostane::json::Value::Type::Array) return false;
  for (const auto &dim : dims->array) {
    if (dim.type != ghostane::json::Value::Type::Number || !dim.number_is_integer) return false;
    out->dimensions.push_back(dim.integer);
  }
  if (out->dimensions != std::vector<int64_t>({128, 256, 512, 768})) return false;
  for (const auto &item : cases->array) {
    MrlReferenceCase c;
    c.id = item.find("id")->string;
    c.input = item.find("input")->string;
    bool ints_ok = false;
    c.token_ids = json_ints(*item.find("token_ids"), &ints_ok);
    if (!ints_ok) return false;
    const auto *mrl = item.find("mrl_embeddings");
    if (!mrl || mrl->type != ghostane::json::Value::Type::Object) return false;
    for (const int64_t dim : out->dimensions) {
      const auto *vec = mrl->find(std::to_string(dim));
      if (!vec) return false;
      bool ok = false;
      std::vector<double> values = json_numbers(*vec, &ok);
      if (!ok || values.size() != static_cast<std::size_t>(dim)) return false;
      c.embeddings[dim] = std::move(values);
    }
    out->cases.push_back(std::move(c));
  }
  return !out->cases.empty();
}

struct TaskPromptCase {
  std::string id;
  std::string input;
  bool has_input_type = false;
  std::string input_type;
  bool has_prompt_name = false;
  std::string prompt_name;
  std::string expected_prompt_text;
  bool template_added = false;
  bool preserved_existing_template = false;
  std::vector<int64_t> token_ids;
  std::vector<double> embedding;
};

struct TaskPromptReference {
  std::vector<TaskPromptCase> cases;
  double cosine_min = 0.999;
  std::string model_id;
  std::string revision;
  std::string overflow_input;
  int64_t overflow_raw_token_count = -1;
  int64_t overflow_query_token_count = -1;
  int64_t overflow_document_token_count = -1;
};

bool load_task_prompt_reference(const std::string &reference_dir, TaskPromptReference *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/task_prompt_cases.json"), &error);
  if (!root.has_value()) {
    std::printf("FAIL task_prompt_cases.json does not parse: %s\n", error.c_str());
    return false;
  }
  const auto *model = root->find("model");
  const auto *ref = root->find("reference");
  const auto *cases = root->find("cases");
  if (!model || !ref || !cases || cases->type != ghostane::json::Value::Type::Array) return false;
  out->model_id = model->find("id") ? model->find("id")->string : "";
  out->revision = model->find("revision") ? model->find("revision")->string : "";
  if (const auto *threshold = ref->find("cosine_min"); threshold && threshold->type == ghostane::json::Value::Type::Number) {
    out->cosine_min = threshold->number;
  }
  for (const auto &item : cases->array) {
    TaskPromptCase c;
    c.id = item.find("id")->string;
    c.input = item.find("input")->string;
    const auto *request = item.find("request");
    if (!request || request->type != ghostane::json::Value::Type::Object) return false;
    if (const auto *input_type = request->find("input_type")) {
      if (input_type->type != ghostane::json::Value::Type::String) return false;
      c.has_input_type = true;
      c.input_type = input_type->string;
    }
    if (const auto *prompt_name = request->find("prompt_name")) {
      if (prompt_name->type != ghostane::json::Value::Type::String) return false;
      c.has_prompt_name = true;
      c.prompt_name = prompt_name->string;
    }
    const auto *expected = item.find("expected");
    if (!expected || expected->type != ghostane::json::Value::Type::Object) return false;
    const auto *prompt_text = expected->find("prompt_text");
    if (!prompt_text || prompt_text->type != ghostane::json::Value::Type::String) return false;
    c.expected_prompt_text = prompt_text->string;
    if (const auto *added = expected->find("template_added"); added && added->type == ghostane::json::Value::Type::Boolean) {
      c.template_added = added->boolean;
    }
    if (const auto *preserved = expected->find("preserved_existing_template");
        preserved && preserved->type == ghostane::json::Value::Type::Boolean) {
      c.preserved_existing_template = preserved->boolean;
    }
    bool ints_ok = false;
    c.token_ids = json_ints(*item.find("token_ids"), &ints_ok);
    if (!ints_ok) return false;
    bool numbers_ok = false;
    c.embedding = json_numbers(*item.find("embedding"), &numbers_ok);
    if (!numbers_ok || c.embedding.size() != 768) return false;
    out->cases.push_back(std::move(c));
  }
  if (const auto *overflow = root->find("overflow")) {
    if (const auto *input = overflow->find("input"); input && input->type == ghostane::json::Value::Type::String) {
      out->overflow_input = input->string;
    }
    if (const auto *raw = overflow->find("raw_token_count"); raw && raw->number_is_integer) {
      out->overflow_raw_token_count = raw->integer;
    }
    if (const auto *query = overflow->find("query_token_count"); query && query->number_is_integer) {
      out->overflow_query_token_count = query->integer;
    }
    if (const auto *document = overflow->find("document_token_count"); document && document->number_is_integer) {
      out->overflow_document_token_count = document->integer;
    }
  }
  return !out->cases.empty() && !out->overflow_input.empty();
}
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
  // T03/T06 keep their legacy 64-token short-bucket contract under an explicit
  // -c 64; T07's gemma_long_text_blackbox covers the new default (-c 0 -> 8192),
  // all length buckets and explicit truncation.
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(service.port),
                                   "--cache-dir", cache_dir, "-c", "64"};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, args, build_env(service.home_dir, service.tmp_dir));
  return service;
}

// Waits until /health returns 200, asserting that the loading phase is 503 loading.
bool wait_ready_and_observe_loading(Service &service, int timeout_ms, bool *saw_loading_503,
                                    std::string *first_body, bool *metadata_loading_ok = nullptr) {
  *saw_loading_503 = false;
  bool metadata_probed = false;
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
      if (metadata_loading_ok && !metadata_probed) {
        metadata_probed = true;
        const HttpResult props = http_request(service.port, "GET", "/props", "");
        const HttpResult models = http_request(service.port, "GET", "/v1/models", "");
        *metadata_loading_ok =
            props.status == 503 && has(props.body, "\"status\":\"loading\"") && has(props.body, "\"ready\":false") &&
            models.status == 503 && has(models.body, "\"status\":\"loading\"") && has(models.body, "\"ready\":false");
      }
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
  bool valid_embedding = false;
  bool has_encoding_format_field = false;
  std::string object;
  int64_t dimensions = -1;
  std::string normalization;
  std::string index_signature;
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
  if (const auto *dimensions = root->find("dimensions"); dimensions && dimensions->number_is_integer) {
    reply.dimensions = dimensions->integer;
  }
  if (const auto *normalization = root->find("normalization");
      normalization && normalization->type == ghostane::json::Value::Type::String) {
    reply.normalization = normalization->string;
  }
  if (const auto *signature = root->find("index_signature");
      signature && signature->type == ghostane::json::Value::Type::String) {
    reply.index_signature = signature->string;
  }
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
  reply.valid_embedding = ok;
  reply.valid_shape = ok && reply.embedding.size() == 768;
  return reply;
}

std::string embedding_body(const std::string &input) {
  return "{\"input\":" + ghostane::json::quote(input) + "}";
}

constexpr const char *kExpectedWeightSourceSha =
    "e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8";
constexpr const char *kExpectedPreimage768 =
    "GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|"
    "weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|"
    "profile=fp16|compute_units=cpuAndNeuralEngine";

const char *expected_mrl_signature(int64_t dimensions) {
  switch (dimensions) {
    case 128:
      return "93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283";
    case 256:
      return "0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc";
    case 512:
      return "d9e55ece003da4ef35c77ea73645245ded04516d8b77d048898743cf1ba88859";
    case 768:
      return "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403";
    default:
      return "";
  }
}

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

bool integer_is(const ghostane::json::Value *value, int64_t expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::Number && value->number_is_integer &&
         value->integer == expected;
}

std::vector<double> truncate_and_normalize(const std::vector<double> &native, std::size_t dimensions) {
  double norm_squared = 0.0;
  for (std::size_t i = 0; i < dimensions; ++i) norm_squared += native[i] * native[i];
  const double norm = std::sqrt(norm_squared);
  std::vector<double> out;
  out.reserve(dimensions);
  for (std::size_t i = 0; i < dimensions; ++i) out.push_back(native[i] / norm);
  return out;
}

void verify_metadata_and_mrl(Service &service, const MrlReference &mrl) {
  std::printf("\n[T06: /props, /v1/models and IndexSignature]\n");
  const HttpResult props = http_request(service.port, "GET", "/props", "");
  const HttpResult props_again = http_request(service.port, "GET", "/props", "");
  const HttpResult models = http_request(service.port, "GET", "/v1/models", "");
  const HttpResult models_again = http_request(service.port, "GET", "/v1/models", "");
  check(props.status == 200, "GET /props ready returns 200");
  check(props.body == props_again.body, "GET /props is deterministic across repeated requests");
  check(models.status == 200, "GET /v1/models ready returns 200");
  check(models.body == models_again.body, "GET /v1/models is deterministic across repeated requests");
  const HttpResult post_props = http_request(service.port, "POST", "/props", "");
  check(post_props.status == 405 && has(post_props.body, "method not allowed"),
        "POST /props is rejected with 405");

  std::string error;
  const auto props_root = ghostane::json::parse(props.body, &error);
  const auto models_root = ghostane::json::parse(models.body, &error);
  check(props_root.has_value(), "/props body is strict JSON: " + error);
  check(models_root.has_value(), "/v1/models body is strict JSON: " + error);
  if (!props_root.has_value() || !models_root.has_value()) return;
  const ghostane::json::Value &p = *props_root;
  check(string_is(p.find("object"), "model") && string_is(p.find("id"), "embeddinggemma-2") &&
            string_is(p.find("model"), "embeddinggemma-2"),
        "/props reports model id embeddinggemma-2");
  check(integer_is(p.find("context_length"), 64), "/props context_length is 64 tokens");
  check(integer_is(p.find("output_dimensions"), 768), "/props output_dimensions is 768");
  check(string_is(p.find("normalization"), "l2"), "/props normalization is l2");
  check(string_is(p.find("profile"), "fp16"), "/props profile is fp16");
  check(string_is(p.find("compute_units"), "cpuAndNeuralEngine"), "/props compute_units is cpuAndNeuralEngine");
  check(string_is(p.find("function"), "embed_64") && integer_is(p.find("bucket_tokens"), 64),
        "/props reports the loaded embed_64 64-token function");
  check(string_is(p.find("weight_source_sha256"), kExpectedWeightSourceSha),
        "/props weight_source_sha256 matches the independent SHA-256 of the five read-only source files");
  check(string_is(p.find("weight_source_files") ? p.find("weight_source_files")->find(
                      "EmbeddingGemma2Text.mlpackage/Manifest.json")
                                                : nullptr,
                  "d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3"),
        "/props records the package Manifest.json SHA-256");
  check(string_is(p.find("weight_source_files") ? p.find("weight_source_files")->find(
                      "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel")
                                                : nullptr,
                  "2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430"),
        "/props records the Core ML model.mlmodel SHA-256");
  check(string_is(p.find("weight_source_files") ? p.find("weight_source_files")->find(
                      "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin")
                                                : nullptr,
                  "44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d"),
        "/props records the Core ML weight.bin SHA-256");
  check(string_is(p.find("weight_source_files") ? p.find("weight_source_files")->find("embeddings.bf16")
                                                : nullptr,
                  "56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877"),
        "/props records the external embeddings.bf16 SHA-256");
  check(string_is(p.find("weight_source_files") ? p.find("weight_source_files")->find("tokenizer.json")
                                                : nullptr,
                  "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
        "/props records tokenizer.json SHA-256");
  {
    const auto *modalities = p.find("modalities");
    const bool vision_resources_present =
        ::access((service.model_dir + "/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin").c_str(),
                 R_OK) == 0 &&
        ::access((service.model_dir + "/position_embeddings.f16").c_str(), R_OK) == 0;
    if (vision_resources_present) {
      check(modalities && modalities->type == ghostane::json::Value::Type::Array && modalities->array.size() == 3 &&
                string_is(&modalities->array[0], "text") && string_is(&modalities->array[1], "image") &&
                string_is(&modalities->array[2], "video"),
            "/props modalities is [text,image,video] when vision resources are present in the model directory");
    } else {
      check(modalities && modalities->type == ghostane::json::Value::Type::Array && modalities->array.size() == 1 &&
                string_is(&modalities->array[0], "text"),
            "/props modalities is [text]");
    }
  }
  {
    const auto *dims = p.find("mrl_dimensions");
    check(dims && dims->type == ghostane::json::Value::Type::Array && dims->array.size() == 4 &&
              integer_is(&dims->array[0], 128) && integer_is(&dims->array[1], 256) &&
              integer_is(&dims->array[2], 512) && integer_is(&dims->array[3], 768),
          "/props mrl_dimensions is [128, 256, 512, 768]");
  }
  check(string_is(p.find("index_signature"), expected_mrl_signature(768)),
        "/props default index_signature matches the independent 768-dim signature");
  check(string_is(p.find("index_signature_preimage"), kExpectedPreimage768),
        "/props exposes the exact signed preimage of the default signature");
  check(string_is(p.find("index_signature_algorithm"), "sha256") &&
            string_is(p.find("index_signature_scheme"), "GhostAneEmbed|index-signature-v1"),
        "/props declares the sha256 signature scheme");
  {
    const auto *signatures = p.find("index_signatures");
    bool all_ok = signatures && signatures->type == ghostane::json::Value::Type::Object &&
                  signatures->object.size() == 4;
    if (all_ok) {
      for (const int64_t dim : {128, 256, 512, 768}) {
        if (!string_is(signatures->find(std::to_string(dim)), expected_mrl_signature(dim))) all_ok = false;
      }
    }
    check(all_ok, "/props index_signatures matches independent fixtures for all four dimensions");
  }
  {
    const auto *data = models_root->find("data");
    check(string_is(models_root->find("object"), "list") && data &&
              data->type == ghostane::json::Value::Type::Array && data->array.size() == 1,
          "/v1/models is a list with one model");
    if (data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1) {
      const auto &m = data->array[0];
      check(string_is(m.find("id"), "embeddinggemma-2") && string_is(m.find("object"), "model"),
            "/v1/models data[0] is model embeddinggemma-2");
      check(integer_is(m.find("context_length"), 64) && integer_is(m.find("output_dimensions"), 768),
            "/v1/models data[0] reports context 64 and output dimensions 768");
      check(string_is(m.find("normalization"), "l2") &&
                string_is(m.find("weight_source_sha256"), kExpectedWeightSourceSha) &&
                string_is(m.find("profile"), "fp16") &&
                string_is(m.find("compute_units"), "cpuAndNeuralEngine"),
            "/v1/models data[0] reports normalization, weight source fingerprint and execution profile");
      check(string_is(m.find("index_signature"), expected_mrl_signature(768)),
            "/v1/models data[0] carries the default index signature");
      const auto *signatures = m.find("index_signatures");
      bool all_ok = signatures && signatures->type == ghostane::json::Value::Type::Object &&
                    signatures->object.size() == 4;
      if (all_ok) {
        for (const int64_t dim : {128, 256, 512, 768}) {
          if (!string_is(signatures->find(std::to_string(dim)), expected_mrl_signature(dim))) all_ok = false;
        }
      }
      check(all_ok, "/v1/models data[0] carries per-dimension index signatures matching fixtures");
    }
  }

  std::printf("\n[T06: MRL 128/256/512/768 vs official PyTorch FP32 reference]\n");
  std::map<int64_t, double> min_cosine_by_dim;
  for (const int64_t dim : mrl.dimensions) min_cosine_by_dim[dim] = 1.0;
  bool all_mrl_finite = true;
  bool all_mrl_norm_ok = true;
  bool all_mrl_usage_ok = true;
  bool all_mrl_signatures_ok = true;
  for (const MrlReferenceCase &c : mrl.cases) {
    std::map<int64_t, std::vector<double>> actual_by_dim;
    for (const int64_t dim : mrl.dimensions) {
      const std::string body = "{\"input\":" + ghostane::json::quote(c.input) +
                               ",\"dimensions\":" + std::to_string(dim) + "}";
      const EmbedReply reply = request_embedding(service.port, body);
      const std::string label = "MRL " + c.id + " dim=" + std::to_string(dim);
      const bool status_ok = reply.status == 200;
      check(status_ok, label + ": HTTP 200");
      if (!status_ok) {
        std::printf("  body: %.240s\n", reply.raw.c_str());
        continue;
      }
      check(reply.valid_embedding && reply.embedding.size() == static_cast<std::size_t>(dim),
            label + ": embedding has " + std::to_string(dim) + " numeric values");
      if (!reply.valid_embedding || reply.embedding.size() != static_cast<std::size_t>(dim)) continue;
      actual_by_dim[dim] = reply.embedding;
      bool finite = true;
      for (double v : reply.embedding) if (!std::isfinite(v)) finite = false;
      all_mrl_finite = all_mrl_finite && finite;
      const double norm = l2_norm(reply.embedding);
      const bool norm_ok = std::fabs(norm - 1.0) <= 1e-5;
      all_mrl_norm_ok = all_mrl_norm_ok && norm_ok;
      const auto &official = c.embeddings.at(dim);
      const double cos = cosine(reply.embedding, official);
      min_cosine_by_dim[dim] = std::min(min_cosine_by_dim[dim], cos);
      const int64_t expected_tokens = static_cast<int64_t>(c.token_ids.size());
      const bool usage_ok = reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens;
      all_mrl_usage_ok = all_mrl_usage_ok && usage_ok;
      const bool signature_ok = reply.model == "embeddinggemma-2" && reply.object == "embedding" &&
                                reply.index == 0 && reply.dimensions == dim && reply.normalization == "l2" &&
                                reply.index_signature == expected_mrl_signature(dim);
      all_mrl_signatures_ok = all_mrl_signatures_ok && signature_ok;
      check(finite, label + ": values are finite");
      check(norm_ok, label + ": L2 norm within 1e-5 of 1 (norm=" + std::to_string(norm) + ")");
      check(cos >= mrl.cosine_min, label + ": cosine vs official MRL reference >= " +
                                       std::to_string(mrl.cosine_min) + " (got " + std::to_string(cos) + ")");
      check(usage_ok, label + ": usage matches real token count " + std::to_string(expected_tokens));
      check(signature_ok, label + ": response carries dimensions, l2 normalization and the dimension signature");
    }
    if (actual_by_dim.count(768) != 0) {
      const std::vector<double> &native = actual_by_dim[768];
      for (const int64_t dim : {128, 256, 512}) {
        if (actual_by_dim.count(dim) == 0) continue;
        const std::vector<double> expected = truncate_and_normalize(native, static_cast<std::size_t>(dim));
        const std::vector<double> &actual = actual_by_dim[dim];
        double max_diff = 0.0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
          max_diff = std::max(max_diff, std::fabs(actual[i] - expected[i]));
        }
        check(max_diff <= 1e-5, "MRL " + c.id + " dim=" + std::to_string(dim) +
                                   ": equals leading slice of 768-dim response re-normalized (max diff " +
                                   std::to_string(max_diff) + ")");
      }
    }
    if (c.id == mrl.cases.front().id) {
      const EmbedReply omitted = request_embedding(service.port, embedding_body(c.input));
      check(omitted.status == 200 && omitted.dimensions == 768 && omitted.normalization == "l2" &&
                omitted.index_signature == expected_mrl_signature(768) &&
                omitted.embedding == actual_by_dim[768],
            "omitted dimensions defaults to 768 and matches explicit dimensions=768");
    }
  }
  check(all_mrl_finite, "all T06 MRL vectors are finite");
  check(all_mrl_norm_ok, "all T06 MRL vectors are L2-normalized");
  check(all_mrl_usage_ok, "all T06 MRL responses report real usage");
  check(all_mrl_signatures_ok, "all T06 MRL responses carry the correct per-dimension IndexSignature");
  for (const auto &entry : min_cosine_by_dim) {
    std::printf("  dim=%lld min_cosine=%.9f\n", static_cast<long long>(entry.first), entry.second);
  }

  std::printf("\n[T06: invalid dimensions and recovery]\n");
  const std::vector<std::string> invalid_dimensions = {
      "0", "-1", "-128", "64", "127", "257", "384", "513", "1024",
      "128.0", "256.5", "\"256\"", "true", "false", "null", "[256]", "{\"value\":256}"};
  for (const std::string &literal : invalid_dimensions) {
    const HttpResult rejected = post_json(service.port, "/v1/embeddings",
                                          "{\"input\":\"hello world\",\"dimensions\":" + literal + "}");
    check(rejected.status == 400 && has(rejected.body, "dimensions") && has(rejected.body, "\"error\""),
          "live dimensions=" + literal + " is rejected with HTTP 400 naming dimensions");
  }
  const auto recovery = request_embedding(service.port, "{\"input\":" + ghostane::json::quote(mrl.cases[0].input) +
                                                           ",\"dimensions\":128}");
  check(recovery.status == 200 && recovery.embedding.size() == 128 &&
            recovery.index_signature == expected_mrl_signature(128),
        "valid dimensions=128 request succeeds after invalid-dimension rejections");
}

std::string task_prompt_body(const TaskPromptCase &c) {
  std::string body = "{\"input\":" + ghostane::json::quote(c.input);
  if (c.has_input_type) body += ",\"input_type\":" + ghostane::json::quote(c.input_type);
  if (c.has_prompt_name) body += ",\"prompt_name\":" + ghostane::json::quote(c.prompt_name);
  body += "}";
  return body;
}

bool embeddings_equal(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size() || a.empty()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

void verify_task_prompts(Service &service, const TaskPromptReference &reference) {
  std::printf("\n[T05a: official EmbeddingGemma 2 task prompts, no duplicates and raw distinction]\n");
  std::map<std::string, std::vector<double>> by_id;
  double min_cos = 1.0;
  bool all_finite = true;
  bool all_norm_ok = true;
  bool all_usage_ok = true;
  for (const TaskPromptCase &c : reference.cases) {
    const EmbedReply reply = request_embedding(service.port, task_prompt_body(c));
    const std::string label = "task-prompt " + c.id;
    check(reply.status == 200, label + ": HTTP 200");
    if (reply.status != 200) {
      std::printf("  body: %.260s\n", reply.raw.c_str());
      continue;
    }
    check(reply.valid_embedding && reply.embedding.size() == 768, label + ": 768 numeric embedding values");
    if (!reply.valid_embedding || reply.embedding.size() != 768) continue;
    bool finite = true;
    for (const double v : reply.embedding) if (!std::isfinite(v)) finite = false;
    all_finite = all_finite && finite;
    const double norm = l2_norm(reply.embedding);
    const bool norm_ok = std::fabs(norm - 1.0) <= 1e-5;
    all_norm_ok = all_norm_ok && norm_ok;
    const int64_t expected_tokens = static_cast<int64_t>(c.token_ids.size());
    const bool usage_ok = reply.prompt_tokens == expected_tokens && reply.total_tokens == expected_tokens;
    all_usage_ok = all_usage_ok && usage_ok;
    const double cos = cosine(reply.embedding, c.embedding);
    min_cos = std::min(min_cos, cos);
    check(finite, label + ": values are finite");
    check(norm_ok, label + ": L2 norm within 1e-5 of 1 (norm=" + std::to_string(norm) + ")");
    check(usage_ok, label + ": usage matches the real prompt-inclusive token count " +
                          std::to_string(expected_tokens));
    check(cos >= reference.cosine_min, label + ": cosine vs official PyTorch reference >= " +
                                            std::to_string(reference.cosine_min) + " (got " +
                                            std::to_string(cos) + ")");
    check(reply.model == "embeddinggemma-2" && reply.object == "embedding" && reply.index == 0 &&
              reply.dimensions == 768 && reply.normalization == "l2" &&
              reply.index_signature == expected_mrl_signature(768),
          label + ": response fields, dimensions, normalization and index signature remain unchanged");
    by_id[c.id] = reply.embedding;
  }
  check(all_finite, "all T05a prompt vectors are finite");
  check(all_norm_ok, "all T05a prompt vectors are L2-normalized");
  check(all_usage_ok, "all T05a prompt usage counts include bos/eos and the applied template");
  std::printf("  T05a min_cosine=%.9f across %zu reference cases\n", min_cos, reference.cases.size());

  // Omitted input_type is exactly raw; explicit raw produces the identical response.
  const auto omitted = request_embedding(service.port, R"({"input":"What causes the northern lights?"})");
  const auto explicit_raw =
      request_embedding(service.port, R"({"input":"What causes the northern lights?","input_type":"raw"})");
  check(omitted.status == 200 && explicit_raw.status == 200 && omitted.raw == explicit_raw.raw,
        "omitted input_type and explicit input_type=raw are byte-identical responses");
  check(by_id.count("raw-omitted-en") && embeddings_equal(omitted.embedding, by_id["raw-omitted-en"]) &&
            embeddings_equal(explicit_raw.embedding, by_id["raw-omitted-en"]),
        "omitted input_type and explicit raw both match the official raw reference vector");
  const auto flat_query = request_embedding(
      service.port, R"({"input":{"text":"What causes the northern lights?","input_type":"query"}})");
  check(flat_query.status == 200 && by_id.count("query-search-en") &&
            embeddings_equal(flat_query.embedding, by_id["query-search-en"]),
        "flat text-only object input_type=query matches the official query reference vector");

  // raw, query and document must produce distinct vectors for the same text.
  if (by_id.count("raw-omitted-en") && by_id.count("query-search-en") && by_id.count("document-untitled-en")) {
    const auto &raw = by_id["raw-omitted-en"];
    const auto &query = by_id["query-search-en"];
    const auto &document = by_id["document-untitled-en"];
    const double cos_raw_query = cosine(raw, query);
    const double cos_raw_document = cosine(raw, document);
    const double cos_query_document = cosine(query, document);
    check(!embeddings_equal(raw, query) && cos_raw_query < 0.999,
          "raw and query vectors for the same text are distinct (cos=" + std::to_string(cos_raw_query) + ")");
    check(!embeddings_equal(raw, document) && cos_raw_document < 0.999,
          "raw and document vectors for the same text are distinct (cos=" + std::to_string(cos_raw_document) + ")");
    check(!embeddings_equal(query, document) && cos_query_document < 0.999,
          "query and document vectors for the same text are distinct (cos=" + std::to_string(cos_query_document) + ")");
  }

  // No duplicate templates: already formatted input and aliases match their canonical case.
  const std::vector<std::pair<std::string, std::string>> equal_pairs = {
      {"raw-literal-prefixed", "query-search-en"},
      {"query-already-prefixed", "query-search-en"},
      {"prompt-search-query-alias", "query-search-en"},
      {"document-already-untitled", "document-untitled-en"},
      {"prompt-search-document-alias", "document-untitled-en"},
  };
  for (const auto &pair : equal_pairs) {
    check(by_id.count(pair.first) && by_id.count(pair.second) &&
              embeddings_equal(by_id[pair.first], by_id[pair.second]),
          "task-prompt " + pair.first + " equals canonical " + pair.second +
              " (no duplicated or altered template)");
  }

  std::printf("\n[T05a: prefix-inclusive context budget, rejections and recovery]\n");
  const std::string overflow_raw =
      "{\"input\":" + ghostane::json::quote(reference.overflow_input) + "}";
  const EmbedReply raw_edge = request_embedding(service.port, overflow_raw);
  check(raw_edge.status == 200 && raw_edge.valid_embedding &&
            raw_edge.prompt_tokens == reference.overflow_raw_token_count &&
            reference.overflow_raw_token_count == 64,
        "raw input at the 64-token edge is served with real usage 64");
  const EmbedReply query_over = request_embedding(
      service.port, "{\"input\":" + ghostane::json::quote(reference.overflow_input) +
                         ",\"input_type\":\"query\"}");
  check(query_over.status == 400 && has(query_over.raw, "too long") && has(query_over.raw, "64") &&
            has(query_over.raw, std::to_string(reference.overflow_query_token_count)),
        "query template pushes the same text to " + std::to_string(reference.overflow_query_token_count) +
            " tokens and is rejected with 400 (no silent truncation)");
  const EmbedReply document_over = request_embedding(
      service.port, "{\"input\":" + ghostane::json::quote(reference.overflow_input) +
                         ",\"input_type\":\"document\"}");
  check(document_over.status == 400 && has(document_over.raw, "too long") && has(document_over.raw, "64") &&
            has(document_over.raw, std::to_string(reference.overflow_document_token_count)),
        "document template pushes the same text to " +
            std::to_string(reference.overflow_document_token_count) +
            " tokens and is rejected with 400 (no silent truncation)");

  const char *rejected_bodies[] = {
      R"({"input":"hi","input_type":"clustering"})",
      R"({"input":"hi","input_type":"Query"})",
      R"({"input":"hi","input_type":null})",
      R"({"input":"hi","input_type":[]})",
      R"({"input":"hi","prompt_name":"NoSuchTask"})",
      R"({"input":"hi","prompt_name":""})",
      R"({"input":"hi","prompt_name":123})",
      R"({"input":"hi","input_type":"query","prompt_name":"Classification"})",
      R"({"input":{"text":"cat","image":"/tmp/not-read.png"},"input_type":"query"})",
      R"({"input":{"text":"cat","image":"/tmp/not-read.png"},"prompt_name":"STS"})",
  };
  for (const char *body : rejected_bodies) {
    const HttpResult rejected = post_json(service.port, "/v1/embeddings", body);
    check(rejected.status == 400 && has(rejected.body, "\"error\""),
          std::string("invalid task-prefix request is rejected with 400: ") + body);
  }
  const HttpResult unknown_prompt =
      post_json(service.port, "/v1/embeddings", R"({"input":"hi","prompt_name":"NoSuchTask"})");
  check(unknown_prompt.status == 400 && has(unknown_prompt.body, "NoSuchTask") &&
            has(unknown_prompt.body, "prompt_name"),
        "unknown prompt_name diagnostic names the offending value");
  const HttpResult image_prefix =
      post_json(service.port, "/v1/embeddings", R"({"input":{"text":"cat","image":"/tmp/not-read.png"},"input_type":"query"})");
  check(image_prefix.status == 400 && has(image_prefix.body, "text-only"),
        "image input with a task prefix is rejected as text-only before media decoding");
  const EmbedReply recovery = request_embedding(service.port, overflow_raw);
  check(recovery.status == 200 && raw_edge.valid_embedding && embeddings_equal(recovery.embedding, raw_edge.embedding),
        "valid raw request recovers exactly after task-prefix and budget rejections");
}
void test_cli(const std::string &exe) {
  std::printf("\n[CLI: embedding flags and help]\n");
  const Capture help = run_capture(exe, {"--help"});
  check(exited_ok(help.status), "--help exits 0");
  for (const char *needle : {"-m", "--model", "/v1/embeddings", "--embedding", "--embeddings", "encoding_format",
                            "embeddinggemma-2", "--cache-dir", "embed_64", "64", "input_type",
                            "prompt_name", "query", "document", "SearchQuery", "title: none"}) {
    check(help.output.find(needle) != std::string::npos, std::string("--help mentions ") + needle);
  }
  const Capture bad_flag = run_capture(exe, {"--embedding=yes"});
  check(!exited_ok(bad_flag.status), "--embedding=yes is rejected as an unknown option");
}

void verify_ready_service(Service &service, const Reference &reference,
                          const MrlReference *mrl_reference, const TaskPromptReference *task_prompt_reference,
                          bool *saw_loading, const std::string &label,
                          bool check_full_suite) {
  std::string first_body;
  bool metadata_loading_ok = false;
  const bool ready = wait_ready_and_observe_loading(service, 360000, saw_loading, &first_body,
                                                    &metadata_loading_ok);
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
    check(metadata_loading_ok,
          label + ": /props and /v1/models returned 503 status=loading ready=false while loading");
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

  // encoding_format=float and explicit matching model binding (T04).
  {
    const ReferenceCase &c = reference.cases[0];
    const std::string body = "{\"input\":" + ghostane::json::quote(c.input) +
                             ",\"model\":\"embeddinggemma-2\",\"encoding_format\":\"float\"}";
    const auto reply = request_embedding(service.port, body);
    check(reply.status == 200 && reply.valid_shape, "explicit matching model + encoding_format=float returns 200");
    check(reply.model == "embeddinggemma-2", "explicit matching request model reports the instance model id");
    check(reply.embedding == baseline_embedding, "float encoding is deterministic and matches the default response");
    const auto wrong = request_embedding(service.port, "{\"input\":\"hi\",\"model\":\"wemm-b\"}");
    check(wrong.status == 400 && has(wrong.raw, "only serves") && has(wrong.raw, "embeddinggemma-2"),
          "mismatched model name is rejected with 400 instead of echoed or hot-switched");
  }

  // Rejections must be explicit and must not poison later requests.
  {
    const auto base64 = post_json(service.port, "/v1/embeddings",
                                  "{\"input\":\"hi\",\"encoding_format\":\"base64\"}");
    check(base64.status == 400 && has(base64.body, "float"), "encoding_format=base64 is rejected with 400");
    const auto empty_batch = post_json(service.port, "/v1/embeddings", "{\"input\":[]}");
    check(empty_batch.status == 400 && has(empty_batch.body, "empty"), "empty batch array is rejected with 400");
    const auto bad_batch = post_json(service.port, "/v1/embeddings", "{\"input\":[\"a\",42]}");
    check(bad_batch.status == 400 && has(bad_batch.body, "index 1"), "malformed batch element is rejected with its index");
    const auto missing = post_json(service.port, "/v1/embeddings", "{\"model\":\"x\"}");
    check(missing.status == 400 && has(missing.body, "input"), "missing input is rejected with 400");
    const auto dims = post_json(service.port, "/v1/embeddings", "{\"input\":\"hi\",\"dimensions\":384}");
    check(dims.status == 400 && has(dims.body, "dimensions"), "unsupported dimensions=384 is rejected with 400");
    const auto unknown = post_json(service.port, "/v1/embeddings", "{\"input\":\"hi\",\"nope\":1}");
    check(unknown.status == 400 && has(unknown.body, "unknown field"), "unknown fields are rejected with 400");
    const auto bad_type = post_json(service.port, "/v1/embeddings", "{\"input\":\"hi\",\"input_type\":\"bogus\"}");
    check(bad_type.status == 400 && has(bad_type.body, "input_type") && has(bad_type.body, "raw") &&
              has(bad_type.body, "query") && has(bad_type.body, "document"),
          "unsupported input_type values are rejected with 400 listing the supported semantics");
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
  if (mrl_reference != nullptr) verify_metadata_and_mrl(service, *mrl_reference);
  if (task_prompt_reference != nullptr) verify_task_prompts(service, *task_prompt_reference);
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
  MrlReference mrl_reference;
  if (!load_mrl_reference(reference_dir, &mrl_reference)) {
    std::printf("FAIL cannot load official MRL reference vectors from %s/mrl_cases.json\n",
                reference_dir.c_str());
    return 1;
  }
  TaskPromptReference task_prompt_reference;
  if (!load_task_prompt_reference(reference_dir, &task_prompt_reference)) {
    std::printf("FAIL cannot load official task prompt reference cases from %s/task_prompt_cases.json\n",
                reference_dir.c_str());
    return 1;
  }
  check(task_prompt_reference.model_id == "google/embeddinggemma-2" &&
            task_prompt_reference.revision == "f9972ac22e696a105c482202646979e33e4b5a1e" &&
            task_prompt_reference.cosine_min >= 0.999,
        "task prompt reference is pinned to google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e with cosine_min >= 0.999");
  check(mrl_reference.model_id == "google/embeddinggemma-2" &&
            mrl_reference.revision == "f9972ac22e696a105c482202646979e33e4b5a1e",
        "MRL reference is pinned to google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e");
  check(mrl_reference.cosine_min >= 0.999, "MRL reference threshold is at least 0.999");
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
    verify_ready_service(service, reference, &mrl_reference, &task_prompt_reference, &saw_loading, "omitted-flag", true);
    bool clean = false;
    cleanup_service(service, &clean);
    check(clean, "omitted-flag service shuts down cleanly on SIGTERM");
  }
  std::printf("\n[live service: --embedding]\n");
  {
    Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {"--embedding"});
    bool saw_loading = false;
    verify_ready_service(service, reference, &mrl_reference, nullptr, &saw_loading, "--embedding", false);
    bool clean = false;
    cleanup_service(service, &clean);
    check(clean, "--embedding service shuts down cleanly on SIGTERM");
  }
  std::printf("\n[live service: --embeddings]\n");
  {
    Service service = start_service(exe, model_dir, cache_dir, test_home, test_tmp, {"--embeddings"});
    bool saw_loading = false;
    verify_ready_service(service, reference, &mrl_reference, nullptr, &saw_loading, "--embeddings", false);
    bool clean = false;
    cleanup_service(service, &clean);
    check(clean, "--embeddings service shuts down cleanly on SIGTERM");
  }

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
