// Black-box acceptance tests for T15 EmbeddingGemma 2 high-precision GGUF
// import (F16 and BF16): real ghost-ane-embed process, /tokenize reference
// cases, official embedding reference vectors, generated cache assets, cold vs
// warm cache behavior, source-dtype cache isolation, read-only source
// preservation and malformed-GGUF diagnostics.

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
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "gemma_gguf_converter.h"
#include "gguf.h"
#include "json.h"
#include "json_dom.h"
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

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

std::map<std::string, long long> json_int_map(const ghostane::Json &object) {
  std::map<std::string, long long> out;
  for (const auto &entry : object.as_object()) out[entry.first] = entry.second.as_int64();
  return out;
}

const char *report_weight_count_key(const std::string &type_name) {
  if (type_name == "F32") return "f32_tensors";
  if (type_name == "F16") return "f16_tensors";
  if (type_name == "BF16") return "bf16_tensors";
  if (type_name == "Q8_0") return "q8_0_tensors";
  if (type_name == "IQ4_NL") return "iq4_nl_tensors";
  if (type_name == "IQ4_XS") return "iq4_xs_tensors";
  if (type_name == "Q2_K") return "q2_k_tensors";
  if (type_name == "Q3_K") return "q3_k_tensors";
  if (type_name == "Q4_K") return "q4_k_tensors";
  if (type_name == "Q5_K") return "q5_k_tensors";
  if (type_name == "Q6_K") return "q6_k_tensors";
  return "";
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

struct FileState {
  std::uint64_t inode = 0;
  long long mtime_ns = 0;
  std::uint64_t bytes = 0;
  std::string sha256;
  bool operator==(const FileState &other) const {
    return inode == other.inode && mtime_ns == other.mtime_ns && bytes == other.bytes && sha256 == other.sha256;
  }
};

FileState snapshot_file(const std::string &path) {
  FileState state;
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return state;
  state.inode = static_cast<std::uint64_t>(st.st_ino);
  state.mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
  state.bytes = static_cast<std::uint64_t>(st.st_size);
  try {
    state.sha256 = ghostane::sha256_file(path);
  } catch (...) {
    state.sha256 = "<unreadable>";
  }
  return state;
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
};

Child spawn_child(const std::string &exe, const std::vector<std::string> &args,
                  const std::vector<std::string> &env) {
  Child child;
  child.output_path = make_temp_path("ghostane-t14-log");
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

struct EmbedReply {
  int status = 0;
  std::string raw;
  std::vector<double> embedding;
  std::string model;
  int dimensions = 0;
  int prompt_tokens = 0;
  bool valid = false;
};

EmbedReply request_embedding(std::uint16_t port, const std::string &input, int dimensions = 0) {
  EmbedReply reply;
  std::string body = "{\"input\":" + ghostane::json::quote(input) + ",\"model\":\"embeddinggemma-2\",\"encoding_format\":\"float\"";
  if (dimensions != 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  const HttpResult http = http_request(port, "POST", "/v1/embeddings", body);
  reply.status = http.status;
  reply.raw = http.body;
  if (http.status != 200) return reply;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root.has_value()) return reply;
  if (const auto *model = root->find("model")) reply.model = model->string;
  if (const auto *dimensions_field = root->find("dimensions"); dimensions_field && dimensions_field->type == ghostane::json::Value::Type::Number) {
    reply.dimensions = static_cast<int>(dimensions_field->integer);
  }
  if (const auto *usage = root->find("usage")) {
    if (const auto *pt = usage->find("prompt_tokens"); pt && pt->type == ghostane::json::Value::Type::Number) {
      reply.prompt_tokens = static_cast<int>(pt->integer);
    }
  }
  const auto *data = root->find("data");
  if (!data || data->array.size() != 1) return reply;
  const auto *embedding = data->array[0].find("embedding");
  if (!embedding) return reply;
  bool ok = false;
  reply.embedding = json_numbers(*embedding, &ok);
  const int expected = dimensions == 0 ? 768 : dimensions;
  reply.valid = ok && reply.embedding.size() == static_cast<std::size_t>(expected);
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

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir) {
  Service service;
  service.port = reserve_free_port();
  const std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                         std::to_string(service.port), "--cache-dir", cache_dir};
  service.child = spawn_child(exe, args, build_env(home_dir, home_dir));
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
      ::usleep(100000);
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

bool stop_service(Service &service, RunResult &run) {
  const int status = stop_child(service.child);
  run.exit_status = status;
  if (run.log.empty()) run.log = read_file(service.child.output_path);
  ::unlink(service.child.output_path.c_str());
  return exited_ok(status);
}

std::string find_log_line(const std::string &log, const std::string &needle) {
  std::size_t start = 0;
  while (start < log.size()) {
    std::size_t end = log.find('\n', start);
    if (end == std::string::npos) end = log.size();
    const std::string line = log.substr(start, end - start);
    if (has(line, needle)) return line;
    start = end + 1;
  }
  return {};
}

std::string field(const std::string &line, const std::string &key) {
  const std::string needle = " " + key + "=";
  const std::size_t position = line.find(needle);
  if (position == std::string::npos) return "";
  const std::size_t value_start = position + needle.size();
  const std::size_t value_end = line.find(' ', value_start);
  return line.substr(value_start, value_end == std::string::npos ? std::string::npos : value_end - value_start);
}

double number_field(const std::string &line, const std::string &key) {
  const std::string value = field(line, key);
  if (value.empty()) return -1.0;
  try {
    return std::stod(value);
  } catch (...) {
    return -1.0;
  }
}

struct Case {
  std::string id;
  std::string input;
  std::vector<double> embedding;
  int token_count = 0;
};

struct Reference {
  std::vector<Case> cases;
  double cosine_min = 0.999;
  std::string overflow_input;
};

bool load_native_reference(const std::string &reference_dir, Reference *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/cases.json"), &error);
  if (!root.has_value()) return false;
  const auto *ref = root->find("reference");
  const auto *cases = root->find("cases");
  if (!ref || !cases) return false;
  if (const auto *threshold = ref->find("cosine_min")) out->cosine_min = threshold->number;
  if (const auto *overflow = root->find("overflow")) {
    if (const auto *input = overflow->find("input")) out->overflow_input = input->string;
  }
  for (const auto &item : cases->array) {
    Case c;
    c.id = item.find("id")->string;
    c.input = item.find("input")->string;
    if (const auto *tc = item.find("token_count")) c.token_count = static_cast<int>(tc->integer);
    bool ok = false;
    c.embedding = json_numbers(*item.find("embedding"), &ok);
    if (!ok) return false;
    out->cases.push_back(std::move(c));
  }
  return !out->cases.empty();
}

struct MrlCase {
  std::string id;
  std::string input;
  std::map<int, std::vector<double>> embeddings;
};

bool load_mrl_reference(const std::string &reference_dir, std::vector<MrlCase> *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/mrl_cases.json"), &error);
  if (!root.has_value()) return false;
  const auto *cases = root->find("cases");
  if (!cases || cases->type != ghostane::json::Value::Type::Array) return false;
  for (const auto &item : cases->array) {
    MrlCase c;
    c.id = item.find("id")->string;
    c.input = item.find("input")->string;
    const auto *mrl = item.find("mrl_embeddings");
    if (!mrl || mrl->type != ghostane::json::Value::Type::Object) return false;
    for (const int dim : {128, 256, 512, 768}) {
      const auto *value = mrl->find(std::to_string(dim));
      if (!value) return false;
      bool ok = false;
      std::vector<double> embedding = json_numbers(*value, &ok);
      if (!ok || embedding.size() != static_cast<std::size_t>(dim)) return false;
      c.embeddings[dim] = std::move(embedding);
    }
    out->push_back(std::move(c));
  }
  return !out->empty();
}

std::vector<long long> json_ints(const ghostane::json::Value &value, bool *ok) {
  std::vector<long long> out;
  *ok = value.type == ghostane::json::Value::Type::Array;
  if (!*ok) return out;
  for (const auto &item : value.array) {
    if (item.type != ghostane::json::Value::Type::Number) {
      *ok = false;
      return {};
    }
    out.push_back(item.integer);
  }
  return out;
}

void verify_tokenize_endpoints(std::uint16_t port, const std::string &tokenizer_cases_path) {
  std::printf("\n[HTTP /tokenize and /detokenize against pinned Gemma 4 reference cases]\n");
  std::string error;
  const auto root = ghostane::json::parse(read_file(tokenizer_cases_path), &error);
  check(root.has_value(), "tokenizer reference cases parse: " + error);
  if (!root.has_value()) return;
  const auto *tokenize_cases = root->find("tokenize_cases");
  const auto *detokenize_cases = root->find("detokenize_cases");
  check(tokenize_cases && tokenize_cases->type == ghostane::json::Value::Type::Array && detokenize_cases &&
            detokenize_cases->type == ghostane::json::Value::Type::Array,
        "tokenizer reference contains tokenize and detokenize case arrays");
  if (!tokenize_cases || !detokenize_cases) return;
  std::map<std::string, std::vector<long long>> ids_by_case;
  int tokenize_failures = 0;
  for (const auto &item : tokenize_cases->array) {
    bool ok = false;
    const std::vector<long long> expected = json_ints(*item.find("expected_ids"), &ok);
    if (!ok) {
      ++tokenize_failures;
      continue;
    }
    ids_by_case[item.find("id")->string] = expected;
    const bool add_special = item.find("add_special")->boolean;
    const bool parse_special = item.find("parse_special")->boolean;
    const std::string body = "{\"content\":" + ghostane::json::quote(item.find("text")->string) +
                             ",\"add_special\":" + (add_special ? "true" : "false") +
                             ",\"parse_special\":" + (parse_special ? "true" : "false") + "}";
    const HttpResult response = http_request(port, "POST", "/tokenize", body);
    bool matches = response.status == 200;
    if (matches) {
      std::string parse_error;
      const auto parsed = ghostane::json::parse(response.body, &parse_error);
      bool ints_ok = false;
      const auto *tokens = parsed.has_value() ? parsed->find("tokens") : nullptr;
      const std::vector<long long> actual = tokens ? json_ints(*tokens, &ints_ok) : std::vector<long long>{};
      matches = ints_ok && actual == expected;
    }
    if (!matches) ++tokenize_failures;
  }
  check(tokenize_failures == 0, "all " + std::to_string(tokenize_cases->array.size()) +
                                     " official /tokenize cases match exactly (" +
                                     std::to_string(tokenize_failures) + " failures)");
  int detokenize_failures = 0;
  for (const auto &item : detokenize_cases->array) {
    std::vector<long long> ids;
    if (const auto *from = item.find("from_tokenize")) {
      const auto it = ids_by_case.find(from->string);
      if (it == ids_by_case.end()) {
        ++detokenize_failures;
        continue;
      }
      ids = it->second;
    } else if (const auto *tokens = item.find("ids")) {
      bool ok = false;
      ids = json_ints(*tokens, &ok);
      if (!ok) {
        ++detokenize_failures;
        continue;
      }
    } else {
      ++detokenize_failures;
      continue;
    }
    std::string body = "{\"tokens\":[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (i != 0) body += ",";
      body += std::to_string(ids[i]);
    }
    body += "]";
    if (const auto *skip = item.find("skip_special_tokens")) {
      body += std::string(",\"skip_special_tokens\":") + (skip->boolean ? "true" : "false");
    }
    body += "}";
    const HttpResult response = http_request(port, "POST", "/detokenize", body);
    bool matches = response.status == 200;
    if (matches) {
      std::string parse_error;
      const auto parsed = ghostane::json::parse(response.body, &parse_error);
      const auto *content = parsed.has_value() ? parsed->find("content") : nullptr;
      matches = content && content->type == ghostane::json::Value::Type::String &&
                content->string == item.find("expected_text")->string;
    }
    if (!matches) ++detokenize_failures;
  }
  check(detokenize_failures == 0, "all " + std::to_string(detokenize_cases->array.size()) +
                                       " official /detokenize cases match exactly (" +
                                       std::to_string(detokenize_failures) + " failures)");
}

void test_props(std::uint16_t port, const std::string &expected_source_dtype) {
  std::printf("\n[HTTP metadata: /health, /props, /v1/models]\n");
  const HttpResult health = http_request(port, "GET", "/health", "");
  check(health.status == 200 && has(health.body, "\"status\":\"ok\""), "/health returns 200 ok once loaded");
  const HttpResult props = http_request(port, "GET", "/props", "");
  check(props.status == 200, "/props returns 200");
  std::string props_error;
  const auto root = ghostane::json::parse(props.body, &props_error);
  check(root.has_value(), "/props body is valid JSON");
  if (!root.has_value()) return;
  check(root->find("id") && root->find("id")->string == "embeddinggemma-2", "/props reports model id embeddinggemma-2");
  check(root->find("function") && root->find("function")->string == "embed_64", "/props reports function embed_64");
  check(root->find("bucket_tokens") && root->find("bucket_tokens")->integer == 64, "/props reports 64-token bucket");
  check(root->find("profile") && root->find("profile")->string == "fp16", "/props reports actual fp16 profile");
  check(root->find("compute_units") && root->find("compute_units")->string == "cpuAndNeuralEngine", "/props reports cpuAndNeuralEngine");
  check(root->find("output_dimensions") && root->find("output_dimensions")->integer == 768, "/props reports 768 dimensions");
  check(root->find("requested_quant") && root->find("requested_quant")->string == "original",
        "/props reports requested_quant original");
  check(root->find("source_dtype") && root->find("source_dtype")->string == expected_source_dtype,
        "/props reports actual source_dtype=" + expected_source_dtype);
  check(root->find("effective_profile") && root->find("effective_profile")->string == "fp16" &&
            root->find("weight_conversion") &&
            root->find("weight_conversion")->string == expected_source_dtype + "-to-coreml-fp16+bf16-embedding-table",
        "/props reports actual fp16 execution and GGUF weight conversion route");
  check(root->find("modalities") && root->find("modalities")->array.size() == 1 &&
            root->find("modalities")->array[0].string == "text",
        "/props reports text-only modalities for GGUF high-precision import");
  bool mrl_ok = false;
  if (const auto *mrl = root->find("mrl_dimensions")) {
    bool ok = true;
    std::vector<double> values = json_numbers(*mrl, &ok);
    mrl_ok = ok && values == std::vector<double>({128, 256, 512, 768});
  }
  check(mrl_ok, "/props reports MRL dimensions [128, 256, 512, 768]");
  std::string weight_sha;
  if (const auto *ws = root->find("weight_source_sha256")) weight_sha = ws->string;
  check(weight_sha.size() == 64, "/props reports the served weight-source SHA-256");
  const HttpResult models = http_request(port, "GET", "/v1/models", "");
  check(models.status == 200 && has(models.body, "\"object\":\"list\"") && has(models.body, "embeddinggemma-2"),
        "/v1/models lists embeddinggemma-2");
}

bool verify_native(std::uint16_t port, const Reference &reference, const std::string &label,
                   std::vector<double> *first_vector) {
  bool all_ok = true;
  double min_cos = 1.0;
  bool all_finite = true;
  for (const Case &c : reference.cases) {
    const EmbedReply reply = request_embedding(port, c.input);
    bool finite = reply.valid;
    for (double value : reply.embedding) finite = finite && std::isfinite(value);
    const double norm = l2_norm(reply.embedding);
    const double cos = cosine(reply.embedding, c.embedding);
    min_cos = std::min(min_cos, cos);
    all_finite = all_finite && finite;
    const bool ok = reply.status == 200 && reply.valid && finite && reply.model == "embeddinggemma-2" &&
                     std::fabs(norm - 1.0) <= 0.005 && cos >= reference.cosine_min &&
                     reply.prompt_tokens == c.token_count;
    if (!ok) {
      std::printf("  %s case %s failed: status=%d valid=%d finite=%d norm=%.9f cos=%.9f tokens=%d/%d\n",
                  label.c_str(), c.id.c_str(), reply.status, reply.valid, finite, norm, cos, reply.prompt_tokens,
                  c.token_count);
      all_ok = false;
    }
    if (first_vector != nullptr && first_vector->empty()) *first_vector = reply.embedding;
  }
  check(all_ok, label + ": all " + std::to_string(reference.cases.size()) +
                   " cases finite, L2-normalized, token counts exact, cosine >= " +
                   std::to_string(reference.cosine_min) + " (min " + std::to_string(min_cos) + ")");
  check(all_finite, label + ": all native embedding values finite");
  return all_ok;
}

bool verify_mrl(std::uint16_t port, const std::vector<MrlCase> &cases, const std::string &label,
                double cosine_min) {
  std::map<int, double> min_cos;
  bool all_finite = true;
  bool all_norm = true;
  bool all_size = true;
  for (const MrlCase &c : cases) {
    for (const int dim : {128, 256, 512, 768}) {
      const EmbedReply reply = request_embedding(port, c.input, dim);
      bool finite = reply.valid;
      for (double value : reply.embedding) finite = finite && std::isfinite(value);
      const double norm = l2_norm(reply.embedding);
      const double cos = cosine(reply.embedding, c.embeddings.at(dim));
      min_cos[dim] = min_cos.count(dim) == 0 ? cos : std::min(min_cos[dim], cos);
      all_finite = all_finite && finite;
      all_norm = all_norm && std::fabs(norm - 1.0) <= 0.005;
      all_size = all_size && reply.status == 200 && reply.valid && reply.dimensions == dim &&
                 reply.embedding.size() == static_cast<std::size_t>(dim);
      if (!(finite && std::fabs(norm - 1.0) <= 0.005 && cos >= cosine_min && reply.dimensions == dim)) {
        std::printf("  %s MRL case %s dim=%d invalid: status=%d returned_dims=%d finite=%d norm=%.9f cos=%.9f\n",
                    label.c_str(), c.id.c_str(), dim, reply.status, reply.dimensions, finite, norm, cos);
      }
    }
  }
  for (const int dim : {128, 256, 512, 768}) {
    check(min_cos[dim] >= cosine_min, label + ": MRL dimensions " + std::to_string(dim) +
                                   " cosine >= " + std::to_string(cosine_min) +
                                   " against reference (min " + std::to_string(min_cos[dim]) + ")");
  }
  check(all_size, label + ": all MRL replies echo the requested dimensions and vector length");
  check(all_finite, label + ": all MRL embedding values finite");
  check(all_norm, label + ": all MRL embeddings L2-normalized after renormalization");
  return all_size && all_finite && all_norm && min_cos[128] >= cosine_min && min_cos[256] >= cosine_min &&
         min_cos[512] >= cosine_min && min_cos[768] >= cosine_min;
}

std::uint32_t read_u32_at(const std::string &bytes, std::size_t offset) {
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[offset + i])) << (8 * i);
  return value;
}
std::uint64_t read_u64_at(const std::string &bytes, std::size_t offset) {
  std::uint64_t value = 0;
  for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[offset + i])) << (8 * i);
  return value;
}
void write_u32_at(std::string &bytes, std::size_t offset, std::uint32_t value) {
  for (int i = 0; i < 4; ++i) bytes[offset + i] = static_cast<char>((value >> (8 * i)) & 0xffu);
}
void write_u64_at(std::string &bytes, std::size_t offset, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) bytes[offset + i] = static_cast<char>((value >> (8 * i)) & 0xffu);
}

struct TensorEntry {
  std::size_t name_offset = 0;
  std::size_t dims_offset = 0;
  std::size_t type_offset = 0;
  std::size_t offset_offset = 0;
  std::uint32_t ndims = 0;
};

bool locate_tensor(std::string &header, const std::string &name, TensorEntry *out) {
  std::size_t pos = 0;
  while ((pos = header.find(name, pos)) != std::string::npos) {
    const std::size_t after = pos + name.size();
    if (pos >= 8 && read_u64_at(header, pos - 8) == name.size() && after + 4 <= header.size()) {
      const std::uint32_t ndims = read_u32_at(header, after);
      const std::size_t dims_offset = after + 4;
      const std::size_t type_offset = dims_offset + 8ull * ndims;
      const std::size_t offset_offset = type_offset + 4;
      if (ndims >= 1 && ndims <= 8 && offset_offset + 8 <= header.size()) {
        out->name_offset = pos;
        out->dims_offset = dims_offset;
        out->type_offset = type_offset;
        out->offset_offset = offset_offset;
        out->ndims = ndims;
        return true;
      }
    }
    ++pos;
  }
  return false;
}

bool patch_kv_string(std::string &header, const std::string &key, const std::string &replacement) {
  const std::size_t pos = header.find(key);
  if (pos == std::string::npos) return false;
  const std::size_t type_pos = pos + key.size();
  if (type_pos + 4 + 8 > header.size() || read_u32_at(header, type_pos) != 8) return false;
  const std::uint64_t length = read_u64_at(header, type_pos + 4);
  if (length != replacement.size() || type_pos + 12 + length > header.size()) return false;
  header.replace(type_pos + 12, static_cast<std::size_t>(length), replacement);
  return true;
}

template <typename Mutator>
bool write_modified_sparse_gguf(const std::string &source, const std::string &destination, Mutator mutate,
                                std::string *error) {
  ghostane::gguf::MappedModel model;
  if (!ghostane::gguf::read_model(source, &model, error)) return false;
  const std::size_t header_bytes = static_cast<std::size_t>(model.tensor_data_offset());
  std::ifstream in(source, std::ios::binary);
  std::string header(header_bytes, '\0');
  in.read(header.data(), static_cast<std::streamsize>(header.size()));
  if (in.gcount() != static_cast<std::streamsize>(header.size())) {
    if (error) *error = "cannot read source GGUF header";
    return false;
  }
  if (!mutate(header)) {
    if (error) *error = "mutation target not found in source GGUF header";
    return false;
  }
  {
    std::ofstream out(destination, std::ios::binary | std::ios::trunc);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!out) {
      if (error) *error = "cannot write derived GGUF header";
      return false;
    }
  }
  std::error_code ec;
  fs::resize_file(destination, fs::file_size(source, ec), ec);
  if (ec) {
    if (error) *error = "cannot extend derived sparse GGUF: " + ec.message();
    return false;
  }
  return true;
}

void verify_rejection(const std::string &exe, const std::string &source_path, const std::string &source_dtype,
                      const std::string &scratch, const std::string &home) {
  std::printf("\n[rejection diagnostics: malformed GGUF shapes/types/offsets/missing tensors]\n");
  auto run_reject = [&](const std::string &path, const std::vector<std::string> &needles,
                        const std::string &label) {
    const std::vector<std::string> args = {"-m", path, "--host", "127.0.0.1", "--port",
                                           std::to_string(reserve_free_port()), "--cache-dir", scratch + "/cache"};
    Child child = spawn_child(exe, args, build_env(home, home));
    const int status = wait_for_exit(child.pid, 30000);
    const std::string log = read_file(child.output_path);
    ::unlink(child.output_path.c_str());
    bool ok = exited_nonzero(status);
    for (const std::string &needle : needles) ok = ok && has(log, needle);
    check(ok, label);
    if (!ok) std::printf("  log: %.1200s\n", log.c_str());
  };
  fs::create_directories(scratch);
  const std::uint64_t source_size = fs::file_size(source_path);
  const bool q8 = source_dtype == "q8_0-gguf";
  int index = 0;
  auto derive = [&](const std::string &label, const std::vector<std::string> &needles,
                    std::function<bool(std::string &)> mutate) {
    const std::string path = scratch + "/derived-" + std::to_string(++index) + ".gguf";
    std::string error;
    check(write_modified_sparse_gguf(source_path, path, mutate, &error), label + ": derived header written (" + error + ")");
    run_reject(path, needles, label);
  };
  derive("missing tensor renamed (blk.0.proj.weight -> blk.0.pr0j.weight) rejected naming tensor and canonical slot",
         {"blk.0.proj.weight", "language_model.layers.0.ple_block.per_layer_projection.weight", "missing tensor"},
         [](std::string &header) {
           const std::string from = "blk.0.proj.weight";
           const std::string to = "blk.0.pr0j.weight";
           const std::size_t pos = header.find(from);
           if (pos == std::string::npos || from.size() != to.size()) return false;
           header.replace(pos, from.size(), to);
           return true;
         });
  derive("wrong tensor shape rejected with tensor name, actual and expected shapes",
         {"blk.0.ffn_down.weight", "[1024, 512]", "[2048, 512]", "expected"},
         [](std::string &header) {
           TensorEntry entry;
           if (!locate_tensor(header, "blk.0.ffn_down.weight", &entry) || entry.ndims != 2) return false;
           write_u64_at(header, entry.dims_offset, 1024);
           return true;
         });
  // T16c: per-tensor mixed F16/BF16/Q8_0/K/IQ4 types are now accepted for every
  // graph weight, so the unsupported-type rejection uses a genuinely unsupported
  // quantized ggml type (Q4_0, code 2) instead of a now-supported per-tensor mix.
  derive("unsupported graph tensor type Q4_0 rejected naming tensor, type, code and support set",
         {"blk.0.attn_v.weight", "Q4_0", "code 2", "unsupported ggml type", "IQ4_NL", "IQ4_XS"},
         [](std::string &header) {
           TensorEntry entry;
           if (!locate_tensor(header, "blk.0.attn_v.weight", &entry)) return false;
           write_u32_at(header, entry.type_offset, 2u);
           return true;
         });
  derive("unsupported quantized ggml type Q8_1 rejected with tensor name and support-set diagnostic",
         {"blk.0.attn_q.weight", "Q8_1", "code 9", "unsupported ggml type",
          "F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K"},
         [](std::string &header) {
           TensorEntry entry;
           if (!locate_tensor(header, "blk.0.attn_q.weight", &entry)) return false;
           write_u32_at(header, entry.type_offset, 9u);
           return true;
         });
  derive("misaligned tensor data offset rejected naming tensor and alignment",
         {"blk.0.attn_k.weight", "not aligned to 32 bytes"},
         [](std::string &header) {
           TensorEntry entry;
           if (!locate_tensor(header, "blk.0.attn_k.weight", &entry)) return false;
           write_u64_at(header, entry.offset_offset, read_u64_at(header, entry.offset_offset) + 1);
           return true;
         });
  derive("out-of-bounds tensor data offset rejected naming tensor and file size",
         {"blk.0.attn_k.weight", "out of bounds"},
         [source_size](std::string &header) {
           TensorEntry entry;
           if (!locate_tensor(header, "blk.0.attn_k.weight", &entry)) return false;
           write_u64_at(header, entry.offset_offset, (source_size / 32ull + 16ull) * 32ull);
           return true;
         });
  if (q8) {
    derive("Q8_0 block alignment violation rejected naming tensor and ne[0]",
           {"blk.0.attn_q.weight", "Q8_0 block alignment", "ne[0]=500", "multiple of 32"},
           [](std::string &header) {
             TensorEntry entry;
             if (!locate_tensor(header, "blk.0.attn_q.weight", &entry)) return false;
             write_u64_at(header, entry.dims_offset, 500);
             return true;
           });
    ghostane::gguf::MappedModel model;
    std::string model_error;
    if (ghostane::gguf::read_model(source_path, &model, &model_error)) {
      const ghostane::gguf::TensorInfo *target = model.find_tensor("blk.0.attn_q.weight");
      std::string last_name;
      for (const auto &tensor : model.tensors()) {
        if (tensor.absolute_offset + tensor.byte_size == source_size) last_name = tensor.name;
      }
      const std::string sparse = scratch + "/derived-" + std::to_string(++index) + ".gguf";
      std::string error;
      const bool written = write_modified_sparse_gguf(source_path, sparse, [](std::string &) { return true; }, &error);
      check(written, "Q8_0 derived sparse payload source prepared (" + error + ")");
      if (written && target != nullptr) {
        const int fd = ::open(sparse.c_str(), O_WRONLY);
        bool wrote = false;
        if (fd >= 0) {
          const unsigned char bad_scale[2] = {0x00, 0x7c};
          wrote = ::pwrite(fd, bad_scale, 2, static_cast<off_t>(target->absolute_offset)) == 2;
          ::close(fd);
        }
        check(wrote, "Q8_0 derived copy carries a non-finite FP16 block scale at the mapped payload offset");
        run_reject(sparse, {"blk.0.attn_q.weight", "non-finite Q8_0 scale", "block 0"},
                   "non-finite Q8_0 block scale rejected naming tensor and block");
      }
      if (!last_name.empty()) {
        const std::string truncated = scratch + "/derived-" + std::to_string(++index) + ".gguf";
        std::string trunc_error;
        const bool written_trunc = write_modified_sparse_gguf(
            source_path, truncated, [](std::string &) { return true; }, &trunc_error);
        std::error_code ec;
        if (written_trunc) fs::resize_file(truncated, source_size - 1, ec);
        check(written_trunc && !ec, "Q8_0 derived sparse copy truncated by one byte removes the final block");
        run_reject(truncated, {last_name, "exceeds file size"},
                   "Q8_0 tensor whose final block is truncated rejected with file bounds diagnostic");
      }
    } else {
      check(false, "Q8_0 rejection source parses read-only: " + model_error);
    }
  }
  derive("architecture metadata mismatch rejected naming general.architecture",
         {"general.architecture", "gemma-embeddingX", "gemma-embedding2"},
         [](std::string &header) { return patch_kv_string(header, "general.architecture", "gemma-embeddingX"); });
  {
    const std::string truncated = scratch + "/truncated.gguf";
    std::ifstream in(source_path, std::ios::binary);
    std::string prefix(32, '\0');
    in.read(prefix.data(), static_cast<std::streamsize>(prefix.size()));
    write_file(truncated, prefix);
    run_reject(truncated, {"unexpected end of file"}, "truncated GGUF header rejected with unexpected end of file");
  }
  {
    const std::string plain = scratch + "/not-a-gguf.bin";
    write_file(plain, "this is not a gguf file\n");
    run_reject(plain, {"not a GGUF file", "bad magic"}, "non-GGUF file rejected with bad magic diagnostic");
  }
}

void verify_k_quant_rejections(const std::string &exe, const std::string &source_path,
                               const std::string &source_label, const std::string &scratch,
                               const std::string &home) {
  std::printf("\n[%s K-quant layout rejection diagnostics]\n", source_label.c_str());
  ghostane::gguf::MappedModel model;
  std::string model_error;
  if (!ghostane::gguf::read_model(source_path, &model, &model_error)) {
    check(false, source_label + ": K-quant rejection source parses read-only: " + model_error);
    return;
  }
  const std::string tensor_name = "blk.0.attn_q.weight";
  const ghostane::gguf::TensorInfo *target = model.find_tensor(tensor_name);
  if (target == nullptr || !ghostane::gguf::is_k_quant_type(target->ggml_type)) {
    check(false, source_label + ": blk.0.attn_q.weight is a K-quant tensor for layout rejection checks");
    return;
  }
  const std::uint32_t type = target->ggml_type;
  const std::string type_name = target->type_name;
  const std::size_t block_bytes = static_cast<std::size_t>(ghostane::gguf::k_quant_block_bytes(type));
  std::size_t d_offset = 0;
  int dmin_offset = -1;
  switch (type) {
    case 10: d_offset = 80; dmin_offset = 82; break;
    case 11: d_offset = 108; break;
    case 12:
    case 13: d_offset = 0; dmin_offset = 2; break;
    case 14: d_offset = 208; break;
    default: break;
  }
  auto run_reject = [&](const std::string &path, const std::vector<std::string> &needles,
                        const std::string &label) {
    const std::vector<std::string> args = {"-m", path, "--host", "127.0.0.1", "--port",
                                           std::to_string(reserve_free_port()), "--cache-dir", scratch + "/k-cache"};
    Child child = spawn_child(exe, args, build_env(home, home));
    const int status = wait_for_exit(child.pid, 30000);
    const std::string log = read_file(child.output_path);
    ::unlink(child.output_path.c_str());
    bool ok = exited_nonzero(status);
    for (const std::string &needle : needles) ok = ok && has(log, needle);
    check(ok, label);
    if (!ok) std::printf("  log: %.1600s\n", log.c_str());
  };
  fs::create_directories(scratch);
  const std::uint64_t source_size = fs::file_size(source_path);
  int index = 0;
  auto derive = [&](const std::string &label, const std::vector<std::string> &needles,
                    std::function<bool(std::string &)> mutate) {
    const std::string path = scratch + "/" + source_label + "-k-derived-" + std::to_string(++index) + ".gguf";
    std::string error;
    check(write_modified_sparse_gguf(source_path, path, mutate, &error),
          label + ": derived header written (" + error + ")");
    run_reject(path, needles, label);
  };
  derive(source_label + " " + type_name + " super-block alignment violation rejected naming tensor, type and ne[0]",
         {tensor_name, type_name, "super-block alignment", "ne[0]=128", "multiple of 256"},
         [tensor_name](std::string &header) {
           TensorEntry entry;
           if (!locate_tensor(header, tensor_name, &entry)) return false;
           write_u64_at(header, entry.dims_offset, 128);
           return true;
         });
  {
    const std::string sparse = scratch + "/" + source_label + "-k-nonfinite-d-" + std::to_string(++index) + ".gguf";
    std::string error;
    const bool written = write_modified_sparse_gguf(source_path, sparse, [](std::string &) { return true; }, &error);
    check(written, source_label + ": derived sparse payload prepared for non-finite scale (" + error + ")");
    const int fd = ::open(sparse.c_str(), O_WRONLY);
    bool pwrite_ok = false;
    if (fd >= 0) {
      const unsigned char bad_scale[2] = {0x00, 0x7c};
      pwrite_ok = ::pwrite(fd, bad_scale, 2, static_cast<off_t>(target->absolute_offset + d_offset)) == 2;
      ::close(fd);
    }
    check(pwrite_ok, source_label + ": derived copy carries +inf FP16 d super-scale in block 0");
    run_reject(sparse,
               {tensor_name, type_name, "non-finite " + type_name + " scale d", "raw fp16 0x7c00", "block 0"},
               source_label + " non-finite " + type_name + " d super-scale rejected naming tensor, type, field and block 0");
  }
  if (dmin_offset >= 0) {
    const std::string sparse = scratch + "/" + source_label + "-k-nonfinite-dmin-" + std::to_string(++index) + ".gguf";
    std::string error;
    const bool written = write_modified_sparse_gguf(source_path, sparse, [](std::string &) { return true; }, &error);
    check(written, source_label + ": derived sparse payload prepared for non-finite dmin (" + error + ")");
    const int fd = ::open(sparse.c_str(), O_WRONLY);
    bool pwrite_ok = false;
    if (fd >= 0) {
      const unsigned char bad_scale[2] = {0x01, 0x7e};
      pwrite_ok = ::pwrite(fd, bad_scale, 2,
                           static_cast<off_t>(target->absolute_offset + block_bytes +
                                              static_cast<std::size_t>(dmin_offset))) == 2;
      ::close(fd);
    }
    check(pwrite_ok, source_label + ": derived copy carries NaN FP16 dmin super-scale in block 1");
    run_reject(sparse,
               {tensor_name, type_name, "non-finite " + type_name + " scale dmin", "raw fp16 0x7e01", "block 1"},
               source_label + " non-finite " + type_name + " dmin super-scale rejected naming tensor, type, field and block 1");
  }
  {
    std::string last_name;
    for (const auto &tensor : model.tensors()) {
      if (tensor.absolute_offset + tensor.byte_size == source_size) last_name = tensor.name;
    }
    if (!last_name.empty()) {
      const std::string truncated = scratch + "/" + source_label + "-k-truncated-" + std::to_string(++index) + ".gguf";
      std::string trunc_error;
      const bool written_trunc =
          write_modified_sparse_gguf(source_path, truncated, [](std::string &) { return true; }, &trunc_error);
      std::error_code ec;
      if (written_trunc) fs::resize_file(truncated, source_size - 1, ec);
      check(written_trunc && !ec, source_label + ": derived sparse copy truncated by one byte removes the final super-block byte");
      run_reject(truncated, {last_name, "exceeds file size"},
                 source_label + " truncated final super-block rejected naming tensor with file bounds diagnostic");
    }
  }
}

void verify_iq4_rejections(const std::string &exe, const std::string &source_path,
                           const std::string &source_label, const std::string &scratch,
                           const std::string &home) {
  std::printf("\n[%s IQ4_NL/IQ4_XS layout rejection diagnostics]\n", source_label.c_str());
  ghostane::gguf::MappedModel model;
  std::string model_error;
  if (!ghostane::gguf::read_model(source_path, &model, &model_error)) {
    check(false, source_label + ": IQ4 rejection source parses read-only: " + model_error);
    return;
  }
  auto run_reject = [&](const std::string &path, const std::vector<std::string> &needles,
                        const std::string &label) {
    const std::vector<std::string> args = {"-m", path, "--host", "127.0.0.1", "--port",
                                           std::to_string(reserve_free_port()), "--cache-dir", scratch + "/iq4-cache"};
    Child child = spawn_child(exe, args, build_env(home, home));
    const int status = wait_for_exit(child.pid, 30000);
    const std::string log = read_file(child.output_path);
    ::unlink(child.output_path.c_str());
    bool ok = exited_nonzero(status);
    for (const std::string &needle : needles) ok = ok && has(log, needle);
    check(ok, label);
    if (!ok) std::printf("  log: %.1600s\n", log.c_str());
  };
  fs::create_directories(scratch);
  int index = 0;
  for (const std::uint32_t type : {20u, 23u}) {
    const ghostane::gguf::TensorInfo *target = nullptr;
    for (const auto &tensor : model.tensors()) {
      if (tensor.ggml_type == type) {
        target = &tensor;
        break;
      }
    }
    if (target == nullptr) continue;
    const std::string tensor_name = target->name;
    const std::string type_name = target->type_name;
    const std::uint64_t block_elements = type == 20 ? ghostane::gguf::kIq4NlBlockElements
                                                    : ghostane::gguf::kIq4XsBlockElements;
    const std::uint64_t block_bytes = type == 20 ? ghostane::gguf::kIq4NlBlockBytes
                                                  : ghostane::gguf::kIq4XsBlockBytes;
    const std::uint64_t bad_ne0 = type == 20 ? 31 : 255;
    {
      const std::string path = scratch + "/" + source_label + "-iq4-align-" + std::to_string(++index) + ".gguf";
      std::string error;
      const bool written = write_modified_sparse_gguf(
          source_path, path,
          [tensor_name, bad_ne0](std::string &header) {
            TensorEntry entry;
            if (!locate_tensor(header, tensor_name, &entry)) return false;
            write_u64_at(header, entry.dims_offset, bad_ne0);
            return true;
          },
          &error);
      check(written, source_label + ": derived sparse header for " + type_name + " alignment (" + error + ")");
      run_reject(path,
                 {tensor_name, type_name, "block alignment", "ne[0]=" + std::to_string(bad_ne0),
                  "multiple of " + std::to_string(block_elements)},
                 source_label + " " + type_name + " block alignment violation rejected naming tensor, type and ne[0]");
    }
    {
      const std::string sparse = scratch + "/" + source_label + "-iq4-nonfinite-d-" +
                                 std::to_string(++index) + ".gguf";
      std::string error;
      const bool written = write_modified_sparse_gguf(source_path, sparse, [](std::string &) { return true; }, &error);
      check(written, source_label + ": derived sparse payload prepared for " + type_name + " non-finite d (" + error + ")");
      const int fd = ::open(sparse.c_str(), O_WRONLY);
      bool pwrite_ok = false;
      if (fd >= 0) {
        const unsigned char bad_scale[2] = {0x00, 0x7c};
        pwrite_ok = ::pwrite(fd, bad_scale, 2, static_cast<off_t>(target->absolute_offset)) == 2;
        ::close(fd);
      }
      check(pwrite_ok, source_label + ": derived copy carries +inf FP16 d in " + type_name + " block 0");
      run_reject(sparse,
                 {tensor_name, type_name, "non-finite " + type_name + " scale d", "raw fp16 0x7c00", "block 0"},
                 source_label + " non-finite " + type_name + " d rejected naming tensor, type, field and block 0");
    }
    {
      const std::string sparse = scratch + "/" + source_label + "-iq4-nan-d-" +
                                 std::to_string(++index) + ".gguf";
      std::string error;
      const bool written = write_modified_sparse_gguf(source_path, sparse, [](std::string &) { return true; }, &error);
      check(written, source_label + ": derived sparse payload prepared for " + type_name + " NaN d block 1 (" + error + ")");
      const int fd = ::open(sparse.c_str(), O_WRONLY);
      bool pwrite_ok = false;
      if (fd >= 0) {
        const unsigned char bad_scale[2] = {0x01, 0x7e};
        pwrite_ok = ::pwrite(fd, bad_scale, 2,
                             static_cast<off_t>(target->absolute_offset + block_bytes)) == 2;
        ::close(fd);
      }
      check(pwrite_ok, source_label + ": derived copy carries NaN FP16 d in " + type_name + " block 1");
      run_reject(sparse,
                 {tensor_name, type_name, "non-finite " + type_name + " scale d", "raw fp16 0x7e01", "block 1"},
                 source_label + " non-finite " + type_name + " d block 1 rejected naming tensor, type, field and block 1");
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s <ghost-ane-embed> <embeddinggemma-2-F16.gguf> <embeddinggemma-2-BF16.gguf> <reference-dir> <tokenizer-cases.json> [quantized.gguf reference-dir]...\n",
                 argv[0]);
    return 2;
  }
  const std::string exe = argv[1];
  struct SourceSpec {
    std::string label;
    std::string path;
    std::string source_dtype;
    FileState before;
    std::string entry_dir;
    bool q8_0 = false;
    bool k_quant = false;
    std::string reference_dir;
    std::string embedding_type;
    std::map<std::string, long long> manifest_type_counts;
    std::map<std::string, long long> manifest_k_blocks;
    std::map<std::string, long long> manifest_iq4_blocks;
    bool has_iq4_manifest = false;
    long long manifest_q8_blocks = 0;
    Reference same_source_reference;
    std::vector<MrlCase> same_source_mrl;
  };
  std::vector<SourceSpec> sources;
  auto add_source = [&](const std::string &path, const char *label, const char *dtype, bool q8_0) {
    if (!path.empty() && fs::is_regular_file(path)) {
      SourceSpec spec;
      spec.label = label;
      spec.path = path;
      spec.source_dtype = dtype;
      spec.q8_0 = q8_0;
      sources.push_back(std::move(spec));
    }
  };
  add_source(argv[2], "F16", "f16-gguf", false);
  add_source(argv[3], "BF16", "bf16-gguf", false);
  // T53a: optional high-precision F32 GGUF source (for example a F32 llama-quantize
  // conversion of the read-only F16 source). It uses the official high-precision
  // reference and the same >= 0.999 gate as F16/BF16.
  if (const char *f32_path = std::getenv("GHOSTANE_GGUF_F32"); f32_path != nullptr && *f32_path != '\0') {
    add_source(f32_path, "F32", "f32-gguf", false);
  }
  const std::string q8_path = argc >= 7 ? argv[6] : "";
  const std::string q8_reference_dir = argc >= 8 ? argv[7] : "";
  add_source(q8_path, "Q8_0", "q8_0-gguf", true);
  const std::string reference_dir = argv[4];
  const std::string tokenizer_cases = argv[5];
  Reference native_reference;
  std::vector<MrlCase> mrl_cases;
  if (!load_native_reference(reference_dir, &native_reference) || !load_mrl_reference(reference_dir, &mrl_cases)) {
    std::fprintf(stderr, "cannot load official reference vectors from %s\n", reference_dir.c_str());
    return 2;
  }
  Reference q8_native_reference;
  std::vector<MrlCase> q8_mrl_cases;
  if (!q8_path.empty() && fs::is_regular_file(q8_path)) {
    if (q8_reference_dir.empty() || !load_native_reference(q8_reference_dir, &q8_native_reference) ||
        !load_mrl_reference(q8_reference_dir, &q8_mrl_cases)) {
      std::fprintf(stderr, "cannot load same-source Q8_0 reference vectors from %s\n", q8_reference_dir.c_str());
      return 2;
    }
  }
  for (int argi = 8; argi + 1 < argc; argi += 2) {
    const std::string k_path = argv[argi];
    const std::string k_ref = argv[argi + 1];
    if (k_path.empty()) continue;
    if (!fs::is_regular_file(k_path) || k_ref.empty()) {
      std::fprintf(stderr, "K-quant GGUF source or reference dir missing: %s | %s\n", k_path.c_str(), k_ref.c_str());
      return 2;
    }
    SourceSpec spec;
    try {
      const ghostane::Json manifest = ghostane::Json::parse(read_file(k_ref + "/manifest.json"));
      const ghostane::Json *label = manifest.find("label");
      const ghostane::Json *dtype = manifest.find("expected_source_dtype");
      const ghostane::Json *source_info = manifest.find("source");
      if (label == nullptr || dtype == nullptr || source_info == nullptr || !label->is_string() ||
          !dtype->is_string()) {
        std::fprintf(stderr, "K-quant reference manifest missing label/expected_source_dtype/source: %s\n", k_ref.c_str());
        return 2;
      }
      spec.label = label->as_string();
      spec.path = k_path;
      spec.source_dtype = dtype->as_string();
      spec.k_quant = true;
      spec.reference_dir = k_ref;
      spec.embedding_type = source_info->at("embedding_table_type").as_string();
      spec.manifest_type_counts = json_int_map(source_info->at("tensor_type_counts"));
      spec.manifest_k_blocks = json_int_map(source_info->at("k_quant_blocks"));
      spec.manifest_q8_blocks = source_info->at("q8_0_blocks").as_int64();
      if (const ghostane::Json *iq4_blocks = source_info->find("iq4_blocks");
          iq4_blocks != nullptr && iq4_blocks->is_object()) {
        spec.has_iq4_manifest = true;
        spec.manifest_iq4_blocks = json_int_map(*iq4_blocks);
      }
      if (!load_native_reference(k_ref, &spec.same_source_reference) ||
          !load_mrl_reference(k_ref, &spec.same_source_mrl)) {
        std::fprintf(stderr, "cannot load same-source K-quant reference vectors from %s\n", k_ref.c_str());
        return 2;
      }
    } catch (const std::exception &e) {
      std::fprintf(stderr, "cannot parse K-quant reference manifest from %s: %s\n", k_ref.c_str(), e.what());
      return 2;
    }
    sources.push_back(std::move(spec));
  }
  if (sources.empty()) {
    std::printf("SKIP: no supported EmbeddingGemma 2 GGUF files configured\n");
    return 77;
  }
  const std::string temp = make_temp_dir("ghostane-t15-blackbox");
  const std::string home = temp + "/home";
  const std::string cache = temp + "/cache";
  fs::create_directories(home);
  std::printf("[T15/T16a/T16b GGUF import blackbox] %zu source(s)\n", sources.size());
  std::set<std::string> known_entries;
  std::set<std::string> seen_keys;
  for (SourceSpec &source : sources) {
    source.before = snapshot_file(source.path);
    check(source.before.bytes > 0 && source.before.sha256.size() == 64,
          source.label + " GGUF source snapshot captured before conversion (" + source.label + ")");
    std::printf("\n===== %s source: %s (%s) =====\n", source.label.c_str(), source.path.c_str(),
                source.source_dtype.c_str());
    const Reference &primary_reference =
        source.k_quant ? source.same_source_reference : (source.q8_0 ? q8_native_reference : native_reference);
    const std::vector<MrlCase> &primary_mrl =
        source.k_quant ? source.same_source_mrl : (source.q8_0 ? q8_mrl_cases : mrl_cases);
    const double primary_mrl_threshold = (source.k_quant || source.q8_0) ? primary_reference.cosine_min : 0.999;
    std::printf("\n[cold conversion + Core ML compile + ANE load]\n");
    Service cold = start_service(exe, source.path, cache, home);
    RunResult cold_run = wait_ready(cold, 300000);
    check(cold_run.ready, source.label + ": cold model becomes ready (/health 200 ok)");
    check(cold_run.saw_loading, source.label + ": /health reports 503 loading while converting/compiling");
    if (!cold_run.ready) {
      std::printf("cold log tail:\n%.4000s\n", cold_run.log.substr(cold_run.log.size() > 4000 ? cold_run.log.size() - 4000 : 0).c_str());
    }
    const std::string cold_cache_line = find_log_line(cold_run.log, "coreml cache decision=");
    check(has(cold_cache_line, "decision=miss") && has(cold_cache_line, "action=compile") &&
              has(cold_cache_line, "compile_calls=1"),
          source.label + ": cold start records cache miss, compile action and one Core ML compile call");
    check(number_field(cold_cache_line, "compile_ms") > 0.0 && number_field(cold_cache_line, "load_ms") > 0.0,
          source.label + ": cold start records real compile and load timing");
    const std::string cold_convert_line = find_log_line(cold_run.log, "gemma gguf conversion decision=");
    check(has(cold_convert_line, "decision=generated") && has(cold_convert_line, "calls=1") &&
              has(cold_convert_line, "overflow=0") && has(cold_convert_line, "nonfinite=0") &&
              has(cold_convert_line, "source_dtype=" + source.source_dtype) &&
              has(cold_convert_line, "source_gguf_sha256=" + source.before.sha256),
          source.label + ": cold start records native GGUF conversion, zero overflow/non-finite, actual dtype and source SHA-256");
    check(number_field(cold_convert_line, "conversion_ms") > 0.0, source.label + ": cold conversion timing recorded");
    const std::string plan_line = find_log_line(cold_run.log, "compute plan: function=embed_64");
    check(has(plan_line, "neural_engine ops=") && has(plan_line, "weight=1.000000"),
          source.label + ": compute plan assigns the graph to the Neural Engine (weight 1.000000)");
    const std::string ready_line = find_log_line(cold_run.log, "embedding engine ready:");
    check(has(ready_line, "compute_units=cpuAndNeuralEngine") && has(ready_line, "profile=fp16") &&
              has(ready_line, "bucket=64 tokens"),
          source.label + ": ready log records actual profile/compute units/bucket");
    const std::string quant_line = find_log_line(cold_run.log, "ane quant: requested_quant=");
    check(has(quant_line, "requested_quant=original") && has(quant_line, "source_dtype=" + source.source_dtype) &&
              has(quant_line, "effective_profile=fp16") && has(quant_line, "weight_conversion=" + source.source_dtype +
                                                                                   "-to-coreml-fp16+bf16-embedding-table"),
          source.label + ": ane quant metadata reports requested_quant, actual source_dtype, effective profile and conversion route");
    std::string entry_dir;
    for (const auto &it : fs::directory_iterator(cache + "/coreml")) {
      const std::string candidate = it.path().string();
      if (it.is_directory() && fs::is_regular_file(it.path() / "manifest.json") && known_entries.count(candidate) == 0) {
        entry_dir = candidate;
      }
    }
    check(!entry_dir.empty(), source.label + ": new content-addressed cache entry with manifest exists under <cache>/coreml");
    known_entries.insert(entry_dir);
    source.entry_dir = entry_dir;
    ghostane::CoreMlCacheManifest manifest;
    std::string manifest_error;
    bool manifest_ok = false;
    try {
      const ghostane::Json doc = ghostane::Json::parse(read_file(entry_dir + "/manifest.json"));
      manifest_ok = ghostane::coreml_manifest_from_json(doc, &manifest, &manifest_error);
    } catch (const std::exception &e) {
      manifest_error = e.what();
    }
    check(manifest_ok, source.label + ": cache manifest parses: " + manifest_error);
    if (manifest_ok) {
      check(seen_keys.insert(manifest.cache_key).second && manifest.cache_key.size() == 64,
            source.label + ": cache key is a distinct 64-hex content-addressed key");
      check(manifest.generated_files.size() == 5, source.label + ": manifest inventories 5 generated assets (no tokenizer.json)");
      check(manifest.config.model_name == "embeddinggemma-2" && manifest.config.function_name == "embed_64" &&
                manifest.config.bucket_tokens == 64 && manifest.config.compute_units == "cpuAndNeuralEngine" &&
                manifest.config.profile == "fp16" && manifest.config.requested_quant == "original" &&
                manifest.config.source_dtype == source.source_dtype,
            source.label + ": manifest config records model/function/bucket/profile/requested_quant/source_dtype");
      check(manifest.source.files.size() == 1 && manifest.source.files[0].sha256 == source.before.sha256 &&
                manifest.source.files[0].bytes == source.before.bytes &&
                manifest.source.files[0].path == fs::path(source.path).filename().string(),
            source.label + ": manifest source inventory records read-only GGUF basename/size/SHA-256");
      bool schema_ok = false;
      try {
        ghostane::CoreMlCacheConfig live_config = manifest.config;
        ghostane::CoreMlSourceFingerprint live_source;
        std::string fp_error;
        const bool fp_ok = ghostane::compute_gemma_gguf_source_fingerprint(source.path, &live_source, &fp_error);
        const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths(cache, manifest.cache_key);
        std::string validation_reason;
        const ghostane::CoreMlCacheValidation valid =
            ghostane::validate_coreml_cache_entry(paths, live_source, live_config, &validation_reason);
        schema_ok = fp_ok && live_source.sha256 == manifest.source.sha256 &&
                    valid == ghostane::CoreMlCacheValidation::kHit;
      } catch (...) {
      }
      check(schema_ok, source.label + ": cache entry validates against live GGUF fingerprint and generated asset checksums");
    }
    check(fs::is_directory(entry_dir + "/EmbeddingGemma2Text.mlpackage") &&
              fs::is_regular_file(entry_dir + "/EmbeddingGemma2Text.mlpackage/Manifest.json") &&
              fs::is_regular_file(entry_dir + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel") &&
              fs::is_regular_file(entry_dir + "/EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin"),
          source.label + ": cache entry contains generated EmbeddingGemma2Text.mlpackage (Manifest/model.mlmodel/weight.bin)");
    check(fs::is_regular_file(entry_dir + "/embeddings.bf16") && fs::file_size(entry_dir + "/embeddings.bf16") == 268435456ULL,
          source.label + ": cache entry contains external embeddings.bf16 with 262144x512x2 bytes");
    check(fs::is_regular_file(entry_dir + "/conversion_report.json") && !fs::exists(entry_dir + "/tokenizer.json"),
          source.label + ": cache entry contains conversion_report.json and no synthesized tokenizer.json");
    check(fs::is_directory(entry_dir + "/EmbeddingGemma2Text.mlmodelc"), source.label + ": cache entry contains compiled .mlmodelc");
    {
      ghostane::Json report_json;
      bool report_parsed = false;
      try {
        report_json = ghostane::Json::parse(read_file(entry_dir + "/conversion_report.json"));
        report_parsed = true;
      } catch (...) {
      }
      bool report_ok = false;
      if (report_parsed) {
        const ghostane::Json *weights = report_json.find("weights");
        const ghostane::Json *package = report_json.find("package");
        const ghostane::Json *source_doc = report_json.find("source");
        const ghostane::Json *table = report_json.find("embedding_table");
        const ghostane::Json *details = report_json.find("source_details");
        const ghostane::Json *kind = report_json.find("source_kind");
        const ghostane::Json *dtype = report_json.find("source_dtype");
        const bool f16_source = source.source_dtype == "f16-gguf";
        const bool q8_source = source.source_dtype == "q8_0-gguf";
        const bool f32_source = source.source_dtype == "f32-gguf";
        const bool k_source = source.k_quant;
        const std::string table_dtype = k_source ? source.embedding_type
                                                 : (q8_source ? "Q8_0" : (f16_source ? "F16" : (f32_source ? "F32" : "BF16")));
        const char *weight_count_key = f16_source ? "f16_tensors" : (f32_source ? "f32_tensors" : "bf16_tensors");
        bool weight_counts_ok = weights != nullptr;
        if (weight_counts_ok && k_source) {
          std::map<std::string, long long> expected = source.manifest_type_counts;
          if (expected.count(table_dtype) == 0) {
            weight_counts_ok = false;
          } else {
            expected[table_dtype] -= 1;  // token embedding table is external, not a graph weight
            for (const auto &entry : expected) {
              const char *key = report_weight_count_key(entry.first);
              if (key == nullptr || *key == '\0' || weights->find(key) == nullptr ||
                  weights->at(key).as_int64() != entry.second) {
                weight_counts_ok = false;
                break;
              }
            }
          }
        } else if (weight_counts_ok && f32_source) {
          // llama-quantize F32 keeps per_layer_model_proj.weight as F16 while
          // widening the remaining 217 F16 tensors to F32: 411 F32 + 1 F16 graph weights.
          weight_counts_ok = weights->at("f32_tensors").as_int64() == 411 &&
                             weights->at("f16_tensors").as_int64() == 1 &&
                             weights->at("bf16_tensors").as_int64() == 0 &&
                             weights->at("q8_0_tensors").as_int64() == 0;
        } else if (weight_counts_ok && weights->at("f32_tensors").as_int64() == 194) {
          if (q8_source) {
            weight_counts_ok = weights->at("q8_0_tensors").as_int64() == 217 &&
                               weights->at("f16_tensors").as_int64() == 1 &&
                               weights->at("bf16_tensors").as_int64() == 0;
          } else {
            weight_counts_ok = weights->at(weight_count_key).as_int64() == 218 &&
                               weights->at("q8_0_tensors").as_int64() == 0;
          }
        } else {
          weight_counts_ok = false;
        }
        bool details_ok = details &&
                          ((f32_source && details->at("tensor_type_counts").at("F32").as_int64() == 412 &&
                            details->at("tensor_type_counts").at("F16").as_int64() == 1) ||
                           (!f32_source && details->at("tensor_type_counts").at("F32").as_int64() == 194)) &&
                          details->at("sliding_window_effective_for_embed64").as_int64() == 512;
        if (details_ok && k_source) {
          const ghostane::Json *types = details->find("tensor_type_counts");
          const ghostane::Json *kblocks = details->find("k_quant_blocks");
          const ghostane::Json *kelements = details->find("k_quant_elements");
          const ghostane::Json *q8blocks = details->find("q8_0_blocks");
          details_ok = types != nullptr && kblocks != nullptr && kelements != nullptr && q8blocks != nullptr &&
                       q8blocks->as_int64() == source.manifest_q8_blocks;
          for (const auto &entry : source.manifest_type_counts) {
            if (!details_ok) break;
            details_ok = types->find(entry.first) != nullptr && types->at(entry.first).as_int64() == entry.second;
          }
          for (const auto &entry : source.manifest_k_blocks) {
            if (!details_ok) break;
            details_ok = kblocks->find(entry.first) != nullptr && kblocks->at(entry.first).as_int64() == entry.second &&
                         kelements->find(entry.first) != nullptr &&
                         kelements->at(entry.first).as_int64() == entry.second * 256;
          }
          if (details_ok && source.has_iq4_manifest) {
            const ghostane::Json *iq_blocks = details->find("iq4_blocks");
            const ghostane::Json *iq_elements = details->find("iq4_elements");
            details_ok = iq_blocks != nullptr && iq_elements != nullptr;
            for (const auto &entry : source.manifest_iq4_blocks) {
              if (!details_ok) break;
              const long long block_elements = entry.first == "IQ4_NL" ? 32 : 256;
              details_ok = iq_blocks->find(entry.first) != nullptr &&
                           iq_blocks->at(entry.first).as_int64() == entry.second &&
                           iq_elements->find(entry.first) != nullptr &&
                           iq_elements->at(entry.first).as_int64() == entry.second * block_elements;
            }
          }
        } else if (details_ok && q8_source) {
          details_ok = details->at("tensor_type_counts").at("Q8_0").as_int64() == 218 &&
                       details->at("tensor_type_counts").at("F16").as_int64() == 1 &&
                       details->at("q8_0_blocks").as_int64() == 8269824 &&
                       details->at("q8_0_elements").as_int64() == 264634368;
        }
        report_ok = weights && package && source_doc && table && details && kind && dtype &&
                    kind->is_string() && kind->as_string() == "gguf-file" && dtype->is_string() &&
                    dtype->as_string() == source.source_dtype &&
                    weights->at("tensors").as_int64() == 412 && weights->at("elements").as_int64() == 136784920 &&
                    weight_counts_ok &&
                    weights->at("overflow_count").as_int64() == 0 && weights->at("nonfinite_count").as_int64() == 0 &&
                    package->at("operations").as_int64() == 4784 && package->at("weight_blobs").as_int64() == 401 &&
                    source_doc->find("fingerprint_sha256") != nullptr &&
                    table->at("source_dtype").as_string() == table_dtype && table->at("dtype").as_string() == "bfloat16" &&
                    table->at("nonfinite_count").as_int64() == 0 && details->at("source_dtype").as_string() == source.source_dtype &&
                    details->at("total_tensors").as_int64() == 413 && details_ok;
      }
      check(report_ok, source.label + ": conversion report records GGUF source dtype, mapping stats, weights/table stats and package hashes");
    }
    test_props(cold.port, source.source_dtype);
    std::vector<double> cold_first;
    if (cold_run.ready) {
      verify_tokenize_endpoints(cold.port, tokenizer_cases);
      verify_native(cold.port, primary_reference, source.label + "/cold", &cold_first);
      if (source.q8_0 || source.k_quant) {
        Reference official_record = native_reference;
        if (source.k_quant) official_record.cosine_min = 0.0;  // K-quant sources are recorded against official high-precision; gate is same-source FP32 >= 0.995
        verify_native(cold.port, official_record,
                      source.label + (source.k_quant ? "/official-record-cold" : "/official-crosscheck-cold"), nullptr);
      }
      verify_mrl(cold.port, primary_mrl, source.label + "/cold", primary_mrl_threshold);
      const HttpResult too_long = http_request(cold.port, "POST", "/v1/embeddings",
                                              "{\"input\":" + ghostane::json::quote(native_reference.overflow_input) + "}");
      check(!native_reference.overflow_input.empty() && too_long.status == 400 && has(too_long.body, "77 tokens") &&
                has(too_long.body, "exceeds") && has(too_long.body, "64-token"),
            source.label + ": input longer than 64 tokens is explicitly rejected with HTTP 400 (no truncation)");
    }
    check(stop_service(cold, cold_run), source.label + ": cold service shuts down cleanly on SIGTERM");
    const double cold_ready_ms = cold_run.ready_ms;
    std::printf("\n[warm cache hit: no conversion, no Core ML compile]\n");
    const std::string manifest_before_warm = read_file(entry_dir + "/manifest.json");
    Service warm = start_service(exe, source.path, cache, home);
    RunResult warm_run = wait_ready(warm, 120000);
    check(warm_run.ready, source.label + ": warm cache entry becomes ready (/health 200 ok)");
    if (!warm_run.ready) {
      std::printf("warm log tail:\n%.4000s\n", warm_run.log.substr(warm_run.log.size() > 4000 ? warm_run.log.size() - 4000 : 0).c_str());
    }
    const std::string warm_cache_line = find_log_line(warm_run.log, "coreml cache decision=");
    check(has(warm_cache_line, "decision=hit") && has(warm_cache_line, "action=load") &&
              has(warm_cache_line, "compile_calls=0") && number_field(warm_cache_line, "compile_ms") == 0.0,
          source.label + ": warm start hits validated cache and does not call compileModelAtURL");
    const std::string warm_convert_line = find_log_line(warm_run.log, "gemma gguf conversion decision=");
    check(has(warm_convert_line, "decision=cache-hit") && has(warm_convert_line, "calls=0") &&
              number_field(warm_convert_line, "conversion_ms") == 0.0,
          source.label + ": warm start reuses generated package/table without re-converting GGUF");
    check(read_file(entry_dir + "/manifest.json") == manifest_before_warm,
          source.label + ": warm hit leaves the validated cache manifest untouched");
    if (warm_run.ready) {
      std::vector<double> warm_first;
      verify_native(warm.port, primary_reference, source.label + "/warm", &warm_first);
      verify_mrl(warm.port, primary_mrl, source.label + "/warm", primary_mrl_threshold);
      double max_diff = 0.0;
      if (warm_first.size() == cold_first.size()) {
        for (std::size_t i = 0; i < warm_first.size(); ++i) {
          max_diff = std::max(max_diff, std::fabs(warm_first[i] - cold_first[i]));
        }
      } else {
        max_diff = 1.0;
      }
      check(max_diff <= 1e-6, source.label + ": warm output matches cold output (max abs diff " + std::to_string(max_diff) + ")");
    }
    check(stop_service(warm, warm_run), source.label + ": warm service shuts down cleanly on SIGTERM");
    std::printf("  timing: %s cold ready %.1f ms, warm ready %.1f ms\n", source.label.c_str(), cold_ready_ms,
                warm_run.ready_ms);
  }
  check(seen_keys.size() == sources.size(), "every configured GGUF source_dtype gets a distinct cache key under the same cache root");
  std::printf("\n[read-only source preservation]\n");
  for (const SourceSpec &source : sources) {
    const FileState after = snapshot_file(source.path);
    check(after.inode == source.before.inode && after.mtime_ns == source.before.mtime_ns &&
              after.bytes == source.before.bytes && after.sha256 == source.before.sha256,
          source.label + " GGUF source inode/mtime/size/SHA-256 unchanged after cold+warm service runs");
  }
  verify_rejection(exe, sources.front().path, sources.front().source_dtype, temp + "/rejects", home);
  for (const SourceSpec &source : sources) {
    if (source.k_quant) {
      ghostane::gguf::MappedModel inspect;
      std::string inspect_error;
      bool has_iq4 = false;
      if (ghostane::gguf::read_model(source.path, &inspect, &inspect_error)) {
        for (const auto &tensor : inspect.tensors()) {
          if (ghostane::gguf::is_iq4_type(tensor.ggml_type)) has_iq4 = true;
        }
      }
      if (has_iq4) {
        verify_iq4_rejections(exe, source.path, source.label, temp + "/rejects", home);
      } else {
        verify_k_quant_rejections(exe, source.path, source.label, temp + "/rejects", home);
      }
    }
  }
  for (const SourceSpec &source : sources) {
    const FileState after = snapshot_file(source.path);
    check(after == source.before, source.label + " GGUF source unchanged after rejection runs on derived copies");
  }
  std::error_code cleanup_ec;
  fs::remove_all(temp, cleanup_ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
