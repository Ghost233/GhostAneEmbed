// Black-box acceptance tests for T04 instance binding and aliases.
// Starts real ghost-ane-embed processes over the public CLI and HTTP API:
// two independent instances (EmbeddingGemma 2 Core ML and WeMM 0.9B) bind
// distinct model paths, loopback ports and aliases; verifies /props,
// /v1/models, matching/omitted/mismatched POST /v1/embeddings model names,
// that rejections never hot-switch or load another model, and that stopping
// one process leaves the other serving. Writes optional JSON evidence with
// per-check input, expected and actual results.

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
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "json.h"

extern char **environ;

namespace {

int g_checks = 0;
int g_failures = 0;

struct Record {
  std::string id;
  std::string kind;
  std::string input;
  std::string expected;
  std::string actual;
  bool passed = false;
};

std::vector<Record> g_records;

void check_record(const std::string &id, const std::string &kind, const std::string &input,
                  const std::string &expected, const std::string &actual, bool passed) {
  ++g_checks;
  if (!passed) ++g_failures;
  g_records.push_back(Record{id, kind, input, expected, actual, passed});
  std::printf("%s [%s] %s\n", passed ? "ok  " : "FAIL", id.c_str(), expected.c_str());
  if (!passed) {
    std::printf("     input: %.400s\n     actual: %.900s\n", input.c_str(), actual.c_str());
  }
  std::fflush(stdout);
}

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

std::string make_dirs(const std::string &path) {
  std::error_code ec;
  const std::filesystem::path p(path);
  if (!p.empty()) std::filesystem::create_directories(p, ec);
  return path;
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

std::string make_temp_path_in(const std::string &dir, const std::string &prefix) {
  std::string pattern = dir + "/" + prefix + "-XXXXXX";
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

std::size_t file_size(const std::string &path) {
  std::error_code ec;
  const auto size = std::filesystem::file_size(path, ec);
  return ec ? 0 : static_cast<std::size_t>(size);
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

std::vector<std::string> current_env() {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) env.push_back(*item);
  return env;
}

std::vector<std::string> service_env(const std::string &home, const std::string &tmpdir) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("HOME=", 0) == 0 || entry.rfind("CFFIXED_USER_HOME=", 0) == 0 ||
        entry.rfind("TMPDIR=", 0) == 0 || entry.rfind("GHOST_ANE_EMBED_CACHE_DIR=", 0) == 0 ||
        entry.rfind("GHOSTANE_TEST_CACHE_DIR=", 0) == 0 || entry.rfind("GHOSTANE_ANE_LIBRARY_PATH=", 0) == 0) {
      continue;
    }
    env.push_back(entry);
  }
  env.push_back("HOME=" + home);
  env.push_back("CFFIXED_USER_HOME=" + home);
  env.push_back("TMPDIR=" + tmpdir);
  return env;
}

// Runs a short-lived CLI invocation and captures stdout+stderr.
struct Capture {
  int status = -1;
  std::string output;
};

Capture run_capture(const std::string &exe, const std::vector<std::string> &args,
                    const std::string &tmpdir, int timeout_ms = 15000) {
  struct Child {
    pid_t pid = -1;
    std::string output_path;
  };
  Child child;
  child.output_path = make_temp_path_in(tmpdir, "cli-output");
  std::vector<std::string> storage;
  storage.push_back(exe);
  storage.insert(storage.end(), args.begin(), args.end());
  std::vector<char *> argv;
  for (std::string &value : storage) argv.push_back(value.data());
  argv.push_back(nullptr);
  std::vector<std::string> env_storage = current_env();
  std::vector<char *> envp;
  for (std::string &value : env_storage) envp.push_back(value.data());
  envp.push_back(nullptr);
  const int out_fd = ::open(child.output_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (out_fd < 0) {
    std::perror("open");
    std::exit(2);
  }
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
  int status = 0;
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    const pid_t result = ::waitpid(child.pid, &status, WNOHANG);
    if (result == child.pid) break;
    if (result < 0 && errno != EINTR) {
      status = -1;
      break;
    }
    const long long elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    if (elapsed >= timeout_ms) {
      ::kill(child.pid, SIGKILL);
      ::waitpid(child.pid, &status, 0);
      break;
    }
    ::usleep(20 * 1000);
  }
  Capture capture;
  capture.status = status;
  capture.output = read_file(child.output_path);
  ::unlink(child.output_path.c_str());
  return capture;
}

int exit_status_code(int status) {
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
  return -1;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

struct Service {
  std::string name;
  std::string model_dir;
  std::string cache_dir;
  std::string home;
  std::string tmp;
  std::string alias;
  std::string log_path;
  std::vector<std::string> args;
  pid_t pid = -1;
  std::uint16_t port = 0;
  bool reaped = false;
  int exit_status = 0;
  long long ready_ms = -1;
};

bool poll_exited(Service &service) {
  if (service.reaped) return true;
  if (service.pid <= 0) return true;
  int status = 0;
  const pid_t result = ::waitpid(service.pid, &status, WNOHANG);
  if (result == service.pid) {
    service.reaped = true;
    service.exit_status = status;
    return true;
  }
  return false;
}

int stop_service(Service &service, int timeout_ms = 15000) {
  if (service.reaped) return service.exit_status;
  if (service.pid <= 0) return -1;
  ::kill(service.pid, SIGTERM);
  int status = 0;
  int waited = 0;
  for (;;) {
    const pid_t result = ::waitpid(service.pid, &status, WNOHANG);
    if (result == service.pid) {
      service.reaped = true;
      service.exit_status = status;
      return status;
    }
    if (result < 0 && errno != EINTR) {
      service.reaped = true;
      service.exit_status = -1;
      return -1;
    }
    if (waited >= timeout_ms) {
      ::kill(service.pid, SIGKILL);
      ::waitpid(service.pid, &status, 0);
      service.reaped = true;
      service.exit_status = status;
      return status;
    }
    ::usleep(20 * 1000);
    waited += 20;
  }
}

std::uint16_t reserve_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    std::perror("socket");
    std::exit(2);
  }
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

bool wait_port_closed(std::uint16_t port, int timeout_ms) {
  int waited = 0;
  while (waited < timeout_ms) {
    if (!try_connect(port, 50)) return true;
    ::usleep(20 * 1000);
    waited += 20;
  }
  return !try_connect(port, 50);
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

HttpResult get_path(std::uint16_t port, const std::string &path) {
  return http_request(port, "GET", path, "");
}

HttpResult post_json(std::uint16_t port, const std::string &path, const std::string &body) {
  return http_request(port, "POST", path, body);
}

bool is_string(const ghostane::json::Value *value) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String;
}

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

bool integer_is(const ghostane::json::Value *value, int64_t expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::Number && value->number_is_integer &&
         value->integer == expected;
}

struct ServiceInit {
  std::string exe;
  std::string root;
  std::string log_path;
};

Service start_service(const ServiceInit &init, const std::string &name, const std::string &model_dir,
                      const std::string &cache_dir, const std::string &alias, const std::string &flag,
                      std::uint16_t port) {
  Service service;
  service.name = name;
  service.model_dir = model_dir;
  service.cache_dir = make_dirs(cache_dir);
  service.home = make_dirs(init.root + "/" + name + "-home");
  service.tmp = make_dirs(init.root + "/" + name + "-tmp");
  service.alias = alias;
  service.port = port;
  service.log_path = init.root + "/" + name + ".log";
  service.args = {"-m", model_dir, flag, alias, "--host", "127.0.0.1", "--port", std::to_string(port),
                  "--cache-dir", service.cache_dir};
  std::vector<std::string> storage;
  storage.push_back(init.exe);
  storage.insert(storage.end(), service.args.begin(), service.args.end());
  std::vector<char *> argv;
  for (std::string &value : storage) argv.push_back(value.data());
  argv.push_back(nullptr);
  std::vector<std::string> env_storage = service_env(service.home, service.tmp);
  std::vector<char *> envp;
  for (std::string &value : env_storage) envp.push_back(value.data());
  envp.push_back(nullptr);
  const int out_fd = ::open(service.log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (out_fd < 0) {
    std::perror("open service log");
    std::exit(2);
  }
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDERR_FILENO);
  posix_spawn_file_actions_addclose(&actions, out_fd);
  const int rc = posix_spawn(&service.pid, init.exe.c_str(), &actions, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  ::close(out_fd);
  if (rc != 0) {
    std::fprintf(stderr, "cannot spawn %s: %s\n", init.exe.c_str(), std::strerror(rc));
    std::exit(2);
  }
  return service;
}

bool wait_ready(Service &service, int timeout_ms, long long *observed_loading_503 = nullptr) {
  const auto start = std::chrono::steady_clock::now();
  int waited = 0;
  while (waited < timeout_ms) {
    if (try_connect(service.port, 100)) break;
    if (poll_exited(service)) return false;
    ::usleep(20 * 1000);
    waited += 20;
  }
  while (waited < timeout_ms) {
    const HttpResult health = get_path(service.port, "/health");
    if (health.status == 503 && has(health.body, "loading")) {
      if (observed_loading_503) ++*observed_loading_503;
    }
    if (health.status == 200 && has(health.body, "ok")) {
      service.ready_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
      return true;
    }
    if (poll_exited(service)) return false;
    ::usleep(20 * 1000);
    waited += 20;
  }
  return false;
}

struct MetadataResult {
  int status = 0;
  std::string raw;
  std::string signature;
  bool passed = false;
};

MetadataResult check_metadata(Service &service, const std::string &id, const std::string &path,
                              const std::string &expected_alias, const std::string &expected_underlying,
                              int64_t expected_dimensions) {
  const HttpResult http = get_path(service.port, path);
  MetadataResult result;
  result.status = http.status;
  result.raw = http.body;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  bool passed = http.status == 200 && root.has_value();
  if (passed && path == "/props") {
    result.signature = is_string(root->find("index_signature")) ? root->find("index_signature")->string : "";
    passed = string_is(root->find("object"), "model") &&
             string_is(root->find("id"), expected_alias) &&
             string_is(root->find("model"), expected_alias) &&
             string_is(root->find("alias"), expected_alias) &&
             string_is(root->find("underlying_model"), expected_underlying) &&
             integer_is(root->find("output_dimensions"), expected_dimensions) &&
             !result.signature.empty();
  } else if (passed && path == "/v1/models") {
    const auto *data = root->find("data");
    passed = string_is(root->find("object"), "list") && data != nullptr &&
             data->type == ghostane::json::Value::Type::Array && data->array.size() == 1;
    if (passed) {
      const auto &entry = data->array[0];
      result.signature = is_string(entry.find("index_signature")) ? entry.find("index_signature")->string : "";
      passed = string_is(entry.find("id"), expected_alias) &&
               string_is(entry.find("model"), expected_alias) &&
               string_is(entry.find("alias"), expected_alias) &&
               string_is(entry.find("underlying_model"), expected_underlying) &&
               integer_is(entry.find("output_dimensions"), expected_dimensions) &&
               !result.signature.empty();
    }
  } else {
    passed = false;
  }
  result.passed = passed;
  const std::string input = "GET " + path + " on " + service.alias + " instance (port " +
                            std::to_string(service.port) + ")";
  const std::string expected = "HTTP 200; id/model/alias=" + expected_alias + "; underlying_model=" +
                               expected_underlying + "; output_dimensions=" +
                               std::to_string(expected_dimensions) + "; index_signature present";
  const std::string actual = "status=" + std::to_string(http.status) + "; body=" + http.body;
  check_record(id, "http", input, expected, actual, passed);
  return result;
}

struct EmbedResult {
  int status = 0;
  bool parsed = false;
  std::string raw;
  std::string model;
  int64_t dimensions = -1;
  std::vector<double> embedding;
  bool all_finite = false;
  double l2_norm = 0.0;
  std::string error;
  bool passed = false;
};

EmbedResult check_embedding(Service &service, const std::string &id, const std::string &body,
                            const std::string &expected_model, int64_t expected_dimensions,
                            double norm_tolerance) {
  EmbedResult result;
  const HttpResult http = post_json(service.port, "/v1/embeddings", body);
  result.status = http.status;
  result.raw = http.body;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  result.parsed = root.has_value();
  bool length_ok = false;
  bool data_shape_ok = false;
  bool model_ok = false;
  bool dims_ok = false;
  if (root.has_value() && root->type == ghostane::json::Value::Type::Object) {
    if (const auto *model = root->find("model"); model && model->type == ghostane::json::Value::Type::String) {
      result.model = model->string;
      model_ok = result.model == expected_model;
    }
    if (const auto *dims = root->find("dimensions"); dims && dims->number_is_integer) {
      result.dimensions = dims->integer;
      dims_ok = result.dimensions == expected_dimensions;
    }
    const auto *data = root->find("data");
    if (data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
        data->array[0].type == ghostane::json::Value::Type::Object) {
      const auto *entry = &data->array[0];
      const auto *embedding = entry->find("embedding");
      if (embedding && embedding->type == ghostane::json::Value::Type::Array &&
          string_is(entry->find("object"), "embedding") && integer_is(entry->find("index"), 0)) {
        data_shape_ok = true;
        result.all_finite = true;
        double sum_sq = 0.0;
        for (const auto &item : embedding->array) {
          if (item.type != ghostane::json::Value::Type::Number || !std::isfinite(item.number)) {
            result.all_finite = false;
            break;
          }
          result.embedding.push_back(item.number);
          sum_sq += item.number * item.number;
        }
        result.l2_norm = std::sqrt(sum_sq);
        length_ok = result.all_finite && result.embedding.size() == static_cast<std::size_t>(expected_dimensions);
      }
    }
  }
  const bool norm_ok = result.all_finite && std::fabs(result.l2_norm - 1.0) <= norm_tolerance;
  result.passed = http.status == 200 && result.parsed && model_ok && dims_ok && data_shape_ok && length_ok &&
                  result.all_finite && norm_ok;
  const std::string input = "POST /v1/embeddings on " + service.alias + " instance (port " +
                            std::to_string(service.port) + ") body=" + body;
  const std::string expected = "HTTP 200; model='" + expected_model + "'; dimensions=" +
                               std::to_string(expected_dimensions) + "; data[0].embedding has " +
                               std::to_string(expected_dimensions) + " finite values; L2 norm within " +
                               std::to_string(norm_tolerance) + " of 1";
  const std::string actual = "status=" + std::to_string(http.status) + "; model='" + result.model +
                             "'; dimensions=" + std::to_string(result.dimensions) + "; embedding_length=" +
                             std::to_string(result.embedding.size()) + "; all_finite=" +
                             (result.all_finite ? "true" : "false") + "; l2_norm=" +
                             std::to_string(result.l2_norm) + "; body=" + http.body;
  check_record(id, "http", input, expected, actual, result.passed);
  return result;
}

EmbedResult check_rejected_model(Service &service, const std::string &id, const std::string &body,
                                 const std::string &requested_model, const std::string &served_alias) {
  EmbedResult result;
  const HttpResult http = post_json(service.port, "/v1/embeddings", body);
  result.status = http.status;
  result.raw = http.body;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  result.parsed = root.has_value();
  bool error_ok = false;
  bool no_data = false;
  if (root.has_value() && root->type == ghostane::json::Value::Type::Object) {
    const auto *err = root->find("error");
    if (err && err->type == ghostane::json::Value::Type::String) {
      result.error = err->string;
      error_ok = has(result.error, requested_model) && has(result.error, served_alias) &&
                 has(result.error, "only serves") && has(result.error, "never hot-switches");
    }
    no_data = root->find("data") == nullptr && root->find("embedding") == nullptr;
  }
  result.passed = http.status == 400 && result.parsed && error_ok && no_data && http.body.size() < 2048;
  const std::string input = "POST /v1/embeddings on " + service.alias + " instance (port " +
                            std::to_string(service.port) + ") body=" + body;
  const std::string expected = "HTTP 400 JSON error naming requested model '" + requested_model +
                               "' and the only served model '" + served_alias +
                               "', stating the instance only serves it and never hot-switches; no data/embedding";
  const std::string actual = "status=" + std::to_string(http.status) + "; body=" + http.body;
  check_record(id, "http", input, expected, actual, result.passed);
  return result;
}

void check_same_vector(const std::string &id, const std::string &input, const EmbedResult &actual,
                       const EmbedResult &baseline) {
  double max_diff = 0.0;
  bool comparable = actual.embedding.size() == baseline.embedding.size() && !actual.embedding.empty();
  if (comparable) {
    for (std::size_t i = 0; i < actual.embedding.size(); ++i) {
      max_diff = std::max(max_diff, std::fabs(actual.embedding[i] - baseline.embedding[i]));
    }
  }
  const bool passed = actual.passed && baseline.passed && comparable && max_diff <= 1e-6;
  check_record(id, "http", input,
               "HTTP 200 embedding matches the instance baseline vector (max element diff <= 1e-6)",
               "status=" + std::to_string(actual.status) + "; model='" + actual.model + "'; length=" +
                   std::to_string(actual.embedding.size()) + "; max_abs_diff=" + std::to_string(max_diff),
               passed);
}

void check_instance_isolation(Service &service, const std::string &id, const std::string &foreign_model,
                              int ready_lines_before, int ready_lines_after, const std::string &phase) {
  const std::string log = read_file(service.log_path);
  const int ready_lines = count_occurrences(log, "embedding engine ready");
  const bool alive = !poll_exited(service);
  const bool foreign_absent = !has(log, foreign_model);
  const bool passed = alive && ready_lines == ready_lines_before && ready_lines == ready_lines_after &&
                      ready_lines == 1 && foreign_absent;
  const std::string input = service.alias + " instance " + phase + "; foreign model=" + foreign_model;
  const std::string expected = "process alive with unchanged PID; log has exactly one 'embedding engine ready' "
                               "line before and after; no foreign model name or load in log";
  const std::string actual = "pid=" + std::to_string(service.pid) + "; alive=" + (alive ? "true" : "false") +
                             "; ready_lines_before=" + std::to_string(ready_lines_before) +
                             "; ready_lines_after=" + std::to_string(ready_lines_after) +
                             "; ready_lines_now=" + std::to_string(ready_lines) +
                             "; log_contains_foreign_model=" + (foreign_absent ? "false" : "true") +
                             "; log_bytes=" + std::to_string(file_size(service.log_path));
  check_record(id, "process", input, expected, actual, passed);
}

std::string now_utc() {
  const std::time_t now = std::time(nullptr);
  std::tm tm{};
  gmtime_r(&now, &tm);
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tm);
  return std::string(buffer);
}

std::string args_json(const std::vector<std::string> &args) {
  std::string out = "[";
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i != 0) out += ",";
    out += ghostane::json::quote(args[i]);
  }
  out += "]";
  return out;
}

std::string service_json(const Service &service) {
  std::string out = "{";
  out += "\"name\":" + ghostane::json::quote(service.name);
  out += ",\"pid\":" + std::to_string(service.pid);
  out += ",\"port\":" + std::to_string(service.port);
  out += ",\"alias\":" + ghostane::json::quote(service.alias);
  out += ",\"model_dir\":" + ghostane::json::quote(service.model_dir);
  out += ",\"cache_dir\":" + ghostane::json::quote(service.cache_dir);
  out += ",\"home\":" + ghostane::json::quote(service.home);
  out += ",\"tmpdir\":" + ghostane::json::quote(service.tmp);
  out += ",\"log\":" + ghostane::json::quote(service.log_path);
  out += ",\"args\":" + args_json(service.args);
  out += ",\"ready_ms\":" + std::to_string(service.ready_ms);
  out += "}";
  return out;
}

void write_report(const std::string &path, const std::string &exe, const std::string &gemma_dir,
                  const std::string &wemm_dir, const Service &gemma_initial, const Service &gemma_restarted,
                  const Service &wemm) {
  if (path.empty()) return;
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    std::fprintf(stderr, "cannot write report %s\n", path.c_str());
    return;
  }
  out << "{\n";
  out << "\"title\":\"T04 instance binding and alias - black-box evidence\",\n";
  out << "\"generated_at_utc\":" << ghostane::json::quote(now_utc()) << ",\n";
  out << "\"binary\":" << ghostane::json::quote(exe) << ",\n";
  out << "\"model_inputs\":{\"gemma_dir\":" << ghostane::json::quote(gemma_dir)
      << ",\"wemm_dir\":" << ghostane::json::quote(wemm_dir) << "},\n";
  out << "\"services\":[" << service_json(gemma_initial) << "," << service_json(wemm) << ","
      << service_json(gemma_restarted) << "],\n";
  out << "\"checks\":[\n";
  for (std::size_t i = 0; i < g_records.size(); ++i) {
    const Record &record = g_records[i];
    out << "  {\"id\":" << ghostane::json::quote(record.id)
        << ",\"kind\":" << ghostane::json::quote(record.kind)
        << ",\"input\":" << ghostane::json::quote(record.input)
        << ",\"expected\":" << ghostane::json::quote(record.expected)
        << ",\"actual\":" << ghostane::json::quote(record.actual)
        << ",\"passed\":" << (record.passed ? "true" : "false") << "}";
    if (i + 1 != g_records.size()) out << ",";
    out << "\n";
  }
  out << "],\n";
  out << "\"summary\":{\"total\":" << g_checks << ",\"passed\":" << (g_checks - g_failures)
      << ",\"failed\":" << g_failures << ",\"result\":" << ghostane::json::quote(g_failures == 0 ? "pass" : "fail")
      << "}\n";
  out << "}\n";
}

void cli_check(const std::string &exe, const std::string &tmpdir, const std::string &id,
               const std::vector<std::string> &args, const std::string &expected_exit,
               const std::string &expected_behavior, int want_exit,
               const std::function<bool(const Capture &)> &validate) {
  const Capture capture = run_capture(exe, args, tmpdir);
  const int code = exit_status_code(capture.status);
  const bool passed = code == want_exit && validate(capture);
  std::string command = exe;
  for (const std::string &arg : args) command += " [" + arg + "]";
  const std::string actual = "exit=" + std::to_string(code) + "; stdout+stderr=" + capture.output;
  check_record(id, "cli", command, "exit " + expected_exit + "; " + expected_behavior, actual, passed);
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4) {
    std::printf("usage: %s <ghost-ane-embed> <gemma-model-dir> <wemm-model-dir> [report.json]\n", argv[0]);
    return 2;
  }
  const std::string exe = argv[1];
  const std::string gemma_dir = argv[2];
  const std::string wemm_dir = argv[3];
  if (gemma_dir.empty() || wemm_dir.empty()) {
    std::printf("SKIP: set GHOSTANE_GEMMA_COREML_DIR and WEMM_MODEL_DIR (or CMake cache variables) to run T04 blackbox\n");
    return 77;
  }
  if (!std::filesystem::is_directory(gemma_dir) || !std::filesystem::is_directory(wemm_dir)) {
    std::printf("FAIL: model directory input missing: gemma='%s' wemm='%s'\n", gemma_dir.c_str(), wemm_dir.c_str());
    return 1;
  }
  std::string report_path;
  if (argc >= 5 && argv[4] != nullptr && *argv[4] != '\0') {
    report_path = argv[4];
  } else if (const char *env = std::getenv("GHOSTANE_T04_REPORT"); env != nullptr && *env != '\0') {
    report_path = env;
  }
  std::string work_root;
  bool auto_root = false;
  if (const char *env = std::getenv("GHOSTANE_T04_WORK_DIR"); env != nullptr && *env != '\0') {
    work_root = make_dirs(env);
  } else {
    work_root = make_temp_dir("ghostane-t04-alias");
    auto_root = true;
  }
  const std::string cli_tmp = make_dirs(work_root + "/cli-tmp");

  // ---- CLI contract on the real binary ----
  cli_check(exe, cli_tmp, "cli-help-documents-alias",
            {"--help"}, "0",
            "help lists -a, --alias <name>, underlying_model preservation, rejection without hot-switch and exit 2 validation",
            0, [](const Capture &c) {
              return has(c.output, "-a, --alias <name>") && has(c.output, "underlying_model") &&
                     has(c.output, "never hot-switches") && has(c.output, "exit code 2");
            });
  cli_check(exe, cli_tmp, "cli-alias-missing-value", {"-a"}, "2",
            "missing alias value is a usage error and names requires a value / alias", 2,
            [](const Capture &c) { return has(c.output, "requires a value") && has(c.output, "alias"); });
  cli_check(exe, cli_tmp, "cli-alias-empty", {"--alias", ""}, "2",
            "empty alias value is a usage error and mentions alias", 2,
            [](const Capture &c) { return has(c.output, "alias") && has(c.output, "empty"); });
  cli_check(exe, cli_tmp, "cli-alias-whitespace-only", {"--alias", "   "}, "2",
            "whitespace-only alias is an empty alias usage error", 2,
            [](const Capture &c) { return has(c.output, "alias") && has(c.output, "empty"); });
  cli_check(exe, cli_tmp, "cli-alias-newline", {"--alias", "gemma\n-a"}, "2",
            "alias containing a newline is a usage error mentioning control characters or line breaks", 2,
            [](const Capture &c) { return has(c.output, "control characters") || has(c.output, "line breaks"); });
  cli_check(exe, cli_tmp, "cli-alias-carriage-return", {"-a", "gemma\r-a"}, "2",
            "alias containing CR is a usage error mentioning control characters or line breaks", 2,
            [](const Capture &c) { return has(c.output, "control characters") || has(c.output, "line breaks"); });
  cli_check(exe, cli_tmp, "cli-alias-tab", {"--alias", "gemma\ta"}, "2",
            "alias containing a tab is a usage error mentioning control characters or line breaks", 2,
            [](const Capture &c) { return has(c.output, "control characters") || has(c.output, "line breaks"); });
  cli_check(exe, cli_tmp, "cli-alias-duplicate", {"-a", "gemma-a", "--alias", "wemm-b"}, "2",
            "duplicate -a/--alias is a usage error mentioning cannot be given more than once", 2,
            [](const Capture &c) { return has(c.output, "more than once"); });
  cli_check(exe, cli_tmp, "cli-alias-outside-serving", {"--self-check", "-m", gemma_dir, "--alias", "gemma-a"}, "2",
            "alias with --self-check is rejected as serving-mode-only before any self-check work", 2,
            [](const Capture &c) { return has(c.output, "only valid in serving mode"); });

  // ---- Start two independent real processes ----
  ServiceInit init{exe, work_root, ""};
  const char *gemma_cache_env = std::getenv("GHOSTANE_T04_GEMMA_CACHE");
  if ((gemma_cache_env == nullptr || *gemma_cache_env == '\0')) {
    if (const char *fallback = std::getenv("GHOSTANE_TEST_CACHE_DIR"); fallback != nullptr && *fallback != '\0') {
      gemma_cache_env = fallback;
    }
  }
  const std::string gemma_cache =
      (gemma_cache_env != nullptr && *gemma_cache_env != '\0') ? std::string(gemma_cache_env)
                                                                : work_root + "/gemma-cache";
  const char *wemm_cache_env = std::getenv("GHOSTANE_T04_WEMM_CACHE");
  const std::string wemm_cache = (wemm_cache_env != nullptr && *wemm_cache_env != '\0')
                                     ? std::string(wemm_cache_env)
                                     : work_root + "/wemm-cache";

  const std::uint16_t gemma_port = reserve_free_port();
  const std::uint16_t wemm_port = reserve_free_port();
  Service gemma_initial = start_service(init, "gemma-initial", gemma_dir, gemma_cache, "gemma-a", "-a", gemma_port);
  Service wemm = start_service(init, "wemm", wemm_dir, wemm_cache, "wemm-b", "--alias", wemm_port);

  long long gemma_loading_503 = 0;
  long long wemm_loading_503 = 0;
  bool gemma_ready = false;
  bool wemm_ready = false;
  // Poll both concurrently so each ready_ms measures real process startup
  // from spawn rather than waiting behind the other model's probe loop.
  std::thread gemma_probe([&] { gemma_ready = wait_ready(gemma_initial, 240000, &gemma_loading_503); });
  std::thread wemm_probe([&] { wemm_ready = wait_ready(wemm, 240000, &wemm_loading_503); });
  gemma_probe.join();
  wemm_probe.join();
  {
    const bool passed = gemma_ready && wemm_ready && gemma_initial.pid != wemm.pid && gemma_port != wemm_port;
    check_record("both-instances-ready", "process",
                 "gemma-initial args=" + args_json(gemma_initial.args) + " ; wemm args=" + args_json(wemm.args),
                 "both processes become healthy (HTTP 200 ok) on distinct ports with distinct PIDs and aliases",
                 "gemma_ready=" + std::string(gemma_ready ? "true" : "false") + " ready_ms=" +
                     std::to_string(gemma_initial.ready_ms) + " loading_503_samples=" +
                     std::to_string(gemma_loading_503) + " pid=" + std::to_string(gemma_initial.pid) +
                     " port=" + std::to_string(gemma_port) + "; wemm_ready=" +
                     std::string(wemm_ready ? "true" : "false") + " ready_ms=" + std::to_string(wemm.ready_ms) +
                     " loading_503_samples=" + std::to_string(wemm_loading_503) + " pid=" +
                     std::to_string(wemm.pid) + " port=" + std::to_string(wemm_port),
                 passed);
  }
  if (!gemma_ready || !wemm_ready) {
    std::printf("FAIL: initial instances did not become ready; gemma log:\n%s\nwemm log:\n%s\n",
                read_file(gemma_initial.log_path).c_str(), read_file(wemm.log_path).c_str());
    stop_service(gemma_initial);
    stop_service(wemm);
    write_report(report_path, exe, gemma_dir, wemm_dir, gemma_initial, gemma_initial, wemm);
    if (auto_root) {
      std::error_code ec;
      std::filesystem::remove_all(work_root, ec);
    }
    return 1;
  }

  // Initial metadata binding.
  const MetadataResult gemma_props = check_metadata(gemma_initial, "gemma-initial-props", "/props", "gemma-a",
                                                    "embeddinggemma-2", 768);
  const MetadataResult gemma_models = check_metadata(gemma_initial, "gemma-initial-models", "/v1/models", "gemma-a",
                                                      "embeddinggemma-2", 768);
  const MetadataResult wemm_props = check_metadata(wemm, "wemm-props", "/props", "wemm-b",
                                                   "wemm-embedding-omni-0.9b", 1024);
  const MetadataResult wemm_models = check_metadata(wemm, "wemm-models", "/v1/models", "wemm-b",
                                                    "wemm-embedding-omni-0.9b", 1024);
  check_record("props-models-signature-consistent-gemma", "http",
               "compare index_signature from gemma-initial /props and /v1/models",
               "both endpoints report the same underlying-model index signature",
               "props_signature=" + gemma_props.signature + "; models_signature=" + gemma_models.signature,
               gemma_props.passed && gemma_models.passed && !gemma_props.signature.empty() &&
                   gemma_props.signature == gemma_models.signature);
  check_record("props-models-signature-consistent-wemm", "http",
               "compare index_signature from wemm /props and /v1/models",
               "both endpoints report the same underlying-model index signature",
               "props_signature=" + wemm_props.signature + "; models_signature=" + wemm_models.signature,
               wemm_props.passed && wemm_models.passed && !wemm_props.signature.empty() &&
                   wemm_props.signature == wemm_models.signature);

  // Initial matching, omitted and mismatched model requests.
  const EmbedResult gemma_alias = check_embedding(gemma_initial, "gemma-encode-alias",
                                                   R"({"input":"hello world","model":"gemma-a"})", "gemma-a", 768, 1e-4);
  const EmbedResult gemma_omitted = check_embedding(gemma_initial, "gemma-encode-omitted-model",
                                                    R"({"input":"hello world"})", "gemma-a", 768, 1e-4);
  check_same_vector("gemma-omitted-matches-alias", "gemma-a explicit alias vs omitted model on same input", gemma_omitted,
                    gemma_alias);
  const EmbedResult wemm_alias = check_embedding(wemm, "wemm-encode-alias",
                                                 R"({"input":"hello world","model":"wemm-b"})", "wemm-b", 1024, 0.005);
  const EmbedResult wemm_omitted = check_embedding(wemm, "wemm-encode-omitted-model",
                                                   R"({"input":"hello world"})", "wemm-b", 1024, 0.005);
  check_same_vector("wemm-omitted-matches-alias", "wemm-b explicit alias vs omitted model on same input", wemm_omitted,
                    wemm_alias);

  const int gemma_ready_before = count_occurrences(read_file(gemma_initial.log_path), "embedding engine ready");
  const int wemm_ready_before = count_occurrences(read_file(wemm.log_path), "embedding engine ready");
  const std::size_t gemma_log_before = file_size(gemma_initial.log_path);
  const std::size_t wemm_log_before = file_size(wemm.log_path);

  check_rejected_model(gemma_initial, "gemma-reject-cross-alias-wemm-b",
                       R"({"input":"hello world","model":"wemm-b"})", "wemm-b", "gemma-a");
  check_rejected_model(gemma_initial, "gemma-reject-underlying-canonical-id",
                       R"({"input":"hello world","model":"embeddinggemma-2"})", "embeddinggemma-2", "gemma-a");
  check_rejected_model(gemma_initial, "gemma-reject-unknown-model",
                       R"({"input":"hello world","model":"unknown-model"})", "unknown-model", "gemma-a");
  check_rejected_model(wemm, "wemm-reject-cross-alias-gemma-a",
                       R"({"input":"hello world","model":"gemma-a"})", "gemma-a", "wemm-b");
  check_rejected_model(wemm, "wemm-reject-underlying-canonical-id",
                       R"({"input":"hello world","model":"wemm-embedding-omni-0.9b"})", "wemm-embedding-omni-0.9b",
                       "wemm-b");

  const int gemma_ready_after = count_occurrences(read_file(gemma_initial.log_path), "embedding engine ready");
  const int wemm_ready_after = count_occurrences(read_file(wemm.log_path), "embedding engine ready");
  check_instance_isolation(gemma_initial, "gemma-no-hot-switch-after-rejections", "wemm-embedding-omni-0.9b",
                           gemma_ready_before, gemma_ready_after, "after cross/underlying/unknown model rejections");
  check_instance_isolation(wemm, "wemm-no-hot-switch-after-rejections", "embeddinggemma-2", wemm_ready_before,
                           wemm_ready_after, "after cross/underlying model rejections");
  check_record("gemma-log-silent-on-rejections", "process", "gemma log before vs after rejected model requests",
               "rejected model requests add no new log bytes (no model load/compile attempt)",
               "bytes_before=" + std::to_string(gemma_log_before) + "; bytes_after=" +
                   std::to_string(file_size(gemma_initial.log_path)),
               gemma_log_before == file_size(gemma_initial.log_path));
  check_record("wemm-log-silent-on-rejections", "process", "wemm log before vs after rejected model requests",
               "rejected model requests add no new log bytes (no model load/compile attempt)",
               "bytes_before=" + std::to_string(wemm_log_before) + "; bytes_after=" +
                   std::to_string(file_size(wemm.log_path)),
               wemm_log_before == file_size(wemm.log_path));

  // Recovery: each instance still encodes its own alias and reports identical metadata.
  const EmbedResult gemma_after_reject = check_embedding(gemma_initial, "gemma-encode-after-rejections",
                                                         R"({"input":"hello world","model":"gemma-a"})", "gemma-a", 768,
                                                         1e-4);
  check_same_vector("gemma-stable-after-rejections", "gemma-a matching alias after rejected wrong models",
                    gemma_after_reject, gemma_alias);
  const EmbedResult wemm_after_reject = check_embedding(wemm, "wemm-encode-after-rejections",
                                                        R"({"input":"hello world","model":"wemm-b"})", "wemm-b", 1024,
                                                        0.005);
  check_same_vector("wemm-stable-after-rejections", "wemm-b matching alias after rejected wrong models",
                    wemm_after_reject, wemm_alias);
  {
    const HttpResult props_now = get_path(gemma_initial.port, "/props");
    check_record("gemma-props-unchanged-after-rejections", "http", "GET /props on gemma-a after rejections",
                 "HTTP 200 body byte-identical to initial /props (still alias gemma-a, underlying embeddinggemma-2)",
                 "status=" + std::to_string(props_now.status) + "; body_identical=" +
                     (props_now.body == gemma_props.raw ? "true" : "false"),
                 props_now.status == 200 && props_now.body == gemma_props.raw);
    const HttpResult models_now = get_path(gemma_initial.port, "/v1/models");
    check_record("gemma-models-unchanged-after-rejections", "http", "GET /v1/models on gemma-a after rejections",
                 "HTTP 200 body byte-identical to initial /v1/models",
                 "status=" + std::to_string(models_now.status) + "; body_identical=" +
                     (models_now.body == gemma_models.raw ? "true" : "false"),
                 models_now.status == 200 && models_now.body == gemma_models.raw);
  }
  {
    const HttpResult props_now = get_path(wemm.port, "/props");
    check_record("wemm-props-unchanged-after-rejections", "http", "GET /props on wemm-b after rejections",
                 "HTTP 200 body byte-identical to initial /props (still alias wemm-b, underlying WeMM)",
                 "status=" + std::to_string(props_now.status) + "; body_identical=" +
                     (props_now.body == wemm_props.raw ? "true" : "false"),
                 props_now.status == 200 && props_now.body == wemm_props.raw);
    const HttpResult models_now = get_path(wemm.port, "/v1/models");
    check_record("wemm-models-unchanged-after-rejections", "http", "GET /v1/models on wemm-b after rejections",
                 "HTTP 200 body byte-identical to initial /v1/models",
                 "status=" + std::to_string(models_now.status) + "; body_identical=" +
                     (models_now.body == wemm_models.raw ? "true" : "false"),
                 models_now.status == 200 && models_now.body == wemm_models.raw);
  }

  // ---- Stop Gemma: WeMM keeps serving ----
  {
    const int status = stop_service(gemma_initial);
    const bool closed = wait_port_closed(gemma_port, 3000);
    check_record("stop-gemma-clean", "process", "SIGTERM gemma-initial pid=" + std::to_string(gemma_initial.pid) +
                                                    " port=" + std::to_string(gemma_port),
                 "process exits 0 gracefully and its port stops accepting connections",
                 "exit=" + std::to_string(exit_status_code(status)) + "; port_closed=" +
                     (closed ? "true" : "false"),
                 exited_ok(status) && closed);
  }
  {
    const HttpResult health = get_path(wemm.port, "/health");
    check_record("wemm-health-after-gemma-stop", "http", "GET /health on wemm-b after gemma-a stopped",
                 "HTTP 200 {\"status\":\"ok\"} from the still-running WeMM process",
                 "status=" + std::to_string(health.status) + "; body=" + health.body,
                 health.status == 200 && has(health.body, "ok"));
  }
  check_metadata(wemm, "wemm-props-after-gemma-stop", "/props", "wemm-b", "wemm-embedding-omni-0.9b", 1024);
  {
    const EmbedResult reply = check_embedding(wemm, "wemm-encode-after-gemma-stop",
                                              R"({"input":"hello world","model":"wemm-b"})", "wemm-b", 1024, 0.005);
    check_same_vector("wemm-vector-stable-after-gemma-stop", "wemm-b encode after gemma-a process stopped", reply,
                      wemm_alias);
  }
  check_embedding(wemm, "wemm-encode-omitted-after-gemma-stop", R"({"input":"hello world"})", "wemm-b", 1024,
                  0.005);
  check_rejected_model(wemm, "wemm-reject-gemma-a-after-gemma-stop", R"({"input":"hello world","model":"gemma-a"})",
                       "gemma-a", "wemm-b");
  check_instance_isolation(wemm, "wemm-no-hot-switch-after-gemma-stop", "embeddinggemma-2", wemm_ready_before,
                           count_occurrences(read_file(wemm.log_path), "embedding engine ready"),
                           "after gemma-a process stopped and rejected gemma-a model");

  // ---- Restart an independent Gemma instance on a new port, same alias/cache ----
  const std::uint16_t gemma_restart_port = reserve_free_port();
  Service gemma_restarted = start_service(init, "gemma-restarted", gemma_dir, gemma_cache, "gemma-a", "--alias",
                                          gemma_restart_port);
  long long gemma_restart_loading_503 = 0;
  const bool restarted_ready = wait_ready(gemma_restarted, 240000, &gemma_restart_loading_503);
  check_record("gemma-restart-ready", "process",
               "restart gemma-a args=" + args_json(gemma_restarted.args) + " while wemm-b still runs",
               "restarted independent process becomes healthy on a new distinct port with a new PID",
               "ready=" + std::string(restarted_ready ? "true" : "false") + "; ready_ms=" +
                   std::to_string(gemma_restarted.ready_ms) + "; pid=" + std::to_string(gemma_restarted.pid) +
                   "; port=" + std::to_string(gemma_restart_port) + "; loading_503_samples=" +
                   std::to_string(gemma_restart_loading_503) + "; distinct_pid=" +
                   ((gemma_restarted.pid != gemma_initial.pid && gemma_restarted.pid != wemm.pid) ? "true" : "false"),
               restarted_ready && gemma_restarted.port != wemm.port && gemma_restarted.pid != wemm.pid &&
                   gemma_restarted.pid != gemma_initial.pid);
  if (!restarted_ready) {
    std::printf("FAIL: restarted gemma instance did not become ready; log:\n%s\n",
                read_file(gemma_restarted.log_path).c_str());
    stop_service(wemm);
    write_report(report_path, exe, gemma_dir, wemm_dir, gemma_initial, gemma_restarted, wemm);
    return 1;
  }
  const MetadataResult restarted_props = check_metadata(gemma_restarted, "gemma-restarted-props", "/props", "gemma-a",
                                                         "embeddinggemma-2", 768);
  const MetadataResult restarted_models = check_metadata(gemma_restarted, "gemma-restarted-models", "/v1/models",
                                                          "gemma-a", "embeddinggemma-2", 768);
  check_record("gemma-restarted-metadata-matches-initial", "http",
               "compare /props and /v1/models of restarted gemma-a (new port) with gemma-initial",
               "alias binding and metadata bodies are identical across restarts and ports",
               "props_identical=" + std::string(restarted_props.raw == gemma_props.raw ? "true" : "false") +
                   "; models_identical=" + std::string(restarted_models.raw == gemma_models.raw ? "true" : "false"),
               restarted_props.passed && restarted_models.passed && restarted_props.raw == gemma_props.raw &&
                   restarted_models.raw == gemma_models.raw);
  const EmbedResult restarted_alias = check_embedding(gemma_restarted, "gemma-restarted-encode-alias",
                                                      R"({"input":"hello world","model":"gemma-a"})", "gemma-a", 768,
                                                      1e-4);
  check_same_vector("gemma-restarted-vector-stable", "restarted gemma-a explicit alias vs initial gemma-a vector",
                    restarted_alias, gemma_alias);
  check_embedding(gemma_restarted, "gemma-restarted-encode-omitted", R"({"input":"hello world"})", "gemma-a", 768,
                  1e-4);
  const EmbedResult wemm_while_restarted = check_embedding(wemm, "wemm-encode-while-gemma-restarted",
                                                           R"({"input":"hello world","model":"wemm-b"})", "wemm-b",
                                                           1024, 0.005);
  check_same_vector("wemm-stable-while-gemma-restarted", "wemm-b encode while restarted gemma-a also runs",
                    wemm_while_restarted, wemm_alias);

  const int restarted_ready_before = count_occurrences(read_file(gemma_restarted.log_path), "embedding engine ready");
  check_rejected_model(gemma_restarted, "gemma-restarted-reject-wemm-b",
                       R"({"input":"hello world","model":"wemm-b"})", "wemm-b", "gemma-a");
  check_rejected_model(gemma_restarted, "gemma-restarted-reject-underlying-id",
                       R"({"input":"hello world","model":"embeddinggemma-2"})", "embeddinggemma-2", "gemma-a");
  const int restarted_ready_after =
      count_occurrences(read_file(gemma_restarted.log_path), "embedding engine ready");
  check_instance_isolation(gemma_restarted, "gemma-restarted-no-hot-switch", "wemm-embedding-omni-0.9b",
                           restarted_ready_before, restarted_ready_after,
                           "after cross/underlying model rejections with wemm-b running");

  // ---- Stop WeMM: the remaining Gemma process keeps serving ----
  {
    const int status = stop_service(wemm);
    const bool closed = wait_port_closed(wemm_port, 3000);
    check_record("stop-wemm-clean", "process", "SIGTERM wemm pid=" + std::to_string(wemm.pid) + " port=" +
                                                    std::to_string(wemm_port),
                 "process exits 0 gracefully and its port stops accepting connections",
                 "exit=" + std::to_string(exit_status_code(status)) + "; port_closed=" +
                     (closed ? "true" : "false"),
                 exited_ok(status) && closed);
  }
  {
    const HttpResult health = get_path(gemma_restarted.port, "/health");
    check_record("gemma-health-after-wemm-stop", "http", "GET /health on restarted gemma-a after wemm-b stopped",
                 "HTTP 200 {\"status\":\"ok\"} from the still-running Gemma process",
                 "status=" + std::to_string(health.status) + "; body=" + health.body,
                 health.status == 200 && has(health.body, "ok"));
  }
  check_metadata(gemma_restarted, "gemma-props-after-wemm-stop", "/props", "gemma-a", "embeddinggemma-2", 768);
  {
    const EmbedResult reply = check_embedding(gemma_restarted, "gemma-encode-after-wemm-stop",
                                              R"({"input":"hello world","model":"gemma-a"})", "gemma-a", 768, 1e-4);
    check_same_vector("gemma-vector-stable-after-wemm-stop", "restarted gemma-a encode after wemm-b process stopped",
                      reply, gemma_alias);
  }
  check_embedding(gemma_restarted, "gemma-encode-omitted-after-wemm-stop", R"({"input":"hello world"})", "gemma-a",
                  768, 1e-4);
  check_rejected_model(gemma_restarted, "gemma-reject-wemm-b-after-wemm-stop",
                       R"({"input":"hello world","model":"wemm-b"})", "wemm-b", "gemma-a");
  check_instance_isolation(gemma_restarted, "gemma-restarted-no-hot-switch-after-wemm-stop",
                           "wemm-embedding-omni-0.9b", restarted_ready_before,
                           count_occurrences(read_file(gemma_restarted.log_path), "embedding engine ready"),
                           "after wemm-b process stopped and rejected wemm-b model");
  {
    const HttpResult props_now = get_path(gemma_restarted.port, "/props");
    check_record("gemma-props-unchanged-after-wemm-stop", "http",
                 "GET /props on restarted gemma-a after wemm-b stopped",
                 "HTTP 200 body byte-identical to initial /props",
                 "status=" + std::to_string(props_now.status) + "; body_identical=" +
                     (props_now.body == gemma_props.raw ? "true" : "false"),
                 props_now.status == 200 && props_now.body == gemma_props.raw);
  }

  // ---- Clean shutdown of the last instance ----
  {
    const int status = stop_service(gemma_restarted);
    const bool closed = wait_port_closed(gemma_restart_port, 3000);
    check_record("stop-gemma-restarted-clean", "process",
                 "SIGTERM gemma-restarted pid=" + std::to_string(gemma_restarted.pid) + " port=" +
                     std::to_string(gemma_restart_port),
                 "process exits 0 gracefully and its port stops accepting connections",
                 "exit=" + std::to_string(exit_status_code(status)) + "; port_closed=" +
                     (closed ? "true" : "false"),
                 exited_ok(status) && closed);
  }

  write_report(report_path, exe, gemma_dir, wemm_dir, gemma_initial, gemma_restarted, wemm);
  if (auto_root && std::getenv("GHOSTANE_T04_KEEP_WORK") == nullptr) {
    std::error_code ec;
    std::filesystem::remove_all(work_root, ec);
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
