// Black-box acceptance tests for T53c: Core ML --ane-quant auto across real
// fp16/w8a16/w8a8/w4a16 profiles on the read-only official EmbeddingGemma 2
// safetensors source, plus honest prebuilt-package fallback. Drives the real
// ghost-ane-embed process strictly through CLI and HTTP. Reference vectors
// (official PyTorch FP32; same-source CPU FP32 dequantized for W4A16) are
// read-only external inputs; records are replay fixtures, never fabricated
// performance claims.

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
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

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

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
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

void make_dirs(const std::string &path) {
  std::string current;
  for (const char c : path) {
    current.push_back(c);
    if (c == '/' && current.size() > 1) ::mkdir(current.c_str(), 0700);
  }
  if (!current.empty()) ::mkdir(current.c_str(), 0700);
}

void remove_tree(const std::string &path) {
  std::error_code ec;
  fs::remove_all(path, ec);
}

std::vector<std::string> build_env(const std::string &home, const std::string &tmpdir) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("HOME=", 0) == 0 || entry.rfind("CFFIXED_USER_HOME=", 0) == 0 ||
        entry.rfind("TMPDIR=", 0) == 0 || entry.rfind("GHOST_ANE_EMBED_CACHE_DIR=", 0) == 0 ||
        entry.rfind("GHOSTANE_ANE_LIBRARY_PATH=", 0) == 0) {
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
  const std::string pattern = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") +
                              "/ghostane-t53c-out-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  const int out_fd = ::mkstemp(buffer.data());
  if (out_fd < 0) {
    std::perror("mkstemp");
    std::exit(2);
  }
  child.output_path = buffer.data();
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
  const int status = wait_for_exit(child.pid, 15000);
  child.pid = -1;
  return status;
}

struct Capture {
  int status = -1;
  bool timed_out = false;
  std::string output;
};

Capture run_capture(const std::string &exe, const std::vector<std::string> &args, int timeout_ms,
                    const std::string &home, const std::string &tmpdir) {
  Child child = spawn_child(exe, args, build_env(home, tmpdir));
  const int status = wait_for_exit(child.pid, timeout_ms);
  child.pid = -1;
  Capture capture;
  capture.status = status;
  capture.timed_out = (status == -1) || (status == 9);
  capture.output = read_file(child.output_path);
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
  int status = 0;
  std::string body;
};

HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{180, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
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

bool all_finite(const std::vector<double> &v) {
  for (double x : v) if (!std::isfinite(x)) return false;
  return true;
}

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

std::string string_field(const ghostane::json::Value *root, const char *key) {
  if (root == nullptr) return "";
  const ghostane::json::Value *v = root->find(key);
  return v && v->type == ghostane::json::Value::Type::String ? v->string : "";
}

std::vector<double> number_array(const ghostane::json::Value *value) {
  std::vector<double> out;
  if (value == nullptr || value->type != ghostane::json::Value::Type::Array) return out;
  for (const auto &item : value->array) {
    if (item.type != ghostane::json::Value::Type::Number) return {};
    out.push_back(item.number);
  }
  return out;
}

std::string log_field(const std::string &line, const std::string &key) {
  const std::string needle = " " + key + "=";
  const std::size_t start = line.find(needle);
  if (start == std::string::npos) return "";
  std::size_t pos = start + needle.size();
  std::size_t end = pos;
  while (end < line.size() && line[end] != ' ') ++end;
  return line.substr(pos, end - pos);
}

std::string log_line_with(const std::string &log, const std::string &needle) {
  const std::size_t start = log.find(needle);
  if (start == std::string::npos) return "";
  const std::size_t line_start = log.rfind('\n', start);
  const std::size_t line_end = log.find('\n', start);
  return log.substr(line_start == std::string::npos ? 0 : line_start + 1,
                    (line_end == std::string::npos ? log.size() : line_end) -
                        (line_start == std::string::npos ? 0 : line_start + 1));
}

struct RefCase {
  std::string id;
  std::string input;
  std::vector<double> embedding;
  std::map<std::size_t, std::vector<double>> mrl;
};

bool parse_mrl_field(const ghostane::json::Value &item, std::map<std::size_t, std::vector<double>> *out) {
  const ghostane::json::Value *mrl = item.find("mrl_embeddings");
  if (mrl == nullptr || mrl->type != ghostane::json::Value::Type::Object) return false;
  for (const std::size_t dim : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    const std::vector<double> values = number_array(mrl->find(std::to_string(dim)));
    if (values.size() != dim) return false;
    (*out)[dim] = values;
  }
  return true;
}

bool load_official_reference(const std::string &dir, std::vector<RefCase> *cases, std::string *error) {
  const auto root = ghostane::json::parse(read_file(dir + "/cases.json"), error);
  if (!root.has_value()) return false;
  const ghostane::json::Value *list = root->find("cases");
  if (list == nullptr || list->type != ghostane::json::Value::Type::Array || list->array.empty()) return false;
  for (const auto &item : list->array) {
    RefCase c;
    c.id = string_field(&item, "id");
    c.input = string_field(&item, "input");
    c.embedding = number_array(item.find("embedding"));
    if (c.id.empty() || c.input.empty() || c.embedding.size() != 768) return false;
    cases->push_back(std::move(c));
  }
  const auto mrl_root = ghostane::json::parse(read_file(dir + "/mrl_cases.json"), error);
  if (!mrl_root.has_value()) return false;
  const ghostane::json::Value *mrl_list = mrl_root->find("cases");
  if (mrl_list == nullptr || mrl_list->type != ghostane::json::Value::Type::Array) return false;
  for (const auto &item : mrl_list->array) {
    const std::string id = string_field(&item, "id");
    auto it = std::find_if(cases->begin(), cases->end(), [&](const RefCase &c) { return c.id == id; });
    if (it == cases->end() || !parse_mrl_field(item, &it->mrl)) return false;
  }
  for (const RefCase &c : *cases) {
    if (c.mrl.size() != 4) return false;
  }
  return !cases->empty();
}

bool load_w4_reference(const std::string &dir, std::vector<RefCase> *cases, std::string *error) {
  const auto root = ghostane::json::parse(read_file(dir + "/cases.json"), error);
  if (!root.has_value()) return false;
  const ghostane::json::Value *list = root->find("cases");
  if (list == nullptr || list->type != ghostane::json::Value::Type::Array || list->array.empty()) return false;
  for (const auto &item : list->array) {
    RefCase c;
    c.id = string_field(&item, "id");
    c.input = string_field(&item, "input");
    c.embedding = number_array(item.find("embedding"));
    if (c.id.empty() || c.input.empty() || c.embedding.size() != 768 || !parse_mrl_field(item, &c.mrl)) return false;
    cases->push_back(std::move(c));
  }
  return !cases->empty();
}

struct EmbedResult {
  int status = 0;
  bool json_ok = false;
  std::vector<double> values;
  std::string requested_quant;
  std::string effective_profile;
  std::string profile;
  std::string index_signature;
  std::string raw_body;
  int64_t dimensions = -1;
  bool has_quant_selection = false;
};

EmbedResult request_embedding(std::uint16_t port, const std::string &text, int dimensions = 0) {
  EmbedResult reply;
  std::string body = "{\"input\":" + ghostane::json::quote(text);
  if (dimensions > 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  const HttpResult http = http_request(port, "POST", "/v1/embeddings", body);
  reply.status = http.status;
  if (http.status != 200) return reply;
  std::string error;
  const auto root = ghostane::json::parse(http.body, &error);
  if (!root.has_value()) return reply;
  reply.json_ok = true;
  reply.raw_body = http.body;
  reply.has_quant_selection = root->find("quant_selection") != nullptr;
  reply.requested_quant = string_field(&*root, "requested_quant");
  reply.effective_profile = string_field(&*root, "effective_profile");
  reply.profile = string_field(&*root, "profile");
  reply.index_signature = string_field(&*root, "index_signature");
  if (const auto *dims = root->find("dimensions");
      dims && dims->type == ghostane::json::Value::Type::Number && dims->number_is_integer) {
    reply.dimensions = dims->integer;
  }
  const auto *data = root->find("data");
  if (data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1) {
    reply.values = number_array(data->array[0].find("embedding"));
  }
  return reply;
}

struct Observation {
  bool ready = false;
  double ready_ms = 0.0;
  int exit_code = -1;
  std::string log;
  std::string port_error;
  int props_status = 0;
  int models_status = 0;
  std::string props_body;
  std::string models_body;
  std::string props_requested_quant, props_effective_profile, props_profile, props_source_dtype;
  std::string props_weight_conversion, props_weight_precision, props_activation_precision;
  std::string props_weight_quantization, props_activation_quantization, props_weight_storage;
  std::string props_activation_scale_decomposition;
  std::string props_index_signature, props_index_preimage;
  std::vector<std::string> props_modalities;
  std::map<std::string, std::string> props_signatures;
  std::vector<EmbedResult> embeds;
  std::map<int, std::vector<EmbedResult>> mrl_embeds;
};

Observation observe_service(const std::string &exe, const std::string &model_dir, const std::vector<RefCase> &cases,
                            const std::vector<std::string> &extra_args, const std::string &cache_dir,
                            const std::string &home, const std::string &tmpdir, int timeout_ms) {
  Observation obs;
  const std::uint16_t port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(port),
                                   "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  auto start = std::chrono::steady_clock::now();
  Child child = spawn_child(exe, args, build_env(home, tmpdir));
  const int wait_connect_ms = 30000;
  int waited = 0;
  while (!try_connect(port, 100)) {
    int status = 0;
    if (::waitpid(child.pid, &status, WNOHANG) == child.pid) {
      obs.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -2;
      child.pid = -1;
      obs.log = read_file(child.output_path);
      ::unlink(child.output_path.c_str());
      return obs;
    }
    if (waited >= wait_connect_ms) break;
    ::usleep(10000);
    waited += 10;
  }
  while (waited < timeout_ms) {
    const HttpResult health = http_request(port, "GET", "/health", "");
    if (health.status == 200 && has(health.body, "ok")) {
      obs.ready = true;
      obs.ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      break;
    }
    int status = 0;
    if (::waitpid(child.pid, &status, WNOHANG) == child.pid) {
      obs.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -2;
      child.pid = -1;
      break;
    }
    ::usleep(20000);
    waited += 20;
  }
  if (obs.ready) {
    const HttpResult props = http_request(port, "GET", "/props", "");
    const HttpResult models = http_request(port, "GET", "/v1/models", "");
    obs.props_status = props.status;
    obs.models_status = models.status;
    obs.props_body = props.body;
    obs.models_body = models.body;
    std::string error;
    const auto props_root = ghostane::json::parse(props.body, &error);
    if (props_root.has_value()) {
      obs.props_requested_quant = string_field(&*props_root, "requested_quant");
      obs.props_effective_profile = string_field(&*props_root, "effective_profile");
      obs.props_profile = string_field(&*props_root, "profile");
      obs.props_source_dtype = string_field(&*props_root, "source_dtype");
      obs.props_weight_conversion = string_field(&*props_root, "weight_conversion");
      obs.props_weight_precision = string_field(&*props_root, "weight_precision");
      obs.props_activation_precision = string_field(&*props_root, "activation_precision");
      obs.props_weight_quantization = string_field(&*props_root, "weight_quantization");
      obs.props_activation_quantization = string_field(&*props_root, "activation_quantization");
      obs.props_activation_scale_decomposition = string_field(&*props_root, "activation_scale_decomposition");
      obs.props_weight_storage = string_field(&*props_root, "weight_storage");
      obs.props_index_signature = string_field(&*props_root, "index_signature");
      obs.props_index_preimage = string_field(&*props_root, "index_signature_preimage");
      if (const auto *mods = props_root->find("modalities"); mods && mods->type == ghostane::json::Value::Type::Array) {
        for (const auto &m : mods->array) if (m.type == ghostane::json::Value::Type::String) obs.props_modalities.push_back(m.string);
      }
      if (const auto *sigs = props_root->find("index_signatures");
          sigs && sigs->type == ghostane::json::Value::Type::Object) {
        for (const auto &entry : sigs->object) {
          if (entry.second.type == ghostane::json::Value::Type::String) {
            obs.props_signatures[entry.first] = entry.second.string;
          }
        }
      }
    }
    for (const RefCase &c : cases) obs.embeds.push_back(request_embedding(port, c.input));
    for (const int dim : {128, 256, 512}) {
      std::vector<EmbedResult> results;
      for (const RefCase &c : cases) results.push_back(request_embedding(port, c.input, dim));
      obs.mrl_embeds[dim] = std::move(results);
    }
  }
  if (child.pid > 0) {
    const int status = stop_child(child);
    obs.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? 128 + WTERMSIG(status) : -2);
  }
  obs.log = read_file(child.output_path);
  ::unlink(child.output_path.c_str());
  return obs;
}

std::string hex64_like(const std::string &value) {
  if (value.size() != 64) return "";
  for (const char c : value) if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return "";
  return value;
}

struct SelectionView {
  bool present = false;
  bool invalid = false;
  std::string decision;
  std::string reason;
  std::string detail;
  std::string input_version;
  std::string device;
  bool selected_is_null = true;
  std::string selected_profile;
  bool records_source_is_null = true;
  std::string records_source;
  bool records_provided = false;
  long long records_total = -1;
  long long matching_records = -1;
  long long unique_profiles = -1;
  long long qualified_count = -1;
  long long rejected_count = -1;
  std::vector<std::string> qualified_profiles;
  long long first_record_count = -1;
  std::vector<std::string> first_request_names;
  double first_p50_latency_ms = -1.0;
  double first_throughput = -1.0;
  std::vector<std::string> rejected_profiles;
  std::vector<std::string> rejected_reasons;
};

long long int_field(const ghostane::json::Value *object, const char *key) {
  if (object == nullptr) return -1;
  const auto *value = object->find(key);
  if (value == nullptr || value->type != ghostane::json::Value::Type::Number || !value->number_is_integer) return -1;
  return static_cast<long long>(value->integer);
}

double number_field(const ghostane::json::Value *object, const char *key) {
  if (object == nullptr) return -1.0;
  const auto *value = object->find(key);
  if (value == nullptr || value->type != ghostane::json::Value::Type::Number) return -1.0;
  return value->number;
}

SelectionView parse_selection_view(const ghostane::json::Value *selection) {
  SelectionView view;
  if (selection == nullptr) return view;
  if (selection->type != ghostane::json::Value::Type::Object) { view.present = true; view.invalid = true; return view; }
  view.present = true;
  view.decision = string_field(selection, "decision");
  view.reason = string_field(selection, "reason");
  view.detail = string_field(selection, "detail");
  view.input_version = string_field(selection, "input_version");
  view.device = string_field(selection, "device");
  const auto *selected = selection->find("selected_profile");
  if (selected != nullptr && selected->type == ghostane::json::Value::Type::String) {
    view.selected_is_null = false;
    view.selected_profile = selected->string;
  } else if (selected == nullptr || selected->type != ghostane::json::Value::Type::Null) {
    view.selected_is_null = false; view.invalid = true;
  }
  const auto *source = selection->find("records_source");
  if (source != nullptr && source->type == ghostane::json::Value::Type::String) {
    view.records_source_is_null = false;
    view.records_source = source->string;
  } else if (source == nullptr || source->type != ghostane::json::Value::Type::Null) {
    view.records_source_is_null = false; view.invalid = true;
  }
  if (const auto *provided = selection->find("records_provided");
      provided != nullptr && provided->type == ghostane::json::Value::Type::Boolean) view.records_provided = provided->boolean;
  view.records_total = int_field(selection, "records_total");
  view.matching_records = int_field(selection, "matching_records");
  view.unique_profiles = int_field(selection, "unique_profiles");
  if (const auto *qualified = selection->find("qualified_candidates");
      qualified != nullptr && qualified->type == ghostane::json::Value::Type::Array) {
    view.qualified_count = static_cast<long long>(qualified->array.size());
    for (const auto &candidate : qualified->array) {
      view.qualified_profiles.push_back(string_field(&candidate, "effective_profile"));
    }
    if (!qualified->array.empty()) {
      const auto &first = qualified->array[0];
      view.first_record_count = int_field(&first, "record_count");
      view.first_p50_latency_ms = number_field(&first, "p50_latency_ms");
      view.first_throughput = number_field(&first, "throughput_vectors_per_second");
      if (const auto *names = first.find("request_names"); names && names->type == ghostane::json::Value::Type::Array) {
        for (const auto &name : names->array) if (name.type == ghostane::json::Value::Type::String) view.first_request_names.push_back(name.string);
      }
    }
  }
  if (const auto *rejected = selection->find("rejected");
      rejected != nullptr && rejected->type == ghostane::json::Value::Type::Array) {
    view.rejected_count = static_cast<long long>(rejected->array.size());
    for (const auto &rejection : rejected->array) {
      view.rejected_profiles.push_back(string_field(&rejection, "effective_profile"));
      view.rejected_reasons.push_back(string_field(&rejection, "reason"));
    }
  }
  return view;
}

SelectionView props_selection(const std::string &props_body) {
  std::string error;
  const auto root = ghostane::json::parse(props_body, &error);
  if (!root.has_value()) return SelectionView{};
  return parse_selection_view(root->find("quant_selection"));
}

SelectionView models_selection(const std::string &models_body) {
  std::string error;
  const auto root = ghostane::json::parse(models_body, &error);
  if (!root.has_value()) return SelectionView{};
  const auto *data = root->find("data");
  if (data == nullptr || data->type != ghostane::json::Value::Type::Array || data->array.size() != 1) return SelectionView{};
  return parse_selection_view(data->array[0].find("quant_selection"));
}

SelectionView embed_selection(const std::string &body) {
  std::string error;
  const auto root = ghostane::json::parse(body, &error);
  if (!root.has_value()) return SelectionView{};
  return parse_selection_view(root->find("quant_selection"));
}

bool selection_same(const SelectionView &a, const SelectionView &b) {
  return a.present == b.present && a.decision == b.decision && a.reason == b.reason &&
         a.selected_is_null == b.selected_is_null && a.selected_profile == b.selected_profile &&
         a.records_source == b.records_source && a.records_total == b.records_total &&
         a.matching_records == b.matching_records && a.unique_profiles == b.unique_profiles &&
         a.qualified_count == b.qualified_count && a.rejected_count == b.rejected_count &&
         a.device == b.device && a.input_version == b.input_version;
}

std::string cache_log_line(const std::string &log) {
  return log_line_with(log, "coreml cache decision=");
}

bool rejected_reason_is(const SelectionView &view, const std::string &profile, const std::string &reason) {
  for (std::size_t i = 0; i < view.rejected_profiles.size() && i < view.rejected_reasons.size(); ++i) {
    if (view.rejected_profiles[i] == profile && view.rejected_reasons[i] == reason) return true;
  }
  return false;
}

void check_vectors(const std::vector<RefCase> &cases, const Observation &obs, const std::string &label,
                   const std::string &reference_label, double threshold, bool check_mrl) {
  const std::size_t count = std::min(obs.embeds.size(), cases.size());
  check(count == cases.size() && !cases.empty(), label + ": received one 768-d embedding per official case");
  bool finite_ok = true, dims_ok = true, norm_ok = true, cos_ok = true;
  double worst_norm_error = 0.0;
  double min_cos = 1.0;
  for (std::size_t i = 0; i < count; ++i) {
    const EmbedResult &e = obs.embeds[i];
    const RefCase &c = cases[i];
    const bool finite = all_finite(e.values);
    const bool dims = e.status == 200 && e.json_ok && e.values.size() == 768 && e.dimensions == 768;
    const double norm = l2_norm(e.values);
    const double norm_err = std::fabs(norm - 1.0);
    const double cos = cosine(e.values, c.embedding);
    finite_ok = finite_ok && finite;
    dims_ok = dims_ok && dims;
    norm_ok = norm_ok && norm_err <= 0.01;
    cos_ok = cos_ok && cos >= threshold;
    worst_norm_error = std::max(worst_norm_error, norm_err);
    min_cos = std::min(min_cos, cos);
    std::printf("  %s ref=%s case=%s status=%d dims=%zu finite=%s norm=%.9f cosine=%.12f\n",
                label.c_str(), reference_label.c_str(), c.id.c_str(), e.status, e.values.size(),
                finite ? "true" : "false", norm, cos);
  }
  check(finite_ok && dims_ok, label + ": 768-d vectors finite with matching response dimensions");
  check(norm_ok, label + ": 768-d vectors L2-normalized within tolerance (worst error " +
                     std::to_string(worst_norm_error) + ")");
  check(cos_ok, label + ": 768-d official-case cosine >= " + std::to_string(threshold) + " against " +
                     reference_label + " (min " + std::to_string(min_cos) + ")");
  if (!check_mrl) return;
  bool mrl_all = true;
  for (const std::size_t dim : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    double dim_min_cos = 1.0;
    double dim_worst_norm = 0.0;
    bool dim_ok = true;
    bool sig_ok = true;
    for (std::size_t i = 0; i < cases.size(); ++i) {
      const EmbedResult *e = nullptr;
      if (dim == 768) e = &obs.embeds[i];
      else e = &obs.mrl_embeds.at(static_cast<int>(dim))[i];
      const std::vector<double> &ref = cases[i].mrl.at(dim);
      const bool finite = all_finite(e->values);
      const bool dims = e->status == 200 && e->json_ok && e->values.size() == dim &&
                        e->dimensions == static_cast<int64_t>(dim);
      const double norm_err = std::fabs(l2_norm(e->values) - 1.0);
      const double cos = cosine(e->values, ref);
      const auto sig_it = obs.props_signatures.find(std::to_string(dim));
      const bool signature_match = sig_it != obs.props_signatures.end() && e->index_signature == sig_it->second;
      dim_ok = dim_ok && finite && dims && cos >= threshold && norm_err <= 0.01;
      sig_ok = sig_ok && signature_match;
      dim_min_cos = std::min(dim_min_cos, cos);
      dim_worst_norm = std::max(dim_worst_norm, norm_err);
    }
    std::printf("  %s ref=%s MRL dim=%zu cases=%zu min_cosine=%.12f worst_norm_err=%.3e signature_match=%s\n",
                label.c_str(), reference_label.c_str(), dim, cases.size(), dim_min_cos, dim_worst_norm,
                sig_ok ? "true" : "false");
    check(dim_ok, label + ": MRL dimension " + std::to_string(dim) + " finite/unit-norm/cosine >= " +
                      std::to_string(threshold) + " against " + reference_label + " (min " +
                      std::to_string(dim_min_cos) + ")");
    mrl_all = mrl_all && dim_ok && sig_ok;
  }
  check(mrl_all, label + ": MRL per-dimension IndexSignatures match response signatures and all dimensions pass");
}

void check_common_auto_embedding_reporting(const Observation &obs, const std::string &label) {
  const SelectionView props = props_selection(obs.props_body);
  const SelectionView models = models_selection(obs.models_body);
  check(obs.props_status == 200 && obs.models_status == 200 && props.present && !props.invalid &&
            models.present && !models.invalid && selection_same(props, models),
        label + ": /props and /v1/models both expose identical valid quant_selection metadata");
  check(hex64_like(props.input_version).size() == 64 && !props.device.empty() &&
            has(props.device, "Apple M5 Pro"),
        label + ": quant_selection reports 64-hex input_version and current execution device '" + props.device + "'");
  bool embeds_ok = !obs.embeds.empty();
  for (const EmbedResult &e : obs.embeds) {
    if (e.status != 200 || !e.json_ok || e.requested_quant != "auto" ||
        e.effective_profile != obs.props_effective_profile || e.profile != obs.props_profile ||
        e.index_signature != obs.props_index_signature || !e.has_quant_selection) embeds_ok = false;
  }
  check(embeds_ok, label + ": all 768-d /v1/embeddings report requested_quant=auto, actual profile, quant_selection and matching IndexSignature");
  if (!obs.embeds.empty()) {
    const SelectionView embed = embed_selection(obs.embeds[0].raw_body);
    check(embed.present && selection_same(props, embed),
          label + ": /v1/embeddings quant_selection matches /props decision/reason/counts/device/input_version");
  }
  bool mrl_ok = true;
  for (const int dim : {128, 256, 512}) {
    for (const EmbedResult &e : obs.mrl_embeds.at(dim)) {
      if (e.status != 200 || !e.json_ok || e.requested_quant != "auto" ||
          e.effective_profile != obs.props_effective_profile || e.dimensions != dim || !e.has_quant_selection) {
        mrl_ok = false;
      }
      const auto it = obs.props_signatures.find(std::to_string(dim));
      if (it == obs.props_signatures.end() || e.index_signature != it->second) mrl_ok = false;
    }
  }
  check(mrl_ok, label + ": all MRL-dimension embeddings report the same auto profile, quant_selection and per-dimension index signatures");
}

std::string make_record_json(const std::string &backend, const std::string &model, const std::string &input_version,
                             const std::string &requested, const std::string &actual, const std::string &device,
                             const std::string &reference, double min_cosine, double p50_ms, double throughput) {
  char buffer[2048];
  std::snprintf(buffer, sizeof(buffer),
                "{\"backend\":\"%s\",\"model\":\"%s\",\"input_version\":\"%s\","
                "\"requested_quant\":\"%s\",\"effective_profile\":\"%s\",\"device\":\"%s\","
                "\"accuracy\":{\"min_cosine\":%.12g,\"reference\":\"%s\",\"finite\":true,"
                "\"l2_normalized\":true,\"per_bucket_dimension_checked\":true},"
                "\"performance\":{\"p50_latency_ms\":%.9g,\"throughput_vectors_per_second\":%.9g}}",
                backend.c_str(), model.c_str(), input_version.c_str(), requested.c_str(), actual.c_str(),
                device.c_str(), min_cosine, reference.c_str(), p50_ms, throughput);
  return std::string(buffer);
}

std::string records_document(const std::vector<std::string> &records) {
  std::string out = "{\"format\":\"GhostAneEmbed|quant-selection-records-v1\",\"records\":[";
  for (std::size_t i = 0; i < records.size(); ++i) {
    if (i != 0) out += ",";
    out += records[i];
  }
  out += "]}";
  return out;
}

std::map<std::string, std::pair<std::uintmax_t, long long>> snapshot_tree(const std::string &root) {
  std::map<std::string, std::pair<std::uintmax_t, long long>> entries;
  std::error_code ec;
  for (fs::recursive_directory_iterator it(root, fs::directory_options::none, ec), end;
       !ec && it != end; it.increment(ec)) {
    if (!fs::is_regular_file(it->path(), ec)) continue;
    struct stat st {};
    if (::stat(it->path().c_str(), &st) != 0) continue;
    entries[fs::relative(it->path(), root).generic_string()] = {
        static_cast<std::uintmax_t>(st.st_size),
        static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec};
  }
  return entries;
}

void check_readonly_snapshot_equal(const std::string &root, const std::string &label,
                                   const std::map<std::string, std::pair<std::uintmax_t, long long>> &before) {
  check(snapshot_tree(root) == before,
        label + ": read-only source files (inventory, size, mtime) are unchanged after all runs");
}

struct ManifestView {
  bool parsed = false;
  std::string cache_key, profile, requested_quant, source_sha256;
};

ManifestView read_manifest(const std::string &cache_dir, const std::string &key) {
  ManifestView view;
  std::string error;
  const auto root = ghostane::json::parse(read_file(cache_dir + "/coreml/" + key + "/manifest.json"), &error);
  if (!root.has_value()) return view;
  view.parsed = true;
  view.cache_key = string_field(&*root, "cache_key");
  if (const auto *config = root->find("config")) {
    view.profile = string_field(config, "profile");
    view.requested_quant = string_field(config, "requested_quant");
  }
  if (const auto *source = root->find("source")) view.source_sha256 = string_field(source, "sha256");
  return view;
}

bool check_auto_fallback_cache_hit(const Observation &obs, const std::string &label,
                                   const std::string &expected_key) {
  (void)label;
  const std::string line = cache_log_line(obs.log);
  return log_field(line, "decision") == "hit" && log_field(line, "action") == "load" &&
         log_field(line, "compile_calls") == "0" && hex64_like(log_field(line, "key")) == expected_key;
}

bool all_vectors_equal(const std::vector<std::vector<double>> &baseline, const Observation &obs, double *worst) {
  if (baseline.size() != obs.embeds.size()) return false;
  double local_worst = 0.0;
  for (std::size_t i = 0; i < baseline.size(); ++i) {
    if (baseline[i].size() != obs.embeds[i].values.size()) return false;
    for (std::size_t j = 0; j < baseline[i].size(); ++j) {
      if (!std::isfinite(obs.embeds[i].values[j])) return false;
      local_worst = std::max(local_worst, std::fabs(baseline[i][j] - obs.embeds[i].values[j]));
    }
  }
  if (worst != nullptr) *worst = local_worst;
  return local_worst <= 1e-6;
}

void test_record_file_errors(const std::string &exe, const std::string &official_dir, const std::string &cache_dir,
                             const std::string &temp_root, const std::string &home, const std::string &tmpdir) {
  std::printf("\n[real executable: malformed/missing records files fail startup before listening]\n");
  const std::string base = temp_root + "/bad-records";
  make_dirs(base);
  const std::string malformed = base + "/malformed.json";
  write_file(malformed, "{not json");
  const std::string bad_format = base + "/bad-format.json";
  write_file(bad_format, "{\"format\":\"other\",\"records\":[]}");
  const std::string missing_actual = base + "/missing-actual.json";
  write_file(missing_actual, records_document({
      "{\"backend\":\"gemma-coreml\",\"model\":\"embeddinggemma-2\",\"input_version\":\"" +
          std::string(64, 'a') + "\",\"device\":\"test\"}"}));
  struct BadCase { std::string path; std::string expected; };
  const std::vector<BadCase> cases = {
      {base + "/missing.json", "cannot read quant records file"},
      {malformed, "invalid quant records JSON"},
      {bad_format, "format"},
      {missing_actual, "effective_profile"},
  };
  for (const BadCase &bad : cases) {
    const Capture r = run_capture(exe, {"-m", official_dir, "--cache-dir", cache_dir, "--host", "127.0.0.1",
                                        "--port", "1", "--ane-quant", "auto", "--ane-quant-records", bad.path},
                                  30000, home, tmpdir);
    check(!r.timed_out && WIFEXITED(r.status) && WEXITSTATUS(r.status) == 1 && has(r.output, bad.expected) &&
              !has(r.output, "listening on"),
          "auto with invalid/missing records file fails with exit 1 before listening (" + bad.expected + ")");
  }
}

void run_prebuilt_honest_range(const std::string &exe, const std::string &prebuilt_dir,
                               const std::vector<RefCase> &official_cases, const std::string &cache_dir,
                               const std::string &temp_root, const std::string &home, const std::string &tmpdir,
                               const std::string &auto_fp16_key) {
  std::printf("\n[prebuilt Core ML package: honest fp16-only range and fallback]\n");
  if (prebuilt_dir.empty() || ::access((prebuilt_dir + "/EmbeddingGemma2Text.mlpackage/Manifest.json").c_str(), R_OK) != 0) {
    std::printf("SKIP  prebuilt Core ML package directory not provided: '%s'\n", prebuilt_dir.c_str());
    return;
  }
  const Observation none = observe_service(exe, prebuilt_dir, official_cases, {"--ane-quant", "auto"}, cache_dir,
                                           home, tmpdir, 600000);
  check(none.ready, "prebuilt auto no-records: service ready in " + std::to_string(none.ready_ms) + " ms");
  if (!none.ready) return;
  const SelectionView none_view = props_selection(none.props_body);
  check(none.props_requested_quant == "auto" && none.props_effective_profile == "fp16" &&
            none.props_profile == "fp16" && none.props_source_dtype == "fp16-mlprogram+bf16-embedding-table" &&
            none_view.decision == "fallback-original" && none_view.reason == "no-records-source" &&
            none_view.selected_is_null && has(none.props_index_preimage, "|profile=fp16|") &&
            has(none.props_index_preimage, "|requested_quant=auto") &&
            hex64_like(none.props_index_signature).size() == 64,
        "prebuilt auto no-records: requested_quant=auto, actual fp16 fidelity fallback with its own source/profile metadata and auto signature");
  const std::string line = cache_log_line(none.log);
  const std::string key = hex64_like(log_field(line, "key"));
  check(key.size() == 64 && log_field(line, "profile") == "fp16" && key != auto_fp16_key,
        "prebuilt auto no-records: Core ML cache key " + key + " is profile=fp16 and differs from official-source auto key");
  const ManifestView manifest = read_manifest(cache_dir, key);
  check(manifest.parsed && manifest.requested_quant == "auto" && manifest.profile == "fp16" &&
            manifest.source_sha256 == none_view.input_version,
        "prebuilt auto no-records: manifest records requested_quant=auto, profile=fp16 and prebuilt source fingerprint");
  check_vectors(official_cases, none, "prebuilt-auto-fp16", "official-pytorch-fp32", 0.999, true);
  // A prebuilt package already contains its weights; low-bit profiles are not
  // honest candidates for that source even when records claim they are fast.
  const std::string records_path = temp_root + "/prebuilt-lowbit-records.json";
  const std::string device = "Apple M5 Pro (T53c prebuilt honest-range replay fixture)";
  write_file(records_path, records_document({
      make_record_json("gemma-coreml", "embeddinggemma-2", none_view.input_version, "w8a16", "w8a16", device,
                       "official-pytorch-fp32", 0.999, 1.0, 900.0),
      make_record_json("gemma-coreml", "embeddinggemma-2", none_view.input_version, "w8a8", "w8a8", device,
                       "official-pytorch-fp32", 0.997, 1.1, 850.0),
      make_record_json("gemma-coreml", "embeddinggemma-2", none_view.input_version, "w4a16", "w4a16", device,
                       "same-source-cpu-fp32-dequantized", 0.9999, 1.2, 1000.0),
  }));
  const Observation rejected = observe_service(exe, prebuilt_dir, official_cases,
                                               {"--ane-quant", "auto", "--ane-quant-records", records_path},
                                               cache_dir, home, tmpdir, 600000);
  check(rejected.ready, "prebuilt auto low-bit records: service ready in " + std::to_string(rejected.ready_ms) + " ms");
  if (!rejected.ready) return;
  const SelectionView view = props_selection(rejected.props_body);
  check(rejected.props_requested_quant == "auto" && rejected.props_effective_profile == "fp16" &&
            rejected.props_profile == "fp16" && view.decision == "fallback-original" &&
            view.reason == "no-implemented-profiles" && view.selected_is_null &&
            view.records_total == 3 && view.matching_records == 3 && view.unique_profiles == 3 &&
            view.qualified_count == 0 && view.rejected_count == 3 &&
            rejected_reason_is(view, "w8a16", "profile-not-implemented") &&
            rejected_reason_is(view, "w8a8", "profile-not-implemented") &&
            rejected_reason_is(view, "w4a16", "profile-not-implemented"),
        "prebuilt auto low-bit records: fast w8a16/w8a8/w4a16 records are honestly excluded as profile-not-implemented and auto falls back to fp16");
  check(check_auto_fallback_cache_hit(rejected, "prebuilt-auto-lowbit-rejected", key),
        "prebuilt auto low-bit records: reuses the prebuilt auto fp16 cache entry (hit/load/compile_calls=0)");
  check_vectors(official_cases, rejected, "prebuilt-auto-lowbit-rejected", "official-pytorch-fp32", 0.999, false);
}

void run_t53c_suite(const std::string &exe, const std::string &official_dir, const std::string &official_ref_dir,
                    const std::string &w4_ref_dir, const std::string &prebuilt_dir, const std::string &cache_dir,
                    const std::string &temp_root, const std::string &home, const std::string &tmpdir) {
  std::vector<RefCase> official_cases, w4_cases;
  std::string error;
  check(load_official_reference(official_ref_dir, &official_cases, &error),
        "loaded official PyTorch FP32 reference cases + MRL dims 128/256/512/768: " + error);
  error.clear();
  check(load_w4_reference(w4_ref_dir, &w4_cases, &error),
        "loaded same-source CPU FP32 dequantized W4A16 reference cases + MRL dims: " + error);
  if (official_cases.empty() || w4_cases.empty()) return;
  const std::string records_dir = GHOSTANE_T53C_RECORDS_DIR;
  std::string fixture_error;
  const auto fixture_root = ghostane::json::parse(read_file(records_dir + "/all-four-qualified.json"), &fixture_error);
  const ghostane::json::Value *fixture_records = fixture_root.has_value() ? fixture_root->find("records") : nullptr;
  std::string fixture_version;
  if (fixture_records != nullptr && fixture_records->type == ghostane::json::Value::Type::Array &&
      !fixture_records->array.empty()) {
    fixture_version = string_field(&fixture_records->array[0], "input_version");
  }
  check(hex64_like(fixture_version).size() == 64, "replay fixtures name the raw official source input_version " + fixture_version);
  const auto source_before = snapshot_tree(official_dir);

  std::printf("\n[1. auto with no records -> fidelity fp16 baseline on raw official safetensors]\n");
  const Observation auto_fp16 = observe_service(exe, official_dir, official_cases, {"--ane-quant", "auto"},
                                                cache_dir, home, tmpdir, 600000);
  check(auto_fp16.ready, "auto-no-records: service ready in " + std::to_string(auto_fp16.ready_ms) + " ms");
  if (!auto_fp16.ready) {
    std::fprintf(stderr, "auto-no-records failed to start; log tail:\n%s\n", auto_fp16.log.substr(auto_fp16.log.size() > 3000 ? auto_fp16.log.size() - 3000 : 0).c_str());
    return;
  }
  const SelectionView none_view = props_selection(auto_fp16.props_body);
  check(auto_fp16.props_requested_quant == "auto" && auto_fp16.props_effective_profile == "fp16" &&
            auto_fp16.props_profile == "fp16" && auto_fp16.props_source_dtype == "bf16-safetensors" &&
            auto_fp16.props_weight_precision == "fp16" && auto_fp16.props_activation_precision == "fp16" &&
            auto_fp16.props_weight_quantization == "none" &&
            auto_fp16.props_weight_conversion == "bf16-safetensors-to-coreml-fp16-no-lower-bit-requant",
        "auto-no-records: /props reports requested_quant=auto, actual fp16 fidelity policy, source_dtype=bf16-safetensors");
  const auto models_root = ghostane::json::parse(auto_fp16.models_body, &error);
  const ghostane::json::Value *model_entry = nullptr;
  if (models_root.has_value()) {
    const auto *data = models_root->find("data");
    if (data != nullptr && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1) {
      model_entry = &data->array[0];
    }
  }
  check(auto_fp16.models_status == 200 && model_entry != nullptr &&
            string_is(model_entry->find("requested_quant"), "auto") &&
            string_is(model_entry->find("effective_profile"), "fp16") &&
            string_is(model_entry->find("profile"), "fp16"),
        "auto-no-records: /v1/models reports requested_quant=auto, effective_profile=fp16 and profile=fp16");
  check(none_view.present && !none_view.invalid && none_view.decision == "fallback-original" &&
            none_view.reason == "no-records-source" && none_view.selected_is_null &&
            none_view.records_source_is_null && !none_view.records_provided && none_view.records_total == 0 &&
            none_view.matching_records == 0 && none_view.unique_profiles == 0 && none_view.qualified_count == 0 &&
            none_view.rejected_count == 0 && none_view.input_version == fixture_version &&
            has(none_view.detail, "original"),
        "auto-no-records: quant_selection fallback-original/no-records-source with zero counts and input_version " +
            none_view.input_version);
  check(has(auto_fp16.log, "requested_quant=auto") && has(auto_fp16.log, "effective_profile=fp16") &&
            has(auto_fp16.log, "decision=fallback-original") && has(auto_fp16.log, "reason=no-records-source") &&
            has(auto_fp16.log, "device=Apple M5 Pro"),
        "auto-no-records: startup log reports requested_quant=auto, effective fp16, fallback reason and device");
  check_common_auto_embedding_reporting(auto_fp16, "auto-no-records");
  const std::string auto_fp16_line = cache_log_line(auto_fp16.log);
  const std::string auto_fp16_key = hex64_like(log_field(auto_fp16_line, "key"));
  check(auto_fp16_key.size() == 64 && log_field(auto_fp16_line, "profile") == "fp16",
        "auto-no-records: cache line key=" + auto_fp16_key + " decision=" + log_field(auto_fp16_line, "decision") +
            " compile_calls=" + log_field(auto_fp16_line, "compile_calls"));
  const ManifestView auto_fp16_manifest = read_manifest(cache_dir, auto_fp16_key);
  check(auto_fp16_manifest.parsed && auto_fp16_manifest.cache_key == auto_fp16_key &&
            auto_fp16_manifest.requested_quant == "auto" && auto_fp16_manifest.profile == "fp16" &&
            auto_fp16_manifest.source_sha256 == fixture_version,
        "auto-no-records: manifest records cache_key, requested_quant=auto, profile=fp16 and source.sha256==input_version");
  check_vectors(official_cases, auto_fp16, "auto-no-records", "official-pytorch-fp32", 0.999, true);
  std::vector<std::vector<double>> baseline_vectors;
  for (const EmbedResult &e : auto_fp16.embeds) baseline_vectors.push_back(e.values);

  std::printf("\n[2. explicit original baseline: no-data fidelity, cache and signature isolation]\n");
  const Observation original = observe_service(exe, official_dir, official_cases, {"--ane-quant", "original"},
                                               cache_dir, home, tmpdir, 600000);
  check(original.ready, "explicit-original: service ready in " + std::to_string(original.ready_ms) + " ms");
  if (original.ready) {
    const auto original_props = ghostane::json::parse(original.props_body, &error);
    check(original.props_requested_quant == "original" && original.props_effective_profile == "fp16" &&
              original.props_profile == "fp16" && original_props.has_value() &&
              original_props->find("quant_selection") == nullptr,
          "explicit-original: requested_quant=original, actual fp16 and no auto quant_selection object");
    check(original.props_index_preimage == auto_fp16.props_index_preimage.substr(
                                                  0, auto_fp16.props_index_preimage.size() -
                                                         std::string("|requested_quant=auto").size()) &&
              has(auto_fp16.props_index_preimage, "|profile=fp16|compute_units=cpuAndNeuralEngine|requested_quant=auto") &&
              original.props_index_signature != auto_fp16.props_index_signature,
          "explicit-original: auto fp16 signature preimage equals original preimage + |requested_quant=auto and signatures differ");
    bool dims_differ = original.props_signatures.size() == auto_fp16.props_signatures.size() &&
                       original.props_signatures.size() >= 4;
    for (const auto &entry : original.props_signatures) {
      const auto it = auto_fp16.props_signatures.find(entry.first);
      if (it == auto_fp16.props_signatures.end() || it->second == entry.second) dims_differ = false;
    }
    check(dims_differ, "explicit-original: every MRL dimension IndexSignature differs from auto fallback");
    const std::string original_line = cache_log_line(original.log);
    const std::string original_key = hex64_like(log_field(original_line, "key"));
    check(original_key.size() == 64 && original_key != auto_fp16_key && log_field(original_line, "profile") == "fp16",
          "explicit-original: cache key " + original_key + " is isolated from auto fp16 key " + auto_fp16_key);
    const ManifestView original_manifest = read_manifest(cache_dir, original_key);
    check(original_manifest.parsed && original_manifest.requested_quant == "original" &&
              original_manifest.profile == "fp16" && original_manifest.source_sha256 == fixture_version,
          "explicit-original: manifest records requested_quant=original, profile=fp16 and source.sha256");
    double worst = -1.0;
    check(all_vectors_equal(baseline_vectors, original, &worst),
          "explicit-original: all 768-d vectors equal auto no-records fallback (worst max_abs_diff=" +
              std::to_string(worst) + ")");
    check_vectors(official_cases, original, "explicit-original", "official-pytorch-fp32", 0.999, false);
  }
  check(auto_fp16.exit_code == 0 && original.exit_code == 0, "auto-no-records and explicit-original shut down cleanly (exit 0)");

  auto observe_auto_with = [&](const std::string &records_path) {
    return observe_service(exe, official_dir, official_cases,
                           {"--ane-quant", "auto", "--ane-quant-records", records_path}, cache_dir, home, tmpdir,
                           600000);
  };
  auto check_fallback = [&](const Observation &obs, const std::string &label, const std::string &reason) {
    check(obs.ready, label + ": service ready in " + std::to_string(obs.ready_ms) + " ms");
    if (!obs.ready) return SelectionView{};
    const SelectionView view = props_selection(obs.props_body);
    check(obs.props_requested_quant == "auto" && obs.props_effective_profile == "fp16" &&
              obs.props_profile == "fp16" && view.present && !view.invalid &&
              view.decision == "fallback-original" && view.reason == reason && view.selected_is_null &&
              view.selected_profile.empty(),
          label + ": falls back to fidelity fp16 with decision=fallback-original reason=" + reason);
    check_common_auto_embedding_reporting(obs, label);
    check(check_auto_fallback_cache_hit(obs, label, auto_fp16_key),
          label + ": reuses the auto fp16 fidelity cache entry (hit/load/compile_calls=0, key=" + auto_fp16_key + ")");
    double worst = -1.0;
    check(all_vectors_equal(baseline_vectors, obs, &worst),
          label + ": all vectors equal the auto fp16 baseline (worst max_abs_diff=" + std::to_string(worst) + ")");
    return view;
  };

  std::printf("\n[3. fallback: accuracy/gate rejection, damaged records, wrong device/source]\n");
  {
    const std::string path = records_dir + "/reject-accuracy-and-gates.json";
    const Observation obs = observe_auto_with(path);
    const SelectionView view = check_fallback(obs, "auto-reject-accuracy-gates", "no-qualified-profiles");
    if (obs.ready) {
      check(view.records_source == path && view.records_provided && view.records_total == 4 &&
                view.matching_records == 4 && view.unique_profiles == 4 && view.qualified_count == 0 &&
                view.rejected_count == 4 &&
                rejected_reason_is(view, "fp16", "accuracy-below-threshold") &&
                rejected_reason_is(view, "w8a16", "accuracy-below-threshold") &&
                rejected_reason_is(view, "w8a8", "accuracy-gates-failed") &&
                rejected_reason_is(view, "w4a16", "accuracy-below-threshold"),
            "auto-reject-accuracy-gates: rejects threshold failures and false precision gates, preserving rejected reasons");
      check(has(obs.log, "reason=no-qualified-profiles") && has(obs.log, "fp16:accuracy-below-threshold") &&
                has(obs.log, "w8a8:accuracy-gates-failed") && has(obs.log, "selected_profile=none"),
            "auto-reject-accuracy-gates: startup log names fallback reason and rejected actual profiles");
    }
  }
  {
    const std::string path = records_dir + "/damaged-records.json";
    const Observation obs = observe_auto_with(path);
    const SelectionView view = check_fallback(obs, "auto-damaged-records", "no-qualified-profiles");
    if (obs.ready) {
      check(view.records_total == 3 && view.matching_records == 3 && view.unique_profiles == 3 &&
                view.qualified_count == 0 && view.rejected_count == 3 &&
                rejected_reason_is(view, "fp16", "missing-accuracy") &&
                rejected_reason_is(view, "w8a16", "missing-performance") &&
                rejected_reason_is(view, "w8a8", "invalid-performance"),
            "auto-damaged-records: records missing accuracy/performance or with zero latency are rejected, never guessed");
    }
  }
  {
    const std::string path = records_dir + "/wrong-device.json";
    const Observation obs = observe_auto_with(path);
    const SelectionView view = check_fallback(obs, "auto-wrong-device", "no-matching-records");
    if (obs.ready) {
      check(view.records_total == 1 && view.matching_records == 0 && view.unique_profiles == 0 &&
                view.rejected_count == 0 && has(view.device, "Apple M5 Pro") && has(view.detail, "Apple M5 Pro"),
            "auto-wrong-device: Apple M4 Max record filtered by device match; reports current device and no matching record");
    }
  }
  {
    const std::string path = records_dir + "/wrong-source.json";
    const Observation obs = observe_auto_with(path);
    const SelectionView view = check_fallback(obs, "auto-wrong-source", "no-matching-records");
    if (obs.ready) {
      check(view.records_total == 1 && view.matching_records == 0 && view.unique_profiles == 0 &&
                view.rejected_count == 0 && view.input_version == fixture_version,
            "auto-wrong-source: other input_version record filtered by read-only source fingerprint");
    }
  }
  test_record_file_errors(exe, official_dir, cache_dir, temp_root, home, tmpdir);

  std::printf("\n[4. auto selects measured fastest qualified profile: w4a16]\n");
  const std::string all_four_path = records_dir + "/all-four-qualified.json";
  const Observation auto_w4_cold = observe_auto_with(all_four_path);
  check(auto_w4_cold.ready, "auto-w4a16: service ready in " + std::to_string(auto_w4_cold.ready_ms) + " ms");
  std::string auto_w4_key, auto_w4_signature, auto_w4_preimage;
  std::vector<std::vector<double>> auto_w4_vectors;
  if (auto_w4_cold.ready) {
    const SelectionView view = props_selection(auto_w4_cold.props_body);
    check(auto_w4_cold.props_requested_quant == "auto" && auto_w4_cold.props_effective_profile == "w4a16" &&
              auto_w4_cold.props_profile == "w4a16" && auto_w4_cold.props_source_dtype == "bf16-safetensors" &&
              auto_w4_cold.props_weight_precision == "int4-per-output-channel-symmetric" &&
              auto_w4_cold.props_activation_precision == "fp16" &&
              auto_w4_cold.props_weight_quantization ==
                  "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel" &&
              has(auto_w4_cold.props_weight_conversion, "w4a16") &&
              auto_w4_cold.props_modalities.size() == 1 && auto_w4_cold.props_modalities[0] == "text",
          "auto-w4a16: /props reports requested_quant=auto, actual w4a16 int4-weight/fp16-activation policy and text-only scope");
    check(view.present && !view.invalid && view.decision == "selected" &&
              view.reason == "fastest-qualified-profile" && !view.selected_is_null &&
              view.selected_profile == "w4a16" && view.records_source == all_four_path && view.records_provided &&
              view.records_total == 4 && view.matching_records == 4 && view.unique_profiles == 4 &&
              view.qualified_count == 4 && view.rejected_count == 0 &&
              view.qualified_profiles == std::vector<std::string>{"w4a16", "w8a16", "fp16", "w8a8"} &&
              view.first_record_count == 1 && std::fabs(view.first_p50_latency_ms - 3.912) < 1e-9 &&
              std::fabs(view.first_throughput - 293.390) < 1e-9,
          "auto-w4a16: quant_selection selected w4a16 as fastest measured qualified profile (293.39 vectors/s) among four");
    check(has(auto_w4_cold.log, "requested_quant=auto") && has(auto_w4_cold.log, "effective_profile=w4a16") &&
              has(auto_w4_cold.log, "decision=selected") && has(auto_w4_cold.log, "reason=fastest-qualified-profile") &&
              has(auto_w4_cold.log, "selected_profile=w4a16") &&
              has(auto_w4_cold.log, "gemma w4a16 quantization profile=w4a16"),
          "auto-w4a16: startup logs real W4A16 conversion profile and auto selected decision");
    check_common_auto_embedding_reporting(auto_w4_cold, "auto-w4a16");
    const std::string line = cache_log_line(auto_w4_cold.log);
    auto_w4_key = hex64_like(log_field(line, "key"));
    auto_w4_signature = auto_w4_cold.props_index_signature;
    auto_w4_preimage = auto_w4_cold.props_index_preimage;
    check(auto_w4_key.size() == 64 && auto_w4_key != auto_fp16_key && log_field(line, "profile") == "w4a16",
          "auto-w4a16: cache key " + auto_w4_key + " profile=w4a16 isolated from auto fp16 key " + auto_fp16_key +
              " (decision=" + log_field(line, "decision") + " compile_calls=" + log_field(line, "compile_calls") + ")");
    const ManifestView manifest = read_manifest(cache_dir, auto_w4_key);
    check(manifest.parsed && manifest.requested_quant == "auto" && manifest.profile == "w4a16" &&
              manifest.source_sha256 == fixture_version,
          "auto-w4a16: manifest records requested_quant=auto, profile=w4a16 and source.sha256==input_version");
    check(has(auto_w4_preimage, "|profile=w4a16|compute_units=cpuAndNeuralEngine|requested_quant=auto") &&
              auto_w4_signature != auto_fp16.props_index_signature &&
              auto_w4_signature != original.props_index_signature,
          "auto-w4a16: IndexSignature preimage names profile=w4a16 + requested_quant=auto and differs from auto fp16/original");
    bool dims_differ = auto_w4_cold.props_signatures.size() == auto_fp16.props_signatures.size() &&
                       auto_w4_cold.props_signatures.size() >= 4;
    for (const auto &entry : auto_fp16.props_signatures) {
      const auto it = auto_w4_cold.props_signatures.find(entry.first);
      if (it == auto_w4_cold.props_signatures.end() || it->second == entry.second) dims_differ = false;
    }
    check(dims_differ, "auto-w4a16: every MRL dimension IndexSignature differs from auto fp16");
    check_vectors(w4_cases, auto_w4_cold, "auto-w4a16", "same-source-cpu-fp32-dequantized", 0.995, true);
    for (const EmbedResult &e : auto_w4_cold.embeds) auto_w4_vectors.push_back(e.values);
    const Observation warm = observe_auto_with(all_four_path);
    check(warm.ready, "auto-w4a16 warm rerun: service ready in " + std::to_string(warm.ready_ms) + " ms");
    if (warm.ready) {
      check(check_auto_fallback_cache_hit(warm, "auto-w4a16-warm", auto_w4_key),
            "auto-w4a16 warm rerun: cache hit/load/compile_calls=0 on key " + auto_w4_key);
      check(warm.props_effective_profile == "w4a16" && warm.props_index_signature == auto_w4_signature &&
                selection_same(view, props_selection(warm.props_body)),
            "auto-w4a16 warm rerun: same actual profile, IndexSignature and quant_selection");
      double worst = -1.0;
      check(all_vectors_equal(auto_w4_vectors, warm, &worst),
            "auto-w4a16 warm rerun: vectors match cold run (worst max_abs_diff=" + std::to_string(worst) + ")");
      check(warm.exit_code == 0, "auto-w4a16 warm rerun: SIGTERM shut down cleanly (exit 0)");
    }
    check(auto_w4_cold.exit_code == 0, "auto-w4a16 cold run: SIGTERM shut down cleanly (exit 0)");
  }

  std::printf("\n[5. auto selects measured w8a16 when fastest qualified: wrong-reference w4 rejected]\n");
  const std::string w8a16_records = records_dir + "/select-w8a16.json";
  const Observation auto_w8a16 = observe_auto_with(w8a16_records);
  check(auto_w8a16.ready, "auto-w8a16: service ready in " + std::to_string(auto_w8a16.ready_ms) + " ms");
  std::string auto_w8a16_key, auto_w8a16_signature, auto_w8a16_preimage;
  std::vector<std::vector<double>> auto_w8a16_vectors;
  if (auto_w8a16.ready) {
    const SelectionView view = props_selection(auto_w8a16.props_body);
    check(auto_w8a16.props_requested_quant == "auto" && auto_w8a16.props_effective_profile == "w8a16" &&
              auto_w8a16.props_profile == "w8a16" && auto_w8a16.props_source_dtype == "bf16-safetensors" &&
              auto_w8a16.props_weight_precision == "int8-per-output-channel-affine" &&
              auto_w8a16.props_activation_precision == "fp16" &&
              auto_w8a16.props_weight_quantization ==
                  "constexpr_affine_dequantize-int8-symmetric-per-output-channel" &&
              has(auto_w8a16.props_weight_conversion, "w8a16") &&
              auto_w8a16.props_modalities.size() == 1 && auto_w8a16.props_modalities[0] == "text",
          "auto-w8a16: /props reports requested_quant=auto, actual w8a16 int8-weight/fp16-activation policy and text-only scope");
    check(view.present && !view.invalid && view.decision == "selected" &&
              view.reason == "fastest-qualified-profile" && view.selected_profile == "w8a16" &&
              view.records_source == w8a16_records && view.records_total == 4 && view.matching_records == 4 &&
              view.unique_profiles == 4 && view.qualified_count == 3 && view.rejected_count == 1 &&
              view.qualified_profiles == std::vector<std::string>{"w8a16", "fp16", "w8a8"} &&
              rejected_reason_is(view, "w4a16", "invalid-accuracy-reference") &&
              std::fabs(view.first_throughput - 274.077) < 1e-9 &&
              std::fabs(view.first_p50_latency_ms - 3.986) < 1e-9,
          "auto-w8a16: w4a16 wrong-reference record rejected; measured w8a16 fastest qualified and selected");
    check(has(auto_w8a16.log, "requested_quant=auto") && has(auto_w8a16.log, "effective_profile=w8a16") &&
              has(auto_w8a16.log, "decision=selected") && has(auto_w8a16.log, "selected_profile=w8a16") &&
              has(auto_w8a16.log, "w4a16:invalid-accuracy-reference") &&
              has(auto_w8a16.log, "weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel"),
          "auto-w8a16: startup log reports real W8A16 policy, selected w8a16 and rejected w4a16 reference");
    check_common_auto_embedding_reporting(auto_w8a16, "auto-w8a16");
    const std::string line = cache_log_line(auto_w8a16.log);
    auto_w8a16_key = hex64_like(log_field(line, "key"));
    auto_w8a16_signature = auto_w8a16.props_index_signature;
    auto_w8a16_preimage = auto_w8a16.props_index_preimage;
    check(auto_w8a16_key.size() == 64 && auto_w8a16_key != auto_fp16_key && auto_w8a16_key != auto_w4_key &&
              log_field(line, "profile") == "w8a16",
          "auto-w8a16: cache key " + auto_w8a16_key + " profile=w8a16 isolated from auto fp16/w4a16 keys");
    const ManifestView manifest = read_manifest(cache_dir, auto_w8a16_key);
    check(manifest.parsed && manifest.requested_quant == "auto" && manifest.profile == "w8a16" &&
              manifest.source_sha256 == fixture_version,
          "auto-w8a16: manifest records requested_quant=auto, profile=w8a16 and source.sha256==input_version");
    check(has(auto_w8a16_preimage, "|profile=w8a16|compute_units=cpuAndNeuralEngine|requested_quant=auto") &&
              auto_w8a16_signature != auto_fp16.props_index_signature &&
              auto_w8a16_signature != auto_w4_signature,
          "auto-w8a16: IndexSignature preimage names profile=w8a16 + requested_quant=auto and differs from auto fp16/w4a16");
    bool dims_differ = auto_w8a16.props_signatures.size() == auto_fp16.props_signatures.size() &&
                       auto_w8a16.props_signatures.size() >= 4;
    for (const auto &entry : auto_fp16.props_signatures) {
      const auto it = auto_w8a16.props_signatures.find(entry.first);
      if (it == auto_w8a16.props_signatures.end() || it->second == entry.second) dims_differ = false;
    }
    check(dims_differ, "auto-w8a16: every MRL dimension IndexSignature differs from auto fp16");
    check_vectors(official_cases, auto_w8a16, "auto-w8a16", "official-pytorch-fp32", 0.995, true);
    for (const EmbedResult &e : auto_w8a16.embeds) auto_w8a16_vectors.push_back(e.values);
    check(auto_w8a16.exit_code == 0, "auto-w8a16: SIGTERM shut down cleanly (exit 0)");
  }

  std::printf("\n[6. auto selects actual w8a8 with calibrated activation quantization]\n");
  const std::string w8a8_records = records_dir + "/select-w8a8.json";
  const Observation auto_w8a8 = observe_auto_with(w8a8_records);
  check(auto_w8a8.ready, "auto-w8a8: service ready in " + std::to_string(auto_w8a8.ready_ms) + " ms");
  std::string auto_w8a8_key, auto_w8a8_signature, auto_w8a8_preimage;
  if (auto_w8a8.ready) {
    const SelectionView view = props_selection(auto_w8a8.props_body);
    check(auto_w8a8.props_requested_quant == "auto" && auto_w8a8.props_effective_profile == "w8a8" &&
              auto_w8a8.props_profile == "w8a8" && auto_w8a8.props_source_dtype == "bf16-safetensors" &&
              auto_w8a8.props_weight_precision == "int8-per-output-channel-affine" &&
              auto_w8a8.props_activation_precision == "int8-per-input-channel-affine" &&
              auto_w8a8.props_weight_quantization ==
                  "constexpr_affine_dequantize-int8-symmetric-per-output-channel" &&
              auto_w8a8.props_activation_quantization ==
                  "quantize-dequantize-int8-symmetric-per-input-channel" &&
              !auto_w8a8.props_activation_scale_decomposition.empty() &&
              has(auto_w8a8.props_weight_conversion, "w8a8") &&
              auto_w8a8.props_modalities.size() == 1 && auto_w8a8.props_modalities[0] == "text",
          "auto-w8a8: /props reports requested_quant=auto, actual w8a8 weight+activation int8 policy, calibration decomposition and text-only scope");
    check(view.present && !view.invalid && view.decision == "selected" &&
              view.reason == "fastest-qualified-profile" && view.selected_profile == "w8a8" &&
              view.records_source == w8a8_records && view.records_total == 1 && view.matching_records == 1 &&
              view.unique_profiles == 1 && view.qualified_count == 1 && view.rejected_count == 0 &&
              view.qualified_profiles == std::vector<std::string>{"w8a8"},
          "auto-w8a8: sole measured qualified w8a8 record selects actual w8a8");
    check_common_auto_embedding_reporting(auto_w8a8, "auto-w8a8");
    const std::string line = cache_log_line(auto_w8a8.log);
    auto_w8a8_key = hex64_like(log_field(line, "key"));
    auto_w8a8_signature = auto_w8a8.props_index_signature;
    auto_w8a8_preimage = auto_w8a8.props_index_preimage;
    check(auto_w8a8_key.size() == 64 && auto_w8a8_key != auto_fp16_key && auto_w8a8_key != auto_w4_key &&
              auto_w8a8_key != auto_w8a16_key && log_field(line, "profile") == "w8a8",
          "auto-w8a8: cache key " + auto_w8a8_key + " profile=w8a8 isolated from auto fp16/w4a16/w8a16 keys");
    const ManifestView manifest = read_manifest(cache_dir, auto_w8a8_key);
    check(manifest.parsed && manifest.requested_quant == "auto" && manifest.profile == "w8a8" &&
              manifest.source_sha256 == fixture_version,
          "auto-w8a8: manifest records requested_quant=auto, profile=w8a8 and source.sha256==input_version");
    check(has(auto_w8a8_preimage, "|profile=w8a8|compute_units=cpuAndNeuralEngine|requested_quant=auto") &&
              auto_w8a8_signature != auto_fp16.props_index_signature &&
              auto_w8a8_signature != auto_w4_signature &&
              auto_w8a8_signature != auto_w8a16_signature,
          "auto-w8a8: IndexSignature preimage names profile=w8a8 + requested_quant=auto and differs from auto fp16/w4a16/w8a16");
    check_vectors(official_cases, auto_w8a8, "auto-w8a8", "official-pytorch-fp32", 0.995, true);
    check(auto_w8a8.exit_code == 0, "auto-w8a8: SIGTERM shut down cleanly (exit 0)");
  }

  std::printf("\n[7. explicit w8a16 with faster records: explicit selection priority and cache/signature isolation]\n");
  const Observation explicit_w8 = observe_service(exe, official_dir, official_cases,
                                                  {"--ane-quant", "w8a16", "--ane-quant-records", all_four_path},
                                                  cache_dir, home, tmpdir, 600000);
  check(explicit_w8.ready, "explicit-w8a16: service ready in " + std::to_string(explicit_w8.ready_ms) + " ms");
  if (explicit_w8.ready) {
    const auto explicit_props = ghostane::json::parse(explicit_w8.props_body, &error);
    check(explicit_w8.props_requested_quant == "w8a16" && explicit_w8.props_effective_profile == "w8a16" &&
              explicit_w8.props_profile == "w8a16" &&
              explicit_w8.props_weight_precision == "int8-per-output-channel-affine" &&
              explicit_w8.props_activation_precision == "fp16" &&
              explicit_w8.props_weight_quantization ==
                  "constexpr_affine_dequantize-int8-symmetric-per-output-channel" &&
              explicit_props.has_value() && explicit_props->find("quant_selection") == nullptr,
          "explicit-w8a16: requested_quant=w8a16 and actual w8a16 win over faster records; no auto quant_selection object");
    bool embeds_ok = !explicit_w8.embeds.empty();
    for (const EmbedResult &e : explicit_w8.embeds) {
      if (e.status != 200 || e.requested_quant != "w8a16" || e.effective_profile != "w8a16" ||
          e.profile != "w8a16" || e.index_signature != explicit_w8.props_index_signature ||
          e.has_quant_selection) embeds_ok = false;
    }
    check(embeds_ok, "explicit-w8a16: /v1/embeddings report explicit w8a16 and no quant_selection");
    const std::string line = cache_log_line(explicit_w8.log);
    const std::string explicit_key = hex64_like(log_field(line, "key"));
    check(explicit_key.size() == 64 && explicit_key != auto_w8a16_key && explicit_key != auto_fp16_key &&
              log_field(line, "profile") == "w8a16",
          "explicit-w8a16: cache key " + explicit_key + " isolated from auto w8a16 key " + auto_w8a16_key);
    const ManifestView manifest = read_manifest(cache_dir, explicit_key);
    check(manifest.parsed && manifest.requested_quant == "w8a16" && manifest.profile == "w8a16" &&
              manifest.source_sha256 == fixture_version,
          "explicit-w8a16: manifest records requested_quant=w8a16, profile=w8a16 and source.sha256");
    check(has(explicit_w8.props_index_preimage, "|profile=w8a16|compute_units=cpuAndNeuralEngine|requested_quant=w8a16") &&
              explicit_w8.props_index_signature != auto_w8a16_signature &&
              explicit_w8.props_index_signature != auto_fp16.props_index_signature,
          "explicit-w8a16: IndexSignature differs from auto w8a16/fp16 and records requested_quant=w8a16");
    check_vectors(official_cases, explicit_w8, "explicit-w8a16", "official-pytorch-fp32", 0.995, false);
    if (!auto_w8a16_vectors.empty()) {
      std::vector<std::vector<double>> explicit_vectors;
      for (const EmbedResult &e : explicit_w8.embeds) explicit_vectors.push_back(e.values);
      double worst = -1.0;
      bool same = explicit_vectors.size() == auto_w8a16_vectors.size();
      if (same) {
        worst = 0.0;
        for (std::size_t i = 0; i < explicit_vectors.size(); ++i) {
          for (std::size_t j = 0; j < explicit_vectors[i].size(); ++j) {
            worst = std::max(worst, std::fabs(explicit_vectors[i][j] - auto_w8a16_vectors[i][j]));
          }
        }
        same = worst <= 1e-6;
      }
      check(same, "explicit-w8a16: vectors equal auto-selected w8a16 (same actual arithmetic; worst diff " +
                      std::to_string(worst) + ")");
    }
    check(explicit_w8.exit_code == 0, "explicit-w8a16: SIGTERM shut down cleanly (exit 0)");
  }

  check_readonly_snapshot_equal(official_dir, "official-safetensors", source_before);
  run_prebuilt_honest_range(exe, prebuilt_dir, official_cases, cache_dir, temp_root, home, tmpdir, auto_fp16_key);
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 6 || argc > 7) {
    std::fprintf(stderr,
                 "usage: ane_quant_coreml_auto_blackbox_tests <ghost-ane-embed> <official-safetensors-dir> "
                 "<official-reference-dir> <w4-dequant-reference-dir> <prebuilt-coreml-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string official_dir = argv[2];
  const std::string official_ref = argv[3];
  const std::string w4_ref = argv[4];
  const std::string prebuilt_dir = argv[5];
  if (::access(exe.c_str(), X_OK) != 0) { std::fprintf(stderr, "not executable: %s\n", exe.c_str()); return 2; }
  const bool official_available =
      ::access((official_dir + "/model.safetensors").c_str(), R_OK) == 0 &&
      ::access((official_dir + "/config.json").c_str(), R_OK) == 0 &&
      ::access((official_dir + "/tokenizer.json").c_str(), R_OK) == 0;
  if (!official_available) {
    std::printf("SKIP  official EmbeddingGemma 2 safetensors directory not provided or incomplete: '%s'\n",
                official_dir.c_str());
    return 77;
  }
  const std::string temp_root = make_temp_dir("ghostane-t53c-blackbox");
  std::string home = temp_root + "/home";
  std::string tmpdir = temp_root + "/tmp";
  if (const char *env = std::getenv("HOME"); env != nullptr && env[0] != '\0') home = env;
  if (const char *env = std::getenv("TMPDIR"); env != nullptr && env[0] != '\0') tmpdir = env;
  make_dirs(home + "/Library/Caches");
  make_dirs(tmpdir);
  std::string cache_dir;
  if (argc == 7 && argv[6] != nullptr && argv[6][0] != '\0') cache_dir = argv[6];
  else if (const char *env = std::getenv("GHOSTANE_T53C_TEST_CACHE_DIR"); env != nullptr && env[0] != '\0') cache_dir = env;
  else cache_dir = temp_root + "/coreml-cache";
  make_dirs(cache_dir);
  std::printf("T53c blackbox: exe=%s official=%s w4_ref=%s prebuilt=%s cache=%s home=%s tmp=%s\n",
              exe.c_str(), official_dir.c_str(), w4_ref.c_str(), prebuilt_dir.c_str(), cache_dir.c_str(),
              home.c_str(), tmpdir.c_str());
  run_t53c_suite(exe, official_dir, official_ref, w4_ref, prebuilt_dir, cache_dir, temp_root, home, tmpdir);
  remove_tree(temp_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
