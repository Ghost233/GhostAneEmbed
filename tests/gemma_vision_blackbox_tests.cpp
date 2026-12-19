// Black-box acceptance tests for T34 EmbeddingGemma 2 image and image+text
// embeddings. Drives the real service process over public CLI/HTTP and compares
// against the pinned official google/embeddinggemma-2 FP32 multimodal reference.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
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

#include "coreml_cache.h"
#include "json.h"
#include "json_dom.h"

extern char **environ;
namespace fs = std::filesystem;
using namespace ghostane;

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

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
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

std::string make_temp_path() {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t34-XXXXXX";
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

void make_dirs(const std::string &path) {
  std::string current;
  for (const char c : path) {
    current.push_back(c);
    if (c == '/' && current.size() > 1) ::mkdir(current.c_str(), 0700);
  }
  ::mkdir(current.c_str(), 0700);
}

std::string base64_encode(const std::string &bytes) {
  static const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  std::size_t i = 0;
  while (i + 2 < bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) |
                       (static_cast<unsigned char>(bytes[i + 1]) << 8) |
                       static_cast<unsigned char>(bytes[i + 2]);
    out.push_back(alphabet[(v >> 18) & 63]);
    out.push_back(alphabet[(v >> 12) & 63]);
    out.push_back(alphabet[(v >> 6) & 63]);
    out.push_back(alphabet[v & 63]);
    i += 3;
  }
  if (i + 1 == bytes.size()) {
    const unsigned v = static_cast<unsigned char>(bytes[i]) << 16;
    out.push_back(alphabet[(v >> 18) & 63]);
    out.push_back(alphabet[(v >> 12) & 63]);
    out += "==";
  } else if (i + 2 == bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) |
                       (static_cast<unsigned char>(bytes[i + 1]) << 8);
    out.push_back(alphabet[(v >> 18) & 63]);
    out.push_back(alphabet[(v >> 12) & 63]);
    out.push_back(alphabet[(v >> 6) & 63]);
    out.push_back('=');
  }
  return out;
}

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

struct Child {
  pid_t pid = -1;
  std::string output_path;
};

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
  for (std::string &v : storage) argv.push_back(v.data());
  argv.push_back(nullptr);
  std::vector<std::string> env_storage = env;
  std::vector<char *> envp;
  for (std::string &v : env_storage) envp.push_back(v.data());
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

std::uint16_t reserve_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) std::exit(2);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) std::exit(2);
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
                        const std::string &body, int timeout_s = 30) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{timeout_s, 0};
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

struct Service {
  Child child;
  std::uint16_t port = 0;
  std::string model_dir;
  std::string cache_dir;
  std::string home_dir;
  std::string tmp_dir;
};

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
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir));
  return service;
}

bool wait_ready(Service &service, int timeout_ms, bool *saw_loading_503) {
  if (saw_loading_503) *saw_loading_503 = false;
  int waited = 0;
  bool connected = false;
  while (!connected && waited < timeout_ms) {
    if (try_connect(service.port, 100)) {
      connected = true;
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(10 * 1000);
    waited += 10;
  }
  if (!connected) return false;
  while (waited < timeout_ms) {
    const HttpResult health = http_request(service.port, "GET", "/health", "", 3);
    if (health.status == 200 && has(health.body, "ok")) return true;
    if (health.status == 503 && has(health.body, "loading") && saw_loading_503) *saw_loading_503 = true;
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(20 * 1000);
    waited += 20;
  }
  return false;
}

std::vector<double> numbers(const ghostane::json::Value &value, bool *ok) {
  std::vector<double> out;
  *ok = value.type == ghostane::json::Value::Type::Array;
  if (!*ok) return out;
  for (const auto &item : value.array) {
    if (item.type != ghostane::json::Value::Type::Number || !std::isfinite(item.number)) {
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

struct VisionCase {
  std::string id;
  std::string image_file;
  bool has_text = false;
  std::string text;
  int64_t token_count = 0;
  int64_t soft_tokens = 0;
  std::map<int64_t, std::vector<double>> mrl;
};

struct VisionReference {
  std::string model_id;
  std::string revision;
  double cosine_min = 0.999;
  int64_t default_budget = 280;
  std::vector<VisionCase> cases;
};

bool load_reference(const std::string &reference_dir, VisionReference *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/vision_cases.json"), &error);
  if (!root.has_value() || !root->find("model") || !root->find("reference") || !root->find("cases")) {
    std::printf("FAIL vision_cases.json does not parse: %s\n", error.c_str());
    return false;
  }
  out->model_id = root->find("model")->find("id") ? root->find("model")->find("id")->string : "";
  out->revision = root->find("model")->find("revision") ? root->find("model")->find("revision")->string : "";
  const auto *ref = root->find("reference");
  if (const auto *th = ref->find("cosine_min")) out->cosine_min = th->number;
  if (const auto *budget = ref->find("default_vision_budget")) out->default_budget = budget->integer;
  for (const auto &item : root->find("cases")->array) {
    VisionCase c;
    c.id = item.find("id")->string;
    c.image_file = item.find("image_file")->string;
    const auto *text = item.find("text");
    c.has_text = text != nullptr && text->type == ghostane::json::Value::Type::String;
    if (c.has_text) c.text = text->string;
    c.token_count = item.find("token_count")->integer;
    c.soft_tokens = item.find("soft_tokens")->integer;
    const auto *mrl = item.find("mrl_embeddings");
    if (!mrl || mrl->type != ghostane::json::Value::Type::Object) return false;
    for (const int64_t dim : {int64_t{128}, int64_t{256}, int64_t{512}, int64_t{768}}) {
      const auto *vec = mrl->find(std::to_string(dim));
      if (!vec) return false;
      bool ok = false;
      std::vector<double> values = numbers(*vec, &ok);
      if (!ok || values.size() != static_cast<std::size_t>(dim)) return false;
      c.mrl[dim] = std::move(values);
    }
    out->cases.push_back(std::move(c));
  }
  return !out->cases.empty() && out->default_budget == 280;
}

std::string image_request_body(const VisionCase &c, const std::string &image_source, int64_t dimensions = 0) {
  std::string body = "{\"input\":{\"image\":" + ghostane::json::quote(image_source);
  if (c.has_text) body += ",\"text\":" + ghostane::json::quote(c.text);
  body += "}";
  if (dimensions > 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  return body;
}

struct ParsedEmbedding {
  bool valid = false;
  std::string model;
  std::string object;
  int64_t dimensions = 0;
  std::vector<double> values;
  int64_t tokens = -1;
};

ParsedEmbedding parse_embedding_response(const HttpResult &result, std::size_t expected_dimensions) {
  ParsedEmbedding parsed;
  if (result.status != 200) return parsed;
  std::string error;
  const auto root = ghostane::json::parse(result.body, &error);
  if (!root.has_value() || root->type != ghostane::json::Value::Type::Object) return parsed;
  const auto *model = root->find("model");
  const auto *object = root->find("object");
  const auto *data = root->find("data");
  const auto *usage = root->find("usage");
  const auto *dims = root->find("dimensions");
  if (!model || !object || !data || !usage || !dims) return parsed;
  if (data->type != ghostane::json::Value::Type::Array || data->array.size() != 1) return parsed;
  const auto &entry = data->array[0];
  const auto *index = entry.find("index");
  const auto *data_object = entry.find("object");
  const auto *embedding = entry.find("embedding");
  const auto *prompt = usage->find("prompt_tokens");
  const auto *total = usage->find("total_tokens");
  if (!index || !index->number_is_integer || index->integer != 0 || !data_object ||
      data_object->type != ghostane::json::Value::Type::String) {
    return parsed;
  }
  bool ok = false;
  parsed.values = numbers(*embedding, &ok);
  if (!ok || parsed.values.size() != expected_dimensions) return parsed;
  parsed.model = model->string;
  parsed.object = object->string;
  parsed.dimensions = dims->integer;
  if (prompt && prompt->number_is_integer && total && total->number_is_integer && prompt->integer == total->integer) {
    parsed.tokens = prompt->integer;
  }
  parsed.valid = true;
  return parsed;
}

bool image_source_available(const std::string &model_dir) {
  return ::access((model_dir + "/EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin").c_str(),
                  R_OK) == 0 &&
         ::access((model_dir + "/position_embeddings.f16").c_str(), R_OK) == 0;
}

// Recursively hard-link (or copy on cross-device) a compiled cache artifact.
bool clone_regular_files(const fs::path &from, const fs::path &to) {
  std::error_code ec;
  fs::create_directories(to, ec);
  if (ec) return false;
  for (fs::recursive_directory_iterator it(from, ec), end; !ec && it != end; it.increment(ec)) {
    const fs::path relative = it->path().lexically_relative(from);
    const fs::path target = to / relative;
    if (fs::is_directory(it->symlink_status(ec))) {
      fs::create_directories(target, ec);
      if (ec) return false;
      continue;
    }
    if (!fs::is_regular_file(it->symlink_status(ec))) continue;
    fs::create_directories(target.parent_path(), ec);
    if (::link(it->path().c_str(), target.c_str()) != 0) {
      fs::copy_file(it->path(), target, fs::copy_options::overwrite_existing, ec);
      if (ec) return false;
    }
  }
  return !ec;
}

// Builds a text-only copy of the model directory (no vision pack) and seeds its
// text cache entry from the already compiled full-model text entry so the
// missing-vision scenario exercises startup without a second cold compile.
bool prepare_text_only_model(const std::string &model_dir, const std::string &temp_root,
                             const std::string &cache_dir, std::string *text_only_dir) {
  *text_only_dir = temp_root + "/text-only-model";
  std::error_code ec;
  fs::create_directories(*text_only_dir, ec);
  const std::vector<std::string> files = {
      "EmbeddingGemma2Text.mlpackage/Manifest.json",
      "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
      "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
      "embeddings.bf16",
      "tokenizer.json",
  };
  for (const std::string &relative : files) {
    const fs::path target = fs::path(*text_only_dir) / relative;
    fs::create_directories(target.parent_path(), ec);
    const fs::path source = fs::path(model_dir) / relative;
    if (::link(source.c_str(), target.c_str()) != 0) {
      fs::copy_file(source, target, fs::copy_options::overwrite_existing, ec);
      if (ec) return false;
    }
  }
  // Find the compiled text entry and reuse its artifact + OS version config.
  const fs::path root = fs::path(cache_dir) / "coreml";
  CoreMlCacheManifest source_manifest;
  bool found = false;
  for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
    const fs::path manifest_path = it->path() / "manifest.json";
    if (!fs::is_regular_file(manifest_path, ec)) continue;
    try {
      CoreMlCacheManifest manifest;
      std::string error;
      if (coreml_manifest_from_json(ghostane::Json::parse(read_file(manifest_path.string())), &manifest, &error) &&
          manifest.config.model_name == "embeddinggemma-2" && manifest.config.function_name == "embed_64") {
        source_manifest = manifest;
        found = true;
        break;
      }
    } catch (const std::exception &) {
      continue;
    }
  }
  if (!found) return false;
  CoreMlSourceFingerprint source;
  std::string error;
  if (!compute_coreml_source_fingerprint(*text_only_dir, &source, &error)) return false;
  const std::string key = compute_coreml_cache_key(source, source_manifest.config);
  const CoreMlCachePaths paths = coreml_cache_paths(cache_dir, key);
  if (fs::is_regular_file(paths.manifest_path, ec)) return true;
  // Locate the original artifact directory from the matching full-model entry.
  const fs::path source_artifact = fs::path(cache_dir) / "coreml" /
                                  [&]() {
                                    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
                                      const fs::path manifest_path = it->path() / "manifest.json";
                                      if (!fs::is_regular_file(manifest_path, ec)) continue;
                                      try {
                                        CoreMlCacheManifest manifest;
                                        std::string e;
                                        if (coreml_manifest_from_json(ghostane::Json::parse(read_file(manifest_path.string())),
                                                                      &manifest, &e) &&
                                            manifest.config.model_name == "embeddinggemma-2" &&
                                            manifest.config.function_name == "embed_64") {
                                          return it->path().filename().string();
                                        }
                                      } catch (const std::exception &) {
                                        continue;
                                      }
                                    }
                                    return std::string();
                                  }() /
                                  kCoreMlArtifactDirName;
  if (!fs::is_directory(source_artifact, ec)) return false;
  fs::create_directories(paths.entry_dir, ec);
  if (!clone_regular_files(source_artifact, paths.artifact_dir)) return false;
  CoreMlCacheManifest manifest;
  if (!build_coreml_cache_manifest(source, source_manifest.config, paths.artifact_dir, &manifest, &error)) return false;
  return write_coreml_manifest_atomic(paths.manifest_path, manifest, &error);
}

std::string data_uri_for(const std::string &path) {
  const std::string bytes = read_file(path);
  std::string media = "image/png";
  if (path.size() >= 4 && path.substr(path.size() - 4) == ".jpg") media = "image/jpeg";
  else if (path.size() >= 5 && path.substr(path.size() - 5) == ".webp") media = "image/webp";
  return "data:" + media + ";base64," + base64_encode(bytes);
}

void test_vision_service(const std::string &exe, const std::string &model_dir, const std::string &reference_dir,
                         const std::string &images_dir, const VisionReference &reference, const std::string &temp_root) {
  (void)reference_dir;
  const std::string home = temp_root + "/home";
  const std::string tmp = home + "/tmp";
  make_dirs(home + "/Library/Caches");
  make_dirs(tmp);
  std::string cache_dir;
  if (const char *env = std::getenv("GHOSTANE_TEST_CACHE_DIR"); env != nullptr && *env != '\0') {
    cache_dir = env;
  } else {
    cache_dir = temp_root + "/cache";
  }
  make_dirs(cache_dir);

  std::printf("\n[live service: auto-discovered vision, lazy load, flat image / image+text]\n");
  Service service = start_service(exe, model_dir, cache_dir, home, tmp, {});
  bool saw_loading = false;
  const bool ready = wait_ready(service, 360000, &saw_loading);
  check(ready, "service becomes ready with auto-discovered vision resources");
  if (!ready) {
    stop_child(service.child);
    return;
  }
  const std::string before_log = read_file(service.child.output_path);
  check(has(before_log, "gemma vision tower: state=lazy-unloaded available=yes") &&
            !has(before_log, "gemma vision tower ready:"),
        "startup declares vision available but leaves the vision tower unloaded (no ready log before any image request)");

  const HttpResult props = http_request(service.port, "GET", "/props", "");
  const HttpResult props2 = http_request(service.port, "GET", "/props", "");
  const HttpResult models = http_request(service.port, "GET", "/v1/models", "");
  check(props.status == 200 && props.body == props2.body, "GET /props is deterministic while vision is declared");
  {
    std::string error;
    const auto parsed = ghostane::json::parse(props.body, &error);
    const auto *mod = parsed ? parsed->find("modalities") : nullptr;
    check(mod && mod->type == ghostane::json::Value::Type::Array && mod->array.size() == 3 &&
              mod->array[0].string == "text" && mod->array[1].string == "image" && mod->array[2].string == "video",
          "/props declares modalities [text,image,video] when vision resources are available");
  }
  {
    std::string error;
    const auto parsed = ghostane::json::parse(models.body, &error);
    const auto *data = parsed ? parsed->find("data") : nullptr;
    const auto *mod = (data && !data->array.empty()) ? data->array[0].find("modalities") : nullptr;
    check(mod && mod->type == ghostane::json::Value::Type::Array && mod->array.size() == 3 &&
              mod->array[0].string == "text" && mod->array[1].string == "image" && mod->array[2].string == "video",
          "/v1/models data[0] declares modalities [text,image,video]");
  }
  const HttpResult text_before = http_request(service.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
  check(text_before.status == 200 && has(text_before.body, "\"prompt_tokens\":4"),
        "plain text request works before the vision tower is loaded");

  bool first_image_done = false;
  for (const VisionCase &c : reference.cases) {
    const std::string image_path = images_dir + "/" + c.image_file;
    const HttpResult path_result =
        http_request(service.port, "POST", "/v1/embeddings", image_request_body(c, image_path), 600);
    if (!first_image_done && path_result.status == 200) {
      first_image_done = true;
      const std::string after_log = read_file(service.child.output_path);
      check(has(after_log, "gemma vision tower lazy load requested: state=unloaded -> loading") &&
                has(after_log, "gemma vision tower ready: state=lazy-loaded function=vision_280") &&
                has(after_log, "compute plan: function=vision_280") &&
                has(after_log, "gemma text bucket lazy-loaded: state=loaded function=embed_512"),
            "first image request lazily loads/caches vision_280 and embed_512, with compute plan logged");
    }
    const ParsedEmbedding parsed = parse_embedding_response(path_result, 768);
    check(path_result.status == 200 && parsed.valid && parsed.model == "embeddinggemma-2" && parsed.object == "list" &&
              parsed.dimensions == 768,
          c.id + ": local path returns 200 with a 768-d embedding response");
    if (!parsed.valid) {
      std::printf("      status=%d body=%s\n", path_result.status, path_result.body.substr(0, 240).c_str());
      continue;
    }
    check(parsed.tokens == c.token_count, c.id + ": usage.prompt_tokens equals the reference evaluated sequence length " +
                                             std::to_string(c.token_count));
    const double norm = l2_norm(parsed.values);
    const double cos = cosine(parsed.values, c.mrl.at(768));
    check(std::fabs(norm - 1.0) <= 0.005, c.id + ": returned embedding is L2-normalized (norm " + std::to_string(norm) + ")");
    check(cos >= reference.cosine_min, c.id + ": cosine vs official PyTorch FP32 reference >= 0.999 (actual " +
                                          std::to_string(cos) + ")");

    // Same image bytes through data URI must produce the identical vector/response.
    const HttpResult uri_result =
        http_request(service.port, "POST", "/v1/embeddings", image_request_body(c, data_uri_for(image_path)), 120);
    check(uri_result.status == 200 && uri_result.body == path_result.body,
          c.id + ": data URI encoding returns exactly the same embedding response as the local path");

    // MRL dimensions on image / image+text requests.
    for (const int64_t dim : {int64_t{128}, int64_t{256}, int64_t{512}}) {
      const HttpResult mrl_result =
          http_request(service.port, "POST", "/v1/embeddings", image_request_body(c, image_path, dim), 120);
      const ParsedEmbedding mrl = parse_embedding_response(mrl_result, static_cast<std::size_t>(dim));
      const double mrl_cos = mrl.valid ? cosine(mrl.values, c.mrl.at(dim)) : -2.0;
      check(mrl.valid && mrl.dimensions == dim && mrl.tokens == c.token_count &&
                std::fabs(l2_norm(mrl.values) - 1.0) <= 0.005 && mrl_cos >= reference.cosine_min,
            c.id + ": dimensions=" + std::to_string(dim) + " MRL cosine >= 0.999 (actual " + std::to_string(mrl_cos) + ")");
    }
  }

  // Rejections followed by recovery.
  const std::string good_png = images_dir + "/vision_gradient_96x96.png";
  const HttpResult good_before = http_request(service.port, "POST", "/v1/embeddings",
                                              R"({"input":{"image":")" + good_png + R"("}})", 120);
  for (const std::string &url : {std::string("http://example.com/cat.png"), std::string("https://example.com/cat.png")}) {
    const HttpResult remote = http_request(service.port, "POST", "/v1/embeddings",
                                           R"({"input":{"image":")" + url + R"("}})", 30);
    check(remote.status == 400 && has(remote.body, "remote") && has(remote.body, "400") &&
              has(remote.body, "never downloads"),
          "remote image URL " + url + " is rejected with HTTP 400 and explicit no-download diagnostic");
  }
  {
    const HttpResult missing = http_request(service.port, "POST", "/v1/embeddings",
                                            R"({"input":{"image":"/definitely/missing/image.png"}})", 30);
    check(missing.status == 400 && has(missing.body, "not found"), "missing local image path returns HTTP 400 diagnostic");
    const HttpResult corrupt = http_request(service.port, "POST", "/v1/embeddings",
                                            R"({"input":{"image":"data:image/png;base64,bm90IGFuIGltYWdl"}})", 30);
    check(corrupt.status == 400, "corrupt data URI image bytes return HTTP 400 diagnostic");
    const HttpResult multiple = http_request(service.port, "POST", "/v1/embeddings",
                                             R"({"input":{"image":[")" + good_png + R"(",")" + good_png + R"("]}})", 30);
    check(multiple.status == 400 && has(multiple.body, "multiple images"),
          "multiple images in one flat object return explicit HTTP 400 (not silently truncated)");
    const HttpResult audio = http_request(service.port, "POST", "/v1/embeddings",
                                          R"({"input":{"audio":"/tmp/a.wav"}})", 30);
    check(audio.status == 501 && has(audio.body, "audio input is not available"),
          "audio input without an audio tower returns explicit HTTP 501");
    const HttpResult video = http_request(service.port, "POST", "/v1/embeddings",
                                          R"({"input":{"video":"/tmp/a.mp4"}})", 30);
    check(video.status == 400 && has(video.body, "video"), "video input returns explicit HTTP 400 in this build");
  }
  const HttpResult recovery = http_request(service.port, "POST", "/v1/embeddings",
                                           R"({"input":{"image":")" + good_png + R"("}})", 120);
  check(recovery.status == 200 && recovery.body == good_before.body,
        "valid image request recovers after rejected remote/invalid requests with an identical vector");
  const HttpResult text_after = http_request(service.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
  check(text_after.status == 200 && text_after.body == text_before.body,
        "text-only embeddings are unchanged before and after lazy vision loading");
  check(http_request(service.port, "GET", "/health", "").status == 200, "service remains healthy after image requests");
  const std::string full_log = read_file(service.child.output_path);
  const int status = stop_child(service.child);
  check(exited_ok(status), "vision-enabled service shuts down cleanly on SIGTERM");
  const std::string log_copy = temp_root + "/vision-service.log";
  {
    std::ofstream out(log_copy, std::ios::binary);
    out << full_log;
  }
  ::unlink(service.child.output_path.c_str());

  // Missing vision resources: text-only startup, accurate modalities, image
  // request returns explicit 400/501 diagnostic, remote URL remains 400, text stays usable.
  std::printf("\n[live service: missing vision resources = text-only startup]\n");
  std::string text_only_dir;
  if (!prepare_text_only_model(model_dir, temp_root, cache_dir, &text_only_dir)) {
    std::printf("WARN could not seed text-only cache entry; the text-only service may cold-compile\n");
  }
  Service text_only = start_service(exe, text_only_dir, cache_dir, home, tmp, {});
  bool text_loading = false;
  const bool text_ready = wait_ready(text_only, 360000, &text_loading);
  check(text_ready, "service becomes ready when vision resources are absent (text-only mode)");
  if (text_ready) {
    const std::string log = read_file(text_only.child.output_path);
    check(has(log, "gemma vision tower: state=unavailable available=no") && has(log, "modalities=[text]") &&
              !has(log, "gemma vision tower lazy load requested"),
          "startup logs declare vision unavailable and never attempt to load a vision tower");
    const HttpResult text_props = http_request(text_only.port, "GET", "/props", "");
    check(text_props.status == 200, "GET /props returns 200 in text-only mode");
    {
      std::string error;
      const auto parsed = ghostane::json::parse(text_props.body, &error);
      const auto *mod = parsed ? parsed->find("modalities") : nullptr;
      check(mod && mod->type == ghostane::json::Value::Type::Array && mod->array.size() == 1 &&
                mod->array[0].string == "text",
            "/props accurately declares modalities [text] without vision resources");
    }
    const HttpResult text_models = http_request(text_only.port, "GET", "/v1/models", "");
    {
      std::string error;
      const auto parsed = ghostane::json::parse(text_models.body, &error);
      const auto *data = parsed ? parsed->find("data") : nullptr;
      const auto *mod = (data && !data->array.empty()) ? data->array[0].find("modalities") : nullptr;
      check(mod && mod->type == ghostane::json::Value::Type::Array && mod->array.size() == 1 &&
                mod->array[0].string == "text",
            "/v1/models accurately declares modalities [text] without vision resources");
    }
    const HttpResult text_ok = http_request(text_only.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
    check(text_ok.status == 200 && text_ok.body == text_before.body,
          "text-only requests remain fully usable and byte-identical without vision resources");
    const HttpResult image_no_vision = http_request(text_only.port, "POST", "/v1/embeddings",
                                                   R"({"input":{"image":")" + good_png + R"("}})", 30);
    check((image_no_vision.status == 501 || image_no_vision.status == 400) &&
              has(image_no_vision.body, "vision resources") && has(image_no_vision.body, "text-only"),
          "image request without vision resources returns an explicit 501 diagnostic (no crash)");
    const HttpResult remote_no_vision = http_request(text_only.port, "POST", "/v1/embeddings",
                                                     R"({"input":{"image":"https://example.com/cat.png"}})", 30);
    check(remote_no_vision.status == 400 && has(remote_no_vision.body, "remote"),
          "remote image URL is still rejected with HTTP 400 before capability checks");
    const HttpResult recovery_text = http_request(text_only.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
    check(recovery_text.status == 200 && recovery_text.body == text_ok.body,
          "text remains usable after image rejection in text-only mode");
    const int text_status = stop_child(text_only.child);
    check(exited_ok(text_status), "text-only service shuts down cleanly on SIGTERM");
  } else {
    stop_child(text_only.child);
  }
  ::unlink(text_only.child.output_path.c_str());
}

}  // namespace

int main(int argc, char **argv) {
  std::printf("T34 Gemma vision black-box tests\n");
  if (argc < 5) {
    std::fprintf(stderr, "usage: gemma_vision_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir> <images-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string reference_dir = argv[3];
  const std::string images_dir = argv[4];
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (model_dir.empty() || ::access(model_dir.c_str(), R_OK) != 0) {
    std::printf("SKIP  compatible EmbeddingGemma 2 Core ML package directory not provided or missing: '%s'\n", model_dir.c_str());
    return 77;
  }
  if (!image_source_available(model_dir)) {
    std::printf("SKIP  model directory has no complete EmbeddingGemma2Vision.mlpackage + position_embeddings.f16: '%s'\n",
                model_dir.c_str());
    return 77;
  }
  VisionReference reference;
  if (!load_reference(reference_dir, &reference)) {
    std::printf("FAIL cannot load vision reference vectors from %s/vision_cases.json\n", reference_dir.c_str());
    return 1;
  }
  check(reference.model_id == "google/embeddinggemma-2" &&
            reference.revision == "f9972ac22e696a105c482202646979e33e4b5a1e",
        "vision reference is pinned to google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e");
  check(reference.cosine_min >= 0.999, "vision reference cosine threshold is at least 0.999");
  check(reference.cases.size() >= 7, "reference includes single-image, image+text and explicit-placeholder cases");
  for (const VisionCase &c : reference.cases) {
    if (::access((images_dir + "/" + c.image_file).c_str(), R_OK) != 0) {
      std::printf("FAIL missing image fixture %s/%s\n", images_dir.c_str(), c.image_file.c_str());
      return 1;
    }
  }
  const std::string temp_root = make_temp_dir("ghostane-t34-blackbox");
  test_vision_service(exe, model_dir, reference_dir, images_dir, reference, temp_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
