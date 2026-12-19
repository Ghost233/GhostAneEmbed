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

struct VideoCase {
  std::string id;
  std::string video_file;
  bool has_text = false;
  std::string text;
  int64_t token_count = 0;
  int64_t sampled_frames = 0;
  int64_t soft_tokens_per_frame = 0;
  std::vector<int> frame_indices;
  std::map<int64_t, std::vector<double>> mrl;
};

struct VideoReference {
  std::string model_id;
  std::string revision;
  double cosine_min = 0.999;
  int64_t video_fps = 1;
  int64_t max_frames = 32;
  int64_t max_soft_tokens = 140;
  std::vector<VideoCase> cases;
};

bool load_reference(const std::string &reference_dir, VideoReference *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/video_cases.json"), &error);
  if (!root.has_value() || !root->find("model") || !root->find("reference") || !root->find("cases")) {
    std::printf("FAIL video_cases.json does not parse: %s\n", error.c_str());
    return false;
  }
  out->model_id = root->find("model")->find("id") ? root->find("model")->find("id")->string : "";
  out->revision = root->find("model")->find("revision") ? root->find("model")->find("revision")->string : "";
  const auto *ref = root->find("reference");
  if (const auto *th = ref->find("cosine_min")) out->cosine_min = th->number;
  const auto *rules = ref->find("video_processor");
  if (!rules) {
    std::printf("FAIL video_cases.json has no video_processor rules\n");
    return false;
  }
  if (const auto *v = rules->find("fps")) out->video_fps = v->integer;
  if (const auto *v = rules->find("max_frames")) out->max_frames = v->integer;
  if (const auto *v = rules->find("max_soft_tokens")) out->max_soft_tokens = v->integer;
  for (const auto &item : root->find("cases")->array) {
    VideoCase c;
    c.id = item.find("id")->string;
    c.video_file = item.find("video_file")->string;
    const auto *text = item.find("text");
    c.has_text = text != nullptr && text->type == ghostane::json::Value::Type::String;
    if (c.has_text) c.text = text->string;
    c.token_count = item.find("token_count")->integer;
    c.sampled_frames = item.find("sampled_frames")->integer;
    c.soft_tokens_per_frame = item.find("soft_tokens_per_frame")->integer;
    if (const auto *idx = item.find("frame_indices")) {
      for (const auto &entry : idx->array) c.frame_indices.push_back(static_cast<int>(entry.integer));
    }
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
  return !out->cases.empty() && out->video_fps == 1 && out->max_frames == 32 && out->max_soft_tokens == 140;
}

std::string video_request_body(const VideoCase &c, const std::string &video_source, int64_t dimensions = 0) {
  std::string body = "{\"input\":{\"video\":" + ghostane::json::quote(video_source);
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

bool vision_resources_available(const std::string &model_dir) {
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

std::string video_data_uri_for(const std::string &path) {
  const std::string bytes = read_file(path);
  const bool mov = path.size() >= 4 && path.substr(path.size() - 4) == ".mov";
  return std::string(mov ? "data:video/quicktime;base64," : "data:video/mp4;base64,") + base64_encode(bytes);
}

void test_video_service(const std::string &exe, const std::string &model_dir, const std::string &videos_dir,
                        const VideoReference &reference, const std::string &temp_root) {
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

  std::printf("\n[live service: auto-discovered vision, lazy vision_140, official video sampling and buckets]\n");
  Service service = start_service(exe, model_dir, cache_dir, home, tmp, {});
  const bool ready = wait_ready(service, 360000, nullptr);
  check(ready, "service becomes ready with auto-discovered vision resources");
  if (!ready) {
    stop_child(service.child);
    return;
  }
  const std::string before_log = read_file(service.child.output_path);
  const bool lazy_marker = has(before_log, "gemma vision tower: state=lazy-unloaded available=yes");
  const bool video_marker = has(before_log, "video_function=vision_140");
  const bool no_ready = !has(before_log, "gemma vision tower ready:");
  const bool no_encode = !has(before_log, "gemma video encode:");
  if (!(lazy_marker && video_marker && no_ready && no_encode)) {
    std::printf("     startup log bytes=%zu lazy=%d video=%d no_ready=%d no_encode=%d\n", before_log.size(),
                lazy_marker, video_marker, no_ready, no_encode);
  }
  check(lazy_marker && video_marker && no_ready && no_encode,
        "startup declares text/image/video capabilities but keeps vision_280 and vision_140 lazy and unloaded");

  const HttpResult props = http_request(service.port, "GET", "/props", "");
  const HttpResult models = http_request(service.port, "GET", "/v1/models", "");
  {
    std::string error;
    const auto parsed = ghostane::json::parse(props.body, &error);
    const auto *mod = parsed ? parsed->find("modalities") : nullptr;
    check(props.status == 200 && mod && mod->type == ghostane::json::Value::Type::Array && mod->array.size() == 3 &&
              mod->array[0].string == "text" && mod->array[1].string == "image" && mod->array[2].string == "video",
          "GET /props declares modalities [text,image,video] with a vision pack");
  }
  {
    std::string error;
    const auto parsed = ghostane::json::parse(models.body, &error);
    const auto *data = parsed ? parsed->find("data") : nullptr;
    const auto *mod = (data && !data->array.empty()) ? data->array[0].find("modalities") : nullptr;
    check(models.status == 200 && mod && mod->type == ghostane::json::Value::Type::Array && mod->array.size() == 3 &&
              mod->array[2].string == "video",
          "GET /v1/models data[0] declares video in modalities");
  }

  std::map<std::string, std::vector<double>> baseline_vectors;
  for (const VideoCase &c : reference.cases) {
    const std::string path = videos_dir + "/" + c.video_file;
    const HttpResult result = http_request(service.port, "POST", "/v1/embeddings", video_request_body(c, path), 900);
    const ParsedEmbedding parsed = parse_embedding_response(result, 768);
    check(result.status == 200 && parsed.valid && parsed.tokens == c.token_count,
          c.id + ": HTTP 200 with one 768-d finite vector and official evaluated token count " +
              std::to_string(c.token_count));
    if (!parsed.valid) continue;
    baseline_vectors[c.id] = parsed.values;
    const double norm = l2_norm(parsed.values);
    const double cos = cosine(parsed.values, c.mrl.at(768));
    check(norm >= 0.9999 && norm <= 1.0001, c.id + ": returned vector is L2-normalized");
    std::printf("     %s: frames=%lld soft/frame=%lld tokens=%lld norm=%.9f cosine=%.9f\n", c.id.c_str(),
                static_cast<long long>(c.sampled_frames), static_cast<long long>(c.soft_tokens_per_frame),
                static_cast<long long>(parsed.tokens), norm, cos);
    check(cos >= reference.cosine_min,
          c.id + ": cosine against official FP32 reference is >= 0.999 (got " + std::to_string(cos) + ")");
  }

  // MRL re-normalization on the first official video case (all supported dims).
  if (const VideoCase *first = reference.cases.empty() ? nullptr : &reference.cases.front()) {
    const std::string path = videos_dir + "/" + first->video_file;
    for (const int64_t dim : {int64_t{128}, int64_t{256}, int64_t{512}, int64_t{768}}) {
      const HttpResult result = http_request(service.port, "POST", "/v1/embeddings",
                                             video_request_body(*first, path, dim), 900);
      const ParsedEmbedding parsed = parse_embedding_response(result, static_cast<std::size_t>(dim));
      const double cos = parsed.valid ? cosine(parsed.values, first->mrl.at(dim)) : -2.0;
      const double norm = parsed.valid ? l2_norm(parsed.values) : 0.0;
      check(parsed.valid && parsed.tokens == first->token_count && norm >= 0.9999 && norm <= 1.0001 &&
                cos >= reference.cosine_min,
            "video MRL dimensions=" + std::to_string(dim) + " matches official leading-d renormalized vector (cos " +
                std::to_string(cos) + ")");
    }
  }

  // Base64 data URI for a local MOV fixture returns the same embedding.
  if (!reference.cases.empty()) {
    const VideoCase &c = reference.cases.front();
    const std::string path = videos_dir + "/" + c.video_file;
    const std::string uri = video_data_uri_for(path);
    const HttpResult result = http_request(service.port, "POST", "/v1/embeddings", video_request_body(c, uri), 900);
    const ParsedEmbedding parsed = parse_embedding_response(result, 768);
    const double cos = parsed.valid && baseline_vectors.count(c.id) ? cosine(parsed.values, baseline_vectors[c.id]) : -2.0;
    check(result.status == 200 && parsed.valid && parsed.tokens == c.token_count && cos >= 0.999999,
          "data:video/quicktime;base64 URI decodes offline and matches local MOV embedding (cos " +
              std::to_string(cos) + ")");
  }

  // Rejections must be fast, explicit HTTP 400 (or 501 without vision) and recoverable.
  for (const char *url : {"http://example.com/a.mp4", "https://example.com/a.mp4"}) {
    const HttpResult result = http_request(service.port, "POST", "/v1/embeddings",
                                           std::string("{\"input\":{\"video\":\"") + url + "\"}}", 30);
    check(result.status == 400 && has(result.body, "remote") && has(result.body, "400") &&
              has(result.body, "never downloads remote media"),
          std::string("remote video URL rejected with HTTP 400 and never downloaded: ") + url);
  }
  auto expect_400 = [&](const std::string &name, const std::string &body, const std::vector<std::string> &needles) {
    const HttpResult result = http_request(service.port, "POST", "/v1/embeddings", body, 30);
    bool ok = result.status == 400;
    for (const std::string &needle : needles) ok = ok && has(result.body, needle);
    check(ok, name + " (HTTP " + std::to_string(result.status) + ")");
  };
  const std::string short_path = videos_dir + "/" + reference.cases.front().video_file;
  expect_400("file:// video URI rejected as unsupported scheme", R"({"input":{"video":"file:///tmp/a.mp4"}})", {"scheme"});
  expect_400("empty video reference rejected", R"({"input":{"video":""}})", {});
  expect_400("non-string video field rejected", R"({"input":{"video":42}})", {"video"});
  expect_400("array-valued video field rejected", R"({"input":{"video":["/tmp/a.mp4","/tmp/b.mp4"]}})", {"video"});
  expect_400("multiple videos across ordered parts rejected",
             R"({"input":[{"video":"/tmp/a.mp4"},{"video":"/tmp/b.mp4"}]})", {"multiple videos"});
  // T38: mixed media shares one prompt/context; this vision-only instance has
  // no audio tower, so audio and audio-in-video requests report explicit 501.
  expect_400("mixed image+video still validates local media sources",
             R"({"input":{"image":"/tmp/a.png","video":"/tmp/a.mp4"}})", {"image"});
  const HttpResult audio_no_tower = http_request(service.port, "POST", "/v1/embeddings", R"({"input":{"audio":"/tmp/a.wav"}})", 30);
  check(audio_no_tower.status == 501 && has(audio_no_tower.body, "audio input is not available"),
        "audio request without an audio tower returns explicit HTTP 501");
  const HttpResult aiv_no_tower = http_request(
      service.port, "POST", "/v1/embeddings",
      std::string("{\"input\":{\"video\":\"") + short_path + "\",\"use_audio_in_video\":true}}", 30);
  check(aiv_no_tower.status == 501 && has(aiv_no_tower.body, "audio input is not available"),
        "use_audio_in_video=true without an audio tower returns explicit HTTP 501");
  expect_400("non-boolean use_audio_in_video rejected",
             std::string("{\"input\":{\"video\":\"") + short_path + "\",\"use_audio_in_video\":\"no\"}}", {});
  expect_400("use_audio_in_video without video rejected", R"({"input":{"use_audio_in_video":false}})", {"video"});
  expect_400("invalid video data URI base64 rejected", R"({"input":{"video":"data:video/mp4;base64,***"}})", {"base64"});
  expect_400("unsupported video data media type rejected", R"({"input":{"video":"data:video/webm;base64,AAAA"}})", {"video"});
  expect_400("corrupt data URI payload rejected as video input",
             R"({"input":{"video":"data:video/mp4;base64,bm90IGEgdmlkZW8="}})", {"video"});
  const std::string corrupt_path = temp_root + "/corrupt-video.mp4";
  {
    std::ofstream out(corrupt_path, std::ios::binary);
    out << "this is not a valid video file";
  }
  expect_400("corrupt local video rejected by AVFoundation with HTTP 400",
             "{\"input\":{\"video\":" + ghostane::json::quote(corrupt_path) + "}}", {"video"});
  expect_400("missing local video rejected with HTTP 400",
             R"({"input":{"video":"/tmp/ghostane-t37-missing-video.mp4"}})", {"video file not found"});

  // Recovery and use_audio_in_video=false after all rejections.
  {
    const HttpResult result = http_request(service.port, "POST", "/v1/embeddings",
                                           std::string("{\"input\":{\"video\":\"") + short_path +
                                               "\",\"use_audio_in_video\":false}}",
                                           900);
    const ParsedEmbedding parsed = parse_embedding_response(result, 768);
    const double cos = parsed.valid && baseline_vectors.count(reference.cases.front().id)
                           ? cosine(parsed.values, baseline_vectors[reference.cases.front().id])
                           : -2.0;
    check(result.status == 200 && parsed.valid && parsed.tokens == reference.cases.front().token_count &&
              cos >= 0.999999,
          "use_audio_in_video=false succeeds as visual-only and matches the prior embedding after rejections");
  }

  const std::string after_log = read_file(service.child.output_path);
  check(has(after_log, "gemma vision tower ready: state=lazy-loaded function=vision_140") &&
            has(after_log, "compute plan: function=vision_140") &&
            has(after_log, "gemma video encode: source_frames=72 source_fps=30.000000") &&
            has(after_log, "frame_indices=[0,30] sampled_frames=2 vision_function=vision_140 soft_tokens_per_frame=135") &&
            has(after_log, "frame_indices=[0,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150,160] sampled_frames=32"),
        "service logs official frame indices, vision_140 lazy load, soft-token budget and uniform 32-frame overflow");
  check(has(after_log, "text_function=embed_512") && has(after_log, "text_function=embed_768") &&
            has(after_log, "text_function=embed_1024") && has(after_log, "text_function=embed_1280") &&
            has(after_log, "text_function=winp1536_b512") && has(after_log, "text_function=winp2048_b512") &&
            has(after_log, "text_function=winl4096_b512"),
        "video text rows exercise every needed bucket: embed_512/768/1024/1280, winp1536/2048 and winl4096");
  const int status = stop_child(service.child);
  check(exited_ok(status), "video-capable service shuts down cleanly on SIGTERM");
  const std::string primary_log = service.child.output_path;
  ::unlink(primary_log.c_str());

  std::printf("\n[live service: missing vision resources keeps text serving and rejects video with 501]\n");
  std::string text_only_dir;
  const bool prepared = prepare_text_only_model(model_dir, temp_root, cache_dir, &text_only_dir);
  check(prepared, "text-only model directory prepared without vision package or position table");
  if (prepared) {
    Service text_only = start_service(exe, text_only_dir, cache_dir, home, tmp, {});
    const bool text_ready = wait_ready(text_only, 360000, nullptr);
    check(text_ready, "text-only service starts normally without vision resources");
    if (text_ready) {
      const HttpResult text_props = http_request(text_only.port, "GET", "/props", "");
      check(text_props.status == 200 && has(text_props.body, "\"modalities\":[\"text\"]") &&
                !has(text_props.body, "\"video\""),
            "text-only /props declares only [text] (no video capability)");
      const HttpResult text_ok = http_request(text_only.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
      check(text_ok.status == 200 && has(text_ok.body, "\"prompt_tokens\":4"), "text request remains usable");
      const HttpResult video = http_request(text_only.port, "POST", "/v1/embeddings",
                                             video_request_body(reference.cases.front(), short_path), 60);
      check(video.status == 501 && has(video.body, "video input is not available") && has(video.body, "vision resources"),
            "video request without vision resources returns explicit HTTP 501 (no crash)");
      const HttpResult remote = http_request(text_only.port, "POST", "/v1/embeddings",
                                              R"({"input":{"video":"https://example.com/a.mp4"}})", 30);
      check(remote.status == 400 && has(remote.body, "remote"),
            "remote video URL is still HTTP 400 before capability dispatch");
      const HttpResult recover = http_request(text_only.port, "POST", "/v1/embeddings", R"({"input":"hello world"})");
      check(recover.status == 200 && recover.body == text_ok.body, "text serving recovers after video 501/400");
      const int text_status = stop_child(text_only.child);
      check(exited_ok(text_status), "text-only service shuts down cleanly on SIGTERM");
    } else {
      stop_child(text_only.child);
    }
    ::unlink(text_only.child.output_path.c_str());
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::printf("T37 Gemma video black-box tests\n");
  if (argc < 5) {
    std::fprintf(stderr, "usage: gemma_video_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir> <videos-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string model_dir = argv[2];
  const std::string reference_dir = argv[3];
  const std::string videos_dir = argv[4];
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (model_dir.empty() || ::access(model_dir.c_str(), R_OK) != 0) {
    std::printf("SKIP  compatible EmbeddingGemma 2 Core ML package directory not provided or missing: '%s'\n",
                model_dir.c_str());
    return 77;
  }
  if (!vision_resources_available(model_dir)) {
    std::printf("SKIP  model directory has no complete EmbeddingGemma2Vision.mlpackage + position_embeddings.f16: '%s'\n",
                model_dir.c_str());
    return 77;
  }
  VideoReference reference;
  if (!load_reference(reference_dir, &reference)) {
    std::printf("FAIL cannot load video reference vectors from %s/video_cases.json\n", reference_dir.c_str());
    return 1;
  }
  check(reference.model_id == "google/embeddinggemma-2" &&
            reference.revision == "f9972ac22e696a105c482202646979e33e4b5a1e",
        "video reference is pinned to google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e");
  check(reference.cosine_min >= 0.999, "video reference cosine threshold is at least 0.999");
  check(reference.cases.size() >= 8, "reference includes video-only, video+text, explicit placeholder, MRL and all bucket boundaries");
  for (const VideoCase &c : reference.cases) {
    if (::access((videos_dir + "/" + c.video_file).c_str(), R_OK) != 0) {
      std::printf("FAIL missing video fixture %s/%s\n", videos_dir.c_str(), c.video_file.c_str());
      return 1;
    }
  }
  const std::string temp_root = make_temp_dir("ghostane-t37-blackbox");
  test_video_service(exe, model_dir, videos_dir, reference, temp_root);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}

