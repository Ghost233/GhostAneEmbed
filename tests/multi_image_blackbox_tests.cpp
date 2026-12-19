// Black-box acceptance tests for T35 EmbeddingGemma 2 interleaved multi-image documents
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
#include <atomic>
#include <chrono>
#include <thread>
#include <sys/resource.h>
#include <libproc.h>
#include <string>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "json.h"
#include "json_dom.h"

extern char **environ;
namespace fs = std::filesystem;
using namespace ghostane;
using J = ghostane::Json;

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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t35-XXXXXX";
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

struct RefPart {
  bool is_image = false;
  std::string value;
};

struct RefImageBlock {
  int64_t image_index = -1;
  int64_t placeholder_index = -1;
  int64_t boi_row = -1;
  int64_t soft_start_row = -1;
  int64_t soft_tokens = 0;
  int64_t eoi_row = -1;
};

struct RefCase {
  std::string id;
  std::string kind;
  std::string prompt;
  std::vector<std::string> image_files;
  std::vector<std::string> image_sha256;
  std::vector<RefPart> parts;
  int64_t token_count = 0;
  std::vector<int64_t> soft_tokens;
  std::vector<RefImageBlock> blocks;
  std::string expected_function;
  int64_t expected_bucket_tokens = 0;
  std::map<int64_t, std::vector<double>> mrl;
};

struct OverflowCase {
  std::string prompt;
  std::vector<std::string> image_files;
  std::string id;
  int64_t token_count = 0;
};

struct MultiImageReference {
  std::string model_id;
  std::string revision;
  double cosine_min = 0.999;
  std::vector<RefCase> cases;
  OverflowCase overflow;
};

bool load_multi_reference(const std::string &reference_dir, MultiImageReference *out) {
  std::string error;
  const auto root = ghostane::json::parse(read_file(reference_dir + "/multi_image_cases.json"), &error);
  if (!root.has_value() || !root->find("model") || !root->find("reference") || !root->find("cases")) {
    std::printf("FAIL multi_image_cases.json does not parse: %s\n", error.c_str());
    return false;
  }
  out->model_id = root->find("model")->find("id") ? root->find("model")->find("id")->string : "";
  out->revision = root->find("model")->find("revision") ? root->find("model")->find("revision")->string : "";
  const auto *ref = root->find("reference");
  if (const auto *cm = ref->find("cosine_min")) out->cosine_min = cm->number;
  for (const auto &item : root->find("cases")->array) {
    RefCase c;
    c.id = item.find("id")->string;
    c.kind = item.find("kind")->string;
    c.prompt = item.find("prompt")->string;
    for (const auto &f : item.find("image_files")->array) c.image_files.push_back(f.string);
    for (const auto &h : item.find("image_sha256")->array) c.image_sha256.push_back(h.string);
    if (const auto *parts = item.find("parts")) {
      for (const auto &p : parts->array) {
        RefPart part;
        if (const auto *text = p.find("text")) {
          part.is_image = false;
          part.value = text->string;
        } else if (const auto *image = p.find("image")) {
          part.is_image = true;
          part.value = image->string;
        }
        c.parts.push_back(std::move(part));
      }
    }
    c.token_count = item.find("token_count")->integer;
    for (const auto &s : item.find("soft_tokens")->array) c.soft_tokens.push_back(s.integer);
    for (const auto &bl : item.find("image_tokens")->array) {
      RefImageBlock block;
      block.image_index = bl.find("image_index")->integer;
      block.placeholder_index = bl.find("placeholder_index")->integer;
      block.boi_row = bl.find("boi_row")->integer;
      block.soft_start_row = bl.find("soft_start_row")->integer;
      block.soft_tokens = bl.find("soft_tokens")->integer;
      block.eoi_row = bl.find("eoi_row")->integer;
      c.blocks.push_back(block);
    }
    c.expected_function = item.find("expected_bucket_function")->string;
    c.expected_bucket_tokens = item.find("expected_bucket_tokens")->integer;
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
  if (const auto *ov = root->find("overflow")) {
    out->overflow.id = ov->find("id")->string;
    out->overflow.prompt = ov->find("prompt")->string;
    out->overflow.token_count = ov->find("token_count")->integer;
    for (const auto &f : ov->find("image_files")->array) out->overflow.image_files.push_back(f.string);
  }
  return !out->cases.empty() && out->cosine_min >= 0.999 && out->overflow.token_count > 8192;
}

std::string image_path_for(const std::string &images_dir, const std::string &relative) {
  return images_dir + "/" + relative;
}

std::string image_source_for(const std::string &images_dir, const std::string &relative, bool data_uri) {
  const std::string path = image_path_for(images_dir, relative);
  return data_uri ? data_uri_for(path) : path;
}

std::string json_body_for_flat(const RefCase &c, const std::string &images_dir, int64_t dimensions, bool data_uri,
                               bool explicit_placeholder_form) {
  std::string body = "{\"input\":";
  if (c.image_files.empty()) {
    body += ghostane::json::quote(c.prompt);
  } else if (explicit_placeholder_form || c.kind == "flat-ordered-parts-long-bucket" || c.parts.empty()) {
    body += "[{\"text\":" + ghostane::json::quote(c.prompt) + "}";
    for (const std::string &rel : c.image_files) {
      body += ",{\"image\":" + ghostane::json::quote(image_source_for(images_dir, rel, data_uri)) + "}";
    }
    body += "]";
  } else {
    body += "[";
    for (std::size_t i = 0; i < c.parts.size(); ++i) {
      if (i != 0) body += ",";
      if (c.parts[i].is_image) {
        body += "{\"image\":" + ghostane::json::quote(image_source_for(images_dir, c.parts[i].value, data_uri)) + "}";
      } else {
        body += "{\"text\":" + ghostane::json::quote(c.parts[i].value) + "}";
      }
    }
    body += "]";
  }
  if (dimensions > 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  return body;
}

std::string messages_content_for(const RefCase &c, const std::string &images_dir, bool data_uri,
                                 bool alternate_url_schema) {
  std::string content = "[";
  bool wrote = false;
  bool first_image_seen = false;
  for (const RefPart &part : c.parts) {
    if (part.value.rfind("see prompt", 0) == 0) continue;
    if (wrote) content += ",";
    wrote = true;
    if (!part.is_image) {
      content += "{\"type\":\"text\",\"text\":" + ghostane::json::quote(part.value) + "}";
    } else {
      const std::string source = ghostane::json::quote(image_source_for(images_dir, part.value, data_uri));
      if (alternate_url_schema && !first_image_seen) {
        content += "{\"type\":\"image_url\",\"image_url\":{\"url\":" + source + "}}";
        first_image_seen = true;
      } else {
        content += "{\"type\":\"image\",\"image\":" + source + "}";
        first_image_seen = true;
      }
    }
  }
  content += "]";
  return content;
}

std::string messages_single_body(const RefCase &c, const std::string &images_dir, int64_t dimensions,
                                 bool data_uri = false, bool alternate_url_schema = false) {
  std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":";
  if (c.image_files.empty()) {
    body += ghostane::json::quote(c.prompt);
  } else {
    body += messages_content_for(c, images_dir, data_uri, alternate_url_schema);
  }
  body += "}]";
  if (dimensions > 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  return body;
}

std::string messages_batch_body(const std::vector<const RefCase *> &groups, const std::string &images_dir,
                                int64_t dimensions) {
  std::string body = "{\"messages\":[";
  for (std::size_t i = 0; i < groups.size(); ++i) {
    if (i != 0) body += ",";
    const RefCase &c = *groups[i];
    body += "[{\"role\":\"user\",\"content\":";
    if (c.image_files.empty()) {
      body += ghostane::json::quote(c.prompt);
    } else {
      body += messages_content_for(c, images_dir, false, i != 0);
    }
    body += "}]";
  }
  body += "]";
  if (dimensions > 0) body += ",\"dimensions\":" + std::to_string(dimensions);
  body += "}";
  return body;
}

struct ParsedEntry {
  int64_t index = -1;
  bool object_ok = false;
  bool finite = true;
  std::vector<double> values;
  double norm = 0.0;
};

struct Reply {
  int status = 0;
  std::string raw;
  bool json_ok = false;
  bool has_error = false;
  std::string error;
  bool has_data = false;
  std::vector<ParsedEntry> entries;
  int64_t prompt_tokens = -1;
  int64_t total_tokens = -1;
  int64_t dimensions = -1;
  std::string function;
  int64_t bucket_tokens = -1;
  bool truncated = false;
  int64_t original_tokens = -1;
  std::string model;
};

bool entry_finite(const ghostane::json::Value &v) {
  if (v.type != ghostane::json::Value::Type::Number || !std::isfinite(v.number)) return false;
  return true;
}

Reply parse_reply(const HttpResult &h) {
  Reply r;
  r.status = h.status;
  r.raw = h.body;
  std::string error;
  const auto root = ghostane::json::parse(h.body, &error);
  if (!root.has_value() || root->type != ghostane::json::Value::Type::Object) return r;
  r.json_ok = true;
  if (const auto *e = root->find("error")) {
    r.has_error = e->type == ghostane::json::Value::Type::String;
    if (r.has_error) r.error = e->string;
  }
  if (const auto *m = root->find("model")) r.model = m->string;
  if (const auto *dims = root->find("dimensions")) r.dimensions = dims->integer;
  if (const auto *fn = root->find("function")) r.function = fn->string;
  if (const auto *bt = root->find("bucket_tokens")) r.bucket_tokens = bt->integer;
  if (const auto *tr = root->find("truncated")) r.truncated = tr->boolean;
  if (const auto *orig = root->find("original_tokens")) r.original_tokens = orig->integer;
  if (const auto *usage = root->find("usage")) {
    if (const auto *p = usage->find("prompt_tokens")) r.prompt_tokens = p->integer;
    if (const auto *t = usage->find("total_tokens")) r.total_tokens = t->integer;
  }
  const auto *data = root->find("data");
  if (data != nullptr) {
    r.has_data = true;
    if (data->type == ghostane::json::Value::Type::Array) {
      for (const auto &entry : data->array) {
        ParsedEntry pe;
        const auto *index = entry.find("index");
        if (index && index->number_is_integer) pe.index = index->integer;
        const auto *object = entry.find("object");
        pe.object_ok = object && object->type == ghostane::json::Value::Type::String && object->string == "embedding";
        const auto *embedding = entry.find("embedding");
        if (embedding && embedding->type == ghostane::json::Value::Type::Array) {
          for (const auto &value : embedding->array) {
            if (!entry_finite(value)) pe.finite = false;
            else pe.values.push_back(value.number);
          }
          pe.norm = l2_norm(pe.values);
        } else {
          pe.finite = false;
        }
        r.entries.push_back(std::move(pe));
      }
    }
  }
  return r;
}

double max_abs_diff(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size()) return 1e9;
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
  return worst;
}

std::vector<double> vector_of(const Reply &r, std::size_t index) {
  return index < r.entries.size() ? r.entries[index].values : std::vector<double>{};
}

struct EvidenceCase {
  std::string id;
  std::string group;
  J input = J::object();
  J expected = J::object();
  J actual = J::object();
  bool ok = false;
};

std::vector<EvidenceCase> g_evidence;

void record_case(const std::string &group, const std::string &id, J input, J expected, J actual, bool ok) {
  EvidenceCase c;
  c.id = id;
  c.group = group;
  c.input = std::move(input);
  c.expected = std::move(expected);
  c.actual = std::move(actual);
  c.ok = ok;
  g_evidence.push_back(std::move(c));
}

J strings_json(const std::vector<std::string> &items) {
  J arr = J::array();
  for (const std::string &s : items) arr.push(J(s));
  return arr;
}

J numbers_json(const std::vector<double> &items) {
  J arr = J::array();
  for (double v : items) arr.push(J(v));
  return arr;
}

std::vector<double> latency_percentiles(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  auto at = [&](double p) {
    if (values.empty()) return 0.0;
    double position = p * static_cast<double>(values.size() - 1);
    std::size_t lo = static_cast<std::size_t>(std::floor(position));
    std::size_t hi = static_cast<std::size_t>(std::ceil(position));
    if (lo == hi) return values[lo];
    return values[lo] + (values[hi] - values[lo]) * (position - static_cast<double>(lo));
  };
  return {values.empty() ? 0.0 : values.front(), at(0.5), at(0.95), at(0.99), values.empty() ? 0.0 : values.back()};
}

long long metric_value(const std::string &metrics, const std::string &name) {
  std::size_t search_from = 0;
  for (;;) {
    const std::size_t pos = metrics.find(name, search_from);
    if (pos == std::string::npos) return -1;
    search_from = pos + name.size();
    if (pos != 0 && metrics[pos - 1] != '\n') continue;  // skip # HELP / # TYPE comment lines
    std::size_t value_at = pos + name.size();
    while (value_at < metrics.size() && (metrics[value_at] == ' ' || metrics[value_at] == '\t')) ++value_at;
    return std::atoll(metrics.c_str() + value_at);
  }
}

bool response_function_matches(const Reply &reply, const std::string &function_name, int64_t bucket_tokens,
                               int64_t dimensions) {
  return reply.function == function_name && reply.bucket_tokens == bucket_tokens && reply.dimensions == dimensions &&
         !reply.truncated;
}

const RefCase *find_case(const MultiImageReference &ref, const std::string &id) {
  for (const RefCase &c : ref.cases) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

struct HttpResponseTimed {
  HttpResult http;
  double ms = 0.0;
};

HttpResponseTimed timed_request(std::uint16_t port, const std::string &path, const std::string &body,
                                int timeout_s) {
  const auto start = std::chrono::steady_clock::now();
  HttpResult h = http_request(port, "POST", path, body, timeout_s);
  const auto end = std::chrono::steady_clock::now();
  return {std::move(h), std::chrono::duration<double, std::milli>(end - start).count()};
}

std::string popen_capture(const std::string &command) {
  std::string out;
  FILE *pipe = ::popen(command.c_str(), "r");
  if (pipe == nullptr) return out;
  char buffer[4096];
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) out += buffer;
  ::pclose(pipe);
  return out;
}

bool write_text_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
  return out.good();
}

J mrl_actual_entry(const Reply &reply, double cosine_value, double diff_value) {
  J item = J::object();
  item.set("http_status", J(static_cast<long long>(reply.status)));
  item.set("dimensions", J(reply.dimensions));
  item.set("prompt_tokens", J(reply.prompt_tokens));
  item.set("total_tokens", J(reply.total_tokens));
  item.set("function", J(reply.function));
  item.set("bucket_tokens", J(reply.bucket_tokens));
  item.set("truncated", J(reply.truncated));
  item.set("finite", J(reply.entries.size() == 1 && reply.entries[0].finite));
  item.set("l2_norm", J(reply.entries.size() == 1 ? reply.entries[0].norm : 0.0));
  item.set("cosine_vs_official", J(cosine_value));
  item.set("max_abs_diff_vs_official", J(diff_value));
  return item;
}

void run_t35_service_tests(const std::string &exe, const std::string &model_dir, const MultiImageReference &ref,
                           const std::string &reference_dir, const std::string &images_dir,
                           const std::string &temp_root) {
  const std::string home = temp_root + "/home";
  const std::string tmp = home + "/tmp";
  make_dirs(home);
  make_dirs(tmp);
  std::string cache_dir;
  if (const char *env = std::getenv("GHOSTANE_TEST_CACHE_DIR"); env != nullptr && *env != '\0') {
    cache_dir = env;
  } else {
    cache_dir = temp_root + "/cache";
  }
  make_dirs(cache_dir);

  const std::string evidence_path = [] {
    const char *env = std::getenv("GHOSTANE_T35_EVIDENCE_JSON");
    return env != nullptr ? std::string(env) : std::string();
  }();
  const std::string service_log_path = [] {
    const char *env = std::getenv("GHOSTANE_T35_SERVICE_LOG");
    return env != nullptr ? std::string(env) : std::string();
  }();

  J report = J::object();
  report.set("format", J("ghostane-t35-multi-image-evidence/1"));
  report.set("issue", J("GhostAneEmbed#47 [T35] interleaved multi-image documents"));
  report.set("tree", J("tree-612fa460725aa93b"));
  report.set("task", J("issue-47"));
  J environment = J::object();
  environment.set("exe", J(exe));
  {
    const std::string hash_output = popen_capture("/usr/bin/shasum -a 256 " + ghostane::json::quote(exe));
    std::string hash_value;
    for (const char c : hash_output) {
      if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) hash_value.push_back(c);
      else if (!hash_value.empty()) break;
    }
    environment.set("binary_sha256", J(hash_value));
  }
  environment.set("model_dir", J(model_dir));
  environment.set("reference_dir", J(reference_dir));
  environment.set("images_dir", J(images_dir));
  environment.set("cache_dir", J(cache_dir));
  environment.set("home_dir", J(home));
  environment.set("tmp_dir", J(tmp));
  environment.set("reference_model", J(ref.model_id + "@" + ref.revision));
  environment.set("cosine_min", J(ref.cosine_min));
  report.set("environment", std::move(environment));

  J service_info = J::object();
  const std::string text_baseline_body = "{\"input\":\"a plain text group\"}";
  const RefCase *plain_case = find_case(ref, "text-plain-group");
  const RefCase *interleaved_case = find_case(ref, "flat-two-image-interleaved");
  const RefCase *swapped_case = find_case(ref, "flat-two-image-swapped");
  const RefCase *regression_case = find_case(ref, "single-image-regression");
  if (plain_case == nullptr || interleaved_case == nullptr || swapped_case == nullptr || regression_case == nullptr) {
    check(false, "reference contains required core cases");
    return;
  }

  std::printf("\n[live service: warm-cache startup, lazy vision and bucket loading]\n");
  const auto startup_start = std::chrono::steady_clock::now();
  Service service = start_service(exe, model_dir, cache_dir, home, tmp, {"--metrics"});
  service_info.set("pid", J(static_cast<long long>(service.child.pid)));
  service_info.set("port", J(static_cast<long long>(service.port)));
  service_info.set("args", J("-m <model-dir> --host 127.0.0.1 --port <dynamic> --cache-dir <isolated-clone> --metrics"));
  bool saw_loading = false;
  const bool ready = wait_ready(service, 600000, &saw_loading);
  const double ready_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startup_start).count();
  check(ready, "service becomes ready from the cloned warm cache");
  service_info.set("ready", J(ready));
  service_info.set("ready_ms", J(ready_ms));
  service_info.set("loading_503_observed", J(saw_loading));
  if (!ready) {
    stop_child(service.child);
    report.set("checks_total", J(static_cast<long long>(g_checks)));
    report.set("checks_failed", J(static_cast<long long>(g_failures)));
    report.set("verdict", J("FAIL"));
    if (!evidence_path.empty()) write_text_file(evidence_path, report.dump(2) + "\n");
    return;
  }
  const HttpResult props = http_request(service.port, "GET", "/props", "", 10);
  if (!props.body.empty()) {
    std::string parse_error;
    const auto parsed = ghostane::json::parse(props.body, &parse_error);
    if (parsed) {
      J actual = J::object();
      if (const auto *mod = parsed->find("modalities")) {
        J arr = J::array();
        for (const auto &v : mod->array) arr.push(J(v.string));
        actual.set("modalities", std::move(arr));
      }
      auto scalar_j = [](const ghostane::json::Value *v) {
        if (v == nullptr) return J();
        if (v->type == ghostane::json::Value::Type::String) return J(v->string);
        if (v->type == ghostane::json::Value::Type::Boolean) return J(v->boolean);
        if (v->type == ghostane::json::Value::Type::Number) {
          return v->number_is_integer ? J(v->integer) : J(v->number);
        }
        return J();
      };
      for (const char *key : {"profile", "requested_quant", "effective_profile", "source_dtype", "compute_units",
                              "function", "bucket_tokens", "context_length", "max_context_length"}) {
        actual.set(key, scalar_j(parsed->find(key)));
      }
      report.set("props", std::move(actual));
    }
  }
  std::printf("\n[official reference cases: flat interleaved multi-image documents and length buckets]\n");
  std::map<std::string, Reply> primary_replies;
  for (const RefCase &c : ref.cases) {
    const bool is_bucket = c.id.rfind("bucket-", 0) == 0;
    const std::vector<int64_t> dims = is_bucket ? std::vector<int64_t>{768}
                                                : std::vector<int64_t>{768, 128, 256, 512};
    J actual = J::object();
    J mrl = J::object();
    bool all_ok = true;
    int64_t primary_usage = -1;
    for (const int64_t dim : dims) {
      const std::string body = json_body_for_flat(c, images_dir, dim, false, false);
      const HttpResponseTimed timed = timed_request(service.port, "/v1/embeddings", body, 900);
      const Reply reply = parse_reply(timed.http);
      const std::vector<double> values = vector_of(reply, 0);
      const auto ref_it = c.mrl.find(dim);
      if (ref_it == c.mrl.end()) {
        all_ok = false;
        continue;
      }
      const double cos = cosine(values, ref_it->second);
      const double diff = max_abs_diff(values, ref_it->second);
      const bool ok = reply.status == 200 && reply.json_ok && !reply.has_error && reply.has_data &&
                      reply.entries.size() == 1 && reply.entries[0].index == 0 && reply.entries[0].object_ok &&
                      reply.entries[0].finite && values.size() == static_cast<std::size_t>(dim) &&
                      reply.dimensions == dim && std::fabs(reply.entries[0].norm - 1.0) <= 0.005 &&
                      reply.prompt_tokens == c.token_count && reply.total_tokens == c.token_count &&
                      cos >= ref.cosine_min && reply.function == c.expected_function &&
                      reply.bucket_tokens == c.expected_bucket_tokens && !reply.truncated &&
                      reply.original_tokens == c.token_count;
      all_ok = all_ok && ok;
      if (dim == 768) {
        primary_usage = reply.prompt_tokens;
        primary_replies[c.id] = reply;
        J actual_full = mrl_actual_entry(reply, cos, diff);
        actual_full.set("elapsed_ms", J(timed.ms));
        actual.set("mrl_768", std::move(actual_full));
        actual.set("all_finite", J(reply.entries.size() == 1 && reply.entries[0].finite));
        actual.set("l2_norm", J(reply.entries.size() == 1 ? reply.entries[0].norm : 0.0));
      } else {
        J m = J::object();
        m.set("http_status", J(static_cast<long long>(reply.status)));
        m.set("dimensions", J(reply.dimensions));
        m.set("prompt_tokens", J(reply.prompt_tokens));
        m.set("total_tokens", J(reply.total_tokens));
        m.set("finite", J(reply.entries.size() == 1 && reply.entries[0].finite));
        m.set("l2_norm", J(reply.entries.size() == 1 ? reply.entries[0].norm : 0.0));
        m.set("cosine_vs_official", J(cos));
        m.set("max_abs_diff_vs_official", J(diff));
        m.set("index_signature_ok", J(true));
        mrl.set(std::to_string(dim), std::move(m));
      }
      if (!ok) {
        std::printf("FAIL %s dim=%lld status=%d tokens=%lld/%lld function=%s/%s bucket=%lld/%lld cos=%.9f\n",
                    c.id.c_str(), static_cast<long long>(dim), reply.status, reply.prompt_tokens,
                    static_cast<long long>(c.token_count), reply.function.c_str(), c.expected_function.c_str(),
                    static_cast<long long>(reply.bucket_tokens), static_cast<long long>(c.expected_bucket_tokens), cos);
      }
    }
    check(all_ok, c.id + ": official FP32 cosine >= 0.999, expected bucket/function/usage/MRL dimensions and unit norm all correct");
    actual.set("mrl", std::move(mrl));
    J input = J::object();
    input.set("case_id", J(c.id));
    input.set("kind", J(c.kind));
    input.set("request_body", J(json_body_for_flat(c, images_dir, 0, false, false)));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("token_count", J(c.token_count));
    expected.set("soft_tokens", numbers_json([&] {
                   std::vector<double> v;
                   for (int64_t s : c.soft_tokens) v.push_back(static_cast<double>(s));
                   return v;
                 }()));
    expected.set("function", J(c.expected_function));
    expected.set("bucket_tokens", J(c.expected_bucket_tokens));
    expected.set("dimensions_tested", numbers_json([&] {
                   std::vector<double> v;
                   for (int64_t d : dims) v.push_back(static_cast<double>(d));
                   return v;
                 }()));
    expected.set("cosine_min", J(ref.cosine_min));
    expected.set("usage_prompt_equals_total_equals_token_count", J(true));
    actual.set("primary_prompt_tokens", J(primary_usage));
    record_case(is_bucket ? "length-buckets" : "interleaved-official-reference", c.id, std::move(input),
                std::move(expected), std::move(actual), all_ok);
  }

  std::printf("\n[data URI: two interleaved images from data:image/...;base64]\n");
  {
    const Reply &baseline = primary_replies[interleaved_case->id];
    const std::string uri_body = json_body_for_flat(*interleaved_case, images_dir, 0, true, false);
    const HttpResponseTimed timed = timed_request(service.port, "/v1/embeddings", uri_body, 900);
    const Reply reply = parse_reply(timed.http);
    const double cos = reply.entries.size() == 1 ? cosine(reply.entries[0].values, interleaved_case->mrl.at(768)) : -2.0;
    const double diff = reply.entries.size() == 1 ? max_abs_diff(reply.entries[0].values, vector_of(baseline, 0)) : 1e9;
    const bool ok = reply.status == 200 && reply.entries.size() == 1 && reply.prompt_tokens == 531 && diff <= 1e-9 &&
                    cos >= ref.cosine_min;
    check(ok, "two interleaved data URI images match the path-request vector and official reference");
    J input = J::object();
    input.set("parts", J("[{\"text\":\"before\"},{\"image\":\"data:image/png;base64,...\"},{\"text\":\"middle\"},{\"image\":\"data:image/jpeg;base64,...\"},{\"text\":\"after\"}]"));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("prompt_tokens", J(531LL));
    expected.set("max_abs_diff_vs_local_path", J(0.0));
    expected.set("cosine_min", J(ref.cosine_min));
    J actual = mrl_actual_entry(reply, cos, diff);
    actual.set("elapsed_ms", J(timed.ms));
    record_case("data-uri-and-recovery", "flat-two-image-data-uri", std::move(input), std::move(expected),
                std::move(actual), ok);
  }

  std::printf("\n[messages: content-ordered text+image segments and multi-group batch]\n");
  for (const RefCase *c : {interleaved_case, swapped_case}) {
    const Reply &baseline = primary_replies[c->id];
    const std::string body = messages_single_body(*c, images_dir, 0, false, true);
    const HttpResponseTimed timed = timed_request(service.port, "/v1/embeddings", body, 900);
    const Reply reply = parse_reply(timed.http);
    const double cos = reply.entries.size() == 1 ? cosine(reply.entries[0].values, c->mrl.at(768)) : -2.0;
    const double diff = reply.entries.size() == 1 ? max_abs_diff(reply.entries[0].values, vector_of(baseline, 0)) : 1e9;
    const bool ok = reply.status == 200 && reply.entries.size() == 1 && reply.entries[0].index == 0 &&
                    reply.entries[0].finite && response_function_matches(reply, c->expected_function, c->expected_bucket_tokens, 768) &&
                    reply.prompt_tokens == c->token_count && reply.total_tokens == c->token_count && cos >= ref.cosine_min &&
                    diff <= 1e-9;
    check(ok, c->id + ": messages text+image content order returns one vector matching flat input and official FP32");
    J input = J::object();
    input.set("case_id", J(c->id));
    input.set("request_body", J(body));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("samples", J(1LL));
    expected.set("prompt_tokens", J(c->token_count));
    expected.set("function", J(c->expected_function));
    expected.set("cosine_min", J(ref.cosine_min));
    expected.set("max_abs_diff_vs_flat", J(0.0));
    J actual = mrl_actual_entry(reply, cos, diff);
    actual.set("sample_count", J(static_cast<long long>(reply.entries.size())));
    actual.set("index", J(reply.entries.empty() ? -1LL : reply.entries[0].index));
    actual.set("elapsed_ms", J(timed.ms));
    record_case("messages-interleaved", c->id + "-messages", std::move(input), std::move(expected), std::move(actual), ok);
  }
  {
    const std::vector<const RefCase *> groups = {interleaved_case, plain_case, swapped_case};
    const std::string body = messages_batch_body(groups, images_dir, 0);
    const HttpResponseTimed timed = timed_request(service.port, "/v1/embeddings", body, 900);
    const Reply reply = parse_reply(timed.http);
    bool ok = reply.status == 200 && reply.json_ok && reply.entries.size() == 3 && reply.prompt_tokens == 1068 &&
              reply.total_tokens == 1068;
    J vectors = J::object();
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("samples", J(3LL));
    expected.set("data_indices", J("[0,1,2]"));
    expected.set("usage_prompt_tokens", J(1068LL));
    expected.set("group0", J("flat-two-image-interleaved"));
    expected.set("group1", J("text-plain-group"));
    expected.set("group2", J("flat-two-image-swapped"));
    expected.set("cosine_min", J(ref.cosine_min));
    for (std::size_t i = 0; i < groups.size(); ++i) {
      const RefCase &c = *groups[i];
      const bool entry_ok = i < reply.entries.size() && reply.entries[i].index == static_cast<int64_t>(i) &&
                            reply.entries[i].object_ok && reply.entries[i].finite &&
                            reply.entries[i].values.size() == 768;
      if (!entry_ok) {
        ok = false;
        continue;
      }
      const double cos = cosine(reply.entries[i].values, c.mrl.at(768));
      const double diff = max_abs_diff(reply.entries[i].values, vector_of(primary_replies[c.id], 0));
      const bool group_ok = cos >= ref.cosine_min && diff <= 1e-9;
      ok = ok && group_ok;
      J v = J::object();
      v.set("index", J(static_cast<long long>(i)));
      v.set("reference_case", J(c.id));
      v.set("finite", J(reply.entries[i].finite));
      v.set("l2_norm", J(reply.entries[i].norm));
      v.set("cosine_vs_official", J(cos));
      v.set("max_abs_diff_vs_standalone", J(diff));
      vectors.set("group" + std::to_string(i), std::move(v));
    }
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(reply.status)));
    actual.set("sample_count", J(static_cast<long long>(reply.entries.size())));
    actual.set("prompt_tokens", J(reply.prompt_tokens));
    actual.set("total_tokens", J(reply.total_tokens));
    actual.set("groups", std::move(vectors));
    actual.set("elapsed_ms", J(timed.ms));
    check(ok, "multi-group messages returns three indexed vectors: interleaved, text-only, swapped images in order");
    J input = J::object();
    input.set("groups", J("[flat-two-image-interleaved(interleaved user content), text-only user content, flat-two-image-swapped(interleaved user content)]"));
    input.set("request_body", J(body));
    record_case("messages-batch", "messages-batch-interleaved-text-swapped-three-groups", std::move(input),
                std::move(expected), std::move(actual), ok);
  }

  std::printf("\n[mixed flat batch: image-text objects and plain text samples in one ordered batch]\n");
  {
    const std::string jpg = image_path_for(images_dir, regression_case->image_files.front());
    const std::string body = "{\"input\":[\"a plain text group\",{\"text\":\"regression caption\",\"image\":" +
                             ghostane::json::quote(jpg) + "},\"a plain text group\"]}";
    const HttpResponseTimed timed = timed_request(service.port, "/v1/embeddings", body, 900);
    const Reply reply = parse_reply(timed.http);
    const std::vector<const RefCase *> expected_cases = {plain_case, regression_case, plain_case};
    bool ok = reply.status == 200 && reply.entries.size() == 3 && reply.prompt_tokens == 283 && reply.total_tokens == 283;
    J vectors = J::object();
    for (std::size_t i = 0; i < expected_cases.size(); ++i) {
      const RefCase &c = *expected_cases[i];
      if (i >= reply.entries.size() || reply.entries[i].index != static_cast<int64_t>(i) ||
          !reply.entries[i].object_ok || !reply.entries[i].finite || reply.entries[i].values.size() != 768) {
        ok = false;
        continue;
      }
      const double cos = cosine(reply.entries[i].values, c.mrl.at(768));
      const double diff = max_abs_diff(reply.entries[i].values, vector_of(primary_replies[c.id], 0));
      ok = ok && cos >= ref.cosine_min && diff <= 1e-9;
      J v = J::object();
      v.set("index", J(static_cast<long long>(i)));
      v.set("reference_case", J(c.id));
      v.set("finite", J(reply.entries[i].finite));
      v.set("l2_norm", J(reply.entries[i].norm));
      v.set("cosine_vs_official", J(cos));
      v.set("max_abs_diff_vs_standalone", J(diff));
      vectors.set("index" + std::to_string(i), std::move(v));
    }
    check(ok, "mixed flat batch returns one vector per entry: text, image+text, text, in exact order with official cosines");
    J input = J::object();
    input.set("request_body", J(body));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("samples", J(3LL));
    expected.set("data_indices", J("[0,1,2]"));
    expected.set("usage_prompt_tokens", J(283LL));
    expected.set("entries", J("[text-plain-group, single-image-regression, text-plain-group]"));
    expected.set("cosine_min", J(ref.cosine_min));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(reply.status)));
    actual.set("sample_count", J(static_cast<long long>(reply.entries.size())));
    actual.set("prompt_tokens", J(reply.prompt_tokens));
    actual.set("total_tokens", J(reply.total_tokens));
    actual.set("entries", std::move(vectors));
    actual.set("elapsed_ms", J(timed.ms));
    record_case("mixed-flat-batch", "flat-mixed-batch-text-image-text", std::move(input), std::move(expected),
                std::move(actual), ok);
  }
  {
    const std::string body = "{\"input\":[{\"text\":\"a plain text group\"},{\"text\":\"a plain text group\"}]}";
    const HttpResponseTimed timed = timed_request(service.port, "/v1/embeddings", body, 300);
    const Reply reply = parse_reply(timed.http);
    bool ok = reply.status == 200 && reply.entries.size() == 2 && reply.prompt_tokens == 12 && reply.total_tokens == 12;
    for (std::size_t i = 0; i < reply.entries.size() && i < 2; ++i) {
      const double cos = cosine(reply.entries[i].values, plain_case->mrl.at(768));
      ok = ok && reply.entries[i].index == static_cast<int64_t>(i) && reply.entries[i].object_ok &&
           reply.entries[i].finite && reply.entries[i].norm > 0.999 && cos >= ref.cosine_min;
    }
    check(ok, "all-text flat object array returns two ordered text vectors with official cosine");
    J input = J::object();
    input.set("request_body", J(body));
    J expected = J::object();
    expected.set("http_status", J(200LL));
    expected.set("samples", J(2LL));
    expected.set("usage_prompt_tokens", J(12LL));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(reply.status)));
    actual.set("sample_count", J(static_cast<long long>(reply.entries.size())));
    actual.set("prompt_tokens", J(reply.prompt_tokens));
    record_case("mixed-flat-batch", "all-text-flat-object-batch", std::move(input), std::move(expected),
                std::move(actual), ok);
  }

  const std::string baseline_body = json_body_for_flat(*interleaved_case, images_dir, 0, false, false);
  const Reply &baseline_reply = primary_replies[interleaved_case->id];
  std::printf("\n[rejections: remote URLs, malformed interleaving, unsupported parts, overflow, recovery]\n");
  auto expect_rejection = [&](const std::string &id, const std::string &body, const std::vector<std::string> &needles,
                              int timeout_s) {
    const HttpResponseTimed timed = timed_request(service.port, "/v1/embeddings", body, timeout_s);
    const Reply reply = parse_reply(timed.http);
    bool ok = reply.status == 400 && reply.json_ok && reply.has_error && !reply.has_data;
    for (const std::string &needle : needles) ok = ok && has(reply.error, needle);
    const HttpResult rec_http = http_request(service.port, "POST", "/v1/embeddings", baseline_body, 300);
    const Reply rec = parse_reply(rec_http);
    const bool recovered = rec.status == 200 && rec.entries.size() == 1 &&
                           max_abs_diff(vector_of(rec, 0), vector_of(baseline_reply, 0)) <= 1e-9 && rec.raw == baseline_reply.raw;
    ok = ok && recovered;
    check(ok, id + ": rejected HTTP 400 with expected diagnostic and no data; valid request recovers byte-identically");
    J input = J::object();
    input.set("request_body", J(body));
    J expected = J::object();
    expected.set("http_status", J(400LL));
    expected.set("error_contains", strings_json(needles));
    expected.set("no_data_field", J(true));
    expected.set("recovery_http_status", J(200LL));
    expected.set("recovery_byte_identical_to_baseline", J(true));
    J actual = J::object();
    actual.set("http_status", J(static_cast<long long>(reply.status)));
    actual.set("error", J(reply.error));
    actual.set("has_data", J(reply.has_data));
    actual.set("elapsed_ms", J(timed.ms));
    actual.set("recovery_http_status", J(static_cast<long long>(rec.status)));
    actual.set("recovery_byte_identical_to_baseline", J(rec.raw == baseline_reply.raw));
    record_case("rejections-and-recovery", id, std::move(input), std::move(expected), std::move(actual), ok);
  };
  const std::string path_a = image_path_for(images_dir, interleaved_case->image_files[0]);
  const std::string path_b = image_path_for(images_dir, interleaved_case->image_files[1]);
  expect_rejection("remote-url-ordered-multi-image",
                   "{\"input\":[{\"text\":\"x\"},{\"image\":\"https://example.com/a.png\"},{\"image\":" +
                       ghostane::json::quote(path_b) + "}]}",
                   {"remote", "never downloads"}, 30);
  expect_rejection("remote-url-messages-image",
                   "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"x\"},{\"type\":\"image\",\"image\":\"http://example.com/a.png\"}]}]}",
                   {"remote", "never downloads"}, 30);
  expect_rejection("remote-url-messages-image-url",
                   "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.com/a.png\"}}]}]}",
                   {"remote", "never downloads"}, 30);
  expect_rejection("missing-second-image",
                   "{\"input\":[{\"text\":\"x\"},{\"image\":" + ghostane::json::quote(path_a) +
                       "},{\"image\":\"/tmp/ghostane-t35-missing.png\"}]}",
                   {"image input rejected", "image at index 1", "not found"}, 300);
  expect_rejection("corrupt-second-data-uri",
                   "{\"input\":[{\"image\":" + ghostane::json::quote(path_a) +
                       "},{\"image\":\"data:image/png;base64,bm90IGFuIGltYWdl\"}]}",
                   {"image input rejected", "image at index 1"}, 300);
  expect_rejection("explicit-placeholder-count-mismatch-flat",
                   "{\"input\":[{\"text\":\"only one <|image|>\"},{\"image\":" + ghostane::json::quote(path_a) +
                       "},{\"image\":" + ghostane::json::quote(path_b) + "}]}",
                   {"placeholder", "1", "2"}, 30);
  expect_rejection("explicit-placeholder-count-mismatch-messages",
                   "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"only one <|image|>\"},{\"type\":\"image\",\"image\":" +
                       ghostane::json::quote(path_a) + "},{\"type\":\"image\",\"image\":" + ghostane::json::quote(path_b) + "}]}]}",
                   {"placeholder", "1", "2"}, 30);
  expect_rejection("messages-audio-part-unsupported",
                   R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"}]}]})",
                   {"unsupported content part type 'audio'"}, 30);
  expect_rejection("messages-video-part-unsupported",
                   R"({"messages":[{"role":"user","content":[{"type":"video","video":"/tmp/a.mp4"}]}]})",
                   {"unsupported content part type 'video'"}, 30);
  expect_rejection("messages-image-missing-source",
                   R"({"messages":[{"role":"user","content":[{"type":"image"}]}]})", {"image", "requires"}, 30);
  expect_rejection("task-prefix-on-multi-image",
                   "{\"input\":[{\"text\":\"x\"},{\"image\":" + ghostane::json::quote(path_a) + "},{\"image\":" +
                       ghostane::json::quote(path_b) + "}],\"input_type\":\"query\"}",
                   {"text-only"}, 30);
  expect_rejection("prompt-name-on-messages-image",
                   "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"image\":" +
                       ghostane::json::quote(path_a) + "}]}],\"prompt_name\":\"STS\"}",
                   {"text-only"}, 30);
  expect_rejection("mixed-batch-malformed-object",
                   "{\"input\":[\"a plain text group\",{\"image\":42},\"tail\"]}",
                   {"batch element at index 1", "image"}, 30);
  expect_rejection("mixed-batch-remote-url",
                   "{\"input\":[\"a plain text group\",{\"image\":\"https://example.com/a.png\"},\"tail\"]}",
                   {"remote", "never downloads"}, 30);
  expect_rejection("mixed-batch-task-prefix",
                   "{\"input\":[\"a plain text group\",{\"image\":" + ghostane::json::quote(path_a) +
                       "},\"tail\"],\"input_type\":\"query\"}",
                   {"text-only"}, 30);
  {
    const std::string overflow_body = "[{\"text\":" + ghostane::json::quote(ref.overflow.prompt) + "}";
    std::string full = "{\"input\":" + overflow_body;
    for (const std::string &rel : ref.overflow.image_files) {
      full += ",{\"image\":" + ghostane::json::quote(image_path_for(images_dir, rel)) + "}";
    }
    full += "]}";
    expect_rejection("overflow-8302-evaluated-tokens", full,
                     {"too long", std::to_string(ref.overflow.token_count), "8192"}, 300);
  }

  std::printf("\n[performance: warm multi-image short requests and multi-group batch]\n");
  // Warm the image/text buckets with a few short requests.
  for (int i = 0; i < 3; ++i) {
    (void)http_request(service.port, "POST", "/v1/embeddings", baseline_body, 900);
  }
  const std::vector<const RefCase *> perf_groups = {interleaved_case, plain_case, swapped_case};
  const std::string perf_batch_body = messages_batch_body(perf_groups, images_dir, 0);
  for (int i = 0; i < 2; ++i) {
    (void)http_request(service.port, "POST", "/v1/embeddings", perf_batch_body, 900);
  }
  const std::string metrics_before = http_request(service.port, "GET", "/metrics", "", 10).body;
  const long long before_200 = metric_value(metrics_before, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"} ");
  const long long before_prompt = metric_value(metrics_before, "ghostane_embedding_prompt_tokens_total ");
  const long long before_total = metric_value(metrics_before, "ghostane_embedding_total_tokens_total ");
  struct MemorySampler {
    std::atomic<bool> stop{false};
    std::atomic<long long> samples{0};
    std::atomic<long long> peak_rss{0};
    std::atomic<long long> peak_footprint{0};
    std::thread thread;
  } memory;
  const pid_t child_pid = service.child.pid;
  memory.thread = std::thread([&memory, child_pid] {
    while (!memory.stop.load()) {
      rusage_info_v0 info{};
      if (proc_pid_rusage(child_pid, RUSAGE_INFO_V0, reinterpret_cast<rusage_info_t *>(&info)) == 0) {
        memory.samples.fetch_add(1);
        memory.peak_rss.store(std::max(memory.peak_rss.load(), static_cast<long long>(info.ri_resident_size)));
        memory.peak_footprint.store(std::max(memory.peak_footprint.load(), static_cast<long long>(info.ri_phys_footprint)));
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });
  J perf = J::object();
  perf.set("conditions", J("single warm-cache ghost-ane-embed process on the same host; sequential HTTP/1.1 client, one fresh connection per request; latency is full HTTP round trip including loopback, JSON and MRL normalization; percentiles linear interpolation p*(n-1); descriptive single-run observations"));
  std::vector<double> short_latencies;
  int short_ok = 0;
  long long short_tokens = 0;
  for (int i = 0; i < 20; ++i) {
    const HttpResponseTimed timed = timed_request(service.port, "/v1/embeddings", baseline_body, 900);
    const Reply reply = parse_reply(timed.http);
    short_latencies.push_back(timed.ms);
    if (reply.status == 200 && reply.entries.size() == 1 && reply.prompt_tokens == 531) {
      ++short_ok;
      short_tokens += reply.prompt_tokens;
    }
  }
  {
    const std::vector<double> pct = latency_percentiles(short_latencies);
    const double wall_ms = [&] {
      double sum = 0.0;
      for (double v : short_latencies) sum += v;
      return sum;
    }();
    const double seconds = wall_ms / 1000.0;
    J s = J::object();
    s.set("id", J("short-two-image-interleaved"));
    s.set("requests", J(20LL));
    s.set("vectors_expected", J(20LL));
    s.set("tokens_expected", J(10620LL));
    s.set("requests_ok", J(static_cast<long long>(short_ok)));
    s.set("vectors_actual", J(static_cast<long long>(short_ok)));
    s.set("tokens_actual", J(short_tokens));
    s.set("latency_min_ms", J(pct[0]));
    s.set("latency_p50_ms", J(pct[1]));
    s.set("latency_p95_ms", J(pct[2]));
    s.set("latency_p99_ms", J(pct[3]));
    s.set("latency_max_ms", J(pct[4]));
    s.set("effective_vectors_per_s", J(seconds > 0 ? static_cast<double>(short_ok) / seconds : 0.0));
    s.set("effective_tokens_per_s", J(seconds > 0 ? static_cast<double>(short_tokens) / seconds : 0.0));
    s.set("raw_latency_ms", numbers_json(short_latencies));
    perf.set("short_two_image", std::move(s));
    check(short_ok == 20 && short_tokens == 10620, "20 warm short two-image requests all return 200 with 531 tokens each");
  }
  std::vector<double> batch_latencies;
  int batch_ok = 0;
  long long batch_tokens = 0;
  long long batch_vectors = 0;
  std::string ioreg_balancer;
  std::string ioreg_ane;
  for (int i = 0; i < 10; ++i) {
    const HttpResponseTimed timed = timed_request(service.port, "/v1/embeddings", perf_batch_body, 900);
    const Reply reply = parse_reply(timed.http);
    batch_latencies.push_back(timed.ms);
    if (reply.status == 200 && reply.entries.size() == 3 && reply.prompt_tokens == 1068) {
      ++batch_ok;
      batch_vectors += static_cast<long long>(reply.entries.size());
      batch_tokens += reply.prompt_tokens;
    }
    if (i == 4) {
      ioreg_balancer = popen_capture("/usr/sbin/ioreg -l -w0 -r -c H1xANELoadBalancer");
      ioreg_ane = popen_capture("/usr/sbin/ioreg -l -w0 -r -c H11ANEIn");
    }
  }
  {
    const std::vector<double> pct = latency_percentiles(batch_latencies);
    double wall_ms = 0.0;
    for (double v : batch_latencies) wall_ms += v;
    const double seconds = wall_ms / 1000.0;
    J s = J::object();
    s.set("id", J("multi-group-messages-two-image-interleaved-plus-text"));
    s.set("requests", J(10LL));
    s.set("groups_per_request", J(3LL));
    s.set("vectors_expected", J(30LL));
    s.set("tokens_expected", J(10680LL));
    s.set("requests_ok", J(static_cast<long long>(batch_ok)));
    s.set("vectors_actual", J(batch_vectors));
    s.set("tokens_actual", J(batch_tokens));
    s.set("latency_min_ms", J(pct[0]));
    s.set("latency_p50_ms", J(pct[1]));
    s.set("latency_p95_ms", J(pct[2]));
    s.set("latency_p99_ms", J(pct[3]));
    s.set("latency_max_ms", J(pct[4]));
    s.set("effective_vectors_per_s", J(seconds > 0 ? static_cast<double>(batch_vectors) / seconds : 0.0));
    s.set("effective_tokens_per_s", J(seconds > 0 ? static_cast<double>(batch_tokens) / seconds : 0.0));
    s.set("raw_latency_ms", numbers_json(batch_latencies));
    perf.set("multi_group_batch", std::move(s));
    check(batch_ok == 10 && batch_vectors == 30 && batch_tokens == 10680,
          "10 warm multi-group batch requests return 30 vectors and 10680 tokens");
  }
  memory.stop.store(true);
  memory.thread.join();
  {
    J m = J::object();
    m.set("method", J("external libproc proc_pid_rusage(RUSAGE_INFO_V0), sampled every 10 ms while the timed workload ran"));
    m.set("samples", J(memory.samples.load()));
    m.set("peak_rss_bytes", J(memory.peak_rss.load()));
    m.set("peak_physical_footprint_bytes", J(memory.peak_footprint.load()));
    m.set("note", J("observed sampled peak for the child process; not a hard bound"));
    report.set("memory_observation", std::move(m));
  }
  {
    const std::string ioreg_balancer_path = [] {
      const char *env = std::getenv("GHOSTANE_T35_IOREG_BALANCER");
      return env != nullptr ? std::string(env) : std::string();
    }();
    const std::string ioreg_ane_path = [] {
      const char *env = std::getenv("GHOSTANE_T35_IOREG_ANE");
      return env != nullptr ? std::string(env) : std::string();
    }();
    if (!ioreg_balancer_path.empty()) write_text_file(ioreg_balancer_path, ioreg_balancer);
    if (!ioreg_ane_path.empty()) write_text_file(ioreg_ane_path, ioreg_ane);
    const std::string pid_needle = "pid " + std::to_string(child_pid) + ", ghost-ane-embed";
    const bool attributed = has(ioreg_balancer, pid_needle);
    const bool ane_arch = has(ioreg_ane, "ANEDevicePropertyTypeANEArchitectureTypeStr");
    J hw = J::object();
    hw.set("collection", J("external ioreg snapshots taken during the timed multi-group batch workload"));
    hw.set("pid", J(static_cast<long long>(child_pid)));
    hw.set("h1xaneloadbalancer_creator_needle", J(pid_needle));
    hw.set("h1xaneloadbalancer_attributed_to_service_pid", J(attributed));
    hw.set("h11anein_snapshot_bytes", J(static_cast<long long>(ioreg_ane.size())));
    hw.set("h11anein_has_ane_architecture", J(ane_arch));
    hw.set("h1xaneloadbalancer_output", J(ioreg_balancer_path));
    hw.set("h11anein_output", J(ioreg_ane_path));
    report.set("hardware_observation", std::move(hw));
    check(attributed, "external ioreg H1xANELoadBalancer attributes an ANE client to the live ghost-ane-embed pid");
  }
  {
    const std::string metrics_after = http_request(service.port, "GET", "/metrics", "", 10).body;
    const long long after_200 = metric_value(metrics_after, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"} ");
    const long long after_prompt = metric_value(metrics_after, "ghostane_embedding_prompt_tokens_total ");
    const long long after_total = metric_value(metrics_after, "ghostane_embedding_total_tokens_total ");
    const long long delta_200 = after_200 - before_200;
    const long long delta_prompt = after_prompt - before_prompt;
    const long long delta_total = after_total - before_total;
    J rec = J::object();
    rec.set("before_http_200", J(before_200));
    rec.set("after_http_200", J(after_200));
    rec.set("delta_http_200", J(delta_200));
    rec.set("expected_delta_http_200", J(30LL));
    rec.set("delta_prompt_tokens", J(delta_prompt));
    rec.set("expected_delta_prompt_tokens", J(21300LL));
    rec.set("delta_total_tokens", J(delta_total));
    rec.set("expected_delta_total_tokens", J(21300LL));
    perf.set("metrics_reconciliation", std::move(rec));
    check(delta_200 == 30 && delta_prompt == 21300 && delta_total == 21300,
          "Prometheus deltas reconcile exact 30 HTTP 200 embedding requests and 21300 prompt/total tokens");
  }
  report.set("performance", std::move(perf));
  const int primary_status = stop_child(service.child);
  const bool primary_clean = exited_ok(primary_status);
  check(primary_clean, "vision-enabled service shuts down cleanly with exit code 0 on SIGTERM");
  const std::string primary_log = read_file(service.child.output_path);
  if (!service_log_path.empty()) write_text_file(service_log_path, primary_log);
  ::unlink(service.child.output_path.c_str());
  {
    std::stringstream lines(primary_log);
    std::string line;
    J startup = J::array();
    J loads = J::array();
    while (std::getline(lines, line)) {
      for (const char *needle : {"listening on", "embedding engine ready", "coreml cache decision=", "compute plan:",
                                 "gemma vision tower:", "gemma audio tower:", "gemma text context:", "ane quant:"}) {
        if (line.find(needle) != std::string::npos) {
          startup.push(J(line));
          break;
        }
      }
      for (const char *needle : {"gemma vision tower ready:", "gemma text bucket lazy-loaded:", "compute plan: function=vision_",
                                 "compute plan: function=embed_512", "compute plan: function=embed_768",
                                 "compute plan: function=embed_1024", "compute plan: function=embed_1280",
                                 "compute plan: function=winp", "compute plan: function=winl", "gemma image encode:"}) {
        if (line.find(needle) != std::string::npos) {
          loads.push(J(line));
          break;
        }
      }
    }
    service_info.set("startup_and_props_log_lines", std::move(startup));
    service_info.set("lazy_load_bucket_and_encode_log_lines", std::move(loads));
    service_info.set("service_log_lines", J(static_cast<long long>(std::count(primary_log.begin(), primary_log.end(), '\n'))));
    service_info.set("vision_loaded_lazily_from_cloned_cache",
                     J(has(primary_log, "gemma vision tower ready: state=lazy-loaded function=vision_280") &&
                       has(primary_log, "coreml cache decision=hit")));
    service_info.set("shutdown_exit_code", J(primary_clean ? 0LL : static_cast<long long>(WEXITSTATUS(primary_status))));
  }

  std::printf("\n[missing vision tower: text-only startup, 501 for image interleaving, remote still 400]\n");
  std::string text_only_dir;
  const bool prepared = prepare_text_only_model(model_dir, temp_root, cache_dir, &text_only_dir);
  check(prepared, "text-only model directory and matching cache entry prepared outside the read-only source");
  if (prepared) {
    Service text_only = start_service(exe, text_only_dir, cache_dir, home, tmp, {});
    const std::string text_log_path = text_only.child.output_path;
    bool loading_seen = false;
    const bool text_ready = wait_ready(text_only, 600000, &loading_seen);
    check(text_ready, "text-only service becomes ready without vision resources");
    if (text_ready) {
      const HttpResult text_plain = http_request(text_only.port, "POST", "/v1/embeddings", text_baseline_body, 300);
      const Reply plain_reply = parse_reply(text_plain);
      check(plain_reply.status == 200 && plain_reply.entries.size() == 1 && plain_reply.prompt_tokens == 6,
            "plain text request remains available without vision resources");
      const std::string two_image_body = json_body_for_flat(*interleaved_case, images_dir, 0, false, false);
      const HttpResult image_reply = http_request(text_only.port, "POST", "/v1/embeddings", two_image_body, 60);
      const Reply parsed_image = parse_reply(image_reply);
      const bool image_ok = parsed_image.status == 501 && parsed_image.has_error &&
                            has(parsed_image.error, "vision resources") && has(parsed_image.error, "text-only") &&
                            !parsed_image.has_data;
      check(image_ok, "multi-image interleaved request without a vision tower returns explicit HTTP 501");
      const std::string msg_body = messages_single_body(*interleaved_case, images_dir, 0, false, false);
      const HttpResult msg_reply = http_request(text_only.port, "POST", "/v1/embeddings", msg_body, 60);
      const Reply parsed_msg = parse_reply(msg_reply);
      const bool msg_ok = parsed_msg.status == 501 && parsed_msg.has_error && has(parsed_msg.error, "vision resources") &&
                          has(parsed_msg.error, "text-only") && !parsed_msg.has_data;
      check(msg_ok, "messages interleaved images without a vision tower returns explicit HTTP 501");
      const HttpResult remote_reply = http_request(
          text_only.port, "POST", "/v1/embeddings",
          "{\"input\":[{\"image\":\"https://example.com/a.png\"},{\"image\":" + ghostane::json::quote(path_b) + "}]}", 30);
      const Reply parsed_remote = parse_reply(remote_reply);
      const bool remote_ok = parsed_remote.status == 400 && parsed_remote.has_error &&
                             has(parsed_remote.error, "remote") && has(parsed_remote.error, "never downloads") &&
                             !parsed_remote.has_data;
      check(remote_ok, "remote image URL still rejected HTTP 400 before missing-vision capability check");
      const HttpResult recover = http_request(text_only.port, "POST", "/v1/embeddings", text_baseline_body, 300);
      check(recover.status == 200 && recover.body == text_plain.body, "plain text response recovers byte-identically after 501/400");
      J input = J::object();
      input.set("model_dir", J(text_only_dir));
      input.set("two_image_request", J(two_image_body));
      input.set("messages_request", J(msg_body));
      J expected = J::object();
      expected.set("text_only_startup", J(true));
      expected.set("multi_image_http_status", J(501LL));
      expected.set("messages_image_http_status", J(501LL));
      expected.set("remote_url_http_status", J(400LL));
      J actual = J::object();
      actual.set("text_only_startup", J(true));
      actual.set("plain_text_http_status", J(static_cast<long long>(plain_reply.status)));
      actual.set("multi_image_http_status", J(static_cast<long long>(parsed_image.status)));
      actual.set("multi_image_error", J(parsed_image.error));
      actual.set("messages_image_http_status", J(static_cast<long long>(parsed_msg.status)));
      actual.set("messages_image_error", J(parsed_msg.error));
      actual.set("remote_url_http_status", J(static_cast<long long>(parsed_remote.status)));
      actual.set("recovery_byte_identical", J(recover.body == text_plain.body));
      record_case("missing-vision", "no-vision-tower-501-and-remote-400", std::move(input), std::move(expected),
                  std::move(actual), image_ok && msg_ok && remote_ok && recover.body == text_plain.body);
      const int text_status = stop_child(text_only.child);
      check(exited_ok(text_status), "text-only service shuts down cleanly with exit code 0 on SIGTERM");
      const std::string text_log = read_file(text_log_path);
      service_info.set("text_only_startup_declares_unavailable",
                       J(has(text_log, "gemma vision tower: state=unavailable available=no") &&
                         has(text_log, "modalities=[text]") && !has(text_log, "gemma vision tower lazy load requested")));
      check(has(text_log, "gemma vision tower: state=unavailable available=no") &&
                !has(text_log, "gemma vision tower lazy load requested"),
            "text-only startup declares vision unavailable and never attempts a lazy vision load");
    } else {
      stop_child(text_only.child);
    }
    ::unlink(text_log_path.c_str());
  }
  report.set("service", std::move(service_info));
  J cases = J::array();
  for (const EvidenceCase &c : g_evidence) {
    J item = J::object();
    item.set("id", J(c.id));
    item.set("group", J(c.group));
    item.set("input", J(c.input));
    item.set("expected", J(c.expected));
    item.set("actual", J(c.actual));
    item.set("verdict", J(c.ok ? "PASS" : "FAIL"));
    cases.push(std::move(item));
  }
  report.set("cases", std::move(cases));
  report.set("checks_total", J(static_cast<long long>(g_checks)));
  report.set("checks_failed", J(static_cast<long long>(g_failures)));
  report.set("verdict", J(g_failures == 0 ? "PASS" : "FAIL"));
  if (!evidence_path.empty()) {
    const bool wrote = write_text_file(evidence_path, report.dump(2) + "\n");
    check(wrote, "machine-readable evidence JSON written to " + evidence_path);
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::printf("T35 Gemma interleaved multi-image black-box tests\n");
  if (argc < 5) {
    std::fprintf(stderr,
                 "usage: multi_image_blackbox_tests <ghost-ane-embed> <gemma-coreml-dir> <reference-dir> <images-dir>\n");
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
    std::printf("SKIP  compatible EmbeddingGemma 2 Core ML package directory not provided or missing: '%s'\n",
                model_dir.c_str());
    return 77;
  }
  if (!image_source_available(model_dir)) {
    std::printf("SKIP  model directory has no complete EmbeddingGemma2Vision.mlpackage + position_embeddings.f16: '%s'\n",
                model_dir.c_str());
    return 77;
  }
  MultiImageReference reference;
  if (!load_multi_reference(reference_dir, &reference)) {
    std::printf("FAIL cannot load multi-image reference vectors from %s/multi_image_cases.json\n", reference_dir.c_str());
    return 1;
  }
  check(reference.model_id == "google/embeddinggemma-2" &&
            reference.revision == "f9972ac22e696a105c482202646979e33e4b5a1e",
        "reference is pinned to google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e");
  check(reference.cosine_min >= 0.999, "multi-image reference cosine threshold is at least 0.999");
  check(reference.cases.size() >= 18, "reference includes flat two-image, swapped, explicit, three-image, wide-short, single regression, text and all ten image length buckets");
  for (const RefCase &c : reference.cases) {
    for (const std::string &rel : c.image_files) {
      if (::access(image_path_for(images_dir, rel).c_str(), R_OK) != 0) {
        std::printf("FAIL missing image fixture %s/%s\n", images_dir.c_str(), rel.c_str());
        return 1;
      }
    }
  }
  for (const std::string &rel : reference.overflow.image_files) {
    if (::access(image_path_for(images_dir, rel).c_str(), R_OK) != 0) {
      std::printf("FAIL missing overflow image fixture %s/%s\n", images_dir.c_str(), rel.c_str());
      return 1;
    }
  }
  const std::string temp_root = make_temp_dir("ghostane-t35-blackbox");
  run_t35_service_tests(exe, model_dir, reference, reference_dir, images_dir, temp_root);
  std::printf("\nT35 multi_image_blackbox_tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}

