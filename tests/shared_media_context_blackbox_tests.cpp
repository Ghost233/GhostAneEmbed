// Black-box acceptance tests for T38 shared media context (EmbeddingGemma 2).
// Drives the real ghost-ane-embed service over public CLI/HTTP only, against
// official FP32 PyTorch mixed-modality reference vectors and isolated cloned
// warm caches / temporary model directories. Every check records its input,
// expected result and actual result for docs/evidence.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "gemma_text_buckets.h"
#include "json_dom.h"

extern char **environ;
namespace fs = std::filesystem;
using namespace ghostane;

namespace {

int g_checks = 0;
int g_failures = 0;

struct Record {
  std::string id;
  std::string title;
  std::string input;
  std::string expected;
  std::string actual;
  bool pass = false;
};
std::vector<Record> g_records;
Json g_details = Json::array();

void expect(const std::string &id, const std::string &title, const std::string &input,
            const std::string &expected, const std::string &actual, bool pass) {
  ++g_checks;
  if (!pass) ++g_failures;
  std::printf("%s %-32s %s\n", pass ? "ok  " : "FAIL", id.c_str(), title.c_str());
  std::printf("     input:    %s\n     expected: %s\n     actual:   %s\n", input.c_str(), expected.c_str(), actual.c_str());
  g_records.push_back(Record{id, title, input, expected, actual, pass});
}

bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

std::string fmt_double(double value, int precision = 6) {
  char buffer[128];
  std::snprintf(buffer, sizeof(buffer), "%.*f", precision, value);
  return buffer;
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool write_text(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return false;
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  return static_cast<bool>(out);
}

void make_dirs(const std::string &path) {
  if (path.empty()) return;
  std::string current;
  for (const char c : path) {
    current.push_back(c);
    if (c == '/' && current.size() > 1) ::mkdir(current.c_str(), 0700);
  }
  ::mkdir(current.c_str(), 0700);
}

std::string evidence_dir() {
  const char *dir = std::getenv("GHOSTANE_TEST_EVIDENCE_DIR");
  return dir != nullptr ? std::string(dir) : std::string();
}

std::string evidence_prefix() {
  const char *prefix = std::getenv("GHOSTANE_TEST_EVIDENCE_PREFIX");
  return prefix != nullptr && *prefix != '\0' ? std::string(prefix) : std::string("t38-shared-media-context");
}

bool save_evidence_file(const std::string &name, const std::string &content) {
  const std::string dir = evidence_dir();
  if (dir.empty()) return true;
  make_dirs(dir);
  return write_text(dir + "/" + name, content);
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
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t38-XXXXXX";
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

Child spawn_child(const std::string &exe, const std::vector<std::string> &args, const std::vector<std::string> &env) {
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
  const pid_t pid = child.pid;
  ::kill(pid, SIGTERM);
  const int status = wait_for_exit(pid, 30000);
  child.pid = -1;
  return status;
}

bool exited_ok(int status) { return status >= 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0; }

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
                        const std::string &body, int timeout_s = 900) {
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
    char buffer[65536];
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

HttpResult get(std::uint16_t port, const std::string &path, int timeout_s = 180) {
  return http_request(port, "GET", path, "", timeout_s);
}
HttpResult post_json(std::uint16_t port, const std::string &path, const std::string &body, int timeout_s = 900) {
  return http_request(port, "POST", path, body, timeout_s);
}

struct Service {
  Child child;
  std::uint16_t port = 0;
  std::string model_dir;
  std::string cache_dir;
};

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir, const std::vector<std::string> &extra_args) {
  Service service;
  service.model_dir = model_dir;
  service.cache_dir = cache_dir;
  service.port = reserve_free_port();
  std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(service.port),
                                   "--cache-dir", cache_dir};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir));
  return service;
}

bool wait_ready(Service &service, int timeout_ms, bool *saw_loading = nullptr) {
  if (saw_loading) *saw_loading = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  bool connected = false;
  while (!connected && std::chrono::steady_clock::now() < deadline) {
    if (try_connect(service.port, 100)) {
      connected = true;
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(10 * 1000);
  }
  if (!connected) return false;
  while (std::chrono::steady_clock::now() < deadline) {
    const HttpResult health = get(service.port, "/health", 3);
    if (health.status == 200 && has(health.body, "ok")) return true;
    if (health.status == 503 && has(health.body, "loading") && saw_loading) *saw_loading = true;
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    ::usleep(20 * 1000);
  }
  return false;
}

bool clone_regular_files(const fs::path &from, const fs::path &to) {
  std::error_code ec;
  fs::create_directories(to, ec);
  if (ec) return false;
  if (!fs::exists(from, ec)) return true;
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

bool link_or_copy_file(const fs::path &source, const fs::path &target) {
  std::error_code ec;
  fs::create_directories(target.parent_path(), ec);
  if (ec) return false;
  if (::link(source.c_str(), target.c_str()) == 0) return true;
  return fs::copy_file(source, target, fs::copy_options::overwrite_existing, ec) && !ec;
}

bool copy_source_entry(const fs::path &source, const fs::path &target) {
  std::error_code ec;
  if (fs::is_directory(source, ec)) return clone_regular_files(source, target);
  if (fs::is_regular_file(source, ec)) return link_or_copy_file(source, target);
  return false;
}

bool build_model_farms(const std::string &vision_model_dir, const std::string &audio_model_dir,
                       const std::string &temp_root, std::string *text_only_dir, std::string *both_dir,
                       std::string *vision_only_dir) {
  *text_only_dir = temp_root + "/model-text-only";
  *both_dir = temp_root + "/model-both";
  *vision_only_dir = temp_root + "/model-vision-only";
  std::error_code ec;
  for (const std::string &dir : {*text_only_dir, *both_dir, *vision_only_dir}) fs::create_directories(dir, ec);
  if (ec) return false;
  const fs::path vision(vision_model_dir);
  const fs::path both(*both_dir);
  for (const std::string &entry : {"EmbeddingGemma2Text.mlpackage", "embeddings.bf16", "tokenizer.json",
                                   "EmbeddingGemma2Vision.mlpackage", "position_embeddings.f16"}) {
    if (!copy_source_entry(vision / entry, both / entry)) return false;
  }
  if (!copy_source_entry(fs::path(audio_model_dir) / "EmbeddingGemma2Audio.mlpackage",
                         both / "EmbeddingGemma2Audio.mlpackage")) {
    return false;
  }
  for (const std::string &entry :
       {"EmbeddingGemma2Text.mlpackage", "embeddings.bf16", "tokenizer.json", "EmbeddingGemma2Vision.mlpackage",
        "position_embeddings.f16"}) {
    if (!copy_source_entry(both / entry, fs::path(*vision_only_dir) / entry)) return false;
  }
  for (const std::string &entry : {"EmbeddingGemma2Text.mlpackage", "embeddings.bf16", "tokenizer.json"}) {
    if (!copy_source_entry(both / entry, fs::path(*text_only_dir) / entry)) return false;
  }
  return true;
}

bool seed_compiled_artifact(const std::string &model_dir, const std::string &cache_dir, const std::string &model_name,
                            const std::string &function_name) {
  std::error_code ec;
  const fs::path root = fs::path(cache_dir) / "coreml";
  CoreMlCacheManifest source_manifest;
  bool found = false;
  if (fs::is_directory(root, ec)) {
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
      const fs::path manifest_path = it->path() / "manifest.json";
      if (!fs::is_regular_file(manifest_path, ec)) continue;
      try {
        CoreMlCacheManifest manifest;
        std::string error;
        if (coreml_manifest_from_json(Json::parse(read_file(manifest_path.string())), &manifest, &error) &&
            manifest.config.model_name == model_name && manifest.config.function_name == function_name &&
            fs::is_directory(it->path() / "EmbeddingGemma2Text.mlmodelc", ec)) {
          source_manifest = manifest;
          found = true;
          break;
        }
      } catch (const std::exception &) {
        continue;
      }
    }
  }
  if (!found) return false;
  CoreMlSourceFingerprint source;
  std::string error;
  if (!compute_coreml_source_fingerprint(model_dir, &source, &error)) return false;
  const std::string key = compute_coreml_cache_key(source, source_manifest.config);
  const CoreMlCachePaths paths = coreml_cache_paths(cache_dir, key);
  if (fs::is_regular_file(paths.manifest_path, ec)) return true;
  const fs::path source_artifact = root / source_manifest.cache_key / kCoreMlArtifactDirName;
  if (!fs::is_directory(source_artifact, ec)) return false;
  fs::create_directories(paths.entry_dir, ec);
  if (!clone_regular_files(source_artifact, paths.artifact_dir)) return false;
  CoreMlCacheManifest manifest;
  if (!build_coreml_cache_manifest(source, source_manifest.config, paths.artifact_dir, &manifest, &error)) return false;
  return write_coreml_manifest_atomic(paths.manifest_path, manifest, &error);
}

struct RefCase {
  std::string id;
  bool has_text = false;
  std::string text;
  std::string prompt;
  std::string image_file;
  std::string audio_file;
  std::string video_file;
  bool use_audio_in_video = false;
  long long token_count = 0;
  long long image_soft = -1;
  long long audio_soft = -1;
  long long video_frames = -1;
  long long video_soft_per_frame = -1;
  std::vector<float> vector768;
  std::map<int, std::vector<float>> mrl;
};

std::vector<float> parse_float_vector(const Json &node) {
  std::vector<float> out;
  for (const Json &item : node.as_array()) out.push_back(static_cast<float>(item.as_number()));
  return out;
}

bool load_references(const std::string &reference_dir, std::vector<RefCase> *cases, std::string *sha_note) {
  try {
    const Json doc = Json::parse(read_file(reference_dir + "/shared_media_cases.json"));
    if (doc.at("format").as_string() != "gemma-shared-media-reference/1") return false;
    std::string manifest_text = read_file(reference_dir + "/shared_media_manifest.json");
    if (!manifest_text.empty()) {
      const Json parsed_manifest = Json::parse(manifest_text);
      if (const Json *cases_json = parsed_manifest.find("cases_json")) {
        *sha_note = cases_json->at("sha256").as_string();
      }
    }
    for (const Json &item : doc.at("cases").as_array()) {
      RefCase c;
      c.id = item.at("id").as_string();
      if (const Json *t = item.find("text"); t != nullptr && t->is_string()) {
        c.has_text = true;
        c.text = t->as_string();
      }
      c.prompt = item.at("prompt").as_string();
      if (const Json *p = item.find("image_file"); p != nullptr && p->is_string()) c.image_file = p->as_string();
      if (const Json *p = item.find("audio_file"); p != nullptr && p->is_string()) c.audio_file = p->as_string();
      if (const Json *p = item.find("video_file"); p != nullptr && p->is_string()) c.video_file = p->as_string();
      if (const Json *p = item.find("use_audio_in_video"); p != nullptr && p->is_bool()) c.use_audio_in_video = p->as_bool();
      c.token_count = item.at("token_count").as_int64();
      if (const Json *p = item.find("image_soft_tokens"); p != nullptr && p->is_number()) c.image_soft = p->as_int64();
      if (const Json *p = item.find("audio_soft_tokens"); p != nullptr && p->is_number()) c.audio_soft = p->as_int64();
      if (const Json *p = item.find("video_frames"); p != nullptr && p->is_number()) c.video_frames = p->as_int64();
      if (const Json *p = item.find("video_soft_tokens_per_frame"); p != nullptr && p->is_number()) {
        c.video_soft_per_frame = p->as_int64();
      }
      const Json &mrl = item.at("mrl_embeddings");
      for (const int dim : {128, 256, 512, 768}) {
        c.mrl[dim] = parse_float_vector(mrl.at(std::to_string(dim)));
        if (dim == 768) c.vector768 = c.mrl[dim];
      }
      if (c.vector768.size() != 768 || c.id.empty() || c.token_count <= 0) return false;
      cases->push_back(std::move(c));
    }
  } catch (const std::exception &error) {
    std::printf("cannot load shared media reference: %s\n", error.what());
    return false;
  }
  return !cases->empty();
}

double cosine(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = a[i];
    const double y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (!(na > 0.0) || !(nb > 0.0)) return -2.0;
  return dot / std::sqrt(na * nb);
}

double l2_norm(const std::vector<float> &v) {
  double sum = 0.0;
  for (const float x : v) sum += static_cast<double>(x) * x;
  return std::sqrt(sum);
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size()) return 1e300;
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
  return worst;
}

bool finite_vector(const std::vector<float> &v) {
  for (const float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

GemmaTextBucket expected_bucket(long long rows) {
  for (const GemmaTextBucket &bucket : gemma_known_text_buckets()) {
    if (static_cast<long long>(bucket.tokens) >= rows) return bucket;
  }
  return GemmaTextBucket{};
}

struct Reply {
  std::vector<float> values;
  long long dimensions = 0;
  long long prompt_tokens = -1;
  long long total_tokens = -1;
  long long original_tokens = -1;
  long long bucket_tokens = -1;
  std::string function;
  bool truncated = false;
  bool parsed = false;
};

Reply parse_reply(const HttpResult &result, std::size_t expected_dimensions) {
  Reply reply;
  if (result.status != 200) return reply;
  try {
    const Json root = Json::parse(result.body);
    if (root.find("error") != nullptr) return reply;
    reply.dimensions = root.at("dimensions").as_int64();
    reply.function = root.at("function").as_string();
    reply.bucket_tokens = root.at("bucket_tokens").as_int64();
    reply.truncated = root.at("truncated").as_bool();
    reply.original_tokens = root.at("original_tokens").as_int64();
    const Json &usage = root.at("usage");
    reply.prompt_tokens = usage.at("prompt_tokens").as_int64();
    reply.total_tokens = usage.at("total_tokens").as_int64();
    const auto &data = root.at("data").as_array();
    if (data.size() != 1) return reply;
    if (data[0].at("index").as_int64() != 0) return reply;
    reply.values = parse_float_vector(data[0].at("embedding"));
    if (reply.values.size() != expected_dimensions) return reply;
    if (!finite_vector(reply.values)) return reply;
    reply.parsed = true;
  } catch (const std::exception &) {
    return reply;
  }
  return reply;
}

std::string request_body(const RefCase &c, const std::string &images_dir, const std::string &audio_dir,
                         const std::string &videos_dir, int dimensions = 0) {
  Json input = Json::object();
  if (c.has_text) input.set("text", Json(c.text));
  if (!c.image_file.empty()) input.set("image", Json(images_dir + "/" + c.image_file));
  if (!c.audio_file.empty()) input.set("audio", Json(audio_dir + "/" + c.audio_file));
  if (!c.video_file.empty()) input.set("video", Json(videos_dir + "/" + c.video_file));
  if (c.use_audio_in_video) input.set("use_audio_in_video", Json(true));
  Json root = Json::object();
  root.set("input", input);
  if (dimensions > 0) root.set("dimensions", Json(static_cast<long long>(dimensions)));
  return root.dump(-1);
}

std::string summarize_input(const RefCase &c, int dimensions) {
  std::string summary = c.id + ": text=" + (c.has_text ? "\"" + (c.text.size() > 100 ? c.text.substr(0, 100) + "...(" +
                                                                                          std::to_string(c.text.size()) + " chars)" : c.text) + "\"" : "<none>");
  if (!c.image_file.empty()) summary += "; image=" + c.image_file;
  if (!c.audio_file.empty()) summary += "; audio=" + c.audio_file;
  if (!c.video_file.empty()) summary += "; video=" + c.video_file;
  if (c.use_audio_in_video) summary += "; use_audio_in_video=true";
  if (dimensions > 0) summary += "; dimensions=" + std::to_string(dimensions);
  return summary;
}

std::string reply_text(const HttpResult &result, const Reply &reply) {
  if (result.status != 200) return "HTTP " + std::to_string(result.status) + " body=" + result.body.substr(0, 320);
  if (!reply.parsed) return "HTTP 200 unparsable reply body=" + result.body.substr(0, 200);
  return "HTTP 200 dims=" + std::to_string(reply.dimensions) + " prompt_tokens=" + std::to_string(reply.prompt_tokens) +
         " total_tokens=" + std::to_string(reply.total_tokens) + " original_tokens=" + std::to_string(reply.original_tokens) +
         " function=" + reply.function + " bucket_tokens=" + std::to_string(reply.bucket_tokens) +
         " truncated=" + (reply.truncated ? "true" : "false");
}

struct ScenarioResult {
  Service service;
  bool ready = false;
  double ready_ms = 0.0;
  std::string log_final;
  bool shutdown_ok = false;
};

ScenarioResult launch_scenario(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                               const std::string &home, const std::string &tmp, const std::vector<std::string> &args,
                               const std::string &name, const std::string &id_prefix) {
  ScenarioResult result;
  const auto start = std::chrono::steady_clock::now();
  result.service = start_service(exe, model_dir, cache_dir, home, tmp, args);
  result.ready = wait_ready(result.service, 900000);
  result.ready_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  expect(id_prefix + "-READY", "service becomes ready (" + name + ")",
         exe + " -m " + model_dir + " --cache-dir " + cache_dir + (args.empty() ? "" : " " + args[0]),
         "/health 200 ok within 900000 ms", "ready=" + std::string(result.ready ? "yes" : "no") + "; ready_ms=" +
             fmt_double(result.ready_ms, 1), result.ready);
  return result;
}

void finish_scenario(ScenarioResult &scenario, const std::string &name, const std::string &id_prefix) {
  scenario.log_final = read_file(scenario.service.child.output_path);
  save_evidence_file(evidence_prefix() + ".service-" + name + ".log", scenario.log_final);
  if (scenario.service.child.pid > 0) {
    const pid_t pid = scenario.service.child.pid;
    const int status = stop_child(scenario.service.child);
    scenario.shutdown_ok = exited_ok(status);
    expect(id_prefix + "-SHUTDOWN", "service exits cleanly on SIGTERM (exact child pid " + std::to_string(pid) + ")",
           "SIGTERM to exact child pid", "exit code 0", "exit status " + std::to_string(status), scenario.shutdown_ok);
  }
  ::unlink(scenario.service.child.output_path.c_str());
}

std::string ok_actual(const HttpResult &result, const Reply &reply, double cos, const std::string &reference_label) {
  return reply_text(result, reply) + " l2_norm=" + fmt_double(reply.parsed ? l2_norm(reply.values) : 0.0, 9) +
         " cosine_vs_" + reference_label + "=" + fmt_double(cos, 9);
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("T38 shared media context black-box tests\n");
  if (argc < 8) {
    std::fprintf(stderr,
                 "usage: shared_media_context_blackbox_tests <ghost-ane-embed> <vision-model-dir> <audio-model-dir> "
                 "<shared-reference-dir> <images-dir> <audio-dir> <videos-dir>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string vision_model_dir = argv[2];
  const std::string audio_model_dir = argv[3];
  const std::string reference_dir = argv[4];
  const std::string images_dir = argv[5];
  const std::string audio_dir = argv[6];
  const std::string videos_dir = argv[7];
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (vision_model_dir.empty() || ::access(vision_model_dir.c_str(), R_OK) != 0 ||
      audio_model_dir.empty() || ::access(audio_model_dir.c_str(), R_OK) != 0) {
    std::printf("SKIP  compatible EmbeddingGemma 2 vision/audio model directories not provided or missing\n");
    return 77;
  }
  if (::access((audio_model_dir + "/EmbeddingGemma2Audio.mlpackage").c_str(), R_OK) != 0) {
    std::printf("SKIP  audio model directory has no EmbeddingGemma2Audio.mlpackage: '%s'\n", audio_model_dir.c_str());
    return 77;
  }
  if (::access((reference_dir + "/shared_media_cases.json").c_str(), R_OK) != 0) {
    std::printf("SKIP  missing external shared-media reference directory: '%s'\n", reference_dir.c_str());
    return 77;
  }
  std::vector<RefCase> references;
  std::string reference_sha;
  if (!load_references(reference_dir, &references, &reference_sha)) {
    std::printf("FAIL cannot load official shared-media references from %s\n", reference_dir.c_str());
    return 1;
  }
  const std::string warm_cache_source = std::getenv("GHOSTANE_TEST_CACHE_DIR") ? std::getenv("GHOSTANE_TEST_CACHE_DIR") : "";
  const std::string warm_audio_source =
      std::getenv("GHOSTANE_TEST_AUDIO_CACHE_DIR") ? std::getenv("GHOSTANE_TEST_AUDIO_CACHE_DIR") : "";

  // CLI help must document the shared context contract.
  const Capture help = run_capture(exe, {"--help"});
  expect("T38-CLI-HELP", "--help documents shared media context and truncation protection", "ghost-ane-embed --help",
         "exit 0; mentions Shared media context (T38), use_audio_in_video audio track, never truncated, --allow-truncate",
         "exit=" + std::to_string(WIFEXITED(help.status) ? WEXITSTATUS(help.status) : -1),
         WIFEXITED(help.status) && WEXITSTATUS(help.status) == 0 && has(help.output, "Shared media context (T38)") &&
             has(help.output, "reads the audio track") && has(help.output, "never truncated") &&
             has(help.output, "--allow-truncate"));

  const std::string temp_root = make_temp_dir("ghostane-t38-blackbox");
  const std::string test_home = temp_root + "/home";
  const std::string test_tmp = temp_root + "/tmp";
  const std::string cache_dir = temp_root + "/cache";
  make_dirs(test_home + "/Library/Caches");
  make_dirs(test_tmp);
  make_dirs(cache_dir);

  std::string text_only_dir;
  std::string both_dir;
  std::string vision_only_dir;
  const bool farms_ok = build_model_farms(vision_model_dir, audio_model_dir, temp_root, &text_only_dir, &both_dir,
                                          &vision_only_dir);
  expect("T38-SETUP-FARMS", "read-only sources materialized into private temporary model farms", vision_model_dir + " + " +
         audio_model_dir, "text-only, text+vision+audio (both), vision-only dirs with hardlinks/copies",
         farms_ok ? "both=" + both_dir + "; text_only=" + text_only_dir + "; vision_only=" + vision_only_dir : "failed",
         farms_ok);
  if (!farms_ok) {
    std::error_code ec;
    fs::remove_all(temp_root, ec);
    return 1;
  }

  bool cache_ok = true;
  if (!warm_cache_source.empty()) cache_ok = clone_regular_files(warm_cache_source, cache_dir) && cache_ok;
  if (!warm_audio_source.empty()) {
    cache_ok = clone_regular_files(fs::path(warm_audio_source) / "coreml_audio", fs::path(cache_dir) / "coreml_audio") &&
               cache_ok;
  }
  expect("T38-SETUP-CACHE", "warm cache trees cloned to private cache (shared sources never written)", warm_cache_source +
         " + " + warm_audio_source + " -> " + cache_dir,
         "cache clone contains coreml + coreml_audio (read-only sources untouched)", cache_ok ? "cloned" : "clone failed",
         cache_ok);
  if (!cache_ok) {
    std::error_code ec;
    fs::remove_all(temp_root, ec);
    return 1;
  }
  const bool seed_both = seed_compiled_artifact(both_dir, cache_dir, "embeddinggemma-2", "embed_64");
  const bool seed_text_only = seed_compiled_artifact(text_only_dir, cache_dir, "embeddinggemma-2", "embed_64");
  const bool seed_vision_only = seed_compiled_artifact(vision_only_dir, cache_dir, "embeddinggemma-2", "embed_64");
  const bool warm_cache_requested = !warm_cache_source.empty();
  const bool seed_pass = !warm_cache_requested || (seed_both && seed_text_only && seed_vision_only);
  expect("T38-SETUP-SEED", "compiled text artifact seeded for each private model farm cache key (when warm cache is supplied)",
         "coreml_cache manifest/source fingerprint -> combined, text-only, vision-only keys",
         warm_cache_requested ? "all three private cache keys have validated manifests"
                              : "warm cache not supplied; cold compile allowed",
         "warm_cache_supplied=" + std::string(warm_cache_requested ? "yes" : "no") + "; both=" +
             std::string(seed_both ? "yes" : "no") + "; text_only=" + std::string(seed_text_only ? "yes" : "no") +
             "; vision_only=" + std::string(seed_vision_only ? "yes" : "no"),
         seed_pass);

  const RefCase *full_case = nullptr;
  const RefCase *trunc3_case = nullptr;
  const RefCase *trunc2_case = nullptr;
  const RefCase *protected_case = nullptr;
  for (const RefCase &c : references) {
    if (c.id == "image-audio-text-full") full_case = &c;
    if (c.id == "image-audio-text-truncated-3") trunc3_case = &c;
    if (c.id == "image-audio-text-truncated-2") trunc2_case = &c;
    if (c.id == "image-audio-protected-only") protected_case = &c;
  }
  if (full_case == nullptr || trunc3_case == nullptr || trunc2_case == nullptr || protected_case == nullptr) {
    std::printf("FAIL reference set missing required T38 boundary cases\n");
    std::error_code ec;
    fs::remove_all(temp_root, ec);
    return 1;
  }
  const std::string good_png = images_dir + "/vision_gradient_96x96.png";
  const std::string jpeg_landscape = images_dir + "/vision_landscape_320x180.jpg";
  const std::string tone440 = audio_dir + "/tone440_0.8s.wav";
  const std::string speech = audio_dir + "/speech.wav";

  // Scenario A: default full model. All official mixed-modality references,
  // MRL dimensions, repeated-request stability and text regression.
  ScenarioResult a = launch_scenario(exe, both_dir, cache_dir, test_home, test_tmp, {"--metrics"}, "default",
                                     "T38-A");
  std::vector<float> baseline_full;
  if (a.ready) {
    const HttpResult text_before = post_json(a.service.port, "/v1/embeddings", R"({"input":"hello world"})");
    expect("T38-A-TEXT-BEFORE", "plain text works before mixed media on the same instance", R"({"input":"hello world"})",
           "HTTP 200 prompt_tokens=4", "HTTP " + std::to_string(text_before.status) + " body_prefix=" +
               text_before.body.substr(0, 120), text_before.status == 200 && has(text_before.body, "\"prompt_tokens\":4"));
    for (const RefCase &c : references) {
      const std::string body = request_body(c, images_dir, audio_dir, videos_dir, 0);
      const auto started = std::chrono::steady_clock::now();
      const HttpResult result = post_json(a.service.port, "/v1/embeddings", body, 1200);
      const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
      const Reply reply = parse_reply(result, 768);
      const double cos = reply.parsed ? cosine(reply.values, c.vector768) : -2.0;
      const GemmaTextBucket bucket = expected_bucket(c.token_count);
      const double norm = reply.parsed ? l2_norm(reply.values) : 0.0;
      const bool pass = result.status == 200 && reply.parsed && reply.dimensions == 768 && reply.prompt_tokens == c.token_count &&
                        reply.total_tokens == c.token_count && reply.original_tokens == c.token_count && !reply.truncated &&
                        reply.function == bucket.function && reply.bucket_tokens == static_cast<long long>(bucket.tokens) &&
                        finite_vector(reply.values) && std::fabs(norm - 1.0) <= 0.005 && cos >= 0.999;
      expect("T38-A-REF-" + c.id, "official FP32 mixed-modality reference for " + c.id + " (768d)", summarize_input(c, 0),
             "HTTP 200; prompt_tokens=original_tokens=" + std::to_string(c.token_count) + "; function=" + bucket.function +
                 "; truncated=false; finite; L2 norm ~1; cosine>=0.999",
             ok_actual(result, reply, cos, "official") + " elapsed_ms=" + fmt_double(elapsed_ms, 1), pass);
      if (c.id == "image-audio-text-full" && reply.parsed) baseline_full = reply.values;
      Json detail = Json::object();
      detail.set("id", Json(c.id));
      detail.set("input", Json(summarize_input(c, 0)));
      detail.set("prompt", Json(c.prompt.size() > 600 ? c.prompt.substr(0, 600) + "...(long text case)" : c.prompt));
      detail.set("reference_rows", Json(static_cast<long long>(c.token_count)));
      detail.set("expected_function", Json(bucket.function));
      detail.set("expected_bucket_tokens", Json(static_cast<long long>(bucket.tokens)));
      detail.set("http_status", Json(static_cast<long long>(result.status)));
      detail.set("prompt_tokens", Json(reply.prompt_tokens));
      detail.set("original_tokens", Json(reply.original_tokens));
      detail.set("function", Json(reply.function));
      detail.set("bucket_tokens", Json(reply.bucket_tokens));
      detail.set("truncated", Json(reply.truncated));
      detail.set("l2_norm", Json(norm));
      detail.set("cosine_768", Json(cos));
      detail.set("elapsed_ms", Json(elapsed_ms));
      detail.set("pass_768", Json(pass));
      Json mrl_cos = Json::object();
      for (const int dim : {128, 256, 512}) {
        const std::string mrl_body = request_body(c, images_dir, audio_dir, videos_dir, dim);
        const HttpResult mrl_result = post_json(a.service.port, "/v1/embeddings", mrl_body, 1200);
        const Reply mrl_reply = parse_reply(mrl_result, static_cast<std::size_t>(dim));
        const double mrl_cosine = mrl_reply.parsed ? cosine(mrl_reply.values, c.mrl.at(dim)) : -2.0;
        const double mrl_norm = mrl_reply.parsed ? l2_norm(mrl_reply.values) : 0.0;
        const bool mrl_pass = mrl_result.status == 200 && mrl_reply.parsed && mrl_reply.dimensions == dim &&
                              mrl_reply.prompt_tokens == c.token_count && mrl_reply.original_tokens == c.token_count &&
                              !mrl_reply.truncated && mrl_reply.function == bucket.function && finite_vector(mrl_reply.values) &&
                              std::fabs(mrl_norm - 1.0) <= 0.005 && mrl_cosine >= 0.999;
        expect("T38-A-MRL-" + c.id + "-D" + std::to_string(dim),
               "MRL leading-" + std::to_string(dim) + " renormalized official reference for " + c.id,
               summarize_input(c, dim), "HTTP 200; dimensions=" + std::to_string(dim) + "; prompt_tokens=" +
                   std::to_string(c.token_count) + "; finite L2~1; cosine>=0.999",
               ok_actual(mrl_result, mrl_reply, mrl_cosine, "official-MRL" + std::to_string(dim)), mrl_pass);
        mrl_cos.set(std::to_string(dim), Json(mrl_cosine));
        Json mrl_detail = Json::object();
        mrl_detail.set("id", Json(c.id + "-D" + std::to_string(dim)));
        mrl_detail.set("input", Json(summarize_input(c, dim)));
        mrl_detail.set("dimensions", Json(static_cast<long long>(dim)));
        mrl_detail.set("cosine", Json(mrl_cosine));
        mrl_detail.set("l2_norm", Json(mrl_norm));
        mrl_detail.set("prompt_tokens", Json(mrl_reply.prompt_tokens));
        mrl_detail.set("pass", Json(mrl_pass));
        g_details.push(mrl_detail);
      }
      detail.set("mrl_cosine", mrl_cos);
      g_details.push(detail);
    }

    // Mixed remote media is still rejected before backend/network.
    const std::string remote_mixed =
        "{\"input\":{\"image\":\"http://example.com/a.png\",\"audio\":" + Json(tone440).dump(-1) + "}}";
    const HttpResult remote = post_json(a.service.port, "/v1/embeddings", remote_mixed, 30);
    expect("T38-A-REMOTE-MIXED-400", "remote media in a mixed sample is rejected before backend",
           "input:{image:http://example.com/a.png, audio:tone440_0.8s.wav}",
           "HTTP 400 naming remote URL and never downloads; no data vector",
           "HTTP " + std::to_string(remote.status) + " body=" + remote.body.substr(0, 280),
           remote.status == 400 && has(remote.body, "remote") && has(remote.body, "never downloads") &&
               !has(remote.body, "\"data\""));
    const std::string full_body = request_body(*full_case, images_dir, audio_dir, videos_dir, 0);
    const HttpResult repeat = post_json(a.service.port, "/v1/embeddings", full_body, 300);
    const Reply repeat_reply = parse_reply(repeat, 768);
    const double repeat_cos = repeat_reply.parsed && !baseline_full.empty() ? cosine(repeat_reply.values, baseline_full) : -2.0;
    const double repeat_max = repeat_reply.parsed && !baseline_full.empty() ? max_abs_diff(repeat_reply.values, baseline_full) : 1e300;
    expect("T38-A-REPEAT-STABLE", "same mixed sample after other modalities and rejections returns identical vector",
           summarize_input(*full_case, 0), "HTTP 200; cosine>=0.999999; max_abs<=1e-5",
           reply_text(repeat, repeat_reply) + " cosine=" + fmt_double(repeat_cos, 9) + " max_abs=" + fmt_double(repeat_max, 9),
           repeat.status == 200 && repeat_reply.parsed && repeat_cos >= 0.999999 && repeat_max <= 1e-5);
    const HttpResult text_after = post_json(a.service.port, "/v1/embeddings", R"({"input":"hello world"})");
    expect("T38-A-TEXT-AFTER", "plain text response is unchanged after mixed-media requests on the same instance",
           "{\"input\":\"hello world\"}", "HTTP 200 byte-identical to pre-media text response",
           "HTTP " + std::to_string(text_after.status) + " identical=" + (text_after.body == text_before.body ? "yes" : "no"),
           text_after.status == 200 && text_after.body == text_before.body);
    finish_scenario(a, "default", "T38-A");
  } else {
    if (a.service.child.pid > 0) stop_child(a.service.child);
  }

  // Scenario B: -c 290 without --allow-truncate: exactly full accepted, 291 rejected.
  const std::string over_text = "describe both one two three four five";
  const std::string over_body = "{\"input\":{\"text\":" + Json(over_text).dump(-1) + ",\"image\":" + Json(good_png).dump(-1) +
                                ",\"audio\":" + Json(tone440).dump(-1) + "}}";
  ScenarioResult b = launch_scenario(exe, both_dir, cache_dir, test_home, test_tmp, {"-c", "290"}, "c290", "T38-B");
  if (b.ready) {
    const std::string full_body = request_body(*full_case, images_dir, audio_dir, videos_dir, 0);
    const HttpResult exact = post_json(b.service.port, "/v1/embeddings", full_body, 600);
    const Reply exact_reply = parse_reply(exact, 768);
    const double exact_cos = exact_reply.parsed ? cosine(exact_reply.values, full_case->vector768) : -2.0;
    const bool exact_pass = exact.status == 200 && exact_reply.parsed && exact_reply.prompt_tokens == 290 &&
                            exact_reply.total_tokens == 290 && exact_reply.original_tokens == 290 && !exact_reply.truncated &&
                            exact_reply.function == "embed_512" && exact_reply.bucket_tokens == 512 && exact_cos >= 0.999;
    expect("T38-B-EXACT-FULL", "context limit 290 accepts an exactly-full 290-row mixed sample", summarize_input(*full_case, 0),
           "HTTP 200; prompt_tokens=original_tokens=290; truncated=false; function=embed_512; cosine>=0.999",
           ok_actual(exact, exact_reply, exact_cos, "official"), exact_pass);
    const HttpResult over = post_json(b.service.port, "/v1/embeddings", over_body, 60);
    const bool over_pass = over.status == 400 && has(over.body, "too long") && has(over.body, "291") && has(over.body, "290") &&
                           has(over.body, "--allow-truncate") && has(over.body, "never truncated") && !has(over.body, "\"data\"");
    expect("T38-B-OVER-LIMIT-400", "291-row mixed sample exceeds -c 290 and is rejected without a vector",
           "text=\"describe both one two three four five\" (7 tokens + one separator + 2 placeholders + bos/eos -> 291 rows); image=gradient PNG; audio=tone440",
           "HTTP 400 containing 291, 290, --allow-truncate, never truncated; no data/vector",
           "HTTP " + std::to_string(over.status) + " body=" + over.body.substr(0, 480), over_pass);
    const HttpResult recovered = post_json(b.service.port, "/v1/embeddings", full_body, 600);
    const Reply recovered_reply = parse_reply(recovered, 768);
    const double recovered_cos = recovered_reply.parsed && exact_reply.parsed ? cosine(recovered_reply.values, exact_reply.values) : -2.0;
    expect("T38-B-OVER-RECOVER", "exact-full sample recovers identically immediately after 400 rejection", summarize_input(*full_case, 0),
           "HTTP 200; prompt_tokens=290; vector identical to pre-rejection exact-full response (cosine>=0.999999)",
           reply_text(recovered, recovered_reply) + " cosine=" + fmt_double(recovered_cos, 9),
           recovered.status == 200 && recovered_reply.parsed && recovered_reply.prompt_tokens == 290 && recovered_cos >= 0.999999);
    Json detail = Json::object();
    detail.set("id", Json("exact-full-290"));
    detail.set("input", Json("describe both one two three four <|image|> <|audio|>; rows=290; -c 290"));
    detail.set("expected_prompt_tokens", Json(290));
    detail.set("prompt_tokens", Json(exact_reply.prompt_tokens));
    detail.set("truncated", Json(exact_reply.truncated));
    detail.set("cosine_768", Json(exact_cos));
    detail.set("over_limit_status", Json(static_cast<long long>(over.status)));
    detail.set("over_limit_error", Json(over.body));
    g_details.push(detail);
    finish_scenario(b, "c290", "T38-B");
  } else if (b.service.child.pid > 0) {
    stop_child(b.service.child);
  }

  // Scenario C: -c 288 --allow-truncate. Full 290 drops two trailing content
  // tokens -> exactly the official 288-row truncated-2 prompt/vector.
  ScenarioResult c = launch_scenario(exe, both_dir, cache_dir, test_home, test_tmp, {"-c", "288", "--allow-truncate"},
                                     "c288-allow-truncate", "T38-C");
  if (c.ready) {
    const std::string full_body = request_body(*full_case, images_dir, audio_dir, videos_dir, 0);
    const HttpResult trunc = post_json(c.service.port, "/v1/embeddings", full_body, 600);
    const Reply trunc_reply = parse_reply(trunc, 768);
    const double trunc_cos = trunc_reply.parsed ? cosine(trunc_reply.values, trunc2_case->vector768) : -2.0;
    const bool trunc_pass = trunc.status == 200 && trunc_reply.parsed && trunc_reply.prompt_tokens == 288 &&
                            trunc_reply.total_tokens == 288 && trunc_reply.original_tokens == 290 && trunc_reply.truncated &&
                            trunc_reply.function == "embed_512" && trunc_reply.bucket_tokens == 512 && trunc_cos >= 0.999;
    expect("T38-C-EXPLICIT-TRUNCATE-2", "explicit truncation drops two trailing text tokens; media blocks stay paired",
           summarize_input(*full_case, 0) + "; -c 288 --allow-truncate",
           "HTTP 200; prompt_tokens=288; original_tokens=290; truncated=true; function=embed_512; cosine vs official 288-row truncated-2 prompt >=0.999",
           ok_actual(trunc, trunc_reply, trunc_cos, "official-288"), trunc_pass);
    const std::string shorter_body = request_body(*trunc2_case, images_dir, audio_dir, videos_dir, 0);
    const HttpResult shorter = post_json(c.service.port, "/v1/embeddings", shorter_body, 600);
    const Reply shorter_reply = parse_reply(shorter, 768);
    const double shorter_cos = shorter_reply.parsed ? cosine(shorter_reply.values, trunc2_case->vector768) : -2.0;
    const double diff = trunc_reply.parsed && shorter_reply.parsed ? max_abs_diff(trunc_reply.values, shorter_reply.values) : 1e300;
    expect("T38-C-TRUNCATED-EQUALS-SHORTER", "explicitly truncated full prompt equals sending the shorter canonical prompt directly",
           summarize_input(*trunc2_case, 0), "truncated full: 288 rows/truncated=true equals direct shorter: 288 rows/truncated=false; max_abs<=1e-5; cosine>=0.999",
           "truncated=" + reply_text(trunc, trunc_reply) + " | direct=" + reply_text(shorter, shorter_reply) +
               " cosine=" + fmt_double(shorter_cos, 9) + " max_abs=" + fmt_double(diff, 9),
           shorter.status == 200 && shorter_reply.parsed && shorter_reply.prompt_tokens == 288 && shorter_reply.original_tokens == 288 &&
               !shorter_reply.truncated && shorter_cos >= 0.999 && diff <= 1e-5);
    Json detail = Json::object();
    detail.set("id", Json("explicit-truncate-290-to-288"));
    detail.set("input", Json(summarize_input(*full_case, 0) + "; -c 288 --allow-truncate"));
    detail.set("original_rows", Json(290));
    detail.set("evaluated_rows", Json(trunc_reply.prompt_tokens));
    detail.set("truncated", Json(trunc_reply.truncated));
    detail.set("function", Json(trunc_reply.function));
    detail.set("bucket_tokens", Json(trunc_reply.bucket_tokens));
    detail.set("cosine_768_official_truncated_2", Json(trunc_cos));
    detail.set("max_abs_vs_direct_shorter_prompt", Json(diff));
    g_details.push(detail);
    finish_scenario(c, "c288-allow-truncate", "T38-C");
  } else if (c.service.child.pid > 0) {
    stop_child(c.service.child);
  }

  // Scenario D: -c 283 --allow-truncate. Full 290 removes all six content
  // tokens plus the orphaned leading separator -> official 283-row bare
  // <|image|> <|audio|> reference. Larger protected media still rejects 400.
  ScenarioResult d = launch_scenario(exe, both_dir, cache_dir, test_home, test_tmp, {"-c", "283", "--allow-truncate"},
                                     "c283-allow-truncate", "T38-D");
  if (d.ready) {
    const std::string full_body = request_body(*full_case, images_dir, audio_dir, videos_dir, 0);
    const HttpResult deep = post_json(d.service.port, "/v1/embeddings", full_body, 600);
    const Reply deep_reply = parse_reply(deep, 768);
    const double deep_cos = deep_reply.parsed ? cosine(deep_reply.values, protected_case->vector768) : -2.0;
    const bool deep_pass = deep.status == 200 && deep_reply.parsed && deep_reply.prompt_tokens == 283 &&
                           deep_reply.original_tokens == 290 && deep_reply.truncated && deep_reply.function == "embed_512" &&
                           deep_reply.bucket_tokens == 512 && deep_cos >= 0.999;
    expect("T38-D-TRUNCATE-TO-PROTECTED", "deep explicit truncation removes all text but keeps every media soft token and marker",
           summarize_input(*full_case, 0) + "; -c 283 --allow-truncate",
           "HTTP 200; prompt_tokens=283; original_tokens=290; truncated=true; function=embed_512; cosine vs official 283-row bare <|image|> <|audio|> >=0.999",
           ok_actual(deep, deep_reply, deep_cos, "official-283"), deep_pass);
    const std::string protected_body = request_body(*protected_case, images_dir, audio_dir, videos_dir, 0);
    const HttpResult direct = post_json(d.service.port, "/v1/embeddings", protected_body, 600);
    const Reply direct_reply = parse_reply(direct, 768);
    const double direct_cos = direct_reply.parsed ? cosine(direct_reply.values, protected_case->vector768) : -2.0;
    const double deep_diff = deep_reply.parsed && direct_reply.parsed ? max_abs_diff(deep_reply.values, direct_reply.values) : 1e300;
    expect("T38-D-PROTECTED-EQUALS-BARE", "deeply truncated full prompt equals the canonical bare image+audio sample",
           summarize_input(*protected_case, 0), "direct bare sample: 283 rows/truncated=false; max_abs<=1e-5 vs deep truncated; cosine>=0.999",
           "deep=" + reply_text(deep, deep_reply) + " | direct=" + reply_text(direct, direct_reply) +
               " cosine=" + fmt_double(direct_cos, 9) + " max_abs=" + fmt_double(deep_diff, 9),
           direct.status == 200 && direct_reply.parsed && direct_reply.prompt_tokens == 283 && direct_reply.original_tokens == 283 &&
               !direct_reply.truncated && direct_cos >= 0.999 && deep_diff <= 1e-5);
    const std::string overflow_body = "{\"input\":{\"text\":\"too much media for this budget\",\"image\":" +
                                      Json(jpeg_landscape).dump(-1) + ",\"audio\":" + Json(speech).dump(-1) + "}}";
    const HttpResult overflow = post_json(d.service.port, "/v1/embeddings", overflow_body, 120);
    const bool overflow_pass = overflow.status == 400 && has(overflow.body, "never truncated") && has(overflow.body, "337") &&
                               has(overflow.body, "283") && !has(overflow.body, "\"data\"");
    expect("T38-D-PROTECTED-OVERFLOW-400", "media blocks alone exceeding the limit are rejected, never silently truncated",
           "image=landscape JPEG (264 soft tokens -> 266 rows incl markers); audio=speech.wav (67 soft -> 69 rows); bos/eos=2 -> 337 protected rows; text removable; -c 283 --allow-truncate",
           "HTTP 400 naming 337 protected rows, 283 context limit and never truncated; no data/vector",
           "HTTP " + std::to_string(overflow.status) + " body=" + overflow.body.substr(0, 480), overflow_pass);
    const HttpResult recovered = post_json(d.service.port, "/v1/embeddings", protected_body, 600);
    const Reply recovered_reply = parse_reply(recovered, 768);
    const double recovered_cos = recovered_reply.parsed && direct_reply.parsed ? cosine(recovered_reply.values, direct_reply.values) : -2.0;
    expect("T38-D-PROTECTED-RECOVER", "valid sample recovers identically after protected-overflow rejection",
           summarize_input(*protected_case, 0), "HTTP 200; prompt_tokens=283; cosine>=0.999999 vs pre-rejection bare sample",
           reply_text(recovered, recovered_reply) + " cosine=" + fmt_double(recovered_cos, 9),
           recovered.status == 200 && recovered_reply.parsed && recovered_reply.prompt_tokens == 283 && recovered_cos >= 0.999999);
    Json detail = Json::object();
    detail.set("id", Json("explicit-truncate-290-to-protected-283"));
    detail.set("input", Json(summarize_input(*full_case, 0) + "; -c 283 --allow-truncate"));
    detail.set("original_rows", Json(290));
    detail.set("evaluated_rows", Json(deep_reply.prompt_tokens));
    detail.set("truncated", Json(deep_reply.truncated));
    detail.set("function", Json(deep_reply.function));
    detail.set("bucket_tokens", Json(deep_reply.bucket_tokens));
    detail.set("cosine_768_official_protected_283", Json(deep_cos));
    detail.set("max_abs_vs_direct_bare_prompt", Json(deep_diff));
    detail.set("protected_overflow_status", Json(static_cast<long long>(overflow.status)));
    detail.set("protected_overflow_error", Json(overflow.body));
    g_details.push(detail);
    finish_scenario(d, "c283-allow-truncate", "T38-D");
  } else if (d.service.child.pid > 0) {
    stop_child(d.service.child);
  }

  // Scenario E: text-only model. Mixed media requests hit missing towers (501)
  // before any partial work, and plain text remains byte-identical.
  ScenarioResult e = launch_scenario(exe, text_only_dir, cache_dir, test_home, test_tmp, {}, "text-only", "T38-E");
  if (e.ready) {
    const HttpResult text_before = post_json(e.service.port, "/v1/embeddings", R"({"input":"hello world"})");
    const std::string image_audio_body = "{\"input\":{\"image\":" + Json(good_png).dump(-1) + ",\"audio\":" + Json(tone440).dump(-1) + "}}";
    const HttpResult missing = post_json(e.service.port, "/v1/embeddings", image_audio_body, 30);
    expect("T38-E-MISSING-VISION-MIXED-501", "mixed image+audio on a text-only instance returns explicit 501 for the missing vision tower",
           "text-only model dir; image=gradient PNG; audio=tone440", "HTTP 501 naming image input not available and vision resources; no data",
           "HTTP " + std::to_string(missing.status) + " body=" + missing.body.substr(0, 360),
           missing.status == 501 && has(missing.body, "image input is not available") && has(missing.body, "vision resources") &&
               !has(missing.body, "\"data\""));
    const HttpResult audio_only = post_json(e.service.port, "/v1/embeddings", "{\"input\":{\"audio\":" + Json(tone440).dump(-1) + "}}", 30);
    expect("T38-E-MISSING-AUDIO-501", "audio-only request on a text-only instance returns explicit 501 for the missing audio tower",
           "text-only model dir; audio=tone440", "HTTP 501 naming audio input not available; no data",
           "HTTP " + std::to_string(audio_only.status) + " body=" + audio_only.body.substr(0, 360),
           audio_only.status == 501 && has(audio_only.body, "audio input is not available") && !has(audio_only.body, "\"data\""));
    const std::string aiv_body = "{\"input\":{\"video\":" + Json(videos_dir + "/video_motion_tone_audio_2s.mov").dump(-1) +
                                 ",\"use_audio_in_video\":true}}";
    const HttpResult aiv = post_json(e.service.port, "/v1/embeddings", aiv_body, 30);
    expect("T38-E-MISSING-AIV-501", "use_audio_in_video=true on a text-only instance returns explicit 501 without partial work",
           "text-only model dir; video=video_motion_tone_audio_2s.mov; use_audio_in_video=true",
           "HTTP 501 naming unavailable video vision resources; no data",
           "HTTP " + std::to_string(aiv.status) + " body=" + aiv.body.substr(0, 360),
           aiv.status == 501 && has(aiv.body, "not available") && has(aiv.body, "vision resources") && !has(aiv.body, "\"data\""));
    const HttpResult recovery = post_json(e.service.port, "/v1/embeddings", R"({"input":"hello world"})");
    expect("T38-E-TEXT-RECOVER", "text-only instance keeps serving identical text after mixed-media 501 rejections",
           "{\"input\":\"hello world\"}", "HTTP 200 byte-identical to pre-rejection text response",
           "HTTP " + std::to_string(recovery.status) + " identical=" + (recovery.body == text_before.body ? "yes" : "no"),
           text_before.status == 200 && recovery.status == 200 && recovery.body == text_before.body);
    finish_scenario(e, "text-only", "T38-E");
  } else if (e.service.child.pid > 0) {
    stop_child(e.service.child);
  }

  // Scenario F: vision-only model. Mixed requests needing the missing audio
  // tower return 501 even though image/video media are available; valid image
  // requests recover identically.
  ScenarioResult f = launch_scenario(exe, vision_only_dir, cache_dir, test_home, test_tmp, {}, "vision-only", "T38-F");
  if (f.ready) {
    const std::string image_body = "{\"input\":{\"image\":" + Json(good_png).dump(-1) + "}}";
    const HttpResult image_before = post_json(f.service.port, "/v1/embeddings", image_body, 300);
    const Reply image_reply = parse_reply(image_before, 768);
    const std::string mix_body = "{\"input\":{\"image\":" + Json(good_png).dump(-1) + ",\"audio\":" + Json(tone440).dump(-1) + "}}";
    const HttpResult mix = post_json(f.service.port, "/v1/embeddings", mix_body, 30);
    expect("T38-F-MISSING-AUDIO-MIXED-501", "mixed image+audio on a vision-only instance returns 501 for the missing audio tower before encoding",
           "vision-only model dir (no audio package); image=gradient PNG; audio=tone440",
           "HTTP 501 naming audio input not available/no audio resources; no data",
           "HTTP " + std::to_string(mix.status) + " body=" + mix.body.substr(0, 360),
           mix.status == 501 && has(mix.body, "audio input is not available") && has(mix.body, "audio resources") &&
               !has(mix.body, "\"data\""));
    const std::string av_body = "{\"input\":{\"text\":\"moving bars with a steady tone\",\"audio\":" + Json(tone440).dump(-1) +
                                ",\"video\":" + Json(videos_dir + "/video_motion_tone_audio_2s.mov").dump(-1) + "}}";
    const HttpResult av = post_json(f.service.port, "/v1/embeddings", av_body, 30);
    expect("T38-F-MISSING-AUDIO-VIDEO-MIXED-501", "mixed audio+video on a vision-only instance returns 501 for audio even though video is available",
           "vision-only model dir; audio=tone440; video=video_motion_tone_audio_2s.mov",
           "HTTP 501 naming audio input not available; no data",
           "HTTP " + std::to_string(av.status) + " body=" + av.body.substr(0, 360),
           av.status == 501 && has(av.body, "audio input is not available") && !has(av.body, "\"data\""));
    const std::string aiv_body = "{\"input\":{\"video\":" + Json(videos_dir + "/video_motion_tone_audio_2s.mov").dump(-1) +
                                 ",\"use_audio_in_video\":true}}";
    const HttpResult aiv = post_json(f.service.port, "/v1/embeddings", aiv_body, 30);
    expect("T38-F-MISSING-AUDIO-IN-VIDEO-501", "use_audio_in_video=true on a vision-only instance returns 501 because the audio track tower is missing",
           "vision-only model dir; video=video_motion_tone_audio_2s.mov; use_audio_in_video=true",
           "HTTP 501 naming audio input not available; no data",
           "HTTP " + std::to_string(aiv.status) + " body=" + aiv.body.substr(0, 360),
           aiv.status == 501 && has(aiv.body, "audio input is not available") && !has(aiv.body, "\"data\""));
    const HttpResult image_after = post_json(f.service.port, "/v1/embeddings", image_body, 300);
    const Reply image_after_reply = parse_reply(image_after, 768);
    const double image_cos = image_reply.parsed && image_after_reply.parsed ? cosine(image_reply.values, image_after_reply.values) : -2.0;
    expect("T38-F-IMAGE-RECOVER", "valid image request recovers identically after missing-audio 501 rejections",
           "image=gradient PNG on vision-only instance", "HTTP 200; cosine>=0.999999 vs pre-rejection image response",
           reply_text(image_after, image_after_reply) + " cosine=" + fmt_double(image_cos, 9),
           image_before.status == 200 && image_reply.parsed && image_after.status == 200 && image_after_reply.parsed && image_cos >= 0.999999);
    finish_scenario(f, "vision-only", "T38-F");
  } else if (f.service.child.pid > 0) {
    stop_child(f.service.child);
  }

  // Machine-readable evidence report.
  if (const char *report_path = std::getenv("GHOSTANE_TEST_EVIDENCE_JSON"); report_path != nullptr && *report_path != '\0') {
    char stamp[64];
    const std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    utsname name{};
    ::uname(&name);
    auto S = [](const std::string &value) { return Json(value); };
    auto I = [](long long value) { return Json(value); };
    auto B = [](bool value) { return Json(value); };
    Json report = Json::object();
    report.set("issue", S("Ghost233/GhostAneEmbed#50"));
    report.set("ticket", S("T38 shared media context"));
    report.set("generated_at_utc", S(stamp));
    report.set("runtime_version", S("ghost-ane-embed 0.1.0"));
    report.set("host", S(std::string(name.sysname) + " " + name.release + " " + name.machine));
    report.set("reference_cases_sha256", S(reference_sha));
    Json inputs = Json::object();
    inputs.set("exe", S(exe));
    inputs.set("vision_model_dir_readonly", S(vision_model_dir));
    inputs.set("audio_model_dir_readonly", S(audio_model_dir));
    inputs.set("reference_dir", S(reference_dir));
    inputs.set("images_dir", S(images_dir));
    inputs.set("audio_dir", S(audio_dir));
    inputs.set("videos_dir", S(videos_dir));
    inputs.set("warm_cache_source_readonly", S(warm_cache_source));
    inputs.set("warm_audio_cache_source_readonly", S(warm_audio_source));
    inputs.set("temp_root_private", S(temp_root));
    inputs.set("temp_cache_clone", S(cache_dir));
    inputs.set("home", S(test_home));
    inputs.set("tmp", S(test_tmp));
    report.set("inputs", inputs);
    report.set("details", g_details);
    Json records = Json::array();
    for (const Record &record : g_records) {
      Json item = Json::object();
      item.set("id", S(record.id));
      item.set("title", S(record.title));
      item.set("input", S(record.input));
      item.set("expected", S(record.expected));
      item.set("actual", S(record.actual));
      item.set("pass", B(record.pass));
      records.push(item);
    }
    report.set("records", records);
    Json summary = Json::object();
    summary.set("checks", I(g_checks));
    summary.set("failures", I(g_failures));
    summary.set("all_passed", B(g_failures == 0));
    report.set("summary", summary);
    write_text(report_path, report.dump(2) + "\n");
  }

  std::error_code ec;
  fs::remove_all(temp_root, ec);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
