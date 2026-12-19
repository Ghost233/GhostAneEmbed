// Black-box acceptance tests for T45b native EmbeddingGemma 2 audio package
// auto-conversion: real ghost-ane-embed process, read-only official raw
// safetensors source, HTTP audio embeddings against official references,
// content-addressed generated/compiled caches, warm compile_calls=0 reuse,
// config/source invalidation, source immutability and honest 501 degradation
// for pure-text sources without audio weights. Skipped (exit 77) when the raw
// checkpoint or audio reference directory is not provided.

#include <arpa/inet.h>
#include <copyfile.h>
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
#include <iterator>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "gemma_audio_cache.h"
#include "gemma_audio_converter.h"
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

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

bool write_file(const std::string &path, const std::string &content) {
  std::error_code ec;
  fs::create_directories(fs::path(path).parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  return static_cast<bool>(out);
}

std::string make_temp_dir(const std::string &prefix, const std::string &parent) {
  std::error_code ec;
  fs::create_directories(parent, ec);
  std::string pattern = parent + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return std::string(created);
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

std::map<std::string, FileState> snapshot_tree(const std::string &root) {
  std::map<std::string, FileState> snapshot;
  std::error_code ec;
  const fs::path base(root);
  if (!fs::is_directory(base, ec)) return snapshot;
  for (fs::recursive_directory_iterator it(base, ec), end; !ec && it != end; it.increment(ec)) {
    const fs::file_status status = it->symlink_status(ec);
    if (ec || !fs::is_regular_file(status)) continue;
    const std::string relative = it->path().lexically_relative(base).generic_string();
    struct stat st {};
    if (::stat(it->path().c_str(), &st) != 0) continue;
    FileState state;
    state.inode = static_cast<std::uint64_t>(st.st_ino);
    state.mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
    state.bytes = static_cast<std::uint64_t>(st.st_size);
    try {
      state.sha256 = ghostane::sha256_file(it->path().string());
    } catch (...) {
      state.sha256 = "<unreadable>";
    }
    snapshot.emplace(relative, std::move(state));
  }
  return snapshot;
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
                  const std::vector<std::string> &env, const std::string &log_path) {
  Child child;
  child.output_path = log_path;
  std::error_code ec;
  fs::create_directories(fs::path(log_path).parent_path(), ec);
  const int out_fd = ::open(child.output_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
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
    ::usleep(20000);
    waited += 20;
  }
}

int stop_child(Child &child) {
  if (child.pid <= 0) return -1;
  ::kill(child.pid, SIGTERM);
  const int status = wait_for_exit(child.pid, 20000);
  child.pid = -1;
  return status;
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
  timeval timeout{300, 0};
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

struct AudioCase {
  std::string id;
  std::string audio_file;
  bool has_text = false;
  std::string text;
  int token_count = 0;
  std::vector<double> reference;
};

std::vector<AudioCase> load_audio_cases(const std::string &reference_dir) {
  std::vector<AudioCase> cases;
  try {
    const ghostane::Json doc = ghostane::Json::parse(read_file(reference_dir + "/audio_cases.json"));
    for (const ghostane::Json &item : doc.at("cases").as_array()) {
      AudioCase c;
      c.id = item.at("id").as_string();
      c.audio_file = item.at("audio_file").as_string();
      c.token_count = static_cast<int>(item.at("token_count").as_int64());
      if (const ghostane::Json *text = item.find("text"); text != nullptr && text->is_string()) {
        c.has_text = true;
        c.text = text->as_string();
      }
      for (const ghostane::Json &value : item.at("embedding").as_array()) c.reference.push_back(value.as_number());
      cases.push_back(std::move(c));
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "cannot load audio reference cases: %s\n", e.what());
  }
  return cases;
}

struct EmbedReply {
  int status = 0;
  std::string body;
  std::vector<double> embedding;
  int prompt_tokens = 0;
  bool valid = false;
};

std::string audio_request_body(const std::string &audio_path, const AudioCase &c) {
  std::string input = "{\"audio\":" + ghostane::json::quote(audio_path);
  if (c.has_text) input += ",\"text\":" + ghostane::json::quote(c.text);
  input += "}";
  return "{\"input\":" + input + "}";
}

EmbedReply request_embedding(std::uint16_t port, const std::string &body) {
  EmbedReply reply;
  const HttpResult http = http_request(port, "POST", "/v1/embeddings", body);
  reply.status = http.status;
  reply.body = http.body;
  if (http.status != 200) return reply;
  try {
    const ghostane::Json root = ghostane::Json::parse(http.body);
    const ghostane::Json &data = root.at("data").as_array().front();
    for (const ghostane::Json &value : data.at("embedding").as_array()) reply.embedding.push_back(value.as_number());
    if (const ghostane::Json *usage = root.find("usage"); usage != nullptr) {
      if (const ghostane::Json *pt = usage->find("prompt_tokens"); pt != nullptr && pt->is_number()) {
        reply.prompt_tokens = static_cast<int>(pt->as_int64());
      }
    }
    reply.valid = reply.embedding.size() == 768;
  } catch (...) {
    reply.valid = false;
  }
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
  double ready_ms = 0.0;
  std::string log;
};

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &home_dir, const std::string &tmp_dir, const std::string &log_path) {
  Service service;
  service.port = reserve_free_port();
  const std::vector<std::string> args = {"-m", model_dir, "--host", "127.0.0.1", "--port",
                                         std::to_string(service.port), "--cache-dir", cache_dir};
  service.child = spawn_child(exe, args, build_env(home_dir, tmp_dir), log_path);
  return service;
}

RunResult wait_ready(Service &service, int timeout_ms) {
  RunResult result;
  const auto started = std::chrono::steady_clock::now();
  auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  };
  bool connected = false;
  while (elapsed_ms() < timeout_ms) {
    if (try_connect(service.port, 50)) {
      connected = true;
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) {
      result.exited_early = true;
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
      break;
    }
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) {
      result.exited_early = true;
      service.child.pid = -1;
      break;
    }
    ::usleep(50000);
  }
  result.log = read_file(service.child.output_path);
  return result;
}

bool stop_service(Service &service, RunResult &run, const std::string &label) {
  const int status = stop_child(service.child);
  run.log = read_file(service.child.output_path);
  const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
  if (!ok) std::fprintf(stderr, "%s service exit status=%d\n", label.c_str(), status);
  return ok;
}

std::string find_log_line(const std::string &log, const std::string &needle) {
  std::size_t start = 0;
  while (start <= log.size()) {
    const std::size_t end = log.find('\n', start);
    const std::string line = log.substr(start, end == std::string::npos ? std::string::npos : end - start);
    if (line.find(needle) != std::string::npos) return line;
    if (end == std::string::npos) break;
    start = end + 1;
  }
  return "";
}

std::string field(const std::string &line, const std::string &key) {
  const std::string needle = key + "=";
  const std::size_t pos = line.find(needle);
  if (pos == std::string::npos) return "";
  const std::size_t start = pos + needle.size();
  const std::size_t end = line.find_first_of(" \t", start);
  return line.substr(start, end == std::string::npos ? std::string::npos : end - start);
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

bool clone_file(const std::string &from, const std::string &to) {
  std::error_code ec;
  fs::remove(to, ec);
  if (::copyfile(from.c_str(), to.c_str(), nullptr, COPYFILE_CLONE) == 0) return true;
  ec.clear();
  fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec);
  return !ec;
}

bool same_device(const std::string &a, const std::string &b) {
  struct stat sa {};
  struct stat sb {};
  if (::stat(a.c_str(), &sa) != 0) return false;
  std::error_code ec;
  fs::create_directories(b, ec);
  if (::stat(b.c_str(), &sb) != 0) return false;
  return sa.st_dev == sb.st_dev;
}

bool make_source_variant(const std::string &raw_dir, const std::string &out_dir, bool config_change,
                         std::string *error) {
  std::error_code ec;
  fs::create_directories(out_dir, ec);
  if (ec) {
    *error = ec.message();
    return false;
  }
  const std::string config = read_file(raw_dir + "/config.json");
  if (config.empty()) {
    *error = "raw config missing";
    return false;
  }
  if (!write_file(out_dir + "/config.json", config_change ? config + "\n" : config)) {
    *error = "cannot write config";
    return false;
  }
  if (!clone_file(raw_dir + "/tokenizer.json", out_dir + "/tokenizer.json")) {
    *error = "cannot clone tokenizer.json";
    return false;
  }
  if (!clone_file(raw_dir + "/model.safetensors", out_dir + "/model.safetensors")) {
    *error = "cannot clone model.safetensors";
    return false;
  }
  if (!config_change) {
    // Flip one low mantissa bit in one real audio weight so the source SHA and
    // generated weight.bin change while all values stay finite.
    const std::string path = out_dir + "/model.safetensors";
    std::ifstream in(path, std::ios::binary);
    std::uint64_t header_length = 0;
    in.read(reinterpret_cast<char *>(&header_length), sizeof(header_length));
    std::string header_text(static_cast<std::size_t>(header_length), '\0');
    in.read(header_text.data(), static_cast<std::streamsize>(header_length));
    in.close();
    try {
      const ghostane::Json header = ghostane::Json::parse(header_text);
      const ghostane::Json &entry =
          header.at("audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight");
      const std::int64_t offset = entry.at("data_offsets").as_array().front().as_int64();
      const int fd = ::open(path.c_str(), O_RDWR);
      if (fd < 0) {
        *error = "cannot open cloned model.safetensors";
        return false;
      }
      const off_t at = static_cast<off_t>(8 + header_length + static_cast<std::uint64_t>(offset));
      std::uint8_t bytes[2] = {0, 0};
      if (::pread(fd, bytes, 2, at) != 2) {
        ::close(fd);
        *error = "cannot read cloned audio weight";
        return false;
      }
      bytes[0] ^= 0x01;
      if (::pwrite(fd, bytes, 2, at) != 2 || ::fsync(fd) != 0) {
        ::close(fd);
        *error = "cannot mutate cloned audio weight";
        return false;
      }
      ::close(fd);
    } catch (const std::exception &e) {
      *error = std::string("cannot parse cloned safetensors header: ") + e.what();
      return false;
    }
  }
  return true;
}

bool validate_caches_for_run(const std::string &raw_dir, const std::string &cache_dir, const std::string &log,
                             const std::string &label, std::string *generated_key_out,
                             std::string *compiled_key_out, std::string *package_sha_out) {
  const std::string conversion_line = find_log_line(log, "gemma audio native conversion ready:");
  const std::string tower_line = find_log_line(log, "gemma audio tower ready:");
  const std::string generated_key = field(conversion_line, "key");
  const std::string compiled_key = field(tower_line, "key");
  if (generated_key_out) *generated_key_out = generated_key;
  if (compiled_key_out) *compiled_key_out = compiled_key;
  ghostane::CoreMlSourceFingerprint source;
  std::string error;
  if (!ghostane::compute_gemma_audio_source_fingerprint(raw_dir, &source, &error)) {
    check(false, label + ": live raw audio source fingerprint: " + error);
    return false;
  }
  const ghostane::CoreMlCacheConfig generation_config = ghostane::gemma_audio_cache_config("");
  const ghostane::CoreMlCachePaths generation_paths =
      ghostane::gemma_audio_generated_cache_paths(cache_dir, ghostane::gemma_audio_generated_cache_key(source, generation_config));
  std::string reason;
  const auto gen_validation =
      ghostane::validate_coreml_cache_entry(generation_paths, source, generation_config, &reason);
  check(gen_validation == ghostane::CoreMlCacheValidation::kHit && generation_paths.entry_dir.find(generated_key) != std::string::npos,
        label + ": generated audio cache manifest/package/report checksums verify as a hit (key=" + generated_key + ", " + reason + ")");
  check(fs::is_regular_file(generation_paths.artifact_dir + "/Manifest.json") &&
            fs::is_regular_file(generation_paths.artifact_dir + "/Data/com.apple.CoreML/model.mlmodel") &&
            fs::is_regular_file(generation_paths.artifact_dir + "/Data/com.apple.CoreML/weights/weight.bin") &&
            fs::is_regular_file(generation_paths.entry_dir + "/conversion_report.json") &&
            fs::is_regular_file(generation_paths.manifest_path),
        label + ": content-addressed audio_generated entry contains package, conversion report and manifest");
  try {
    const ghostane::Json report = ghostane::Json::parse(read_file(generation_paths.entry_dir + "/conversion_report.json"));
    const ghostane::Json &weights = report.at("weights");
    const ghostane::Json &package = report.at("package");
    const bool report_ok = report.at("bucket_tokens").as_int64() == 512 && report.at("profile").as_string() == "fp16" &&
                           report.at("target_compute_units").as_string() == "cpuAndNeuralEngine" &&
                           weights.at("overflow_count").as_int64() == 0 && weights.at("nonfinite_count").as_int64() == 0 &&
                           weights.at("tensors").as_int64() == 248 &&
                           package.at("operations").as_int64() == 3069 && package.at("weight_blobs").as_int64() == 277 &&
                           package.at("model_mlmodel_bytes").as_int64() == 372673 &&
                           package.at("weight_bin_bytes").as_int64() == 586417088;
    check(report_ok, label + ": conversion report records bucket/profile/device/248 weights/3069 ops/277 blobs and clean FP16 stats");
    if (package_sha_out) *package_sha_out = package.at("weight_bin_sha256").as_string();
  } catch (const std::exception &e) {
    check(false, label + ": conversion report parses: " + e.what());
  }
  ghostane::CoreMlSourceFingerprint compile_source;
  error.clear();
  if (!ghostane::fingerprint_gemma_audio_compiled_source(generation_paths.artifact_dir, &source, &compile_source, &error)) {
    check(false, label + ": compiled audio source fingerprint: " + error);
    return false;
  }
  ghostane::CoreMlCacheManifest compiled_manifest;
  std::string manifest_error;
  const ghostane::CoreMlCachePaths compiled_paths =
      ghostane::gemma_audio_compiled_cache_paths(cache_dir, compiled_key);
  bool manifest_ok = false;
  try {
    manifest_ok = ghostane::coreml_manifest_from_json(ghostane::Json::parse(read_file(compiled_paths.manifest_path)),
                                                      &compiled_manifest, &manifest_error);
  } catch (const std::exception &e) {
    manifest_error = e.what();
  }
  check(manifest_ok && compiled_manifest.artifact_directory == "EmbeddingGemma2Audio.mlmodelc" &&
            compiled_manifest.config.converter_version == ghostane::kGemmaAudioConverterVersion &&
            compiled_manifest.config.function_name == "audio_512" && compiled_manifest.config.bucket_tokens == 512 &&
            compiled_manifest.config.compute_units == "cpuAndNeuralEngine" &&
            compiled_manifest.config.profile == "fp16",
        label + ": compiled audio manifest records audio_512/fp16/cpuAndNeuralEngine/converter version");
  if (manifest_ok) {
    // Validate with the actual OS version recorded in the manifest so the
    // recomputed key uses the same runtime config as the service process.
    const ghostane::CoreMlCacheConfig compile_config =
        ghostane::gemma_audio_cache_config(compiled_manifest.config.os_version);
    check(ghostane::compute_coreml_cache_key(compile_source, compile_config) == compiled_key,
          label + ": compiled cache key recomputes from generated package + raw source + runtime config");
    reason.clear();
    check(ghostane::validate_coreml_cache_entry(compiled_paths, compile_source, compile_config, &reason) ==
              ghostane::CoreMlCacheValidation::kHit,
          label + ": compiled audio cache artifact validates checksum manifest (" + reason + ")");
  }
  return true;
}

bool send_suite(Service &service, const std::vector<AudioCase> &cases, const std::string &audio_dir,
                const std::string &label, std::vector<std::vector<double>> *outputs) {
  bool all_ok = true;
  for (const AudioCase &c : cases) {
    const auto started = std::chrono::steady_clock::now();
    const EmbedReply reply =
        request_embedding(service.port, audio_request_body(audio_dir + "/" + c.audio_file, c));
    const double elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    bool finite = true;
    for (double v : reply.embedding) finite = finite && std::isfinite(v);
    const double norm = l2_norm(reply.embedding);
    const double cos = reply.valid ? cosine(reply.embedding, c.reference) : -2.0;
    const bool ok = reply.status == 200 && reply.valid && finite && std::fabs(norm - 1.0) <= 1e-5 && cos >= 0.999 &&
                    reply.prompt_tokens == c.token_count;
    all_ok = all_ok && ok;
    std::printf("%s %-36s audio=%s text=%s http=%d dims=%zu norm=%.9f cosine=%.9f prompt_tokens=%d/%d finite=%s latency_ms=%.3f\n",
                ok ? "PASS" : "FAIL", c.id.c_str(), c.audio_file.c_str(),
                c.has_text ? ghostane::json::quote(c.text).c_str() : "<none>", reply.status, reply.embedding.size(), norm,
                cos, reply.prompt_tokens, c.token_count, finite ? "true" : "false", elapsed);
    if (outputs) outputs->push_back(reply.embedding);
    if (!ok && reply.status != 200) std::printf("  body: %.500s\n", reply.body.c_str());
  }
  check(all_ok, label + ": all 6 real HTTP audio requests pass finite/768d/L2/cosine>=0.999/token-count checks");
  return all_ok;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <ghost-ane-embed> <raw-safetensors-dir> <audio-dir> <reference-dir>\n", argv[0]);
    return 2;
  }
  const std::string exe = argv[1];
  const std::string raw_dir = argv[2];
  const std::string audio_dir = argv[3];
  const std::string reference_dir = argv[4];
  if (raw_dir.empty() || ::access(raw_dir.c_str(), R_OK) != 0 || !fs::is_regular_file(reference_dir + "/audio_cases.json")) {
    std::printf("SKIP  raw EmbeddingGemma 2 safetensors directory or audio reference not provided\n");
    return 77;
  }
  const std::vector<AudioCase> cases = load_audio_cases(reference_dir);
  if (cases.size() != 6) {
    std::fprintf(stderr, "expected 6 official audio reference cases, found %zu\n", cases.size());
    return 2;
  }
  const char *work_env = std::getenv("GHOSTANE_T45B_WORK_DIR");
  const std::string work_parent = work_env && *work_env ? work_env : (std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp");
  const std::string work = make_temp_dir("ghostane-t45b-audio-blackbox", work_parent);
  const std::string cache = work + "/cache";
  const std::string logs = work + "/logs";
  const std::string home = std::getenv("GHOSTANE_T45B_HOME") ? std::getenv("GHOSTANE_T45B_HOME") : "/tmp/ghostane-t45b-home";
  const std::string tmpdir = std::getenv("GHOSTANE_T45B_TMPDIR") ? std::getenv("GHOSTANE_T45B_TMPDIR") : "/tmp/ghostane-t45b-tmp";
  std::error_code ec;
  fs::create_directories(cache, ec);
  fs::create_directories(logs, ec);
  fs::create_directories(home, ec);
  fs::create_directories(tmpdir, ec);
  std::printf("work=%s\ncache=%s\nraw=%s\n", work.c_str(), cache.c_str(), raw_dir.c_str());
  std::printf("reference profile=%s\n", "official-pytorch-fp32-cpu");

  const auto source_before = snapshot_tree(raw_dir);
  check(!source_before.empty(), "official raw source snapshot captured before cold conversion");
  const auto started_all = std::chrono::steady_clock::now();

  std::printf("\n[cold start: native audio conversion + Core ML compile, no --mmproj]\n");
  Service cold = start_service(exe, raw_dir, cache, home, tmpdir, logs + "/cold-service.log");
  RunResult cold_run = wait_ready(cold, 300000);
  check(cold_run.ready, "cold raw service becomes ready (/health 200 ok)");
  if (!cold_run.ready) std::printf("cold log tail:\n%.4000s\n", cold_run.log.substr(cold_run.log.size() > 4000 ? cold_run.log.size() - 4000 : 0).c_str());
  const HttpResult props = http_request(cold.port, "GET", "/props", "");
  check(props.status == 200 && has(props.body, "\"audio\""), "cold /props advertises audio modality from raw safetensors source");
  std::vector<std::vector<double>> cold_outputs;
  if (cold_run.ready) send_suite(cold, cases, audio_dir, "cold", &cold_outputs);
  cold_run.log = read_file(cold.child.output_path);
  const std::string cold_conv_line = find_log_line(cold_run.log, "gemma audio native conversion ready:");
  check(has(cold_conv_line, "decision=generated") && has(cold_conv_line, "bucket_tokens=512") &&
            has(cold_conv_line, "layers=12") && has(cold_conv_line, "ops=3069") && has(cold_conv_line, "blobs=277") &&
            has(cold_conv_line, "weight_bytes=586417088") && number_field(cold_conv_line, "conversion_ms") > 0.0,
        "cold audio request records native conversion generated with real timing/ops/weights");
  const std::string cold_tower_line = find_log_line(cold_run.log, "gemma audio tower ready:");
  check(has(cold_tower_line, "function=audio_512") && has(cold_tower_line, "profile=fp16") &&
            has(cold_tower_line, "compute_units=cpuAndNeuralEngine") && has(cold_tower_line, "cache_decision=miss") &&
            has(cold_tower_line, "cache_action=compile") && has(cold_tower_line, "compile_calls=1") &&
            number_field(cold_tower_line, "compile_ms") > 0.0 && number_field(cold_tower_line, "load_ms") > 0.0,
        "cold audio tower compiles once and loads via cpuAndNeuralEngine fp16");
  const std::string cold_plan_line = find_log_line(cold_run.log, "compute plan: function=audio_512");
  check(has(cold_plan_line, "ops=3069") && has(cold_plan_line, "neural_engine ops=2414") &&
            has(cold_plan_line, "weight=0.972448") && has(cold_plan_line, "cpu ops=26"),
        "cold compute plan assigns 2414/3069 ops and 97.2448% weight to the Neural Engine");
  std::string cold_gen_key;
  std::string cold_compiled_key;
  std::string cold_weight_sha;
  validate_caches_for_run(raw_dir, cache, cold_run.log, "cold", &cold_gen_key, &cold_compiled_key, &cold_weight_sha);
  check(!cold_gen_key.empty() && !cold_compiled_key.empty() && cold_gen_key != cold_compiled_key,
        "generated-package key and compiled-artifact key are distinct content-addressed entries");
  // Persist the authoritative generated/compiled caches for the warm run.
  check(stop_service(cold, cold_run, "cold"), "cold service shuts down cleanly on SIGTERM");
  const auto source_after_cold = snapshot_tree(raw_dir);
  bool unchanged_cold = source_before.size() == source_after_cold.size();
  if (unchanged_cold) {
    for (const auto &[path, state] : source_before) {
      const auto it = source_after_cold.find(path);
      if (it == source_after_cold.end() || !(it->second == state)) unchanged_cold = false;
    }
  }
  check(unchanged_cold, "source directory inode/mtime/size/SHA-256 unchanged after cold conversion/compile");
  const std::string gen_manifest_before = read_file(cache + "/audio_generated/" + cold_gen_key + "/manifest.json");
  const std::string compile_manifest_before = read_file(cache + "/coreml_audio/" + cold_compiled_key + "/manifest.json");

  std::printf("\n[warm restart: generated package + compiled artifact cache hits, compile_calls=0]\n");
  const double cold_ready_ms = cold_run.ready_ms;
  Service warm = start_service(exe, raw_dir, cache, home, tmpdir, logs + "/warm-service.log");
  // External-volume cold page loading can make the warm text artifact load
  // slower than 180 s even though no compilation occurs (compile_calls=0).
  RunResult warm_run = wait_ready(warm, 420000);
  check(warm_run.ready, "warm raw service becomes ready (/health 200 ok)");
  if (!warm_run.ready) std::printf("warm log tail:\n%.4000s\n", warm_run.log.substr(warm_run.log.size() > 4000 ? warm_run.log.size() - 4000 : 0).c_str());
  std::vector<std::vector<double>> warm_outputs;
  if (warm_run.ready) send_suite(warm, cases, audio_dir, "warm", &warm_outputs);
  warm_run.log = read_file(warm.child.output_path);
  const std::string warm_conv_line = find_log_line(warm_run.log, "gemma audio native conversion ready:");
  check(has(warm_conv_line, "decision=cache-hit") && field(warm_conv_line, "key") == cold_gen_key &&
            number_field(warm_conv_line, "conversion_ms") == 0.0 &&
            number_field(warm_conv_line, "validate_ms") > 0.0 &&
            has(warm_conv_line, "manifest and artifact checksums verified"),
        "warm audio request reuses validated generated package without conversion");
  const std::string warm_tower_line = find_log_line(warm_run.log, "gemma audio tower ready:");
  check(has(warm_tower_line, "cache_decision=hit") && has(warm_tower_line, "cache_action=load") &&
            field(warm_tower_line, "key") == cold_compiled_key && has(warm_tower_line, "compile_calls=0") &&
            number_field(warm_tower_line, "compile_ms") == 0.0 && number_field(warm_tower_line, "load_ms") > 0.0,
        "warm audio tower hits compiled content-addressed cache with compile_calls=0");
  bool max_diff_ok = cold_outputs.size() == warm_outputs.size() && !cold_outputs.empty();
  double max_diff = 0.0;
  if (max_diff_ok) {
    for (std::size_t i = 0; i < cold_outputs.size(); ++i) {
      if (cold_outputs[i].size() != warm_outputs[i].size()) {
        max_diff_ok = false;
        break;
      }
      for (std::size_t j = 0; j < cold_outputs[i].size(); ++j) {
        max_diff = std::max(max_diff, std::fabs(cold_outputs[i][j] - warm_outputs[i][j]));
      }
    }
  }
  check(max_diff_ok && max_diff <= 1e-6, "warm cache-hit output vectors match cold conversion vectors (max abs diff " + std::to_string(max_diff) + ")");
  check(read_file(cache + "/audio_generated/" + cold_gen_key + "/manifest.json") == gen_manifest_before &&
            read_file(cache + "/coreml_audio/" + cold_compiled_key + "/manifest.json") == compile_manifest_before,
        "warm hit leaves generated and compiled cache manifests untouched");
  check(stop_service(warm, warm_run, "warm"), "warm service shuts down cleanly on SIGTERM");
  std::printf("  timing: cold ready %.1f ms, warm ready %.1f ms\n", cold_ready_ms, warm_run.ready_ms);

  // Source/config invalidation variants (created outside the repository from
  // the same read-only raw source when the work filesystem allows cloning).
  const bool can_variant = same_device(raw_dir, work);
  std::string config_gen_key;
  std::string config_compiled_key;
  std::string config_weight_sha;
  if (can_variant) {
    std::printf("\n[config.json change invalidates generated + compiled audio caches]\n");
    const std::string variant = work + "/sources/config-variant";
    std::string variant_error;
    const bool made = make_source_variant(raw_dir, variant, true, &variant_error);
    check(made, "config-change variant cloned from read-only source: " + variant_error);
    if (made) {
      const auto config_before = snapshot_tree(variant);
      Service svc = start_service(exe, variant, cache, home, tmpdir, logs + "/config-variant-service.log");
      RunResult run = wait_ready(svc, 300000);
      check(run.ready, "config-change variant service becomes ready");
      if (run.ready) {
        const EmbedReply reply = request_embedding(svc.port, audio_request_body(audio_dir + "/" + cases[0].audio_file, cases[0]));
        check(reply.status == 200 && reply.valid, "config-change variant serves audio after invalidation");
      }
      run.log = read_file(svc.child.output_path);
      const std::string conv_line = find_log_line(run.log, "gemma audio native conversion ready:");
      const std::string tower_line = find_log_line(run.log, "gemma audio tower ready:");
      config_gen_key = field(conv_line, "key");
      config_compiled_key = field(tower_line, "key");
      check(has(conv_line, "decision=generated") && !config_gen_key.empty() && config_gen_key != cold_gen_key &&
                has(tower_line, "cache_decision=miss") && has(tower_line, "cache_action=compile") &&
                has(tower_line, "compile_calls=1"),
            "config.json change selects new generated and compiled audio cache entries (no stale reuse)");
      validate_caches_for_run(variant, cache, run.log, "config-variant", nullptr, nullptr, &config_weight_sha);
      check(stop_service(svc, run, "config-variant"), "config-change variant service shuts down cleanly");
      const auto config_after = snapshot_tree(variant);
      bool unchanged = config_before.size() == config_after.size();
      if (unchanged) {
        for (const auto &[path, state] : config_before) {
          const auto it = config_after.find(path);
          if (it == config_after.end() || !(it->second == state)) unchanged = false;
        }
      }
      check(unchanged, "config-change variant source remains unchanged by conversion");
    }
  } else {
    std::printf("SKIP  config/source invalidation variants skipped: work dir is on a different filesystem from the raw source\n");
  }

  std::string mutated_gen_key;
  std::string mutated_compiled_key;
  std::string mutated_weight_sha;
  if (can_variant) {
    std::printf("\n[model.safetensors change invalidates generated + compiled audio caches]\n");
    const std::string variant = work + "/sources/source-variant";
    std::string variant_error;
    const bool made = make_source_variant(raw_dir, variant, false, &variant_error);
    check(made, "weight-change variant cloned and one audio weight bit flipped: " + variant_error);
    if (made) {
      const std::string raw_sha = ghostane::sha256_file(raw_dir + "/model.safetensors");
      const std::string variant_sha = ghostane::sha256_file(variant + "/model.safetensors");
      check(raw_sha != variant_sha, "weight-change variant model.safetensors SHA-256 differs from official read-only source");
      const auto variant_before = snapshot_tree(variant);
      Service svc = start_service(exe, variant, cache, home, tmpdir, logs + "/source-variant-service.log");
      RunResult run = wait_ready(svc, 300000);
      check(run.ready, "weight-change variant service becomes ready");
      if (run.ready) {
        const EmbedReply reply = request_embedding(svc.port, audio_request_body(audio_dir + "/" + cases[0].audio_file, cases[0]));
        check(reply.status == 200 && reply.valid, "weight-change variant serves audio after invalidation");
      }
      run.log = read_file(svc.child.output_path);
      const std::string conv_line = find_log_line(run.log, "gemma audio native conversion ready:");
      const std::string tower_line = find_log_line(run.log, "gemma audio tower ready:");
      mutated_gen_key = field(conv_line, "key");
      mutated_compiled_key = field(tower_line, "key");
      check(has(conv_line, "decision=generated") && !mutated_gen_key.empty() && mutated_gen_key != cold_gen_key &&
                (config_gen_key.empty() || mutated_gen_key != config_gen_key) && has(tower_line, "cache_decision=miss") &&
                has(tower_line, "cache_action=compile") && has(tower_line, "compile_calls=1"),
            "model.safetensors change selects new generated and compiled audio cache entries (no stale reuse)");
      validate_caches_for_run(variant, cache, run.log, "source-variant", nullptr, nullptr, &mutated_weight_sha);
      if (!mutated_weight_sha.empty() && !cold_weight_sha.empty()) {
        check(mutated_weight_sha != cold_weight_sha, "audio weight change propagates to a new generated weight.bin SHA-256");
      }
      check(stop_service(svc, run, "source-variant"), "weight-change variant service shuts down cleanly");
      const auto variant_after = snapshot_tree(variant);
      bool unchanged = variant_before.size() == variant_after.size();
      if (unchanged) {
        for (const auto &[path, state] : variant_before) {
          const auto it = variant_after.find(path);
          if (it == variant_after.end() || !(it->second == state)) unchanged = false;
        }
      }
      check(unchanged, "weight-change variant source remains unchanged by conversion");
    }
  }

  // Missing audio weights: pure-text raw safetensors directory provided by
  // external fixture (runtime never synthesizes or strips weights itself).
  const char *pure_env = std::getenv("GHOSTANE_T45B_PURE_TEXT_RAW_DIR");
  if (pure_env && *pure_env) {
    const std::string pure_dir = pure_env;
    std::printf("\n[pure-text raw safetensors directory without audio weights: honest unavailable + HTTP 501]\n");
    ghostane::GemmaAudioWeightReport report;
    std::string error;
    const auto inspection = ghostane::inspect_gemma_audio_safetensors_weights(pure_dir, &report, &error);
    check(inspection == ghostane::GemmaAudioWeightInspection::kAbsent && error.empty() &&
              report.observed_audio_tensors == 0 && has(report.first_problem, "no audio_tower"),
          "external pure-text fixture has zero audio_tower/embed_audio tensors and is cleanly absent");
    const std::string pure_cache = work + "/cache-pure-text";
    fs::create_directories(pure_cache, ec);
    Service svc = start_service(exe, pure_dir, pure_cache, home, tmpdir, logs + "/pure-text-service.log");
    RunResult run = wait_ready(svc, 300000);
    check(run.ready, "pure-text raw directory service becomes ready with text trunk available");
    if (run.ready) {
      const HttpResult props = http_request(svc.port, "GET", "/props", "");
      check(props.status == 200 && has(props.body, "\"modalities\":[\"text\"]") && !has(props.body, "\"audio\""),
            "pure-text /props advertises only text and never claims audio");
      const HttpResult models = http_request(svc.port, "GET", "/v1/models", "");
      check(models.status == 200 && has(models.body, "\"modalities\":[\"text\"]") && !has(models.body, "\"audio\""),
            "pure-text /v1/models advertises only text and never claims audio");
      const EmbedReply audio = request_embedding(svc.port, audio_request_body(audio_dir + "/" + cases[0].audio_file, cases[0]));
      check(audio.status == 501 && has(audio.body, "audio input is not available") &&
                has(audio.body, "no audio resources"),
            "audio request on pure-text source returns HTTP 501 honest unavailable diagnostic");
      const EmbedReply text = request_embedding(svc.port, "{\"input\":\"hello world\"}");
      check(text.status == 200 && text.valid, "text request on pure-text source remains HTTP 200 / 768d");
      const EmbedReply after = request_embedding(svc.port, "{\"input\":\"hello world\"}");
      bool same = after.status == 200 && after.embedding.size() == text.embedding.size() && !text.embedding.empty();
      if (same) {
        for (std::size_t i = 0; i < text.embedding.size(); ++i) {
          if (text.embedding[i] != after.embedding[i]) same = false;
        }
      }
      check(same, "pure-text service recovers text requests after audio 501 rejection");
      run.log = read_file(svc.child.output_path);
      const std::string audio_log = find_log_line(run.log, "gemma audio tower:");
      check(has(audio_log, "state=unavailable") && has(audio_log, "available=no") && has(audio_log, "no audio weights"),
            "startup log records honest unavailable audio tower reason");
      check(!fs::exists(pure_cache + "/audio_generated"), "pure-text run performs no audio package conversion");
    }
    check(stop_service(svc, run, "pure-text"), "pure-text service shuts down cleanly on SIGTERM");
  } else {
    std::printf("\nSKIP  pure-text raw fixture not provided via GHOSTANE_T45B_PURE_TEXT_RAW_DIR\n");
  }

  std::printf("\n[read-only official source preservation and cleanup]\n");
  const auto source_after = snapshot_tree(raw_dir);
  bool unchanged = source_before.size() == source_after.size();
  if (unchanged) {
    for (const auto &[path, state] : source_before) {
      const auto it = source_after.find(path);
      if (it == source_after.end() || !(it->second == state)) unchanged = false;
    }
  }
  check(unchanged, "official raw source directory inode/mtime/size/SHA-256 unchanged after all cold/warm runs");
  const auto total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started_all).count();
  std::printf("\n%d checks, %d failures (total %.1f s)\n", g_checks, g_failures, total_ms / 1000.0);
  return g_failures == 0 ? 0 : 1;
}
