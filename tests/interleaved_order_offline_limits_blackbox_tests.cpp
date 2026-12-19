// Black-box acceptance tests for T54a1 interleaved input order and offline
// limits across EmbeddingGemma 2 and WeMM-Embedding-Omni-0.9B.
// Drives the real ghost-ane-embed process over public CLI/HTTP only, against
// external official references. Every check records input, expected and actual
// result for docs/evidence. No Python or network download is used at runtime.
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
#include "json_dom.h"
#include "wemm_npz.h"

extern char **environ;
namespace fs = std::filesystem;
using ghostane::Json;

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

void expect(const std::string &id, const std::string &title, const std::string &input,
            const std::string &expected, const std::string &actual, bool pass) {
  ++g_checks;
  if (!pass) ++g_failures;
  std::printf("%s %-48s %s\n", pass ? "ok  " : "FAIL", id.c_str(), title.c_str());
  std::printf("     input:    %s\n     expected: %s\n     actual:   %s\n",
              input.c_str(), expected.c_str(), actual.c_str());
  g_records.push_back(Record{id, title, input, expected, actual, pass});
}

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

std::string fmt_double(double value, int precision = 9) {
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

std::string base64_encode(const std::string &bytes) {
  static const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes.size() + 2) / 3) * 4);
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

std::string data_uri(const std::string &path, const std::string &mime) {
  return "data:" + mime + ";base64," + base64_encode(read_file(path));
}

std::string data_uri_for_media(const std::string &path, bool image) {
  if (!image) return data_uri(path, "audio/wav");
  if (path.size() >= 4 && path.compare(path.size() - 4, 4, ".png") == 0) return data_uri(path, "image/png");
  if (path.size() >= 4 && path.compare(path.size() - 4, 4, ".jpg") == 0) return data_uri(path, "image/jpeg");
  if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".jpeg") == 0) return data_uri(path, "image/jpeg");
  if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".webp") == 0) return data_uri(path, "image/webp");
  return data_uri(path, "image/png");
}

std::vector<float> float_vector(const Json &node) {
  std::vector<float> out;
  for (const Json &item : node.as_array()) out.push_back(static_cast<float>(item.as_number()));
  return out;
}

double cosine(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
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
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return worst;
}

bool finite_vector(const std::vector<float> &v) {
  for (const float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

// -------------------------- filesystem / process ---------------------------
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

bool build_combined_model(const std::string &vision_model_dir, const std::string &audio_model_dir,
                          const std::string &both_dir) {
  std::error_code ec;
  fs::create_directories(both_dir, ec);
  if (ec) return false;
  const fs::path vision(vision_model_dir);
  const fs::path both(both_dir);
  for (const std::string &entry : {"EmbeddingGemma2Text.mlpackage", "embeddings.bf16", "tokenizer.json",
                                   "EmbeddingGemma2Vision.mlpackage", "position_embeddings.f16"}) {
    if (!copy_source_entry(vision / entry, both / entry)) return false;
  }
  return copy_source_entry(fs::path(audio_model_dir) / "EmbeddingGemma2Audio.mlpackage",
                           both / "EmbeddingGemma2Audio.mlpackage");
}

bool seed_compiled_artifact(const std::string &model_dir, const std::string &cache_dir,
                            const std::string &model_name, const std::string &function_name) {
  std::error_code ec;
  const fs::path root = fs::path(cache_dir) / "coreml";
  ghostane::CoreMlCacheManifest source_manifest;
  bool found = false;
  if (fs::is_directory(root, ec)) {
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
      const fs::path manifest_path = it->path() / "manifest.json";
      if (!fs::is_regular_file(manifest_path, ec)) continue;
      try {
        ghostane::CoreMlCacheManifest manifest;
        std::string error;
        if (ghostane::coreml_manifest_from_json(Json::parse(read_file(manifest_path.string())), &manifest, &error) &&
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
  ghostane::CoreMlSourceFingerprint source;
  std::string error;
  if (!ghostane::compute_coreml_source_fingerprint(model_dir, &source, &error)) return false;
  const std::string key = ghostane::compute_coreml_cache_key(source, source_manifest.config);
  const ghostane::CoreMlCachePaths paths = ghostane::coreml_cache_paths(cache_dir, key);
  if (fs::is_regular_file(paths.manifest_path, ec)) return true;
  const fs::path source_artifact = root / source_manifest.cache_key / ghostane::kCoreMlArtifactDirName;
  if (!fs::is_directory(source_artifact, ec)) return false;
  fs::create_directories(paths.entry_dir, ec);
  if (!clone_regular_files(source_artifact, paths.artifact_dir)) return false;
  ghostane::CoreMlCacheManifest manifest;
  if (!ghostane::build_coreml_cache_manifest(source, source_manifest.config, paths.artifact_dir, &manifest, &error)) {
    return false;
  }
  return ghostane::write_coreml_manifest_atomic(paths.manifest_path, manifest, &error);
}

std::string make_temp_root() {
  std::string parent;
  if (const char *configured = std::getenv("GHOSTANE_T54A1_WORK_ROOT")) {
    if (*configured != '\0') parent = configured;
  }
  if (parent.empty()) {
    if (const char *tmp = std::getenv("TMPDIR")) {
      if (*tmp != '\0') parent = tmp;
    }
  }
  if (parent.empty()) parent = "/tmp";
  std::error_code ec;
  fs::create_directories(parent, ec);
  std::string templ = parent + "/ghostane-t54a1-blackbox-XXXXXX";
  std::vector<char> buffer(templ.begin(), templ.end());
  buffer.push_back('\0');
  char *made = ::mkdtemp(buffer.data());
  return made != nullptr ? std::string(made) : std::string();
}

struct Child {
  pid_t pid = -1;
  std::string output_path;
};

Child spawn_child(const std::string &exe, const std::vector<std::string> &args, const std::string &log_path) {
  Child child;
  child.output_path = log_path;
  const int out_fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (out_fd < 0) std::exit(2);
  std::vector<char *> argv;
  argv.push_back(const_cast<char *>(exe.c_str()));
  for (const std::string &arg : args) argv.push_back(const_cast<char *>(arg.c_str()));
  argv.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDERR_FILENO);
  posix_spawn_file_actions_addclose(&actions, out_fd);
  const int rc = posix_spawn(&child.pid, exe.c_str(), &actions, nullptr, argv.data(), environ);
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

struct HttpResult {
  bool connected = false;
  int status = 0;
  std::string body;
};

HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body, int timeout_s = 300) {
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

HttpResult get(std::uint16_t port, const std::string &path, int timeout_s = 15) {
  return http_request(port, "GET", path, "", timeout_s);
}
HttpResult post_json(std::uint16_t port, const std::string &body, int timeout_s = 300) {
  return http_request(port, "POST", "/v1/embeddings", body, timeout_s);
}

struct Service {
  Child child;
  std::uint16_t port = 0;
  std::string model_dir;
  std::string cache_dir;
  std::vector<std::string> args;
};

Service start_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &work_dir, const std::vector<std::string> &extra_args) {
  Service service;
  service.model_dir = model_dir;
  service.cache_dir = cache_dir;
  service.port = reserve_free_port();
  service.args = {"-m", model_dir, "--host", "127.0.0.1", "--port", std::to_string(service.port),
                  "--cache-dir", cache_dir};
  service.args.insert(service.args.end(), extra_args.begin(), extra_args.end());
  service.child = spawn_child(exe, service.args, work_dir + "/service.log");
  return service;
}

bool wait_ready(Service &service, int timeout_ms, int *loading_samples = nullptr) {
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    const HttpResult health = get(service.port, "/health", 5);
    if (health.status == 200 && has(health.body, "\"ok\"")) return true;
    if (health.status == 503 && loading_samples != nullptr) ++*loading_samples;
    int status = 0;
    if (::waitpid(service.child.pid, &status, WNOHANG) == service.child.pid) return false;
    if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count() >
        timeout_ms) {
      return false;
    }
    ::usleep(30 * 1000);
  }
}

// -------------------------- response / references --------------------------
struct Reply {
  bool parsed = false;
  long long dimensions = 0;
  long long prompt_tokens = -1;
  long long total_tokens = -1;
  std::string function;
  std::vector<long long> indices;
  std::vector<std::vector<float>> vectors;
};

Reply parse_reply(const HttpResult &result) {
  Reply reply;
  if (result.status != 200) return reply;
  try {
    const Json root = Json::parse(result.body);
    if (root.find("error") != nullptr) return reply;
    reply.dimensions = root.at("dimensions").as_int64();
    if (const Json *f = root.find("function"); f != nullptr && f->is_string()) reply.function = f->as_string();
    const Json &usage = root.at("usage");
    reply.prompt_tokens = usage.at("prompt_tokens").as_int64();
    reply.total_tokens = usage.at("total_tokens").as_int64();
    for (const Json &item : root.at("data").as_array()) {
      reply.indices.push_back(item.at("index").as_int64());
      reply.vectors.push_back(float_vector(item.at("embedding")));
    }
    reply.parsed = true;
  } catch (const std::exception &) {
    return reply;
  }
  return reply;
}

std::string summarize_reply(const HttpResult &result, const Reply &reply) {
  if (result.status != 200) return "HTTP " + std::to_string(result.status) + " body=" + result.body.substr(0, 360);
  if (!reply.parsed) return "HTTP 200 unparsable body=" + result.body.substr(0, 200);
  std::string info = "HTTP 200 dims=" + std::to_string(reply.dimensions) + " items=" + std::to_string(reply.vectors.size()) +
                     " prompt_tokens=" + std::to_string(reply.prompt_tokens) +
                     " total_tokens=" + std::to_string(reply.total_tokens);
  if (!reply.function.empty()) info += " function=" + reply.function;
  return info;
}

bool valid_single_vector(const HttpResult &result, const Reply &reply, std::size_t dim, long long tokens,
                         std::string *detail) {
  bool ok = result.status == 200 && reply.parsed && reply.vectors.size() == 1 && reply.indices.size() == 1 &&
            reply.indices[0] == 0 && reply.vectors[0].size() == dim && reply.dimensions == static_cast<long long>(dim) &&
            finite_vector(reply.vectors[0]) && reply.prompt_tokens == tokens && reply.total_tokens == tokens;
  if (ok) {
    const double norm = l2_norm(reply.vectors[0]);
    ok = std::fabs(norm - 1.0) <= 0.005;
    *detail = "l2_norm=" + fmt_double(norm) + " finite=true";
  } else {
    *detail = "vector/tokens/fields mismatch";
  }
  return ok;
}

struct VectorRef {
  std::string id;
  std::string prompt;
  long long token_count = 0;
  std::vector<float> values;
};

std::map<std::string, VectorRef> load_gemma_reference_file(const std::string &path, bool mrl768) {
  std::map<std::string, VectorRef> out;
  try {
    const Json doc = Json::parse(read_file(path));
    for (const Json &item : doc.at("cases").as_array()) {
      VectorRef ref;
      ref.id = item.at("id").as_string();
      if (const Json *p = item.find("prompt"); p != nullptr && p->is_string()) ref.prompt = p->as_string();
      if (const Json *t = item.find("text"); t != nullptr && t->is_string()) ref.prompt += "\ntext=" + t->as_string();
      ref.token_count = item.at("token_count").as_int64();
      if (mrl768) ref.values = float_vector(item.at("mrl_embeddings").at("768"));
      else ref.values = float_vector(item.at("embedding"));
      out[ref.id] = std::move(ref);
    }
  } catch (const std::exception &error) {
    std::printf("cannot load Gemma reference %s: %s\n", path.c_str(), error.what());
  }
  return out;
}

const VectorRef *find_ref(const std::map<std::string, VectorRef> &refs, const std::string &id) {
  const auto it = refs.find(id);
  return it == refs.end() ? nullptr : &it->second;
}

struct WemmCase {
  std::string id;
  std::string vector_file;
  Json template_value;
  Json media;
  long long token_count = 0;
  std::vector<float> official;
};

std::map<std::string, WemmCase> load_wemm_cases(const std::string &reference_dir) {
  std::map<std::string, WemmCase> out;
  try {
    const Json manifest = Json::parse(read_file(reference_dir + "/manifest.json"));
    for (const Json &item : manifest.at("cases").as_array()) {
      WemmCase c;
      c.id = item.at("id").as_string();
      c.vector_file = item.at("vector_file").as_string();
      c.template_value = item.at("http_input_template");
      c.media = item.at("media");
      c.token_count = item.at("token_count").as_int64();
      const auto npz = ghostane::read_npz(reference_dir + "/" + c.vector_file);
      const auto &values = npz.at("final").values;
      c.official.assign(values.begin(), values.end());
      out[c.id] = std::move(c);
    }
  } catch (const std::exception &error) {
    std::printf("cannot load WeMM reference cases: %s\n", error.what());
    out.clear();
  }
  return out;
}

std::string wemm_source_for_media(const Json &media_item, bool data_uri_mode,
                                  const std::string &images_dir, const std::string &audio_dir) {
  const std::string kind = media_item.at("type").as_string();
  const std::string file = media_item.at("file").as_string();
  const bool image = kind == "image";
  const std::string path = (image ? images_dir : audio_dir) + "/" + file;
  return data_uri_mode ? data_uri_for_media(path, image) : path;
}

Json wemm_resolve_template(const WemmCase &c, bool data_uri_mode, const std::string &images_dir,
                           const std::string &audio_dir) {
  if (c.template_value.is_string()) return c.template_value;
  Json out = Json::array();
  std::size_t cursor = 0;
  for (const Json &part : c.template_value.as_array()) {
    Json clean = Json::object();
    for (const auto &entry : part.as_object()) {
      if ((entry.first == "image" || entry.first == "audio") && entry.second.is_string() &&
          entry.second.as_string() == "__MEDIA__") {
        clean.set(entry.first, Json(wemm_source_for_media(c.media.as_array()[cursor], data_uri_mode,
                                                          images_dir, audio_dir)));
        ++cursor;
      } else {
        clean.set(entry.first, entry.second);
      }
    }
    out.push(clean);
  }
  return out;
}

std::string wemm_flat_body(const WemmCase &c, bool data_uri_mode, const std::string &images_dir,
                           const std::string &audio_dir) {
  Json body = Json::object();
  body.set("input", wemm_resolve_template(c, data_uri_mode, images_dir, audio_dir));
  return body.dump(-1);
}

Json wemm_messages_group(const WemmCase &c, bool data_uri_mode, bool openai_audio, bool openai_image,
                         const std::string &images_dir, const std::string &audio_dir) {
  if (c.template_value.is_string()) {
    Json group = Json::array();
    Json msg = Json::object();
    msg.set("role", Json("user"));
    msg.set("content", c.template_value);
    group.push(msg);
    return group;
  }
  Json content = Json::array();
  std::size_t cursor = 0;
  for (const Json &part : c.template_value.as_array()) {
    Json item = Json::object();
    if (part.find("text") != nullptr) {
      item.set("type", Json("text"));
      item.set("text", part.at("text"));
    } else if (part.find("image") != nullptr) {
      const Json &media = c.media.as_array()[cursor++];
      const std::string source = wemm_source_for_media(media, data_uri_mode, images_dir, audio_dir);
      if (openai_image) {
        item.set("type", Json("image_url"));
        Json url = Json::object();
        url.set("url", Json(source));
        item.set("image_url", url);
      } else {
        item.set("type", Json("image"));
        item.set("image", Json(source));
      }
    } else if (part.find("audio") != nullptr) {
      const Json &media = c.media.as_array()[cursor++];
      if (openai_audio) {
        const std::string file = media.at("file").as_string();
        const std::string bytes = read_file(audio_dir + "/" + file);
        item.set("type", Json("input_audio"));
        Json payload = Json::object();
        payload.set("data", Json(base64_encode(bytes)));
        payload.set("format", Json("wav"));
        item.set("input_audio", payload);
      } else {
        item.set("type", Json("audio"));
        item.set("audio", Json(wemm_source_for_media(media, data_uri_mode, images_dir, audio_dir)));
      }
    }
    content.push(item);
  }
  Json msg = Json::object();
  msg.set("role", Json("user"));
  msg.set("content", content);
  Json group = Json::array();
  group.push(msg);
  return group;
}

Json gemma_image_message(const std::string &text, const std::string &source, bool openai_image,
                         bool image_first) {
  Json content = Json::array();
  auto push_text = [&]() {
    Json item = Json::object();
    item.set("type", Json("text"));
    item.set("text", Json(text));
    content.push(item);
  };
  auto push_image = [&]() {
    Json item = Json::object();
    if (openai_image) {
      item.set("type", Json("image_url"));
      Json url = Json::object();
      url.set("url", Json(source));
      item.set("image_url", url);
    } else {
      item.set("type", Json("image"));
      item.set("image", Json(source));
    }
    content.push(item);
  };
  if (image_first) {
    push_image();
    push_text();
  } else {
    push_text();
    push_image();
  }
  Json msg = Json::object();
  msg.set("role", Json("user"));
  msg.set("content", content);
  Json messages = Json::array();
  messages.push(msg);
  Json body = Json::object();
  body.set("messages", messages);
  return body;
}

Json gemma_audio_message(const std::string &text, const std::string &source, bool openai_audio,
                         bool audio_first) {
  Json content = Json::array();
  auto push_text = [&]() {
    Json item = Json::object();
    item.set("type", Json("text"));
    item.set("text", Json(text));
    content.push(item);
  };
  auto push_audio = [&]() {
    Json item = Json::object();
    if (openai_audio) {
      // Reuse the source data URI payload as OpenAI input_audio data+format.
      const std::string prefix = "data:audio/wav;base64,";
      const std::size_t at = source.rfind(prefix, 0) == 0 ? prefix.size() : std::string::npos;
      item.set("type", Json("input_audio"));
      Json payload = Json::object();
      payload.set("data", Json(at == std::string::npos ? std::string() : source.substr(at)));
      payload.set("format", Json("wav"));
      item.set("input_audio", payload);
    } else {
      item.set("type", Json("audio"));
      item.set("audio", Json(source));
    }
    content.push(item);
  };
  if (audio_first) {
    push_audio();
    push_text();
  } else {
    push_text();
    push_audio();
  }
  Json msg = Json::object();
  msg.set("role", Json("user"));
  msg.set("content", content);
  Json messages = Json::array();
  messages.push(msg);
  Json body = Json::object();
  body.set("messages", messages);
  return body;
}

Json gemma_multi_messages(const Json &first_body, const Json &second_group, const Json &third_body) {
  Json outer = Json::array();
  outer.push(first_body.at("messages"));
  outer.push(second_group);
  outer.push(third_body.at("messages"));
  Json body = Json::object();
  body.set("messages", outer);
  return body;
}

std::string excerpt(const HttpResult &result, std::size_t limit = 320) {
  return "HTTP " + std::to_string(result.status) + " body=" + result.body.substr(0, limit);
}

void save_service_evidence(const Service &service, const std::string &work_dir) {
  (void)service;
  const std::string log = read_file(work_dir + "/service.log");
  if (const char *target = std::getenv("GHOSTANE_T54A1_SERVICE_LOG")) {
    if (*target != '\0') write_text(target, log);
  }
}

Json records_json() {
  Json records = Json::array();
  for (const Record &r : g_records) {
    Json item = Json::object();
    item.set("id", Json(r.id));
    item.set("title", Json(r.title));
    item.set("input", Json(r.input));
    item.set("expected", Json(r.expected));
    item.set("actual", Json(r.actual));
    item.set("pass", Json(r.pass));
    records.push(item);
  }
  return records;
}

bool write_report(const std::string &mode, const std::string &model_dir, const std::string &cache_dir,
                  const std::vector<std::string> &service_args, const Json &props, bool props_ok,
                  double ready_ms, bool shutdown_ok, const std::string &service_log) {
  const char *target = std::getenv("GHOSTANE_T54A1_REPORT_JSON");
  if (target == nullptr || *target == '\0') return true;
  Json report = Json::object();
  report.set("format", Json("t54a1-interleaved-order-offline-limits-blackbox/1"));
  report.set("mode", Json(mode));
  report.set("model_dir", Json(model_dir));
  report.set("cache_dir", Json(cache_dir));
  Json args = Json::array();
  for (const std::string &arg : service_args) args.push(Json(arg));
  report.set("service_args", args);
  if (props_ok) report.set("props", props);
  report.set("props_ok", Json(props_ok));
  report.set("ready_ms", Json(ready_ms));
  report.set("shutdown_ok", Json(shutdown_ok));
  report.set("service_log_has_wemm_interleave", Json(has(service_log, "wemm interleave request ok:")));
  report.set("service_log_has_gemma_shared_media", Json(has(service_log, "gemma shared media encode:")));
  report.set("checks", Json(g_checks));
  report.set("failures", Json(g_failures));
  report.set("all_passed", Json(g_failures == 0));
  report.set("records", records_json());
  const bool ok = write_text(target, report.dump(2) + "\n");
  if (!ok) std::printf("FAIL cannot write report JSON %s\n", target);
  return ok;
}

void maybe_cleanup(const std::string &temp_root, bool passed) {
  if (std::getenv("GHOSTANE_T54A1_KEEP_WORK") != nullptr || !passed) {
    std::printf("work dir kept: %s\n", temp_root.c_str());
    return;
  }
  std::error_code ec;
  fs::remove_all(temp_root, ec);
}

// ------------------------------ Gemma flow ---------------------------------
int run_gemma(int argc, char **argv) {
  if (argc < 11) {
    std::fprintf(stderr,
                 "usage: %s gemma <ghost-ane-embed> <vision-model-dir> <audio-model-dir> "
                 "<order-ref-dir> <vision-ref-dir> <audio-ref-dir> <shared-ref-dir> <images-dir> <audio-dir>\n",
                 argv[0]);
    return 2;
  }
  const std::string exe = argv[2], vision_model_dir = argv[3], audio_model_dir = argv[4];
  const std::string order_ref_dir = argv[5], vision_ref_dir = argv[6], audio_ref_dir = argv[7],
                    shared_ref_dir = argv[8], images_dir = argv[9], audio_dir = argv[10];
  if (::access(exe.c_str(), X_OK) != 0 || !fs::is_directory(vision_model_dir) || !fs::is_directory(audio_model_dir)) {
    std::printf("SKIP  Gemma executable/model sources not available\n");
    return 77;
  }
  if (!fs::is_regular_file(vision_model_dir + "/EmbeddingGemma2Vision.mlpackage/Manifest.json") &&
      !fs::is_directory(vision_model_dir + "/EmbeddingGemma2Vision.mlpackage")) {
    std::printf("SKIP  vision model directory has no EmbeddingGemma2Vision.mlpackage\n");
    return 77;
  }
  if (!fs::is_directory(audio_model_dir + "/EmbeddingGemma2Audio.mlpackage")) {
    std::printf("SKIP  audio model directory has no EmbeddingGemma2Audio.mlpackage\n");
    return 77;
  }
  const auto order_refs = load_gemma_reference_file(order_ref_dir + "/order_cases.json", false);
  const auto vision_refs = load_gemma_reference_file(vision_ref_dir + "/vision_cases.json", true);
  const auto audio_refs = load_gemma_reference_file(audio_ref_dir + "/audio_cases.json", false);
  const auto shared_refs = load_gemma_reference_file(shared_ref_dir + "/shared_media_cases.json", true);
  const VectorRef *img_text_ref = find_ref(vision_refs, "image-text-png-circle");
  const VectorRef *img_swapped_ref = find_ref(order_refs, "image-before-text");
  const VectorRef *audio_text_ref = find_ref(audio_refs, "audio-tone1k-text");
  const VectorRef *audio_swapped_ref = find_ref(order_refs, "audio-before-text");
  const VectorRef *audio_speech_ref = find_ref(audio_refs, "audio-speech-explicit-placeholder");
  const VectorRef *shared_ref = find_ref(shared_refs, "image-audio-text-full");
  if (img_text_ref == nullptr || img_swapped_ref == nullptr || audio_text_ref == nullptr ||
      audio_swapped_ref == nullptr || audio_speech_ref == nullptr || shared_ref == nullptr) {
    std::printf("FAIL missing Gemma official references\n");
    return 1;
  }
  const std::string temp_root = make_temp_root();
  if (temp_root.empty()) {
    std::printf("FAIL cannot create temporary directory\n");
    return 1;
  }
  const std::string both_dir = temp_root + "/model-both";
  const std::string cache_dir = temp_root + "/cache";
  bool setup_ok = build_combined_model(vision_model_dir, audio_model_dir, both_dir);
  expect("T54-G-SETUP-MODEL", "materialize private combined Gemma model from read-only vision/audio sources",
         vision_model_dir + " + " + audio_model_dir + " -> " + both_dir,
         "private hardlinks/copies with text+vision+audio packages; sources untouched",
         setup_ok ? "combined model ready" : "copy failed", setup_ok);
  std::string cache_note;
  bool warm_main_supplied = false;
  if (const char *warm = std::getenv("GHOSTANE_TEST_CACHE_DIR"); warm != nullptr && *warm != '\0') {
    warm_main_supplied = true;
    setup_ok = clone_regular_files(warm, cache_dir) && setup_ok;
    cache_note += std::string("warm_main=") + warm + ";";
  }
  if (const char *warm_audio = std::getenv("GHOSTANE_TEST_AUDIO_CACHE_DIR"); warm_audio != nullptr && *warm_audio != '\0') {
    setup_ok = clone_regular_files(fs::path(warm_audio) / "coreml_audio", fs::path(cache_dir) / "coreml_audio") &&
               setup_ok;
    cache_note += std::string("warm_audio=") + warm_audio + ";";
  }
  const bool seeded = seed_compiled_artifact(both_dir, cache_dir, "embeddinggemma-2", "embed_64");
  setup_ok = setup_ok && (!warm_main_supplied || seeded);
  expect("T54-G-SETUP-CACHE", "clone warm caches privately and seed compiled text artifact for combined model",
         cache_note + " target=" + cache_dir,
         "private cache clone ready; when a warm text/vision cache is supplied, text embed_64 artifact is validated for combined source",
         seeded ? "seeded" : (warm_main_supplied ? "seed missing" : "no warm cache supplied; cold prepare"), setup_ok);
  if (!setup_ok) {
    maybe_cleanup(temp_root, false);
    return 1;
  }

  Service svc = start_service(exe, both_dir, cache_dir, temp_root, {"-c", "8192"});
  int loading = 0;
  const auto ready_start = std::chrono::steady_clock::now();
  const bool ready = wait_ready(svc, 900000, &loading);
  const double ready_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ready_start).count();
  expect("T54-G-READY", "real Gemma service becomes ready", exe + " -m " + both_dir + " --cache-dir " + cache_dir +
             " -c 8192", "/health 200 ok within 900000 ms",
         std::string("ready=") + (ready ? "yes" : "no") + " ready_ms=" + fmt_double(ready_ms, 1) +
             " loading_samples=" + std::to_string(loading),
         ready);
  if (!ready) {
    stop_child(svc.child);
    save_service_evidence(svc, temp_root);
    write_report("gemma", both_dir, cache_dir, svc.args, Json(), false, ready_ms, false, read_file(temp_root + "/service.log"));
    maybe_cleanup(temp_root, false);
    return 1;
  }
  const HttpResult props_http = get(svc.port, "/props", 30);
  Json props;
  bool props_ok = false;
  try {
    props = Json::parse(props_http.body);
    props_ok = props_http.status == 200;
  } catch (const std::exception &) {
    props_ok = false;
  }
  expect("T54-G-PROPS", "Gemma /props reports actual model, modalities, normalization and profile",
         "GET /props", "HTTP 200 with modalities including text, image, audio and actual fp16 profile",
         props_ok ? props_http.body.substr(0, 320) : excerpt(props_http),
         props_ok && has(props_http.body, "\"audio\"") && has(props_http.body, "\"image\""));

  const std::string text_baseline_body = R"({"input":"hello world"})";
  const HttpResult text_baseline_http = post_json(svc.port, text_baseline_body);
  const Reply text_baseline_reply = parse_reply(text_baseline_http);
  expect("T54-G-TEXT-BASELINE", "plain text baseline before multimodal requests",
         R"({"input":"hello world"})", "HTTP 200 single 768-d unit vector, prompt_tokens=4",
         summarize_reply(text_baseline_http, text_baseline_reply) +
             (text_baseline_reply.vectors.empty() ? "" : " l2_norm=" + fmt_double(l2_norm(text_baseline_reply.vectors[0]))),
         text_baseline_http.status == 200 && text_baseline_reply.parsed && text_baseline_reply.vectors.size() == 1 &&
             text_baseline_reply.vectors[0].size() == 768 && text_baseline_reply.prompt_tokens == 4 &&
             finite_vector(text_baseline_reply.vectors[0]));
  std::vector<float> text_baseline_vector;
  if (text_baseline_reply.vectors.size() == 1) text_baseline_vector = text_baseline_reply.vectors[0];

  const std::string image_path = images_dir + "/vision_gradient_96x96.png";
  const std::string image_uri = data_uri_for_media(image_path, true);
  const std::string audio_tone_path = audio_dir + "/tone1k_1.6s.wav";
  const std::string audio_tone_uri = data_uri_for_media(audio_tone_path, false);
  const std::string audio_speech_path = audio_dir + "/speech.wav";
  const std::string audio_tone440_path = audio_dir + "/tone440_0.8s.wav";
  const std::string img_text_prompt = "a yellow circle and a blue rectangle";
  const std::string audio_text_prompt = "a steady pure tone of one kilohertz";

  // Image + text order, path and data URI.
  const Json img_text_body = gemma_image_message(img_text_prompt, image_path, false, false);
  const HttpResult img_text_http = post_json(svc.port, img_text_body.dump(-1));
  const Reply img_text_reply = parse_reply(img_text_http);
  std::string detail;
  bool ok = valid_single_vector(img_text_http, img_text_reply, 768, img_text_ref->token_count, &detail);
  double img_text_cos = ok ? cosine(img_text_reply.vectors[0], img_text_ref->values) : -2.0;
  ok = ok && img_text_cos >= 0.999;
  expect("T54-G-IMAGE-TEXT-PATH", "messages text then image (local path) matches official text-first reference",
         "messages user content [text '" + img_text_prompt + "', image vision_gradient_96x96.png (path)]",
         "HTTP 200 single 768-d unit vector, prompt_tokens=" + std::to_string(img_text_ref->token_count) +
             ", cosine_vs_official(image-text-png-circle)>=0.999",
         summarize_reply(img_text_http, img_text_reply) + " " + detail + " cosine=" + fmt_double(img_text_cos), ok);
  const std::vector<float> img_text_vector = img_text_reply.vectors.empty() ? std::vector<float>() : img_text_reply.vectors[0];
  const Json img_text_uri_body = gemma_image_message(img_text_prompt, image_uri, false, false);
  const HttpResult img_text_uri_http = post_json(svc.port, img_text_uri_body.dump(-1));
  expect("T54-G-IMAGE-TEXT-DATA-URI-IDENTICAL",
         "same text+image order with image data URI returns byte-identical response",
         "messages user content [text, image data:image/png;base64,<vision_gradient_96x96.png>] ",
         "HTTP 200; full response body byte-identical to local-path request",
         excerpt(img_text_uri_http, 160) + "; byte_identical=" + (img_text_uri_http.body == img_text_http.body ? "true" : "false"),
         img_text_uri_http.status == 200 && img_text_uri_http.body == img_text_http.body);

  const Json img_swapped_body = gemma_image_message(img_text_prompt, image_path, false, true);
  const HttpResult img_swapped_http = post_json(svc.port, img_swapped_body.dump(-1));
  const Reply img_swapped_reply = parse_reply(img_swapped_http);
  detail.clear();
  ok = valid_single_vector(img_swapped_http, img_swapped_reply, 768, img_swapped_ref->token_count, &detail);
  double img_swapped_cos = ok ? cosine(img_swapped_reply.vectors[0], img_swapped_ref->values) : -2.0;
  ok = ok && img_swapped_cos >= 0.999;
  expect("T54-G-IMAGE-SWAPPED-PATH", "messages image then text (local path) matches official swapped-order reference",
         "messages user content [image vision_gradient_96x96.png (path), text '" + img_text_prompt + "']",
         "HTTP 200 single 768-d unit vector, prompt_tokens=" + std::to_string(img_swapped_ref->token_count) +
             ", cosine_vs_official(image-before-text)>=0.999",
         summarize_reply(img_swapped_http, img_swapped_reply) + " " + detail + " cosine=" + fmt_double(img_swapped_cos), ok);
  const std::vector<float> img_swapped_vector =
      img_swapped_reply.vectors.empty() ? std::vector<float>() : img_swapped_reply.vectors[0];
  if (!img_text_vector.empty() && !img_swapped_vector.empty()) {
    const double pair_cos = cosine(img_text_vector, img_swapped_vector);
    const double ref_pair_cos = cosine(img_text_ref->values, img_swapped_ref->values);
    const double wrong_cos_a = cosine(img_text_vector, img_swapped_ref->values);
    const double wrong_cos_b = cosine(img_swapped_vector, img_text_ref->values);
    const bool order_ok = pair_cos < 0.999 && std::fabs(pair_cos - ref_pair_cos) <= 0.01 &&
                          wrong_cos_a < 0.999 && wrong_cos_b < 0.999;
    expect("T54-G-IMAGE-ORDER-SENSITIVE", "swapping image/text position changes vector like official pair",
           "same gradient PNG + text '" + img_text_prompt + "' in text-first vs image-first order",
           "text-first != image-first; cosine pair matches official pair (0.9266) and each vector <0.999 vs other reference",
           "returned_pair_cosine=" + fmt_double(pair_cos) + " official_pair_cosine=" + fmt_double(ref_pair_cos) +
               " wrong_ref_cos_a=" + fmt_double(wrong_cos_a) + " wrong_ref_cos_b=" + fmt_double(wrong_cos_b),
           order_ok);
  } else {
    expect("T54-G-IMAGE-ORDER-SENSITIVE", "swapping image/text position changes vector like official pair",
           "text-first vs image-first", "returned pair differs and matches official separation", "missing vectors", false);
  }
  const Json img_swapped_openai_body = gemma_image_message(img_text_prompt, image_uri, true, true);
  const HttpResult img_swapped_openai_http = post_json(svc.port, img_swapped_openai_body.dump(-1));
  expect("T54-G-IMAGE-SWAPPED-OPENAI-URL-IDENTICAL",
         "image_url data URI swapped order matches native image data/path response byte-identically",
         "messages user content [image_url{url:data:image/png;base64,<fixture>}, text]",
         "HTTP 200; full response body byte-identical to swapped local-path request",
         excerpt(img_swapped_openai_http, 160) +
             "; byte_identical=" + (img_swapped_openai_http.body == img_swapped_http.body ? "true" : "false"),
         img_swapped_openai_http.status == 200 && img_swapped_openai_http.body == img_swapped_http.body);

  // Audio + text order, path and data URI.
  const Json audio_text_body = gemma_audio_message(audio_text_prompt, audio_tone_path, false, false);
  const HttpResult audio_text_http = post_json(svc.port, audio_text_body.dump(-1));
  const Reply audio_text_reply = parse_reply(audio_text_http);
  detail.clear();
  ok = valid_single_vector(audio_text_http, audio_text_reply, 768, audio_text_ref->token_count, &detail);
  double audio_text_cos = ok ? cosine(audio_text_reply.vectors[0], audio_text_ref->values) : -2.0;
  ok = ok && audio_text_cos >= 0.999;
  expect("T54-G-AUDIO-TEXT-PATH", "messages text then audio (local path) matches official text-first reference",
         "messages user content [text '" + audio_text_prompt + "', audio tone1k_1.6s.wav (path)]",
         "HTTP 200 single 768-d unit vector, prompt_tokens=" + std::to_string(audio_text_ref->token_count) +
             ", cosine_vs_official(audio-tone1k-text)>=0.999",
         summarize_reply(audio_text_http, audio_text_reply) + " " + detail + " cosine=" + fmt_double(audio_text_cos), ok);
  const std::vector<float> audio_text_vector = audio_text_reply.vectors.empty() ? std::vector<float>() : audio_text_reply.vectors[0];
  const Json audio_text_uri_body = gemma_audio_message(audio_text_prompt, audio_tone_uri, false, false);
  const HttpResult audio_text_uri_http = post_json(svc.port, audio_text_uri_body.dump(-1));
  expect("T54-G-AUDIO-TEXT-DATA-URI-IDENTICAL",
         "same text+audio order with audio data URI returns byte-identical response",
         "messages user content [text, audio data:audio/wav;base64,<tone1k_1.6s.wav>]",
         "HTTP 200; full response body byte-identical to local-path request",
         excerpt(audio_text_uri_http, 160) +
             "; byte_identical=" + (audio_text_uri_http.body == audio_text_http.body ? "true" : "false"),
         audio_text_uri_http.status == 200 && audio_text_uri_http.body == audio_text_http.body);

  const Json audio_swapped_body = gemma_audio_message(audio_text_prompt, audio_tone_path, false, true);
  const HttpResult audio_swapped_http = post_json(svc.port, audio_swapped_body.dump(-1));
  const Reply audio_swapped_reply = parse_reply(audio_swapped_http);
  detail.clear();
  ok = valid_single_vector(audio_swapped_http, audio_swapped_reply, 768, audio_swapped_ref->token_count, &detail);
  double audio_swapped_cos = ok ? cosine(audio_swapped_reply.vectors[0], audio_swapped_ref->values) : -2.0;
  ok = ok && audio_swapped_cos >= 0.999;
  expect("T54-G-AUDIO-SWAPPED-PATH", "messages audio then text (local path) matches official swapped-order reference",
         "messages user content [audio tone1k_1.6s.wav (path), text '" + audio_text_prompt + "']",
         "HTTP 200 single 768-d unit vector, prompt_tokens=" + std::to_string(audio_swapped_ref->token_count) +
             ", cosine_vs_official(audio-before-text)>=0.999",
         summarize_reply(audio_swapped_http, audio_swapped_reply) + " " + detail +
             " cosine=" + fmt_double(audio_swapped_cos), ok);
  const std::vector<float> audio_swapped_vector =
      audio_swapped_reply.vectors.empty() ? std::vector<float>() : audio_swapped_reply.vectors[0];
  if (!audio_text_vector.empty() && !audio_swapped_vector.empty()) {
    const double pair_cos = cosine(audio_text_vector, audio_swapped_vector);
    const double ref_pair_cos = cosine(audio_text_ref->values, audio_swapped_ref->values);
    const double wrong_cos_a = cosine(audio_text_vector, audio_swapped_ref->values);
    const double wrong_cos_b = cosine(audio_swapped_vector, audio_text_ref->values);
    const bool order_ok = pair_cos < 0.999 && std::fabs(pair_cos - ref_pair_cos) <= 0.01 &&
                          wrong_cos_a < 0.999 && wrong_cos_b < 0.999;
    expect("T54-G-AUDIO-ORDER-SENSITIVE", "swapping audio/text position changes vector like official pair",
           "same tone1k_1.6s.wav + text '" + audio_text_prompt + "' in text-first vs audio-first order",
           "text-first != audio-first; returned cosine matches official pair (~0.99359) and each <0.999 vs other reference",
           "returned_pair_cosine=" + fmt_double(pair_cos) + " official_pair_cosine=" + fmt_double(ref_pair_cos) +
               " wrong_ref_cos_a=" + fmt_double(wrong_cos_a) + " wrong_ref_cos_b=" + fmt_double(wrong_cos_b),
           order_ok);
  } else {
    expect("T54-G-AUDIO-ORDER-SENSITIVE", "swapping audio/text position changes vector like official pair",
           "text-first vs audio-first", "returned pair differs and matches official separation", "missing vectors", false);
  }
  const Json audio_swapped_openai_body = gemma_audio_message(audio_text_prompt, audio_tone_uri, true, true);
  const HttpResult audio_swapped_openai_http = post_json(svc.port, audio_swapped_openai_body.dump(-1));
  expect("T54-G-AUDIO-SWAPPED-OPENAI-INPUT-AUDIO-IDENTICAL",
         "OpenAI input_audio data+format swapped order matches native audio response byte-identically",
         "messages user content [input_audio{data:base64(tone1k_1.6s.wav),format:wav}, text]",
         "HTTP 200; full response body byte-identical to swapped local-path request",
         excerpt(audio_swapped_openai_http, 160) +
             "; byte_identical=" + (audio_swapped_openai_http.body == audio_swapped_http.body ? "true" : "false"),
         audio_swapped_openai_http.status == 200 && audio_swapped_openai_http.body == audio_swapped_http.body);

  // Audio in the middle of text parts (existing official explicit-placeholder reference).
  Json middle_content = Json::array();
  auto push_middle_text = [&](const std::string &text) {
    Json item = Json::object();
    item.set("type", Json("text"));
    item.set("text", Json(text));
    middle_content.push(item);
  };
  push_middle_text("The spoken sentence:");
  {
    Json item = Json::object();
    item.set("type", Json("audio"));
    item.set("audio", Json(audio_speech_path));
    middle_content.push(item);
  }
  push_middle_text("is a clear voice sample.");
  Json middle_msg = Json::object();
  middle_msg.set("role", Json("user"));
  middle_msg.set("content", middle_content);
  Json middle_messages = Json::array();
  middle_messages.push(middle_msg);
  Json middle_body = Json::object();
  middle_body.set("messages", middle_messages);
  const HttpResult audio_middle_http = post_json(svc.port, middle_body.dump(-1));
  const Reply audio_middle_reply = parse_reply(audio_middle_http);
  detail.clear();
  ok = valid_single_vector(audio_middle_http, audio_middle_reply, 768, audio_speech_ref->token_count, &detail);
  const double audio_middle_cos = ok ? cosine(audio_middle_reply.vectors[0], audio_speech_ref->values) : -2.0;
  ok = ok && audio_middle_cos >= 0.999;
  expect("T54-G-AUDIO-MIDDLE-TEXT", "messages keeps audio placeholder between two text parts and matches official reference",
         "messages user content [text 'The spoken sentence:', audio speech.wav, text 'is a clear voice sample.']",
         "HTTP 200 single 768-d unit vector, prompt_tokens=" + std::to_string(audio_speech_ref->token_count) +
             ", cosine_vs_official(audio-speech-explicit-placeholder)>=0.999",
         summarize_reply(audio_middle_http, audio_middle_reply) + " " + detail + " cosine=" + fmt_double(audio_middle_cos), ok);

  // Mixed image+audio+text message uses the shared media context path on Gemma.
  {
    Json content = Json::array();
    auto push_text = [&](const std::string &text) {
      Json item = Json::object();
      item.set("type", Json("text"));
      item.set("text", Json(text));
      content.push(item);
    };
    push_text("describe both one two three four");
    Json image_part = Json::object();
    image_part.set("type", Json("image"));
    image_part.set("image", Json(image_path));
    content.push(image_part);
    Json audio_part = Json::object();
    audio_part.set("type", Json("audio"));
    audio_part.set("audio", Json(audio_tone440_path));
    content.push(audio_part);
    Json msg = Json::object();
    msg.set("role", Json("user"));
    msg.set("content", content);
    Json ms = Json::array();
    ms.push(msg);
    Json body = Json::object();
    body.set("messages", ms);
    const HttpResult mixed_http = post_json(svc.port, body.dump(-1));
    const Reply mixed_reply = parse_reply(mixed_http);
    detail.clear();
    ok = valid_single_vector(mixed_http, mixed_reply, 768, shared_ref->token_count, &detail);
    const double mixed_cos = ok ? cosine(mixed_reply.vectors[0], shared_ref->values) : -2.0;
    ok = ok && mixed_cos >= 0.999;
    expect("T54-G-MIXED-IMAGE-AUDIO-TEXT", "messages ordered text+image+audio shares T38 context and matches official mixed reference",
           "messages user content [text 'describe both one two three four', image gradient PNG, audio tone440_0.8s.wav]",
           "HTTP 200 single 768-d unit vector, prompt_tokens=" + std::to_string(shared_ref->token_count) +
               ", cosine_vs_official(image-audio-text-full)>=0.999",
           summarize_reply(mixed_http, mixed_reply) + " " + detail + " cosine=" + fmt_double(mixed_cos), ok);
  }

  // Nested independent message groups: image-first, plain text, audio-first.
  {
    Json plain_msg = Json::object();
    plain_msg.set("role", Json("user"));
    plain_msg.set("content", Json("hello world"));
    Json plain_group = Json::array();
    plain_group.push(plain_msg);
    const Json nested_body = gemma_multi_messages(
        gemma_image_message(img_text_prompt, image_path, false, true), plain_group,
        gemma_audio_message(audio_text_prompt, audio_tone_path, false, true));
    const HttpResult nested_http = post_json(svc.port, nested_body.dump(-1));
    const Reply nested_reply = parse_reply(nested_http);
    bool nested_ok = nested_http.status == 200 && nested_reply.parsed && nested_reply.vectors.size() == 3 &&
                     nested_reply.indices.size() == 3 && nested_reply.indices[0] == 0 && nested_reply.indices[1] == 1 &&
                     nested_reply.indices[2] == 2 && nested_reply.prompt_tokens == 267 + 4 + 53 &&
                     nested_reply.total_tokens == 267 + 4 + 53;
    std::string nested_detail = summarize_reply(nested_http, nested_reply);
    if (nested_ok) {
      const double c0 = cosine(nested_reply.vectors[0], img_swapped_ref->values);
      const double c1 = text_baseline_vector.empty() ? -2.0 : cosine(nested_reply.vectors[1], text_baseline_vector);
      const double c2 = cosine(nested_reply.vectors[2], audio_swapped_ref->values);
      const double d0 = max_abs_diff(nested_reply.vectors[0], img_swapped_vector);
      const double d1 = max_abs_diff(nested_reply.vectors[1], text_baseline_vector);
      const double d2 = max_abs_diff(nested_reply.vectors[2], audio_swapped_vector);
      nested_ok = c0 >= 0.999 && c1 >= 0.999 && c2 >= 0.999 && d0 <= 1e-6 && d1 <= 1e-6 && d2 <= 1e-6 &&
                  finite_vector(nested_reply.vectors[0]) && finite_vector(nested_reply.vectors[1]) &&
                  finite_vector(nested_reply.vectors[2]) && std::fabs(l2_norm(nested_reply.vectors[0]) - 1.0) <= 0.005 &&
                  std::fabs(l2_norm(nested_reply.vectors[1]) - 1.0) <= 0.005 &&
                  std::fabs(l2_norm(nested_reply.vectors[2]) - 1.0) <= 0.005;
      nested_detail += " cos=[g0=" + fmt_double(c0) + ",g1=" + fmt_double(c1) + ",g2=" + fmt_double(c2) +
                       "] max_abs_vs_single=[g0=" + fmt_double(d0) + ",g1=" + fmt_double(d1) + ",g2=" + fmt_double(d2) + "]";
    }
    expect("T54-G-NESTED-GROUPS-ORDERED",
           "nested Gemma message groups return one vector per independent group in input order",
           "messages=[[image-first group],[plain text 'hello world'],[audio-first group]]",
           "HTTP 200 3 vectors index=[0,1,2], usage=324/324, each vector equals its standalone request and matches its reference",
           nested_detail, nested_ok);
  }

  // Rejections and immediate byte-identical text recovery.
  const std::string mixed_input_messages_body =
      "{\"input\":\"hello world\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"audio\",\"audio\":" +
      Json(audio_tone_path).dump(-1) + "}]}]}";
  const std::string remote_image_http_body =
      R"({"messages":[{"role":"user","content":[{"type":"image","image":"http://example.com/a.png"}]}]})";
  const std::string remote_image_url_https_body =
      R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]})";
  const std::string remote_audio_https_body =
      R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"https://example.com/a.wav"}]}]})";
  const std::string remote_input_audio_url_body =
      R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"url":"http://example.com/a.wav"}}]}]})";
  const std::string file_scheme_audio_body =
      R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"file:///tmp/a.wav"}]}]})";
  struct RejectCase {
    std::string id;
    std::string title;
    std::string input;
    std::string body;
    std::vector<std::string> needles;
  };
  const std::vector<RejectCase> rejects = {
      {"T54-G-REJECT-REMOTE-IMAGE-HTTP", "remote http image in messages rejected without download",
       "messages content [type=image, image=http://example.com/a.png]", remote_image_http_body, {"remote", "never downloads"}},
      {"T54-G-REJECT-REMOTE-IMAGE-URL-HTTPS", "remote https image_url in messages rejected without download",
       "messages content [type=image_url, image_url.url=https://example.com/a.png]", remote_image_url_https_body,
       {"remote", "never downloads"}},
      {"T54-G-REJECT-REMOTE-AUDIO-HTTPS", "remote https audio in messages rejected without download",
       "messages content [type=audio, audio=https://example.com/a.wav]", remote_audio_https_body, {"remote", "never downloads"}},
      {"T54-G-REJECT-REMOTE-INPUT-AUDIO-HTTP", "remote http input_audio url rejected without download",
       "messages content [type=input_audio, input_audio.url=http://example.com/a.wav]", remote_input_audio_url_body,
       {"remote", "never downloads"}},
      {"T54-G-REJECT-FILE-SCHEME-AUDIO", "non-offline file URI audio rejected",
       "messages content [type=audio, audio=file:///tmp/a.wav]", file_scheme_audio_body, {"scheme", "only local file paths"}},
      {"T54-G-REJECT-MIXED-INPUT-MESSAGES", "input and messages in one request rejected before backend",
       "input='hello world' + messages audio group", mixed_input_messages_body, {"mutually exclusive", "input", "messages"}},
  };
  for (const RejectCase &rc : rejects) {
    const HttpResult r = post_json(svc.port, rc.body);
    bool ok_reject = r.status == 400 && !has(r.body, "\"data\"");
    for (const std::string &needle : rc.needles) ok_reject = ok_reject && has(r.body, needle);
    const HttpResult recovery = post_json(svc.port, text_baseline_body);
    const bool recovery_ok = recovery.status == 200 && recovery.body == text_baseline_http.body;
    expect(rc.id, rc.title, rc.input, "HTTP 400 JSON error naming " + [&]() {
      std::string joined;
      for (const auto &n : rc.needles) { if (!joined.empty()) joined += ", "; joined += "'" + n + "'"; }
      return joined;
    }() + "; no data vector; immediate text recovery HTTP 200 byte-identical",
           excerpt(r) + "; recovery_http=" + std::to_string(recovery.status) +
               " recovery_byte_identical=" + (recovery_ok ? "true" : "false"),
           ok_reject && recovery_ok);
  }
  const HttpResult media_recovery = post_json(svc.port, img_text_body.dump(-1));
  expect("T54-G-RECOVERY-MEDIA-BASELINE", "valid image+text request recovers byte-identically after all rejections",
         "same messages [text, image gradient path] baseline request", "HTTP 200; full response body identical to pre-rejection baseline",
         excerpt(media_recovery, 160) + "; byte_identical=" + (media_recovery.body == img_text_http.body ? "true" : "false"),
         media_recovery.status == 200 && media_recovery.body == img_text_http.body);

  const int status = stop_child(svc.child);
  save_service_evidence(svc, temp_root);
  const std::string log = read_file(temp_root + "/service.log");
  const bool shutdown_ok = exited_ok(status);
  expect("T54-G-SHUTDOWN", "real Gemma service exits cleanly on SIGTERM (exact child pid)", "SIGTERM to exact child pid",
         "exit code 0", "wait status=" + std::to_string(status), shutdown_ok);
  const bool passed = g_failures == 0 && g_checks > 0;
  write_report("gemma", both_dir, cache_dir, svc.args, props, props_ok, ready_ms, shutdown_ok, log);
  maybe_cleanup(temp_root, passed);
  return passed ? 0 : 1;
}

// ------------------------------- WeMM flow ---------------------------------
Json wemm_messages_body_from_groups(const std::vector<Json> &groups) {
  Json outer = Json::array();
  for (const Json &group : groups) outer.push(group);
  Json body = Json::object();
  body.set("messages", outer);
  return body;
}

int run_wemm(int argc, char **argv) {
  if (argc < 7) {
    std::fprintf(stderr,
                 "usage: %s wemm <ghost-ane-embed> <wemm-model-dir> <wemm-reference-dir> <images-dir> <audio-dir> [warm-cache-dir]\n",
                 argv[0]);
    return 2;
  }
  const std::string exe = argv[2], model_dir = argv[3], ref_dir = argv[4], images_dir = argv[5], audio_dir = argv[6];
  const std::string warm_cache = argc > 7 ? argv[7] : "";
  if (::access(exe.c_str(), X_OK) != 0 || !fs::is_directory(model_dir) ||
      !fs::is_regular_file(ref_dir + "/manifest.json")) {
    std::printf("SKIP  WeMM executable/model/reference artifacts not present\n");
    return 77;
  }
  const auto cases = load_wemm_cases(ref_dir);
  const std::vector<std::string> selected = {"interleave-image-text-audio", "interleave-audio-text-image",
                                             "interleave-multi-ab", "interleave-multi-swap-images",
                                             "interleave-multi-swap-audios", "text-plain-group"};
  for (const std::string &id : selected) {
    if (cases.find(id) == cases.end()) {
      std::printf("FAIL missing WeMM reference case %s\n", id.c_str());
      return 1;
    }
  }
  const std::string temp_root = make_temp_root();
  if (temp_root.empty()) {
    std::printf("FAIL cannot create temporary directory\n");
    return 1;
  }
  const std::string cache_dir = temp_root + "/cache";
  bool cache_ok = true;
  if (!warm_cache.empty()) cache_ok = clone_regular_files(warm_cache, cache_dir);
  expect("T54-W-SETUP-CACHE", "clone warm WeMM prepared-weight cache into private directory",
         warm_cache.empty() ? std::string("no warm cache supplied; prepare in private cache") : warm_cache + " -> " + cache_dir,
         "private cache clone ready; read-only warm cache untouched", cache_ok ? "ready" : "clone failed", cache_ok);
  if (!cache_ok) {
    maybe_cleanup(temp_root, false);
    return 1;
  }

  Service svc = start_service(exe, model_dir, cache_dir, temp_root, {"-c", "8192"});
  int loading = 0;
  const auto ready_start = std::chrono::steady_clock::now();
  const bool ready = wait_ready(svc, 900000, &loading);
  const double ready_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ready_start).count();
  expect("T54-W-READY", "real WeMM service becomes ready", exe + " -m " + model_dir + " --cache-dir " + cache_dir +
             " -c 8192", "/health 200 ok within 900000 ms",
         std::string("ready=") + (ready ? "yes" : "no") + " ready_ms=" + fmt_double(ready_ms, 1) +
             " loading_samples=" + std::to_string(loading),
         ready);
  if (!ready) {
    stop_child(svc.child);
    save_service_evidence(svc, temp_root);
    write_report("wemm", model_dir, cache_dir, svc.args, Json(), false, ready_ms, false, read_file(temp_root + "/service.log"));
    maybe_cleanup(temp_root, false);
    return 1;
  }
  const HttpResult props_http = get(svc.port, "/props", 30);
  Json props;
  bool props_ok = false;
  try {
    props = Json::parse(props_http.body);
    props_ok = props_http.status == 200;
  } catch (const std::exception &) {
    props_ok = false;
  }
  expect("T54-W-PROPS", "WeMM /props reports actual model, modalities, normalization and profile", "GET /props",
         "HTTP 200 with modalities including text, image, audio and actual ane-fp16+cpu-fp32 profile",
         props_ok ? props_http.body.substr(0, 320) : excerpt(props_http),
         props_ok && has(props_http.body, "\"audio\"") && has(props_http.body, "\"image\"") &&
             has(props_http.body, "ane-fp16+cpu-fp32"));

  const std::string text_baseline_body = R"({"input":"hello world"})";
  const HttpResult text_baseline_http = post_json(svc.port, text_baseline_body);
  const Reply text_baseline_reply = parse_reply(text_baseline_http);
  expect("T54-W-TEXT-BASELINE", "plain text baseline before interleaved requests",
         R"({"input":"hello world"})", "HTTP 200 single 1024-d unit vector",
         summarize_reply(text_baseline_http, text_baseline_reply) +
             (text_baseline_reply.vectors.empty() ? "" : " l2_norm=" + fmt_double(l2_norm(text_baseline_reply.vectors[0]))),
         text_baseline_http.status == 200 && text_baseline_reply.parsed && text_baseline_reply.vectors.size() == 1 &&
             text_baseline_reply.vectors[0].size() == 1024 && finite_vector(text_baseline_reply.vectors[0]));

  std::map<std::string, std::string> flat_body_by_id;
  std::map<std::string, HttpResult> flat_http_by_id;
  std::map<std::string, std::vector<float>> flat_vector_by_id;
  for (const std::string &id : selected) {
    const WemmCase &c = cases.at(id);
    const bool is_plain = c.template_value.is_string();
    const std::string path_body = wemm_flat_body(c, false, images_dir, audio_dir);
    const HttpResult path_http = post_json(svc.port, path_body, 300);
    const Reply path_reply = parse_reply(path_http);
    std::string detail;
    const bool vec_ok = valid_single_vector(path_http, path_reply, 1024, c.token_count, &detail);
    const double cos = vec_ok ? cosine(path_reply.vectors[0], c.official) : -2.0;
    const bool ok = vec_ok && cos >= 0.999;
    const std::string case_title = std::string(is_plain ? "plain text ordered sample"
                                                         : "ordered interleaved parts (local paths)") +
                                   " match official reference: " + id;
    expect("T54-W-CASE-" + id + "-PATH", case_title,
           "input=" + path_body.substr(0, std::min<std::size_t>(path_body.size(), 360)),
           "HTTP 200 single 1024-d unit vector, prompt_tokens=" + std::to_string(c.token_count) +
               ", cosine_vs_official(" + c.vector_file + ")>=0.999",
           summarize_reply(path_http, path_reply) + " " + detail + " cosine=" + fmt_double(cos), ok);
    flat_body_by_id[id] = path_body;
    flat_http_by_id[id] = path_http;
    if (!path_reply.vectors.empty()) flat_vector_by_id[id] = path_reply.vectors[0];
    if (!is_plain) {
      const std::string uri_body = wemm_flat_body(c, true, images_dir, audio_dir);
      const HttpResult uri_http = post_json(svc.port, uri_body, 300);
      expect("T54-W-CASE-" + id + "-DATA-URI-IDENTICAL",
             "same ordered media as data URIs returns byte-identical response: " + id,
             "input=" + uri_body.substr(0, std::min<std::size_t>(uri_body.size(), 360)),
             "HTTP 200; full response body byte-identical to local-path request",
             excerpt(uri_http, 160) + "; byte_identical=" + (uri_http.body == path_http.body ? "true" : "false"),
             uri_http.status == 200 && uri_http.body == path_http.body);
    }
  }

  auto require_equal = [&](const std::string &id_a, const std::string &id_b) {
    const std::vector<float> &a = flat_vector_by_id.at(id_a);
    const std::vector<float> &b = flat_vector_by_id.at(id_b);
    return cosine(a, b);
  };
  {
    const double pair = require_equal("interleave-image-text-audio", "interleave-audio-text-image");
    const double official_pair = cosine(cases.at("interleave-image-text-audio").official,
                                        cases.at("interleave-audio-text-image").official);
    const double wrong_a = cosine(flat_vector_by_id.at("interleave-image-text-audio"),
                                  cases.at("interleave-audio-text-image").official);
    const double wrong_b = cosine(flat_vector_by_id.at("interleave-audio-text-image"),
                                  cases.at("interleave-image-text-audio").official);
    const bool ok = pair < 0.999 && std::fabs(pair - official_pair) <= 0.02 && wrong_a < 0.999 && wrong_b < 0.999;
    expect("T54-W-ORDER-SENSITIVE-PAIR", "swapping image and audio positions changes vector like official pair",
           "interleave-image-text-audio vs interleave-audio-text-image (same text and media, swapped order)",
           "returned vectors differ; cosine pair matches official (~0.91146) and each stays <0.999 to the other reference",
           "returned_pair_cosine=" + fmt_double(pair) + " official_pair_cosine=" + fmt_double(official_pair) +
               " wrong_ref_cos_a=" + fmt_double(wrong_a) + " wrong_ref_cos_b=" + fmt_double(wrong_b), ok);
  }
  {
    const double ab_swap_images = require_equal("interleave-multi-ab", "interleave-multi-swap-images");
    const double ab_swap_audios = require_equal("interleave-multi-ab", "interleave-multi-swap-audios");
    const double swap_both = require_equal("interleave-multi-swap-images", "interleave-multi-swap-audios");
    const double off_si = cosine(cases.at("interleave-multi-ab").official,
                                 cases.at("interleave-multi-swap-images").official);
    const double off_sa = cosine(cases.at("interleave-multi-ab").official,
                                 cases.at("interleave-multi-swap-audios").official);
    const double off_both = cosine(cases.at("interleave-multi-swap-images").official,
                                   cases.at("interleave-multi-swap-audios").official);
    const bool ok = ab_swap_images < 0.999 && ab_swap_audios < 0.999 && swap_both < 0.999 &&
                    std::fabs(ab_swap_images - off_si) <= 0.02 && std::fabs(ab_swap_audios - off_sa) <= 0.02 &&
                    std::fabs(swap_both - off_both) <= 0.02;
    expect("T54-W-ORDER-SENSITIVE-MULTI", "swapping only images, only audios or both tracks official order sensitivity",
           "interleave-multi-ab / swap-images / swap-audios (same 2 images + 2 audios + text skeleton)",
           "each returned pair cosine matches official (images ~0.97967, audios ~0.97680, both ~0.96131), all <0.999",
           "pair=[ab_swap_images=" + fmt_double(ab_swap_images) + ",ab_swap_audios=" + fmt_double(ab_swap_audios) +
               ",swap_both=" + fmt_double(swap_both) + "] official=[" + fmt_double(off_si) + "," + fmt_double(off_sa) +
               "," + fmt_double(off_both) + "]", ok);
  }

  // Messages single group native parts: byte-identical to flat ordered parts.
  {
    const WemmCase &c1 = cases.at("interleave-image-text-audio");
    const Json body = wemm_messages_body_from_groups({wemm_messages_group(c1, false, false, false, images_dir, audio_dir)});
    const HttpResult r = post_json(svc.port, body.dump(-1), 300);
    expect("T54-W-MESSAGES-NATIVE-IDENTICAL", "native messages parts match flat ordered response byte-identically",
           "messages user content parts mirroring interleave-image-text-audio [text,image,text,audio,text], local paths",
           "HTTP 200; full response body byte-identical to flat ordered parts request",
           excerpt(r, 160) + "; byte_identical=" + (r.body == flat_http_by_id.at("interleave-image-text-audio").body ? "true" : "false"),
           r.status == 200 && r.body == flat_http_by_id.at("interleave-image-text-audio").body);
  }
  // OpenAI style swapped group with data URIs / input_audio data+format.
  {
    const WemmCase &c2 = cases.at("interleave-audio-text-image");
    const Json body = wemm_messages_body_from_groups({wemm_messages_group(c2, true, true, true, images_dir, audio_dir)});
    const HttpResult r = post_json(svc.port, body.dump(-1), 300);
    expect("T54-W-MESSAGES-OPENAI-IDENTICAL",
           "OpenAI input_audio data+format and image_url data URI match swapped flat response byte-identically",
           "messages user content mirroring interleave-audio-text-image [text,input_audio(data+format wav),text,image_url(data URI),text]",
           "HTTP 200; full response body byte-identical to swapped flat ordered parts request",
           excerpt(r, 160) + "; byte_identical=" + (r.body == flat_http_by_id.at("interleave-audio-text-image").body ? "true" : "false"),
           r.status == 200 && r.body == flat_http_by_id.at("interleave-audio-text-image").body);
  }
  // Nested groups: native interleaved, plain text, swapped interleaved (data URI for swapped group).
  {
    const WemmCase &c1 = cases.at("interleave-image-text-audio");
    const WemmCase &c2 = cases.at("interleave-audio-text-image");
    const WemmCase &ct = cases.at("text-plain-group");
    const Json body = wemm_messages_body_from_groups(
        {wemm_messages_group(c1, false, false, false, images_dir, audio_dir),
         wemm_messages_group(ct, false, false, false, images_dir, audio_dir),
         wemm_messages_group(c2, true, false, false, images_dir, audio_dir)});
    const HttpResult r = post_json(svc.port, body.dump(-1), 300);
    const Reply reply = parse_reply(r);
    bool ok = r.status == 200 && reply.parsed && reply.vectors.size() == 3 && reply.indices.size() == 3 &&
              reply.indices[0] == 0 && reply.indices[1] == 1 && reply.indices[2] == 2 &&
              reply.prompt_tokens == 226 + 9 + 226 && reply.total_tokens == 226 + 9 + 226;
    std::string detail = summarize_reply(r, reply);
    if (ok) {
      const double c0 = cosine(reply.vectors[0], c1.official);
      const double c1cos = cosine(reply.vectors[1], ct.official);
      const double c2cos = cosine(reply.vectors[2], c2.official);
      const double d0 = max_abs_diff(reply.vectors[0], flat_vector_by_id.at("interleave-image-text-audio"));
      const double d1 = max_abs_diff(reply.vectors[1], flat_vector_by_id.at("text-plain-group"));
      const double d2 = max_abs_diff(reply.vectors[2], flat_vector_by_id.at("interleave-audio-text-image"));
      const double swapped_cos = cosine(reply.vectors[0], reply.vectors[2]);
      ok = c0 >= 0.999 && c1cos >= 0.999 && c2cos >= 0.999 && d0 <= 1e-6 && d1 <= 1e-6 && d2 <= 1e-6 &&
           swapped_cos < 0.999 && finite_vector(reply.vectors[0]) && finite_vector(reply.vectors[1]) &&
           finite_vector(reply.vectors[2]);
      detail += " cos=[g0=" + fmt_double(c0) + ",g1=" + fmt_double(c1cos) + ",g2=" + fmt_double(c2cos) +
                "] max_abs_vs_single=[g0=" + fmt_double(d0) + ",g1=" + fmt_double(d1) + ",g2=" + fmt_double(d2) +
                "] group0_vs_group2_cosine=" + fmt_double(swapped_cos);
    }
    expect("T54-W-NESTED-GROUPS-ORDERED", "nested WeMM groups return one vector per independent group in order",
           "messages=[[image-text-audio group path],[plain text 'between groups plain text'],[audio-text-image group data URI]]",
           "HTTP 200 3 vectors index=[0,1,2], usage=461/461, each vector equals standalone request and matches own reference; swapped groups differ",
           detail, ok);
  }
  // Nested multi-media groups with only image/audio swaps: each group must match its own reference in order.
  {
    const std::vector<std::string> ids = {"interleave-multi-swap-images", "interleave-multi-ab",
                                          "interleave-multi-swap-audios"};
    std::vector<Json> groups;
    for (const std::string &id : ids) {
      groups.push_back(wemm_messages_group(cases.at(id), false, false, false, images_dir, audio_dir));
    }
    const HttpResult r = post_json(svc.port, wemm_messages_body_from_groups(groups).dump(-1), 300);
    const Reply reply = parse_reply(r);
    bool ok = r.status == 200 && reply.parsed && reply.vectors.size() == 3 && reply.indices.size() == 3 &&
              reply.indices[0] == 0 && reply.indices[1] == 1 && reply.indices[2] == 2 &&
              reply.prompt_tokens == 545 * 3 && reply.total_tokens == 545 * 3;
    std::string detail = summarize_reply(r, reply);
    if (ok) {
      for (std::size_t i = 0; i < 3 && ok; ++i) {
        const WemmCase &c = cases.at(ids[i]);
        const double ccos = cosine(reply.vectors[i], c.official);
        const double diff = max_abs_diff(reply.vectors[i], flat_vector_by_id.at(ids[i]));
        ok = ok && ccos >= 0.999 && diff <= 1e-6 && finite_vector(reply.vectors[i]);
        detail += " g" + std::to_string(i) + "_cos=" + fmt_double(ccos) + "_maxdiff=" + fmt_double(diff);
      }
    }
    expect("T54-W-NESTED-MULTI-SWAP-ORDERED",
           "nested multi-image/multi-audio swap groups map each vector to its own ordered reference",
           "messages=[[multi-swap-images],[multi-ab],[multi-swap-audios]] using local paths",
           "HTTP 200 3 vectors index=[0,1,2], usage=1635/1635, each vector matches own reference and standalone request",
           detail, ok);
  }

  // Rejections with immediate byte-identical plain-text recovery.
  const std::string img_path = images_dir + "/square_gradient_96x96.png";
  const std::string aud_path = audio_dir + "/tone440_0.8s.wav";
  const std::string remote_img_flat =
      R"({"input":[{"text":"x"},{"image":"http://example.com/a.png"},{"audio":")" + aud_path + R"("}]})";
  const std::string remote_img_messages =
      R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}},{"type":"text","text":"x"}]}]})";
  const std::string remote_aud_flat =
      R"({"input":[{"text":"x"},{"image":")" + img_path + R"("},{"audio":"https://example.com/a.wav"}]})";
  const std::string remote_aud_messages =
      R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"url":"http://example.com/a.wav"}},{"type":"text","text":"x"}]}]})";
  const std::string file_scheme_img =
      R"({"messages":[{"role":"user","content":[{"type":"image","image":"file:///tmp/a.png"},{"type":"text","text":"x"}]}]})";
  const std::string mixed_input_messages =
      "{\"input\":\"hello world\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"audio\",\"audio\":" +
      Json(aud_path).dump(-1) + "}]}]}";
  struct RejectCase {
    std::string id;
    std::string title;
    std::string input;
    std::string body;
    std::vector<std::string> needles;
  };
  const std::vector<RejectCase> rejects = {
      {"T54-W-REJECT-REMOTE-IMAGE-FLAT", "remote http image in flat ordered parts rejected without download",
       "input=[text x, image http://example.com/a.png, audio tone440 path]", remote_img_flat, {"remote", "never downloads"}},
      {"T54-W-REJECT-REMOTE-IMAGE-MESSAGES", "remote https image_url in messages rejected without download",
       "messages content [image_url https://example.com/a.png, text x]", remote_img_messages, {"remote", "never downloads"}},
      {"T54-W-REJECT-REMOTE-AUDIO-FLAT", "remote https audio in flat ordered parts rejected without download",
       "input=[text x, image square_gradient path, audio https://example.com/a.wav]", remote_aud_flat,
       {"remote", "never downloads"}},
      {"T54-W-REJECT-REMOTE-AUDIO-MESSAGES", "remote http input_audio url rejected without download",
       "messages content [input_audio.url http://example.com/a.wav, text x]", remote_aud_messages,
       {"remote", "never downloads"}},
      {"T54-W-REJECT-FILE-SCHEME-IMAGE", "non-offline file URI image in messages rejected",
       "messages content [image file:///tmp/a.png, text x]", file_scheme_img, {"scheme", "only local file paths"}},
      {"T54-W-REJECT-MIXED-INPUT-MESSAGES", "input and messages in one request rejected before backend",
       "input='hello world' + messages audio group", mixed_input_messages, {"mutually exclusive", "input", "messages"}},
  };
  for (const RejectCase &rc : rejects) {
    const HttpResult r = post_json(svc.port, rc.body, 60);
    bool ok_reject = r.status == 400 && !has(r.body, "\"data\"");
    for (const std::string &needle : rc.needles) ok_reject = ok_reject && has(r.body, needle);
    const HttpResult recovery = post_json(svc.port, text_baseline_body, 60);
    const bool recovery_ok = recovery.status == 200 && recovery.body == text_baseline_http.body;
    expect(rc.id, rc.title, rc.input, "HTTP 400 JSON error naming expected offline/mutex diagnostic; no data vector; immediate text recovery HTTP 200 byte-identical",
           excerpt(r) + "; recovery_http=" + std::to_string(recovery.status) +
               " recovery_byte_identical=" + (recovery_ok ? "true" : "false"),
           ok_reject && recovery_ok);
  }
  const HttpResult media_recovery =
      post_json(svc.port, flat_body_by_id.at("interleave-image-text-audio"), 300);
  expect("T54-W-RECOVERY-MEDIA-BASELINE", "valid interleaved request recovers byte-identically after all rejections",
         "same interleave-image-text-audio flat ordered parts baseline request",
         "HTTP 200; full response body identical to pre-rejection baseline",
         excerpt(media_recovery, 160) +
             "; byte_identical=" + (media_recovery.body == flat_http_by_id.at("interleave-image-text-audio").body ? "true" : "false"),
         media_recovery.status == 200 && media_recovery.body == flat_http_by_id.at("interleave-image-text-audio").body);

  const int status = stop_child(svc.child);
  save_service_evidence(svc, temp_root);
  const std::string log = read_file(temp_root + "/service.log");
  const bool shutdown_ok = exited_ok(status);
  expect("T54-W-SHUTDOWN", "real WeMM service exits cleanly on SIGTERM (exact child pid)", "SIGTERM to exact child pid",
         "exit code 0", "wait status=" + std::to_string(status), shutdown_ok);
  const bool passed = g_failures == 0 && g_checks > 0;
  write_report("wemm", model_dir, cache_dir, svc.args, props, props_ok, ready_ms, shutdown_ok, log);
  maybe_cleanup(temp_root, passed);
  return passed ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <gemma|wemm> ...\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  int rc = 2;
  if (mode == "gemma") rc = run_gemma(argc, argv);
  else if (mode == "wemm") rc = run_wemm(argc, argv);
  else std::fprintf(stderr, "unknown mode %s (expected gemma or wemm)\n", mode.c_str());
  std::printf("\nT54a1 %s: %d checks, %d failures\n", mode.c_str(), g_checks, g_failures);
  return rc;
}
