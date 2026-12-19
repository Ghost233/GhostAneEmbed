// Black-box T44a acceptance tests for WeMM-Embedding-Omni-0.9B GGUF vision
// resources: a read-only llama.cpp clip mmproj paired with a qwen35 GGUF text
// pack over the real ghost-ane-embed CLI/HTTP surface.
//
// Part A (offline vision tower segment, no engine/ANE): loads each mmproj via
// WemmVisionTower::load_from_gguf and compares projected image_embeds against
// the external same-source CPU FP32 reference for lossless images.
// Part B (real service): spawns the actual engine process per (text pack,
// mmproj) pair from the reference manifest, checks startup logs, /props,
// /v1/models, modalities=[text,image,video] (never audio), vision_source
// metadata, mmproj fingerprint in weight_source_sha256 and all 5 MRL
// IndexSignatures, image and joint image+text requests (local path and data
// URI) plus MRL dimensions, two real video requests on the first pair, audio
// HTTP 501 honesty, text-only GGUF control without --mmproj, recovery, and
// read-only source preservation. CLI derived-GGUF rejections run with
// --pack-only and fail before any ANE preparation.
//
// Skips (exit 77) when the reference manifest or external inputs are absent.
// No Python is imported or executed by this test or by the engine.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "image_decode.h"
#include "json_dom.h"
#include "model_metadata.h"
#include "wemm_npz.h"
#include "wemm_vision.h"
#include "wemm_vision_gguf.h"
#include "wemm_weights.h"

namespace fs = std::filesystem;
using ghostane::Json;
extern char **environ;

namespace {
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }
std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
bool write_file(const std::string &path, const std::string &content) {
  std::error_code ec; fs::create_directories(fs::path(path).parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc); out << content; return static_cast<bool>(out);
}
std::string make_temp_dir(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end()); buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) { std::perror("mkdtemp"); std::exit(2); }
  return std::string(created);
}
void remove_tree(const std::string &path) { std::error_code ec; fs::remove_all(path, ec); }
bool ends_with(const std::string &s, const std::string &suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}
std::string base64_encode(const std::string &bytes) {
  static const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out; std::size_t i = 0;
  while (i + 2 < bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) | (static_cast<unsigned char>(bytes[i + 1]) << 8) |
                       static_cast<unsigned char>(bytes[i + 2]);
    out.push_back(alphabet[(v >> 18) & 63]); out.push_back(alphabet[(v >> 12) & 63]);
    out.push_back(alphabet[(v >> 6) & 63]); out.push_back(alphabet[v & 63]); i += 3;
  }
  if (i + 1 == bytes.size()) {
    const unsigned v = static_cast<unsigned char>(bytes[i]) << 16;
    out.push_back(alphabet[(v >> 18) & 63]); out.push_back(alphabet[(v >> 12) & 63]); out += "==";
  } else if (i + 2 == bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) | (static_cast<unsigned char>(bytes[i + 1]) << 8);
    out.push_back(alphabet[(v >> 18) & 63]); out.push_back(alphabet[(v >> 12) & 63]);
    out.push_back(alphabet[(v >> 6) & 63]); out.push_back('=');
  }
  return out;
}
double cosine(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
double cosine_rows(const float *a, const float *b, int rows, int cols) {
  double dot = 0, na = 0, nb = 0;
  for (int i = 0; i < rows * cols; ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
double l2_norm(const std::vector<double> &v) { double s = 0; for (double x : v) s += x * x; return std::sqrt(s); }
std::vector<double> float_vector(const std::vector<float> &v) { return std::vector<double>(v.begin(), v.end()); }
std::string basename_of(const std::string &path) {
  const std::size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}
const Json *jfield(const Json &obj, const char *key) {
  return obj.is_object() ? obj.find(key) : nullptr;
}
std::string jstr(const Json &obj, const char *key) {
  const Json *v = jfield(obj, key); return v != nullptr && v->is_string() ? v->as_string() : std::string();
}
long long jint(const Json &obj, const char *key, long long fallback = -1) {
  const Json *v = jfield(obj, key); return v != nullptr && v->is_number() ? static_cast<long long>(v->as_int()) : fallback;
}
std::string expected_preimage(const std::string &aggregate_sha, int dim, const std::string &source_dtype) {
  return "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=" + std::to_string(dim) +
         "|normalization=bf16_prefix|weight_source_sha256=" + aggregate_sha +
         "|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=" + source_dtype;
}

struct RefCase {
  std::string id, image, vector_file;
  Json http_input;
  long long token_count = 0, image_tokens = 0;
};
struct RefPair {
  std::string name, gate_kind;
  double gate_cos = 0.995;
  std::string text_name, text_path, text_sha, text_dtype;
  std::string mmproj_name, mmproj_path, mmproj_sha, mmproj_dtype;
  Json mmproj_type_counts;
  int mmproj_source_tensors = 0, mmproj_weight_tensors = 0;
  long long mmproj_weight_bytes_fp32 = 0;
  std::vector<RefCase> cases;
};
struct RefDoc {
  std::string official_ref_dir, model_dir;
  std::vector<RefPair> pairs;
};

bool load_ref_doc(const std::string &ref_dir, RefDoc *doc, std::string *error) {
  try {
    const Json root = Json::parse(read_file(ref_dir + "/manifest.json"));
    doc->official_ref_dir = jstr(root, "official_vision_reference_dir");
    const Json *model = jfield(root, "model");
    doc->model_dir = model ? jstr(*model, "directory") : "";
    for (const Json &p : root.at("pairs").as_array()) {
      RefPair pair;
      pair.name = jstr(p, "name"); pair.gate_kind = jstr(p, "gate_kind");
      const Json *gate = jfield(p, "gate_cos"); pair.gate_cos = gate ? gate->as_number() : 0.995;
      const Json &text = p.at("text_pack");
      pair.text_name = jstr(text, "name"); pair.text_path = jstr(text, "path");
      pair.text_sha = jstr(text, "sha256"); pair.text_dtype = jstr(text, "source_dtype");
      const Json &mm = p.at("mmproj");
      pair.mmproj_name = jstr(mm, "name"); pair.mmproj_path = jstr(mm, "path");
      pair.mmproj_sha = jstr(mm, "sha256"); pair.mmproj_dtype = jstr(mm, "source_dtype");
      pair.mmproj_type_counts = mm.at("tensor_type_counts");
      pair.mmproj_source_tensors = static_cast<int>(jint(mm, "gguf_tensors", 154));
      pair.mmproj_weight_tensors = static_cast<int>(jint(mm, "canonical_tensors", 153));
      const Json *t = mm.find("weight_bytes_fp32");
      pair.mmproj_weight_bytes_fp32 = t ? t->as_int() : 402371584;
      for (const Json &c : p.at("cases").as_array()) {
        RefCase rc;
        rc.id = jstr(c, "id"); rc.image = jstr(c, "image"); rc.vector_file = jstr(c, "vector_file");
        rc.http_input = c.at("http_input");
        rc.token_count = jint(c, "token_count"); rc.image_tokens = jint(c, "image_tokens");
        pair.cases.push_back(std::move(rc));
      }
      doc->pairs.push_back(std::move(pair));
    }
    return !doc->pairs.empty();
  } catch (const std::exception &e) { if (error) *error = e.what(); return false; }
}

// -------------------------- HTTP / process harness ---------------------------
std::uint16_t reserve_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) { std::perror("bind"); std::exit(2); }
  socklen_t length = sizeof(addr); ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &length);
  const std::uint16_t port = ntohs(addr.sin_port); ::close(fd); return port;
}
struct HttpResult { bool connected = false; int status = 0; std::string body; };
HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path, const std::string &body) {
  HttpResult result; const int fd = ::socket(AF_INET, SOCK_STREAM, 0); if (fd < 0) return result;
  timeval timeout{240, 0}; ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons(port); ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    result.connected = true;
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (method == "POST") request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    request += "\r\n"; request += body;
    std::size_t sent = 0;
    while (sent < request.size()) {
      const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, 0);
      if (n <= 0) break; sent += static_cast<std::size_t>(n);
    }
    std::string raw; char buffer[8192];
    for (;;) {
      const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
      if (n <= 0) break; raw.append(buffer, static_cast<std::size_t>(n));
    }
    const std::size_t header_end = raw.find("\r\n\r\n");
    if (header_end != std::string::npos) {
      const std::string header = raw.substr(0, header_end); const std::size_t space = header.find(' ');
      if (header.rfind("HTTP/1.", 0) == 0 && space != std::string::npos) result.status = std::atoi(header.c_str() + space + 1);
      result.body = raw.substr(header_end + 4);
    }
  }
  ::close(fd); return result;
}

std::vector<std::string> base_env(const std::string &home, const std::string &tmpdir) {
  std::vector<std::string> env;
  for (char **item = environ; item != nullptr && *item != nullptr; ++item) {
    const std::string entry = *item;
    if (entry.rfind("HOME=", 0) == 0 || entry.rfind("CFFIXED_USER_HOME=", 0) == 0 ||
        entry.rfind("TMPDIR=", 0) == 0 || entry.rfind("GHOST_ANE_EMBED_CACHE_DIR=", 0) == 0 ||
        entry.rfind("GHOSTANE_ANE_LIBRARY_PATH=", 0) == 0) continue;
    env.push_back(entry);
  }
  env.push_back("HOME=" + home); env.push_back("CFFIXED_USER_HOME=" + home); env.push_back("TMPDIR=" + tmpdir);
  return env;
}
struct Service { pid_t pid = -1; std::uint16_t port = 0; std::string log_path; bool exited = false; int exit_status = -1; };
Service spawn_service(const std::string &exe, const std::vector<std::string> &extra_args, const std::string &cache_dir,
                      const std::string &work_dir, const std::string &tag, const std::string &home, const std::string &tmpdir) {
  Service s; s.port = reserve_free_port(); remove_tree(home); fs::create_directories(home);
  s.log_path = work_dir + "/service-" + tag + ".log";
  const std::string out_path = work_dir + "/service-" + tag + ".stdout";
  std::vector<std::string> args = {exe}; args.insert(args.end(), extra_args.begin(), extra_args.end());
  args.push_back("--host"); args.push_back("127.0.0.1"); args.push_back("--port"); args.push_back(std::to_string(s.port));
  args.push_back("--cache-dir"); args.push_back(cache_dir);
  const pid_t pid = ::fork();
  if (pid < 0) { std::perror("fork"); std::exit(2); }
  if (pid == 0) {
    ::setenv("HOME", home.c_str(), 1); ::setenv("CFFIXED_USER_HOME", home.c_str(), 1); ::setenv("TMPDIR", tmpdir.c_str(), 1);
    ::unsetenv("GHOSTANE_ANE_LIBRARY_PATH");
    const int out_fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    const int err_fd = ::open(s.log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (out_fd < 0 || err_fd < 0) ::_exit(126);
    ::dup2(out_fd, STDOUT_FILENO); ::dup2(err_fd, STDERR_FILENO); ::close(out_fd); ::close(err_fd);
    std::vector<char *> argv; for (std::string &a : args) argv.push_back(a.data()); argv.push_back(nullptr);
    ::execv(exe.c_str(), argv.data()); ::_exit(127);
  }
  s.pid = pid; return s;
}
void stop_service(Service &s) {
  if (s.pid <= 0 || s.exited) return;
  ::kill(s.pid, SIGTERM);
  for (int i = 0; i < 400; ++i) {
    int status = 0; const pid_t r = ::waitpid(s.pid, &status, WNOHANG);
    if (r == s.pid) { s.exited = true; s.exit_status = status; return; }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  ::kill(s.pid, SIGKILL); int status = 0; ::waitpid(s.pid, &status, 0); s.exited = true; s.exit_status = status;
}
bool wait_ready(Service &svc, int timeout_s, bool *saw_loading, bool *loading_reject_ok, bool *checked_loading) {
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    int status = 0; const pid_t r = ::waitpid(svc.pid, &status, WNOHANG);
    if (r == svc.pid) { svc.exited = true; svc.exit_status = status; return false; }
    const HttpResult health = http_request(svc.port, "GET", "/health", "");
    if (health.status == 503) {
      if (saw_loading) *saw_loading = true;
      if (checked_loading && !*checked_loading) {
        const HttpResult pending = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":\"hello\"}");
        if (loading_reject_ok) *loading_reject_ok = pending.status == 503 && has(pending.body, "loading");
        *checked_loading = true;
      }
    }
    if (health.status == 200) return true;
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(timeout_s)) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

struct CliCapture { int status = -1; bool timed_out = false; std::string output; };
CliCapture run_cli(const std::string &exe, const std::vector<std::string> &args, const std::string &work_dir,
                   const std::string &home, const std::string &tmpdir, int timeout_ms) {
  CliCapture c; const std::string path = work_dir + "/cli-" + std::to_string(::getpid()) + "-" + std::to_string(std::rand()) + ".log";
  std::vector<std::string> storage = {exe}; storage.insert(storage.end(), args.begin(), args.end());
  std::vector<std::string> env = base_env(home, tmpdir);
  const pid_t pid = ::fork();
  if (pid < 0) { std::perror("fork"); std::exit(2); }
  if (pid == 0) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) ::_exit(126);
    ::dup2(fd, STDOUT_FILENO); ::dup2(fd, STDERR_FILENO); ::close(fd);
    std::vector<char *> argv, envp;
    for (std::string &a : storage) argv.push_back(a.data()); argv.push_back(nullptr);
    for (std::string &a : env) envp.push_back(a.data()); envp.push_back(nullptr);
    ::execve(exe.c_str(), argv.data(), envp.data()); ::_exit(127);
  }
  int waited = 0; int status = 0;
  for (;;) {
    const pid_t r = ::waitpid(pid, &status, WNOHANG);
    if (r == pid) { c.status = status; break; }
    if (waited >= timeout_ms) { c.timed_out = true; ::kill(pid, SIGKILL); ::waitpid(pid, &status, 0); c.status = status; break; }
    std::this_thread::sleep_for(std::chrono::milliseconds(20)); waited += 20;
  }
  c.output = read_file(path); ::unlink(path.c_str()); return c;
}

Json resolve_request(const Json &value, const std::string &images_dir, const std::string &videos_dir, bool data_uri) {
  if (value.is_object()) {
    Json out = Json::object();
    for (const auto &entry : value.as_object()) {
      const std::string &key = entry.first; const Json &child = entry.second;
      if ((key == "image" || key == "video") && child.is_string()) {
        const std::string name = child.as_string();
        const bool is_image = key == "image";
        if (name.rfind("data:", 0) == 0 || name.rfind("http", 0) == 0) out.set(key, Json(name));
        else if (data_uri) {
          const std::string bytes = read_file((is_image ? images_dir : videos_dir) + "/" + name);
          std::string mime = is_image ? (ends_with(name, ".png") ? "image/png" : ends_with(name, ".webp") ? "image/webp" : "image/jpeg")
                                      : (ends_with(name, ".mov") ? "video/quicktime" : "video/mp4");
          out.set(key, Json((is_image ? "data:image/" : "data:video/") + mime.substr(mime.find('/') + 1) + ";base64," + base64_encode(bytes)));
        } else out.set(key, Json((is_image ? images_dir : videos_dir) + "/" + name));
      } else out.set(key, resolve_request(child, images_dir, videos_dir, data_uri));
    }
    return out;
  }
  if (value.is_array()) {
    Json out = Json::array();
    for (const Json &item : value.as_array()) out.push(resolve_request(item, images_dir, videos_dir, data_uri));
    return out;
  }
  return value;
}

std::vector<double> embedding_values(const std::string &body, bool *ok, Json *root_out = nullptr) {
  std::vector<double> values; *ok = false;
  try {
    const Json root = Json::parse(body);
    if (root_out) *root_out = root;
    for (const Json &x : root.at("data").as_array()[0].at("embedding").as_array()) values.push_back(x.as_number());
    *ok = true;
  } catch (...) { *ok = false; }
  return values;
}
bool bf16_exact(const std::vector<double> &values) {
  if (values.empty()) return false;
  for (const double value : values) {
    float f = static_cast<float>(value); std::uint32_t bits = 0; std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0xffffu) != 0) return false;
  }
  return true;
}

// -------------------------- Part A: offline tower segment --------------------
bool run_offline(const RefDoc &doc, const std::string &ref_dir, const std::string &images_dir) {
  std::printf("\n[offline vision tower segment: GGUF mmproj -> CPU FP32 image_embeds vs same-source reference]\n");
  bool all_ok = true;
  for (const RefPair &pair : doc.pairs) {
    std::string error;
    std::shared_ptr<const ghostane::WemmVisionTower> tower = ghostane::WemmVisionTower::load_from_gguf(pair.mmproj_path, &error);
    check(tower != nullptr && tower->load_info().available,
          pair.name + ": WemmVisionTower::load_from_gguf succeeds: " + error);
    if (!tower) { all_ok = false; continue; }
    const ghostane::WemmVisionLoadInfo &li = tower->load_info();
    check(li.profile == "cpu-fp32" && li.compute_units == "cpu" && li.blocks == 12 &&
              li.weight_tensors == 153 && li.source_tensors == 154 && li.weight_bytes_fp32 == 402371584 &&
              li.source_format == "gguf-mmproj" && li.source_file == basename_of(pair.mmproj_path) &&
              li.source_sha256 == pair.mmproj_sha && li.source_dtype == pair.mmproj_dtype &&
              li.architecture == "clip" && li.projector_type == "qwen3vl_merger",
          pair.name + ": honest load info cpu-fp32, 12 blocks, 153 canonical/154 GGUF tensors, 402371584 FP32 bytes, source_dtype=" +
              li.source_dtype + ", sha=" + li.source_sha256.substr(0, 16) + "...");
    for (const RefCase &rc : pair.cases) {
      const std::string image_path = images_dir + "/" + rc.image;
      ghostane::DecodedImage decoded;
      const bool decoded_ok = ghostane::decode_image_file(image_path, &decoded, &error);
      ghostane::WemmImagePreprocessInfo prepared;
      const bool prepared_ok = decoded_ok && ghostane::prepare_wemm_vision_inputs(decoded, &prepared, &error);
      std::vector<float> projected;
      ghostane::WemmVisionStats stats;
      const bool projected_ok = prepared_ok && tower->project(prepared, &projected, &stats, &error);
      const auto npz = ghostane::read_npz(ref_dir + "/" + rc.vector_file);
      const auto &ref = npz.at("image_embeds");
      const int rows = static_cast<int>(rc.image_tokens);
      double flat_cos = -2.0, min_token = -2.0;
      if (projected_ok && static_cast<int>(projected.size()) == rows * 1024 &&
          ref.values.size() == static_cast<std::size_t>(rows) * 1024) {
        flat_cos = cosine_rows(projected.data(), ref.values.data(), rows, 1024);
        min_token = 1.0;
        for (int r = 0; r < rows; ++r) {
          min_token = std::min(min_token, cosine_rows(projected.data() + r * 1024, ref.values.data() + r * 1024, 1, 1024));
        }
      }
      const bool lossless = !ends_with(rc.image, ".jpg") && !ends_with(rc.image, ".jpeg");
      const bool pass = projected_ok && static_cast<int>(projected.size()) == rows * 1024 &&
                        stats.blocks == 12 && stats.merged_tokens == rows &&
                        (!lossless || (flat_cos >= 0.9999 && min_token >= 0.9995));
      check(pass, pair.name + " / " + rc.id + ": " + std::to_string(rows) + " projected tokens, flat_cos=" +
                      std::to_string(flat_cos) + ", token_min=" + std::to_string(min_token) +
                      (lossless ? " (lossless same-source gate flat>=0.9999)" : " (JPEG decoder rounding vs Pillow; informational, final HTTP gate applies)"));
      all_ok = all_ok && pass;
    }
  }
  return all_ok;
}

// -------------------------- Part B: real service -----------------------------
struct PairResult { bool ok = true; std::vector<double> text_embedding; };

bool verify_props(const RefPair &pair, std::uint16_t port) {
  const HttpResult props = http_request(port, "GET", "/props", "");
  const HttpResult props2 = http_request(port, "GET", "/props", "");
  const HttpResult models = http_request(port, "GET", "/v1/models", "");
  const bool status_ok = props.status == 200 && props2.status == 200 && props.body == props2.body && models.status == 200;
  check(status_ok, pair.name + ": /props 200 deterministic and /v1/models 200");
  bool ok = status_ok;
  try {
    const Json p = Json::parse(props.body);
    const Json m = Json::parse(models.body);
    const auto &mods = p.at("modalities").as_array();
    const bool mods_ok = mods.size() == 3 && mods[0].as_string() == "text" && mods[1].as_string() == "image" &&
                         mods[2].as_string() == "video";
    check(mods_ok, pair.name + ": /props modalities=[text,image,video] (no audio claimed)");
    const Json &towers = p.at("modality_towers");
    auto tower_is = [](const Json &t, const char *state, bool available, bool loaded) {
      return jstr(t, "state") == state && jfield(t, "available") != nullptr && t.at("available").as_bool() == available &&
             jfield(t, "loaded") != nullptr && t.at("loaded").as_bool() == loaded;
    };
    const bool towers_ok = tower_is(towers.at("text"), "loaded", true, true) &&
                           tower_is(towers.at("vision"), "loaded", true, true) &&
                           tower_is(towers.at("audio"), "unavailable", false, false);
    check(towers_ok, pair.name + ": modality_towers text=loaded vision=loaded audio=unavailable(false/false)");
    const Json &vs = p.at("vision_source");
    std::map<std::string, long long> actual_counts, expected_counts;
    for (const auto &e : vs.at("tensor_type_counts").as_object()) actual_counts[e.first] = static_cast<long long>(e.second.as_int());
    for (const auto &e : pair.mmproj_type_counts.as_object()) expected_counts[e.first] = static_cast<long long>(e.second.as_int());
    const bool vs_ok = jfield(vs, "available") != nullptr && vs.at("available").as_bool() &&
                       jstr(vs, "state") == "loaded" && jstr(vs, "format") == "gguf-mmproj" &&
                       jstr(vs, "file") == basename_of(pair.mmproj_path) && jstr(vs, "sha256") == pair.mmproj_sha &&
                       jstr(vs, "source_dtype") == pair.mmproj_dtype && jstr(vs, "architecture") == "clip" &&
                       jstr(vs, "projector_type") == "qwen3vl_merger" && jstr(vs, "profile") == "cpu-fp32" &&
                       jstr(vs, "compute_units") == "cpu" && jint(vs, "blocks") == 12 && jint(vs, "hidden") == 768 &&
                       jint(vs, "out_hidden") == 1024 && jint(vs, "source_tensors") == pair.mmproj_source_tensors &&
                       jint(vs, "weight_tensors") == pair.mmproj_weight_tensors &&
                       jint(vs, "weight_bytes_fp32") == pair.mmproj_weight_bytes_fp32 && actual_counts == expected_counts;
    check(vs_ok, pair.name + ": /props vision_source reports gguf-mmproj file/sha256/source_dtype=" + pair.mmproj_dtype +
                     " clip/qwen3vl_merger cpu-fp32 12 blocks 154/153 tensors and exact per-type tensor counts");
    const std::string aggregate = ghostane::compute_weight_source_sha256(
        {{basename_of(pair.text_path), pair.text_sha}, {basename_of(pair.mmproj_path), pair.mmproj_sha}});
    const Json &files = p.at("weight_source_files");
    const bool files_ok = files.as_object().size() == 2 && jstr(p, "weight_source_sha256") == aggregate &&
                          jstr(files, basename_of(pair.text_path).c_str()) == pair.text_sha &&
                          jstr(files, basename_of(pair.mmproj_path).c_str()) == pair.mmproj_sha;
    check(files_ok, pair.name + ": weight_source_files pins both GGUF basenames+SHA-256 and aggregate weight_source_sha256=" +
                        aggregate.substr(0, 16) + "...");
    const bool fields_ok = jstr(p, "model") == "wemm-embedding-omni-0.9b" && jstr(p, "requested_quant") == "original" &&
                           jstr(p, "source_dtype") == pair.text_dtype && jstr(p, "effective_profile") == "ane-fp16+cpu-fp32" &&
                           jstr(p, "profile") == "ane-fp16+cpu-fp32" && jstr(p, "compute_units") == "privateANE+CPU" &&
                           jstr(p, "normalization") == "bf16_prefix" && jstr(p, "pooling") == "last" &&
                           jint(p, "output_dimensions") == 1024 && jint(p, "bucket_tokens") == 64 &&
                           jint(p, "context_length") == 64;
    check(fields_ok, pair.name + ": /props profile=ane-fp16+cpu-fp32 source_dtype=" + pair.text_dtype +
                         " requested_quant=original bf16_prefix last-pooling 1024-d 64-token bucket");
    const Json &sigs = p.at("index_signatures");
    bool sigs_ok = sigs.as_object().size() == 5;
    for (const int dim : {64, 128, 256, 512, 1024}) {
      const std::string key = std::to_string(dim);
      if (jstr(sigs, key.c_str()) != ghostane::sha256_bytes(expected_preimage(aggregate, dim, pair.text_dtype))) sigs_ok = false;
    }
    check(sigs_ok, pair.name + ": all 5 MRL IndexSignatures fingerprint text pack + mmproj aggregate and source_dtype=" + pair.text_dtype);
    const Json &item = m.at("data").as_array()[0];
    const auto &mmods = item.at("modalities").as_array();
    const Json &mvs = item.at("vision_source");
    const bool models_ok = mmods.size() == 3 && mmods[0].as_string() == "text" && mmods[1].as_string() == "image" &&
                           mmods[2].as_string() == "video" && jstr(mvs, "format") == "gguf-mmproj" &&
                           jstr(mvs, "sha256") == pair.mmproj_sha && jstr(mvs, "source_dtype") == pair.mmproj_dtype &&
                           jstr(item, "weight_source_sha256") == aggregate && jstr(item, "source_dtype") == pair.text_dtype;
    check(models_ok, pair.name + ": /v1/models mirrors modalities/vision_source and two-file weight fingerprint");
    ok = ok && mods_ok && towers_ok && vs_ok && files_ok && fields_ok && sigs_ok && models_ok;
  } catch (const std::exception &e) {
    check(false, pair.name + ": parse /props /v1/models: " + e.what()); ok = false;
  }
  return ok;
}

PairResult run_pair_service(const std::string &exe, const RefDoc &doc, const RefPair &pair, const std::string &ref_dir,
                            const std::string &images_dir, const std::string &videos_dir, const std::string &t42_ref_dir,
                            const std::string &cache_dir, const std::string &work_dir, const std::string &tmpdir,
                            bool first_pair) {
  PairResult result;
  std::printf("\n[real service pair %s]\n", pair.name.c_str());
  Service svc; std::string log; bool ready = false;
  bool saw_loading = false, loading_reject_ok = false, checked_loading = false;
  for (int attempt = 1; attempt <= 3 && !ready; ++attempt) {
    const std::string home = work_dir + "/home-" + pair.name + "-" + std::to_string(attempt);
    svc = spawn_service(exe, {"-m", pair.text_path, "-mm", pair.mmproj_path}, cache_dir, work_dir,
                        pair.name + "-" + std::to_string(attempt), home, tmpdir);
    if (wait_ready(svc, 300, &saw_loading, &loading_reject_ok, &checked_loading)) { ready = true; break; }
    stop_service(svc);
    log = read_file(svc.log_path);
    if (!has(log, "no ANE resources") && !has(log, "transient")) break;
    std::this_thread::sleep_for(std::chrono::seconds(2));
  }
  log = read_file(svc.log_path);
  check(ready, pair.name + ": real ghost-ane-embed reached /health 200; log=" + svc.log_path);
  if (!ready) {
    std::printf("%s\n", log.substr(log.size() > 4000 ? log.size() - 4000 : 0).c_str());
    stop_service(svc); result.ok = false; return result;
  }
  check(saw_loading && loading_reject_ok, pair.name + ": observed HTTP 503 loading and loading-state embedding rejection");
  std::size_t kernel_lines = 0;
  const std::string marker = "wemm kernel ";
  for (std::size_t pos = log.find(marker); pos != std::string::npos; pos = log.find(marker, pos + 1)) ++kernel_lines;
  const bool log_ok = has(log, "wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96") &&
                      kernel_lines == 96 && has(log, "device=ane+cpu") && has(log, "formal_ane_success=true") &&
                      has(log, "wemm vision tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu source_format=gguf-mmproj") &&
                      has(log, "source_file=" + basename_of(pair.mmproj_path)) &&
                      has(log, "source_sha256=" + pair.mmproj_sha) &&
                      has(log, "source_dtype=" + pair.mmproj_dtype) &&
                      has(log, "architecture=clip projector_type=qwen3vl_merger source_tensors=154") &&
                      has(log, "blocks=12 hidden=768 out_hidden=1024 weight_tensors=153 weight_bytes_fp32=402371584") &&
                      has(log, "modalities=[text,image,video]") && has(log, "text_trunk=device=privateANE+CPU") &&
                      has(log, "wemm audio tower: state=unavailable available=no");
  check(log_ok, pair.name + ": startup log records 24-layer/96-kernel private ANE text trunk, CPU FP32 gguf-mmproj vision tower with source sha/dtype/counts, modalities [text,image,video] and audio unavailable");
  result.ok = result.ok && log_ok;
  result.ok = verify_props(pair, svc.port) && result.ok;

  const HttpResult text_before = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":\"hello\"}");
  bool text_ok = text_before.status == 200;
  if (text_ok) {
    bool parsed = false;
    result.text_embedding = embedding_values(text_before.body, &parsed);
    text_ok = parsed && result.text_embedding.size() == 1024 && std::fabs(l2_norm(result.text_embedding) - 1.0) <= 0.005;
  }
  check(text_ok, pair.name + ": text-only request HTTP 200 finite 1024-d L2-normalized while mmproj is loaded");
  result.ok = result.ok && text_ok;

  std::string first_local_body, first_request_body;
  const std::string aggregate = ghostane::compute_weight_source_sha256(
      {{basename_of(pair.text_path), pair.text_sha}, {basename_of(pair.mmproj_path), pair.mmproj_sha}});
  bool image_ok = true;
  for (const RefCase &rc : pair.cases) {
    Json request = Json::object();
    request.set("input", resolve_request(rc.http_input, images_dir, videos_dir, false));
    const std::string request_body = request.dump(-1);
    const HttpResult local = http_request(svc.port, "POST", "/v1/embeddings", request_body);
    bool parsed = false;
    double cos = -2.0, official_cos = -2.0, norm = 0.0, max_abs = 0.0;
    bool fields_ok = false, finite = true;
    long long prompt_tokens = -1;
    if (local.status == 200) {
      try {
        bool ok_values = false; Json root;
        std::vector<double> values = embedding_values(local.body, &ok_values, &root);
        if (ok_values) {
          const auto npz = ghostane::read_npz(ref_dir + "/" + rc.vector_file);
          const std::vector<double> ref = float_vector(npz.at("final").values);
          cos = cosine(values, ref); norm = l2_norm(values);
          for (double v : values) finite = finite && std::isfinite(v);
          for (std::size_t i = 0; i < values.size() && i < ref.size(); ++i) max_abs = std::max(max_abs, std::fabs(values[i] - ref[i]));
          prompt_tokens = root.at("usage").at("prompt_tokens").as_int();
          fields_ok = values.size() == 1024 && root.at("object").as_string() == "list" &&
                      root.at("data").as_array()[0].at("index").as_int() == 0 &&
                      root.at("model").as_string() == "wemm-embedding-omni-0.9b" &&
                      prompt_tokens == rc.token_count && root.at("usage").at("total_tokens").as_int() == rc.token_count;
          const std::string official_path = doc.official_ref_dir + "/" + rc.id + ".npz";
          std::error_code ec;
          if (fs::is_regular_file(official_path, ec)) {
            const auto onpz = ghostane::read_npz(official_path);
            official_cos = cosine(values, float_vector(onpz.at("final").values));
          }
          parsed = true;
        }
      } catch (const std::exception &e) { std::printf("  parse error for %s: %s\n", rc.id.c_str(), e.what()); }
    }
    const bool high_precision_pair = pair.text_dtype == "bf16-gguf" && pair.mmproj_dtype == "f16+f32-mmproj";
    const bool pass = parsed && fields_ok && finite && cos >= pair.gate_cos && std::fabs(norm - 1.0) <= 0.005 &&
                      (!high_precision_pair || official_cos >= 0.999);
    check(pass, pair.name + " / " + rc.id + ": HTTP 200 tokens=" + std::to_string(prompt_tokens) + " finite 1024-d L2=" +
                    std::to_string(norm) + " same_source_cos=" + std::to_string(cos) + " (gate>=" + std::to_string(pair.gate_cos) +
                    ") official_cos=" + std::to_string(official_cos) + " max_abs=" + std::to_string(max_abs));
    image_ok = image_ok && pass;
    if (first_local_body.empty()) { first_local_body = local.body; first_request_body = request_body; }
    Json data_request = Json::object();
    data_request.set("input", resolve_request(rc.http_input, images_dir, videos_dir, true));
    const HttpResult via_data = http_request(svc.port, "POST", "/v1/embeddings", data_request.dump(-1));
    const bool parity = local.status == 200 && via_data.status == 200 && via_data.body == local.body;
    check(parity, pair.name + " / " + rc.id + ": data URI request returns HTTP 200 byte-identical response to local path");
    image_ok = image_ok && parity;
  }
  result.ok = image_ok && result.ok;

  bool mrl_ok = true;
  {
    const RefCase &first = pair.cases.front();
    const auto npz = ghostane::read_npz(ref_dir + "/" + first.vector_file);
    const std::vector<double> ref_native = float_vector(npz.at("final").values);
    bool native_ok = false;
    const std::vector<double> native = embedding_values(first_local_body, &native_ok);
    for (const int dim : {64, 128, 256, 512, 1024}) {
      Json request = Json::object();
      request.set("input", resolve_request(first.http_input, images_dir, videos_dir, false));
      request.set("dimensions", Json(dim));
      const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", request.dump(-1));
      bool ok = false; double cos = -2.0, norm = 0.0;
      if (r.status == 200) {
        try {
          bool parsed = false; Json root;
          std::vector<double> values = embedding_values(r.body, &parsed, &root);
          const bool finite = std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
          norm = l2_norm(values);
          std::vector<double> prefix(ref_native.begin(), ref_native.begin() + dim);
          const double pn = l2_norm(prefix); for (double &v : prefix) v /= pn;
          cos = cosine(values, prefix);
          bool sig_ok = root.at("index_signature").as_string() == ghostane::sha256_bytes(expected_preimage(aggregate, dim, pair.text_dtype));
          const bool fields = values.size() == static_cast<std::size_t>(dim) && root.at("dimensions").as_int() == dim &&
                              root.at("normalization").as_string() == "bf16_prefix" &&
                              root.at("usage").at("prompt_tokens").as_int() == first.token_count &&
                              root.at("model").as_string() == "wemm-embedding-omni-0.9b";
          ok = parsed && finite && fields && sig_ok && bf16_exact(values) && std::fabs(norm - 1.0) <= 0.005 &&
               cos >= pair.gate_cos && (dim != 1024 || (native_ok && r.body == first_local_body));
        } catch (const std::exception &e) { std::printf("  MRL parse error: %s\n", e.what()); }
      }
      check(ok, pair.name + " MRL dim=" + std::to_string(dim) + ": HTTP 200 bf16_prefix bounded, signature matches, norm=" +
                    std::to_string(norm) + " cosine_vs_reference_prefix=" + std::to_string(cos) +
                    " (gate>=" + std::to_string(pair.gate_cos) + ")");
      mrl_ok = mrl_ok && ok;
    }
  }
  result.ok = mrl_ok && result.ok;

  if (first_pair) {
    std::error_code ec;
    const std::string t42_manifest_path = t42_ref_dir + "/manifest.json";
    if (fs::is_regular_file(t42_manifest_path, ec)) {
      const Json t42 = Json::parse(read_file(t42_manifest_path));
      for (const char *wanted : {"video-mp4-only", "video-mp4-text-appended"}) {
        const Json *found = nullptr;
        for (const Json &c : t42.at("cases").as_array()) if (jstr(c, "id") == wanted) { found = &c; break; }
        if (found == nullptr) { check(false, pair.name + ": T42 video case " + wanted + " present"); result.ok = false; continue; }
        Json request = Json::object();
        request.set("input", resolve_request(found->at("http_input"), images_dir, videos_dir, false));
        const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", request.dump(-1));
        bool ok = false; double cos = -2.0, norm = 0.0; long long tokens = -1;
        if (r.status == 200) {
          try {
            bool parsed = false; Json root;
            std::vector<double> values = embedding_values(r.body, &parsed, &root);
            const auto npz = ghostane::read_npz(t42_ref_dir + "/" + jstr(*found, "vector_file"));
            cos = cosine(values, float_vector(npz.at("final").values)); norm = l2_norm(values);
            tokens = root.at("usage").at("prompt_tokens").as_int();
            ok = parsed && values.size() == 1024 && std::fabs(norm - 1.0) <= 0.005 && cos >= 0.999 &&
                 tokens == jint(*found, "token_count") &&
                 std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); });
          } catch (...) { ok = false; }
        }
        check(ok, pair.name + " / " + wanted + ": real video request through mmproj vision tower + 96-kernel ANE text trunk HTTP 200 tokens=" +
                      std::to_string(tokens) + " L2=" + std::to_string(norm) + " official_video_cos=" + std::to_string(cos));
        result.ok = result.ok && ok;
      }
      const std::string live_log = read_file(svc.log_path);
      check(has(live_log, "wemm video ok: device=cpu profile=cpu-fp32") && has(live_log, "wemm video request ok:"),
            pair.name + ": video request logs CPU FP32 vision tower and private ANE text trunk");
    }
  }

  const HttpResult audio = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":{\"audio\":\"/definitely/missing/t44a.wav\"}}");
  const bool audio_ok = audio.status == 501 && has(audio.body, "audio input is not available") && !has(audio.body, "embedding");
  check(audio_ok, pair.name + ": audio request explicitly HTTP 501 (mmproj supplies vision only; audio not overclaimed)");
  result.ok = result.ok && audio_ok;
  const HttpResult remote = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":{\"image\":\"http://example.com/t44a.png\"}}");
  const bool remote_ok = remote.status == 400 && has(remote.body, "remote") && has(remote.body, "never downloads");
  Json bad_dims = Json::object();
  bad_dims.set("input", resolve_request(pair.cases.front().http_input, images_dir, videos_dir, false));
  bad_dims.set("dimensions", Json(2048));
  const HttpResult badim = http_request(svc.port, "POST", "/v1/embeddings", bad_dims.dump(-1));
  const bool bad_ok = badim.status == 400 && has(badim.body, "dimensions");
  check(remote_ok && bad_ok, pair.name + ": remote image 400 never downloads and invalid dimensions 400 rejected");
  const HttpResult recovered = http_request(svc.port, "POST", "/v1/embeddings", first_request_body);
  const bool recovered_ok = recovered.status == 200 && recovered.body == first_local_body;
  check(recovered_ok, pair.name + ": after rejections, valid first image request returns HTTP 200 byte-identical vector (recovery)");
  result.ok = result.ok && remote_ok && bad_ok && recovered_ok;

  stop_service(svc);
  const bool exited_ok = svc.exited && WIFEXITED(svc.exit_status) && WEXITSTATUS(svc.exit_status) == 0;
  check(exited_ok, pair.name + ": real service shuts down cleanly on SIGTERM (exit 0)");
  result.ok = result.ok && exited_ok;
  if (!result.ok) std::printf("pair failure log: %s\n", svc.log_path.c_str());
  return result;
}

bool run_text_only_control(const std::string &exe, const RefDoc &doc, const std::string &images_dir,
                           const std::string &cache_dir, const std::string &work_dir, const std::string &tmpdir,
                           const std::vector<double> &with_mmproj_text) {
  std::printf("\n[text-only GGUF control: no --mmproj, honest text-only capability]\n");
  const RefPair &pair = doc.pairs.front();
  const std::string home = work_dir + "/home-text-only";
  Service svc = spawn_service(exe, {"-m", pair.text_path}, cache_dir, work_dir, "text-only", home, tmpdir);
  bool saw_loading = false, loading_reject_ok = false, checked_loading = false;
  bool ready = false;
  for (int attempt = 1; attempt <= 3 && !ready; ++attempt) {
    if (attempt > 1) svc = spawn_service(exe, {"-m", pair.text_path}, cache_dir, work_dir, "text-only-" + std::to_string(attempt), home, tmpdir);
    ready = wait_ready(svc, 300, &saw_loading, &loading_reject_ok, &checked_loading);
    if (!ready) { stop_service(svc); std::this_thread::sleep_for(std::chrono::seconds(2)); svc = Service{}; }
  }
  if (!ready && svc.pid > 0) stop_service(svc);
  check(ready, "text-only GGUF control reached /health 200");
  if (!ready) return false;
  const std::string log = read_file(svc.log_path);
  bool ok = true;
  const bool log_ok = has(log, "wemm vision tower: state=unavailable available=no") &&
                      has(log, "wemm audio tower: state=unavailable available=no") &&
                      has(log, "wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96");
  check(log_ok, "text-only GGUF control logs ANE trunk and both vision/audio towers unavailable");
  ok = ok && log_ok;
  const HttpResult props = http_request(svc.port, "GET", "/props", "");
  const Json p = Json::parse(props.body);
  const auto &mods = p.at("modalities").as_array();
  const std::string single_aggregate = ghostane::compute_weight_source_sha256({{basename_of(pair.text_path), pair.text_sha}});
  const Json &files = p.at("weight_source_files");
  const Json &vs = p.at("vision_source");
  const Json &towers = p.at("modality_towers");
  bool props_ok = props.status == 200 && mods.size() == 1 && mods[0].as_string() == "text" &&
                  jstr(towers.at("vision"), "state") == "unavailable" && !towers.at("vision").at("available").as_bool() &&
                  jstr(towers.at("audio"), "state") == "unavailable" && !towers.at("audio").at("available").as_bool() &&
                  jfield(vs, "available") != nullptr && !vs.at("available").as_bool() &&
                  jstr(vs, "state") == "unavailable" && jstr(vs, "format") == "none" &&
                  files.as_object().size() == 1 && jstr(p, "weight_source_sha256") == single_aggregate;
  check(props_ok, "text-only GGUF /props declares modalities=[text], vision_source unavailable/none, single-file weight fingerprint unchanged from T26");
  ok = ok && props_ok;
  bool sigs_ok = true;
  for (const std::string key : {"64", "128", "256", "512", "1024"}) {
    if (jstr(p.at("index_signatures"), key.c_str()) !=
        ghostane::sha256_bytes(expected_preimage(single_aggregate, std::atoi(key.c_str()), pair.text_dtype))) sigs_ok = false;
  }
  check(sigs_ok, "text-only GGUF control keeps the T26 single-text-pack IndexSignatures (no phantom mmproj fingerprint)");
  ok = ok && sigs_ok;
  const std::string square = images_dir + "/square_gradient_96x96.png";
  Json image_input = Json::object(); image_input.set("image", Json(square));
  Json image_request = Json::object(); image_request.set("input", std::move(image_input));
  const HttpResult image = http_request(svc.port, "POST", "/v1/embeddings", image_request.dump(-1));
  const HttpResult video = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":{\"video\":\"/definitely/missing/t44a.mp4\"}}");
  const HttpResult audio = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":{\"audio\":\"/definitely/missing/t44a.wav\"}}");
  const bool media_ok = image.status == 501 && has(image.body, "image input is not available") &&
                        video.status == 501 && has(video.body, "video input is not available") &&
                        audio.status == 501 && has(audio.body, "audio input is not available");
  check(media_ok, "text-only GGUF without --mmproj rejects image/video/audio with explicit HTTP 501 (no claimed capability)");
  ok = ok && media_ok;
  bool parsed = false;
  const HttpResult text = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":\"hello\"}");
  std::vector<double> vec = text.status == 200 ? embedding_values(text.body, &parsed) : std::vector<double>{};
  double max_diff = -1.0;
  if (parsed && vec.size() == with_mmproj_text.size() && !with_mmproj_text.empty()) {
    max_diff = 0.0;
    for (std::size_t i = 0; i < vec.size(); ++i) max_diff = std::max(max_diff, std::fabs(vec[i] - with_mmproj_text[i]));
  }
  const bool text_ok = text.status == 200 && parsed && vec.size() == 1024 && max_diff == 0.0;
  check(text_ok, "text-only GGUF control text embedding is bit-identical to the same text pack served with --mmproj (max_abs_diff=" +
                     std::to_string(max_diff) + ")");
  ok = ok && text_ok;
  stop_service(svc);
  const bool exited = WIFEXITED(svc.exit_status) && WEXITSTATUS(svc.exit_status) == 0;
  check(exited, "text-only GGUF control shuts down cleanly on SIGTERM (exit 0)");
  return ok && exited;
}

// -------------------------- Part C: derived CLI rejections ---------------
struct FileState {
  std::uint64_t inode = 0; long long mtime_ns = 0; std::uint64_t bytes = 0; std::string sha256;
  bool operator==(const FileState &o) const { return inode == o.inode && mtime_ns == o.mtime_ns && bytes == o.bytes && sha256 == o.sha256; }
};
FileState stat_file(const std::string &path) {
  FileState state; struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return state;
  state.inode = static_cast<std::uint64_t>(st.st_ino);
  state.mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
  state.bytes = static_cast<std::uint64_t>(st.st_size);
  state.sha256 = ghostane::sha256_file(path); return state;
}

std::uint32_t rd32(const std::vector<std::uint8_t> &b, std::size_t p) {
  return static_cast<std::uint32_t>(b[p]) | (static_cast<std::uint32_t>(b[p + 1]) << 8) |
         (static_cast<std::uint32_t>(b[p + 2]) << 16) | (static_cast<std::uint32_t>(b[p + 3]) << 24);
}
std::uint64_t rd64(const std::vector<std::uint8_t> &b, std::size_t p) {
  std::uint64_t v = 0; for (int i = 7; i >= 0; --i) v = (v << 8) | b[p + i]; return v;
}
void wr32(std::vector<std::uint8_t> &b, std::size_t p, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) b[p + i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu);
}
void wr64(std::vector<std::uint8_t> &b, std::size_t p, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) b[p + i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu);
}

struct Layout {
  std::vector<std::uint8_t> header;
  std::uint64_t tensor_count = 0, kv_count = 0, file_size = 0;
  std::size_t metadata_end = 0, info_end = 0, data_start = 0;
  std::uint64_t max_tensor_end = 0;
  std::map<std::string, std::size_t> type_offsets;
  std::map<std::string, std::vector<std::size_t>> dim_offsets;
};

bool read_layout(const std::string &path, Layout *out, std::string *error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) { if (error) *error = "cannot open " + path; return false; }
  in.seekg(0, std::ios::end); const std::size_t file_size = static_cast<std::size_t>(in.tellg()); in.seekg(0);
  out->file_size = file_size;
  const std::size_t head_bytes = std::min<std::size_t>(file_size, 1 << 20);
  std::vector<std::uint8_t> b(head_bytes);
  if (!in.read(reinterpret_cast<char *>(b.data()), static_cast<std::streamsize>(head_bytes))) { if (error) *error = "read failed"; return false; }
  if (b.size() < 24 || std::memcmp(b.data(), "GGUF", 4) != 0) { if (error) *error = "not GGUF"; return false; }
  out->tensor_count = rd64(b, 8); out->kv_count = rd64(b, 16);
  std::size_t pos = 24;
  auto skip_string = [&](std::size_t p, std::string *name, std::size_t *next) {
    const std::uint64_t len = rd64(b, p);
    if (name) name->assign(reinterpret_cast<const char *>(b.data()) + p + 8, static_cast<std::size_t>(len));
    *next = p + 8 + static_cast<std::size_t>(len);
  };
  for (std::uint64_t i = 0; i < out->kv_count; ++i) {
    std::size_t next = 0; skip_string(pos, nullptr, &next); pos = next;
    const std::uint32_t type = rd32(b, pos); pos += 4;
    if (type == 0 || type == 1 || type == 7) pos += 1;
    else if (type == 2 || type == 3) pos += 2;
    else if (type == 4 || type == 5 || type == 6) pos += 4;
    else if (type == 10 || type == 11 || type == 12) pos += 8;
    else if (type == 8) { skip_string(pos, nullptr, &next); pos = next; }
    else if (type == 9) {
      const std::uint32_t et = rd32(b, pos); const std::uint64_t count = rd64(b, pos + 4); pos += 12;
      if (et == 8) { for (std::uint64_t j = 0; j < count; ++j) { skip_string(pos, nullptr, &next); pos = next; } }
      else {
        std::size_t sz = 0;
        if (et == 0 || et == 1 || et == 7) sz = 1; else if (et == 2 || et == 3) sz = 2;
        else if (et == 4 || et == 5 || et == 6) sz = 4; else if (et == 10 || et == 11 || et == 12) sz = 8;
        else { if (error) *error = "unsupported array type"; return false; }
        pos += static_cast<std::size_t>(count) * sz;
      }
    } else { if (error) *error = "unsupported metadata type"; return false; }
  }
  out->metadata_end = pos;
  for (std::uint64_t i = 0; i < out->tensor_count; ++i) {
    std::string name; std::size_t next = 0; skip_string(pos, &name, &next); pos = next;
    const std::uint32_t ndims = rd32(b, pos); pos += 4;
    std::uint64_t elements = 1; std::vector<std::size_t> dims;
    for (std::uint32_t d = 0; d < ndims; ++d) { dims.push_back(pos); const std::uint64_t dim = rd64(b, pos); pos += 8; elements *= dim; }
    out->dim_offsets[name] = dims;
    out->type_offsets[name] = pos;
    const std::uint32_t type = rd32(b, pos); pos += 4;
    const std::uint64_t offset = rd64(b, pos); pos += 8;
    std::uint64_t byte_size = 0;
    if (type == 0) byte_size = elements * 4; else if (type == 1 || type == 30) byte_size = elements * 2;
    else if (type == 8) byte_size = elements / 32 * 34;
    else if (type == 10) byte_size = elements / 256 * 84; else if (type == 11) byte_size = elements / 256 * 110;
    else if (type == 12) byte_size = elements / 256 * 144; else if (type == 13) byte_size = elements / 256 * 176;
    else if (type == 14) byte_size = elements / 256 * 210;
    out->max_tensor_end = std::max(out->max_tensor_end, offset + byte_size);
  }
  out->info_end = pos;
  out->data_start = (pos + 31) / 32 * 32;
  if (out->data_start > b.size()) { if (error) *error = "header larger than probe buffer"; return false; }
  out->header.assign(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(out->data_start));
  return true;
}

bool write_mutated_sparse(const std::string &dest, const Layout &layout,
                          const std::function<void(std::vector<std::uint8_t> &)> &mutate) {
  std::vector<std::uint8_t> header = layout.header; mutate(header);
  const int fd = ::open(dest.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  bool ok = true; std::size_t off = 0;
  while (off < header.size()) {
    const ssize_t n = ::write(fd, header.data() + off, header.size() - off);
    if (n <= 0) { ok = false; break; }
    off += static_cast<std::size_t>(n);
  }
  if (ok) ok = ::ftruncate(fd, static_cast<off_t>(layout.file_size)) == 0;
  ::close(fd); return ok;
}

std::size_t meta_value_offset(const std::vector<std::uint8_t> &h, const std::string &key) {
  const std::vector<std::uint8_t> needle(key.begin(), key.end());
  const auto it = std::search(h.begin(), h.end(), needle.begin(), needle.end());
  if (it == h.end()) return 0;
  return static_cast<std::size_t>(it - h.begin()) + key.size() + 4;  // skip u32 value type
}

bool write_extra_tensor_sparse(const std::string &dest, const Layout &layout, const std::string &name,
                               const std::vector<std::uint64_t> &dims, std::uint32_t type, std::uint64_t byte_size) {
  std::vector<std::uint8_t> prefix(layout.header.begin(), layout.header.begin() + static_cast<std::ptrdiff_t>(layout.info_end));
  wr64(prefix, 8, layout.tensor_count + 1);
  auto append_u32 = [](std::vector<std::uint8_t> &v, std::uint32_t x) { for (int i = 0; i < 4; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xffu)); };
  auto append_u64 = [](std::vector<std::uint8_t> &v, std::uint64_t x) { for (int i = 0; i < 8; ++i) v.push_back(static_cast<std::uint8_t>((x >> (8 * i)) & 0xffu)); };
  append_u64(prefix, name.size()); prefix.insert(prefix.end(), name.begin(), name.end());
  append_u32(prefix, static_cast<std::uint32_t>(dims.size()));
  for (std::uint64_t d : dims) append_u64(prefix, d);
  append_u32(prefix, type);
  const std::uint64_t extra_offset = (layout.max_tensor_end + 31) / 32 * 32;
  append_u64(prefix, extra_offset);
  while (prefix.size() % 32 != 0) prefix.push_back(0);
  const std::size_t data_start = prefix.size();
  const std::size_t new_size = data_start + static_cast<std::size_t>(extra_offset) + static_cast<std::size_t>(byte_size);
  const int fd = ::open(dest.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  bool ok = true; std::size_t off = 0;
  while (off < prefix.size()) {
    const ssize_t n = ::write(fd, prefix.data() + off, prefix.size() - off);
    if (n <= 0) { ok = false; break; }
    off += static_cast<std::size_t>(n);
  }
  if (ok) ok = ::ftruncate(fd, static_cast<off_t>(new_size)) == 0;
  ::close(fd); return ok;
}

bool verify_rejections(const std::string &exe, const RefDoc &doc, const RefPair &pair, const std::string &work_dir,
                       const std::string &home, const std::string &tmpdir) {
  std::printf("\n[mismatch/derived rejection diagnostics: exit before ANE preparation]\n");
  const std::string scratch = work_dir + "/rejects";
  const std::string derived = scratch + "/derived";
  const std::string cache = scratch + "/cache";
  fs::create_directories(derived);
  bool ok = true;
  auto run_reject = [&](const std::vector<std::string> &args, int expect_exit, const std::vector<std::string> &needles,
                        const std::string &label) {
    const CliCapture c = run_cli(exe, args, work_dir, home, tmpdir, 180000);
    bool pass = !c.timed_out && WIFEXITED(c.status) && WEXITSTATUS(c.status) == expect_exit;
    for (const std::string &n : needles) pass = pass && has(c.output, n);
    check(pass, label + " -> exit " + std::to_string(WIFEXITED(c.status) ? WEXITSTATUS(c.status) : -1) +
                    (pass ? "" : " output=" + c.output.substr(0, 500)));
    ok = ok && pass;
  };
  run_reject({"--pack-only", "-m", pair.mmproj_path, "--cache-dir", cache}, 1,
             {"vision mmproj GGUF", "not a language text pack", "qwen35"}, "mmproj passed as -m (no text pack) rejected exit 1");
  run_reject({"--mmproj", pair.mmproj_path}, 2, {"--mmproj", "requires", "-m"}, "--mmproj without -m rejected as usage exit 2");
  run_reject({"--pack-only", "-m", pair.text_path, "--mmproj", pair.mmproj_path, "--mmproj", pair.mmproj_path}, 2,
             {"--mmproj", "cannot be given more than once"}, "duplicate --mmproj option rejected as usage exit 2");
  const std::string missing_mp = scratch + "/missing-mmproj.gguf";
  run_reject({"--pack-only", "-m", pair.text_path, "--mmproj", missing_mp, "--cache-dir", cache}, 1,
             {"WeMM GGUF vision mmproj", "missing-mmproj.gguf", "cannot open"}, "missing mmproj file rejected exit 1 naming path");
  run_reject({"--pack-only", "-m", pair.text_path, "--mmproj", pair.text_path, "--cache-dir", cache}, 1,
             {"general.architecture", "qwen35", "expected 'clip'"}, "qwen35 text pack passed as --mmproj rejected exit 1 naming architecture");
  std::error_code ec;
  if (!doc.model_dir.empty() && fs::is_directory(doc.model_dir, ec)) {
    run_reject({"-m", doc.model_dir, "--mmproj", pair.mmproj_path}, 1,
               {"--mmproj", "only supported for EmbeddingGemma 2 models and WeMM GGUF text packs"},
               "--mmproj with a WeMM safetensors model directory rejected exit 1 before bind/ANE");
  }
  const std::string not_gguf = scratch + "/not-gguf.gguf";
  check(write_file(not_gguf, "this is not a GGUF file\n"), "non-GGUF text file written");
  run_reject({"--pack-only", "-m", pair.text_path, "--mmproj", not_gguf, "--cache-dir", cache}, 1,
             {"not a GGUF", "bad magic"}, "non-GGUF file as --mmproj rejected exit 1");
  const std::string truncated = scratch + "/truncated.gguf";
  check(write_file(truncated, std::string("GGUF\x03\x00\x00", 7)), "truncated mmproj header written");
  run_reject({"--pack-only", "-m", pair.text_path, "--mmproj", truncated, "--cache-dir", cache}, 1,
             {"unexpected end of file", "GGUF"}, "truncated mmproj rejected exit 1");

  Layout layout; std::string error;
  const bool layout_ok = read_layout(pair.mmproj_path, &layout, &error);
  check(layout_ok && layout.tensor_count == 154 && layout.data_start > 1000,
        "official clip mmproj header layout readable for sparse derived rejections: " + error);
  if (!layout_ok) return false;
  auto reject_sparse = [&](const std::string &name, const std::function<void(std::vector<std::uint8_t> &)> &mutate,
                           const std::vector<std::string> &needles, const std::string &label) {
    const std::string path = derived + "/" + name + ".gguf";
    const bool written = write_mutated_sparse(path, layout, mutate);
    check(written, label + ": sparse derived mmproj written");
    if (written) run_reject({"--pack-only", "-m", pair.text_path, "--mmproj", path, "--cache-dir", cache}, 1, needles, label);
  };
  reject_sparse("bad-magic", [](std::vector<std::uint8_t> &h) { h[0] = 'X'; }, {"not a GGUF", "bad magic"},
                "derived bad GGUF magic rejected exit 1");
  reject_sparse("wrong-architecture", [](std::vector<std::uint8_t> &h) {
    const std::size_t off = meta_value_offset(h, "general.architecture");
    if (off != 0) std::memcpy(h.data() + off + 8, "mpll", 4);
  }, {"general.architecture", "mpll", "expected 'clip'"}, "derived wrong general.architecture rejected exit 1 naming value");
  reject_sparse("wrong-general-type", [](std::vector<std::uint8_t> &h) {
    const std::size_t off = meta_value_offset(h, "general.type");
    if (off != 0) std::memcpy(h.data() + off + 8, "mdproj", 6);
  }, {"general.type", "mdproj", "expected 'mmproj'"}, "derived general.type != mmproj rejected exit 1");
  reject_sparse("wrong-projector", [](std::vector<std::uint8_t> &h) {
    const std::size_t off = meta_value_offset(h, "clip.projector_type");
    if (off != 0) std::memcpy(h.data() + off + 8, "qwen2vl_merger", 14);
  }, {"projector_type", "qwen2vl_merger", "expected 'qwen3vl_merger'"}, "derived qwen2vl_merger projector rejected exit 1");
  reject_sparse("wrong-block-count", [](std::vector<std::uint8_t> &h) {
    const std::size_t off = meta_value_offset(h, "clip.vision.block_count");
    if (off != 0) wr32(h, off, 24);
  }, {"clip.vision.block_count=24", "expected 12"}, "derived vision block_count=24 rejected exit 1");
  reject_sparse("missing-tensor", [](std::vector<std::uint8_t> &h) { wr64(h, 8, 153); },
                {"is missing tensor", "v.position_embd.weight"}, "derived mmproj with tensor_count=153 (missing canonical tensor) rejected exit 1");
  reject_sparse("duplicate-tensor", [](std::vector<std::uint8_t> &h) {
    const std::string from = "v.blk.0.ln1.bias", to = "v.blk.0.ln2.bias";
    const auto it = std::search(h.begin(), h.end(), from.begin(), from.end());
    if (it != h.end()) std::memcpy(&*it, to.data(), to.size());
  }, {"duplicate GGUF tensor name", "v.blk.0.ln2.bias"}, "derived duplicate vision tensor name rejected exit 1");
  reject_sparse("unsupported-type", [&](std::vector<std::uint8_t> &h) {
    const auto it = layout.type_offsets.find("v.post_ln.weight");
    if (it != layout.type_offsets.end()) wr32(h, it->second, 2);  // Q4_0 unsupported
  }, {"v.post_ln.weight", "unsupported ggml type", "Q4_0"}, "derived unsupported GGML type on vision tensor rejected exit 1");
  reject_sparse("wrong-shape", [&](std::vector<std::uint8_t> &h) {
    const auto it = layout.dim_offsets.find("v.blk.0.attn_qkv.weight");
    if (it != layout.dim_offsets.end() && !it->second.empty()) wr64(h, it->second[0], 512);
  }, {"v.blk.0.attn_qkv.weight", "has shape [512, 2304], expected [768, 2304]"},
      "derived wrong vision tensor shape rejected exit 1 naming tensor and shapes");
  reject_sparse("quantized-aux", [&](std::vector<std::uint8_t> &h) {
    const auto it = layout.type_offsets.find("v.blk.0.ln1.weight");
    if (it != layout.type_offsets.end()) wr32(h, it->second, 8);  // Q8_0 on a 1-D norm
  }, {"v.blk.0.ln1.weight"}, "derived quantized 1-D norm tensor rejected exit 1 naming tensor");
  {
    const std::string path = derived + "/extra-audio-tensor.gguf";
    const bool written = write_extra_tensor_sparse(path, layout, "a.audio_proj.weight", {768, 1024}, 1, 768ull * 1024 * 2);
    check(written, "extra audio tensor derived mmproj written sparsely");
    if (written) run_reject({"--pack-only", "-m", pair.text_path, "--mmproj", path, "--cache-dir", cache}, 1,
                            {"a.audio_proj.weight", "unsupported or extra tensor"},
                            "derived extra audio vision-mmproj tensor rejected exit 1 (audio not silently accepted)");
  }
  return ok;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <ghost-ane-embed> <t44a-reference-dir> <images-dir> [cache-dir]\n", argv[0]);
    return 2;
  }
  const std::string exe = argv[1], ref_dir = argv[2], images_dir = argv[3];
  const std::string cache_arg = argc > 4 ? argv[4] : "";
  std::error_code ec;
  if (!fs::is_regular_file(exe, ec) || !fs::is_regular_file(ref_dir + "/manifest.json", ec)) {
    std::printf("SKIP: executable or T44a reference manifest not present\n");
    return 77;
  }
  RefDoc doc; std::string error;
  if (!load_ref_doc(ref_dir, &doc, &error)) {
    std::fprintf(stderr, "cannot load T44a reference manifest: %s\n", error.c_str());
    return 1;
  }
  for (const RefPair &pair : doc.pairs) {
    if (!fs::is_regular_file(pair.text_path, ec) || !fs::is_regular_file(pair.mmproj_path, ec)) {
      std::printf("SKIP: external read-only input missing (%s / %s)\n", pair.text_path.c_str(), pair.mmproj_path.c_str());
      return 77;
    }
  }
  const std::string work_dir = make_temp_dir("ghostane-t44a-bb");
  const std::string home = work_dir + "/home";
  const std::string tmpdir = work_dir + "/tmp";
  fs::create_directories(home, ec); fs::create_directories(tmpdir, ec);
  const std::string cache_dir = !cache_arg.empty() ? cache_arg : work_dir + "/cache";
  fs::create_directories(cache_dir, ec);
  // Resolve video reference fixtures relative to the repo tools tree.
  const std::string tools_root = fs::path(ref_dir).parent_path().parent_path().parent_path().string();
  const std::string videos_dir = tools_root + "/wemm_video_reference/videos";
  const std::string t42_ref_dir = tools_root + "/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video";
  if (!doc.official_ref_dir.empty() && !fs::is_directory(doc.official_ref_dir, ec)) {
    const std::string fallback = tools_root + "/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision";
    if (fs::is_directory(fallback, ec)) doc.official_ref_dir = fallback;
  }

  // Pre/post read-only source state for every unique external input.
  std::map<std::string, FileState> before;
  for (const RefPair &pair : doc.pairs) {
    before.emplace(pair.text_path, stat_file(pair.text_path));
    before.emplace(pair.mmproj_path, stat_file(pair.mmproj_path));
  }
  bool manifest_sha_ok = true;
  for (const RefPair &pair : doc.pairs) {
    if (before[pair.text_path].sha256 != pair.text_sha) manifest_sha_ok = false;
    if (before[pair.mmproj_path].sha256 != pair.mmproj_sha) manifest_sha_ok = false;
  }
  check(manifest_sha_ok, "all configured read-only text pack and mmproj files match manifest SHA-256 before tests");

  bool ok = run_offline(doc, ref_dir, images_dir);
  if (const char *offline_only = std::getenv("GHOSTANE_T44A_OFFLINE_ONLY");
      offline_only != nullptr && std::string(offline_only) == "1") {
    std::printf("\n%d checks, %d failures (offline tower segment only; no engine/ANE started)\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
  }
  std::vector<double> first_text;
  for (std::size_t i = 0; i < doc.pairs.size(); ++i) {
    const PairResult result = run_pair_service(exe, doc, doc.pairs[i], ref_dir, images_dir, videos_dir, t42_ref_dir,
                                               cache_dir, work_dir, tmpdir, i == 0);
    ok = ok && result.ok;
    if (i == 0) first_text = result.text_embedding;
  }
  ok = run_text_only_control(exe, doc, images_dir, cache_dir, work_dir, tmpdir, first_text) && ok;
  ok = verify_rejections(exe, doc, doc.pairs.front(), work_dir, home, tmpdir) && ok;

  bool unchanged = true;
  for (const auto &entry : before) {
    if (!(stat_file(entry.first) == entry.second)) unchanged = false;
  }
  check(unchanged, "all read-only GGUF inputs retain inode/mtime_ns/size/SHA-256 after service, data-URI, video and rejection runs");
  ok = ok && unchanged;
  if (!ok) std::printf("work dir retained for diagnostics: %s\n", work_dir.c_str());
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
