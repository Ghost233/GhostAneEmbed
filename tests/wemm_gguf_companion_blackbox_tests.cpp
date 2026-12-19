// T54b black-box acceptance: WeMM-Embedding-Omni-0.9B GGUF dual companion
// mounting (clip vision mmproj via -mm/--mmproj + wemm_audio audio.gguf via
// --audio-mmproj on one GGUF language text pack). Spawns the real
// ghost-ane-embed process and drives only its public CLI/HTTP surface:
// CLI rejections, dual-mount capabilities/provenance/fingerprints, official
// image/audio/interleaved/video-switch references for BF16 and Q6_K text
// packs, MRL, missing-tower honesty (text-only/vision-only/audio-only 501),
// request rejections and recovery, clean SIGTERM, and read-only source audit.
// Skips (exit 77) when external read-only inputs are absent. No Python is
// imported or executed by this test or by the engine.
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "gguf.h"
#include "json_dom.h"
#include "wemm_gguf_source.h"
#include "wemm_npz.h"
#include "wemm_weights.h"

namespace fs = std::filesystem;
using ghostane::Json;

namespace {
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}
std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
bool write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << content;
  return static_cast<bool>(out);
}
std::string make_temp_dir(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *dir = ::mkdtemp(buffer.data());
  if (dir == nullptr) { std::perror("mkdtemp"); std::exit(2); }
  return std::string(dir);
}
void remove_tree(const std::string &path) { std::error_code ec; fs::remove_all(path, ec); }
std::string basename_of(const std::string &path) {
  const std::size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}
std::string base64_encode(const std::string &bytes) {
  static const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out; std::size_t i = 0;
  while (i + 2 < bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) |
                       (static_cast<unsigned char>(bytes[i + 1]) << 8) |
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
double l2_norm(const std::vector<double> &v) {
  double s = 0; for (double x : v) s += x * x; return std::sqrt(s);
}
std::vector<double> float_vector(const std::vector<float> &v) {
  return std::vector<double>(v.begin(), v.end());
}
std::uint16_t reserve_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) { std::perror("bind"); std::exit(2); }
  socklen_t length = sizeof(addr); ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &length);
  const std::uint16_t port = ntohs(addr.sin_port); ::close(fd); return port;
}
struct HttpResult { bool connected = false; int status = 0; std::string body; };
HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body, int timeout_seconds = 300) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{timeout_seconds, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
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
    for (;;) { const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0); if (n <= 0) break; raw.append(buffer, static_cast<std::size_t>(n)); }
    const std::size_t header_end = raw.find("\r\n\r\n");
    if (header_end != std::string::npos) {
      const std::string header = raw.substr(0, header_end); const std::size_t space = header.find(' ');
      if (header.rfind("HTTP/1.", 0) == 0 && space != std::string::npos) result.status = std::atoi(header.c_str() + space + 1);
      result.body = raw.substr(header_end + 4);
    }
  }
  ::close(fd);
  return result;
}
struct Service {
  pid_t pid = -1; std::uint16_t port = 0; std::string log_path; std::string stdout_path;
  bool exited = false; int exit_status = -1; std::vector<std::string> command;
};
Service spawn_service(const std::string &exe, const std::vector<std::string> &extra_args,
                      const std::string &cache_dir, const std::string &work_dir, const std::string &tag) {
  Service s; s.port = reserve_free_port();
  const std::string home = work_dir + "/home-" + tag; remove_tree(home); fs::create_directories(home);
  s.log_path = work_dir + "/service-" + tag + ".log";
  s.stdout_path = work_dir + "/service-" + tag + ".stdout";
  s.command = {exe}; s.command.insert(s.command.end(), extra_args.begin(), extra_args.end());
  s.command.insert(s.command.end(), {"--host", "127.0.0.1", "--port", std::to_string(s.port),
                                     "--cache-dir", cache_dir});
  const pid_t pid = ::fork();
  if (pid < 0) { std::perror("fork"); std::exit(2); }
  if (pid == 0) {
    ::unsetenv("GHOSTANE_ANE_LIBRARY_PATH"); ::setenv("HOME", home.c_str(), 1);
    ::setenv("CFFIXED_USER_HOME", home.c_str(), 1); ::setenv("TMPDIR", home.c_str(), 1);
    const int out_fd = ::open(s.stdout_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    const int err_fd = ::open(s.log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (out_fd < 0 || err_fd < 0) ::_exit(126);
    ::dup2(out_fd, STDOUT_FILENO); ::dup2(err_fd, STDERR_FILENO); ::close(out_fd); ::close(err_fd);
    std::vector<char *> argv; for (std::string &a : s.command) argv.push_back(a.data()); argv.push_back(nullptr);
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
bool wait_ready(Service &svc, int max_seconds, bool *saw_loading, bool *saw_loading_reject) {
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    int status = 0; const pid_t r = ::waitpid(svc.pid, &status, WNOHANG);
    if (r == svc.pid) { svc.exited = true; svc.exit_status = status; return false; }
    const HttpResult health = http_request(svc.port, "GET", "/health", "", 5);
    if (health.status == 503) {
      if (saw_loading) *saw_loading = true;
      if (saw_loading_reject && !*saw_loading_reject) {
        const HttpResult pending = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":\"hello\"}", 5);
        *saw_loading_reject = pending.status == 503 && contains(pending.body, "loading");
      }
    }
    if (health.status == 200) return true;
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(max_seconds)) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}
struct CliResult { int exit_code = -1; bool timed_out = false; std::string output; };
CliResult run_cli(const std::string &exe, const std::vector<std::string> &args, const std::string &work_dir,
                  const std::string &tag, int timeout_seconds) {
  CliResult result;
  const std::string log_path = work_dir + "/cli-" + tag + ".log";
  const std::string home = work_dir + "/cli-home-" + tag; remove_tree(home); fs::create_directories(home);
  const pid_t pid = ::fork();
  if (pid < 0) return result;
  if (pid == 0) {
    ::unsetenv("GHOSTANE_ANE_LIBRARY_PATH"); ::setenv("HOME", home.c_str(), 1);
    ::setenv("CFFIXED_USER_HOME", home.c_str(), 1); ::setenv("TMPDIR", home.c_str(), 1);
    const int fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) ::_exit(126);
    ::dup2(fd, STDOUT_FILENO); ::dup2(fd, STDERR_FILENO); ::close(fd);
    std::vector<std::string> full = {exe}; full.insert(full.end(), args.begin(), args.end());
    std::vector<char *> argv; for (std::string &a : full) argv.push_back(a.data()); argv.push_back(nullptr);
    ::execv(exe.c_str(), argv.data()); ::_exit(127);
  }
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    int status = 0; const pid_t r = ::waitpid(pid, &status, WNOHANG);
    if (r == pid) { result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status); break; }
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(timeout_seconds)) {
      result.timed_out = true; ::kill(pid, SIGKILL); ::waitpid(pid, &status, 0); break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  result.output = read_file(log_path);
  return result;
}
std::string tools_dir, images_dir, audio_dir, videos_dir, work_dir, cache_dir, exe_path;
std::map<std::string, std::string> dual_bf16_bodies;
Json resolve_media(const Json &value, bool data_uri) {
  if (value.is_object()) {
    Json out = Json::object();
    for (const auto &entry : value.as_object()) {
      if ((entry.first == "image" || entry.first == "audio" || entry.first == "video") && entry.second.is_string()) {
        const std::string name = entry.second.as_string();
        if (name.rfind("data:", 0) == 0 || name.rfind("http://", 0) == 0 || name.rfind("https://", 0) == 0 ||
            name.rfind("file:", 0) == 0) {
          out.set(entry.first, entry.second);
        } else {
          const std::string dir = entry.first == "image" ? images_dir : (entry.first == "audio" ? audio_dir : videos_dir);
          const std::string path = dir + "/" + name;
          if (!data_uri) {
            out.set(entry.first, Json(path));
          } else {
            std::string mime = "application/octet-stream";
            if (entry.first == "image") {
              if (name.size() > 4 && name.compare(name.size() - 4, 4, ".png") == 0) mime = "image/png";
              else if (name.size() > 4 && name.compare(name.size() - 4, 4, ".jpg") == 0) mime = "image/jpeg";
              else if (name.size() > 5 && name.compare(name.size() - 5, 5, ".webp") == 0) mime = "image/webp";
              else mime = "image/png";
            } else if (entry.first == "audio") {
              mime = "audio/wav";
            } else {
              mime = (name.size() >= 4 && name.compare(name.size() - 4, 4, ".mov") == 0) ? "video/quicktime" : "video/mp4";
            }
            out.set(entry.first, Json("data:" + mime + ";base64," + base64_encode(read_file(path))));
          }
        }
      } else {
        out.set(entry.first, resolve_media(entry.second, data_uri));
      }
    }
    return out;
  }
  if (value.is_array()) {
    Json out = Json::array();
    for (const Json &item : value.as_array()) out.push(resolve_media(item, data_uri));
    return out;
  }
  return value;
}
std::string request_body(const Json &input, bool data_uri, int dimensions = 0) {
  Json root = Json::object();
  root.set("input", resolve_media(input, data_uri));
  if (dimensions > 0) root.set("dimensions", Json(dimensions));
  return root.dump(-1);
}
bool parse_embedding(const std::string &body, std::vector<double> *values, int *tokens) {
  try {
    const Json r = Json::parse(body);
    values->clear();
    for (const Json &x : r.at("data").as_array().at(0).at("embedding").as_array()) {
      if (!x.is_number()) return false;
      values->push_back(x.as_number());
    }
    if (tokens != nullptr) *tokens = static_cast<int>(r.at("usage").at("prompt_tokens").as_int());
    for (double v : *values) if (!std::isfinite(v)) return false;
    return values->size() == 1024;
  } catch (const std::exception &) {
    return false;
  }
}
bool same_vector_isolated_signature(const std::string &a_body, const std::string &b_body) {
  try {
    const Json a = Json::parse(a_body);
    const Json b = Json::parse(b_body);
    return a.at("data").dump(-1) == b.at("data").dump(-1) &&
           a.at("usage").dump(-1) == b.at("usage").dump(-1) &&
           a.at("dimensions").as_int() == b.at("dimensions").as_int() &&
           a.at("index_signature").as_string() != b.at("index_signature").as_string();
  } catch (const std::exception &) {
    return false;
  }
}
std::string aggregate_weight_source(const std::map<std::string, std::string> &files) {
  std::string preimage = "GhostAneEmbed|weight-source-v1";
  for (const auto &entry : files) preimage += "|" + entry.first + "=" + entry.second;
  return ghostane::sha256_bytes(preimage);
}
std::string expected_index_signature(const std::string &aggregate_sha, int dim, const std::string &source_dtype) {
  return "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=" + std::to_string(dim) +
         "|normalization=bf16_prefix|weight_source_sha256=" + aggregate_sha +
         "|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=" + source_dtype;
}
const Json *find_case(const Json &manifest, const std::string &id) {
  for (const Json &c : manifest.at("cases").as_array()) {
    if (c.at("id").as_string() == id) return &c;
  }
  return nullptr;
}
struct RefSet {
  Json vision, audio, interleave, video_audio;
};
RefSet refs;
// Each reference manifest lives in its own checked-in tools/<name>/references/<model-id>/ directory.
std::map<std::string, std::vector<double>> load_reference_vectors(const std::string &dir, const Json &manifest) {
  std::map<std::string, std::vector<double>> out;
  for (const Json &c : manifest.at("cases").as_array()) {
    const auto npz = ghostane::read_npz(dir + "/" + c.at("vector_file").as_string());
    out[c.at("id").as_string()] = float_vector(npz.at("final").values);
  }
  return out;
}
struct ReferenceStore {
  std::string vision_dir, audio_dir, interleave_dir, video_audio_dir;
  std::map<std::string, std::vector<double>> vision_final, audio_final, interleave_final;
  std::map<std::string, std::vector<double>> video_joint, video_visual;
};
bool load_references(ReferenceStore *store) {
  store->vision_dir = tools_dir + "/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision";
  store->audio_dir = tools_dir + "/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio";
  store->interleave_dir = tools_dir + "/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave";
  store->video_audio_dir = tools_dir + "/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio";
  try {
    refs.vision = Json::parse(read_file(store->vision_dir + "/manifest.json"));
    refs.audio = Json::parse(read_file(store->audio_dir + "/manifest.json"));
    refs.interleave = Json::parse(read_file(store->interleave_dir + "/manifest.json"));
    refs.video_audio = Json::parse(read_file(store->video_audio_dir + "/manifest.json"));
  } catch (const std::exception &e) { std::printf("FAIL loading reference manifests: %s\n", e.what()); return false; }
  store->vision_final = load_reference_vectors(store->vision_dir, refs.vision);
  store->audio_final = load_reference_vectors(store->audio_dir, refs.audio);
  store->interleave_final = load_reference_vectors(store->interleave_dir, refs.interleave);
  for (const Json &c : refs.video_audio.at("cases").as_array()) {
    const auto npz = ghostane::read_npz(store->video_audio_dir + "/" + c.at("vector_file").as_string());
    store->video_joint[c.at("id").as_string()] = float_vector(npz.at("final").values);
    store->video_visual[c.at("id").as_string()] = float_vector(npz.at("visual_final").values);
  }
  return true;
}
Json resolve_interleave_template(const Json &c) {
  Json input = Json::array();
  std::size_t cursor = 0;
  for (const Json &part : c.at("http_input_template").as_array()) {
    Json out = Json::object();
    for (const auto &entry : part.as_object()) {
      if ((entry.first == "image" || entry.first == "audio") && entry.second.is_string() &&
          entry.second.as_string() == "__MEDIA__") {
        out.set(entry.first, c.at("media").as_array()[cursor++].at("file"));
      } else {
        out.set(entry.first, entry.second);
      }
    }
    input.push(out);
  }
  return input;
}
Json add_flag_false_to_input(const Json &input) {
  if (input.is_object()) {
    Json out = Json::object();
    for (const auto &entry : input.as_object()) out.set(entry.first, entry.second);
    out.set("use_audio_in_video", Json(false));
    return out;
  }
  if (input.is_array()) {
    Json out = Json::array();
    for (const Json &item : input.as_array()) out.push(add_flag_false_to_input(item));
    return out;
  }
  return input;
}
bool expect_vector(const std::string &label, const HttpResult &response, const std::vector<double> &reference,
                   long long expected_tokens, double gate, double *out_cosine) {
  std::vector<double> values;
  int tokens = -1;
  const bool decoded = response.status == 200 && parse_embedding(response.body, &values, &tokens);
  const double cos = decoded ? cosine(values, reference) : -2.0;
  const double norm = decoded ? l2_norm(values) : 0.0;
  if (out_cosine != nullptr) *out_cosine = cos;
  const bool pass = decoded && cos >= gate && std::fabs(norm - 1.0) <= 0.005 &&
                     (expected_tokens < 0 || tokens == expected_tokens);
  check(pass, label + ": HTTP " + std::to_string(response.status) + " dim=1024 finite=" +
                    (decoded ? "true" : "false") + " tokens=" + std::to_string(tokens) +
                    " norm=" + std::to_string(norm) + " cosine_vs_official=" + std::to_string(cos) +
                    " gate=" + std::to_string(gate));
  return pass;
}
// End of part 1
struct Ctx {
  std::string bf16_path, bf16_name, bf16_sha, bf16_dtype;
  std::string q6k_path, q6k_name, q6k_sha, q6k_dtype;
  std::string vision_path, vision_name, vision_sha;
  std::string audio_path, audio_name, audio_sha;
  std::string official_model_dir;
  ReferenceStore refs;
};
std::string gguf_source_dtype(const std::string &path) {
  ghostane::gguf::MappedModel model;
  std::string error;
  if (!ghostane::gguf::read_model(path, &model, &error)) return std::string();
  return ghostane::wemm_gguf_source_dtype(model);
}
bool is_quantized_source(const std::string &dtype) {
  return dtype.find("q2_") != std::string::npos || dtype.find("q3_") != std::string::npos ||
         dtype.find("q4_") != std::string::npos || dtype.find("q5_") != std::string::npos ||
         dtype.find("q6_") != std::string::npos || dtype.find("q8_") != std::string::npos;
}
std::string file_fingerprint(const std::string &path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return "missing:" + path;
  return path + "|size=" + std::to_string(static_cast<long long>(st.st_size)) + "|mode=" +
         std::to_string(static_cast<unsigned>(st.st_mode & 07777)) + "|mtime=" +
         std::to_string(static_cast<long long>(st.st_mtimespec.tv_sec)) + "." +
         std::to_string(st.st_mtimespec.tv_nsec) + "|ino=" + std::to_string(static_cast<unsigned long long>(st.st_ino)) +
         "|sha256=" + ghostane::sha256_file(path);
}
std::vector<std::string> string_array(const Json &value) {
  std::vector<std::string> out;
  if (value.is_array()) for (const Json &x : value.as_array()) if (x.is_string()) out.push_back(x.as_string());
  return out;
}
bool check_dual_capabilities(const std::string &label, const Service &svc, const Ctx &ctx,
                             const std::string &language_name, const std::string &language_sha,
                             const std::string &language_dtype) {
  const HttpResult props = http_request(svc.port, "GET", "/props", "");
  const HttpResult props2 = http_request(svc.port, "GET", "/props", "");
  const HttpResult models = http_request(svc.port, "GET", "/v1/models", "");
  bool all = true;
  auto add = [&](bool condition, const std::string &what) {
    check(condition, label + ": " + what);
    all = all && condition;
  };
  add(props.status == 200 && props.body == props2.body, "GET /props HTTP 200 and repeat deterministic");
  bool caps_ok = false, vision_ok = false, audio_ok = false, files_ok = false, sig_ok = false, models_ok = false, isolate_ok = false;
  try {
    const Json p = Json::parse(props.body);
    const Json m = Json::parse(models.body);
    const Json &item = m.at("data").as_array().at(0);
    const std::vector<std::string> mods = string_array(p.at("modalities"));
    const std::vector<std::string> mmods = string_array(item.at("modalities"));
    const std::vector<std::string> want = {"text", "image", "video", "audio"};
    const Json &towers = p.at("modality_towers");
    caps_ok = mods == want && mmods == want &&
              towers.at("text").at("available").as_bool() && towers.at("text").at("loaded").as_bool() &&
              towers.at("text").at("state").as_string() == "loaded" &&
              towers.at("vision").at("available").as_bool() && towers.at("vision").at("loaded").as_bool() &&
              towers.at("vision").at("state").as_string() == "loaded" &&
              towers.at("audio").at("available").as_bool() && towers.at("audio").at("loaded").as_bool() &&
              towers.at("audio").at("state").as_string() == "loaded" &&
              p.at("source_dtype").as_string() == language_dtype &&
              p.at("profile").as_string() == "ane-fp16+cpu-fp32" &&
              p.at("compute_units").as_string() == "privateANE+CPU" &&
              p.at("requested_quant").as_string() == "original";
    const Json &vs = p.at("vision_source");
    vision_ok = vs.at("available").as_bool() && vs.at("state").as_string() == "loaded" &&
                vs.at("format").as_string() == "gguf-mmproj" && vs.at("file").as_string() == ctx.vision_name &&
                vs.at("sha256").as_string() == ctx.vision_sha &&
                vs.at("source_dtype").as_string() == "f16+f32-mmproj" &&
                vs.at("architecture").as_string() == "clip" &&
                vs.at("projector_type").as_string() == "qwen3vl_merger" &&
                vs.at("profile").as_string() == "cpu-fp32" && vs.at("compute_units").as_string() == "cpu" &&
                vs.at("blocks").as_int() == 12 && vs.at("source_tensors").as_int() == 154 &&
                vs.at("weight_tensors").as_int() == 153 && vs.at("weight_bytes_fp32").as_int() == 402371584 &&
                vs.at("tensor_type_counts").at("F32").as_int() == 102 &&
                vs.at("tensor_type_counts").at("F16").as_int() == 52;
    const Json &ar = p.at("audio_resource");
    audio_ok = ar.at("available").as_bool() && ar.at("loaded").as_bool() &&
               ar.at("format").as_string() == "gguf" && ar.at("architecture").as_string() == "wemm_audio" &&
               ar.at("protocol").as_string() == "wemm_embedding_whisper30_qformer_v1" &&
               ar.at("source_dtype").as_string() == "f16-gguf" && ar.at("file").as_string() == ctx.audio_name &&
               ar.at("sha256").as_string() == ctx.audio_sha &&
               ar.at("source_config_sha256").as_string() ==
                   "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93" &&
               ar.at("weight_source").as_string() == "read-only-f16-gguf-decoded-to-cpu-fp32" &&
               ar.at("profile").as_string() == "cpu-fp32" && ar.at("compute_units").as_string() == "cpu" &&
               ar.at("whisper_layers").as_int() == 12 && ar.at("qformer_layers").as_int() == 2 &&
               ar.at("weight_tensors").as_int() == 244 && ar.at("weight_bytes_fp32").as_int() == 431389696 &&
               ar.at("resource_bytes").as_int() == 216005024 && ar.at("config_sha256").as_string().size() == 64 &&
               ctx.vision_sha != ctx.audio_sha && vs.at("sha256").as_string() != ar.at("sha256").as_string();
    const Json &wsf = p.at("weight_source_files");
    std::map<std::string, std::string> files;
    for (const auto &entry : wsf.as_object()) files[entry.first] = entry.second.as_string();
    files_ok = files.size() == 3 && files[language_name] == language_sha &&
               files[ctx.vision_name] == ctx.vision_sha && files[ctx.audio_name] == ctx.audio_sha;
    const std::string aggregate = aggregate_weight_source(files);
    files_ok = files_ok && p.at("weight_source_sha256").as_string() == aggregate;
    const Json &sigs = p.at("index_signatures");
    sig_ok = sigs.as_object().size() == 5;
    for (const int dim : {64, 128, 256, 512, 1024}) {
      const std::string expected = expected_index_signature(aggregate, dim, language_dtype);
      sig_ok = sig_ok && sigs.at(std::to_string(dim)).as_string() == ghostane::sha256_bytes(expected);
      if (dim == 1024) {
        sig_ok = sig_ok && p.at("index_signature").as_string() == ghostane::sha256_bytes(expected) &&
                 p.at("index_signature_preimage").as_string() == expected;
      }
    }
    const std::string agg_text = aggregate_weight_source({{language_name, language_sha}});
    const std::string agg_vision = aggregate_weight_source({{language_name, language_sha}, {ctx.vision_name, ctx.vision_sha}});
    const std::string agg_audio = aggregate_weight_source({{language_name, language_sha}, {ctx.audio_name, ctx.audio_sha}});
    isolate_ok = aggregate != agg_text && aggregate != agg_vision && aggregate != agg_audio &&
                 p.at("index_signature").as_string() != ghostane::sha256_bytes(expected_index_signature(agg_text, 1024, language_dtype)) &&
                 p.at("index_signature").as_string() != ghostane::sha256_bytes(expected_index_signature(agg_vision, 1024, language_dtype)) &&
                 p.at("index_signature").as_string() != ghostane::sha256_bytes(expected_index_signature(agg_audio, 1024, language_dtype));
    models_ok = item.at("modalities").as_array().size() == 4 &&
                item.at("weight_source_sha256").as_string() == aggregate &&
                item.at("index_signature").as_string() == p.at("index_signature").as_string() &&
                item.at("vision_source").at("sha256").as_string() == ctx.vision_sha &&
                item.at("audio_resource").at("sha256").as_string() == ctx.audio_sha;
  } catch (const std::exception &e) {
    check(false, label + ": parse /props or /v1/models: " + e.what());
    return false;
  }
  add(caps_ok, "/props and /v1/models declare modalities=[text,image,video,audio], all three towers loaded, source_dtype/profile/compute_units");
  add(vision_ok, "vision_source reports gguf-mmproj clip/qwen3vl_merger sha/file/dtype/154 tensors CPU FP32");
  add(audio_ok, "audio_resource reports wemm_audio audio.gguf sha/file/dtype/244 tensors CPU FP32");
  add(files_ok, "weight_source_files contain text+vision+audio SHA-256 with recomputed 3-file aggregate fingerprint");
  add(sig_ok, "all 5 MRL IndexSignatures and default preimage fingerprint text+vision+audio plus source_dtype");
  add(isolate_ok, "dual-mount aggregate/IndexSignature differ from text-only, vision-only and audio-only fingerprints");
  add(models_ok, "/v1/models mirrors modalities, weight_source_sha256, index_signature, vision_source and audio_resource");
  return all;
}
bool run_dual_suite(const Ctx &ctx, const std::string &label, const std::string &language_path,
                    const std::string &language_name, const std::string &language_sha,
                    const std::string &language_dtype) {
  const double gate = is_quantized_source(language_dtype) ? 0.995 : 0.999;
  const bool store = label == "bf16";
  bool ok = true;
  std::printf("\n[real service dual companion mount %s (%s): -m text -mm vision --audio-mmproj audio]\n",
              label.c_str(), language_dtype.c_str());
  Service svc = spawn_service(exe_path, {"-m", language_path, "-mm", ctx.vision_path, "--audio-mmproj", ctx.audio_path},
                              cache_dir, work_dir, "dual-" + label);
  bool saw_loading = false, loading_reject_ok = false;
  bool ready = wait_ready(svc, 420, &saw_loading, &loading_reject_ok);
  for (int attempt = 2; attempt <= 4 && !ready; ++attempt) {
    stop_service(svc);
    const std::string log = read_file(svc.log_path);
    if (!contains(log, "no ANE resources") && !contains(log, "ANECCompile")) break;
    std::this_thread::sleep_for(std::chrono::seconds(2));
    svc = spawn_service(exe_path, {"-m", language_path, "-mm", ctx.vision_path, "--audio-mmproj", ctx.audio_path},
                        cache_dir, work_dir, "dual-" + label + "-" + std::to_string(attempt));
    ready = wait_ready(svc, 420, &saw_loading, &loading_reject_ok);
  }
  const std::string startup_log = read_file(svc.log_path);
  check(ready, label + ": real ghost-ane-embed reached /health 200 with dual companions; log=" + svc.log_path);
  if (!ready) {
    std::printf("%s\n", startup_log.substr(startup_log.size() > 4000 ? startup_log.size() - 4000 : 0).c_str());
    stop_service(svc);
    return false;
  }
  check(saw_loading, label + ": observed HTTP 503 loading state before ready");
  check(loading_reject_ok, label + ": loading state rejects embeddings with HTTP 503 model is loading");
  const bool log_ok =
      contains(startup_log, "wemm vision tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu source_format=gguf-mmproj") &&
      contains(startup_log, "source_file=" + ctx.vision_name) && contains(startup_log, "source_sha256=" + ctx.vision_sha) &&
      contains(startup_log, "source_dtype=f16+f32-mmproj") &&
      contains(startup_log, "wemm audio tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu") &&
      contains(startup_log, "format=gguf source_dtype=f16-gguf weight_source=read-only-f16-gguf-decoded-to-cpu-fp32") &&
      contains(startup_log, "modalities=[text,image,video,audio]") &&
      contains(startup_log, "wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96") &&
      contains(startup_log, "wemm ANE kernels: device=ane+cpu") && contains(startup_log, "formal_ane_success=true") &&
      contains(startup_log, "trunk_ane=24_layers_all_linear_mlp") &&
      contains(startup_log, "text_trunk=device=privateANE+CPU");
  check(log_ok, label + ": startup log reports CPU FP32 vision+audio towers, modalities=[text,image,video,audio], 96-kernel private ANE trunk");
  ok = ok && log_ok;
  ok = check_dual_capabilities(label, svc, ctx, language_name, language_sha, language_dtype) && ok;

  const std::string text_body = "{\"input\":\"hello\"}";
  const HttpResult text_before = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  std::vector<double> text_values; int text_tokens = -1;
  const bool text_ok = text_before.status == 200 && parse_embedding(text_before.body, &text_values, &text_tokens);
  check(text_ok, label + ": text-only request with both towers loaded is HTTP 200 finite 1024-d (tokens=" + std::to_string(text_tokens) + ")");
  ok = ok && text_ok;
  if (store && text_ok) dual_bf16_bodies["text"] = text_before.body;

  // Image requests through the GGUF vision tower while the audio tower is loaded.
  std::string first_image_body;
  for (const char *case_id : {"image-square-only", "image-wide-text-appended"}) {
    const Json *c = find_case(refs.vision, case_id);
    if (c == nullptr) { check(false, label + ": vision reference case missing: " + std::string(case_id)); ok = false; continue; }
    const std::string id = c->at("id").as_string();
    const std::string body = request_body(c->at("http_input"), false);
    const HttpResult local = http_request(svc.port, "POST", "/v1/embeddings", body);
    const bool pass = expect_vector(label + " " + id, local, ctx.refs.vision_final.at(id),
                                    c->at("token_count").as_int(), gate, nullptr);
    ok = ok && pass;
    if (store && pass) dual_bf16_bodies["image:" + id] = local.body;
    if (first_image_body.empty()) {
      first_image_body = local.body;
      const HttpResult via_data = http_request(svc.port, "POST", "/v1/embeddings", request_body(c->at("http_input"), true));
      const bool same = via_data.status == 200 && via_data.body == local.body;
      check(same, label + " " + id + ": data:image/...;base64 URI returns byte-identical response to local path");
      ok = ok && same;
    }
  }
  const std::string after_image_log = read_file(svc.log_path);
  check(contains(after_image_log, "wemm vision ok: device=cpu profile=cpu-fp32") &&
            contains(after_image_log, "wemm multimodal request ok:") &&
            contains(after_image_log, "text_trunk_device=privateANE+CPU"),
        label + ": image request logs report CPU FP32 vision tower and private ANE+CPU text trunk");

  // Audio requests through the GGUF audio tower while the vision tower is loaded.
  std::string first_audio_body;
  for (const char *case_id : {"audio-tone-short-only", "audio-boundary-5.2s", "audio-text-then-appended"}) {
    const Json *c = find_case(refs.audio, case_id);
    if (c == nullptr) { check(false, label + ": audio reference case missing: " + std::string(case_id)); ok = false; continue; }
    const std::string id = c->at("id").as_string();
    const std::string body = request_body(c->at("http_input"), false);
    const HttpResult local = http_request(svc.port, "POST", "/v1/embeddings", body);
    const bool pass = expect_vector(label + " " + id, local, ctx.refs.audio_final.at(id),
                                    c->at("token_count").as_int(), gate, nullptr);
    ok = ok && pass;
    if (store && pass) dual_bf16_bodies["audio:" + id] = local.body;
    if (first_audio_body.empty()) {
      first_audio_body = local.body;
      const HttpResult via_data = http_request(svc.port, "POST", "/v1/embeddings", request_body(c->at("http_input"), true));
      const bool same = via_data.status == 200 && via_data.body == local.body;
      check(same, label + " " + id + ": data:audio/wav;base64 URI returns byte-identical response to local path");
      ok = ok && same;
    }
  }
  const std::string after_audio_log = read_file(svc.log_path);
  check(contains(after_audio_log, "wemm audio ok: device=cpu profile=cpu-fp32") &&
            contains(after_audio_log, "audio_format=gguf audio_source_dtype=f16-gguf") &&
            contains(after_audio_log, "text_trunk_device=privateANE+CPU") &&
            contains(after_audio_log, "audio_device=cpu"),
        label + ": audio request logs report GGUF CPU FP32 audio tower and private ANE+CPU text trunk");

  // Interleaved image + text + audio requests combine both companion towers in one vector.
  std::string first_interleave_body;
  for (const char *case_id : {"interleave-image-text-audio", "interleave-audio-text-image", "interleave-multi-ab"}) {
    const Json *c = find_case(refs.interleave, case_id);
    if (c == nullptr) { check(false, label + ": interleave reference case missing: " + std::string(case_id)); ok = false; continue; }
    const std::string id = c->at("id").as_string();
    const Json input = resolve_interleave_template(*c);
    const std::string body = request_body(input, false);
    const HttpResult local = http_request(svc.port, "POST", "/v1/embeddings", body);
    const bool pass = expect_vector(label + " " + id, local, ctx.refs.interleave_final.at(id),
                                    c->at("token_count").as_int(), gate, nullptr);
    ok = ok && pass;
    if (first_interleave_body.empty()) {
      first_interleave_body = local.body;
      if (store) dual_bf16_bodies["interleave:" + id] = local.body;
      const HttpResult via_data = http_request(svc.port, "POST", "/v1/embeddings", request_body(input, true));
      const bool same = via_data.status == 200 && via_data.body == local.body;
      check(same, label + " " + id + ": data URI media in interleaved request returns byte-identical response");
      ok = ok && same;
    }
  }
  if (const Json *c = find_case(refs.interleave, "interleave-image-text-audio")) {
    Json content = Json::array(); std::size_t cursor = 0;
    for (const Json &part : c->at("http_input_template").as_array()) {
      Json item = Json::object();
      if (part.contains("text")) { item.set("type", Json("text")); item.set("text", part.at("text")); }
      else if (part.contains("image")) {
        item.set("type", Json("image"));
        item.set("image", Json(images_dir + "/" + c->at("media").as_array()[cursor++].at("file").as_string()));
      } else if (part.contains("audio")) {
        item.set("type", Json("audio"));
        item.set("audio", Json(audio_dir + "/" + c->at("media").as_array()[cursor++].at("file").as_string()));
      }
      content.push(item);
    }
    Json message = Json::object(); message.set("role", Json("user")); message.set("content", content);
    Json group = Json::array(); group.push(message);
    Json messages = Json::array(); messages.push(group);
    Json root = Json::object(); root.set("messages", messages);
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", root.dump(-1));
    const bool same = r.status == 200 && r.body == first_interleave_body;
    check(same, label + ": messages single group with image+audio parts matches flat ordered-parts vector byte-identically (HTTP " + std::to_string(r.status) + ")");
    ok = ok && same;
  }
  const std::string after_interleave_log = read_file(svc.log_path);
  check(contains(after_interleave_log, "wemm interleave request ok:") &&
            contains(after_interleave_log, "text_trunk_device=privateANE+CPU") &&
            contains(after_interleave_log, "images=1 audios=1"),
        label + ": interleaved request logs report both media kinds on the private ANE+CPU trunk");
  {
    const Json *c = find_case(refs.interleave, "interleave-image-text-audio");
    if (c != nullptr) {
      const std::vector<double> official = ctx.refs.interleave_final.at("interleave-image-text-audio");
      bool mrl_ok = true;
      for (const int dim : {64, 128, 256, 512, 1024}) {
        const Json input = resolve_interleave_template(*c);
        const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", request_body(input, false, dim));
        bool item_ok = r.status == 200;
        double cos = -2.0, norm = 0.0;
        if (item_ok) {
          try {
            const Json parsed = Json::parse(r.body);
            std::vector<double> values; bool finite = true;
            for (const Json &x : parsed.at("data").as_array().at(0).at("embedding").as_array()) {
              values.push_back(x.as_number());
              if (!std::isfinite(x.as_number())) finite = false;
            }
            std::vector<double> prefix(official.begin(), official.begin() + dim);
            const double pn = l2_norm(prefix);
            for (double &v : prefix) v /= pn;
            cos = cosine(values, prefix);
            norm = l2_norm(values);
            item_ok = finite && static_cast<int>(values.size()) == dim && cos >= gate &&
                      std::fabs(norm - 1.0) <= 0.005 &&
                      parsed.at("dimensions").as_int() == dim &&
                      parsed.at("usage").at("prompt_tokens").as_int() == c->at("token_count").as_int();
            if (dim == 1024) item_ok = item_ok && r.body == first_interleave_body;
          } catch (const std::exception &) { item_ok = false; }
        }
        check(item_ok, label + ": MRL dim=" + std::to_string(dim) +
                        " interleaved image+audio HTTP " + std::to_string(r.status) +
                        " norm=" + std::to_string(norm) + " cosine_vs_official_prefix=" + std::to_string(cos));
        mrl_ok = mrl_ok && item_ok;
      }
      ok = ok && mrl_ok;
    }
  }

  // Video audio-track switch under dual GGUF companions.
  for (const char *case_id : {"video-motion-tone-joint-only", "video-chord-gradient-joint-text-mp4"}) {
    const Json *c = find_case(refs.video_audio, case_id);
    if (c == nullptr) { check(false, label + ": video-audio reference case missing: " + std::string(case_id)); ok = false; continue; }
    const std::string id = c->at("id").as_string();
    const HttpResult joint = http_request(svc.port, "POST", "/v1/embeddings", request_body(c->at("http_input"), false));
    const bool joint_ok = expect_vector(label + " " + id + " use_audio_in_video=true", joint,
                                        ctx.refs.video_joint.at(id), c->at("token_count").as_int(), gate, nullptr);
    const HttpResult visual = http_request(svc.port, "POST", "/v1/embeddings", request_body(c->at("visual_http_input"), false));
    const bool visual_ok = expect_vector(label + " " + id + " use_audio_in_video=false/omitted", visual,
                                         ctx.refs.video_visual.at(id), c->at("visual").at("token_count").as_int(), gate, nullptr);
    std::vector<double> jv, vv; int jt = -1, vt = -1;
    const bool jd = joint.status == 200 && parse_embedding(joint.body, &jv, &jt);
    const bool vd = visual.status == 200 && parse_embedding(visual.body, &vv, &vt);
    const double jv_cos = jd && vd ? cosine(jv, vv) : 2.0;
    const bool switch_ok = joint_ok && visual_ok && joint.body != visual.body && jv_cos < 0.95;
    check(switch_ok, label + " " + id + ": audio-track toggle yields distinct vectors (joint vs visual cosine=" +
                        std::to_string(jv_cos) + ")");
    ok = ok && switch_ok;
    if (store) {
      if (joint_ok) dual_bf16_bodies["video-joint:" + id] = joint.body;
      if (visual_ok) dual_bf16_bodies["video-visual:" + id] = visual.body;
    }
    if (id == "video-motion-tone-joint-only") {
      const HttpResult via_data = http_request(svc.port, "POST", "/v1/embeddings", request_body(c->at("http_input"), true));
      const bool same = via_data.status == 200 && via_data.body == joint.body;
      check(same, label + " " + id + ": data:video/...;base64 URI returns byte-identical joint response to local path");
      ok = ok && same;
    }
    const Json explicit_input = add_flag_false_to_input(c->at("visual_http_input"));
    const HttpResult explicit_false = http_request(svc.port, "POST", "/v1/embeddings", request_body(explicit_input, false));
    const bool false_ok = explicit_false.status == 200 && explicit_false.body == visual.body;
    check(false_ok, label + " " + id + ": explicit use_audio_in_video=false is byte-identical to omitted visual-only encoding");
    ok = ok && false_ok;
  }
  const std::string after_video_log = read_file(svc.log_path);
  check(contains(after_video_log, "wemm video audio request ok: toggle=use_audio_in_video=true") &&
            contains(after_video_log, "text_trunk_device=privateANE+CPU") &&
            contains(after_video_log, "vision_device=cpu") && contains(after_video_log, "audio_device=cpu"),
        label + ": joint video request logs report use_audio_in_video=true, CPU vision+audio towers and private ANE+CPU trunk");

  if (store) {
    std::printf("\n[dual-mount request rejections and recovery]\n");
    const std::string corrupt_audio = work_dir + "/corrupt_audio.wav";
    write_file(corrupt_audio, "not a valid audio file");
    const std::string corrupt_video = work_dir + "/corrupt_video.mp4";
    write_file(corrupt_video, "not a valid video file");
    auto reject = [&](const std::string &name, const Json &input, const std::vector<std::string> &needles) {
      Json root = Json::object(); root.set("input", input);
      const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", root.dump(-1), 120);
      bool passed = r.status == 400 && !contains(r.body, "\"data\"");
      for (const std::string &n : needles) passed = passed && contains(r.body, n);
      check(passed, label + ": reject " + name + " HTTP " + std::to_string(r.status) + " body=" + r.body.substr(0, 220));
      ok = ok && passed;
    };
    reject("remote-http-image", [] { Json o = Json::object(); o.set("image", Json("http://example.com/a.png")); return o; }(), {"remote", "never downloads"});
    reject("remote-https-audio", [] { Json o = Json::object(); o.set("audio", Json("https://example.com/a.wav")); return o; }(), {"remote", "never downloads"});
    { Json o = Json::object(); o.set("video", Json("http://example.com/a.mp4")); o.set("use_audio_in_video", Json(true));
      reject("remote-http-video", o, {"remote", "never downloads"}); }
    reject("missing-local-image", [] { Json o = Json::object(); o.set("image", Json("/definitely/missing/t54b.png")); return o; }(), {"not found"});
    { Json o = Json::object(); o.set("audio", Json(corrupt_audio)); reject("corrupt-local-audio", o, {"audio input rejected"}); }
    { Json o = Json::object(); o.set("video", Json(corrupt_video)); o.set("use_audio_in_video", Json(true));
      reject("corrupt-local-video-with-audio-track", o, {"use_audio_in_video"}); }
    { Json o = Json::object(); o.set("video", Json(videos_dir + "/video_no_audio_2s.mp4")); o.set("use_audio_in_video", Json(true));
      reject("video-without-audio-track-use-audio-true", o, {"use_audio_in_video", "no decodable audio track"}); }
    { Json o = Json::object(); o.set("video", Json(videos_dir + "/audio_only_2s.m4a")); o.set("use_audio_in_video", Json(true));
      reject("audio-only-container-as-video", o, {"no decodable video track"}); }
    { Json o = Json::object(); o.set("video", Json(videos_dir + "/video_motion_tone_2s.mov")); o.set("audio", Json(audio_dir + "/tone440_0.8s.wav"));
      reject("simultaneous-video-and-separate-audio", o, {"separate audio", "omit 'audio'"}); }
    { Json o = Json::object(); o.set("video", Json(videos_dir + "/video_motion_tone_2s.mov"));
      o.set("audio", Json(audio_dir + "/tone440_0.8s.wav")); o.set("use_audio_in_video", Json(true));
      reject("toggle-true-with-separate-audio", o, {"use_audio_in_video", "omit"}); }
    const Json *first_case = find_case(refs.interleave, "interleave-image-text-audio");
    if (first_case != nullptr) {
      const std::string body = request_body(resolve_interleave_template(*first_case), false);
      const HttpResult rec = http_request(svc.port, "POST", "/v1/embeddings", body);
      const bool rec_ok = rec.status == 200 && rec.body == first_interleave_body;
      check(rec_ok, label + ": after all rejections, first interleaved request recovers byte-identically");
      ok = ok && rec_ok;
    }
    const HttpResult text_after = http_request(svc.port, "POST", "/v1/embeddings", text_body);
    const bool text_after_ok = text_after.status == 200 && text_after.body == text_before.body;
    check(text_after_ok, label + ": text-only response after media requests/rejections is byte-identical to before");
    ok = ok && text_after_ok;
  }
  stop_service(svc);
  const bool exited_ok = svc.exited && WIFEXITED(svc.exit_status) && WEXITSTATUS(svc.exit_status) == 0;
  check(exited_ok, label + ": dual-mount service shuts down cleanly on SIGTERM (exit 0)");
  ok = ok && exited_ok;
  return ok;
}
bool check_single_capabilities(const std::string &label, const Service &svc, const Ctx &ctx,
                               const std::string &mode) {
  const HttpResult props = http_request(svc.port, "GET", "/props", "");
  const HttpResult props2 = http_request(svc.port, "GET", "/props", "");
  const HttpResult models = http_request(svc.port, "GET", "/v1/models", "");
  bool all = true;
  auto add = [&](bool condition, const std::string &what) {
    check(condition, label + ": " + what);
    all = all && condition;
  };
  add(props.status == 200 && props.body == props2.body, "GET /props HTTP 200 and repeat deterministic");
  try {
    const Json p = Json::parse(props.body);
    const Json m = Json::parse(models.body);
    const std::vector<std::string> mods = string_array(p.at("modalities"));
    const std::vector<std::string> mmods = string_array(m.at("data").as_array().at(0).at("modalities"));
    const bool vision = mode == "vision-only" || mode == "dual";
    const bool audio = mode == "audio-only" || mode == "dual";
    std::vector<std::string> want = {"text"};
    if (vision) { want.push_back("image"); want.push_back("video"); }
    if (audio) want.push_back("audio");
    const Json &towers = p.at("modality_towers");
    const bool towers_ok =
        towers.at("text").at("loaded").as_bool() &&
        towers.at("vision").at("available").as_bool() == vision &&
        towers.at("vision").at("loaded").as_bool() == vision &&
        towers.at("vision").at("state").as_string() == (vision ? "loaded" : "unavailable") &&
        towers.at("audio").at("available").as_bool() == audio &&
        towers.at("audio").at("loaded").as_bool() == audio &&
        towers.at("audio").at("state").as_string() == (audio ? "loaded" : "unavailable");
    add(mods == want && mmods == want && towers_ok && p.at("source_dtype").as_string() == ctx.bf16_dtype,
        "modalities/towers honest for " + mode + " and source_dtype=" + ctx.bf16_dtype);
    std::map<std::string, std::string> expected_files = {{ctx.bf16_name, ctx.bf16_sha}};
    if (vision) expected_files[ctx.vision_name] = ctx.vision_sha;
    if (audio) expected_files[ctx.audio_name] = ctx.audio_sha;
    const Json &wsf = p.at("weight_source_files");
    std::map<std::string, std::string> files;
    for (const auto &entry : wsf.as_object()) files[entry.first] = entry.second.as_string();
    const std::string aggregate = aggregate_weight_source(expected_files);
    bool fp_ok = files == expected_files && p.at("weight_source_sha256").as_string() == aggregate;
    const Json &sigs = p.at("index_signatures");
    fp_ok = fp_ok && sigs.as_object().size() == 5;
    for (const int dim : {64, 128, 256, 512, 1024}) {
      const std::string expected = expected_index_signature(aggregate, dim, ctx.bf16_dtype);
      fp_ok = fp_ok && sigs.at(std::to_string(dim)).as_string() == ghostane::sha256_bytes(expected);
      if (dim == 1024) fp_ok = fp_ok && p.at("index_signature").as_string() == ghostane::sha256_bytes(expected) &&
                            p.at("index_signature_preimage").as_string() == expected;
    }
    add(fp_ok, "weight_source_files, aggregate fingerprint and all 5 IndexSignatures match the loaded companion set");
    const Json &vs = p.at("vision_source");
    add(vs.at("available").as_bool() == vision && vs.at("state").as_string() == (vision ? "loaded" : "unavailable") &&
        (!vision || (vs.at("format").as_string() == "gguf-mmproj" && vs.at("sha256").as_string() == ctx.vision_sha &&
                     vs.at("file").as_string() == ctx.vision_name)),
        "vision_source honest for " + mode);
    const bool has_audio_resource = p.contains("audio_resource");
    add(has_audio_resource == audio &&
        (!audio || (p.at("audio_resource").at("sha256").as_string() == ctx.audio_sha &&
                    p.at("audio_resource").at("file").as_string() == ctx.audio_name &&
                    p.at("audio_resource").at("architecture").as_string() == "wemm_audio")),
        "audio_resource presence/identity honest for " + mode);
    const Json &item = m.at("data").as_array().at(0);
    add(item.at("modalities").as_array().size() == want.size() && item.at("weight_source_sha256").as_string() == aggregate &&
        item.at("index_signature").as_string() == p.at("index_signature").as_string(),
        "/v1/models mirrors modalities and fingerprint for " + mode);
  } catch (const std::exception &e) {
    check(false, label + ": parse /props or /v1/models: " + e.what());
    return false;
  }
  return all;
}
bool run_single_mode(const Ctx &ctx, const std::string &mode) {
  const std::string label = "single-" + mode;
  bool ok = true;
  std::printf("\n[real service missing-tower control %s: BF16 text pack with honest 501 matrix]\n", mode.c_str());
  std::vector<std::string> args = {"-m", ctx.bf16_path};
  if (mode == "vision-only") { args.push_back("-mm"); args.push_back(ctx.vision_path); }
  if (mode == "audio-only") { args.push_back("--audio-mmproj"); args.push_back(ctx.audio_path); }
  Service svc = spawn_service(exe_path, args, cache_dir, work_dir, "single-" + mode);
  bool saw_loading = false, loading_reject_ok = false;
  bool ready = wait_ready(svc, 420, &saw_loading, &loading_reject_ok);
  check(ready, label + ": real ghost-ane-embed reached /health 200; log=" + svc.log_path);
  if (!ready) {
    const std::string log = read_file(svc.log_path);
    std::printf("%s\n", log.substr(log.size() > 3000 ? log.size() - 3000 : 0).c_str());
    stop_service(svc);
    return false;
  }
  const std::string log = read_file(svc.log_path);
  const std::string vision_loaded_line = mode == "vision-only" || mode == "dual"
      ? "wemm vision tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu source_format=gguf-mmproj"
      : "wemm vision tower: state=unavailable available=no";
  const std::string audio_loaded_line = mode == "audio-only" || mode == "dual"
      ? "wemm audio tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu format=gguf source_dtype=f16-gguf"
      : "wemm audio tower: state=unavailable available=no";
  check(contains(log, vision_loaded_line) && contains(log, audio_loaded_line),
        label + ": startup log reports the exact loaded/unavailable tower set");
  ok = ok && contains(log, vision_loaded_line) && contains(log, audio_loaded_line);
  ok = check_single_capabilities(label, svc, ctx, mode) && ok;
  const std::string text_body = "{\"input\":\"hello\"}";
  const HttpResult text_resp = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  const auto dual_text = dual_bf16_bodies.find("text");
  const bool text_same = text_resp.status == 200 && dual_text != dual_bf16_bodies.end() &&
                         same_vector_isolated_signature(text_resp.body, dual_text->second);
  check(text_same, label + ": text-only vector/usage match dual-mount exactly with isolated index_signature");
  ok = ok && text_same;
  const Json *image_case = find_case(refs.vision, "image-square-only");
  const Json *audio_case = find_case(refs.audio, "audio-tone-short-only");
  const Json *interleave_case = find_case(refs.interleave, "interleave-image-text-audio");
  const Json *video_case = find_case(refs.video_audio, "video-motion-tone-joint-only");
  if (image_case == nullptr || audio_case == nullptr || interleave_case == nullptr || video_case == nullptr) {
    check(false, label + ": reference cases missing");
    stop_service(svc);
    return false;
  }
  const std::string one_image = images_dir + "/square_gradient_96x96.png";
  const std::string one_audio = audio_dir + "/tone440_0.8s.wav";
  const std::string native_video = videos_dir + "/video_motion_tone_2s.mov";
  if (mode == "vision-only") {
    const HttpResult img = http_request(svc.port, "POST", "/v1/embeddings", request_body(image_case->at("http_input"), false));
    const bool pass = expect_vector(label + " image-square-only", img, ctx.refs.vision_final.at("image-square-only"),
                                    image_case->at("token_count").as_int(), 0.999, nullptr);
    const auto base = dual_bf16_bodies.find("image:image-square-only");
    const bool same = base != dual_bf16_bodies.end() && same_vector_isolated_signature(img.body, base->second);
    check(same, label + ": image vector/usage match dual-mount exactly with isolated index_signature");
    ok = ok && pass && same;
    const HttpResult vid = http_request(svc.port, "POST", "/v1/embeddings", request_body(video_case->at("visual_http_input"), false));
    const bool vpass = expect_vector(label + " visual-only video", vid, ctx.refs.video_visual.at("video-motion-tone-joint-only"),
                                     video_case->at("visual").at("token_count").as_int(), 0.999, nullptr);
    const auto vbase = dual_bf16_bodies.find("video-visual:video-motion-tone-joint-only");
    const bool vsame = vbase != dual_bf16_bodies.end() && same_vector_isolated_signature(vid.body, vbase->second);
    check(vsame, label + ": visual-only video vector/usage match dual-mount exactly with isolated index_signature");
    ok = ok && vpass && vsame;
  }
  if (mode == "audio-only") {
    const HttpResult aud = http_request(svc.port, "POST", "/v1/embeddings", request_body(audio_case->at("http_input"), false));
    const bool pass = expect_vector(label + " audio-tone-short-only", aud, ctx.refs.audio_final.at("audio-tone-short-only"),
                                    audio_case->at("token_count").as_int(), 0.999, nullptr);
    const auto base = dual_bf16_bodies.find("audio:audio-tone-short-only");
    const bool same = base != dual_bf16_bodies.end() && same_vector_isolated_signature(aud.body, base->second);
    check(same, label + ": audio vector/usage match dual-mount exactly with isolated index_signature (--audio-mmproj alone)");
    ok = ok && pass && same;
  }
  auto expect_missing = [&](const std::string &name, const Json &input, const std::vector<std::string> &needles) {
    Json root = Json::object(); root.set("input", input);
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", root.dump(-1), 120);
    bool passed = r.status == 501 && !contains(r.body, "\"data\"");
    for (const std::string &n : needles) passed = passed && contains(r.body, n);
    check(passed, label + ": " + name + " returns HTTP " + std::to_string(r.status) + " body=" + r.body.substr(0, 200));
    ok = ok && passed;
  };
  const Json image_input = [&] { Json o = Json::object(); o.set("image", Json(one_image)); return o; }();
  const Json audio_input = [&] { Json o = Json::object(); o.set("audio", Json(one_audio)); return o; }();
  const Json interleave_input = resolve_interleave_template(*interleave_case);
  const Json video_visual_input = video_case->at("visual_http_input");
  const Json video_joint_input = video_case->at("http_input");
  if (mode != "vision-only") {
    expect_missing("image request", image_input, {"image input is not available"});
  }
  if (mode != "audio-only") {
    expect_missing("audio request", audio_input, {"audio input is not available", "-mm/--mmproj"});
  }
  expect_missing("interleaved image+audio request", interleave_input,
                 {mode == "vision-only" ? "audio input is not available" : "image input is not available"});
  if (mode != "vision-only") {
    expect_missing("visual-only video request", video_visual_input, {"video input is not available", "vision"});
  }
  if (mode == "vision-only") {
    expect_missing("video use_audio_in_video=true request", video_joint_input,
                   {"video audio track input is not available", "requires both vision and audio towers"});
  } else {
    expect_missing("video use_audio_in_video=true request", video_joint_input,
                   {"video input is not available", "requires both vision and audio towers"});
  }
  // Recovery: supported requests remain byte-identical after all 501 rejections.
  const HttpResult text_after = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  const bool recovered_text = text_after.status == 200 && text_after.body == text_resp.body;
  check(recovered_text, label + ": text response after missing-tower rejections is byte-identical to before");
  ok = ok && recovered_text;
  if (mode == "vision-only") {
    const HttpResult img = http_request(svc.port, "POST", "/v1/embeddings", request_body(image_case->at("http_input"), false));
    const bool same = img.status == 200 && dual_bf16_bodies.count("image:image-square-only") != 0 &&
                      same_vector_isolated_signature(img.body, dual_bf16_bodies["image:image-square-only"]);
    check(same, label + ": image request recovers exact vector/usage after 501 rejections (isolated index_signature)");
    ok = ok && same;
  }
  if (mode == "audio-only") {
    const HttpResult aud = http_request(svc.port, "POST", "/v1/embeddings", request_body(audio_case->at("http_input"), false));
    const bool same = aud.status == 200 && dual_bf16_bodies.count("audio:audio-tone-short-only") != 0 &&
                      same_vector_isolated_signature(aud.body, dual_bf16_bodies["audio:audio-tone-short-only"]);
    check(same, label + ": audio request recovers exact vector/usage after 501 rejections (isolated index_signature)");
    ok = ok && same;
  }
  stop_service(svc);
  const bool exited_ok = svc.exited && WIFEXITED(svc.exit_status) && WEXITSTATUS(svc.exit_status) == 0;
  check(exited_ok, label + ": service shuts down cleanly on SIGTERM (exit 0)");
  ok = ok && exited_ok;
  return ok;
}
bool verify_cli_rejections(const Ctx &ctx) {
  std::printf("\n[CLI companion mounting rejections: exit before ANE preparation]\n");
  bool ok = true;
  const std::string scratch = work_dir + "/rejects";
  const std::string cache = scratch + "/cache";
  std::error_code ec; fs::create_directories(scratch, ec);
  const std::string bad_magic = scratch + "/not-gguf.bin";
  write_file(bad_magic, "not a gguf companion resource\n");
  const std::string truncated = scratch + "/truncated-audio.gguf";
  write_file(truncated, std::string("GGUF\x03\x00\x00", 7));
  auto reject = [&](const std::string &tag, const std::vector<std::string> &args, int expected_exit,
                    const std::vector<std::string> &needles) {
    const CliResult c = run_cli(exe_path, args, work_dir, tag, 120);
    bool pass = !c.timed_out && c.exit_code == expected_exit;
    for (const std::string &n : needles) pass = pass && contains(c.output, n);
    check(pass, "CLI reject " + tag + ": exit=" + std::to_string(c.exit_code) +
                    (pass ? "" : " output=" + c.output.substr(0, 400)));
    ok = ok && pass;
  };
  reject("duplicate-audio-mmproj-option",
         {"--pack-only", "-m", ctx.bf16_path, "--audio-mmproj", ctx.audio_path, "--audio-mmproj", ctx.audio_path, "--cache-dir", cache},
         2, {"--audio-mmproj", "cannot be given more than once"});
  reject("duplicate-mmproj-option-unchanged",
         {"--pack-only", "-m", ctx.bf16_path, "-mm", ctx.vision_path, "-mm", ctx.vision_path, "--cache-dir", cache},
         2, {"--mmproj", "cannot be given more than once"});
  reject("audio-mmproj-without-model", {"--audio-mmproj", ctx.audio_path}, 2,
         {"--audio-mmproj", "requires", "-m"});
  reject("audio-mmproj-with-self-check", {"--self-check", "-m", ctx.bf16_path, "--audio-mmproj", ctx.audio_path}, 2,
         {"--audio-mmproj", "serving mode"});
  reject("vision-as-audio-mmproj-kind-mismatch",
         {"--pack-only", "-m", ctx.bf16_path, "-mm", ctx.vision_path, "--audio-mmproj", ctx.vision_path, "--cache-dir", cache}, 1,
         {"WeMM GGUF audio mmproj", "expected a WeMM audio GGUF projection resource", "vision clip mmproj"});
  reject("audio-as-both-companions-duplicate-audio",
         {"--pack-only", "-m", ctx.bf16_path, "-mm", ctx.audio_path, "--audio-mmproj", ctx.audio_path, "--cache-dir", cache}, 1,
         {"both -mm/--mmproj", "--audio-mmproj", "name WeMM audio GGUF projection resources", "pass the vision clip mmproj"});
  reject("vision-with-missing-audio-mmproj",
         {"--pack-only", "-m", ctx.bf16_path, "-mm", ctx.vision_path, "--audio-mmproj", scratch + "/missing-audio.gguf", "--cache-dir", cache}, 1,
         {"WeMM GGUF audio mmproj", "missing-audio.gguf", "cannot open"});
  reject("vision-with-non-gguf-audio-mmproj",
         {"--pack-only", "-m", ctx.bf16_path, "-mm", ctx.vision_path, "--audio-mmproj", bad_magic, "--cache-dir", cache}, 1,
         {"WeMM GGUF audio mmproj", "not a GGUF", "bad magic"});
  reject("vision-with-truncated-audio-mmproj",
         {"--pack-only", "-m", ctx.bf16_path, "-mm", ctx.vision_path, "--audio-mmproj", truncated, "--cache-dir", cache}, 1,
         {"WeMM GGUF audio mmproj", "unexpected end of file", "GGUF"});
  reject("language-pack-as-audio-mmproj",
         {"--pack-only", "-m", ctx.bf16_path, "-mm", ctx.vision_path, "--audio-mmproj", ctx.bf16_path, "--cache-dir", cache}, 1,
         {"WeMM GGUF audio mmproj", "general.architecture", "expected 'wemm_audio'"});
  reject("language-pack-as-vision-mmproj-with-valid-audio",
         {"--pack-only", "-m", ctx.bf16_path, "-mm", ctx.bf16_path, "--audio-mmproj", ctx.audio_path, "--cache-dir", cache}, 1,
         {"WeMM GGUF mmproj", "general.architecture", "expected 'clip'"});
  if (!ctx.official_model_dir.empty() && fs::is_directory(ctx.official_model_dir, ec)) {
    reject("audio-mmproj-with-safetensors-directory",
           {"-m", ctx.official_model_dir, "--audio-mmproj", ctx.audio_path}, 1,
           {"--audio-mmproj", "only supported for WeMM GGUF text packs"});
  }
  return ok;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s <ghost-ane-embed> <language-BF16.gguf> <language-Q6_K.gguf> <vision-mmproj.gguf> <audio.gguf> [cache-dir]\n",
                 argv[0]);
    return 2;
  }
  exe_path = argv[1];
  Ctx ctx;
  ctx.bf16_path = argv[2]; ctx.q6k_path = argv[3]; ctx.vision_path = argv[4]; ctx.audio_path = argv[5];
  const std::string cache_arg = argc > 6 ? argv[6] : "";
#ifdef GHOSTANE_T54B_TOOLS_DIR
  tools_dir = GHOSTANE_T54B_TOOLS_DIR;
#else
  tools_dir = "tools";
#endif
  images_dir = tools_dir + "/wemm_vision_reference/images";
  audio_dir = tools_dir + "/wemm_audio_reference/audio";
  videos_dir = tools_dir + "/wemm_video_audio_reference/videos";
  std::error_code ec;
  if (!fs::is_regular_file(exe_path, ec) || !fs::is_regular_file(ctx.bf16_path, ec) ||
      !fs::is_regular_file(ctx.q6k_path, ec) || !fs::is_regular_file(ctx.vision_path, ec) ||
      !fs::is_regular_file(ctx.audio_path, ec) ||
      !fs::is_regular_file(tools_dir + "/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave/manifest.json", ec) ||
      !fs::is_regular_file(tools_dir + "/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio/manifest.json", ec)) {
    std::printf("SKIP: T54b executable/GGUF inputs/reference artifacts not present\n");
    return 77;
  }
  work_dir = make_temp_dir("ghostane-t54b-bb");
  cache_dir = cache_arg.empty() ? work_dir + "/cache" : cache_arg;
  fs::create_directories(cache_dir, ec);
  ctx.bf16_name = basename_of(ctx.bf16_path); ctx.q6k_name = basename_of(ctx.q6k_path);
  ctx.vision_name = basename_of(ctx.vision_path); ctx.audio_name = basename_of(ctx.audio_path);
  ctx.bf16_sha = ghostane::sha256_file(ctx.bf16_path); ctx.q6k_sha = ghostane::sha256_file(ctx.q6k_path);
  ctx.vision_sha = ghostane::sha256_file(ctx.vision_path); ctx.audio_sha = ghostane::sha256_file(ctx.audio_path);
  ctx.bf16_dtype = gguf_source_dtype(ctx.bf16_path);
  ctx.q6k_dtype = gguf_source_dtype(ctx.q6k_path);
  try {
    ctx.official_model_dir = Json::parse(read_file(tools_dir + "/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj/manifest.json"))
                                 .at("model").at("directory").as_string();
  } catch (const std::exception &) { ctx.official_model_dir.clear(); }
  if (ctx.bf16_dtype.empty() || ctx.q6k_dtype.empty()) {
    std::fprintf(stderr, "cannot read WeMM GGUF source dtype from language packs\n");
    return 1;
  }
  if (!load_references(&ctx.refs)) { remove_tree(work_dir); return 1; }
  const std::string source_before = file_fingerprint(ctx.bf16_path) + "|" + file_fingerprint(ctx.q6k_path) + "|" +
                                  file_fingerprint(ctx.vision_path) + "|" + file_fingerprint(ctx.audio_path);
  bool ok = true;
  ok = verify_cli_rejections(ctx) && ok;
  ok = run_dual_suite(ctx, "bf16", ctx.bf16_path, ctx.bf16_name, ctx.bf16_sha, ctx.bf16_dtype) && ok;
  ok = run_dual_suite(ctx, "q6k", ctx.q6k_path, ctx.q6k_name, ctx.q6k_sha, ctx.q6k_dtype) && ok;
  ok = run_single_mode(ctx, "text-only") && ok;
  ok = run_single_mode(ctx, "vision-only") && ok;
  ok = run_single_mode(ctx, "audio-only") && ok;
  const std::string source_after = file_fingerprint(ctx.bf16_path) + "|" + file_fingerprint(ctx.q6k_path) + "|" +
                                 file_fingerprint(ctx.vision_path) + "|" + file_fingerprint(ctx.audio_path);
  check(source_before == source_after, "read-only source files (text packs, vision mmproj, audio GGUF) unchanged: size/mode/mtime/inode/SHA-256");
  ok = ok && source_before == source_after;
  if (ok && g_failures == 0) remove_tree(work_dir);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return (ok && g_failures == 0) ? 0 : 1;
}
