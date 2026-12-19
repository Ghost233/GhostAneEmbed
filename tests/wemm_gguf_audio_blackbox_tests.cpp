// Black-box T44b acceptance for the WeMM-Embedding-Omni-0.9B audio GGUF
// resource paired with a WeMM GGUF language pack. Spawns the real
// ghost-ane-embed process (CLI + HTTP only), checks capabilities/provenance,
// official T41 audio references (path and data URI), rejections/recovery,
// startup resource rejection diagnostics and text-only fallback without -mm.
// Offline tower math is covered separately by wemm_gguf_audio_offline_tests.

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
#include <string>
#include <thread>
#include <vector>

#include "json_dom.h"
#include "gguf.h"
#include "wemm_npz.h"
#include "wemm_gguf_source.h"
#include "wemm_weights.h"

namespace fs = std::filesystem;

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
std::string make_temp_dir(const std::string &prefix) {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/" + prefix + "-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end()); buffer.push_back('\0');
  char *dir = ::mkdtemp(buffer.data());
  if (dir == nullptr) { std::perror("mkdtemp"); std::exit(2); }
  return std::string(dir);
}
void remove_tree(const std::string &path) { std::error_code ec; fs::remove_all(path, ec); }
double cosine(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
double l2_norm(const std::vector<double> &v) {
  double s = 0; for (double x : v) s += x*x; return std::sqrt(s);
}
std::string base64_encode(const std::string &bytes) {
  static const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  std::size_t i = 0;
  while (i + 2 < bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) | (static_cast<unsigned char>(bytes[i + 1]) << 8) | static_cast<unsigned char>(bytes[i + 2]);
    out.push_back(alphabet[(v >> 18) & 63]); out.push_back(alphabet[(v >> 12) & 63]); out.push_back(alphabet[(v >> 6) & 63]); out.push_back(alphabet[v & 63]); i += 3;
  }
  if (i + 1 == bytes.size()) {
    const unsigned v = static_cast<unsigned char>(bytes[i]) << 16;
    out.push_back(alphabet[(v >> 18) & 63]); out.push_back(alphabet[(v >> 12) & 63]); out += "==";
  } else if (i + 2 == bytes.size()) {
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) | (static_cast<unsigned char>(bytes[i + 1]) << 8);
    out.push_back(alphabet[(v >> 18) & 63]); out.push_back(alphabet[(v >> 12) & 63]); out.push_back(alphabet[(v >> 6) & 63]); out.push_back('=');
  }
  return out;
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
struct Service { pid_t pid = -1; std::uint16_t port = 0; std::string log_path; bool exited = false; int exit_status = -1; };
Service spawn_service(const std::string &exe, const std::string &language_gguf, const std::string &audio_gguf,
                      const std::string &cache_dir, const std::string &work_dir, int attempt) {
  Service s; s.port = reserve_free_port();
  const std::string home = work_dir + "/home-" + std::to_string(attempt); remove_tree(home); fs::create_directories(home);
  s.log_path = work_dir + "/service-" + std::to_string(attempt) + ".log";
  const std::string out_path = work_dir + "/service-" + std::to_string(attempt) + ".stdout";
  // T54d: media towers are lazy by default; this T44b regression explicitly
  // preloads the audio GGUF tower to keep its startup-loaded assertions.
  std::vector<std::string> args = {exe, "-m", language_gguf};
  if (!audio_gguf.empty()) { args.push_back("-mm"); args.push_back(audio_gguf); }
  args.insert(args.end(), {"--preload-all", "--host", "127.0.0.1", "--port", std::to_string(s.port), "--cache-dir", cache_dir});
  const pid_t pid = ::fork();
  if (pid < 0) { std::perror("fork"); std::exit(2); }
  if (pid == 0) {
    ::unsetenv("GHOSTANE_ANE_LIBRARY_PATH"); ::setenv("HOME", home.c_str(), 1);
    ::setenv("CFFIXED_USER_HOME", home.c_str(), 1); ::setenv("TMPDIR", home.c_str(), 1);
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
bool wait_ready(Service &svc, int max_seconds, bool *saw_loading, bool *saw_loading_reject) {
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    int status = 0; const pid_t r = ::waitpid(svc.pid, &status, WNOHANG);
    if (r == svc.pid) { svc.exited = true; svc.exit_status = status; return false; }
    const HttpResult health = http_request(svc.port, "GET", "/health", "", 5);
    if (health.status == 503) {
      if (saw_loading) *saw_loading = true;
      if (saw_loading_reject && *saw_loading_reject == false) {
        const HttpResult pending = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":\"hello\"}", 5);
        *saw_loading_reject = pending.status == 503 && contains(pending.body, "loading");
      }
    }
    if (health.status == 200) return true;
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(max_seconds)) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}
void write_silent_wav(const std::string &path, int seconds) {
  FILE *f = std::fopen(path.c_str(), "wb"); if (!f) return;
  const std::uint32_t sr = 16000, data_bytes = sr * 2u * static_cast<std::uint32_t>(seconds);
  const std::uint32_t riff = 36u + data_bytes, fmt_size = 16, channels = 1, bits = 16, byte_rate = sr * 2u;
  const std::uint16_t pcm = 1, block_align = 2;
  const char riff_id[4] = {'R','I','F','F'}, wave_id[4] = {'W','A','V','E'}, fmt_id[4] = {'f','m','t',' '}, data_id[4] = {'d','a','t','a'};
  std::fwrite(riff_id, 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite(wave_id, 1, 4, f);
  std::fwrite(fmt_id, 1, 4, f); std::fwrite(&fmt_size, 4, 1, f); std::fwrite(&pcm, 2, 1, f); std::fwrite(&channels, 2, 1, f);
  std::fwrite(&sr, 4, 1, f); std::fwrite(&byte_rate, 4, 1, f); std::fwrite(&block_align, 2, 1, f); std::fwrite(&bits, 2, 1, f);
  std::fwrite(data_id, 1, 4, f); std::fwrite(&data_bytes, 4, 1, f);
  std::vector<char> zeros(65536, 0); std::uint32_t remaining = data_bytes;
  while (remaining > 0) { const std::size_t n = std::min<std::size_t>(remaining, zeros.size()); std::fwrite(zeros.data(), 1, n, f); remaining -= static_cast<std::uint32_t>(n); }
  std::fclose(f);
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
std::string resolve_request_json(const ghostane::Json &value, const std::string &audio_dir, bool data_uri) {
  if (value.is_object()) {
    std::string out = "{";
    bool first = true;
    for (const auto &entry : value.as_object()) {
      if (!first) out += ",";
      first = false;
      out += ghostane::json_escape(entry.first) + ":";
      if (entry.first == "audio" && entry.second.is_string()) {
        const std::string name = entry.second.as_string();
        if (name.rfind("data:", 0) == 0 || name.rfind("http", 0) == 0) {
          out += ghostane::json_escape(name);
        } else if (data_uri) {
          const std::string bytes = read_file(audio_dir + "/" + name);
          const std::string mime = name.size() > 4 && name.compare(name.size() - 4, 4, ".wav") == 0 ? "audio/wav" : "audio/octet-stream";
          out += ghostane::json_escape("data:" + mime + ";base64," + base64_encode(bytes));
        } else {
          out += ghostane::json_escape(audio_dir + "/" + name);
        }
      } else {
        out += resolve_request_json(entry.second, audio_dir, data_uri);
      }
    }
    return out + "}";
  }
  if (value.is_array()) {
    std::string out = "[";
    bool first = true;
    for (const ghostane::Json &item : value.as_array()) {
      if (!first) out += ",";
      first = false; out += resolve_request_json(item, audio_dir, data_uri);
    }
    return out + "]";
  }
  if (value.is_string()) return ghostane::json_escape(value.as_string());
  if (value.is_number()) return ghostane::json_number(value.as_number());
  if (value.is_bool()) return value.as_bool() ? "true" : "false";
  return "null";
}
std::string weight_source_aggregate(const std::map<std::string, std::string> &files) {
  std::string preimage = "GhostAneEmbed|weight-source-v1";
  for (const auto &entry : files) preimage += "|" + entry.first + "=" + entry.second;
  return ghostane::sha256_bytes(preimage);
}
bool parse_embedding_values(const std::string &body, std::vector<double> *values, int *prompt_tokens) {
  try {
    const ghostane::Json r = ghostane::Json::parse(body);
    values->clear();
    for (const ghostane::Json &x : r.at("data").as_array()[0].at("embedding").as_array()) {
      values->push_back(x.as_number());
    }
    if (prompt_tokens != nullptr) *prompt_tokens = r.at("usage").at("prompt_tokens").as_int();
    for (double v : *values) if (!std::isfinite(v)) return false;
    return values->size() == 1024;
  } catch (const std::exception &) {
    return false;
  }
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s <ghost-ane-embed> <language.gguf> <audio.gguf> <reference-dir> <audio-dir> [cache-dir]\n",
                 argv[0]);
    return 2;
  }
  const std::string exe = argv[1], language_gguf = argv[2], audio_gguf = argv[3];
  const std::string ref_dir = argv[4], audio_dir = argv[5];
  const std::string cache_dir_arg = argc > 6 ? argv[6] : "";
  std::error_code ec;
  if (!fs::is_regular_file(exe, ec) || !fs::is_regular_file(language_gguf, ec) ||
      !fs::is_regular_file(audio_gguf, ec) || !fs::is_regular_file(ref_dir + "/manifest.json", ec)) {
    std::printf("SKIP: T44b executable/language GGUF/audio GGUF/reference artifacts not present\n");
    return 77;
  }
  const std::string work_dir = make_temp_dir("ghostane-t44b-bb");
  const std::string cache_dir = !cache_dir_arg.empty() ? cache_dir_arg : work_dir + "/cache";
  const std::string language_sha = ghostane::sha256_file(language_gguf);
  const std::string audio_sha = ghostane::sha256_file(audio_gguf);
  const std::string language_name = fs::path(language_gguf).filename().string();
  const std::string audio_name = fs::path(audio_gguf).filename().string();
  std::string language_dtype = "q6_k-gguf";
  {
    ghostane::gguf::MappedModel language_model;
    std::string model_error;
    if (ghostane::gguf::read_model(language_gguf, &language_model, &model_error)) {
      language_dtype = ghostane::wemm_gguf_source_dtype(language_model);
    }
  }
  const bool quantized_language = !(language_dtype == "bf16-gguf" || language_dtype == "f16-gguf" ||
                                    language_dtype == "f32-gguf" || language_dtype == "f16+bf16-gguf");
  const double final_cosine_gate = quantized_language ? 0.995 : 0.999;
  bool ok = true;

  std::printf("\n[real service: GGUF language pack + -mm audio GGUF, capabilities, 9 official cases]\n");
  Service svc = spawn_service(exe, language_gguf, audio_gguf, cache_dir, work_dir, 1);
  bool saw_loading = false, loading_reject_ok = false;
  bool ready = wait_ready(svc, 420, &saw_loading, &loading_reject_ok);
  if (!ready) {
    for (int attempt = 2; attempt <= 4 && !ready; ++attempt) {
      stop_service(svc);
      std::string log = read_file(svc.log_path);
      if (!contains(log, "no ANE resources") && !contains(log, "ANECCompile")) break;
      std::this_thread::sleep_for(std::chrono::seconds(2));
      svc = spawn_service(exe, language_gguf, audio_gguf, cache_dir, work_dir, attempt);
      ready = wait_ready(svc, 420, &saw_loading, &loading_reject_ok);
    }
  }
  const std::string startup_log = read_file(svc.log_path);
  check(ready, "real ghost-ane-embed reached /health 200; log=" + svc.log_path);
  if (!ready) {
    std::printf("%s\n", startup_log.substr(startup_log.size() > 3000 ? startup_log.size() - 3000 : 0).c_str());
    stop_service(svc); remove_tree(work_dir); return 1;
  }
  check(saw_loading, "observed HTTP 503 loading state before ready");
  check(loading_reject_ok, "loading state rejects embeddings with HTTP 503 model is loading");
  check(contains(startup_log, "wemm audio tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu") &&
            contains(startup_log, "format=gguf source_dtype=f16-gguf weight_source=read-only-f16-gguf-decoded-to-cpu-fp32") &&
            contains(startup_log, "modalities=[text,audio]") && contains(startup_log, "text_trunk=device=privateANE+CPU"),
        "startup log honestly reports GGUF audio resource, CPU FP32 audio tower, modalities=[text,audio] and private ANE+CPU text trunk");
  check(contains(startup_log, "wemm vision tower: state=unavailable available=no") &&
            contains(startup_log, "modalities=[text,audio]") && !contains(startup_log, "modalities=[text,image"),
        "vision tower is unavailable and image/video are never claimed with audio-only GGUF resource");
  check(contains(startup_log, "wemm audio ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32") == false,
        "no audio request yet before any embedding call");

  const HttpResult props = http_request(svc.port, "GET", "/props", "");
  const HttpResult props2 = http_request(svc.port, "GET", "/props", "");
  const HttpResult models = http_request(svc.port, "GET", "/v1/models", "");
  check(props.status == 200 && props.body == props2.body, "GET /props 200 and repeat deterministic");
  bool props_ok = false, models_ok = false, audio_res_ok = false, files_ok = false;
  try {
    const ghostane::Json p = ghostane::Json::parse(props.body);
    const ghostane::Json m = ghostane::Json::parse(models.body);
    const auto &mods = p.at("modalities").as_array();
    const auto &mmods = m.at("data").as_array()[0].at("modalities").as_array();
    props_ok = mods.size() == 2 && mods[0].as_string() == "text" && mods[1].as_string() == "audio";
    models_ok = mmods.size() == 2 && mmods[0].as_string() == "text" && mmods[1].as_string() == "audio";
    const ghostane::Json &towers = p.at("modality_towers");
    props_ok = props_ok && towers.at("vision").at("available").as_bool() == false &&
               towers.at("vision").at("loaded").as_bool() == false && towers.at("vision").at("state").as_string() == "unavailable" &&
               towers.at("audio").at("available").as_bool() == true && towers.at("audio").at("loaded").as_bool() == true &&
               towers.at("audio").at("state").as_string() == "loaded" &&
               towers.at("text").at("loaded").as_bool() == true;
    const ghostane::Json &ar = p.at("audio_resource");
    audio_res_ok = ar.at("available").as_bool() && ar.at("loaded").as_bool() &&
                   ar.at("format").as_string() == "gguf" && ar.at("architecture").as_string() == "wemm_audio" &&
                   ar.at("protocol").as_string() == "wemm_embedding_whisper30_qformer_v1" &&
                   ar.at("source_dtype").as_string() == "f16-gguf" && ar.at("file").as_string() == audio_name &&
                   ar.at("sha256").as_string() == audio_sha &&
                   ar.at("source_config_sha256").as_string() == "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93" &&
                   ar.at("weight_source").as_string() == "read-only-f16-gguf-decoded-to-cpu-fp32" &&
                   ar.at("profile").as_string() == "cpu-fp32" && ar.at("compute_units").as_string() == "cpu" &&
                   ar.at("whisper_layers").as_int() == 12 && ar.at("qformer_layers").as_int() == 2 &&
                   ar.at("weight_tensors").as_int() == 244 && ar.at("weight_bytes_fp32").as_int() == 431389696 &&
                   ar.at("resource_bytes").as_int() == 216005024 && ar.at("config_sha256").as_string().size() == 64 &&
                   m.at("data").as_array()[0].at("audio_resource").at("sha256").as_string() == audio_sha;
    const ghostane::Json &wsf = p.at("weight_source_files");
    std::map<std::string, std::string> files;
    for (const auto &entry : wsf.as_object()) files[entry.first] = entry.second.as_string();
    files_ok = files[audio_name] == audio_sha && files[language_name] == language_sha &&
               p.at("weight_source_sha256").as_string() == weight_source_aggregate(files) &&
               p.at("source_dtype").as_string() == language_dtype;
  } catch (const std::exception &e) {
    std::printf("FAIL parsing /props or /v1/models: %s\n", e.what());
    ok = false;
  }
  check(props_ok, "/props and /v1/models declare modalities=[text,audio], vision unavailable, audio loaded");
  check(models_ok, "/v1/models mirrors modalities=[text,audio] only");
  check(audio_res_ok, "audio_resource provenance matches official audio.gguf (sha/dtype/architecture/protocol/244 tensors/FP32 bytes/CPU)");
  check(files_ok, "weight_source_files include language GGUF and audio GGUF SHA-256 with recomputed aggregate fingerprint");
  ok = ok && props_ok && models_ok && audio_res_ok && files_ok;

  const std::string text_body = "{\"input\":\"hello\"}";
  const HttpResult text_before = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_before.status == 200 && contains(text_before.body, "\"embedding\""), "text-only request with audio resource loaded is HTTP 200");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  std::string first_body;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const std::string local_req = "{\"input\":" + resolve_request_json(c.at("http_input"), audio_dir, false) + "}";
    const HttpResult local = http_request(svc.port, "POST", "/v1/embeddings", local_req);
    bool decoded_ok = false; double cos_final = -2.0, norm = 0.0, max_abs = 0.0;
    if (local.status == 200) {
      try {
        const ghostane::Json r = ghostane::Json::parse(local.body);
        const auto &emb = r.at("data").as_array()[0].at("embedding").as_array();
        std::vector<double> values; for (const ghostane::Json &x : emb) values.push_back(x.as_number());
        const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
        std::vector<double> ref(npz.at("final").values.begin(), npz.at("final").values.end());
        cos_final = cosine(values, ref); norm = l2_norm(values);
        bool finite = true; for (double v : values) if (!std::isfinite(v)) finite = false;
        decoded_ok = finite && values.size() == 1024 &&
                     r.at("usage").at("prompt_tokens").as_int() == c.at("token_count").as_int() &&
                     r.at("data").as_array()[0].at("index").as_int() == 0 &&
                     r.at("object").as_string() == "list";
        for (std::size_t i = 0; i < values.size() && i < ref.size(); ++i) max_abs = std::max(max_abs, std::fabs(values[i] - ref[i]));
      } catch (const std::exception &e) { std::printf("FAIL parsing response for %s: %s\n", id.c_str(), e.what()); }
    }
    const bool pass = decoded_ok && cos_final >= final_cosine_gate && std::fabs(norm - 1.0) <= 0.005;
    check(pass, id + ": local path HTTP 200, tokens=" + std::to_string(c.at("token_count").as_int()) +
                    " dim=1024 finite, L2 norm=" + std::to_string(norm) + ", cosine_vs_official=" +
                    std::to_string(cos_final) + ", max_abs=" + std::to_string(max_abs) +
                    ", gate=" + std::to_string(final_cosine_gate) + " (" + language_dtype + ")");
    ok = ok && pass;
    if (first_body.empty()) first_body = local.body;
    const std::string data_req = "{\"input\":" + resolve_request_json(c.at("http_input"), audio_dir, true) + "}";
    const HttpResult via_data = http_request(svc.port, "POST", "/v1/embeddings", data_req);
    check(via_data.status == 200 && via_data.body == local.body,
          id + ": data:audio/wav;base64 URI returns byte-identical response to local path");
    ok = ok && via_data.status == 200 && via_data.body == local.body;
  }
  const std::string after_audio_log = read_file(svc.log_path);
  check(contains(after_audio_log, "wemm audio ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 audio_format=gguf audio_source_dtype=f16-gguf") &&
            contains(after_audio_log, "wemm audio request ok:") && contains(after_audio_log, "text_trunk_device=privateANE+CPU"),
        "request logs report GGUF audio tower on CPU FP32 and private ANE+CPU text trunk");

  std::printf("\n[rejections, vision-not-claimed and recovery]\n");
  const std::string corrupt_path = work_dir + "/corrupt_audio.wav";
  { std::ofstream out(corrupt_path, std::ios::binary); out << "not a valid audio file"; }
  const std::string long_path = work_dir + "/too_long_361s.wav";
  write_silent_wav(long_path, 361);
  const std::string one_audio = audio_dir + "/tone440_0.8s.wav";
  const std::string one_image = audio_dir + "/../../wemm_vision_reference/images/square_gradient_96x96.png";
  auto expect_reject = [&](const std::string &name, const std::string &body, int status, const std::vector<std::string> &needles) {
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body);
    bool passed = r.status == status; for (const std::string &n : needles) passed = passed && contains(r.body, n);
    check(passed, "reject " + name + ": HTTP " + std::to_string(r.status) + " body=" + r.body.substr(0, 220));
    ok = ok && passed;
  };
  expect_reject("remote-http", "{\"input\":{\"audio\":\"http://example.com/a.wav\"}}", 400, {"remote", "never downloads"});
  expect_reject("remote-https", "{\"input\":{\"audio\":\"https://example.com/a.wav\"}}", 400, {"remote", "never downloads"});
  expect_reject("missing-local-file", "{\"input\":{\"audio\":\"/definitely/missing/t44b.wav\"}}", 400, {"not found"});
  expect_reject("corrupt-local-file", "{\"input\":{\"audio\":\"" + corrupt_path + "\"}}", 400, {"audio input rejected"});
  expect_reject("corrupt-data-uri", "{\"input\":{\"audio\":\"data:audio/wav;base64,bm90IGFuIGF1ZGlv\"}}", 400, {"audio input rejected"});
  expect_reject("unsupported-uri-scheme", "{\"input\":{\"audio\":\"file:///tmp/t44b.wav\"}}", 400, {"scheme"});
  expect_reject("multiple-audio", "{\"input\":{\"audio\":[\"" + one_audio + "\",\"" + one_audio + "\"]}}", 400, {"multiple audio"});
  expect_reject("too-long-over-360s", "{\"input\":{\"audio\":\"" + long_path + "\"}}", 400, {"360"});
  expect_reject("image-not-claimed-without-vision", "{\"input\":{\"image\":\"" + one_image + "\"}}", 501, {"image input is not available", "vision"});
  const std::string first_req = "{\"input\":" + resolve_request_json(manifest.at("cases").as_array()[0].at("http_input"), audio_dir, false) + "}";
  const HttpResult recovered = http_request(svc.port, "POST", "/v1/embeddings", first_req);
  check(recovered.status == 200 && recovered.body == first_body,
        "after all rejections, valid first audio request returns HTTP 200 byte-identical vector (recovery)");
  const HttpResult text_after = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_after.status == 200 && text_after.body == text_before.body,
        "text-only request after audio requests and rejections is byte-identical to before");
  ok = ok && recovered.status == 200 && recovered.body == first_body && text_after.status == 200 && text_after.body == text_before.body;
  stop_service(svc);
  const bool exited_ok = svc.exited && WIFEXITED(svc.exit_status) && WEXITSTATUS(svc.exit_status) == 0;
  check(exited_ok, "real service shuts down cleanly on SIGTERM (exit 0)");
  ok = ok && exited_ok;

  std::printf("\n[CLI resource rejection diagnostics before ANE work]\n");
  const std::string scratch = work_dir + "/cli-scratch"; fs::create_directories(scratch);
  const std::string bad_magic = scratch + "/not-gguf.bin";
  { std::ofstream out(bad_magic, std::ios::binary); out << "not a gguf audio resource\n"; }
  const std::string trunc = scratch + "/truncated-audio.gguf";
  { std::ifstream in(audio_gguf, std::ios::binary); std::vector<char> head(1048576); in.read(head.data(), head.size());
    std::ofstream out(trunc, std::ios::binary); out.write(head.data(), in.gcount()); }
  auto expect_cli_reject = [&](const std::string &tag, const std::vector<std::string> &args, const std::vector<std::string> &needles) {
    CliResult r = run_cli(exe, args, work_dir, tag, 30);
    bool passed = !r.timed_out && r.exit_code == 1;
    for (const std::string &n : needles) passed = passed && contains(r.output, n);
    check(passed, "CLI reject " + tag + ": exit=" + std::to_string(r.exit_code) + " output=" + r.output.substr(0, 280));
    ok = ok && passed;
  };
  const std::string base_tail_cache = cache_dir;
  expect_cli_reject("missing-audio-path", {"-m", language_gguf, "-mm", scratch + "/missing-audio.gguf", "--cache-dir", base_tail_cache},
                    {"WeMM audio GGUF resource rejected", "cannot open model file"});
  expect_cli_reject("language-pack-as-audio-resource", {"-m", language_gguf, "-mm", language_gguf, "--cache-dir", base_tail_cache},
                    {"unsupported WeMM audio GGUF architecture", "general.architecture='qwen35'", "expected 'wemm_audio'"});
  expect_cli_reject("truncated-audio", {"-m", language_gguf, "-mm", trunc, "--cache-dir", base_tail_cache},
                    {"WeMM audio GGUF resource rejected", "exceeds file size"});
  expect_cli_reject("non-gguf-magic", {"-m", language_gguf, "-mm", bad_magic, "--cache-dir", base_tail_cache},
                    {"WeMM audio GGUF resource rejected", "bad magic"});

  std::printf("\n[text-only fallback without -mm: honest unavailable + explicit 501]\n");
  Service text_svc = spawn_service(exe, language_gguf, "", cache_dir, work_dir, 90);
  bool loading2 = false, loading_reject2 = false;
  bool text_ready = wait_ready(text_svc, 420, &loading2, &loading_reject2);
  check(text_ready, "text-only service without -mm reached /health 200; log=" + text_svc.log_path);
  if (text_ready) {
    const HttpResult tprops = http_request(text_svc.port, "GET", "/props", "");
    const HttpResult tmodels = http_request(text_svc.port, "GET", "/v1/models", "");
    bool text_caps_ok = false;
    try {
      const ghostane::Json p = ghostane::Json::parse(tprops.body);
      const ghostane::Json m = ghostane::Json::parse(tmodels.body);
      const auto &mods = p.at("modalities").as_array();
      const auto &mmods = m.at("data").as_array()[0].at("modalities").as_array();
      const ghostane::Json &towers = p.at("modality_towers");
      text_caps_ok = mods.size() == 1 && mods[0].as_string() == "text" && mmods.size() == 1 && mmods[0].as_string() == "text" &&
                     towers.at("vision").at("available").as_bool() == false && towers.at("audio").at("available").as_bool() == false &&
                     towers.at("vision").at("state").as_string() == "unavailable" && towers.at("audio").at("state").as_string() == "unavailable" &&
                     !p.contains("audio_resource");
    } catch (const std::exception &e) { std::printf("FAIL parsing text-only props: %s\n", e.what()); }
    check(text_caps_ok, "without -mm: modalities=[text] only, vision/audio unavailable, no audio_resource claimed");
    const HttpResult tt = http_request(text_svc.port, "POST", "/v1/embeddings", text_body);
    std::vector<double> before_values, fallback_values; int before_tokens = -1, fallback_tokens = -1;
    const bool before_ok = parse_embedding_values(text_before.body, &before_values, &before_tokens);
    const bool fallback_ok = tt.status == 200 && parse_embedding_values(tt.body, &fallback_values, &fallback_tokens);
    const double fallback_cos = before_ok && fallback_ok ? cosine(before_values, fallback_values) : -2.0;
    const bool text_fallback_ok = before_ok && fallback_ok && before_tokens == fallback_tokens && fallback_cos >= 0.9999;
    check(text_fallback_ok, "without -mm: text-only embedding stays HTTP 200 with same tokens/1024 finite vector, cosine=" +
                                std::to_string(fallback_cos) + " (byte_identical=" +
                                (tt.body == text_before.body ? "true" : "false") + ")");
    const HttpResult ta = http_request(text_svc.port, "POST", "/v1/embeddings", "{\"input\":{\"audio\":\"" + one_audio + "\"}}");
    check(ta.status == 501 && contains(ta.body, "audio input is not available") && contains(ta.body, "-mm/--mmproj"),
          "without -mm: audio request returns explicit HTTP 501 naming missing audio resource (-mm/--mmproj)");
    const bool tlog_ok = contains(read_file(text_svc.log_path), "wemm audio tower: state=unavailable available=no") &&
                         contains(read_file(text_svc.log_path), "no -mm/--mmproj <audio.gguf> resource was provided");
    check(tlog_ok, "without -mm: startup log reports honest audio unavailable reason mentioning -mm/--mmproj");
    ok = ok && text_caps_ok && text_fallback_ok &&
         ta.status == 501 && contains(ta.body, "audio input is not available") && contains(ta.body, "-mm/--mmproj") && tlog_ok;
  } else {
    std::printf("%s\n", read_file(text_svc.log_path).substr(0, 3000).c_str());
    ok = false;
  }
  stop_service(text_svc);
  const bool text_exited_ok = text_svc.exited && WIFEXITED(text_svc.exit_status) && WEXITSTATUS(text_svc.exit_status) == 0;
  check(text_exited_ok, "text-only fallback service shuts down cleanly on SIGTERM (exit 0)");
  ok = ok && text_exited_ok;
  if (!ok) std::printf("service log: %s\n", svc.log_path.c_str());
  else remove_tree(work_dir);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return (ok && g_failures == 0) ? 0 : 1;
}
