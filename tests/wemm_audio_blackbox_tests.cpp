// Black-box T41 acceptance tests for WeMM-Embedding-Omni-0.9B audio.
//
// Part A (offline segments): loads the read-only official checkpoint through
// the native C++ audio tower/tokenizer and checks Whisper log-mel features,
// official token ids/positions/standalone grouping, and Whisper+Q-Former+
// audio_proj embeddings against external official PyTorch FP32 references.
// Part B (real service): spawns the actual ghost-ane-embed process, drives
// /health, /props, /v1/models and POST /v1/embeddings for local-path and
// data-URI inputs, compares final 1024-d embeddings to official references,
// and checks explicit 400 rejections and recovery.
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "audio_decode.h"
#include "json.h"
#include "json_dom.h"
#include "wemm_audio.h"
#include "wemm_npz.h"
#include "wemm_tokenizer.h"

extern char **environ;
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

std::string base64_encode(const std::string &bytes) {
  static const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  std::size_t i = 0;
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
    const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16) |
                       (static_cast<unsigned char>(bytes[i + 1]) << 8);
    out.push_back(alphabet[(v >> 18) & 63]); out.push_back(alphabet[(v >> 12) & 63]);
    out.push_back(alphabet[(v >> 6) & 63]); out.push_back('=');
  }
  return out;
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
double cosine_rows(const float *a, const float *b, int rows, int cols) {
  double dot = 0, na = 0, nb = 0;
  for (int i = 0; i < rows * cols; ++i) { dot += double(a[i])*b[i]; na += double(a[i])*a[i]; nb += double(b[i])*b[i]; }
  return dot / std::sqrt(na * nb);
}
std::vector<double> float_vector(const std::vector<float> &v) {
  return std::vector<double>(v.begin(), v.end());
}

// -------------------------- Part A: offline segments -------------------------
bool run_offline_segments(const std::string &model_dir, const std::string &ref_dir,
                          const std::string &audio_dir) {
  std::printf("\n[offline: native features, grouping, template, positions, audio tower vs official]\n");
  std::string error;
  std::string presence_detail;
  check(ghostane::wemm_audio_weights_present(model_dir, &presence_detail),
        "audio weights present in read-only safetensors");
  std::shared_ptr<const ghostane::WemmAudioTower> tower = ghostane::WemmAudioTower::load(model_dir, &error);
  check(tower != nullptr && tower->load_info().available, "native audio tower loaded: " + error);
  if (!tower) return false;
  const ghostane::WemmAudioLoadInfo &li = tower->load_info();
  check(li.profile == "cpu-fp32" && li.compute_units == "cpu" && li.whisper_layers == 12 &&
            li.qformer_layers == 2 && li.weight_tensors == 244 && li.weight_bytes_fp32 == 431389696,
        "honest cpu-fp32 profile, 12 Whisper layers + 2 Q-Former layers, 244 FP32 tensors, 431389696 weight bytes");
  ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(model_dir + "/tokenizer.json");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  bool all_ok = true;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const std::string audio_path = audio_dir + "/" + c.at("audio").as_string();
    const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
    const auto &af_ref = npz.at("audio_features");
    const auto &ae_ref = npz.at("audio_embeds");
    const auto &final_ref = npz.at("final");
    const int chunks = c.at("audio_chunks").as_int();
    const int audio_tokens = c.at("audio_tokens").as_int();
    const int token_count = c.at("token_count").as_int();

    ghostane::DecodedAudio decoded;
    const bool decoded_ok = ghostane::decode_audio_source(audio_path, &decoded, &error);
    check(decoded_ok && decoded.source_kind == "path" &&
              static_cast<int>(decoded.samples.size()) == c.at("samples").as_int(),
          id + ": native AudioToolbox decode succeeds with official sample count " +
              std::to_string(c.at("samples").as_int()));
    all_ok = all_ok && decoded_ok;
    if (!decoded_ok) continue;

    ghostane::WemmAudioFeatures features;
    const bool features_ok = ghostane::prepare_wemm_audio_features(decoded, &features, &error);
    check(features_ok && features.chunks == chunks && features.audio_tokens == audio_tokens &&
              features.input_features.size() == af_ref.values.size(),
          id + ": native Whisper features shape [chunks=" + std::to_string(chunks) + ",80,3000] / " +
              std::to_string(audio_tokens) + " audio tokens");
    if (!features_ok) { all_ok = false; continue; }
    double af_cos = cosine_rows(features.input_features.data(), af_ref.values.data(), 1,
                                static_cast<int>(std::min(features.input_features.size(), af_ref.values.size())));
    double af_max_abs = 0.0;
    for (std::size_t i = 0; i < features.input_features.size() && i < af_ref.values.size(); ++i) {
      af_max_abs = std::max(af_max_abs, std::fabs(double(features.input_features[i]) - af_ref.values[i]));
    }
    const bool af_ok = features.input_features.size() == af_ref.values.size() && af_cos >= 0.999999 &&
                       af_max_abs <= 1e-3;
    check(af_ok, id + ": audio_features vs official FP32 cosine=" + std::to_string(af_cos) +
                     " max_abs=" + std::to_string(af_max_abs));
    all_ok = all_ok && af_ok;

    ghostane::WemmAudioGroups groups;
    check(ghostane::wemm_build_audio_groups(features.sample_count, features.chunks, &groups, &error),
          id + ": standalone audio grouping built");
    bool groups_ok = groups.group_tokens.size() == c.at("audio_group_tokens").as_array().size() &&
                     groups.timestamps.size() == c.at("audio_group_timestamps").as_array().size();
    for (std::size_t i = 0; groups_ok && i < groups.group_tokens.size(); ++i) {
      groups_ok = groups.group_tokens[i] == c.at("audio_group_tokens").as_array()[i].as_int() &&
                  std::fabs(groups.timestamps[i] - c.at("audio_group_timestamps").as_array()[i].as_number()) < 1e-12;
    }
    check(groups_ok, id + ": group tokens/timestamps match official processor (" +
                         std::to_string(groups.group_tokens.size()) + " groups, total " +
                         std::to_string(groups.audio_tokens) + " pads)");
    all_ok = all_ok && groups_ok;

    std::string before, after;
    const std::string canonical = c.at("canonical_text").as_string();
    check(ghostane::wemm_split_canonical_audio_prompt(canonical, &before, &after, &error),
          id + ": canonical prompt has exactly one <|audio|>");
    const std::string rendered = ghostane::wemm_render_audio_prompt(before, after, groups);
    std::vector<int> ids;
    check(tokenizer.encode_rendered_prompt(rendered, &ids, &error), id + ": rendered native audio template tokenizes");
    bool ids_equal = static_cast<int>(ids.size()) == token_count;
    for (std::size_t i = 0; ids_equal && i < ids.size(); ++i) {
      if (ids[i] != c.at("input_ids").as_array()[i].as_int()) ids_equal = false;
    }
    check(ids_equal && !ids.empty() && ids.back() == 248077,
          id + ": input_ids match official exactly (" + std::to_string(ids.size()) +
              " tokens, trailing <embedding>=248077, official input order)");
    all_ok = all_ok && ids_equal;

    std::vector<int> pt, ph, pw;
    check(ghostane::wemm_build_audio_position_ids(ids, audio_tokens, &pt, &ph, &pw, &error),
          id + ": sequential audio 3-D MRoPE positions built");
    bool pos_equal = static_cast<int>(pt.size()) == token_count &&
                     c.at("position_ids").as_array()[0].as_array().size() == static_cast<std::size_t>(token_count);
    for (std::size_t i = 0; pos_equal && i < pt.size(); ++i) {
      if (pt[i] != c.at("position_ids").as_array()[0].as_array()[i].as_int() ||
          ph[i] != c.at("position_ids").as_array()[1].as_array()[i].as_int() ||
          pw[i] != c.at("position_ids").as_array()[2].as_array()[i].as_int()) pos_equal = false;
    }
    check(pos_equal, id + ": T/H/W position ids match official processor [3,1,L]");
    all_ok = all_ok && pos_equal;

    std::vector<float> audio_embeds;
    ghostane::WemmAudioStats stats;
    const bool projected = tower->project(features, &audio_embeds, &stats, &error);
    check(projected && audio_embeds.size() == ae_ref.values.size() && stats.chunks == chunks &&
              stats.tokens == audio_tokens && stats.whisper_layers == 12 && stats.qformer_layers == 2 &&
              stats.mel_frames == 3000 && stats.windows == 150,
          id + ": CPU FP32 Whisper+Q-Former+audio_proj output shape matches official");
    if (!projected || audio_embeds.size() != ae_ref.values.size()) { all_ok = false; continue; }
    const double flat_cos = cosine_rows(audio_embeds.data(), ae_ref.values.data(), 1,
                                        static_cast<int>(audio_embeds.size()));
    double min_token_cos = 1.0, max_abs = 0.0;
    for (int r = 0; r < audio_tokens; ++r) {
      min_token_cos = std::min(min_token_cos, cosine_rows(audio_embeds.data() + std::size_t(r) * 1024,
                                                         ae_ref.values.data() + std::size_t(r) * 1024, 1, 1024));
    }
    for (std::size_t i = 0; i < audio_embeds.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(double(audio_embeds[i]) - ae_ref.values[i]));
    }
    const bool tower_ok = flat_cos >= 0.99999 && min_token_cos >= 0.9999 && max_abs <= 1e-3;
    check(tower_ok, id + ": audio_embeds vs official FP32 flat cosine=" + std::to_string(flat_cos) +
                        " token_min=" + std::to_string(min_token_cos) + " max_abs=" + std::to_string(max_abs));
    all_ok = all_ok && tower_ok;
    (void)final_ref;
    std::printf("     %s: stats conv=%.3f whisper=%.3f qformer=%.3f proj=%.3f forward=%.3f ms\n",
                id.c_str(), stats.conv_ms, stats.whisper_ms, stats.qformer_ms, stats.project_ms, stats.forward_ms);
  }
  return all_ok;
}

// -------------------------- Part B: real process ----------------------------
std::uint16_t reserve_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) { std::perror("bind"); std::exit(2); }
  socklen_t length = sizeof(addr);
  ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &length);
  const std::uint16_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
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
  sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    result.connected = true;
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (method == "POST") request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    request += "\r\n"; request += body;
    std::size_t sent = 0;
    while (sent < request.size()) {
      const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, 0);
      if (n <= 0) break;
      sent += static_cast<std::size_t>(n);
    }
    std::string raw; char buffer[8192];
    for (;;) {
      const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
      if (n <= 0) break;
      raw.append(buffer, static_cast<std::size_t>(n));
    }
    const std::size_t header_end = raw.find("\r\n\r\n");
    if (header_end != std::string::npos) {
      const std::string header = raw.substr(0, header_end);
      const std::size_t space = header.find(' ');
      if (header.rfind("HTTP/1.", 0) == 0 && space != std::string::npos) result.status = std::atoi(header.c_str() + space + 1);
      result.body = raw.substr(header_end + 4);
    }
  }
  ::close(fd);
  return result;
}

struct Service {
  pid_t pid = -1;
  std::uint16_t port = 0;
  std::string log_path;
  bool exited = false;
  int exit_status = -1;
};

Service spawn_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &work_dir, int attempt) {
  Service s;
  s.port = reserve_free_port();
  const std::string home = work_dir + "/home-" + std::to_string(attempt);
  remove_tree(home); fs::create_directories(home);
  s.log_path = work_dir + "/service-" + std::to_string(attempt) + ".log";
  const std::string out_path = work_dir + "/service-" + std::to_string(attempt) + ".stdout";
  // T54d: media towers are lazy by default; these per-modality regressions
  // explicitly preload them so startup/log assertions continue to cover the
  // preloaded-then-served path.
  std::vector<std::string> args = {exe, "-m", model_dir, "--preload-all", "--host", "127.0.0.1", "--port",
                                   std::to_string(s.port), "--cache-dir", cache_dir};
  const pid_t pid = ::fork();
  if (pid < 0) { std::perror("fork"); std::exit(2); }
  if (pid == 0) {
    ::unsetenv("GHOSTANE_ANE_LIBRARY_PATH");
    ::setenv("HOME", home.c_str(), 1);
    ::setenv("CFFIXED_USER_HOME", home.c_str(), 1);
    ::setenv("TMPDIR", home.c_str(), 1);
    const int out_fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    const int err_fd = ::open(s.log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (out_fd < 0 || err_fd < 0) ::_exit(126);
    ::dup2(out_fd, STDOUT_FILENO); ::dup2(err_fd, STDERR_FILENO); ::close(out_fd); ::close(err_fd);
    std::vector<char *> argv;
    for (std::string &a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    ::execv(exe.c_str(), argv.data());
    ::_exit(127);
  }
  s.pid = pid;
  return s;
}

void stop_service(Service &s) {
  if (s.pid <= 0 || s.exited) return;
  ::kill(s.pid, SIGTERM);
  for (int i = 0; i < 200; ++i) {
    int status = 0;
    const pid_t r = ::waitpid(s.pid, &status, WNOHANG);
    if (r == s.pid) { s.exited = true; s.exit_status = status; return; }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  ::kill(s.pid, SIGKILL);
  int status = 0;
  ::waitpid(s.pid, &status, 0);
  s.exited = true; s.exit_status = status;
}

bool write_silent_wav(const std::string &path, int seconds) {
  FILE *f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) return false;
  const std::uint32_t sr = 16000, data_bytes = sr * 2u * static_cast<std::uint32_t>(seconds);
  const std::uint32_t riff = 36u + data_bytes, fmt_size = 16, channels = 1, bits = 16;
  const std::uint16_t pcm = 1, block_align = 2;
  const std::uint32_t byte_rate = sr * 2u, chunk_size = data_bytes;
  const char riff_id[4] = {'R','I','F','F'}, wave_id[4] = {'W','A','V','E'}, fmt_id[4] = {'f','m','t',' '}, data_id[4] = {'d','a','t','a'};
  std::fwrite(riff_id, 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite(wave_id, 1, 4, f);
  std::fwrite(fmt_id, 1, 4, f); std::fwrite(&fmt_size, 4, 1, f); std::fwrite(&pcm, 2, 1, f);
  std::fwrite(&channels, 2, 1, f); std::fwrite(&sr, 4, 1, f); std::fwrite(&byte_rate, 4, 1, f);
  std::fwrite(&block_align, 2, 1, f); std::fwrite(&bits, 2, 1, f); std::fwrite(data_id, 1, 4, f);
  std::fwrite(&chunk_size, 4, 1, f);
  std::vector<char> zeros(65536, 0);
  std::uint32_t remaining = data_bytes;
  while (remaining > 0) {
    const std::size_t n = std::min<std::size_t>(remaining, zeros.size());
    std::fwrite(zeros.data(), 1, n, f);
    remaining -= static_cast<std::uint32_t>(n);
  }
  std::fclose(f);
  return true;
}

bool run_service_tests(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                       const std::string &audio_dir, const std::string &cache_dir_arg) {
  std::printf("\n[real service: audio modalities, path/data URI, cosine, rejections, recovery]\n");
  const std::string work_dir = make_temp_dir("ghostane-t41-bb");
  const std::string cache_dir = !cache_dir_arg.empty() ? cache_dir_arg : work_dir + "/cache";
  Service svc;
  std::string log;
  bool ready = false;
  bool saw_loading = false;
  bool checked_loading_reject = false;
  for (int attempt = 1; attempt <= 4 && !ready; ++attempt) {
    svc = spawn_service(exe, model_dir, cache_dir, work_dir, attempt);
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
      int status = 0;
      const pid_t r = ::waitpid(svc.pid, &status, WNOHANG);
      if (r == svc.pid) { svc.exited = true; svc.exit_status = status; break; }
      const HttpResult health = http_request(svc.port, "GET", "/health", "", 5);
      if (health.status == 503) {
        saw_loading = true;
        if (!checked_loading_reject) {
          const HttpResult pending = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":\"hello\"}", 5);
          check(pending.status == 503 && contains(pending.body, "loading"),
                "loading state rejects embeddings with HTTP 503 \"model is loading\"");
          checked_loading_reject = true;
        }
      }
      if (health.status == 200) { ready = true; break; }
      if (std::chrono::steady_clock::now() - start > std::chrono::seconds(280)) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (ready) break;
    stop_service(svc);
    log = read_file(svc.log_path);
    if (!contains(log, "no ANE resources") && !contains(log, "no ANE resources (transient")) break;
    std::printf("     retry start after transient shared ANE resource contention (attempt %d)\n", attempt);
    std::this_thread::sleep_for(std::chrono::seconds(2));
  }
  log = read_file(svc.log_path);
  check(ready, "real ghost-ane-embed process reached /health 200; log=" + svc.log_path);
  if (!ready) {
    std::printf("%s\n", log.substr(log.size() > 3000 ? log.size() - 3000 : 0).c_str());
    stop_service(svc); remove_tree(work_dir); return false;
  }
  check(saw_loading, "observed HTTP 503 loading state before ready");
  check(contains(log, "wemm audio tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu") &&
            contains(log, "modalities=[text,image,video,audio]") && contains(log, "text_trunk=device=privateANE+CPU"),
        "startup log honestly reports CPU FP32 audio tower and private ANE+CPU text trunk");
  bool service_ok = true;

  const HttpResult props = http_request(svc.port, "GET", "/props", "");
  const HttpResult models = http_request(svc.port, "GET", "/v1/models", "");
  const HttpResult props2 = http_request(svc.port, "GET", "/props", "");
  check(props.status == 200 && props.body == props2.body, "GET /props 200 and repeat deterministic");
  bool props_ok = false, models_ok = false;
  try {
    const ghostane::Json p = ghostane::Json::parse(props.body);
    const auto &mods = p.at("modalities").as_array();
    props_ok = p.at("id").as_string() == "wemm-embedding-omni-0.9b" && mods.size() == 4 &&
               mods[0].as_string() == "text" && mods[1].as_string() == "image" &&
               mods[2].as_string() == "video" && mods[3].as_string() == "audio" &&
               p.at("compute_units").as_string() == "privateANE+CPU";
    const ghostane::Json m = ghostane::Json::parse(models.body);
    const ghostane::Json &item = m.at("data").as_array()[0];
    models_ok = item.at("modalities").as_array().size() == 4 &&
                item.at("modalities").as_array()[0].as_string() == "text" &&
                item.at("modalities").as_array()[1].as_string() == "image" &&
                item.at("modalities").as_array()[2].as_string() == "video" &&
                item.at("modalities").as_array()[3].as_string() == "audio";
  } catch (const std::exception &e) { std::printf("FAIL parsing /props or /v1/models: %s\n", e.what()); }
  check(props_ok, "/props declares modalities [text,image,video,audio] for audio-bearing checkpoint");
  check(models_ok && models.status == 200, "/v1/models declares modalities [text,image,video,audio]");
  service_ok = service_ok && props_ok && models_ok;

  const std::string text_body = "{\"input\":\"hello\"}";
  const HttpResult text_before = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_before.status == 200 && contains(text_before.body, "\"embedding\""), "T23 text-only request remains HTTP 200");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  auto resolve_request = [&](const ghostane::Json &value, bool data_uri, auto &&self) -> ghostane::Json {
    if (value.is_object()) {
      ghostane::Json out = ghostane::Json::object();
      for (const auto &entry : value.as_object()) {
        if (entry.first == "audio" && entry.second.is_string()) {
          const std::string name = entry.second.as_string();
          if (name.rfind("data:", 0) == 0 || name.rfind("http", 0) == 0) out.set(entry.first, ghostane::Json(name));
          else if (data_uri) {
            const std::string bytes = read_file(audio_dir + "/" + name);
            out.set(entry.first, ghostane::Json("data:audio/wav;base64," + base64_encode(bytes)));
          } else out.set(entry.first, ghostane::Json(audio_dir + "/" + name));
        } else out.set(entry.first, self(entry.second, data_uri, self));
      }
      return out;
    }
    if (value.is_array()) {
      ghostane::Json out = ghostane::Json::array();
      for (const ghostane::Json &item : value.as_array()) out.push(self(item, data_uri, self));
      return out;
    }
    return value;
  };
  std::string first_local_body;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    ghostane::Json request = ghostane::Json::object();
    request.set("input", resolve_request(c.at("http_input"), false, resolve_request));
    const HttpResult local = http_request(svc.port, "POST", "/v1/embeddings", request.dump(-1));
    bool decoded_ok = false;
    double cos_final = -2.0, norm = 0.0, max_abs = 0.0;
    if (local.status == 200) {
      try {
        const ghostane::Json r = ghostane::Json::parse(local.body);
        const auto &emb = r.at("data").as_array()[0].at("embedding").as_array();
        std::vector<double> values;
        for (const ghostane::Json &x : emb) values.push_back(x.as_number());
        const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
        const std::vector<double> ref = float_vector(npz.at("final").values);
        cos_final = cosine(values, ref);
        norm = l2_norm(values);
        double finite = 1.0;
        for (double v : values) if (!std::isfinite(v)) finite = 0.0;
        decoded_ok = finite == 1.0 && values.size() == 1024 &&
                     r.at("usage").at("prompt_tokens").as_int() == c.at("token_count").as_int() &&
                     r.at("data").as_array()[0].at("index").as_int() == 0 &&
                     r.at("object").as_string() == "list";
        for (std::size_t i = 0; i < values.size() && i < ref.size(); ++i) max_abs = std::max(max_abs, std::fabs(values[i] - ref[i]));
      } catch (const std::exception &e) { std::printf("FAIL parsing response for %s: %s\n", id.c_str(), e.what()); }
    }
    const bool pass = decoded_ok && cos_final >= 0.999 && std::fabs(norm - 1.0) <= 0.005;
    check(pass, id + ": local path HTTP 200, tokens=" + std::to_string(c.at("token_count").as_int()) +
                    " dim=1024 finite, L2 norm=" + std::to_string(norm) + ", cosine_vs_official=" +
                    std::to_string(cos_final) + ", max_abs=" + std::to_string(max_abs));
    service_ok = service_ok && pass;
    if (first_local_body.empty()) first_local_body = local.body;
    ghostane::Json data_request = ghostane::Json::object();
    data_request.set("input", resolve_request(c.at("http_input"), true, resolve_request));
    const HttpResult via_data = http_request(svc.port, "POST", "/v1/embeddings", data_request.dump(-1));
    check(via_data.status == 200 && via_data.body == local.body,
          id + ": data:audio/wav;base64 URI returns byte-identical response to local path");
    service_ok = service_ok && via_data.status == 200 && via_data.body == local.body;
  }

  const std::string corrupt_path = work_dir + "/corrupt_audio.wav";
  { std::ofstream out(corrupt_path, std::ios::binary); out << "not a valid audio file"; }
  const std::string long_path = work_dir + "/too_long_361s.wav";
  write_silent_wav(long_path, 361);
  const std::string one_audio = audio_dir + "/tone440_0.8s.wav";
  const std::string one_image = audio_dir + "/../../wemm_vision_reference/images/square_gradient_96x96.png";
  std::vector<std::pair<std::string, HttpResult>> rejected;
  auto expect_reject = [&](const std::string &name, const std::string &body, int status,
                           const std::vector<std::string> &needles) {
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body);
    bool ok = r.status == status;
    for (const std::string &n : needles) ok = ok && contains(r.body, n);
    check(ok, "reject " + name + ": HTTP " + std::to_string(r.status) + " body=" + r.body.substr(0, 220));
    rejected.emplace_back(name, r);
  };
  expect_reject("remote-http", "{\"input\":{\"audio\":\"http://example.com/a.wav\"}}", 400, {"remote", "never downloads"});
  expect_reject("remote-https", "{\"input\":{\"audio\":\"https://example.com/a.wav\"}}", 400, {"remote", "never downloads"});
  expect_reject("missing-local-file", "{\"input\":{\"audio\":\"/definitely/missing/t41.wav\"}}", 400, {"not found"});
  expect_reject("corrupt-local-file", "{\"input\":{\"audio\":\"" + corrupt_path + "\"}}", 400, {"audio input rejected"});
  expect_reject("corrupt-data-uri", "{\"input\":{\"audio\":\"data:audio/wav;base64,bm90IGFuIGF1ZGlv\"}}", 400, {"audio input rejected"});
  expect_reject("unsupported-uri-scheme", "{\"input\":{\"audio\":\"file:///tmp/t41.wav\"}}", 400, {"scheme"});
  expect_reject("multiple-audio", "{\"input\":{\"audio\":[\"" + one_audio + "\",\"" + one_audio + "\"]}}", 400, {"multiple audio"});
  // T43b lifted the single-modality limitations: image+audio objects/arrays are
  // now interleaved Omni samples covered by wemm_interleave_blackbox_tests; the
  // array-valued single field above remains rejected. Video+audio mixing
  // remains an explicit 400 (audio-track joint video encoding is T43a).
  expect_reject("video-and-audio-mixed", "{\"input\":{\"video\":\"/tmp/t41.mp4\",\"audio\":\"" + one_audio + "\"}}", 400, {"audio", "video"});
  (void)one_image;
  expect_reject("too-long-over-360s", "{\"input\":{\"audio\":\"" + long_path + "\"}}", 400, {"360"});
  const std::string first_request = ghostane::Json::parse("{\"input\":" + resolve_request(manifest.at("cases").as_array()[0].at("http_input"), false, resolve_request).dump(-1) + "}").dump(-1);
  const HttpResult recovered = http_request(svc.port, "POST", "/v1/embeddings", first_request);
  check(recovered.status == 200 && recovered.body == first_local_body,
        "after all rejections, valid first audio request returns HTTP 200 byte-identical vector (recovery)");
  const HttpResult text_after = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_after.status == 200 && text_after.body == text_before.body,
        "text-only request after audio requests and rejections is byte-identical to before");
  service_ok = service_ok && recovered.status == 200 && recovered.body == first_local_body &&
               text_after.status == 200 && text_after.body == text_before.body;

  stop_service(svc);
  const bool exited_ok = svc.exited && WIFEXITED(svc.exit_status) && WEXITSTATUS(svc.exit_status) == 0;
  check(exited_ok, "real service shuts down cleanly on SIGTERM (exit 0)");
  service_ok = service_ok && exited_ok;
  if (!service_ok) std::printf("service log: %s\n", svc.log_path.c_str());
  else remove_tree(work_dir);
  return service_ok;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: wemm_audio_blackbox_tests <ghost-ane-embed> <model-dir> <reference-dir> <audio-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1], model_dir = argv[2], ref_dir = argv[3], audio_dir = argv[4];
  const std::string cache_dir = argc > 5 ? argv[5] : "";
  std::error_code ec;
  if (!fs::is_regular_file(exe, ec) || !fs::is_directory(model_dir, ec) ||
      !fs::is_regular_file(ref_dir + "/manifest.json", ec)) {
    std::printf("SKIP: executable/model/audio reference artifacts not present\n");
    return 77;
  }
  bool ok = run_offline_segments(model_dir, ref_dir, audio_dir);
  // Developer shortcut for offline feature/template/tower checks without ANE.
  const char *offline_only = std::getenv("GHOSTANE_WEMM_AUDIO_OFFLINE_ONLY");
  if (offline_only == nullptr || offline_only[0] != '1') {
    ok = run_service_tests(exe, model_dir, ref_dir, audio_dir, cache_dir) && ok;
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return (ok && g_failures == 0) ? 0 : 1;
}
