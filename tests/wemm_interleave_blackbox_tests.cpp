// Black-box T43b acceptance tests for WeMM-Embedding-Omni-0.9B image/audio/text
// interleaving.
// Part A (offline segments): native tokenization/template/positions and native
// concatenated audio features against external official PyTorch FP32
// references. Part B (real service): spawns ghost-ane-embed, drives /health,
// /props, /v1/models and POST /v1/embeddings for ordered flat parts, messages
// content parts, nested message batches, path/data URI, MRL, rejections and
// recovery. No Python is imported or executed by this test or by the engine.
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
#include "image_decode.h"
#include "json.h"
#include "json_dom.h"
#include "wemm_audio.h"
#include "wemm_interleave.h"
#include "wemm_npz.h"
#include "wemm_tokenizer.h"
#include "wemm_vision.h"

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
double cosine(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
double cosine_floats(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
double l2_norm(const std::vector<double> &v) { double s = 0; for (double x : v) s += x * x; return std::sqrt(s); }
std::vector<double> float_vector(const std::vector<float> &v) { return std::vector<double>(v.begin(), v.end()); }

// -------------------------- Part A: offline segments -------------------------
bool run_offline_segments(const std::string &model_dir, const std::string &ref_dir,
                          const std::string &images_dir, const std::string &audio_dir) {
  std::printf("\n[offline: native interleaved prompt, input_ids, positions, audio features vs official]\n");
  std::string error;
  ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(model_dir + "/tokenizer.json");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  bool all_ok = true;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const std::string canonical = c.at("canonical_text").as_string();
    const auto &media_json = c.at("media").as_array();
    std::vector<ghostane::WemmInterleaveMedia> media;
    std::vector<std::string> sources;
    bool has_image = false;
    for (const ghostane::Json &m : media_json) {
      const std::string kind = m.at("type").as_string();
      const std::string file = m.at("file").as_string();
      const std::string source = (kind == "image" ? images_dir : audio_dir) + "/" + file;
      sources.push_back(source);
      if (kind == "image") { media.push_back({ghostane::WemmInterleaveMediaKind::kImage, source}); has_image = true; }
      else { media.push_back({ghostane::WemmInterleaveMediaKind::kAudio, source}); }
    }
    std::vector<ghostane::WemmInterleaveToken> tokens;
    std::vector<int> image_tokens;
    std::vector<std::vector<int>> image_grids;
    std::vector<std::string> audio_blocks;
    std::vector<float> native_audio_features;
    std::vector<int> native_audio_tokens;
    bool media_ok = true;
    if (!ghostane::wemm_parse_interleaved_prompt(canonical, media, &tokens, &error)) {
      media_ok = false;
    }
    for (const std::string &source : sources) {
      if (!media_ok) break;
      const bool is_image = source.find(".png") != std::string::npos || source.find(".jpg") != std::string::npos ||
                             source.find(".webp") != std::string::npos;
      if (is_image) {
        ghostane::DecodedImage decoded;
        ghostane::WemmImagePreprocessInfo prepared;
        if (!ghostane::decode_image_source(source, &decoded, &error) ||
            !ghostane::prepare_wemm_vision_inputs(decoded, &prepared, &error)) {
          std::printf("FAIL %s: native image decode/preprocess: %s\n", id.c_str(), error.c_str());
          media_ok = false; break;
        }
        image_tokens.push_back(prepared.merged_tokens);
        image_grids.push_back({prepared.grid_t, prepared.grid_h, prepared.grid_w});
      } else {
        ghostane::DecodedAudio decoded;
        ghostane::WemmAudioFeatures features;
        if (!ghostane::decode_audio_source(source, &decoded, &error) ||
            !ghostane::prepare_wemm_audio_features(decoded, &features, &error)) {
          std::printf("FAIL %s: native audio decode/features: %s\n", id.c_str(), error.c_str());
          media_ok = false; break;
        }
        if (!has_image) {
          ghostane::WemmAudioGroups groups;
          if (!ghostane::wemm_build_audio_groups(features.sample_count, features.chunks, &groups, &error)) {
            media_ok = false; break;
          }
          audio_blocks.push_back(ghostane::wemm_audio_prompt_block(groups));
        } else {
          audio_blocks.push_back(ghostane::wemm_audio_mixed_prompt_block(features.audio_tokens));
        }
        native_audio_tokens.push_back(features.audio_tokens);
        native_audio_features.insert(native_audio_features.end(), features.input_features.begin(),
                                     features.input_features.end());
      }
    }
    check(media_ok, id + ": native parse + media preprocessing succeeded: " + error);
    if (!media_ok) { all_ok = false; continue; }
    std::string rendered;
    const bool render_ok = ghostane::wemm_render_interleaved_prompt(tokens, image_tokens, audio_blocks, &rendered, &error);
    std::vector<int> ids;
    const bool tokenized = render_ok && tokenizer.encode_rendered_prompt(rendered, &ids, &error);
    bool ids_equal = tokenized && static_cast<int>(ids.size()) == c.at("token_count").as_int();
    for (std::size_t i = 0; ids_equal && i < ids.size(); ++i) {
      if (ids[i] != c.at("input_ids").as_array()[i].as_int()) ids_equal = false;
    }
    check(ids_equal && !ids.empty() && ids.back() == 248077,
          id + ": native interleaved input_ids match official exactly (" + std::to_string(ids.size()) +
              " tokens, trailing <embedding>=248077)");
    all_ok = all_ok && ids_equal;
    std::vector<int> pt, ph, pw;
    const bool pos_ok = ghostane::wemm_build_interleaved_position_ids(ids, image_grids, &pt, &ph, &pw, &error);
    bool pos_equal = pos_ok && static_cast<int>(pt.size()) == c.at("token_count").as_int();
    for (std::size_t i = 0; pos_equal && i < pt.size(); ++i) {
      if (pt[i] != c.at("position_ids").as_array()[0].as_array()[i].as_int() ||
          ph[i] != c.at("position_ids").as_array()[1].as_array()[i].as_int() ||
          pw[i] != c.at("position_ids").as_array()[2].as_array()[i].as_int()) pos_equal = false;
    }
    check(pos_equal, id + ": native T/H/W MRoPE positions match official [3,1,L] (per-image grids + sequential audio)");
    all_ok = all_ok && pos_equal;
    bool grid_ok = image_grids.size() == c.at("image_grid_thw").as_array().size() &&
                   native_audio_tokens == [&] {
                     std::vector<int> out;
                     for (const ghostane::Json &l : c.at("audio_lengths").as_array()) out.push_back(l.as_int());
                     return out;
                   }();
    for (std::size_t i = 0; grid_ok && i < image_grids.size(); ++i) {
      for (int k = 0; k < 3; ++k) grid_ok = grid_ok && image_grids[i][k] == c.at("image_grid_thw").as_array()[i].as_array()[k].as_int();
    }
    check(grid_ok, id + ": native image grids / audio token lengths match official processor");
    all_ok = all_ok && grid_ok;
    if (!native_audio_features.empty()) {
      const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
      const std::vector<float> &ref = npz.at("audio_features").values;
      double max_abs = 0.0;
      for (std::size_t i = 0; i < native_audio_features.size() && i < ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(double(native_audio_features[i]) - ref[i]));
      }
      const double cos = cosine_floats(native_audio_features, ref);
      const bool ok = native_audio_features.size() == ref.size() && cos >= 0.999999 && max_abs <= 1e-3;
      check(ok, id + ": native concatenated Whisper features vs official FP32 cosine=" + std::to_string(cos) +
                    " max_abs=" + std::to_string(max_abs) + " elements=" + std::to_string(native_audio_features.size()));
      all_ok = all_ok && ok;
    }
  }
  // Reference sanity: swapped cases must point at different official vectors.
  auto load_final = [&](const std::string &file) {
    const auto npz = ghostane::read_npz(ref_dir + "/" + file);
    return float_vector(npz.at("final").values);
  };
  const double swap_cos = cosine(load_final("interleave-multi-ab.npz"), load_final("interleave-multi-swap-images.npz"));
  const double swap_audio_cos = cosine(load_final("interleave-multi-ab.npz"), load_final("interleave-multi-swap-audios.npz"));
  check(swap_cos < 0.999 && swap_audio_cos < 0.999,
        "official references for swapped images and swapped audios are distinct (cos " +
            std::to_string(swap_cos) + " / " + std::to_string(swap_audio_cos) + ")");
  return all_ok;
}

// -------------------------- Part B: real service ----------------------------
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
std::string mime_for(const std::string &file) {
  auto ends = [&](const char *suffix) {
    const std::string s(suffix);
    return file.size() >= s.size() && file.compare(file.size() - s.size(), s.size(), s) == 0;
  };
  if (ends(".png")) return "image/png";
  if (ends(".jpg") || ends(".jpeg")) return "image/jpeg";
  if (ends(".webp")) return "image/webp";
  return "audio/wav";
}

bool run_service_tests(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                       const std::string &images_dir, const std::string &audio_dir, const std::string &cache_dir_arg) {
  std::printf("\n[real service: interleaved image/audio/text cases, messages, nested batches, MRL, rejections]\n");
  const std::string work_dir = make_temp_dir("ghostane-t43b-bb");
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
  check(contains(log, "wemm vision tower: state=loaded available=yes") &&
            contains(log, "wemm audio tower: state=loaded available=yes") &&
            contains(log, "text_trunk=device=privateANE+CPU"),
        "startup log reports loaded CPU FP32 vision/audio towers and private ANE+CPU text trunk");
  bool service_ok = true;
  const HttpResult props = http_request(svc.port, "GET", "/props", "");
  bool props_ok = false;
  try {
    const ghostane::Json p = ghostane::Json::parse(props.body);
    const auto &mods = p.at("modalities").as_array();
    props_ok = props.status == 200 && p.at("id").as_string() == "wemm-embedding-omni-0.9b" && mods.size() == 4 &&
               mods[0].as_string() == "text" && mods[1].as_string() == "image" &&
               mods[2].as_string() == "video" && mods[3].as_string() == "audio" &&
               p.at("compute_units").as_string() == "privateANE+CPU";
  } catch (const std::exception &e) { std::printf("FAIL parsing /props: %s\n", e.what()); }
  check(props_ok, "/props declares modalities [text,image,video,audio] and privateANE+CPU");
  service_ok = service_ok && props_ok;

  const std::string text_body = "{\"input\":\"hello\"}";
  const HttpResult text_before = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_before.status == 200 && contains(text_before.body, "\"embedding\""),
        "T23 text-only request remains HTTP 200 before interleaved requests");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  auto find_case = [&](const std::string &id) -> const ghostane::Json * {
    for (const ghostane::Json &c : manifest.at("cases").as_array()) if (c.at("id").as_string() == id) return &c;
    return nullptr;
  };
  auto source_for_media = [&](const ghostane::Json &m, bool data_uri) -> std::string {
    const std::string kind = m.at("type").as_string();
    const std::string file = m.at("file").as_string();
    const std::string full = (kind == "image" ? images_dir : audio_dir) + "/" + file;
    if (!data_uri) return full;
    if (kind == "image") return "data:" + mime_for(file) + ";base64," + base64_encode(read_file(full));
    return "data:audio/wav;base64," + base64_encode(read_file(full));
  };
  // Resolves one manifest ordered-part template into a concrete HTTP input
  // value for path or data-URI mode.
  auto resolve_template = [&](const ghostane::Json &c, bool data_uri) -> ghostane::Json {
    const ghostane::Json &tmpl = c.at("http_input_template");
    if (tmpl.is_string()) return tmpl;
    const auto &media = c.at("media").as_array();
    std::size_t cursor = 0;
    ghostane::Json out = ghostane::Json::array();
    for (const ghostane::Json &part : tmpl.as_array()) {
      ghostane::Json clean = ghostane::Json::object();
      for (const auto &entry : part.as_object()) {
        if ((entry.first == "image" || entry.first == "audio") && entry.second.is_string() &&
            entry.second.as_string() == "__MEDIA__") {
          if (cursor >= media.size()) { std::printf("FAIL template media cursor overflow\n"); cursor = media.size(); break; }
          clean.set(entry.first, ghostane::Json(source_for_media(media[cursor], data_uri)));
          ++cursor;
        } else {
          clean.set(entry.first, entry.second);
        }
      }
      out.push(clean);
    }
    return out;
  };
  auto build_request = [&](const ghostane::Json &c, bool data_uri, int dimensions = 0) {
    ghostane::Json body = ghostane::Json::object();
    body.set("input", resolve_template(c, data_uri));
    if (dimensions > 0) body.set("dimensions", ghostane::Json(dimensions));
    return body.dump(-1);
  };
  // Converts ordered flat parts into one ordered messages content array.
  // openai_audio encodes WAV bytes as OpenAI input_audio data+format;
  // openai_image uses image_url object; otherwise model-native part fields.
  auto build_messages_group = [&](const ghostane::Json &c, bool openai_audio, bool openai_image) -> ghostane::Json {
    ghostane::Json content = ghostane::Json::array();
    const ghostane::Json &tmpl = c.at("http_input_template");
    const auto &media = c.at("media").as_array();
    std::size_t cursor = 0;
    for (const ghostane::Json &part : tmpl.as_array()) {
      const bool has_text = part.contains("text");
      ghostane::Json item = ghostane::Json::object();
      if (has_text) {
        item.set("type", ghostane::Json("text"));
        item.set("text", part.at("text"));
      } else if (part.contains("image")) {
        if (cursor >= media.size()) { std::printf("FAIL messages template media overflow\n"); break; }
        const std::string source = source_for_media(media[cursor], true);
        if (openai_image) {
          item.set("type", ghostane::Json("image_url"));
          ghostane::Json url = ghostane::Json::object();
          url.set("url", ghostane::Json(source));
          item.set("image_url", url);
        } else {
          item.set("type", ghostane::Json("image"));
          item.set("image", ghostane::Json(source));
        }
        ++cursor;
      } else if (part.contains("audio")) {
        if (cursor >= media.size()) { std::printf("FAIL messages template media overflow\n"); break; }
        const ghostane::Json &m = media[cursor];
        if (openai_audio) {
          const std::string bytes = read_file(audio_dir + "/" + m.at("file").as_string());
          item.set("type", ghostane::Json("input_audio"));
          ghostane::Json payload = ghostane::Json::object();
          payload.set("data", ghostane::Json(base64_encode(bytes)));
          payload.set("format", ghostane::Json("wav"));
          item.set("input_audio", payload);
        } else {
          item.set("type", ghostane::Json("audio"));
          item.set("audio", ghostane::Json(source_for_media(m, true)));
        }
        ++cursor;
      }
      content.push(item);
    }
    ghostane::Json message = ghostane::Json::object();
    message.set("role", ghostane::Json("user"));
    message.set("content", content);
    ghostane::Json group = ghostane::Json::array();
    group.push(message);
    return group;
  };
  auto cosine_to_case = [&](const std::vector<double> &values, const ghostane::Json &c) -> double {
    const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
    return cosine(values, float_vector(npz.at("final").values));
  };

  std::string first_local_body;
  std::string body_by_case_id[8];
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const std::string body = build_request(c, false);
    const HttpResult local = http_request(svc.port, "POST", "/v1/embeddings", body);
    const std::string body_uri = build_request(c, true);
    const HttpResult via_uri = http_request(svc.port, "POST", "/v1/embeddings", body_uri);
    bool fields_ok = false;
    double cos_final = -2.0, norm = 0.0, max_abs = 0.0;
    if (local.status == 200 && via_uri.status == 200) {
      try {
        const ghostane::Json r = ghostane::Json::parse(local.body);
        const auto &items = r.at("data").as_array();
        const auto &emb = items[0].at("embedding").as_array();
        std::vector<double> values;
        double finite = 1.0;
        for (const ghostane::Json &x : emb) { values.push_back(x.as_number()); if (!std::isfinite(x.as_number())) finite = 0.0; }
        const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
        const std::vector<double> ref = float_vector(npz.at("final").values);
        cos_final = cosine(values, ref);
        norm = l2_norm(values);
        for (std::size_t i = 0; i < values.size() && i < ref.size(); ++i) max_abs = std::max(max_abs, std::fabs(values[i] - ref[i]));
        fields_ok = finite == 1.0 && values.size() == 1024 && items.size() == 1 &&
                    items[0].at("index").as_int() == 0 && r.at("object").as_string() == "list" &&
                    r.at("usage").at("prompt_tokens").as_int() == c.at("token_count").as_int() &&
                    r.at("usage").at("total_tokens").as_int() == c.at("token_count").as_int();
      } catch (const std::exception &e) { std::printf("FAIL parsing response for %s: %s\n", id.c_str(), e.what()); }
    }
    const bool pass = fields_ok && cos_final >= 0.999 && std::fabs(norm - 1.0) <= 0.005 && local.body == via_uri.body;
    check(pass, id + ": local path HTTP 200 tokens=" + std::to_string(c.at("token_count").as_int()) +
                    " dim=1024 finite, L2 norm=" + std::to_string(norm) + ", cosine_vs_official=" +
                    std::to_string(cos_final) + ", max_abs=" + std::to_string(max_abs) +
                    ", path==data_uri:" + (local.body == via_uri.body ? "true" : "false"));
    service_ok = service_ok && pass;
    if (first_local_body.empty()) first_local_body = local.body;
    body_by_case_id[static_cast<std::size_t>(&c - &manifest.at("cases").as_array()[0])] = local.body;
  }
  auto body_for = [&](const std::string &id) -> std::string {
    for (std::size_t i = 0; i < manifest.at("cases").as_array().size(); ++i) {
      if (manifest.at("cases").as_array()[i].at("id").as_string() == id) return body_by_case_id[i];
    }
    return {};
  };
  const ghostane::Json *case1 = find_case("interleave-image-text-audio");
  const ghostane::Json *case2 = find_case("interleave-audio-text-image");
  const ghostane::Json *case3 = find_case("interleave-multi-ab");
  const ghostane::Json *case4 = find_case("interleave-multi-swap-images");
  const ghostane::Json *case5 = find_case("interleave-multi-swap-audios");
  const ghostane::Json *text_case = find_case("text-plain-group");
  if (case1 == nullptr || case2 == nullptr || case3 == nullptr || case4 == nullptr || case5 == nullptr || text_case == nullptr) {
    check(false, "manifest missing expected interleave cases");
    stop_service(svc); remove_tree(work_dir); return false;
  }

  // Messages single group: native audio parts must match the flat ordered-part response byte-identically.
  {
    ghostane::Json body = ghostane::Json::object();
    ghostane::Json groups = ghostane::Json::array(); groups.push(build_messages_group(*case1, false, false));
    body.set("messages", groups);
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body.dump(-1));
    check(r.status == 200 && r.body == body_for("interleave-image-text-audio"),
          "messages text+image+text+audio+text group returns the same vector/body as flat ordered parts (HTTP " + std::to_string(r.status) + ")");
    service_ok = service_ok && r.status == 200 && r.body == body_for("interleave-image-text-audio");
  }
  // OpenAI-style messages: input_audio data+format and image_url data URI on the swapped case.
  {
    ghostane::Json body = ghostane::Json::object();
    ghostane::Json groups = ghostane::Json::array(); groups.push(build_messages_group(*case2, true, true));
    body.set("messages", groups);
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body.dump(-1));
    check(r.status == 200 && r.body == body_for("interleave-audio-text-image"),
          "OpenAI input_audio(data+format)+image_url messages group matches swapped flat reference byte-identically (HTTP " + std::to_string(r.status) + ")");
    service_ok = service_ok && r.status == 200 && r.body == body_for("interleave-audio-text-image");
  }
  // Nested messages batch: [interleave case1, plain text, swapped case2] -> 3 indexed vectors.
  {
    ghostane::Json body = ghostane::Json::object();
    ghostane::Json outer = ghostane::Json::array();
    outer.push(build_messages_group(*case1, false, false));
    ghostane::Json text_group = ghostane::Json::array();
    ghostane::Json text_msg = ghostane::Json::object(); text_msg.set("role", ghostane::Json("user"));
    text_msg.set("content", text_case->at("canonical_text")); text_group.push(text_msg);
    outer.push(text_group);
    outer.push(build_messages_group(*case2, false, false));
    body.set("messages", outer);
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body.dump(-1));
    bool ok = r.status == 200;
    std::string detail = "HTTP " + std::to_string(r.status);
    if (ok) {
      try {
        const ghostane::Json parsed = ghostane::Json::parse(r.body);
        const auto &items = parsed.at("data").as_array();
        const ghostane::Json *refs[] = {case1, text_case, case2};
        ok = items.size() == 3;
        const std::string ind_ids[] = {"interleave-image-text-audio", "text-plain-group", "interleave-audio-text-image"};
        std::int64_t expected_tokens = 0;
        double cos_min = 1.0;
        for (std::size_t g = 0; g < 3 && ok; ++g) {
          expected_tokens += refs[g]->at("token_count").as_int();
          std::vector<double> values;
          for (const ghostane::Json &x : items[g].at("embedding").as_array()) values.push_back(x.as_number());
          const double c = cosine_to_case(values, *refs[g]);
          cos_min = std::min(cos_min, c);
          const double n = l2_norm(values);
          const std::vector<double> single = [&] { std::vector<double> v; const std::string &b = body_for(ind_ids[g]);
            const ghostane::Json parsed_single = ghostane::Json::parse(b);
            for (const ghostane::Json &x : parsed_single.at("data").as_array()[0].at("embedding").as_array()) v.push_back(x.as_number()); return v; }();
          double max_diff = 0.0;
          for (std::size_t i = 0; i < values.size() && i < single.size(); ++i) max_diff = std::max(max_diff, std::fabs(values[i] - single[i]));
          ok = ok && items[g].at("index").as_int() == static_cast<long long>(g) && values.size() == 1024 &&
               std::isfinite(n) && std::fabs(n - 1.0) <= 0.005 && c >= 0.999 && max_diff <= 1e-6;
          detail += " g" + std::to_string(g) + "_cos=" + std::to_string(c) + "_maxdiff=" + std::to_string(max_diff);
        }
        ok = ok && parsed.at("usage").at("prompt_tokens").as_int() == expected_tokens &&
             parsed.at("usage").at("total_tokens").as_int() == expected_tokens;
        detail += " tokens=" + std::to_string(expected_tokens);
      } catch (const std::exception &e) { ok = false; detail += std::string(" parse error ") + e.what(); }
    }
    check(ok, "nested messages batch returns 3 vectors in order (interleaved, text-only, swapped), each matching its own reference and single request: " + detail);
    service_ok = service_ok && ok;
  }
  // Nested batch with standalone multi-audio group and text group.
  if (const ghostane::Json *aud_case = find_case("interleave-two-audios-standalone")) {
    ghostane::Json body = ghostane::Json::object();
    ghostane::Json outer = ghostane::Json::array();
    outer.push(build_messages_group(*aud_case, false, false));
    ghostane::Json text_group2 = ghostane::Json::array();
    ghostane::Json text_msg2 = ghostane::Json::object(); text_msg2.set("role", ghostane::Json("user"));
    text_msg2.set("content", text_case->at("canonical_text")); text_group2.push(text_msg2);
    outer.push(text_group2);
    body.set("messages", outer);
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body.dump(-1));
    bool ok = r.status == 200;
    if (ok) {
      try {
        const ghostane::Json parsed = ghostane::Json::parse(r.body);
        const auto &items = parsed.at("data").as_array();
        std::vector<double> v0, v1;
        for (const ghostane::Json &x : items[0].at("embedding").as_array()) v0.push_back(x.as_number());
        for (const ghostane::Json &x : items[1].at("embedding").as_array()) v1.push_back(x.as_number());
        ok = items.size() == 2 && items[0].at("index").as_int() == 0 && items[1].at("index").as_int() == 1 &&
             cosine_to_case(v0, *aud_case) >= 0.999 && cosine_to_case(v1, *text_case) >= 0.999 &&
             parsed.at("usage").at("prompt_tokens").as_int() ==
                 aud_case->at("token_count").as_int() + text_case->at("token_count").as_int();
      } catch (const std::exception &) { ok = false; }
    }
    check(ok, "nested messages batch groups a standalone two-audio sample and a text sample, one vector each (HTTP " + std::to_string(r.status) + ")");
    service_ok = service_ok && ok;
  }

  // MRL dimensions on the first interleaved image+audio case.
  {
    const std::vector<int> dims = {64, 128, 256, 512, 1024};
    const auto npz = ghostane::read_npz(ref_dir + "/" + case1->at("vector_file").as_string());
    const std::vector<double> official = float_vector(npz.at("final").values);
    for (const int dim : dims) {
      const std::string body = build_request(*case1, false, dim);
      const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body);
      bool ok = r.status == 200;
      double cos = -2.0, norm = 0.0;
      bool finite = false;
      if (ok) {
        try {
          const ghostane::Json parsed = ghostane::Json::parse(r.body);
          const auto &emb = parsed.at("data").as_array()[0].at("embedding").as_array();
          std::vector<double> v; finite = true;
          for (const ghostane::Json &x : emb) { v.push_back(x.as_number()); if (!std::isfinite(x.as_number())) finite = false; }
          std::vector<double> prefix(official.begin(), official.begin() + std::min<std::size_t>(dim, official.size()));
          const double pn = l2_norm(prefix);
          for (double &x : prefix) x /= pn;
          cos = cosine(v, prefix);
          norm = l2_norm(v);
          ok = finite && static_cast<int>(v.size()) == dim && cos >= 0.999 && std::fabs(norm - 1.0) <= 0.005 &&
               parsed.at("dimensions").as_int() == dim &&
               parsed.at("usage").at("prompt_tokens").as_int() == case1->at("token_count").as_int();
          if (dim == 1024) ok = ok && r.body == body_for("interleave-image-text-audio");
        } catch (const std::exception &) { ok = false; }
      }
      check(ok, "MRL dim=" + std::to_string(dim) + " interleaved image+audio HTTP 200 width=" + std::to_string(dim) +
                    " finite norm=" + std::to_string(norm) + " cosine_vs_official_prefix=" + std::to_string(cos));
      service_ok = service_ok && ok;
    }
  }

  // Rejections: remote, missing/corrupt media, placeholder/source mismatch, retained field-array boundaries, messages, overlong.
  const std::string img1 = images_dir + "/square_gradient_96x96.png";
  const std::string aud1 = audio_dir + "/tone440_0.8s.wav";
  const std::string corrupt_path = work_dir + "/corrupt_t43b.wav";
  { std::ofstream out(corrupt_path, std::ios::binary); out << "not a valid audio file"; }
  const std::string corrupt_img_path = work_dir + "/corrupt_t43b.png";
  { std::ofstream out(corrupt_img_path, std::ios::binary); out << "not a valid image"; }
  struct RejectCase { std::string name; std::string body; int status; std::vector<std::string> needles; };
  std::vector<RejectCase> rejects = {
    {"remote-image", "{\"input\":[{\"image\":\"http://example.com/a.png\"},{\"audio\":\"" + aud1 + "\"}]}", 400, {"remote", "never downloads"}},
    {"remote-audio", "{\"input\":[{\"image\":\"" + img1 + "\"},{\"audio\":\"https://example.com/a.wav\"}]}", 400, {"remote", "never downloads"}},
    {"unsupported-audio-scheme", "{\"input\":[{\"image\":\"" + img1 + "\"},{\"audio\":\"file:///tmp/a.wav\"}]}", 400, {"scheme"}},
    {"unsupported-image-scheme", "{\"input\":[{\"image\":\"file:///tmp/a.png\"},{\"audio\":\"" + aud1 + "\"}]}", 400, {"scheme"}},
    {"missing-image", "{\"input\":[{\"image\":\"/definitely/missing/t43b.png\"},{\"audio\":\"" + aud1 + "\"}]}", 400, {"image input rejected", "not found"}},
    {"missing-audio", "{\"input\":[{\"image\":\"" + img1 + "\"},{\"audio\":\"/definitely/missing/t43b.wav\"}]}", 400, {"audio input rejected", "not found"}},
    {"corrupt-image-data-uri", "{\"input\":[{\"image\":\"data:image/png;base64,bm90IGFuIGltYWdl\"},{\"audio\":\"" + aud1 + "\"}]}", 400, {"image input rejected"}},
    {"corrupt-audio-data-uri", "{\"input\":[{\"image\":\"" + img1 + "\"},{\"audio\":\"data:audio/wav;base64,bm90IGFuIGF1ZGlv\"}]}", 400, {"audio input rejected"}},
    {"corrupt-audio-file", "{\"input\":[{\"image\":\"" + img1 + "\"},{\"audio\":\"" + corrupt_path + "\"}]}", 400, {"audio input rejected"}},
    {"placeholder-count-mismatch-flat", "{\"input\":[{\"text\":\"only one <|image|>\"},{\"image\":\"" + img1 + "\"},{\"image\":\"" + img1 + "\"}]}", 400, {"placeholder", "1", "2"}},
    {"placeholder-without-audio-source", "{\"input\":[{\"text\":\"missing audio <|audio|>\"},{\"image\":\"" + img1 + "\"}]}", 400, {"placeholder", "audio"}},
    {"placeholder-without-image-source", "{\"input\":[{\"text\":\"missing image <|image|>\"},{\"audio\":\"" + aud1 + "\"}]}", 400, {"placeholder", "image"}},
    {"image-array-field", "{\"input\":{\"image\":[\"" + img1 + "\",\"" + img1 + "\"],\"audio\":\"" + aud1 + "\"}}", 400, {"multiple images"}},
    {"audio-array-field", "{\"input\":{\"audio\":[\"" + aud1 + "\",\"" + aud1 + "\"],\"image\":\"" + img1 + "\"}}", 400, {"multiple audio"}},
    {"task-prefix-interleaved", "{\"input\":[{\"image\":\"" + img1 + "\"},{\"audio\":\"" + aud1 + "\"}],\"input_type\":\"query\"}", 400, {"text-only"}},
    {"prompt-name-interleaved", "{\"input\":[{\"image\":\"" + img1 + "\"},{\"audio\":\"" + aud1 + "\"}],\"prompt_name\":\"STS\"}", 400, {"text-only"}},
    {"messages-remote-audio", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"audio\",\"audio\":\"https://example.com/a.wav\"}]}]}", 400, {"remote", "never downloads"}},
    {"messages-missing-audio", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"audio\",\"audio\":\"/definitely/missing/t43b.wav\"}]}]}", 400, {"audio input rejected", "not found"}},
    {"messages-corrupt-image", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"x\"},{\"type\":\"image\",\"image\":\"" + corrupt_img_path + "\"}]}]}", 400, {"image input rejected"}},
    {"messages-audio-missing-source", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"audio\"}]}]}", 400, {"audio", "requires"}},
    {"messages-input-audio-missing-format", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"AA==\"}}]}]}", 400, {"format"}},
    {"messages-placeholder-count-mismatch", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"one <|image|>\"},{\"type\":\"image\",\"image\":\"" + img1 + "\"},{\"type\":\"image\",\"image\":\"" + img1 + "\"}]}]}", 400, {"placeholder", "1", "2"}},
    {"messages-video-part", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video\",\"video\":\"/tmp/a.mp4\"}]}]}", 400, {"unsupported content part type 'video'"}},
  };
  std::vector<std::pair<std::string, HttpResult>> rejected;
  for (const RejectCase &rc : rejects) {
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", rc.body);
    bool ok = r.status == rc.status;
    for (const std::string &n : rc.needles) ok = ok && contains(r.body, n);
    check(ok, "reject " + rc.name + ": HTTP " + std::to_string(r.status) + " body=" + r.body.substr(0, 200));
    rejected.emplace_back(rc.name, r);
    service_ok = service_ok && ok;
  }
  // Overlong interleaved input: one image + large text beyond model max_tokens 32768.
  {
    std::string long_text; long_text.reserve(240000);
    for (int i = 0; i < 40000; ++i) long_text += "word ";
    const std::string body = "{\"input\":[{\"image\":\"" + img1 + "\"},{\"text\":\"" + long_text + "\"}]}";
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body, 60);
    check(r.status == 400 && contains(r.body, "too long") && contains(r.body, "32768") && !contains(r.body, "\"data\""),
          "reject overlong-interleaved: HTTP " + std::to_string(r.status) + " body=" + r.body.substr(0, 240));
    rejected.emplace_back("overlong-interleaved", r);
    service_ok = service_ok && r.status == 400;
  }
  const HttpResult recovered = http_request(svc.port, "POST", "/v1/embeddings", build_request(*case1, false));
  check(recovered.status == 200 && recovered.body == first_local_body,
        "after all rejections, valid first interleaved request returns HTTP 200 byte-identical response (recovery)");
  const HttpResult text_after = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_after.status == 200 && text_after.body == text_before.body,
        "text-only request after interleaved requests and rejections is byte-identical to before");
  service_ok = service_ok && recovered.status == 200 && recovered.body == first_local_body &&
               text_after.status == 200 && text_after.body == text_before.body;
  log = read_file(svc.log_path);
  check(contains(log, "wemm interleave request ok:") && contains(log, "text_trunk_device=privateANE+CPU") &&
            contains(log, "vision_device=cpu") && contains(log, "audio_device=cpu"),
        "service log records interleaved requests with honest private ANE text trunk and CPU media tower attribution");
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
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 6) {
    std::fprintf(stderr, "usage: wemm_interleave_blackbox_tests <ghost-ane-embed> <model-dir> <reference-dir> <images-dir> <audio-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1], model_dir = argv[2], ref_dir = argv[3], images_dir = argv[4], audio_dir = argv[5];
  std::error_code ec;
  if (!fs::is_regular_file(exe, ec) || !fs::is_directory(model_dir, ec) ||
      !fs::is_regular_file(ref_dir + "/manifest.json", ec)) {
    std::printf("SKIP: executable/model/interleave reference artifacts not present\n");
    return 77;
  }
  bool ok = run_offline_segments(model_dir, ref_dir, images_dir, audio_dir);
  const char *offline_only = std::getenv("GHOSTANE_WEMM_INTERLEAVE_OFFLINE_ONLY");
  if (offline_only == nullptr || offline_only[0] != '1') {
    const std::string cache_dir = argc > 6 ? argv[6] : "";
    ok = run_service_tests(exe, model_dir, ref_dir, images_dir, audio_dir, cache_dir) && ok;
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return (ok && g_failures == 0) ? 0 : 1;
}
