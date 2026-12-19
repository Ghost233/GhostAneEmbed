// Black-box T40 acceptance tests for WeMM-Embedding-Omni-0.9B vision.
//
// Part A (offline reference segments): loads the read-only official checkpoint
// through the native C++ vision tower/tokenizer and checks preprocessing,
// native image template token ids, 3-D MRoPE positions and projected image
// embeddings against external official PyTorch FP32 references.
// Part B (real service): spawns the actual ghost-ane-embed process, drives
// /health, /props, /v1/models and POST /v1/embeddings for local-path and
// data-URI inputs, compares final 1024-d embeddings to official references,
// and checks explicit 400 rejections and recovery.
// No Python is imported or executed by this test or by the engine.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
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

#include "image_decode.h"
#include "json.h"
#include "json_dom.h"
#include "wemm_npz.h"
#include "wemm_tokenizer.h"
#include "wemm_vision.h"
#include "wemm_weights.h"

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
// T25b: bf16_prefix output values are exactly bfloat16-representable.
bool bf16_exact(const std::vector<double> &values) {
  if (values.empty()) return false;
  for (const double value : values) {
    const float f = static_cast<float>(value);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0xffffu) != 0) return false;
  }
  return true;
}
std::string expected_mrl_signature(const std::string &weight_source_sha256, const std::string &profile,
                                   const std::string &compute_units, std::size_t dimensions) {
  const std::string preimage =
      "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=" +
      std::to_string(dimensions) + "|normalization=bf16_prefix|weight_source_sha256=" +
      weight_source_sha256 + "|profile=" + profile + "|compute_units=" + compute_units;
  return ghostane::sha256_bytes(preimage);
}
double cosine_rows(const float *a, const float *b, int rows, int cols) {
  double dot = 0, na = 0, nb = 0;
  for (int i = 0; i < rows * cols; ++i) { dot += double(a[i])*b[i]; na += double(a[i])*a[i]; nb += double(b[i])*b[i]; }
  return dot / std::sqrt(na * nb);
}
std::vector<double> float_vector(const std::vector<float> &v) {
  return std::vector<double>(v.begin(), v.end());
}

bool ends_with(const std::string &s, const std::string &suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// -------------------------- Part A: offline segments -------------------------
bool run_offline_segments(const std::string &model_dir, const std::string &ref_dir,
                          const std::string &images_dir) {
  std::printf("\n[offline: preprocessing, native template, vision tower/projector vs official]\n");
  std::string error;
  std::string presence_detail;
  check(ghostane::wemm_vision_weights_present(model_dir, &presence_detail),
        "vision weights present in read-only safetensors");
  std::shared_ptr<const ghostane::WemmVisionTower> tower = ghostane::WemmVisionTower::load(model_dir, &error);
  check(tower != nullptr && tower->load_info().available, "native vision tower loaded: " + error);
  if (!tower) return false;
  const ghostane::WemmVisionLoadInfo &li = tower->load_info();
  check(li.profile == "cpu-fp32" && li.compute_units == "cpu" && li.blocks == 12 &&
            li.weight_tensors == 153 && li.weight_bytes_fp32 == 402371584,
        "honest cpu-fp32 profile, 12 blocks, 153 FP32 tensors, 402371584 weight bytes");
  ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(model_dir + "/tokenizer.json");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  bool all_ok = true;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const std::string image_name = c.at("image").as_string();
    const std::string image_path = images_dir + "/" + image_name;
    const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
    const auto &pv_ref = npz.at("pixel_values");
    const auto &ie_ref = npz.at("image_embeds");
    const auto &final_ref = npz.at("final");
    const int grid_h = c.at("image_grid_thw").as_array()[1].as_int();
    const int grid_w = c.at("image_grid_thw").as_array()[2].as_int();
    const int image_tokens = c.at("image_tokens").as_int();

    ghostane::DecodedImage decoded;
    check(ghostane::decode_image_file(image_path, &decoded, &error), id + ": ImageIO decode succeeds");
    ghostane::WemmImagePreprocessInfo prepared;
    check(ghostane::prepare_wemm_vision_inputs(decoded, &prepared, &error) &&
              prepared.grid_t == 1 && prepared.grid_h == grid_h && prepared.grid_w == grid_w &&
              prepared.patches == grid_h * grid_w && prepared.merged_tokens == image_tokens,
          id + ": resized/grid/patches/merged tokens match official grid " + std::to_string(grid_h) + "x" + std::to_string(grid_w));
    double pixel_max_abs = 0.0;
    std::size_t pixel_different = 0;
    for (std::size_t i = 0; i < prepared.pixel_values.size() && i < pv_ref.values.size(); ++i) {
      const double d = std::fabs(double(prepared.pixel_values[i]) - double(pv_ref.values[i]));
      pixel_max_abs = std::max(pixel_max_abs, d);
      if (d > 0.0) ++pixel_different;
    }
    const bool lossless = !ends_with(image_name, ".jpg") && !ends_with(image_name, ".jpeg");
    const bool pixel_ok = prepared.pixel_values.size() == pv_ref.values.size() &&
                          pixel_max_abs <= (lossless ? 1e-6 : 0.024);
    check(pixel_ok, id + ": pixel_values max_abs=" + std::to_string(pixel_max_abs) +
                        " differing=" + std::to_string(pixel_different) + "/" +
                        std::to_string(prepared.pixel_values.size()) +
                        (lossless ? " (lossless format: exact expected)" : " (JPEG: decoder rounding only)"));
    all_ok = all_ok && pixel_ok;

    std::vector<float> image_embeds;
    ghostane::WemmVisionStats stats;
    const bool projected = tower->project(prepared, &image_embeds, &stats, &error);
    check(projected && image_embeds.size() == ie_ref.values.size() &&
              stats.blocks == 12 && stats.merged_tokens == image_tokens,
          id + ": CPU FP32 vision tower + merger/projector output shape matches official");
    if (!projected || image_embeds.size() != ie_ref.values.size()) { all_ok = false; continue; }
    double flat_cos = cosine_rows(image_embeds.data(), ie_ref.values.data(), image_tokens, 1024);
    double min_token_cos = 1.0, mean_token_cos = 0.0;
    for (int r = 0; r < image_tokens; ++r) {
      const double cc = cosine_rows(image_embeds.data() + r * 1024, ie_ref.values.data() + r * 1024, 1, 1024);
      min_token_cos = std::min(min_token_cos, cc); mean_token_cos += cc;
    }
    mean_token_cos /= image_tokens;
    // Lossless formats decode bit-exactly on ImageIO and Pillow, so every
    // projected image token is expected to track the official FP32 tower at
    // >= 0.9999. For JPEG, Apple ImageIO and libjpeg differ by 1..3 uint8
    // levels in IDCT rounding on a subset of pixels; the vision tower is
    // sensitive to those per-token perturbations even though the final
    // multimodal embedding remains >= 0.999 vs official (checked in Part B).
    const bool vision_ok = lossless ? min_token_cos >= 0.9999 : flat_cos >= 0.995;
    check(vision_ok, id + ": image_embeds cosine flat=" + std::to_string(flat_cos) +
                         " token_min=" + std::to_string(min_token_cos) + " token_mean=" + std::to_string(mean_token_cos));
    all_ok = all_ok && vision_ok;

    // Native template: canonical HTTP prompt -> WemmTokenizer token ids must
    // match the official processor input_ids token for token.
    std::string before, after;
    const std::string canonical = c.at("canonical_text").as_string();
    check(ghostane::wemm_split_canonical_image_prompt(canonical, &before, &after, &error),
          id + ": canonical prompt has exactly one <|image|>");
    const std::string rendered = ghostane::wemm_render_image_prompt(before, after, image_tokens);
    std::vector<int> ids;
    check(tokenizer.encode_rendered_prompt(rendered, &ids, &error), id + ": rendered native template tokenizes");
    bool ids_equal = ids.size() == c.at("input_ids").as_array().size();
    for (std::size_t i = 0; ids_equal && i < ids.size(); ++i) {
      if (ids[i] != c.at("input_ids").as_array()[i].as_int()) ids_equal = false;
    }
    check(ids_equal && !ids.empty() && ids.back() == 248077,
          id + ": input_ids match official exactly (" + std::to_string(ids.size()) +
              " tokens, trailing <embedding>=248077)");
    all_ok = all_ok && ids_equal;

    std::vector<int> pt, ph, pw;
    check(ghostane::wemm_build_image_position_ids(ids, 1, grid_h, grid_w, &pt, &ph, &pw, &error),
          id + ": 3-D MRoPE positions built");
    bool pos_equal = pt.size() == ids.size() &&
                     c.at("position_ids").as_array()[0].as_array().size() == ids.size();
    for (std::size_t i = 0; pos_equal && i < pt.size(); ++i) {
      if (pt[i] != c.at("position_ids").as_array()[0].as_array()[i].as_int() ||
          ph[i] != c.at("position_ids").as_array()[1].as_array()[i].as_int() ||
          pw[i] != c.at("position_ids").as_array()[2].as_array()[i].as_int()) pos_equal = false;
    }
    check(pos_equal, id + ": T/H/W position ids match official processor [3,1,L]");
    all_ok = all_ok && pos_equal;
    (void)final_ref;
    std::printf("     %s: stats patch_embed=%.3f pos=%.3f blocks=%.3f merger=%.3f forward=%.3f ms\n",
                id.c_str(), stats.patch_embed_ms, stats.position_embed_ms, stats.blocks_ms,
                stats.merger_ms, stats.forward_ms);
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
                        const std::string &body) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{120, 0};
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
  std::string home;
  bool exited = false;
  int exit_status = -1;
};

Service spawn_service(const std::string &exe, const std::string &model_dir, const std::string &cache_dir,
                      const std::string &work_dir, int attempt) {
  Service s;
  s.port = reserve_free_port();
  s.home = work_dir + "/home-" + std::to_string(attempt);
  remove_tree(s.home); fs::create_directories(s.home);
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
    ::setenv("HOME", s.home.c_str(), 1);
    ::setenv("CFFIXED_USER_HOME", s.home.c_str(), 1);
    ::setenv("TMPDIR", s.home.c_str(), 1);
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

bool run_service_tests(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                       const std::string &images_dir, const std::string &cache_dir_arg) {
  std::printf("\n[real service: modalities, path/data URI, cosine, rejections, recovery]\n");
  const std::string work_dir = make_temp_dir("ghostane-t40-bb");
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
      const HttpResult health = http_request(svc.port, "GET", "/health", "");
      if (health.status == 503) {
        saw_loading = true;
        if (!checked_loading_reject) {
          const HttpResult pending = http_request(svc.port, "POST", "/v1/embeddings", "{\"input\":\"hello\"}");
          check(pending.status == 503 && contains(pending.body, "loading"),
                "loading state rejects embeddings with HTTP 503 \"model is loading\"");
          checked_loading_reject = true;
        }
      }
      if (health.status == 200) { ready = true; break; }
      if (std::chrono::steady_clock::now() - start > std::chrono::seconds(240)) break;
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
    std::printf("%s\n", log.substr(std::max<std::size_t>(0, log.size() > 3000 ? log.size() - 3000 : 0)).c_str());
    stop_service(svc); remove_tree(work_dir); return false;
  }
  check(saw_loading, "observed HTTP 503 loading state before ready");
  check(contains(log, "wemm vision tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu") &&
            contains(log, "modalities=[text,image,video,audio]") && contains(log, "text_trunk=device=privateANE+CPU"),
        "startup log honestly reports CPU FP32 vision tower and private ANE+CPU text trunk");
  bool service_ok = true;

  const HttpResult props = http_request(svc.port, "GET", "/props", "");
  const HttpResult models = http_request(svc.port, "GET", "/v1/models", "");
  const HttpResult props2 = http_request(svc.port, "GET", "/props", "");
  check(props.status == 200 && props.body == props2.body, "GET /props 200 and repeat deterministic");
  bool props_ok = false, models_ok = false, mrl_props_ok = false;
  try {
    const ghostane::Json p = ghostane::Json::parse(props.body);
    const auto &mods = p.at("modalities").as_array();
    props_ok = p.at("id").as_string() == "wemm-embedding-omni-0.9b" && mods.size() == 4 &&
               mods[0].as_string() == "text" && mods[1].as_string() == "image" &&
               mods[2].as_string() == "video" && mods[3].as_string() == "audio" &&
               p.at("compute_units").as_string() == "privateANE+CPU";
    const auto &mdims = p.at("mrl_dimensions").as_array();
    mrl_props_ok = p.at("output_dimensions").as_int() == 1024 &&
                    p.at("normalization").as_string() == "bf16_prefix" && mdims.size() == 5 &&
                    mdims[0].as_int() == 64 && mdims[1].as_int() == 128 && mdims[2].as_int() == 256 &&
                    mdims[3].as_int() == 512 && mdims[4].as_int() == 1024 &&
                    p.at("index_signatures").as_object().size() == 5;
    const ghostane::Json m = ghostane::Json::parse(models.body);
    const ghostane::Json &item = m.at("data").as_array()[0];
    models_ok = item.at("modalities").as_array().size() == 4 &&
                item.at("modalities").as_array()[0].as_string() == "text" &&
                item.at("modalities").as_array()[1].as_string() == "image" &&
                item.at("modalities").as_array()[2].as_string() == "video" &&
                item.at("modalities").as_array()[3].as_string() == "audio";
  } catch (const std::exception &e) { std::printf("FAIL parsing /props or /v1/models: %s\n", e.what()); }
  check(props_ok, "/props declares modalities [text,image,video,audio] for vision+audio checkpoint");
  check(models_ok && models.status == 200, "/v1/models declares modalities [text,image,video,audio]");
  check(mrl_props_ok, "T25b /props on the vision-bearing checkpoint reports bf16_prefix MRL dimensions and five signatures");
  service_ok = service_ok && props_ok && models_ok && mrl_props_ok;

  const std::string text_body = "{\"input\":\"hello\"}";
  const HttpResult text_before = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_before.status == 200 && contains(text_before.body, "\"embedding\""), "T23 text-only request remains HTTP 200");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  auto resolve_request = [&](const ghostane::Json &value, bool data_uri, auto &&self) -> ghostane::Json {
    if (value.is_object()) {
      ghostane::Json out = ghostane::Json::object();
      for (const auto &entry : value.as_object()) {
        if (entry.first == "image" && entry.second.is_string()) {
          const std::string name = entry.second.as_string();
          if (name.rfind("data:", 0) == 0 || name.rfind("http", 0) == 0) out.set(entry.first, ghostane::Json(name));
          else if (data_uri) {
            const std::string bytes = read_file(images_dir + "/" + name);
            std::string mime = ends_with(name, ".png") ? "image/png" : ends_with(name, ".webp") ? "image/webp" : "image/jpeg";
            out.set(entry.first, ghostane::Json("data:" + mime + ";base64," + base64_encode(bytes)));
          } else out.set(entry.first, ghostane::Json(images_dir + "/" + name));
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
          id + ": data:image/...;base64 URI returns byte-identical response to local path");
  }

  // T25b: multimodal MRL dimensions on the real image+text template. The
  // official reference stores the 1024-d final vector; its leading d direction
  // is the official bf16_prefix MRL direction, so cosine against the normalized
  // leading d validates the live MRL vector alongside bf16-representability and
  // the truncate-before-normalize invariant.
  {
    const ghostane::Json &first = manifest.at("cases").as_array()[0];
    const ghostane::Json props_doc = ghostane::Json::parse(props.body);
    const std::string wsha = props_doc.at("weight_source_sha256").as_string();
    const std::string profile = props_doc.at("effective_profile").as_string();
    const std::string units = props_doc.at("compute_units").as_string();
    const auto npz0 = ghostane::read_npz(ref_dir + "/" + first.at("vector_file").as_string());
    const std::vector<double> official_native = float_vector(npz0.at("final").values);
    std::vector<double> live_native;
    {
      const ghostane::Json parsed = ghostane::Json::parse(first_local_body);
      for (const ghostane::Json &x : parsed.at("data").as_array()[0].at("embedding").as_array()) {
        live_native.push_back(x.as_number());
      }
    }
    bool mrl_ok = true;
    for (const int dim : {64, 128, 256, 512, 1024}) {
      ghostane::Json request = ghostane::Json::object();
      request.set("input", resolve_request(first.at("http_input"), false, resolve_request));
      request.set("dimensions", ghostane::Json(dim));
      const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", request.dump(-1));
      bool item_ok = r.status == 200;
      double cos_official = -2.0, norm = 0.0, gap = 0.0;
      bool bf16_ok = false, sig_ok = false, fields_ok = false;
      if (item_ok) {
        try {
          const ghostane::Json root = ghostane::Json::parse(r.body);
          std::vector<double> values;
          for (const auto &x : root.at("data").as_array()[0].at("embedding").as_array()) {
            values.push_back(x.as_number());
          }
          fields_ok = values.size() == static_cast<std::size_t>(dim) && root.at("dimensions").as_int() == dim &&
                      root.at("normalization").as_string() == "bf16_prefix" &&
                      root.at("model").as_string() == "wemm-embedding-omni-0.9b" &&
                      root.at("usage").at("prompt_tokens").as_int() == first.at("token_count").as_int();
          sig_ok = root.at("index_signature").as_string() ==
                   expected_mrl_signature(wsha, profile, units, static_cast<std::size_t>(dim));
          norm = l2_norm(values);
          bool finite = true;
          for (const double v : values) if (!std::isfinite(v)) finite = false;
          bf16_ok = bf16_exact(values);
          std::vector<double> ref_prefix(official_native.begin(), official_native.begin() + dim);
          const double rn = l2_norm(ref_prefix);
          for (double &v : ref_prefix) v /= rn;
          cos_official = cosine(values, ref_prefix);
          if (dim < 1024) {
            std::vector<double> renorm(live_native.begin(), live_native.begin() + dim);
            const double ln = l2_norm(renorm);
            for (double &v : renorm) v /= ln;
            for (std::size_t i = 0; i < renorm.size(); ++i) {
              gap = std::max(gap, std::fabs(values[i] - renorm[i]));
            }
          }
          item_ok = fields_ok && sig_ok && finite && bf16_ok && std::fabs(norm - 1.0) <= 0.005 &&
                    cos_official >= 0.999 && (dim == 1024 ? r.body == first_local_body : gap > 1e-4);
        } catch (const std::exception &e) {
          std::printf("FAIL multimodal MRL parse dim=%d: %s\n", dim, e.what());
          item_ok = false;
        }
      }
      check(item_ok, "T25b multimodal " + first.at("id").as_string() + " dimensions=" +
                        std::to_string(dim) + ": HTTP 200 " + std::to_string(dim) +
                        "-d bf16_prefix, signature=" + std::to_string(sig_ok) + ", norm=" +
                        std::to_string(norm) + ", cosine_vs_official_prefix=" + std::to_string(cos_official) +
                        ", bf16=" + std::to_string(bf16_ok) + ", gap_vs_renorm=" + std::to_string(gap));
      mrl_ok = mrl_ok && item_ok;
    }
    service_ok = service_ok && mrl_ok;
  }

  std::vector<std::pair<std::string, HttpResult>> rejected;
  auto expect_reject = [&](const std::string &name, const std::string &body, int status,
                           const std::vector<std::string> &needles) {
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body);
    bool ok = r.status == status;
    for (const std::string &n : needles) ok = ok && contains(r.body, n);
    check(ok, "reject " + name + ": HTTP " + std::to_string(r.status) + " body=" + r.body.substr(0, 220));
    rejected.emplace_back(name, r);
  };
  expect_reject("remote-http", "{\"input\":{\"image\":\"http://example.com/cat.png\"}}", 400, {"remote", "never downloads"});
  expect_reject("remote-https", "{\"input\":{\"image\":\"https://example.com/cat.png\"}}", 400, {"remote", "never downloads"});
  expect_reject("missing-file", "{\"input\":{\"image\":\"/definitely/missing/t40.png\"}}", 400, {"not found"});
  expect_reject("corrupt-data-uri", "{\"input\":{\"image\":\"data:image/png;base64,bm90IGFuIGltYWdl\"}}", 400, {"image input rejected"});
  expect_reject("unsupported-scheme", "{\"input\":{\"image\":\"file:///tmp/t40.png\"}}", 400, {"scheme"});
  const std::string duplicated = "{\"input\":{\"image\":[\"" + images_dir + "/square_gradient_96x96.png\",\"" +
                                 images_dir + "/square_gradient_96x96.png\"]}}";
  expect_reject("multiple-images", duplicated, 400, {"multiple images"});
  {
    ghostane::Json bad = ghostane::Json::object();
    bad.set("input", resolve_request(manifest.at("cases").as_array()[0].at("http_input"), false, resolve_request));
    bad.set("dimensions", ghostane::Json(2048));
    expect_reject("invalid-dimensions-integer", bad.dump(-1), 400, {"dimensions", "[64, 128, 256, 512, 1024]"});
    ghostane::Json bad_string = ghostane::Json::object();
    bad_string.set("input", resolve_request(manifest.at("cases").as_array()[0].at("http_input"), false,
                                                   resolve_request));
    bad_string.set("dimensions", ghostane::Json("256"));
    expect_reject("invalid-dimensions-string", bad_string.dump(-1), 400, {"dimensions", "integer"});
  }
  const std::string first_request = ghostane::Json::parse("{\"input\":" + resolve_request(manifest.at("cases").as_array()[0].at("http_input"), false, resolve_request).dump(-1) + "}").dump(-1);
  const HttpResult recovered = http_request(svc.port, "POST", "/v1/embeddings", first_request);
  check(recovered.status == 200 && recovered.body == first_local_body,
        "after all rejections, valid first image request returns HTTP 200 byte-identical vector (recovery)");
  const HttpResult text_after = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_after.status == 200 && text_after.body == text_before.body,
        "text-only request after image requests and rejections is byte-identical to before");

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
    std::fprintf(stderr, "usage: wemm_vision_blackbox_tests <ghost-ane-embed> <model-dir> <reference-dir> <images-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1], model_dir = argv[2], ref_dir = argv[3], images_dir = argv[4];
  const std::string cache_dir = argc > 5 ? argv[5] : "";
  std::error_code ec;
  if (!fs::is_regular_file(exe, ec) || !fs::is_directory(model_dir, ec) ||
      !fs::is_regular_file(ref_dir + "/manifest.json", ec)) {
    std::printf("SKIP: executable/model/vision reference artifacts not present\n");
    return 77;
  }
  bool ok = run_offline_segments(model_dir, ref_dir, images_dir);
  ok = run_service_tests(exe, model_dir, ref_dir, images_dir, cache_dir) && ok;
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return (ok && g_failures == 0) ? 0 : 1;
}
