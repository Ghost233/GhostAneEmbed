// Black-box T42 acceptance tests for WeMM-Embedding-Omni-0.9B video.
//
// Part A (offline segments): decodes the checked-in audio-less MP4/MOV fixtures
// through the native AVFoundation path, checks official fps=1/max_frames=64
// frame sampling, Pillow-13 path-video preprocessing/patch layout, native
// `<|video|>` token ids/positions, and CPU FP32 vision tower outputs against
// the external official PyTorch FP32 path-video and multi-frame references.
// Part B (real service): spawns the actual ghost-ane-embed process, drives
// /health, /props, /v1/models and POST /v1/embeddings for local-path and
// data-URI video inputs, compares final vectors to both official references,
// checks token usage/order, MRL dimensions, explicit 400 rejections and
// recovery. No Python is imported or executed by this test or the engine.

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
#include <string>
#include <thread>
#include <vector>

#include "json_dom.h"
#include "wemm_npz.h"
#include "wemm_tokenizer.h"
#include "wemm_video.h"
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
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
std::vector<double> float_vector(const std::vector<float> &v) {
  return std::vector<double>(v.begin(), v.end());
}
// -------------------------- Part A: offline segments -------------------------
bool run_offline_segments(const std::string &model_dir, const std::string &ref_dir,
                          const std::string &videos_dir) {
  std::printf("\n[offline: AVFoundation decode, path preprocessing, template, positions, vision tower vs official]\n");
  std::string error;
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  const ghostane::Json &first_case = manifest.at("cases").as_array()[0];
  const std::string first_video = videos_dir + "/" + first_case.at("video").as_string();
  // Offline decode rejection + data URI staging (no service or ANE).
  ghostane::WemmDecodedVideo probe;
  error.clear();
  check(!ghostane::decode_wemm_video_source("http://example.com/a.mp4", &probe, &error) && contains(error, "remote") &&
            contains(error, "never downloads"), "decode rejects remote http URL without downloading");
  error.clear();
  check(!ghostane::decode_wemm_video_source("https://example.com/a.mp4", &probe, &error) && contains(error, "remote"),
        "decode rejects remote https URL without downloading");
  error.clear();
  check(!ghostane::decode_wemm_video_source("file:///tmp/a.mp4", &probe, &error) && contains(error, "scheme"),
        "decode rejects file:// scheme");
  error.clear();
  check(!ghostane::decode_wemm_video_source("/definitely/missing/t42-video.mp4", &probe, &error) &&
            contains(error, "not found"), "decode rejects missing local video file");
  error.clear();
  check(!ghostane::decode_wemm_video_source("data:video/mp4;base64,bm90IGEgdmlkZW8=", &probe, &error) &&
            contains(error, "video data URI"), "decode rejects corrupt video data URI");
  error.clear();
  check(!ghostane::decode_wemm_video_source(videos_dir + "/audio_only_2s.m4a", &probe, &error) &&
            contains(error, "no decodable video track"), "decode rejects audio-only container with no video track");
  ghostane::WemmDecodedVideo local_decoded;
  error.clear();
  check(ghostane::decode_wemm_video_source(first_video, &local_decoded, &error),
        "native local MP4 decode succeeds for data URI comparison");
  const std::string mp4_uri = "data:video/mp4;base64," + base64_encode(read_file(first_video));
  ghostane::WemmDecodedVideo data_decoded;
  error.clear();
  bool data_same = ghostane::decode_wemm_video_source(mp4_uri, &data_decoded, &error) &&
                   data_decoded.frame_indices == local_decoded.frame_indices &&
                   data_decoded.frames.size() == local_decoded.frames.size();
  for (std::size_t i = 0; data_same && i < data_decoded.frames.size(); ++i) {
    data_same = data_decoded.frames[i].width == local_decoded.frames[i].width &&
                data_decoded.frames[i].height == local_decoded.frames[i].height &&
                data_decoded.frames[i].rgb == local_decoded.frames[i].rgb;
  }
  check(data_same, "data:video/mp4;base64 URI stages offline and decodes byte-identical sampled RGB frames");
  bool found_mov = false;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string name = c.at("video").as_string();
    if (name.size() < 4 || name.substr(name.size() - 4) != ".mov") continue;
    found_mov = true;
    const std::string mov_path = videos_dir + "/" + name;
    ghostane::WemmDecodedVideo mov_local, mov_data;
    error.clear();
    const bool mov_local_ok = ghostane::decode_wemm_video_source(mov_path, &mov_local, &error);
    const std::string mov_uri = "data:video/quicktime;base64," + base64_encode(read_file(mov_path));
    error.clear();
    const bool mov_data_ok = ghostane::decode_wemm_video_source(mov_uri, &mov_data, &error);
    bool mov_same = mov_local_ok && mov_data_ok && mov_data.frame_indices == mov_local.frame_indices &&
                    mov_data.frames.size() == mov_local.frames.size();
    for (std::size_t i = 0; mov_same && i < mov_data.frames.size(); ++i) {
      mov_same = mov_data.frames[i].rgb == mov_local.frames[i].rgb;
    }
    check(mov_same, name + ": data:video/quicktime;base64 MOV decode matches local MOV frames");
    break;
  }
  check(found_mov, "MOV/ProRes fixture present for data:video/quicktime comparison");
  std::shared_ptr<const ghostane::WemmVisionTower> tower = ghostane::WemmVisionTower::load(model_dir, &error);
  check(tower != nullptr && tower->load_info().available, "native CPU FP32 vision tower loaded: " + error);
  if (!tower) return false;
  const ghostane::WemmVisionLoadInfo &li = tower->load_info();
  check(li.profile == "cpu-fp32" && li.compute_units == "cpu" && li.blocks == 12,
        "honest cpu-fp32 vision profile, 12 blocks");
  ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(model_dir + "/tokenizer.json");
  bool all_ok = true;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const std::string video_path = videos_dir + "/" + c.at("video").as_string();
    const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
    const auto &pv_ref = npz.at("pixel_values_videos");
    const auto &ve_ref = npz.at("video_embeds");
    const int token_count = c.at("token_count").as_int();
    const int video_tokens = c.at("video_tokens").as_int();
    const auto &grid_json = c.at("video_grid_thw").as_array();
    const int grid_t = grid_json[0].as_int(), grid_h = grid_json[1].as_int(), grid_w = grid_json[2].as_int();

    ghostane::WemmDecodedVideo decoded;
    error.clear();
    const bool decoded_ok = ghostane::decode_wemm_video_source(video_path, &decoded, &error);
    check(decoded_ok, id + ": native AVFoundation video decode succeeds" + (decoded_ok ? "" : ": " + error));
    all_ok = all_ok && decoded_ok;
    if (!decoded_ok) continue;
    bool meta_ok = decoded.metadata.total_frames == c.at("source_frames").as_int() &&
                   std::fabs(decoded.metadata.source_fps - c.at("source_fps").as_number()) <= 1e-6 &&
                   static_cast<int>(decoded.frames.size()) == c.at("sampled_frames").as_int() &&
                   decoded.frame_indices.size() == c.at("frame_indices").as_array().size() &&
                   decoded.frame_timestamps.size() == c.at("frame_timestamps").as_array().size();
    for (std::size_t i = 0; meta_ok && i < decoded.frame_indices.size(); ++i) {
      meta_ok = decoded.frame_indices[i] == c.at("frame_indices").as_array()[i].as_int();
    }
    for (std::size_t i = 0; meta_ok && i < decoded.frame_timestamps.size(); ++i) {
      meta_ok = std::fabs(decoded.frame_timestamps[i] - c.at("frame_timestamps").as_array()[i].as_number()) <= 1e-6;
    }
    check(meta_ok, id + ": source_frames/fps, sampled frame indices and frame timestamps match official PyAV trace (" +
                       std::to_string(decoded.metadata.total_frames) + " frames @ " +
                       std::to_string(decoded.metadata.source_fps) + " fps, " +
                       std::to_string(decoded.frames.size()) + " sampled)");
    all_ok = all_ok && meta_ok;

    ghostane::WemmVideoPreprocessInfo prepared;
    error.clear();
    const bool prep_ok = ghostane::prepare_wemm_video_inputs(decoded.frames, &prepared, &error);
    check(prep_ok && prepared.grid_t == grid_t && prepared.grid_h == grid_h && prepared.grid_w == grid_w &&
              prepared.patches == grid_t * grid_h * grid_w && prepared.merged_tokens == video_tokens &&
              prepared.resized_width == grid_w * 16 && prepared.resized_height == grid_h * 16 &&
              prepared.padded_frames == (prepared.sampled_frames + 1) / 2 * 2,
          id + ": preprocessing grid " + std::to_string(prepared.grid_t) + "x" + std::to_string(prepared.grid_h) +
              "x" + std::to_string(prepared.grid_w) + " resized " + std::to_string(prepared.resized_width) +
              "x" + std::to_string(prepared.resized_height) + " patches=" + std::to_string(prepared.patches) +
              " merged_tokens=" + std::to_string(prepared.merged_tokens) + (prep_ok ? "" : " error=" + error));
    all_ok = all_ok && prep_ok;
    if (!prep_ok) continue;

    double pixel_max_abs = 0.0;
    std::size_t pixel_different = 0;
    for (std::size_t i = 0; i < prepared.pixel_values.size() && i < pv_ref.values.size(); ++i) {
      const double d = std::fabs(double(prepared.pixel_values[i]) - double(pv_ref.values[i]));
      pixel_max_abs = std::max(pixel_max_abs, d);
      if (d > 0.0) ++pixel_different;
    }
    const bool pixel_shape_ok = prepared.pixel_values.size() == pv_ref.values.size();
    const double pixel_cos = pixel_shape_ok ? cosine_rows(prepared.pixel_values.data(), pv_ref.values.data(), 1,
                                                          static_cast<int>(prepared.pixel_values.size())) : -2.0;
    double min_slice_cos = 1.0;
    const int slice_values = grid_h * grid_w * 1536;
    for (int t = 0; t < grid_t; ++t) {
      const std::size_t offset = static_cast<std::size_t>(t) * slice_values;
      if (offset + slice_values > pv_ref.values.size() || offset + slice_values > prepared.pixel_values.size()) {
        min_slice_cos = -2.0; break;
      }
      min_slice_cos = std::min(min_slice_cos,
          cosine_rows(prepared.pixel_values.data() + offset, pv_ref.values.data() + offset, 1, slice_values));
    }
    // H.264 High 4:4:4 / ProRes 4444 are near-lossless; VideoToolbox and FFmpeg
    // still differ by a few RGB uint8 rounding levels after YUV conversion.
    // Every temporal slice must track the official PyAV frame order.
    const bool pixel_ok = pixel_shape_ok && pixel_max_abs <= 0.02 && pixel_cos >= 0.9999 && min_slice_cos >= 0.9999;
    check(pixel_ok, id + ": pixel_values vs official path-video max_abs=" + std::to_string(pixel_max_abs) +
                        " differing=" + std::to_string(pixel_different) + "/" +
                        std::to_string(prepared.pixel_values.size()) + " cos=" + std::to_string(pixel_cos) +
                        " slice_min_cos=" + std::to_string(min_slice_cos));
    all_ok = all_ok && pixel_ok;

    std::string before, after;
    const std::string canonical = c.at("canonical_text").as_string();
    const bool split_ok = ghostane::wemm_split_canonical_video_prompt(canonical, &before, &after, &error);
    std::vector<double> token_timestamps;
    const bool ts_ok = split_ok && ghostane::wemm_video_token_timestamps(decoded.frame_timestamps, prepared.grid_t,
                                                                         &token_timestamps, &error);
    std::vector<int> ids;
    const std::string rendered = ts_ok ? ghostane::wemm_render_video_prompt(before, after, prepared.grid_t,
                                                                           prepared.grid_h, prepared.grid_w,
                                                                           token_timestamps) : std::string();
    const bool tok_ok = ts_ok && tokenizer.encode_rendered_prompt(rendered, &ids, &error);
    bool ids_equal = tok_ok && static_cast<int>(ids.size()) == token_count;
    for (std::size_t i = 0; ids_equal && i < ids.size(); ++i) {
      if (ids[i] != c.at("input_ids").as_array()[i].as_int()) ids_equal = false;
    }
    check(ids_equal && !ids.empty() && ids.back() == 248077,
          id + ": native rendered video template tokenizes to official input_ids exactly (" +
              std::to_string(ids.size()) + " tokens, official order, trailing <embedding>=248077)");
    all_ok = all_ok && ids_equal;
    if (!ids_equal) continue;

    std::vector<int> pt, ph, pw;
    const bool pos_built = ghostane::wemm_build_video_position_ids(ids, grid_t, grid_h, grid_w, &pt, &ph, &pw, &error);
    bool pos_equal = pos_built && static_cast<int>(pt.size()) == token_count &&
                     c.at("position_ids").as_array()[0].as_array().size() == static_cast<std::size_t>(token_count);
    for (std::size_t i = 0; pos_equal && i < pt.size(); ++i) {
      if (pt[i] != c.at("position_ids").as_array()[0].as_array()[i].as_int() ||
          ph[i] != c.at("position_ids").as_array()[1].as_array()[i].as_int() ||
          pw[i] != c.at("position_ids").as_array()[2].as_array()[i].as_int()) pos_equal = false;
    }
    check(pos_equal, id + ": T/H/W 3-D MRoPE position ids match official processor [3,1," +
                         std::to_string(token_count) + "]");
    all_ok = all_ok && pos_equal;

    ghostane::WemmVisionStats stats;
    std::vector<float> video_embeds;
    error.clear();
    const bool projected = tower->project(prepared, &video_embeds, &stats, &error);
    const bool shape_ok = projected && video_embeds.size() == ve_ref.values.size() &&
                          stats.temporal_slices == grid_t && stats.merged_tokens == video_tokens &&
                          stats.blocks == 12;
    check(shape_ok, id + ": CPU FP32 vision tower video grid output shape matches official" +
                         (projected ? "" : " error=" + error));
    if (!shape_ok) { all_ok = false; continue; }
    const double flat_cos = cosine_rows(video_embeds.data(), ve_ref.values.data(), 1,
                                        static_cast<int>(video_embeds.size()));
    double min_token_cos = 1.0;
    std::vector<double> token_cos;
    for (int r = 0; r < video_tokens; ++r) {
      const double cc = cosine_rows(video_embeds.data() + static_cast<std::size_t>(r) * 1024,
                                    ve_ref.values.data() + static_cast<std::size_t>(r) * 1024, 1, 1024);
      token_cos.push_back(cc);
      min_token_cos = std::min(min_token_cos, cc);
    }
    double max_abs = 0.0;
    for (std::size_t i = 0; i < video_embeds.size(); ++i) {
      max_abs = std::max(max_abs, std::fabs(double(video_embeds[i]) - double(ve_ref.values[i])));
    }
    const bool tower_ok = flat_cos >= 0.9999 && min_token_cos >= 0.999;
    check(tower_ok, id + ": native AVFoundation pixels -> video_embeds vs official FP32 flat cosine=" +
                        std::to_string(flat_cos) + " token_min=" + std::to_string(min_token_cos) +
                        " max_abs=" + std::to_string(max_abs) + " temporal_slices=" + std::to_string(stats.temporal_slices));
    all_ok = all_ok && tower_ok;
    // Isolate the CPU FP32 compute segment from cross-decoder RGB rounding:
    // feed the official reference pixel_values through the same native tower.
    ghostane::WemmVideoPreprocessInfo ref_prepared;
    ref_prepared.grid_t = grid_t; ref_prepared.grid_h = grid_h; ref_prepared.grid_w = grid_w;
    ref_prepared.patches = grid_t * grid_h * grid_w; ref_prepared.merged_tokens = video_tokens;
    ref_prepared.pixel_values.assign(pv_ref.values.begin(), pv_ref.values.end());
    std::vector<float> ref_tower_out; ghostane::WemmVisionStats ref_stats;
    const bool ref_projected = tower->project(ref_prepared, &ref_tower_out, &ref_stats, &error);
    double ref_flat_cos = -2.0, ref_min_token_cos = 1.0;
    if (ref_projected && ref_tower_out.size() == ve_ref.values.size()) {
      ref_flat_cos = cosine_rows(ref_tower_out.data(), ve_ref.values.data(), 1, static_cast<int>(ref_tower_out.size()));
      for (int r = 0; r < video_tokens; ++r) {
        ref_min_token_cos = std::min(ref_min_token_cos,
            cosine_rows(ref_tower_out.data() + static_cast<std::size_t>(r) * 1024,
                        ve_ref.values.data() + static_cast<std::size_t>(r) * 1024, 1, 1024));
      }
    }
    const bool compute_ok = ref_projected && ref_flat_cos >= 0.99999 && ref_min_token_cos >= 0.9999;
    check(compute_ok, id + ": CPU FP32 compute segment on official pixel_values flat cosine=" +
                          std::to_string(ref_flat_cos) + " token_min=" + std::to_string(ref_min_token_cos));
    all_ok = all_ok && compute_ok;
    const ghostane::Json &mf = c.at("multiframe");
    check(mf.at("frames").as_int() == c.at("sampled_frames").as_int() &&
              mf.at("pixel_values_identical").as_bool() && mf.at("input_ids_identical").as_bool() &&
              mf.at("position_ids_identical").as_bool() && mf.at("token_count").as_int() == token_count &&
              mf.at("final_cosine_vs_path").as_number() >= 0.999999,
          id + ": official multi-frame input equals path-video reference (pixels/input_ids/positions/token_count=" +
              std::to_string(token_count) + ")");
    std::printf("     %s: grid=%dx%dx%d patches=%d tokens=%d video_tokens=%d pixel_cos=%.9f "
                "slice_min=%.9f tower_flat=%.9f tower_token_min=%.9f\n",
                id.c_str(), grid_t, grid_h, grid_w, prepared.patches, token_count, video_tokens,
                pixel_cos, min_slice_cos, flat_cos, min_token_cos);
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
                        const std::string &body, int timeout_seconds = 600) {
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
    std::string raw; char buffer[65536];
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
  for (int i = 0; i < 300; ++i) {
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
                       const std::string &videos_dir, const std::string &cache_dir_arg) {
  std::printf("\n[real service: video modalities, path/data URI, order/tokens, cosine, MRL, rejections, recovery]\n");
  const std::string work_dir = make_temp_dir("ghostane-t42-bb");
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
      if (std::chrono::steady_clock::now() - start > std::chrono::seconds(360)) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (ready) break;
    stop_service(svc);
    log = read_file(svc.log_path);
    if (!contains(log, "no ANE resources") && !contains(log, "ANECCompile")) break;
    std::printf("     retry start after transient shared ANE contention (attempt %d)\n", attempt);
    std::this_thread::sleep_for(std::chrono::seconds(3));
  }
  log = read_file(svc.log_path);
  check(ready, "real ghost-ane-embed process reached /health 200; log=" + svc.log_path);
  if (!ready) {
    std::printf("%s\n", log.substr(log.size() > 4000 ? log.size() - 4000 : 0).c_str());
    stop_service(svc); remove_tree(work_dir); return false;
  }
  check(saw_loading, "observed HTTP 503 loading state before ready");
  check(contains(log, "wemm vision tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu") &&
            contains(log, "modalities=[text,image,video,audio]") &&
            contains(log, "text_trunk=device=privateANE+CPU profile=ane-fp16+cpu-fp32"),
        "startup log honestly reports CPU FP32 vision tower, video modality and private ANE+CPU text trunk");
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
               mods[0].as_string() == "text" && mods[1].as_string() == "image" && mods[2].as_string() == "video" &&
               mods[3].as_string() == "audio" && p.at("compute_units").as_string() == "privateANE+CPU";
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
  service_ok = service_ok && props_ok && models_ok;

  const std::string text_body = "{\"input\":\"hello\"}";
  const HttpResult text_before = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_before.status == 200 && contains(text_before.body, "\"embedding\""), "T23 text-only request remains HTTP 200");
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  auto resolve_request = [&](const ghostane::Json &value, bool data_uri, auto &&self) -> ghostane::Json {
    if (value.is_object()) {
      ghostane::Json out = ghostane::Json::object();
      for (const auto &entry : value.as_object()) {
        if (entry.first == "video" && entry.second.is_string()) {
          const std::string name = entry.second.as_string();
          if (name.rfind("data:", 0) == 0 || name.rfind("http", 0) == 0) out.set(entry.first, ghostane::Json(name));
          else if (data_uri) {
            const std::string bytes = read_file(videos_dir + "/" + name);
            const bool mov = name.size() >= 4 && name.substr(name.size() - 4) == ".mov";
            out.set(entry.first, ghostane::Json(std::string(mov ? "data:video/quicktime;base64," : "data:video/mp4;base64,") +
                                                base64_encode(bytes)));
          } else out.set(entry.first, ghostane::Json(videos_dir + "/" + name));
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
  std::string first_local_request;
  std::string first_case_id;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
    const std::vector<double> ref_path = float_vector(npz.at("final").values);
    const std::vector<double> ref_multi = float_vector(npz.at("multiframe_final").values);
    ghostane::Json request = ghostane::Json::object();
    request.set("input", resolve_request(c.at("http_input"), false, resolve_request));
    const std::string request_body = request.dump(-1);
    const HttpResult local = http_request(svc.port, "POST", "/v1/embeddings", request_body);
    bool decoded_ok = false;
    double cos_path = -2.0, cos_multi = -2.0, norm = 0.0, max_abs_multi = 0.0;
    int prompt_tokens = -1, total_tokens = -1;
    if (local.status == 200) {
      try {
        const ghostane::Json r = ghostane::Json::parse(local.body);
        const auto &emb = r.at("data").as_array()[0].at("embedding").as_array();
        std::vector<double> values;
        for (const ghostane::Json &x : emb) values.push_back(x.as_number());
        cos_path = cosine(values, ref_path);
        cos_multi = cosine(values, ref_multi);
        norm = l2_norm(values);
        bool finite = !values.empty();
        for (double v : values) if (!std::isfinite(v)) finite = false;
        prompt_tokens = r.at("usage").at("prompt_tokens").as_int();
        total_tokens = r.at("usage").at("total_tokens").as_int();
        decoded_ok = finite && values.size() == 1024 && prompt_tokens == c.at("token_count").as_int() &&
                     total_tokens == prompt_tokens && r.at("data").as_array()[0].at("index").as_int() == 0 &&
                     r.at("object").as_string() == "list";
        for (std::size_t i = 0; i < values.size() && i < ref_multi.size(); ++i) {
          max_abs_multi = std::max(max_abs_multi, std::fabs(values[i] - ref_multi[i]));
        }
      } catch (const std::exception &e) { std::printf("FAIL parsing response for %s: %s\n", id.c_str(), e.what()); }
    }
    const bool pass = decoded_ok && cos_path >= 0.999 && cos_multi >= 0.999 && std::fabs(norm - 1.0) <= 0.005 &&
                      c.at("multiframe").at("token_count").as_int() == c.at("token_count").as_int();
    check(pass, id + ": local path HTTP 200, tokens=" + std::to_string(prompt_tokens) +
                    " (official path+multiframe token_count=" + std::to_string(c.at("token_count").as_int()) +
                    "), dim=1024 finite, L2 norm=" + std::to_string(norm) +
                    ", cosine_vs_official_path=" + std::to_string(cos_path) +
                    ", cosine_vs_official_multiframe=" + std::to_string(cos_multi) +
                    ", max_abs_multi=" + std::to_string(max_abs_multi));
    service_ok = service_ok && pass;
    if (first_local_body.empty()) { first_local_body = local.body; first_local_request = request_body; first_case_id = id; }
    ghostane::Json data_request = ghostane::Json::object();
    data_request.set("input", resolve_request(c.at("http_input"), true, resolve_request));
    const HttpResult via_data = http_request(svc.port, "POST", "/v1/embeddings", data_request.dump(-1));
    check(via_data.status == 200 && via_data.body == local.body,
          id + ": data:video/...;base64 URI returns byte-identical response to local path");
    service_ok = service_ok && via_data.status == 200 && via_data.body == local.body;
  }

  // T25b multimodal MRL regression on the video template: all declared dims.
  {
    const ghostane::Json &first = manifest.at("cases").as_array()[0];
    const auto npz = ghostane::read_npz(ref_dir + "/" + first.at("vector_file").as_string());
    const std::vector<double> ref = float_vector(npz.at("final").values);
    bool mrl_ok = true;
    for (const int dim : {64, 128, 256, 512, 1024}) {
      ghostane::Json req = ghostane::Json::object();
      req.set("input", resolve_request(first.at("http_input"), false, resolve_request));
      req.set("dimensions", ghostane::Json(dim));
      const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", req.dump(-1));
      bool item_ok = r.status == 200;
      double cos_dim = -2.0, norm_dim = 0.0;
      if (item_ok) {
        try {
          const ghostane::Json root = ghostane::Json::parse(r.body);
          const auto &emb = root.at("data").as_array()[0].at("embedding").as_array();
          std::vector<double> values;
          for (const ghostane::Json &x : emb) values.push_back(x.as_number());
          std::vector<double> leading(ref.begin(), ref.begin() + std::min<std::size_t>(dim, ref.size()));
          const double lead_norm = l2_norm(leading);
          for (double &v : leading) v /= lead_norm;
          cos_dim = cosine(values, leading);
          norm_dim = l2_norm(values);
          bool finite = true; for (double v : values) if (!std::isfinite(v)) finite = false;
          item_ok = finite && values.size() == static_cast<std::size_t>(dim) &&
                    root.at("dimensions").as_int() == dim &&
                    root.at("usage").at("prompt_tokens").as_int() == first.at("token_count").as_int() &&
                    cos_dim >= 0.999 && std::fabs(norm_dim - 1.0) <= 0.005;
        } catch (const std::exception &e) { item_ok = false; std::printf("FAIL MRL video dim=%d: %s\n", dim, e.what()); }
      }
      check(item_ok, "T25b video " + first.at("id").as_string() + " dimensions=" + std::to_string(dim) +
                         ": HTTP " + std::to_string(r.status) + " norm=" + std::to_string(norm_dim) +
                         " cosine_vs_official_leading_d=" + std::to_string(cos_dim));
      mrl_ok = mrl_ok && item_ok;
    }
    service_ok = service_ok && mrl_ok;
  }

  const std::string corrupt_path = work_dir + "/corrupt_video.mp4";
  { std::ofstream out(corrupt_path, std::ios::binary); out << "this is not a valid video file"; }
  const std::string one_video = videos_dir + "/" + manifest.at("cases").as_array()[0].at("video").as_string();
  const std::string audio_only = videos_dir + "/audio_only_2s.m4a";
  const std::string one_image = videos_dir + "/../../wemm_vision_reference/images/square_gradient_96x96.png";
  std::vector<std::pair<std::string, HttpResult>> rejected;
  auto expect_reject = [&](const std::string &name, const std::string &body, int status,
                           const std::vector<std::string> &needles) {
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body, 120);
    bool ok = r.status == status;
    for (const std::string &n : needles) ok = ok && contains(r.body, n);
    check(ok, "reject " + name + ": HTTP " + std::to_string(r.status) + " body=" + r.body.substr(0, 240));
    rejected.emplace_back(name, r);
  };
  expect_reject("remote-http", "{\"input\":{\"video\":\"http://example.com/a.mp4\"}}", 400, {"remote", "never downloads"});
  expect_reject("remote-https", "{\"input\":{\"video\":\"https://example.com/a.mp4\"}}", 400, {"remote", "never downloads"});
  expect_reject("missing-local-file", "{\"input\":{\"video\":\"/definitely/missing/t42-video.mp4\"}}", 400, {"video file not found"});
  expect_reject("corrupt-local-file", "{\"input\":{\"video\":\"" + corrupt_path + "\"}}", 400, {"video input rejected"});
  expect_reject("corrupt-data-uri", "{\"input\":{\"video\":\"data:video/mp4;base64,bm90IGEgdmlkZW8=\"}}", 400, {"video input rejected"});
  expect_reject("unsupported-uri-scheme", "{\"input\":{\"video\":\"file:///tmp/t42.mp4\"}}", 400, {"scheme"});
  expect_reject("audio-only-container-no-video-track", "{\"input\":{\"video\":\"" + audio_only + "\"}}", 400, {"no decodable video track"});
  expect_reject("invalid-data-uri-base64", "{\"input\":{\"video\":\"data:video/mp4;base64,***\"}}", 400, {"base64"});
  expect_reject("unsupported-data-media-type", "{\"input\":{\"video\":\"data:video/webm;base64,AAAA\"}}", 400, {"video"});
  expect_reject("empty-video-reference", "{\"input\":{\"video\":\"\"}}", 400, {"empty"});
  expect_reject("non-string-video", "{\"input\":{\"video\":42}}", 400, {"video"});
  expect_reject("array-valued-video", "{\"input\":{\"video\":[\"" + one_video + "\",\"" + one_video + "\"]}}", 400, {"multiple videos"});
  expect_reject("multiple-videos-array", "{\"input\":[{\"video\":\"" + one_video + "\"},{\"video\":\"" + one_video + "\"}]}", 400, {"multiple videos"});
  expect_reject("image-and-video-object", "{\"input\":{\"image\":\"" + one_image + "\",\"video\":\"" + one_video + "\"}}", 400, {"cannot mix 'image' and 'video'"});
  expect_reject("audio-and-video-object", "{\"input\":{\"audio\":\"/tmp/a.wav\",\"video\":\"" + one_video + "\"}}", 400, {"cannot mix 'audio' and 'video'"});
  expect_reject("use-audio-in-video-true", "{\"input\":{\"video\":\"" + one_video + "\",\"use_audio_in_video\":true}}", 400, {"use_audio_in_video", "audio"});
  expect_reject("use-audio-in-video-nonboolean", "{\"input\":{\"video\":\"" + one_video + "\",\"use_audio_in_video\":\"no\"}}", 400, {"use_audio_in_video"});
  expect_reject("use-audio-in-video-without-video", "{\"input\":{\"use_audio_in_video\":false}}", 400, {"input object must contain"});
  expect_reject("non-raw-input-type-video", "{\"input\":{\"video\":\"" + one_video + "\",\"input_type\":\"query\"}}", 400, {"input_type"});
  expect_reject("prompt-name-video", "{\"input\":{\"video\":\"" + one_video + "\"},\"prompt_name\":\"query\"}", 400, {"prompt_name"});
  const HttpResult with_false = http_request(svc.port, "POST", "/v1/embeddings",
      "{\"input\":{\"video\":\"" + one_video + "\",\"use_audio_in_video\":false}}");
  check(with_false.status == 200 && with_false.body == first_local_body,
        "use_audio_in_video=false encodes visual-only video and matches prior first response (T43a boundary)");
  service_ok = service_ok && with_false.status == 200 && with_false.body == first_local_body;
  const HttpResult recovered = http_request(svc.port, "POST", "/v1/embeddings", first_local_request);
  check(recovered.status == 200 && recovered.body == first_local_body,
        "after all rejections, valid first video request returns HTTP 200 byte-identical vector (recovery: " + first_case_id + ")");
  const HttpResult text_after = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_after.status == 200 && text_after.body == text_before.body,
        "text-only request after video requests and rejections is byte-identical to before");
  service_ok = service_ok && recovered.status == 200 && recovered.body == first_local_body &&
               text_after.status == 200 && text_after.body == text_before.body;
  const std::string full_log = read_file(svc.log_path);
  bool log_ok = contains(full_log, "wemm video ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32") &&
                contains(full_log, "wemm video request ok:") &&
                contains(full_log, "text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 vision_device=cpu vision_profile=cpu-fp32") &&
                contains(full_log, "ane_layers=24") && contains(full_log, "video_tokens=20") &&
                contains(full_log, "grid=5x4x4") && contains(full_log, "frame_indices=[0,5,10,15,20,25,30,35,40]") &&
                contains(full_log, "grid=32x4x4") && contains(full_log, "video_tokens=128");
  check(log_ok, "service logs report CPU FP32 vision tower timings, private ANE text trunk and per-case video grid/indices/video_tokens");
  service_ok = service_ok && log_ok;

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
    std::fprintf(stderr, "usage: wemm_video_blackbox_tests <ghost-ane-embed> <model-dir> <reference-dir> <videos-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1], model_dir = argv[2], ref_dir = argv[3], videos_dir = argv[4];
  const std::string cache_dir = argc > 5 ? argv[5] : "";
  std::error_code ec;
  if (!fs::is_regular_file(exe, ec) || !fs::is_directory(model_dir, ec) ||
      !fs::is_regular_file(ref_dir + "/manifest.json", ec)) {
    std::printf("SKIP: executable/model/video reference artifacts not present\n");
    return 77;
  }
  bool ok = run_offline_segments(model_dir, ref_dir, videos_dir);
  const char *offline_only = std::getenv("GHOSTANE_WEMM_VIDEO_OFFLINE_ONLY");
  if (offline_only == nullptr || offline_only[0] != '1') {
    ok = run_service_tests(exe, model_dir, ref_dir, videos_dir, cache_dir) && ok;
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return (ok && g_failures == 0) ? 0 : 1;
}
