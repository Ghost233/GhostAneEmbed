// Black-box T43a acceptance tests for WeMM-Embedding-Omni-0.9B joint video-audio.
//
// Part A (offline segments, never starts the engine or touches private ANE):
// native AVFoundation+AudioToolbox joint decode of path/data-URI fixtures,
// official joint sampling grid/PTS/audio window, joint preprocessing/pixels,
// audio features, native rendered token ids, joint 3-D MRoPE positions, and
// CPU FP32 vision/audio towers against official PyTorch FP32 references.
// Part B (real service) is appended below after the offline contract.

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
#include "wemm_audio.h"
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

double cosine(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size() || a.empty()) return -2.0;
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
double cosine_rows(const float *a, const float *b, int rows, int cols) {
  double dot = 0, na = 0, nb = 0;
  for (int i = 0; i < rows * cols; ++i) { dot += double(a[i])*b[i]; na += double(a[i])*a[i]; nb += double(b[i])*b[i]; }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}
bool near(double a, double b, double eps) { return std::fabs(a - b) <= eps; }

// -------------------------- Part A: offline segments -------------------------
bool run_offline_segments(const std::string &model_dir, const std::string &ref_dir,
                          const std::string &videos_dir) {
  std::printf("\n[offline: AVFoundation+AudioToolbox joint decode, prompt, positions, CPU towers vs official]\n");
  std::string error;
  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + "/manifest.json"));
  const auto &cases = manifest.at("cases").as_array();
  if (cases.empty()) return false;
  const ghostane::Json &first_case = cases[0];
  const std::string first_video = videos_dir + "/" + first_case.at("video").as_string();

  ghostane::WemmDecodedVideoAudio probe;
  error.clear();
  check(!ghostane::decode_wemm_video_audio_source("http://example.com/a.mp4", 64, 360.0, &probe, &error) &&
            contains(error, "remote") && contains(error, "never downloads"),
        "joint decode rejects remote http URL without downloading");
  error.clear();
  check(!ghostane::decode_wemm_video_audio_source("https://example.com/a.mp4", 64, 360.0, &probe, &error) &&
            contains(error, "remote"), "joint decode rejects remote https URL without downloading");
  error.clear();
  check(!ghostane::decode_wemm_video_audio_source("file:///tmp/a.mp4", 64, 360.0, &probe, &error) &&
            contains(error, "scheme"), "joint decode rejects file:// scheme");
  error.clear();
  check(!ghostane::decode_wemm_video_audio_source("/definitely/missing/t43a-video.mp4", 64, 360.0, &probe, &error) &&
            contains(error, "not found"), "joint decode rejects missing local file");
  error.clear();
  check(!ghostane::decode_wemm_video_audio_source("data:video/mp4;base64,bm90IGEgdmlkZW8=", 64, 360.0, &probe, &error) &&
            contains(error, "data URI") && contains(error, "no decodable audio track"),
        "joint decode rejects corrupt video data URI with explicit missing-track diagnostic");
  error.clear();
  check(!ghostane::decode_wemm_video_audio_source(videos_dir + "/video_no_audio_2s.mp4", 64, 360.0, &probe, &error) &&
            contains(error, "no decodable audio track") && contains(error, "use_audio_in_video"),
        "joint decode rejects a video without an audio track with explicit use_audio_in_video diagnostic");
  error.clear();
  check(!ghostane::decode_wemm_video_audio_source(videos_dir + "/audio_only_2s.m4a", 64, 360.0, &probe, &error) &&
            contains(error, "no decodable video track"),
        "joint decode rejects an audio-only container with no video track");
  error.clear();
  check(!ghostane::decode_wemm_video_audio_source(first_video, 63, 360.0, &probe, &error) &&
            contains(error, "even"), "joint decode rejects odd max_frames");
  error.clear();
  check(!ghostane::decode_wemm_video_audio_source(first_video, 64, 0.0, &probe, &error) &&
            contains(error, "max_seconds"), "joint decode rejects non-positive max_seconds");

  std::shared_ptr<const ghostane::WemmVisionTower> vision = ghostane::WemmVisionTower::load(model_dir, &error);
  check(vision != nullptr && vision->load_info().available, "native CPU FP32 vision tower loaded: " + error);
  std::shared_ptr<const ghostane::WemmAudioTower> audio = ghostane::WemmAudioTower::load(model_dir, &error);
  check(audio != nullptr && audio->load_info().available, "native CPU FP32 audio tower loaded: " + error);
  if (!vision || !audio) return false;
  check(vision->load_info().profile == "cpu-fp32" && audio->load_info().profile == "cpu-fp32" &&
            audio->load_info().whisper_layers == 12 && audio->load_info().qformer_layers == 2,
        "honest cpu-fp32 towers: vision 12 blocks, audio Whisper-12 + Q-Former-2, 1 query/window");
  ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(model_dir + "/tokenizer.json");

  bool all_ok = true;
  for (const ghostane::Json &c : cases) {
    const std::string id = c.at("id").as_string();
    const std::string video = c.at("video").as_string();
    const std::string video_path = videos_dir + "/" + video;
    const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
    const auto &audio_feature_ref = npz.at("audio_feature");
    const auto &audio_embeds_ref = npz.at("audio_embeds");
    const auto &pixels_ref = npz.at("pixel_values_videos");
    const auto &video_embeds_ref = npz.at("video_embeds");

    ghostane::WemmDecodedVideoAudio decoded;
    error.clear();
    const bool decoded_ok = ghostane::decode_wemm_video_audio_source(video_path, 64, 360.0, &decoded, &error);
    check(decoded_ok, id + ": native joint AV decode succeeds" + (decoded_ok ? "" : ": " + error));
    all_ok = all_ok && decoded_ok;
    if (!decoded_ok) continue;

    const ghostane::Json &jt = c.at("joint_trace");
    bool meta_ok = near(decoded.plan.start_seconds, jt.at("start").as_number(), 1e-6) &&
                   near(decoded.plan.end_seconds, jt.at("end").as_number(), 1e-6) &&
                   near(decoded.plan.video_end_seconds, jt.at("video_end").as_number(), 1e-6) &&
                   near(decoded.plan.fps, jt.at("fps").as_number(), 1e-6) &&
                   decoded.plan.frames == c.at("sampled_frames").as_int() &&
                   static_cast<int>(decoded.frames.size()) == c.at("sampled_frames").as_int() &&
                   static_cast<int>(decoded.audio_samples.size()) == c.at("audio_samples").as_int() &&
                   decoded.plan.audio_chunks == c.at("audio_chunks").as_int() &&
                   decoded.plan.audio_tokens == c.at("audio_tokens").as_int() &&
                   decoded.plan.max_pixels == jt.at("max_pixels").as_int() &&
                   decoded.plan.total_pixels == static_cast<long long>(jt.at("total_pixels").as_number()) &&
                   near(decoded.source_fps, c.at("source_fps").as_number(), 0.02);
    meta_ok = meta_ok && near(decoded.plan.duration_seconds,
                              jt.at("video_end").as_number() - jt.at("start").as_number(), 1e-6);
    const auto &ref_ts = c.at("frame_timestamps").as_array();
    meta_ok = meta_ok && decoded.frame_timestamps.size() == ref_ts.size() &&
               decoded.frame_pts.size() == ref_ts.size() && decoded.frame_indices.size() == ref_ts.size();
    for (std::size_t i = 0; meta_ok && i < ref_ts.size(); ++i) {
      meta_ok = near(decoded.frame_timestamps[i], ref_ts[i].as_number(), 1e-4);
    }
    check(meta_ok, id + ": joint window/fps/frames=" + std::to_string(decoded.plan.frames) +
                       ", samples=" + std::to_string(decoded.audio_samples.size()) +
                       ", chunks=" + std::to_string(decoded.plan.audio_chunks) +
                       ", budget max_pixels=" + std::to_string(decoded.plan.max_pixels) +
                       " and actual source PTS timestamps match official trace");
    all_ok = all_ok && meta_ok;

    // Audio feature extraction from native AudioToolbox waveform.
    ghostane::DecodedAudio decoded_audio;
    decoded_audio.samples = decoded.audio_samples;
    decoded_audio.source_kind = "video-audio";
    ghostane::WemmAudioFeatures features;
    error.clear();
    const bool feat_ok = ghostane::prepare_wemm_audio_features(decoded_audio, &features, &error);
    check(feat_ok && features.chunks == c.at("audio_chunks").as_int() &&
              features.audio_tokens == c.at("audio_tokens").as_int() &&
              features.input_features.size() == audio_feature_ref.values.size(),
          id + ": native Whisper log-mel features shape " + std::to_string(features.chunks) +
              " chunks x80x3000, audio_tokens=" + std::to_string(features.audio_tokens) +
              (feat_ok ? "" : " error=" + error));
    all_ok = all_ok && feat_ok;
    if (!feat_ok) continue;
    double feat_max_abs = 0.0, feat_sq = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < features.input_features.size(); ++i) {
      const double d = std::fabs(double(features.input_features[i]) - double(audio_feature_ref.values[i]));
      feat_max_abs = std::max(feat_max_abs, d);
      feat_sq += double(features.input_features[i]) * features.input_features[i];
      ref_sq += double(audio_feature_ref.values[i]) * audio_feature_ref.values[i];
    }
    // Native feature extraction is CPU FP32; PCM cases should be exact, AAC
    // cases differ only through independent AudioToolbox/PyAV decoder resampling.
    const double feat_cos = (feat_sq > 0 && ref_sq > 0)
        ? ([&] { double dot=0, na=0, nb=0; for (std::size_t i=0;i<features.input_features.size();++i) {dot+=double(features.input_features[i])*audio_feature_ref.values[i]; na+=double(features.input_features[i])*features.input_features[i]; nb+=double(audio_feature_ref.values[i])*audio_feature_ref.values[i];} return dot/std::sqrt(na*nb); }())
        : -2.0;
    check(feat_cos >= 0.999, id + ": native mel features vs official max_abs=" + std::to_string(feat_max_abs) +
                             " cosine=" + std::to_string(feat_cos));
    all_ok = all_ok && feat_cos >= 0.999;

    // CPU FP32 audio tower isolated compute segment on the official features.
    ghostane::WemmAudioFeatures official_features = features;
    official_features.input_features.assign(audio_feature_ref.values.begin(), audio_feature_ref.values.end());
    ghostane::WemmAudioStats official_audio_stats, native_audio_stats;
    std::vector<float> tower_from_ref, tower_from_native;
    error.clear();
    const bool official_audio_ok = audio->project(official_features, &tower_from_ref, &official_audio_stats, &error);
    const bool native_audio_ok = audio->project(features, &tower_from_native, &native_audio_stats, &error);
    bool ref_audio_shape = official_audio_ok && tower_from_ref.size() == audio_embeds_ref.values.size();
    const double ref_audio_cos = ref_audio_shape ? cosine_rows(tower_from_ref.data(), audio_embeds_ref.values.data(), 1, static_cast<int>(tower_from_ref.size())) : -2.0;
    double ref_audio_min = 1.0;
    const int audio_rows = static_cast<int>(audio_embeds_ref.values.size() / 1024);
    for (int r = 0; ref_audio_shape && r < audio_rows; ++r) {
      ref_audio_min = std::min(ref_audio_min, cosine_rows(tower_from_ref.data() + static_cast<std::size_t>(r) * 1024,
                                                           audio_embeds_ref.values.data() + static_cast<std::size_t>(r) * 1024, 1, 1024));
    }
    check(ref_audio_shape && ref_audio_cos >= 0.9999 && ref_audio_min >= 0.999,
          id + ": CPU FP32 audio tower on official features vs official audio_embeds flat_cos=" +
              std::to_string(ref_audio_cos) + " token_min=" + std::to_string(ref_audio_min));
    all_ok = all_ok && ref_audio_shape && ref_audio_cos >= 0.9999;
    const bool native_audio_shape = native_audio_ok && tower_from_native.size() == audio_embeds_ref.values.size();
    const double native_audio_cos = native_audio_shape ? cosine_rows(tower_from_native.data(), audio_embeds_ref.values.data(), 1, static_cast<int>(tower_from_native.size())) : -2.0;
    check(native_audio_shape && native_audio_cos >= 0.999,
          id + ": native decoded audio -> CPU FP32 audio tower vs official audio_embeds flat_cos=" +
              std::to_string(native_audio_cos));
    all_ok = all_ok && native_audio_shape && native_audio_cos >= 0.999;

    // Joint video preprocessing and pixels.
    ghostane::WemmVideoPreprocessInfo prepared;
    error.clear();
    const bool prep_ok = ghostane::prepare_wemm_joint_video_inputs(decoded.frames, decoded.plan.max_pixels,
                                                                   decoded.plan.total_pixels, &prepared, &error);
    const auto &grid_json = c.at("video_grid_thw").as_array();
    const int grid_t = grid_json[0].as_int(), grid_h = grid_json[1].as_int(), grid_w = grid_json[2].as_int();
    check(prep_ok && prepared.grid_t == grid_t && prepared.grid_h == grid_h && prepared.grid_w == grid_w &&
              prepared.patches == grid_t * grid_h * grid_w && prepared.padded_frames == grid_t * 2 &&
              prepared.sampled_frames == c.at("sampled_frames").as_int() &&
              prepared.merged_tokens == c.at("video_tokens").as_int() &&
              prepared.pixel_values.size() == pixels_ref.values.size(),
          id + ": joint preprocessing grid " + std::to_string(prepared.grid_t) + "x" + std::to_string(prepared.grid_h) +
              "x" + std::to_string(prepared.grid_w) + " resized " + std::to_string(prepared.resized_width) +
              "x" + std::to_string(prepared.resized_height) + " patches=" + std::to_string(prepared.patches) +
              " merged_tokens=" + std::to_string(prepared.merged_tokens) + (prep_ok ? "" : " error=" + error));
    all_ok = all_ok && prep_ok;
    if (!prep_ok) continue;
    double pixel_max_abs = 0.0;
    for (std::size_t i = 0; i < prepared.pixel_values.size(); ++i) {
      pixel_max_abs = std::max(pixel_max_abs, std::fabs(double(prepared.pixel_values[i]) - pixels_ref.values[i]));
    }
    const double pixel_cos = cosine_rows(prepared.pixel_values.data(), pixels_ref.values.data(), 1,
                                         static_cast<int>(prepared.pixel_values.size()));
    const int slice_values = grid_h * grid_w * 1536;
    double min_slice_cos = 1.0;
    for (int t = 0; t < grid_t; ++t) {
      const std::size_t off = static_cast<std::size_t>(t) * slice_values;
      if (off + slice_values <= pixels_ref.values.size()) {
        min_slice_cos = std::min(min_slice_cos, cosine_rows(prepared.pixel_values.data() + off,
                                                              pixels_ref.values.data() + off, 1, slice_values));
      }
    }
    check(pixel_cos >= 0.9999 && min_slice_cos >= 0.999 && pixel_max_abs <= 0.05,
          id + ": native AVFoundation pixels vs official joint pixels max_abs=" + std::to_string(pixel_max_abs) +
              " cos=" + std::to_string(pixel_cos) + " slice_min=" + std::to_string(min_slice_cos));
    all_ok = all_ok && pixel_cos >= 0.9999 && min_slice_cos >= 0.999;

    ghostane::WemmVisionStats ref_vision_stats, native_vision_stats;
    std::vector<float> vision_from_ref, vision_from_native;
    error.clear();
    const bool ref_vision_ok = vision->project(prepared, &vision_from_native, &native_vision_stats, &error);
    ghostane::WemmVideoPreprocessInfo official_prepared = prepared;
    official_prepared.pixel_values.assign(pixels_ref.values.begin(), pixels_ref.values.end());
    const bool official_vision_ok = vision->project(official_prepared, &vision_from_ref, &ref_vision_stats, &error);
    const bool ref_vision_shape = official_vision_ok && vision_from_ref.size() == video_embeds_ref.values.size();
    const double ref_vision_cos = ref_vision_shape ? cosine_rows(vision_from_ref.data(), video_embeds_ref.values.data(), 1, static_cast<int>(vision_from_ref.size())) : -2.0;
    double ref_vision_min = 1.0;
    const int video_tokens = c.at("video_tokens").as_int();
    for (int r = 0; ref_vision_shape && r < video_tokens; ++r) {
      ref_vision_min = std::min(ref_vision_min, cosine_rows(vision_from_ref.data() + static_cast<std::size_t>(r) * 1024,
                                                             video_embeds_ref.values.data() + static_cast<std::size_t>(r) * 1024, 1, 1024));
    }
    check(ref_vision_shape && ref_vision_cos >= 0.99999 && ref_vision_min >= 0.9999,
          id + ": CPU FP32 vision tower on official joint pixels vs official video_embeds flat_cos=" +
              std::to_string(ref_vision_cos) + " token_min=" + std::to_string(ref_vision_min));
    all_ok = all_ok && ref_vision_shape && ref_vision_cos >= 0.99999;
    const bool native_vision_shape = ref_vision_ok && vision_from_native.size() == video_embeds_ref.values.size();
    const double native_vision_cos = native_vision_shape ? cosine_rows(vision_from_native.data(), video_embeds_ref.values.data(), 1, static_cast<int>(vision_from_native.size())) : -2.0;
    check(native_vision_shape && native_vision_cos >= 0.999,
          id + ": native decoded pixels -> CPU FP32 vision tower vs official video_embeds flat_cos=" +
              std::to_string(native_vision_cos));
    all_ok = all_ok && native_vision_shape && native_vision_cos >= 0.999;

    // Joint prompt token ids and positions from actual decoded PTS.
    const std::string canonical = c.at("canonical_text").as_string();
    const bool split_ok = ghostane::wemm_split_canonical_video_audio_prompt(canonical, nullptr, nullptr, &error);
    std::vector<double> token_timestamps;
    const bool ts_ok = split_ok && ghostane::wemm_video_token_timestamps(decoded.frame_timestamps, prepared.grid_t,
                                                                         &token_timestamps, &error);
    std::vector<int> groups;
    const bool group_ok = ghostane::wemm_joint_audio_group_tokens(features.audio_tokens, prepared.grid_t,
                                                                 decoded.plan.fps, &groups, &error);
    const auto &ref_groups = c.at("audio_group_tokens").as_array();
    bool groups_match = group_ok && groups.size() == ref_groups.size();
    for (std::size_t i = 0; groups_match && i < groups.size(); ++i) groups_match = groups[i] == ref_groups[i].as_int();
    check(groups_match,
          id + ": audio_pad group allocation matches official [" + std::to_string(groups.empty() ? 0 : groups.front()) +
              ",...," + std::to_string(groups.empty() ? 0 : groups.back()) + "] across " +
              std::to_string(groups.size()) + " temporal blocks");
    all_ok = all_ok && groups_match;

    std::string before, after;
    const bool sides_ok = ts_ok && ghostane::wemm_split_canonical_video_audio_prompt(canonical, &before, &after, &error);
    std::vector<int> ids;
    const std::string rendered = sides_ok ? ghostane::wemm_render_video_audio_prompt(before, after, grid_t, grid_h, grid_w,
                                                                                      token_timestamps, groups) : std::string();
    const bool tok_ok = sides_ok && tokenizer.encode_rendered_prompt(rendered, &ids, &error);
    const auto &ref_ids = c.at("input_ids").as_array();
    bool ids_equal = tok_ok && ids.size() == ref_ids.size();
    for (std::size_t i = 0; ids_equal && i < ids.size(); ++i) ids_equal = ids[i] == ref_ids[i].as_int();
    check(ids_equal && !ids.empty() && ids.back() == 248077,
          id + ": native joint prompt tokenizes to official input_ids exactly (" + std::to_string(ids.size()) +
              " tokens, trailing <embedding>=248077)");
    all_ok = all_ok && ids_equal;
    if (!ids_equal) continue;

    std::vector<int> pt, ph, pw;
    const bool pos_built = ghostane::wemm_build_video_audio_position_ids(ids, grid_t, grid_h, grid_w, groups,
                                                                         &pt, &ph, &pw, &error);
    const auto &ref_pos = c.at("position_ids").as_array();
    bool pos_equal = pos_built && pt.size() == ref_ids.size();
    for (std::size_t i = 0; pos_equal && i < pt.size(); ++i) {
      pos_equal = pt[i] == ref_pos[0].as_array()[i].as_int() &&
                  ph[i] == ref_pos[1].as_array()[i].as_int() &&
                  pw[i] == ref_pos[2].as_array()[i].as_int();
    }
    check(pos_equal, id + ": T/H/W joint 3-D MRoPE position ids match official processor [3,1," +
                         std::to_string(ids.size()) + "]");
    all_ok = all_ok && pos_equal;
    std::printf("     %s: grid=%dx%dx%d patches=%d video_tokens=%d audio_tokens=%d tokens=%d "
                "pixel_cos=%.9f tower_flat=%.9f tower_native_cos=%.9f audio_flat=%.9f audio_native_cos=%.9f\n",
                id.c_str(), grid_t, grid_h, grid_w, prepared.patches, video_tokens, features.audio_tokens,
                static_cast<int>(ids.size()), pixel_cos, ref_vision_cos, native_vision_cos, ref_audio_cos, native_audio_cos);
  }

  // Data URI path: local path and data:video/...;base64 must decode identical
  // sampled frames and audio samples for MOV (PCM) and MP4 (AAC stereo).
  for (const char *video_name : {"video_motion_tone_2s.mov", "video_chord_gradient_4s.mp4"}) {
    const std::string path = videos_dir + "/" + video_name;
    const std::string suffix = std::strstr(video_name, ".mov") != nullptr ? ".mov" : ".mp4";
    const std::string mime = suffix == ".mov" ? "data:video/quicktime;base64," : "data:video/mp4;base64,";
    ghostane::WemmDecodedVideoAudio local, via_uri;
    error.clear();
    const bool local_ok = ghostane::decode_wemm_video_audio_source(path, 64, 360.0, &local, &error);
    const bool uri_ok = ghostane::decode_wemm_video_audio_source(mime + base64_encode(read_file(path)), 64, 360.0, &via_uri, &error);
    bool same = local_ok && uri_ok && local.frame_indices == via_uri.frame_indices &&
                local.frame_timestamps == via_uri.frame_timestamps &&
                local.audio_samples.size() == via_uri.audio_samples.size() &&
                local.frames.size() == via_uri.frames.size();
    for (std::size_t i = 0; same && i < local.frames.size(); ++i) same = local.frames[i].rgb == via_uri.frames[i].rgb;
    for (std::size_t i = 0; same && i < local.audio_samples.size(); ++i) same = local.audio_samples[i] == via_uri.audio_samples[i];
    check(same, std::string(video_name) + ": data:video URI decode matches local path frames/timestamps/audio samples exactly");
    all_ok = all_ok && same;
  }
  return all_ok;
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

// -------------------------- Part B: real service ----------------------------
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
  s.exited = true;
  s.exit_status = status;
}

bool run_service_tests(const std::string &exe, const std::string &model_dir, const std::string &ref_dir,
                       const std::string &videos_dir, const std::string &cache_dir_arg) {
  std::printf("\n[real service: joint toggle true/false, path/data URI, MRL, rejections, recovery]\n");
  const std::string work_dir = make_temp_dir("ghostane-t43a-bb");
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
            contains(log, "wemm audio tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu") &&
            contains(log, "modalities=[text,image,video,audio]") &&
            contains(log, "text_trunk=device=privateANE+CPU profile=ane-fp16+cpu-fp32"),
        "startup log reports CPU FP32 vision+audio towers and private ANE+CPU text trunk");
  bool service_ok = true;

  const HttpResult props = http_request(svc.port, "GET", "/props", "");
  const HttpResult props2 = http_request(svc.port, "GET", "/props", "");
  check(props.status == 200 && props.body == props2.body, "GET /props 200 and repeat deterministic");
  bool props_ok = false;
  try {
    const ghostane::Json p = ghostane::Json::parse(props.body);
    const auto &mods = p.at("modalities").as_array();
    props_ok = p.at("id").as_string() == "wemm-embedding-omni-0.9b" && mods.size() == 4 &&
               mods[0].as_string() == "text" && mods[1].as_string() == "image" &&
               mods[2].as_string() == "video" && mods[3].as_string() == "audio" &&
               p.at("compute_units").as_string() == "privateANE+CPU";
  } catch (const std::exception &e) { std::printf("FAIL parsing /props: %s\n", e.what()); }
  check(props_ok, "/props declares text,image,video,audio and privateANE+CPU trunk");
  service_ok = service_ok && props_ok;

  const std::string text_body = "{\"input\":\"hello\"}";
  const HttpResult text_before = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_before.status == 200 && contains(text_before.body, "\"embedding\""), "T23 text-only baseline HTTP 200");
  service_ok = service_ok && text_before.status == 200;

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
  ghostane::Json first_local_input;
  std::string first_visual_body;
  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const auto npz = ghostane::read_npz(ref_dir + "/" + c.at("vector_file").as_string());
    const std::vector<double> ref_joint = std::vector<double>(npz.at("final").values.begin(), npz.at("final").values.end());
    const std::vector<double> ref_visual = std::vector<double>(npz.at("visual_final").values.begin(), npz.at("visual_final").values.end());
    ghostane::Json request = ghostane::Json::object();
    ghostane::Json resolved = resolve_request(c.at("http_input"), false, resolve_request);
    request.set("input", resolved);
    const std::string request_body = request.dump(-1);
    const HttpResult local = http_request(svc.port, "POST", "/v1/embeddings", request_body);
    bool decoded_ok = false;
    double cos_joint = -2.0, norm = 0.0;
    int prompt_tokens = -1, total_tokens = -1;
    if (local.status == 200) {
      try {
        const ghostane::Json r = ghostane::Json::parse(local.body);
        const auto &emb = r.at("data").as_array()[0].at("embedding").as_array();
        std::vector<double> values;
        for (const ghostane::Json &x : emb) values.push_back(x.as_number());
        cos_joint = cosine(values, ref_joint);
        double sum = 0.0;
        bool finite = !values.empty();
        for (double v : values) { if (!std::isfinite(v)) finite = false; sum += v * v; }
        norm = std::sqrt(sum);
        prompt_tokens = r.at("usage").at("prompt_tokens").as_int();
        total_tokens = r.at("usage").at("total_tokens").as_int();
        decoded_ok = finite && values.size() == 1024 && prompt_tokens == c.at("token_count").as_int() &&
                     total_tokens == prompt_tokens && r.at("data").as_array()[0].at("index").as_int() == 0;
      } catch (const std::exception &e) { std::printf("FAIL parsing joint response for %s: %s\n", id.c_str(), e.what()); }
    }
    const bool pass = decoded_ok && cos_joint >= 0.999 && std::fabs(norm - 1.0) <= 0.005;
    check(pass, id + ": use_audio_in_video=true local path HTTP " + std::to_string(local.status) +
                    ", tokens=" + std::to_string(prompt_tokens) + " (official=" +
                    std::to_string(c.at("token_count").as_int()) + "), dim=1024 finite, L2 norm=" +
                    std::to_string(norm) + ", cosine_vs_official_joint=" + std::to_string(cos_joint));
    service_ok = service_ok && pass;
    if (first_local_body.empty()) {
      first_local_body = local.body; first_local_request = request_body; first_local_input = resolved;
    }
    const HttpResult via_data = http_request(svc.port, "POST", "/v1/embeddings",
        [&] { ghostane::Json q = ghostane::Json::object(); q.set("input", resolve_request(c.at("http_input"), true, resolve_request)); return q.dump(-1); }());
    check(via_data.status == 200 && via_data.body == local.body,
          id + ": data:video/...;base64 URI returns byte-identical joint response to local path");
    service_ok = service_ok && via_data.status == 200 && via_data.body == local.body;

    // Same video with use_audio_in_video=false/omitted must follow the visual-only reference.
    ghostane::Json visual_request = ghostane::Json::object();
    visual_request.set("input", resolve_request(c.at("visual_http_input"), false, resolve_request));
    const HttpResult visual = http_request(svc.port, "POST", "/v1/embeddings", visual_request.dump(-1));
    bool visual_ok = false;
    double visual_cos = -2.0, visual_norm = 0.0;
    int visual_tokens = -1;
    if (visual.status == 200) {
      try {
        const ghostane::Json r = ghostane::Json::parse(visual.body);
        const auto &emb = r.at("data").as_array()[0].at("embedding").as_array();
        std::vector<double> values;
        for (const ghostane::Json &x : emb) values.push_back(x.as_number());
        visual_cos = cosine(values, ref_visual);
        double sum = 0.0; for (double v : values) sum += v * v;
        visual_norm = std::sqrt(sum);
        visual_tokens = r.at("usage").at("prompt_tokens").as_int();
        visual_ok = visual_tokens == c.at("visual").at("token_count").as_int() && visual_cos >= 0.999 &&
                    std::fabs(visual_norm - 1.0) <= 0.005;
      } catch (const std::exception &e) { std::printf("FAIL parsing visual response for %s: %s\n", id.c_str(), e.what()); }
    }
    const double joint_vs_visual = cosine(
        [&] { const auto r=ghostane::Json::parse(local.body); std::vector<double> v; for(const auto &x:r.at("data").as_array()[0].at("embedding").as_array()) v.push_back(x.as_number()); return v; }(),
        [&] { const auto r=ghostane::Json::parse(visual.body); std::vector<double> v; for(const auto &x:r.at("data").as_array()[0].at("embedding").as_array()) v.push_back(x.as_number()); return v; }());
    check(visual_ok && local.body != visual.body && joint_vs_visual < 0.95,
          id + ": use_audio_in_video=false/omitted visual-only tokens=" + std::to_string(visual_tokens) +
              " cosine_vs_official_visual=" + std::to_string(visual_cos) +
              ", joint_vs_visual_cosine=" + std::to_string(joint_vs_visual) + " (distinct vectors)");
    service_ok = service_ok && visual_ok && local.body != visual.body;
    if (first_visual_body.empty()) first_visual_body = visual.body;

    const std::string current_log = read_file(svc.log_path);
    const std::string ok_key = "wemm video audio request ok: toggle=use_audio_in_video=true tokens=" +
        std::to_string(c.at("token_count").as_int()) + " chunks=";
    bool log_ok = contains(current_log, ok_key) &&
                  contains(current_log, "video_tokens=" + std::to_string(c.at("video_tokens").as_int()) +
                                            " audio_tokens=" + std::to_string(c.at("audio_tokens").as_int()) +
                                            " audio_groups=" + std::to_string(c.at("video_grid_thw").as_array()[0].as_int())) &&
                  contains(current_log, "text_trunk_device=privateANE+CPU") &&
                  contains(current_log, "vision_device=cpu") && contains(current_log, "audio_device=cpu") &&
                  contains(current_log, "ane_layers=24");
    check(log_ok, id + ": service log reports joint request, 24 ANE layers, video/audio tokens and CPU towers");
    service_ok = service_ok && log_ok;
  }

  // T25b MRL at all declared WeMM dimensions on the first joint reference.
  {
    const ghostane::Json &first = manifest.at("cases").as_array()[0];
    const auto npz = ghostane::read_npz(ref_dir + "/" + first.at("vector_file").as_string());
    const std::vector<double> ref(npz.at("final").values.begin(), npz.at("final").values.end());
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
          std::vector<double> values;
          for (const ghostane::Json &x : root.at("data").as_array()[0].at("embedding").as_array()) values.push_back(x.as_number());
          std::vector<double> leading(ref.begin(), ref.begin() + dim);
          double sum = 0.0; for (double v : leading) sum += v * v;
          const double ln = std::sqrt(sum);
          for (double &v : leading) v /= ln;
          cos_dim = cosine(values, leading);
          sum = 0.0; for (double v : values) sum += v * v; norm_dim = std::sqrt(sum);
          bool finite = true; for (double v : values) if (!std::isfinite(v)) finite = false;
          item_ok = finite && values.size() == static_cast<std::size_t>(dim) && cos_dim >= 0.999 &&
                    std::fabs(norm_dim - 1.0) <= 0.005 &&
                    root.at("usage").at("prompt_tokens").as_int() == first.at("token_count").as_int();
        } catch (const std::exception &e) { item_ok = false; std::printf("FAIL MRL joint dim=%d: %s\n", dim, e.what()); }
      }
      check(item_ok, "T25b joint MRL dimensions=" + std::to_string(dim) + ": HTTP " + std::to_string(r.status) +
                         " norm=" + std::to_string(norm_dim) + " cosine_vs_official_leading_d=" + std::to_string(cos_dim));
      mrl_ok = mrl_ok && item_ok;
    }
    service_ok = service_ok && mrl_ok;
  }

  // Mixed string/object batch: plan_flat_sample must carry AudioInVideo media.
  {
    const ghostane::Json &first = manifest.at("cases").as_array()[0];
    ghostane::Json arr = ghostane::Json::array();
    arr.push(ghostane::Json("hello"));
    ghostane::Json obj = ghostane::Json::object();
    obj.set("video", ghostane::Json(videos_dir + "/" + first.at("video").as_string()));
    obj.set("use_audio_in_video", ghostane::Json(true));
    arr.push(obj);
    ghostane::Json req = ghostane::Json::object(); req.set("input", arr);
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", req.dump(-1));
    bool batch_ok = false; double batch_cos = -2.0;
    if (r.status == 200) {
      try {
        const ghostane::Json root = ghostane::Json::parse(r.body);
        const auto &data = root.at("data").as_array();
        std::vector<double> second;
        for (const ghostane::Json &x : data[1].at("embedding").as_array()) second.push_back(x.as_number());
        const auto npz = ghostane::read_npz(ref_dir + "/" + first.at("vector_file").as_string());
        std::vector<double> ref(npz.at("final").values.begin(), npz.at("final").values.end());
        batch_cos = cosine(second, ref);
        batch_ok = data.size() == 2 && second.size() == 1024 && batch_cos >= 0.999;
      } catch (const std::exception &e) { std::printf("FAIL mixed batch parse: %s\n", e.what()); }
    }
    check(batch_ok, "mixed batch ['hello',{video,use_audio_in_video:true}] keeps both vectors and joint video vector cosine=" +
                        std::to_string(batch_cos));
    service_ok = service_ok && batch_ok;
  }

  const std::string corrupt_path = work_dir + "/corrupt_video.mp4";
  { std::ofstream out(corrupt_path, std::ios::binary); out << "this is not a valid video file"; }
  const std::string one_video = videos_dir + "/" + manifest.at("cases").as_array()[0].at("video").as_string();
  const std::string no_audio = videos_dir + "/video_no_audio_2s.mp4";
  const std::string audio_only = videos_dir + "/audio_only_2s.m4a";
  auto expect_reject = [&](const std::string &name, const std::string &body, const std::vector<std::string> &needles) {
    const HttpResult r = http_request(svc.port, "POST", "/v1/embeddings", body, 120);
    bool ok = r.status == 400;
    for (const std::string &n : needles) ok = ok && contains(r.body, n);
    check(ok, "reject " + name + ": HTTP " + std::to_string(r.status) + " body=" + r.body.substr(0, 240));
    service_ok = service_ok && ok;
  };
  expect_reject("no-audio-video-with-use-audio-true",
                "{\"input\":{\"video\":\"" + no_audio + "\",\"use_audio_in_video\":true}}",
                {"use_audio_in_video", "no decodable audio track"});
  expect_reject("audio-only-container-with-use-audio-true",
                "{\"input\":{\"video\":\"" + audio_only + "\",\"use_audio_in_video\":true}}",
                {"no decodable video track"});
  expect_reject("corrupt-local-video-with-use-audio-true",
                "{\"input\":{\"video\":\"" + corrupt_path + "\",\"use_audio_in_video\":true}}",
                {"use_audio_in_video"});
  expect_reject("corrupt-data-uri-with-use-audio-true",
                "{\"input\":{\"video\":\"data:video/mp4;base64,bm90IGEgdmlkZW8=\",\"use_audio_in_video\":true}}",
                {"data URI"});
  expect_reject("remote-http-video", "{\"input\":{\"video\":\"http://example.com/a.mp4\",\"use_audio_in_video\":true}}",
                {"remote", "never downloads"});
  expect_reject("remote-https-video", "{\"input\":{\"video\":\"https://example.com/a.mp4\",\"use_audio_in_video\":true}}",
                {"remote", "never downloads"});
  expect_reject("missing-local-file",
                "{\"input\":{\"video\":\"/definitely/missing/t43a-video.mp4\",\"use_audio_in_video\":true}}",
                {"not found"});
  expect_reject("unsupported-uri-scheme",
                "{\"input\":{\"video\":\"file:///tmp/t43a.mp4\",\"use_audio_in_video\":true}}", {"scheme"});
  expect_reject("invalid-base64", "{\"input\":{\"video\":\"data:video/mp4;base64,***\",\"use_audio_in_video\":true}}",
                {"base64"});
  expect_reject("nonboolean-toggle", "{\"input\":{\"video\":\"" + one_video + "\",\"use_audio_in_video\":\"yes\"}}", {"boolean"});
  expect_reject("toggle-without-video", "{\"input\":{\"text\":\"hi\",\"use_audio_in_video\":true}}",
                {"requires a 'video' field"});
  expect_reject("toggle-true-with-separate-audio",
                "{\"input\":{\"video\":\"" + one_video + "\",\"audio\":\"/tmp/a.wav\",\"use_audio_in_video\":true}}",
                {"use_audio_in_video", "omit"});
  expect_reject("audio-and-video-mixed-fields",
                "{\"input\":{\"audio\":\"/tmp/a.wav\",\"video\":\"" + one_video + "\"}}",
                {"separate audio", "omit 'audio'"});
  expect_reject("explicit-reversed-audio-video-pair",
                "{\"input\":{\"text\":\"<|audio|> over <|video|>\",\"video\":\"" + one_video + "\",\"use_audio_in_video\":true}}",
                {"adjacent", "<|video|> <|audio|>"});
  expect_reject("explicit-separated-video-audio-pair",
                "{\"input\":{\"text\":\"<|video|> text <|audio|>\",\"video\":\"" + one_video + "\",\"use_audio_in_video\":true}}",
                {"adjacent"});
  expect_reject("explicit-video-only-placeholder-appended-audio",
                "{\"input\":{\"text\":\"video <|video|> only\",\"video\":\"" + one_video + "\",\"use_audio_in_video\":true}}",
                {"adjacent"});

  // Explicit false is byte-identical to omitted visual-only on the first case.
  {
    const ghostane::Json &first = manifest.at("cases").as_array()[0];
    ghostane::Json vreq = ghostane::Json::object();
    vreq.set("input", resolve_request(first.at("visual_http_input"), false, resolve_request));
    const std::string explicit_body = [&] {
      // First visual input is a flat object; append use_audio_in_video=false.
      ghostane::Json input = vreq.at("input");
      ghostane::Json input2 = ghostane::Json::object();
      for (const auto &entry : input.as_object()) input2.set(entry.first, entry.second);
      input2.set("use_audio_in_video", ghostane::Json(false));
      ghostane::Json q = ghostane::Json::object(); q.set("input", input2); return q.dump(-1);
    }();
    const HttpResult with_false = http_request(svc.port, "POST", "/v1/embeddings", explicit_body);
    check(with_false.status == 200 && with_false.body == first_visual_body,
          "use_audio_in_video=false is byte-identical to omitted visual-only encoding (T42 path preserved)");
    service_ok = service_ok && with_false.status == 200 && with_false.body == first_visual_body;
  }
  const HttpResult recovered = http_request(svc.port, "POST", "/v1/embeddings", first_local_request);
  check(recovered.status == 200 && recovered.body == first_local_body,
        "after all joint rejections, first joint request recovers byte-identically");
  const HttpResult text_after = http_request(svc.port, "POST", "/v1/embeddings", text_body);
  check(text_after.status == 200 && text_after.body == text_before.body,
        "text-only request after joint requests/rejections is byte-identical to before");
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
    std::fprintf(stderr, "usage: wemm_video_audio_blackbox_tests <ghost-ane-embed> <model-dir> <reference-dir> <videos-dir> [cache-dir]\n");
    return 2;
  }
  const std::string exe = argv[1], model_dir = argv[2], ref_dir = argv[3], videos_dir = argv[4];
  std::error_code ec;
  if (!fs::is_regular_file(exe, ec) || !fs::is_directory(model_dir, ec) ||
      !fs::is_regular_file(ref_dir + "/manifest.json", ec)) {
    std::printf("SKIP: executable/model/joint reference artifacts not present\n");
    return 77;
  }
  bool ok = run_offline_segments(model_dir, ref_dir, videos_dir);
  const char *offline_only = std::getenv("GHOSTANE_WEMM_VIDEO_AUDIO_OFFLINE_ONLY");
  if (offline_only == nullptr || offline_only[0] != '1') {
    const std::string cache_dir = argc > 5 ? argv[5] : "";
    ok = run_service_tests(exe, model_dir, ref_dir, videos_dir, cache_dir) && ok;
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return (ok && g_failures == 0) ? 0 : 1;
}
