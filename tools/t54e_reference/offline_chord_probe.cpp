// T54e external offline probe: native CPU FP32 media analysis for one joint
// video-audio fixture vs an official reference .npz. No ANE is touched.
//
// Build (macOS, external acceptance only; native engine never invokes this):
//   c++ -O2 -std=c++20 -arch arm64 -I src tools/t54e_reference/offline_chord_probe.cpp \
//     -o /tmp/t54e_offline_probe build/libghostane_core.a \
//     -framework Accelerate -framework AudioToolbox -framework AVFoundation \
//     -framework CoreMedia -framework CoreVideo -framework CoreFoundation \
//     -framework CoreGraphics -framework CoreML -framework Foundation \
//     -framework ImageIO -framework IOSurface \
//     /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib/libicucore.tbd \
//     /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib/libz.tbd
//
// Usage:
//   /tmp/t54e_offline_probe --model-dir M --video V --ref-npz N --dump-dir D --out-json O
//
// Dumps native audio features/pixels/audio samples into D and writes isolated
// compute-segment + frontend comparisons to O.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "wemm_audio.h"
#include "wemm_npz.h"
#include "wemm_video.h"
#include "wemm_vision.h"

using namespace ghostane;

static double cosine(const float *a, const float *b, std::size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    double x = a[i], y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

static void diff_stats(const std::vector<float> &a, const std::vector<float> &b, double *cos,
                       double *max_abs, double *mean_abs) {
  const std::size_t n = std::min(a.size(), b.size());
  double mx = 0.0, sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    mx = std::max(mx, d);
    sum += d;
  }
  *cos = cosine(a.data(), b.data(), n);
  *max_abs = mx;
  *mean_abs = n > 0 ? sum / static_cast<double>(n) : 0.0;
}

int main(int argc, char **argv) {
  std::string model_dir, video, ref_npz, dump_dir, out_json;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    const std::string val = argv[i + 1];
    if (flag == "--model-dir") model_dir = val;
    else if (flag == "--video") video = val;
    else if (flag == "--ref-npz") ref_npz = val;
    else if (flag == "--dump-dir") dump_dir = val;
    else if (flag == "--out-json") out_json = val;
  }
  if (model_dir.empty() || video.empty() || ref_npz.empty() || dump_dir.empty() || out_json.empty()) {
    std::fprintf(stderr, "usage: %s --model-dir M --video V --ref-npz N --dump-dir D --out-json O\n", argv[0]);
    return 2;
  }
  WemmDecodedVideoAudio dec;
  std::string err;
  if (!decode_wemm_video_audio_source(video, 64, 360.0, &dec, &err)) {
    std::fprintf(stderr, "decode failed: %s\n", err.c_str());
    return 1;
  }
  {
    std::ofstream f(dump_dir + "/native_audio_samples.bin", std::ios::binary);
    f.write(reinterpret_cast<const char *>(dec.audio_samples.data()),
            static_cast<std::streamsize>(dec.audio_samples.size() * sizeof(float)));
  }
  DecodedAudio da;
  da.samples = dec.audio_samples;
  da.source_kind = "video-audio-track";
  WemmAudioFeatures feats;
  if (!prepare_wemm_audio_features(da, 128, 0.2, &feats, &err)) {
    std::fprintf(stderr, "features failed: %s\n", err.c_str());
    return 2;
  }
  {
    std::ofstream f(dump_dir + "/native_chord_feat.bin", std::ios::binary);
    f.write(reinterpret_cast<const char *>(feats.input_features.data()),
            static_cast<std::streamsize>(feats.input_features.size() * sizeof(float)));
  }
  WemmVideoPreprocessInfo prep;
  std::string perr;
  if (!prepare_wemm_joint_video_inputs(dec.frames, dec.plan.max_pixels, dec.plan.total_pixels, &prep, &perr)) {
    std::fprintf(stderr, "joint video preprocess failed: %s\n", perr.c_str());
    return 5;
  }
  {
    std::ofstream f(dump_dir + "/native_chord_pix.bin", std::ios::binary);
    f.write(reinterpret_cast<const char *>(prep.pixel_values.data()),
            static_cast<std::streamsize>(prep.pixel_values.size() * sizeof(float)));
  }
  auto refs = read_npz(ref_npz);
  auto &ref_feat = refs["audio_feature"];
  auto &ref_pix = refs["pixel_values_videos"];
  auto &ref_aemb = refs["audio_embeds"];
  auto &ref_vemb = refs["video_embeds"];

  double feat_cos = 0.0, feat_max = 0.0, feat_mean = 0.0;
  diff_stats(feats.input_features, ref_feat.values, &feat_cos, &feat_max, &feat_mean);
  double pix_cos = 0.0, pix_max = 0.0, pix_mean = 0.0;
  diff_stats(prep.pixel_values, ref_pix.values, &pix_cos, &pix_max, &pix_mean);

  auto atower = WemmAudioTower::load(model_dir, &err);
  if (!atower) { std::fprintf(stderr, "audio tower load failed: %s\n", err.c_str()); return 3; }
  WemmAudioStats ast;
  std::vector<float> aemb_native;
  if (!atower->project(feats, &aemb_native, &ast, &err)) { std::fprintf(stderr, "project native failed: %s\n", err.c_str()); return 4; }
  double aemb_native_cos = cosine(aemb_native.data(), ref_aemb.values.data(), ref_aemb.values.size());
  WemmAudioFeatures official_feats = feats;
  official_feats.input_features = ref_feat.values;
  std::vector<float> aemb_from_ref;
  if (!atower->project(official_feats, &aemb_from_ref, &ast, &err)) { std::fprintf(stderr, "project ref failed: %s\n", err.c_str()); return 4; }
  double aemb_ref_cos = cosine(aemb_from_ref.data(), ref_aemb.values.data(), ref_aemb.values.size());

  auto vtower = WemmVisionTower::load(model_dir, &err);
  if (!vtower) { std::fprintf(stderr, "vision tower load failed: %s\n", err.c_str()); return 6; }
  WemmVisionStats vst;
  std::vector<float> vemb_native;
  if (!vtower->project(prep, &vemb_native, &vst, &err)) { std::fprintf(stderr, "vision project native failed: %s\n", err.c_str()); return 7; }
  double vemb_native_cos = cosine(vemb_native.data(), ref_vemb.values.data(), ref_vemb.values.size());
  WemmVideoPreprocessInfo official_prep = prep;
  official_prep.pixel_values = ref_pix.values;
  std::vector<float> vemb_from_ref;
  if (!vtower->project(official_prep, &vemb_from_ref, &vst, &err)) { std::fprintf(stderr, "vision project ref failed: %s\n", err.c_str()); return 7; }
  double vemb_ref_cos = cosine(vemb_from_ref.data(), ref_vemb.values.data(), ref_vemb.values.size());

  std::ofstream jf(out_json);
  jf << "{\n"
     << "  \"schema\": \"ghostane-t54e-offline-chord-probe-v1\",\n"
     << "  \"video\": \"" << video << "\",\n"
     << "  \"ref_npz\": \"" << ref_npz << "\",\n"
     << "  \"decoded_frames\": " << dec.frames.size() << ",\n"
     << "  \"decoded_audio_samples\": " << dec.audio_samples.size() << ",\n"
     << "  \"grid\": [" << prep.grid_t << ", " << prep.grid_h << ", " << prep.grid_w << "],\n"
     << "  \"patches\": " << prep.patches << ",\n"
     << "  \"merged_tokens\": " << prep.merged_tokens << ",\n"
     << "  \"audio_feature\": {\"cos\": " << feat_cos << ", \"max_abs\": " << feat_max
     << ", \"mean_abs\": " << feat_mean << ", \"elements\": " << ref_feat.values.size() << "},\n"
     << "  \"pixel_values_videos\": {\"cos\": " << pix_cos << ", \"max_abs\": " << pix_max
     << ", \"mean_abs\": " << pix_mean << ", \"elements\": " << ref_pix.values.size() << "},\n"
     << "  \"audio_embeds_native_frontend\": {\"cos\": " << aemb_native_cos << "},\n"
     << "  \"audio_embeds_official_feature_compute_segment\": {\"cos\": " << aemb_ref_cos << "},\n"
     << "  \"video_embeds_native_frontend\": {\"cos\": " << vemb_native_cos << "},\n"
     << "  \"video_embeds_official_pixels_compute_segment\": {\"cos\": " << vemb_ref_cos << "}\n"
     << "}\n";
  std::printf("wrote %s\n", out_json.c_str());
  return 0;
}
