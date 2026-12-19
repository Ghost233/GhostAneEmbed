// T54e offline regression tests for video-container audio decoding
// (decode_video_audio_source / decode_wemm_video_audio_source). Pure
// AudioToolbox/AVFoundation CPU path: no model weights, no Core ML, no private
// ANE, no network and no Python. Fixtures/goldens are committed under
// tools/t54e_reference/ and tools/wemm_video_audio_reference/videos/.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "audio_decode.h"
#include "wemm_video.h"

namespace {
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}
std::vector<float> read_f32(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size <= 0 || size % 4 != 0) return {};
  in.seekg(0, std::ios::beg);
  std::vector<float> out(static_cast<std::size_t>(size) / 4);
  in.read(reinterpret_cast<char *>(out.data()), size);
  return out;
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

bool all_finite(const std::vector<float> &v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}
double cosine(const std::vector<float> &a, const std::vector<float> &b) {
  const std::size_t n = std::min(a.size(), b.size());
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double x = a[i], y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}
double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b, std::size_t start = 0,
                    std::size_t count = 0) {
  const std::size_t end = count == 0 ? std::min(a.size(), b.size()) : std::min(std::min(a.size(), b.size()), start + count);
  double m = 0.0;
  for (std::size_t i = start; i < end; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  return m;
}
double mean_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 1e9;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) s += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
  return s / static_cast<double>(n);
}
double rms(const std::vector<float> &v) {
  double s = 0.0;
  for (float x : v) s += static_cast<double>(x) * x;
  return v.empty() ? 0.0 : std::sqrt(s / static_cast<double>(v.size()));
}
bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }
std::string first_diff(const std::vector<float> &a, const std::vector<float> &b) {
  std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) {
      char buf[256];
      std::snprintf(buf, sizeof(buf), "first_diff@%zu %.9g vs %.9g delta=%.9g max_abs=%.9g", i,
                    static_cast<double>(a[i]), static_cast<double>(b[i]),
                    std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])), max_abs_diff(a, b));
      return std::string(buf);
    }
  }
  return a.size() == b.size() ? "equal" : "length differs " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
}
}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <wemm-video-audio-videos> <golden-dir> <fixtures-dir> <standalone-audio-fixture>\n", argv[0]);
    return 2;
  }
  const std::string videos = argv[1];
  const std::string golden = argv[2];
  const std::string fixtures = argv[3];
  const std::string multichannel = fixtures + "/t54e_multichannel_6ch_16k_250ms.mov";
  const std::string standalone = argv[4];
  const std::string chord_path = videos + "/video_chord_gradient_4s.mp4";
  const std::string tone_path = videos + "/video_motion_tone_2s.mov";

  const std::vector<float> chord_golden = read_f32(golden + "/t54e_chord_gradient_pyav16k_f32.raw");
  const std::vector<float> tone_golden = read_f32(golden + "/t54e_motion_tone_2s_pyav16k_f32.raw");
  const std::vector<float> standalone_golden = read_f32(golden + "/t54e_audio_only_2s_44k1_mono_standalone_f32.raw");
  const std::vector<float> multichannel_golden = read_f32(golden + "/t54e_multichannel_6ch_16k_fallback_f32.raw");
  const std::vector<float> stereo16_golden = read_f32(golden + "/t54e_stereo_16k_600ms_pyav16k_f32.raw");
  const std::vector<float> stereo48_golden = read_f32(golden + "/t54e_stereo_48k_750ms_pyav16k_f32.raw");
  check(chord_golden.size() == 64000 && tone_golden.size() == 32000 && standalone_golden.size() == 32000 &&
            multichannel_golden.size() == 4000 && stereo16_golden.size() == 9600 && stereo48_golden.size() == 12000,
        "golden files load with expected sample counts (chord 64000, tone 32000, standalone 32000, 6ch 4000, stereo16k 9600, stereo48k 12000)");

  std::printf("\n[original AAC 44.1 kHz stereo video track: explicit equal-power downmix + mono resample]\n");
  ghostane::DecodedAudio chord;
  std::string error;
  const bool chord_ok = ghostane::decode_video_audio_source(chord_path, &chord, &error);
  check(chord_ok, "decode_video_audio_source accepts chord AAC 44.1k stereo MP4: " + error);
  if (chord_ok) {
    check(chord.samples.size() == 64000, "chord stereo track decodes to exactly 64000 samples at 16 kHz (4.0 s): got " +
                                             std::to_string(chord.samples.size()));
    check(all_finite(chord.samples), "chord decoded samples are all finite");
    const double chord_cos = cosine(chord.samples, chord_golden);
    const double chord_mean = mean_abs_diff(chord.samples, chord_golden);
    const double chord_max = max_abs_diff(chord.samples, chord_golden);
    const double chord_rms = rms(chord.samples), golden_rms = rms(chord_golden);
    std::printf("     chord waveform vs PyAV golden: cos=%.10f mean_abs=%.8f max_abs=%.6f rms=%.6f (golden %.6f)\n",
                chord_cos, chord_mean, chord_max, chord_rms, golden_rms);
    check(chord_cos >= 0.9999, "chord 16k mono waveform matches PyAV/libswresample golden (cosine >= 0.9999): got " +
                                   std::to_string(chord_cos));
    check(chord_mean <= 1e-3, "chord waveform mean absolute error vs golden <= 1e-3: got " + std::to_string(chord_mean));
    check(std::fabs(chord_rms / golden_rms - 1.0) <= 1e-3, "chord decoded RMS preserves equal-power downmix gain within 0.1%");
    // Resampler tail and chunk boundary checks: the 4 s 44.1 kHz input crosses
    // many internal read/write chunks; the final samples must stay aligned and finite.
    const double tail_max = max_abs_diff(chord.samples, chord_golden, chord.samples.size() - 64, 64);
    check(tail_max <= 0.002, "chord resampler tail (last 64 samples) aligns with golden: max_abs " + std::to_string(tail_max));
    const std::string chord_uri = "data:video/mp4;base64," + base64_encode(read_file(chord_path));
    ghostane::DecodedAudio chord_from_uri;
    std::string uri_error;
    const bool chord_uri_ok = ghostane::decode_video_audio_source(chord_uri, &chord_from_uri, &uri_error);
    // Lossy AAC decode through AudioToolbox can vary by a few float ULPs
    // (~3e-7 observed across processes); the URI/path identity check uses a
    // 1e-5 absolute tolerance while still requiring exact sample count.
    check(chord_uri_ok && chord_from_uri.source_kind == "video-data-uri" &&
              chord_from_uri.samples.size() == chord.samples.size() &&
              max_abs_diff(chord_from_uri.samples, chord.samples) <= 1e-5,
          "chord data:video/mp4 URI decodes to identical-length 16 kHz mono samples as local path (max_abs <= 1e-5): " + uri_error +
              " [" + first_diff(chord_from_uri.samples, chord.samples) + "]");
  }

  std::printf("\n[decode_wemm_video_audio_source: timestamps, frame order, common window and trimming]\n");
  ghostane::WemmDecodedVideoAudio wemm_chord;
  error.clear();
  const bool wemm_ok = ghostane::decode_wemm_video_audio_source(chord_path, 64, 360.0, &wemm_chord, &error);
  check(wemm_ok, "decode_wemm_video_audio_source accepts chord AAC stereo fixture: " + error);
  if (wemm_ok) {
    const std::vector<int> expected_indices{0, 8, 16, 24};
    check(wemm_chord.frame_indices == expected_indices, "joint sampling keeps source frame ordinals [0,8,16,24]");
    check(wemm_chord.source_total_frames == 32 && near(wemm_chord.source_fps, 8.0) &&
              near(wemm_chord.source_duration_seconds, 4.0),
          "source metadata remains 32 frames @ 8 fps / 4.0 s");
    bool pts_ok = wemm_chord.frame_pts.size() == 4 && wemm_chord.frame_timestamps.size() == 4;
    for (std::size_t i = 0; pts_ok && i < 4; ++i) {
      pts_ok = near(wemm_chord.frame_pts[i], static_cast<double>(i)) &&
               near(wemm_chord.frame_timestamps[i], static_cast<double>(i));
    }
    check(pts_ok, "sampled frame PTS and relative timestamps remain [0,1,2,3] seconds");
    check(near(wemm_chord.plan.start_seconds, 0.0) && near(wemm_chord.plan.end_seconds, 4.0) &&
              near(wemm_chord.plan.video_end_seconds, 4.0),
          "common window remains [0,4] s with video_end=4 s");
    check(wemm_chord.audio_samples.size() == 64000, "trimmed joint audio retains exactly 64000 samples (4.0 s)");
    check(all_finite(wemm_chord.audio_samples) && wemm_chord.audio_samples.size() == chord.samples.size() &&
              max_abs_diff(wemm_chord.audio_samples, chord.samples) <= 1e-5,
          "trimmed joint audio samples match decode_video_audio_source output (same 16 kHz mono path within AAC ULP tolerance 1e-5) [" +
              first_diff(wemm_chord.audio_samples, chord.samples) + "]");
    const double wemm_cos = cosine(wemm_chord.audio_samples, chord_golden);
    check(wemm_cos >= 0.9999, "trimmed joint audio waveform matches PyAV golden (cosine >= 0.9999): got " +
                                   std::to_string(wemm_cos));
    const double wemm_tail = max_abs_diff(wemm_chord.audio_samples, chord_golden, wemm_chord.audio_samples.size() - 64, 64);
    check(wemm_tail <= 0.002, "trimmed joint resampler tail aligns with golden: max_abs " + std::to_string(wemm_tail));
  }

  ghostane::WemmDecodedVideoAudio wemm_chord_5b;
  error.clear();
  const bool wemm_5b_ok = ghostane::decode_wemm_video_audio_source(chord_path, 64, 360.0, 0.1, 300, &wemm_chord_5b, &error);
  check(wemm_5b_ok, "decode_wemm_video_audio_source accepts 5B config geometry (0.1 s/window, 300 tokens/chunk): " + error);
  if (wemm_5b_ok && wemm_ok) {
    check(near(wemm_chord_5b.plan.second_per_window, 0.1) && wemm_chord_5b.plan.tokens_per_chunk == 300 &&
              wemm_chord_5b.plan.audio_chunks == 1 && wemm_chord_5b.plan.audio_tokens == 300 &&
              wemm_chord_5b.plan.visual_tokens == 7892 && wemm_chord_5b.plan.groups == 2 &&
              wemm_chord_5b.plan.max_pixels == 524288 && wemm_chord_5b.plan.total_pixels == 8081408LL,
          "5B chord plan: 1 chunk / 300 audio tokens / visual 7892 / groups 2 / max_pixels 524288 / total_pixels 8081408");
    check(wemm_chord_5b.frame_indices == wemm_chord.frame_indices &&
              wemm_chord_5b.frame_timestamps == wemm_chord.frame_timestamps &&
              wemm_chord_5b.audio_samples == wemm_chord.audio_samples,
          "5B geometry preserves decoded frame order, PTS timestamps and trimmed 16 kHz mono samples");
  }


  std::printf("\n[validated stereo range: 16 kHz stereo and 48 kHz stereo PCM video tracks]\n");
  struct StereoCase {
    std::string label;
    std::string path;
    const std::vector<float> *golden;
    std::size_t expected_samples;
  };
  const StereoCase stereo_cases[] = {
      {"16k-stereo-pcm-no-resample", fixtures + "/t54e_stereo_16k_600ms.mov", &stereo16_golden, 9600},
      {"48k-stereo-pcm-resampled", fixtures + "/t54e_stereo_48k_750ms.mov", &stereo48_golden, 12000},
  };
  for (const StereoCase &sc : stereo_cases) {
    ghostane::DecodedAudio decoded;
    error.clear();
    const bool ok = ghostane::decode_video_audio_source(sc.path, &decoded, &error);
    check(ok && decoded.samples.size() == sc.expected_samples,
          sc.label + ": decodes stereo video track to expected 16 kHz mono sample count (" +
              std::to_string(sc.expected_samples) + "): " + error);
    if (!ok) continue;
    const double c = cosine(decoded.samples, *sc.golden);
    const double ma = mean_abs_diff(decoded.samples, *sc.golden);
    const double tail = max_abs_diff(decoded.samples, *sc.golden, decoded.samples.size() >= 64 ? decoded.samples.size() - 64 : 0, 64);
    std::printf("     %s: samples=%zu cos=%.10f mean_abs=%.8f tail_max_abs=%.6f\n", sc.label.c_str(),
                decoded.samples.size(), c, ma, tail);
    check(all_finite(decoded.samples) && c >= 0.9999 && ma <= 1e-3,
          sc.label + ": stereo downmix/resample matches PyAV golden (cosine >= 0.9999, mean_abs <= 1e-3)");
    check(tail <= 0.002, sc.label + ": resampler/downmix tail (last 64 samples) aligns with golden");
  }

  std::printf("\n[compatibility boundaries: 16 kHz mono, standalone audio, >2 channel fallback]\n");
  ghostane::DecodedAudio tone;
  error.clear();
  const bool tone_ok = ghostane::decode_video_audio_source(tone_path, &tone, &error);
  check(tone_ok && tone.samples.size() == 32000 && tone.samples == tone_golden,
        "16 kHz mono PCM video track remains bit-identical to baseline/PyAV (32000 samples): " + error);
  ghostane::DecodedAudio standalone_decoded;
  error.clear();
  const bool standalone_ok = ghostane::decode_audio_source(standalone, &standalone_decoded, &error);
  const double standalone_diff = max_abs_diff(standalone_decoded.samples, standalone_golden);
  check(standalone_ok && standalone_decoded.samples.size() == 32000 && standalone_diff <= 1e-5,
        "standalone decode_audio_source (44.1 kHz mono AAC) remains unchanged vs baseline within AAC ULP tolerance 1e-5 (max_abs=" +
            std::to_string(standalone_diff) + "): " + error + " [" + first_diff(standalone_decoded.samples, standalone_golden) + "]");
  ghostane::DecodedAudio multichannel_decoded;
  error.clear();
  const bool multichannel_ok = ghostane::decode_video_audio_source(multichannel, &multichannel_decoded, &error);
  check(multichannel_ok && multichannel_decoded.samples.size() == 4000 &&
            multichannel_decoded.samples == multichannel_golden,
        ">2 channel video track keeps existing ExtAudioFile direct fallback bit-identical to baseline (6ch, 4000 samples): " + error);

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
