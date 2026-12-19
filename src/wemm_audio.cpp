#include "wemm_audio.h"

#include <Accelerate/Accelerate.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json_dom.h"
#include "wemm_gguf_audio.h"
#include "wemm_gguf_source.h"
#include "wemm_tensor.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string read_text_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::size_t process_rss_bytes() {
  struct rusage usage {};
  if (::getrusage(RUSAGE_SELF, &usage) != 0) return 0;
  return static_cast<std::size_t>(usage.ru_maxrss);
}

// Python str.strip() over the Unicode whitespace set used by the tokenizer.
bool is_python_space(char32_t cp) {
  switch (cp) {
    case 0x09: case 0x0a: case 0x0b: case 0x0c: case 0x0d:
    case 0x1c: case 0x1d: case 0x1e: case 0x1f: case 0x20:
    case 0x85: case 0xa0: case 0x1680:
    case 0x2000: case 0x2001: case 0x2002: case 0x2003: case 0x2004:
    case 0x2005: case 0x2006: case 0x2007: case 0x2008: case 0x2009:
    case 0x200a: case 0x2028: case 0x2029: case 0x202f: case 0x205f:
    case 0x3000:
      return true;
    default:
      return false;
  }
}

std::vector<char32_t> decode_utf8_lossy(const std::string &text) {
  std::vector<char32_t> out;
  std::size_t i = 0;
  while (i < text.size()) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (c < 0x80) { out.push_back(c); ++i; }
    else if ((c >> 5) == 0x6 && i + 1 < text.size()) {
      out.push_back(((c & 0x1f) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3f)); i += 2;
    } else if ((c >> 4) == 0xe && i + 2 < text.size()) {
      out.push_back(((c & 0x0f) << 12) | ((static_cast<unsigned char>(text[i + 1]) & 0x3f) << 6) |
                    (static_cast<unsigned char>(text[i + 2]) & 0x3f)); i += 3;
    } else if ((c >> 3) == 0x1e && i + 3 < text.size()) {
      out.push_back(((c & 0x07) << 18) | ((static_cast<unsigned char>(text[i + 1]) & 0x3f) << 12) |
                    ((static_cast<unsigned char>(text[i + 2]) & 0x3f) << 6) |
                    (static_cast<unsigned char>(text[i + 3]) & 0x3f)); i += 4;
    } else { out.push_back(0xfffd); ++i; }
  }
  return out;
}

void append_utf8(std::string &out, char32_t cp) {
  if (cp <= 0x7f) out.push_back(static_cast<char>(cp));
  else if (cp <= 0x7ff) { out.push_back(static_cast<char>(0xc0 | (cp >> 6))); out.push_back(static_cast<char>(0x80 | (cp & 0x3f))); }
  else if (cp <= 0xffff) { out.push_back(static_cast<char>(0xe0 | (cp >> 12))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f))); out.push_back(static_cast<char>(0x80 | (cp & 0x3f))); }
  else { out.push_back(static_cast<char>(0xf0 | (cp >> 18))); out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f))); out.push_back(static_cast<char>(0x80 | (cp & 0x3f))); }
}

std::string python_strip(const std::string &text) {
  const std::vector<char32_t> points = decode_utf8_lossy(text);
  std::size_t begin = 0, end = points.size();
  while (begin < end && is_python_space(points[begin])) ++begin;
  while (end > begin && is_python_space(points[end - 1])) --end;
  std::string out;
  for (std::size_t i = begin; i < end; ++i) append_utf8(out, points[i]);
  return out;
}

// ---- FP32 CPU audio math ----------------------------------------------------
std::vector<float> layer_norm_rows(const float *x, int rows, int cols, const float *weight,
                                   const float *bias, float eps) {
  std::vector<float> out(static_cast<std::size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    const float *src = x + static_cast<std::size_t>(r) * cols;
    double mean = 0.0;
    for (int c = 0; c < cols; ++c) mean += static_cast<double>(src[c]);
    mean /= cols;
    double variance = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double d = static_cast<double>(src[c]) - mean;
      variance += d * d;
    }
    variance /= cols;
    const float mean_f = static_cast<float>(mean);
    const float inv = static_cast<float>(1.0 / std::sqrt(variance + static_cast<double>(eps)));
    float *dst = out.data() + static_cast<std::size_t>(r) * cols;
    for (int c = 0; c < cols; ++c) {
      dst[c] = (src[c] - mean_f) * inv * weight[c] + bias[c];
    }
  }
  return out;
}

float gelu_erf(float x) {
  // nn.functional.gelu default (approximate="none"), used by Whisper and BERT.
  return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

double slaney_hz_to_mel(double freq) {
  const double logstep = 27.0 / std::log(6.4);
  if (freq >= 1000.0) return 15.0 + std::log(freq / 1000.0) * logstep;
  return 3.0 * freq / 200.0;
}

double slaney_mel_to_hz(double mel) {
  const double logstep = std::log(6.4) / 27.0;
  if (mel >= 15.0) return 1000.0 * std::exp(logstep * (mel - 15.0));
  return 200.0 * mel / 3.0;
}

// Official transformers.audio_utils.mel_filter_bank(num_frequency_bins=201,
// num_mel_filters=mels, min_frequency=0, max_frequency=8000,
// sampling_rate=16000, norm="slaney", mel_scale="slaney").
const std::vector<double> &whisper_mel_filters(int mels) {
  static std::mutex mu;
  static std::unordered_map<int, std::vector<double>> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(mels);
  if (it != cache.end()) return it->second;
  const int bins = kWemmAudioFftBins;
  const double sampling_rate = kWemmAudioSampleRate;
  const double mel_min = slaney_hz_to_mel(0.0);
  const double mel_max = slaney_hz_to_mel(8000.0);
  std::vector<double> filter_freqs(static_cast<std::size_t>(mels + 2));
  for (int i = 0; i < mels + 2; ++i) {
    const double mel = mel_min + (mel_max - mel_min) * static_cast<double>(i) / (mels + 1);
    filter_freqs[static_cast<std::size_t>(i)] = slaney_mel_to_hz(mel);
  }
  std::vector<double> fft_freqs(static_cast<std::size_t>(bins));
  for (int b = 0; b < bins; ++b) {
    fft_freqs[static_cast<std::size_t>(b)] =
        static_cast<double>(b) * (sampling_rate / 2.0) / static_cast<double>(bins - 1);
  }
  std::vector<double> filter_diff(static_cast<std::size_t>(mels + 1));
  for (int i = 0; i <= mels; ++i) {
    filter_diff[static_cast<std::size_t>(i)] =
        filter_freqs[static_cast<std::size_t>(i + 1)] - filter_freqs[static_cast<std::size_t>(i)];
  }
  std::vector<double> out(static_cast<std::size_t>(bins) * static_cast<std::size_t>(mels), 0.0);
  for (int b = 0; b < bins; ++b) {
    const double freq = fft_freqs[static_cast<std::size_t>(b)];
    for (int m = 0; m < mels; ++m) {
      const double left = filter_freqs[static_cast<std::size_t>(m)];
      const double right = filter_freqs[static_cast<std::size_t>(m + 2)];
      const double down = (freq - left) / filter_diff[static_cast<std::size_t>(m)];
      const double up = (right - freq) / filter_diff[static_cast<std::size_t>(m + 1)];
      const double tri = std::max(0.0, std::min(down, up));
      const double enorm = 2.0 / (filter_freqs[static_cast<std::size_t>(m + 2)] -
                                  filter_freqs[static_cast<std::size_t>(m)]);
      out[static_cast<std::size_t>(b) * static_cast<std::size_t>(mels) + static_cast<std::size_t>(m)] =
          tri * enorm;
    }
  }
  return cache.emplace(mels, std::move(out)).first->second;
}

// Mixed-radix DFT of length 400 via Accelerate vDSP (double precision).
struct Dft400 {
  vDSP_DFT_SetupD setup = nullptr;
  Dft400() { setup = vDSP_DFT_zop_CreateSetupD(nullptr, kWemmAudioFftLength, vDSP_DFT_FORWARD); }
  ~Dft400() { if (setup != nullptr) vDSP_DFT_DestroySetupD(setup); }
  void run(const double *in_re, const double *in_im, double *out_re, double *out_im) const {
    if (setup != nullptr) {
      vDSP_DFT_ExecuteD(setup, in_re, in_im, out_re, out_im);
      return;
    }
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    for (int k = 0; k < kWemmAudioFftBins; ++k) {
      double re = 0.0, im = 0.0;
      for (int n = 0; n < kWemmAudioFftLength; ++n) {
        const double angle = -kTwoPi * static_cast<double>(k) * static_cast<double>(n) /
                             static_cast<double>(kWemmAudioFftLength);
        re += in_re[n] * std::cos(angle) - in_im[n] * std::sin(angle);
        im += in_re[n] * std::sin(angle) + in_im[n] * std::cos(angle);
      }
      out_re[k] = re;
      out_im[k] = im;
    }
  }
};

}  // namespace

int WemmAudioGeometry::window_frames() const {
  if (max_source_positions <= 0 || second_per_window <= 0.0) return 0;
  return static_cast<int>(std::llround(static_cast<double>(max_source_positions) * second_per_window / 30.0));
}

int WemmAudioGeometry::window_stride() const {
  if (max_source_positions <= 0 || second_stride <= 0.0) return 0;
  return static_cast<int>(std::llround(static_cast<double>(max_source_positions) * second_stride / 30.0));
}

int WemmAudioGeometry::tokens_per_chunk() const {
  const int win = window_frames();
  const int str = window_stride();
  if (win <= 0 || str <= 0 || max_source_positions < win) return 0;
  return (max_source_positions - win) / str + 1;
}

std::size_t WemmAudioGeometry::weight_bytes_fp32() const {
  const std::size_t H = static_cast<std::size_t>(std::max(0, d_model));
  const std::size_t F = static_cast<std::size_t>(std::max(0, encoder_ffn_dim));
  const std::size_t MEL = static_cast<std::size_t>(std::max(0, num_mel_bins));
  const std::size_t T = static_cast<std::size_t>(std::max(0, max_source_positions));
  const std::size_t EL = static_cast<std::size_t>(std::max(0, encoder_layers));
  const std::size_t QL = static_cast<std::size_t>(std::max(0, qformer_layers));
  const std::size_t QH = static_cast<std::size_t>(std::max(0, qformer_hidden_size));
  const std::size_t QI = static_cast<std::size_t>(std::max(0, qformer_intermediate_size));
  const std::size_t EW = static_cast<std::size_t>(std::max(0, qformer_encoder_width));
  const std::size_t OH = static_cast<std::size_t>(std::max(0, out_hidden_size));
  const std::size_t stem = H * MEL * 3 + H + H * H * 3 + H + T * H;
  const std::size_t w_layer = (4 * H * H + 3 * H) + (2 * H) + (2 * F * H + F + H) + (2 * H);
  const std::size_t q_layer = (4 * QH * QH + 6 * QH) + (2 * QH * QH + 2 * QH * EW + 6 * QH) +
                              (2 * QI * QH + QI + 3 * QH);
  const std::size_t tail = (2 * H) + QH + (2 * QH) + (OH * QH + OH);
  return (stem + EL * w_layer + QL * q_layer + tail) * sizeof(float);
}

namespace {
void audio_layer_hints(const std::string &model_dir, int *whisper_layers, int *qformer_layers) {
  int wl = kWemmAudioWhisperLayers;
  int ql = kWemmAudioQFormerLayers;
  try {
    const Json root = Json::parse(read_text_file(model_dir + "/config.json"));
    if (root.contains("audio_config") && root.at("audio_config").is_object()) {
      const Json &a = root.at("audio_config");
      if (a.contains("encoder_layers") && a.at("encoder_layers").is_number() &&
          a.at("encoder_layers").as_int() > 0) {
        wl = a.at("encoder_layers").as_int();
      }
      if (a.contains("qformer_config") && a.at("qformer_config").is_object()) {
        const Json &q = a.at("qformer_config");
        if (q.contains("num_hidden_layers") && q.at("num_hidden_layers").is_number() &&
            q.at("num_hidden_layers").as_int() > 0) {
          ql = q.at("num_hidden_layers").as_int();
        }
      }
    }
  } catch (const std::exception &) {
  }
  if (whisper_layers) *whisper_layers = wl;
  if (qformer_layers) *qformer_layers = ql;
}

void resolve_audio_source_descriptor(const std::string &model_dir,
                                     std::string *source_file,
                                     std::string *source_path) {
  std::string file = "model.safetensors";
  SafetensorsLayout layout;
  std::string layout_error;
  if (resolve_safetensors_layout(model_dir, &layout, &layout_error)) {
    if (!layout.is_sharded) {
      if (!layout.shard_files.empty()) file = layout.shard_files.front();
    } else {
      file = layout.index_file;
      try {
        const Json idx = Json::parse(read_text_file(model_dir + "/" + layout.index_file));
        if (idx.contains("weight_map") && idx.at("weight_map").is_object()) {
          std::string common;
          bool uniform = true;
          for (const auto &entry : idx.at("weight_map").as_object()) {
            if (entry.first.rfind("model.audio.", 0) != 0 || !entry.second.is_string()) continue;
            const std::string shard = entry.second.as_string();
            if (common.empty()) common = shard;
            else if (common != shard) { uniform = false; break; }
          }
          if (uniform && !common.empty()) file = common;
        }
      } catch (const std::exception &) {
      }
    }
  }
  if (source_file) *source_file = file;
  if (source_path) *source_path = model_dir + "/" + file;
}

std::string audio_detail_text(const WemmAudioGeometry &g, const std::string &suffix) {
  return "Whisper encoder (" + std::to_string(g.encoder_layers) + "x" + std::to_string(g.d_model) +
         ", mel=" + std::to_string(g.num_mel_bins) + ") + " + std::to_string(g.qformer_layers) +
         "-layer Q-Former (" + std::to_string(g.qformer_hidden_size) + ", 1 query / " +
         std::to_string(g.window_frames()) + "-frame window) + audio_proj " +
         std::to_string(g.qformer_hidden_size) + "->" + std::to_string(g.out_hidden_size) + " " + suffix;
}
}  // namespace

bool wemm_build_audio_groups(int sample_count, int chunks, double second_per_window,
                             int tokens_per_chunk, WemmAudioGroups *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("null audio grouping output");
  *out = WemmAudioGroups{};
  if (!std::isfinite(second_per_window) || second_per_window <= 0.0) {
    return fail("audio second_per_window must be positive and finite");
  }
  if (tokens_per_chunk <= 0) return fail("audio tokens_per_chunk must be positive");
  if (sample_count <= 0) return fail("audio sample count must be positive");
  if (static_cast<long long>(sample_count) > static_cast<long long>(kWemmAudioMaxSeconds) * kWemmAudioSampleRate) {
    return fail("audio duration exceeds the official 360-second max_audio_seconds limit");
  }
  const int padded_samples = std::max(sample_count, kWemmAudioSampleRate);
  const int expected_chunks = (padded_samples + kWemmAudioChunkSamples - 1) / kWemmAudioChunkSamples;
  if (chunks <= 0) return fail("audio chunk count must be positive");
  if (chunks != expected_chunks) {
    return fail("audio chunk count " + std::to_string(chunks) + " does not match sample count " +
                std::to_string(sample_count) + " (expected " + std::to_string(expected_chunks) + ")");
  }
  const int audio_length = chunks * tokens_per_chunk;
  const double duration = static_cast<double>(sample_count) / static_cast<double>(kWemmAudioSampleRate);
  const double padded_duration = static_cast<double>(audio_length) * second_per_window;
  double duration_seconds = std::min(padded_duration, std::max(0.0, duration));
  int effective = static_cast<int>(std::ceil(duration / second_per_window - 1e-9));
  effective = std::max(1, std::min(audio_length, effective));
  if (duration_seconds <= 0.0) {
    duration_seconds = std::min(padded_duration, static_cast<double>(effective) * second_per_window);
  }
  const double sample_fps = 0.2;
  const int group_count = std::max(1, static_cast<int>(std::ceil(duration_seconds * sample_fps - 1e-9)));
  const double tokens_per_group = 1.0 / (sample_fps * second_per_window);
  int token_offset = 0;
  for (int g = 0; g < group_count; ++g) {
    const int end = std::min(effective, static_cast<int>(std::ceil((g + 1) * tokens_per_group - 1e-9)));
    if (end > token_offset) {
      out->timestamps.push_back(static_cast<double>(token_offset) * second_per_window);
      out->group_tokens.push_back(end - token_offset);
      token_offset = end;
    }
  }
  const int padding = std::max(0, audio_length - effective);
  if (padding > 0 && !out->group_tokens.empty()) out->group_tokens.back() += padding;
  out->chunks = chunks;
  out->audio_tokens = audio_length;
  out->sample_count = sample_count;
  return true;
}

bool wemm_build_audio_groups(int sample_count, int chunks, WemmAudioGroups *out, std::string *error) {
  return wemm_build_audio_groups(sample_count, chunks, kWemmAudioSecondsPerToken,
                                 kWemmAudioTokensPerChunk, out, error);
}

bool prepare_wemm_audio_features(const DecodedAudio &audio, int num_mel_bins,
                                 double second_per_window, WemmAudioFeatures *out,
                                 std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("null audio feature output");
  *out = WemmAudioFeatures{};
  if (num_mel_bins <= 0 || num_mel_bins > kWemmAudioFftBins) {
    return fail("audio num_mel_bins must be in [1, 201]");
  }
  if (!std::isfinite(second_per_window) || second_per_window <= 0.0) {
    return fail("audio second_per_window must be positive and finite");
  }
  const int win_frames =
      static_cast<int>(std::llround(static_cast<double>(kWemmAudioMaxSourcePositions) * second_per_window / 30.0));
  if (win_frames <= 0 || kWemmAudioMaxSourcePositions < win_frames ||
      (kWemmAudioMaxSourcePositions - win_frames) % win_frames != 0) {
    return fail("audio second_per_window does not evenly divide 30-second chunks");
  }
  const int tokens_per_chunk = (kWemmAudioMaxSourcePositions - win_frames) / win_frames + 1;
  if (audio.samples.empty()) return fail("audio decode produced no samples");
  if (static_cast<long long>(audio.samples.size()) >
      static_cast<long long>(kWemmAudioMaxSeconds) * kWemmAudioSampleRate) {
    return fail("audio duration exceeds the official 360-second max_audio_seconds limit");
  }
  for (const float sample : audio.samples) {
    if (!std::isfinite(sample)) return fail("decoded audio samples contain non-finite (NaN or infinity) values");
  }
  const std::size_t padded_samples = std::max<std::size_t>(audio.samples.size(), kWemmAudioSampleRate);
  const int chunks = static_cast<int>((padded_samples + kWemmAudioChunkSamples - 1) / kWemmAudioChunkSamples);
  const int total_frames = chunks * kWemmAudioMelFrames;
  out->chunks = chunks;
  out->audio_tokens = chunks * tokens_per_chunk;
  out->sample_count = static_cast<int>(audio.samples.size());
  out->mel_bins = num_mel_bins;
  out->second_per_window = second_per_window;
  out->duration_seconds = static_cast<double>(audio.samples.size()) / static_cast<double>(kWemmAudioSampleRate);
  out->input_features.assign(static_cast<std::size_t>(total_frames) * static_cast<std::size_t>(num_mel_bins), 0.0f);

  std::array<double, kWemmAudioFftLength> window{};
  for (int n = 0; n < kWemmAudioFftLength; ++n) {
    window[static_cast<std::size_t>(n)] =
        0.5 - 0.5 * std::cos(2.0 * 3.141592653589793238462643383279502884 * n /
                             static_cast<double>(kWemmAudioFftLength));
  }
  const std::vector<double> &filters = whisper_mel_filters(num_mel_bins);
  Dft400 dft;
  std::array<double, kWemmAudioFftLength> in_re{}, in_im{}, out_re{}, out_im{};
  const int n_fft = kWemmAudioFftLength;
  const int hop = kWemmAudioHopLength;
  const int pad = n_fft / 2;
  std::vector<double> magnitudes(static_cast<std::size_t>(kWemmAudioMelFrames) * kWemmAudioFftBins);
  std::vector<double> mel(static_cast<std::size_t>(kWemmAudioMelFrames) * static_cast<std::size_t>(num_mel_bins));
  std::vector<double> log_values(static_cast<std::size_t>(kWemmAudioMelFrames) * static_cast<std::size_t>(num_mel_bins));
  const std::size_t sample_count = audio.samples.size();
  const std::size_t waveform_length = static_cast<std::size_t>(kWemmAudioChunkSamples);
  for (int c = 0; c < chunks; ++c) {
    const std::size_t chunk_start = static_cast<std::size_t>(c) * waveform_length;
    auto chunk_sample = [&](std::int64_t relative_index) -> float {
      if (relative_index < 0) {
        const std::int64_t mirrored = -relative_index;
        const std::size_t absolute = chunk_start + static_cast<std::size_t>(mirrored);
        return absolute < sample_count ? audio.samples[absolute] : 0.0f;
      }
      if (relative_index >= static_cast<std::int64_t>(waveform_length)) {
        const std::int64_t mirrored = 2 * static_cast<std::int64_t>(waveform_length - 1) - relative_index;
        if (mirrored < 0) return 0.0f;
        const std::size_t absolute = chunk_start + static_cast<std::size_t>(mirrored);
        return absolute < sample_count ? audio.samples[absolute] : 0.0f;
      }
      const std::size_t absolute = chunk_start + static_cast<std::size_t>(relative_index);
      return absolute < sample_count ? audio.samples[absolute] : 0.0f;
    };
    for (int t = 0; t < kWemmAudioMelFrames; ++t) {
      for (int n = 0; n < n_fft; ++n) {
        const std::int64_t rel = static_cast<std::int64_t>(t) * hop + n - pad;
        in_re[static_cast<std::size_t>(n)] = static_cast<double>(chunk_sample(rel)) * window[static_cast<std::size_t>(n)];
        in_im[static_cast<std::size_t>(n)] = 0.0;
      }
      dft.run(in_re.data(), in_im.data(), out_re.data(), out_im.data());
      double *dst = magnitudes.data() + static_cast<std::size_t>(t) * kWemmAudioFftBins;
      for (int b = 0; b < kWemmAudioFftBins; ++b) {
        dst[b] = out_re[static_cast<std::size_t>(b)] * out_re[static_cast<std::size_t>(b)] +
                 out_im[static_cast<std::size_t>(b)] * out_im[static_cast<std::size_t>(b)];
      }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, kWemmAudioMelFrames, num_mel_bins,
                kWemmAudioFftBins, 1.0, magnitudes.data(), kWemmAudioFftBins, filters.data(),
                num_mel_bins, 0.0, mel.data(), num_mel_bins);
    double max_log = -1e300;
    for (std::size_t i = 0; i < mel.size(); ++i) {
      const double clamped = std::max(mel[i], 1e-10);
      const double value = std::log10(clamped);
      log_values[i] = value;
      max_log = std::max(max_log, value);
    }
    const double floor = max_log - 8.0;
    const std::size_t chunk_base =
        static_cast<std::size_t>(c) * static_cast<std::size_t>(num_mel_bins) * kWemmAudioMelFrames;
    for (int t = 0; t < kWemmAudioMelFrames; ++t) {
      for (int m = 0; m < num_mel_bins; ++m) {
        const double value =
            std::max(log_values[static_cast<std::size_t>(t) * static_cast<std::size_t>(num_mel_bins) + m], floor);
        out->input_features[chunk_base + static_cast<std::size_t>(m) * kWemmAudioMelFrames + t] =
            static_cast<float>((value + 4.0) / 4.0);
      }
    }
  }
  return true;
}

bool prepare_wemm_audio_features(const DecodedAudio &audio, WemmAudioFeatures *out, std::string *error) {
  return prepare_wemm_audio_features(audio, kWemmAudioMelBins, kWemmAudioSecondsPerToken, out, error);
}

bool wemm_audio_weights_present(const std::string &model_dir, std::string *detail) {
  auto fail = [&](const std::string &message) {
    if (detail) *detail = message;
    return false;
  };
  try {
    const SafetensorsFile weights = SafetensorsFile::open_model_dir_readonly(model_dir);
    int wl = kWemmAudioWhisperLayers;
    int ql = kWemmAudioQFormerLayers;
    audio_layer_hints(model_dir, &wl, &ql);
    const std::string last_whisper = "model.audio.layers." + std::to_string(wl - 1) + ".fc2.weight";
    const std::string last_qformer =
        "model.audio.qformer.bert.encoder.layer." + std::to_string(ql - 1) + ".output_query.dense.weight";
    const std::string required[] = {
        "model.audio.conv1.weight",
        "model.audio.conv2.weight",
        "model.audio.embed_positions.weight",
        "model.audio.layers.0.self_attn.q_proj.weight",
        last_whisper,
        "model.audio.layer_norm.weight",
        "model.audio.q_tokens",
        "model.audio.qformer.bert.embeddings.LayerNorm.weight",
        "model.audio.qformer.bert.encoder.layer.0.crossattention.self.query.weight",
        last_qformer,
        "model.audio.audio_proj.weight",
    };
    for (const std::string &name : required) {
      if (!weights.contains(name)) return fail("missing audio tensor '" + name + "'");
    }
    if (detail) *detail = "audio weights present in read-only safetensors";
    return true;
  } catch (const std::exception &e) {
    return fail(e.what());
  }
}

bool parse_wemm_audio_config_json(const Json &a, WemmAudioGeometry *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (!a.is_object()) return fail("audio config is not a JSON object");
  if (a.contains("model_type") && a.at("model_type").is_string() &&
      a.at("model_type").as_string() != "whisper") {
    return fail("unsupported audio_config.model_type (expected whisper)");
  }
  auto req_pos_int = [&](const Json &obj, const char *key, int *dst) -> bool {
    if (!obj.contains(key) || !obj.at(key).is_number()) return false;
    const int val = obj.at(key).as_int();
    if (val <= 0) return false;
    *dst = val;
    return true;
  };
  auto req_pos_num = [&](const Json &obj, const char *key, double *dst) -> bool {
    if (!obj.contains(key) || !obj.at(key).is_number()) return false;
    const double val = obj.at(key).as_number();
    if (!std::isfinite(val) || val <= 0.0) return false;
    *dst = val;
    return true;
  };
  WemmAudioGeometry g;
  if (!req_pos_int(a, "encoder_layers", &g.encoder_layers) ||
      !req_pos_int(a, "d_model", &g.d_model) ||
      !req_pos_int(a, "encoder_attention_heads", &g.encoder_attention_heads) ||
      !req_pos_int(a, "encoder_ffn_dim", &g.encoder_ffn_dim) ||
      !req_pos_int(a, "num_mel_bins", &g.num_mel_bins) ||
      !req_pos_int(a, "max_source_positions", &g.max_source_positions) ||
      !req_pos_num(a, "second_per_window", &g.second_per_window) ||
      !req_pos_num(a, "second_stride", &g.second_stride)) {
    return fail("invalid or missing numeric field in WeMM audio_config");
  }
  if (g.num_mel_bins > kWemmAudioFftBins) {
    return fail("audio_config.num_mel_bins exceeds FFT bin count (201)");
  }
  if (g.d_model % g.encoder_attention_heads != 0) {
    return fail("audio_config.d_model must be divisible by encoder_attention_heads");
  }
  if (g.max_source_positions != kWemmAudioMaxSourcePositions) {
    return fail("unsupported audio_config.max_source_positions (expected 1500)");
  }
  if (std::fabs(g.second_stride - g.second_per_window) > 1e-9) {
    return fail("overlapping audio Q-Former windows (second_stride != second_per_window) are not supported");
  }
  const int win = g.window_frames();
  const int str = g.window_stride();
  if (win <= 0 || str <= 0 || g.max_source_positions < win || (g.max_source_positions - win) % str != 0) {
    return fail("audio_config.second_per_window does not evenly divide max_source_positions");
  }
  if (!a.contains("activation_function") || !a.at("activation_function").is_string() ||
      a.at("activation_function").as_string() != "gelu") {
    return fail("unsupported audio_config.activation_function (expected gelu)");
  }
  if (a.contains("scale_embedding") && a.at("scale_embedding").as_bool()) {
    return fail("audio_config.scale_embedding=true is not supported");
  }
  if (!a.contains("qformer_config") || !a.at("qformer_config").is_object()) {
    return fail("audio_config has no qformer_config");
  }
  const Json &q = a.at("qformer_config");
  if (!req_pos_int(q, "hidden_size", &g.qformer_hidden_size) ||
      !req_pos_int(q, "num_hidden_layers", &g.qformer_layers) ||
      !req_pos_int(q, "num_attention_heads", &g.qformer_attention_heads) ||
      !req_pos_int(q, "intermediate_size", &g.qformer_intermediate_size) ||
      !req_pos_int(q, "query_length", &g.qformer_query_length) ||
      !req_pos_int(q, "cross_attention_freq", &g.qformer_cross_attention_freq) ||
      !req_pos_int(q, "out_hidden_size", &g.out_hidden_size) ||
      !req_pos_int(q, "encoder_width", &g.qformer_encoder_width)) {
    return fail("invalid or missing integer field in WeMM qformer_config");
  }
  if (g.qformer_query_length != 1 || g.qformer_cross_attention_freq != 1) {
    return fail("unsupported qformer_config (expected query_length=1, cross_attention_freq=1)");
  }
  if (g.qformer_hidden_size % g.qformer_attention_heads != 0) {
    return fail("qformer_config.hidden_size must be divisible by num_attention_heads");
  }
  if (g.qformer_encoder_width != g.d_model) {
    return fail("qformer_config.encoder_width must match audio_config.d_model");
  }
  if (!q.contains("hidden_act") || !q.at("hidden_act").is_string() ||
      q.at("hidden_act").as_string() != "gelu" ||
      !q.contains("position_embedding_type") || !q.at("position_embedding_type").is_string() ||
      q.at("position_embedding_type").as_string() != "absolute") {
    return fail("unsupported qformer_config activation/position embedding settings");
  }
  if (q.contains("layer_norm_eps") && q.at("layer_norm_eps").is_number()) {
    const double eps = q.at("layer_norm_eps").as_number();
    if (std::isfinite(eps) && eps > 0.0) g.qformer_layer_norm_eps = eps;
  }
  if (out) *out = g;
  if (error != nullptr) error->clear();
  return true;
}

bool validate_wemm_audio_config_json(const Json &a, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (!a.is_object()) return fail("audio config is not a JSON object");
  auto a_int = [&](const char *key, int expected) {
    return a.contains(key) && a.at(key).is_number() && a.at(key).as_int() == expected;
  };
  auto a_num = [&](const char *key, double expected) {
    return a.contains(key) && a.at(key).is_number() &&
           std::fabs(a.at(key).as_number() - expected) < 1e-9;
  };
  if (a.contains("model_type") && a.at("model_type").as_string() != "whisper") {
    return fail("unsupported audio_config.model_type (expected whisper)");
  }
  if (!a_int("encoder_layers", kWemmAudioWhisperLayers) || !a_int("d_model", kWemmAudioWhisperHidden) ||
      !a_int("encoder_attention_heads", kWemmAudioWhisperHeads) ||
      !a_int("encoder_ffn_dim", kWemmAudioWhisperIntermediate) ||
      !a_int("num_mel_bins", kWemmAudioMelBins) ||
      !a_int("max_source_positions", kWemmAudioMaxSourcePositions) ||
      !a_num("second_per_window", kWemmAudioSecondsPerToken) ||
      !a_num("second_stride", kWemmAudioSecondsPerToken)) {
    return fail("unsupported WeMM audio_config geometry (expected Whisper encoder 12x768 + 80 mel bins)");
  }
  if (!a.contains("activation_function") || a.at("activation_function").as_string() != "gelu") {
    return fail("unsupported audio_config.activation_function (expected gelu)");
  }
  if (a.contains("scale_embedding") && a.at("scale_embedding").as_bool()) {
    return fail("audio_config.scale_embedding=true is not supported");
  }
  if (!a.contains("qformer_config")) return fail("audio_config has no qformer_config");
  const Json &q = a.at("qformer_config");
  auto q_int = [&](const char *key, int expected) {
    return q.contains(key) && q.at(key).is_number() && q.at(key).as_int() == expected;
  };
  if (!q_int("hidden_size", kWemmAudioQFormerHidden) ||
      !q_int("num_hidden_layers", kWemmAudioQFormerLayers) ||
      !q_int("num_attention_heads", kWemmAudioQFormerHeads) ||
      !q_int("intermediate_size", kWemmAudioQFormerIntermediate) ||
      !q_int("query_length", 1) || !q_int("cross_attention_freq", 1) ||
      !q_int("out_hidden_size", kWemmAudioOutputHidden) ||
      !q_int("encoder_width", kWemmAudioQFormerHidden)) {
    return fail("unsupported WeMM qformer_config geometry (expected 2x768, 1 query, out 1024)");
  }
  if (!q.contains("hidden_act") || q.at("hidden_act").as_string() != "gelu" ||
      !q.contains("position_embedding_type") ||
      q.at("position_embedding_type").as_string() != "absolute") {
    return fail("unsupported qformer_config activation/position embedding settings");
  }
  if (error != nullptr) error->clear();
  return true;
}

bool wemm_split_canonical_audio_prompt(const std::string &canonical_text, std::string *before,
                                       std::string *after, std::string *error) {
  static const std::string kMarker = "<|audio|>";
  const std::size_t first = canonical_text.find(kMarker);
  if (first == std::string::npos) {
    if (error) *error = "audio prompt must contain exactly one <|audio|> placeholder (found 0)";
    return false;
  }
  if (canonical_text.find(kMarker, first + kMarker.size()) != std::string::npos) {
    if (error) *error = "audio prompt must contain exactly one <|audio|> placeholder (found multiple); only one audio per flat request is supported in this build";
    return false;
  }
  if (before) *before = canonical_text.substr(0, first);
  if (after) *after = canonical_text.substr(first + kMarker.size());
  return true;
}

std::string wemm_audio_prompt_block(const WemmAudioGroups &groups) {
  std::string out;
  out.reserve(64 + static_cast<std::size_t>(groups.audio_tokens) * std::string("<|audio_pad|>").size());
  out += "<|audio_start|>";
  for (std::size_t i = 0; i < groups.group_tokens.size(); ++i) {
    const double seconds = i < groups.timestamps.size() ? groups.timestamps[i] : 5.0 * static_cast<double>(i);
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "<%.1f seconds>", seconds);
    out += buffer;
    for (int j = 0; j < groups.group_tokens[i]; ++j) out += "<|audio_pad|>";
  }
  out += "<|audio_end|>";
  return out;
}

std::string wemm_render_audio_prompt(const std::string &before, const std::string &after,
                                     const WemmAudioGroups &groups) {
  std::string rendered;
  rendered.reserve(64 + before.size() + after.size() +
                   static_cast<std::size_t>(std::max(0, groups.audio_tokens)) * 13);
  rendered += "\n<|im_start|>user\n";
  rendered += python_strip(before);
  rendered += wemm_audio_prompt_block(groups);
  rendered += python_strip(after);
  rendered += "<|im_end|>\n";
  return rendered;
}

bool wemm_build_audio_position_ids(const std::vector<int> &input_ids, int expected_audio_tokens,
                                   std::vector<int> *pos_t, std::vector<int> *pos_h,
                                   std::vector<int> *pos_w, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const int L = static_cast<int>(input_ids.size());
  if (L <= 0) return fail("native audio template is empty");
  if (input_ids.back() != 248077) return fail("native audio template must end with <embedding> token id 248077");
  int start = -1, end = -1;
  int pad_count = 0;
  for (int i = 0; i < L; ++i) {
    const int id = input_ids[static_cast<std::size_t>(i)];
    if (id == kWemmAudioStartTokenId) {
      if (start >= 0) return fail("native audio template contains multiple <|audio_start|> tokens");
      start = i;
    } else if (id == kWemmAudioEndTokenId) {
      if (end >= 0) return fail("native audio template contains multiple <|audio_end|> tokens");
      end = i;
    } else if (id == kWemmAudioTokenId) {
      ++pad_count;
    }
    if (id == 248053 || id == 248054 || id == 248056 || id == 248057) {
      return fail("native audio-only template contains image/video tokens, which are not supported in mixed requests");
    }
  }
  if (start < 0) return fail("native audio template is missing <|audio_start|>");
  if (end < 0) return fail("native audio template is missing <|audio_end|>");
  if (end <= start) return fail("native audio template has <|audio_end|> before <|audio_start|>");
  for (int i = start + 1; i < end; ++i) {
    if (input_ids[static_cast<std::size_t>(i)] == kWemmAudioStartTokenId ||
        input_ids[static_cast<std::size_t>(i)] == kWemmAudioEndTokenId) {
      return fail("nested audio marker inside <|audio_start|>...<|audio_end|> block");
    }
  }
  int inside_pads = 0;
  for (int i = start + 1; i < end; ++i) {
    if (input_ids[static_cast<std::size_t>(i)] == kWemmAudioTokenId) ++inside_pads;
  }
  if (inside_pads != pad_count) {
    return fail("audio_pad tokens must all be inside <|audio_start|>...<|audio_end|>");
  }
  if (pad_count != expected_audio_tokens) {
    return fail("native audio template audio_pad count " + std::to_string(pad_count) +
                " does not match expected audio token count " + std::to_string(expected_audio_tokens));
  }
  if (pad_count <= 0) return fail("native audio template contains zero audio_pad tokens");
  std::vector<int> positions(static_cast<std::size_t>(L));
  for (int i = 0; i < L; ++i) positions[static_cast<std::size_t>(i)] = i;
  if (pos_t) *pos_t = positions;
  if (pos_h) *pos_h = positions;
  if (pos_w) *pos_w = positions;
  return true;
}


namespace {
std::vector<float> read_tensor(SafetensorsFile *weights, const std::string &name,
                               const std::vector<long long> &expected) {
  const SafetensorInfo &info = weights->info(name);
  if (info.shape.size() != expected.size()) {
    throw std::runtime_error("audio tensor '" + name + "' has unexpected rank");
  }
  std::size_t product = 1;
  std::size_t i = 0;
  for (const long long dim : expected) {
    if (dim <= 0 || info.shape[i] != dim) {
      throw std::runtime_error("audio tensor '" + name + "' has unexpected shape");
    }
    product *= static_cast<std::size_t>(dim);
    ++i;
  }
  if (info.dtype != "BF16" && info.dtype != "F32") {
    throw std::runtime_error("audio tensor '" + name + "' has unsupported dtype " + info.dtype);
  }
  std::vector<float> values = weights->to_float32(name);
  if (values.size() != product) throw std::runtime_error("audio tensor '" + name + "' size mismatch");
  return values;
}
}  // namespace

struct WemmAudioTower::Impl {
  struct WhisperLayer {
    std::vector<float> q_w, q_b, k_w, v_w, v_b, out_w, out_b;
    std::vector<float> self_ln_w, self_ln_b;
    std::vector<float> fc1_w, fc1_b, fc2_w, fc2_b;
    std::vector<float> final_ln_w, final_ln_b;
  };
  struct QFormerLayer {
    std::vector<float> self_q_w, self_q_b, self_k_w, self_k_b, self_v_w, self_v_b;
    std::vector<float> self_out_w, self_out_b, self_ln_w, self_ln_b;
    std::vector<float> cross_q_w, cross_q_b, cross_k_w, cross_k_b, cross_v_w, cross_v_b;
    std::vector<float> cross_out_w, cross_out_b, cross_ln_w, cross_ln_b;
    std::vector<float> int_w, int_b, out_w, out_b, out_ln_w, out_ln_b;
  };
  WemmAudioGeometry geom;
  WemmAudioLoadInfo info;
  std::vector<float> conv1_w, conv1_b, conv2_w, conv2_b, pos_embed;
  std::vector<WhisperLayer> layers;
  std::vector<float> final_ln_w, final_ln_b;
  std::vector<float> q_tokens;
  std::vector<float> q_embed_ln_w, q_embed_ln_b;
  std::vector<QFormerLayer> q_layers;
  std::vector<float> audio_proj_w, audio_proj_b;
};

WemmAudioTower::WemmAudioTower() : impl_(std::make_unique<Impl>()) {}
WemmAudioTower::~WemmAudioTower() = default;
const WemmAudioLoadInfo &WemmAudioTower::load_info() const { return impl_->info; }
const WemmAudioGeometry &WemmAudioTower::geometry() const { return impl_->geom; }

std::shared_ptr<WemmAudioTower> WemmAudioTower::build_from_reader(const WemmAudioGeometry &g,
                                                                  const AudioWeightReader &reader,
                                                                  std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<WemmAudioTower> {
    if (error) *error = message;
    return nullptr;
  };
  try {
    std::shared_ptr<WemmAudioTower> tower(new WemmAudioTower());
    Impl &s = *tower->impl_;
    s.geom = g;
    const long long H = g.d_model;
    const long long F = g.encoder_ffn_dim;
    const long long MEL = g.num_mel_bins;
    const long long T = g.max_source_positions;
    const long long QH = g.qformer_hidden_size;
    const long long QI = g.qformer_intermediate_size;
    const long long EW = g.qformer_encoder_width;
    const long long OH = g.out_hidden_size;
    std::size_t count = 0, bytes = 0;
    auto read = [&](const std::string &name, const std::vector<long long> &expected) {
      std::vector<float> values = reader(name, expected);
      std::size_t product = 1;
      for (const long long dim : expected) {
        if (dim <= 0) throw std::runtime_error("audio tensor '" + name + "' has invalid expected shape");
        product *= static_cast<std::size_t>(dim);
      }
      if (values.size() != product) throw std::runtime_error("audio tensor '" + name + "' size mismatch");
      for (const float value : values) {
        if (!std::isfinite(value)) {
          throw std::runtime_error("audio tensor '" + name + "' contains a non-finite decoded value");
        }
      }
      ++count;
      bytes += values.size() * sizeof(float);
      return values;
    };
    const std::string p = "model.audio.";
    s.conv1_w = read(p + "conv1.weight", {H, MEL, 3});
    s.conv1_b = read(p + "conv1.bias", {H});
    s.conv2_w = read(p + "conv2.weight", {H, H, 3});
    s.conv2_b = read(p + "conv2.bias", {H});
    s.pos_embed = read(p + "embed_positions.weight", {T, H});
    s.layers.resize(static_cast<std::size_t>(g.encoder_layers));
    for (int li = 0; li < g.encoder_layers; ++li) {
      const std::string b = p + "layers." + std::to_string(li) + ".";
      Impl::WhisperLayer &layer = s.layers[static_cast<std::size_t>(li)];
      layer.q_w = read(b + "self_attn.q_proj.weight", {H, H});
      layer.q_b = read(b + "self_attn.q_proj.bias", {H});
      layer.k_w = read(b + "self_attn.k_proj.weight", {H, H});
      layer.v_w = read(b + "self_attn.v_proj.weight", {H, H});
      layer.v_b = read(b + "self_attn.v_proj.bias", {H});
      layer.out_w = read(b + "self_attn.out_proj.weight", {H, H});
      layer.out_b = read(b + "self_attn.out_proj.bias", {H});
      layer.self_ln_w = read(b + "self_attn_layer_norm.weight", {H});
      layer.self_ln_b = read(b + "self_attn_layer_norm.bias", {H});
      layer.fc1_w = read(b + "fc1.weight", {F, H});
      layer.fc1_b = read(b + "fc1.bias", {F});
      layer.fc2_w = read(b + "fc2.weight", {H, F});
      layer.fc2_b = read(b + "fc2.bias", {H});
      layer.final_ln_w = read(b + "final_layer_norm.weight", {H});
      layer.final_ln_b = read(b + "final_layer_norm.bias", {H});
    }
    s.final_ln_w = read(p + "layer_norm.weight", {H});
    s.final_ln_b = read(p + "layer_norm.bias", {H});
    s.q_tokens = read(p + "q_tokens", {1, 1, QH});
    const std::string qb = p + "qformer.bert.";
    s.q_embed_ln_w = read(qb + "embeddings.LayerNorm.weight", {QH});
    s.q_embed_ln_b = read(qb + "embeddings.LayerNorm.bias", {QH});
    s.q_layers.resize(static_cast<std::size_t>(g.qformer_layers));
    for (int li = 0; li < g.qformer_layers; ++li) {
      const std::string b = qb + "encoder.layer." + std::to_string(li) + ".";
      Impl::QFormerLayer &layer = s.q_layers[static_cast<std::size_t>(li)];
      layer.self_q_w = read(b + "attention.self.query.weight", {QH, QH});
      layer.self_q_b = read(b + "attention.self.query.bias", {QH});
      layer.self_k_w = read(b + "attention.self.key.weight", {QH, QH});
      layer.self_k_b = read(b + "attention.self.key.bias", {QH});
      layer.self_v_w = read(b + "attention.self.value.weight", {QH, QH});
      layer.self_v_b = read(b + "attention.self.value.bias", {QH});
      layer.self_out_w = read(b + "attention.output.dense.weight", {QH, QH});
      layer.self_out_b = read(b + "attention.output.dense.bias", {QH});
      layer.self_ln_w = read(b + "attention.output.LayerNorm.weight", {QH});
      layer.self_ln_b = read(b + "attention.output.LayerNorm.bias", {QH});
      layer.cross_q_w = read(b + "crossattention.self.query.weight", {QH, QH});
      layer.cross_q_b = read(b + "crossattention.self.query.bias", {QH});
      layer.cross_k_w = read(b + "crossattention.self.key.weight", {QH, EW});
      layer.cross_k_b = read(b + "crossattention.self.key.bias", {QH});
      layer.cross_v_w = read(b + "crossattention.self.value.weight", {QH, EW});
      layer.cross_v_b = read(b + "crossattention.self.value.bias", {QH});
      layer.cross_out_w = read(b + "crossattention.output.dense.weight", {QH, QH});
      layer.cross_out_b = read(b + "crossattention.output.dense.bias", {QH});
      layer.cross_ln_w = read(b + "crossattention.output.LayerNorm.weight", {QH});
      layer.cross_ln_b = read(b + "crossattention.output.LayerNorm.bias", {QH});
      layer.int_w = read(b + "intermediate_query.dense.weight", {QI, QH});
      layer.int_b = read(b + "intermediate_query.dense.bias", {QI});
      layer.out_w = read(b + "output_query.dense.weight", {QH, QI});
      layer.out_b = read(b + "output_query.dense.bias", {QH});
      layer.out_ln_w = read(b + "output_query.LayerNorm.weight", {QH});
      layer.out_ln_b = read(b + "output_query.LayerNorm.bias", {QH});
    }
    s.audio_proj_w = read(p + "audio_proj.weight", {OH, QH});
    s.audio_proj_b = read(p + "audio_proj.bias", {OH});
    s.info.available = true;
    s.info.state = "loaded";
    s.info.whisper_layers = g.encoder_layers;
    s.info.qformer_layers = g.qformer_layers;
    s.info.hidden = g.d_model;
    s.info.encoder_width = g.qformer_encoder_width;
    s.info.qformer_hidden = g.qformer_hidden_size;
    s.info.out_hidden = g.out_hidden_size;
    s.info.mel_bins = g.num_mel_bins;
    s.info.second_per_window = g.second_per_window;
    s.info.tokens_per_chunk = g.tokens_per_chunk();
    s.info.weight_tensors = count;
    s.info.weight_bytes_fp32 = bytes;
    return tower;
  } catch (const std::exception &e) {
    return fail(std::string("cannot load WeMM audio weights: ") + e.what());
  }
}

namespace {
// Shared config parsing for eager load and header-only probe.
bool parse_wemm_audio_model_config(const std::string &model_dir, WemmAudioGeometry *out,
                                   std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const Json root = Json::parse(read_text_file(model_dir + "/config.json"));
  if (!root.contains("audio_config")) return fail("model config.json has no audio_config");
  const Json &a = root.at("audio_config");
  WemmAudioGeometry g;
  std::string config_error;
  if (!parse_wemm_audio_config_json(a, &g, &config_error)) return fail(config_error);
  auto root_int = [&](const char *key, int expected) {
    return root.contains(key) && root.at(key).is_number() && root.at(key).as_int() == expected;
  };
  if (!root_int("audio_token_id", kWemmAudioTokenId) ||
      !root_int("embedding_dimension", g.out_hidden_size)) {
    return fail("WeMM audio special token id or output dimension differs from the supported native audio template");
  }
  if (root.contains("text_config") && root.at("text_config").is_object()) {
    const Json &tc = root.at("text_config");
    if (tc.contains("hidden_size") && tc.at("hidden_size").is_number() &&
        tc.at("hidden_size").as_int() != g.out_hidden_size) {
      return fail("audio qformer out_hidden_size does not match text_config.hidden_size");
    }
  }
  if (out) *out = g;
  if (error) error->clear();
  return true;
}

void fill_wemm_audio_gguf_info(const gguf::MappedModel &model, const std::string &audio_gguf_path,
                               bool lazy, WemmAudioLoadInfo *target) {
  auto meta_string = [&model](const char *key) -> std::string {
    const auto it = model.metadata().values.find(key);
    if (it == model.metadata().values.end() || it->second.kind != gguf::MetaValue::Kind::String) {
      return std::string();
    }
    return it->second.string;
  };
  WemmAudioLoadInfo &info = *target;
  info.format = "gguf";
  info.source_dtype = wemm_gguf_audio_source_dtype(model);
  info.resource_path = audio_gguf_path;
  info.resource_bytes = model.file_size();
  info.architecture = meta_string("general.architecture");
  info.protocol = meta_string("wemm.audio.protocol");
  info.config_sha256 = sha256_bytes(meta_string("wemm.audio.config"));
  info.source_config_sha256 = meta_string("wemm.audio.source_config_sha256");
  info.weight_source = "read-only-" + info.source_dtype + "-decoded-to-cpu-fp32";
  info.profile = "cpu-fp32";
  info.compute_units = "cpu";
  info.whisper_layers = kWemmAudioWhisperLayers;
  info.qformer_layers = kWemmAudioQFormerLayers;
  info.hidden = kWemmAudioWhisperHidden;
  info.out_hidden = kWemmAudioOutputHidden;
  std::size_t tensors = 0;
  std::size_t bytes = 0;
  for (const WemmGgufAudioTensorMapping &mapping : wemm_gguf_audio_tensor_mappings()) {
    std::size_t product = 1;
    for (const std::int64_t dim : mapping.canonical_shape) {
      if (dim > 0) product *= static_cast<std::size_t>(dim);
    }
    bytes += product * sizeof(float);
    ++tensors;
  }
  info.weight_tensors = tensors;
  info.weight_bytes_fp32 = bytes;
  info.detail = "Whisper encoder (12 blocks) + 2-layer Q-Former (1 query / 10-frame window) + audio_proj 768->1024 " +
                std::string(lazy ? "present in read-only WeMM audio GGUF (" : "loaded from read-only WeMM audio GGUF (") +
                info.architecture + ", " + std::to_string(info.weight_tensors) + " tensors, source_dtype=" +
                info.source_dtype + ")" + (lazy ? "; CPU FP32 weights load lazily" : " as CPU FP32");
}
}  // namespace

bool WemmAudioTower::probe(const std::string &model_dir, WemmAudioLoadInfo *out, std::string *error) {
  try {
    WemmAudioGeometry g;
    std::string config_error;
    if (!parse_wemm_audio_model_config(model_dir, &g, &config_error)) {
      if (error) *error = config_error;
      return false;
    }
    std::string detail;
    if (!wemm_audio_weights_present(model_dir, &detail)) {
      if (error) *error = detail;
      return false;
    }
    std::string source_file, source_path;
    resolve_audio_source_descriptor(model_dir, &source_file, &source_path);
    WemmAudioLoadInfo info;
    info.available = true;
    info.state = "unloaded";
    info.format = "safetensors";
    info.source_dtype = "bf16-safetensors";
    info.resource_path = source_path;
    info.architecture = "WeMMEmbeddingOmniAudio";
    info.protocol = "safetensors-config";
    info.weight_source = "read-only-bf16-safetensors-widened-to-cpu-fp32";
    info.profile = "cpu-fp32";
    info.compute_units = "cpu";
    info.whisper_layers = g.encoder_layers;
    info.qformer_layers = g.qformer_layers;
    info.hidden = g.d_model;
    info.encoder_width = g.qformer_encoder_width;
    info.qformer_hidden = g.qformer_hidden_size;
    info.out_hidden = g.out_hidden_size;
    info.mel_bins = g.num_mel_bins;
    info.second_per_window = g.second_per_window;
    info.tokens_per_chunk = g.tokens_per_chunk();
    info.weight_tensors = g.weight_tensor_count();
    info.weight_bytes_fp32 = g.weight_bytes_fp32();
    info.detail = audio_detail_text(g, "present in read-only BF16 safetensors; CPU FP32 weights load lazily");
    if (out) *out = info;
    if (error) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error) *error = std::string("cannot probe WeMM audio weights: ") + e.what();
    return false;
  }
}

bool WemmAudioTower::probe_gguf(const std::string &audio_gguf_path, WemmAudioLoadInfo *out, std::string *error) {
  try {
    gguf::MappedModel model;
    std::string read_error;
    if (!gguf::read_model(audio_gguf_path, &model, &read_error)) {
      if (error) *error = "WeMM audio GGUF resource rejected: " + read_error;
      return false;
    }
    std::string validation_error;
    if (!wemm_gguf_audio_validate_model(model, &validation_error)) {
      if (error) *error = "WeMM audio GGUF resource rejected: " + validation_error;
      return false;
    }
    WemmAudioLoadInfo info;
    info.available = true;
    info.state = "unloaded";
    fill_wemm_audio_gguf_info(model, audio_gguf_path, true, &info);
    if (out) *out = info;
    if (error) error->clear();
    return true;
  } catch (const std::exception &e) {
    if (error) *error = std::string("cannot probe WeMM audio GGUF weights: ") + e.what();
    return false;
  }
}

std::shared_ptr<const WemmAudioTower> WemmAudioTower::load(const std::string &model_dir,
                                                           std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<const WemmAudioTower> {
    if (error) *error = message;
    return nullptr;
  };
  const double start = now_ms();
  try {
    WemmAudioGeometry g;
    std::string config_error;
    if (!parse_wemm_audio_model_config(model_dir, &g, &config_error)) return fail(config_error);
    SafetensorsFile weights = SafetensorsFile::open_model_dir_readonly(model_dir);
    AudioWeightReader reader = [&weights](const std::string &name, const std::vector<long long> &expected) {
      return read_tensor(&weights, name, expected);
    };
    std::shared_ptr<WemmAudioTower> tower = build_from_reader(g, reader, error);
    if (!tower) return nullptr;
    std::string source_file, source_path;
    resolve_audio_source_descriptor(model_dir, &source_file, &source_path);
    WemmAudioLoadInfo &info = tower->impl_->info;
    info.format = "safetensors";
    info.source_dtype = "bf16-safetensors";
    info.resource_path = source_path;
    info.architecture = "WeMMEmbeddingOmniAudio";
    info.protocol = "safetensors-config";
    info.load_ms = now_ms() - start;
    info.peak_rss_bytes = process_rss_bytes();
    info.detail = audio_detail_text(g, "loaded from read-only BF16 safetensors as CPU FP32");
    return tower;
  } catch (const std::exception &e) {
    return fail(std::string("cannot load WeMM audio weights: ") + e.what());
  }
}

std::shared_ptr<const WemmAudioTower> WemmAudioTower::load_gguf(const std::string &audio_gguf_path,
                                                               std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<const WemmAudioTower> {
    if (error) *error = message;
    return nullptr;
  };
  const double start = now_ms();
  try {
    gguf::MappedModel model;
    std::string read_error;
    if (!gguf::read_model(audio_gguf_path, &model, &read_error)) {
      return fail("WeMM audio GGUF resource rejected: " + read_error);
    }
    std::string validation_error;
    if (!wemm_gguf_audio_validate_model(model, &validation_error)) {
      return fail("WeMM audio GGUF resource rejected: " + validation_error);
    }
    AudioWeightReader reader = [&model](const std::string &canonical, const std::vector<long long> &expected) {
      const WemmGgufAudioTensorMapping *mapping = wemm_gguf_audio_find_by_canonical(canonical);
      if (mapping == nullptr) {
        throw std::runtime_error("audio tensor '" + canonical + "' is not in the WeMM audio GGUF mapping");
      }
      const std::vector<std::int64_t> &shape = mapping->canonical_shape;
      if (shape.size() != expected.size()) {
        throw std::runtime_error("audio tensor '" + canonical + "' canonical shape rank mismatch");
      }
      for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] != expected[i]) {
          throw std::runtime_error("audio tensor '" + canonical + "' canonical shape mismatch");
        }
      }
      std::vector<float> values;
      std::string decode_error;
      if (!wemm_gguf_audio_decode_tensor(model, *mapping, &values, &decode_error)) {
        throw std::runtime_error(decode_error);
      }
      return values;
    };
    std::shared_ptr<WemmAudioTower> tower = build_from_reader(WemmAudioGeometry{}, reader, error);
    if (!tower) return nullptr;
    WemmAudioLoadInfo &info = tower->impl_->info;
    fill_wemm_audio_gguf_info(model, audio_gguf_path, false, &info);
    info.load_ms = now_ms() - start;
    info.peak_rss_bytes = process_rss_bytes();
    return tower;
  } catch (const std::exception &e) {
    return fail(std::string("cannot load WeMM audio weights from GGUF: ") + e.what());
  }
}

bool WemmAudioTower::project(const WemmAudioFeatures &features, std::vector<float> *audio_embeds,
                             WemmAudioStats *stats, std::string *error) const {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (!impl_ || !impl_->info.available) return fail("WeMM audio tower is not loaded");
  if (audio_embeds == nullptr) return fail("null audio tower output");
  const Impl &s = *impl_;
  const WemmAudioGeometry &g = s.geom;
  const int MEL = g.num_mel_bins;
  const int mel_frames = g.mel_frames();
  const int T = g.max_source_positions;
  const int H = g.d_model;
  const int Heads = g.encoder_attention_heads;
  const int D = g.whisper_head_dim();
  const int Ffn = g.encoder_ffn_dim;
  const int W = g.window_frames();
  const int B = g.tokens_per_chunk();
  const int QH = g.qformer_hidden_size;
  const int QHeads = g.qformer_attention_heads;
  const int QD = g.qformer_head_dim();
  const int QFfn = g.qformer_intermediate_size;
  const int EW = g.qformer_encoder_width;
  const int OH = g.out_hidden_size;
  const float q_ln_eps = static_cast<float>(g.qformer_layer_norm_eps);

  if (features.mel_bins != MEL) {
    return fail("audio features mel_bins " + std::to_string(features.mel_bins) +
                " does not match loaded audio tower num_mel_bins " + std::to_string(MEL));
  }
  if (features.chunks <= 0 || features.input_features.size() !=
                                  static_cast<std::size_t>(features.chunks) *
                                      static_cast<std::size_t>(MEL) *
                                      static_cast<std::size_t>(mel_frames)) {
    return fail("audio features have wrong shape for chunks");
  }
  if (!all_finite(features.input_features)) return fail("audio features contain non-finite values");
  const double total_start = now_ms();
  WemmAudioStats out_stats;
  out_stats.chunks = features.chunks;
  out_stats.whisper_layers = g.encoder_layers;
  out_stats.qformer_layers = g.qformer_layers;
  out_stats.mel_frames = mel_frames;
  out_stats.windows = B;
  out_stats.tokens = features.chunks * B;
  std::vector<float> projected_all(static_cast<std::size_t>(features.chunks) *
                                       static_cast<std::size_t>(B) *
                                       static_cast<std::size_t>(OH),
                                   0.0f);
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<float> logits(static_cast<std::size_t>(W));
  std::vector<float> probs(static_cast<std::size_t>(W));
  std::vector<float> accum(static_cast<std::size_t>(QD));

  for (int c = 0; c < features.chunks; ++c) {
    const float *mel = features.input_features.data() +
                       static_cast<std::size_t>(c) * static_cast<std::size_t>(MEL) *
                           static_cast<std::size_t>(mel_frames);
    // 1. Whisper conv stem: conv1 (MEL->H, k3, pad1, stride1), GELU,
    // conv2 (H->H, k3, pad1, stride2), GELU, then learned positions.
    double t0 = now_ms();
    std::vector<float> im2col(static_cast<std::size_t>(mel_frames) * static_cast<std::size_t>(MEL) * 3, 0.0f);
    for (int t = 0; t < mel_frames; ++t) {
      for (int i = 0; i < MEL; ++i) {
        for (int k = 0; k < 3; ++k) {
          const int src_t = t + k - 1;
          float value = 0.0f;
          if (src_t >= 0 && src_t < mel_frames) {
            value = mel[static_cast<std::size_t>(i) * mel_frames + static_cast<std::size_t>(src_t)];
          }
          im2col[(static_cast<std::size_t>(t) * MEL + i) * 3 + k] = value;
        }
      }
    }
    std::vector<float> conv1_out;
    linear_forward(im2col.data(), s.conv1_w.data(), s.conv1_b.data(), mel_frames, MEL * 3, H, conv1_out);
    for (float &value : conv1_out) value = gelu_erf(value);
    im2col.clear();
    im2col.shrink_to_fit();

    std::vector<float> hidden;
    hidden.reserve(static_cast<std::size_t>(T) * H);
    {
      std::vector<float> col2(static_cast<std::size_t>(T) * H * 3, 0.0f);
      for (int t = 0; t < T; ++t) {
        for (int i = 0; i < H; ++i) {
          for (int k = 0; k < 3; ++k) {
            const int src_t = 2 * t + k - 1;
            float value = 0.0f;
            if (src_t >= 0 && src_t < mel_frames) {
              value = conv1_out[static_cast<std::size_t>(src_t) * H + static_cast<std::size_t>(i)];
            }
            col2[(static_cast<std::size_t>(t) * H + i) * 3 + k] = value;
          }
        }
      }
      linear_forward(col2.data(), s.conv2_w.data(), s.conv2_b.data(), T, H * 3, H, hidden);
    }
    conv1_out.clear();
    conv1_out.shrink_to_fit();
    for (std::size_t i = 0; i < hidden.size(); ++i) {
      const float value = gelu_erf(hidden[i]);
      hidden[i] = value + s.pos_embed[i];
    }
    out_stats.conv_ms += now_ms() - t0;

    // 2. Bidirectional Whisper encoder layers.
    t0 = now_ms();
    std::vector<float> normed, qraw, kraw, vraw, q_head, k_head, v_head, scores, attn_concat,
        attn_out, tmp, ff_out;
    q_head.resize(static_cast<std::size_t>(Heads) * T * D);
    k_head.resize(q_head.size());
    v_head.resize(q_head.size());
    attn_concat.resize(static_cast<std::size_t>(T) * H);
    scores.resize(static_cast<std::size_t>(T) * T);
    for (int li = 0; li < g.encoder_layers; ++li) {
      const Impl::WhisperLayer &lw = s.layers[static_cast<std::size_t>(li)];
      normed = layer_norm_rows(hidden.data(), T, H, lw.self_ln_w.data(), lw.self_ln_b.data(), 1e-5f);
      linear_forward(normed.data(), lw.q_w.data(), lw.q_b.data(), T, H, H, qraw);
      linear_forward(normed.data(), lw.k_w.data(), nullptr, T, H, H, kraw);
      linear_forward(normed.data(), lw.v_w.data(), lw.v_b.data(), T, H, H, vraw);
      for (int t = 0; t < T; ++t) {
        const float *qrow = qraw.data() + static_cast<std::size_t>(t) * H;
        const float *krow = kraw.data() + static_cast<std::size_t>(t) * H;
        const float *vrow = vraw.data() + static_cast<std::size_t>(t) * H;
        for (int h = 0; h < Heads; ++h) {
          float *qd = q_head.data() + (static_cast<std::size_t>(h) * T + t) * D;
          float *kd = k_head.data() + (static_cast<std::size_t>(h) * T + t) * D;
          float *vd = v_head.data() + (static_cast<std::size_t>(h) * T + t) * D;
          for (int d = 0; d < D; ++d) {
            qd[d] = qrow[h * D + d] * attn_scale;
            kd[d] = krow[h * D + d];
            vd[d] = vrow[h * D + d];
          }
        }
      }
      for (int h = 0; h < Heads; ++h) {
        const float *qh = q_head.data() + static_cast<std::size_t>(h) * T * D;
        const float *kh = k_head.data() + static_cast<std::size_t>(h) * T * D;
        const float *vh = v_head.data() + static_cast<std::size_t>(h) * T * D;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, T, D, 1.0f, qh, D, kh, D, 0.0f,
                    scores.data(), T);
        for (int r = 0; r < T; ++r) {
          float *row = scores.data() + static_cast<std::size_t>(r) * T;
          float max_value = row[0];
          for (int j = 1; j < T; ++j) max_value = std::max(max_value, row[j]);
          double sum = 0.0;
          for (int j = 0; j < T; ++j) {
            const float e = std::exp(row[j] - max_value);
            row[j] = e;
            sum += e;
          }
          const float inv = static_cast<float>(1.0 / sum);
          for (int j = 0; j < T; ++j) row[j] *= inv;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, T, D, T, 1.0f, scores.data(), T, vh, D,
                    0.0f, attn_concat.data() + static_cast<std::size_t>(h) * D, H);
      }
      linear_forward(attn_concat.data(), lw.out_w.data(), lw.out_b.data(), T, H, H, attn_out);
      for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += attn_out[i];
      normed = layer_norm_rows(hidden.data(), T, H, lw.final_ln_w.data(), lw.final_ln_b.data(), 1e-5f);
      linear_forward(normed.data(), lw.fc1_w.data(), lw.fc1_b.data(), T, H, Ffn, tmp);
      for (float &value : tmp) value = gelu_erf(value);
      linear_forward(tmp.data(), lw.fc2_w.data(), lw.fc2_b.data(), T, Ffn, H, ff_out);
      for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += ff_out[i];
    }
    std::vector<float> speech = layer_norm_rows(hidden.data(), T, H, s.final_ln_w.data(),
                                                s.final_ln_b.data(), 1e-5f);
    hidden.clear();
    hidden.shrink_to_fit();
    q_head.clear(); k_head.clear(); v_head.clear(); scores.clear();
    q_head.shrink_to_fit(); k_head.shrink_to_fit(); v_head.shrink_to_fit(); scores.shrink_to_fit();
    out_stats.whisper_ms += now_ms() - t0;

    // 3. Q-Former over B non-overlapping W-frame windows (stride == W).
    // speech [T, EW] is contiguous [B windows, W frames, EW].
    t0 = now_ms();
    const float *encoder_windows = speech.data();
    std::vector<float> query_rows(static_cast<std::size_t>(B) * QH);
    {
      const std::vector<float> q0 = layer_norm_rows(s.q_tokens.data(), 1, QH, s.q_embed_ln_w.data(),
                                                    s.q_embed_ln_b.data(), q_ln_eps);
      for (int b = 0; b < B; ++b) {
        std::copy(q0.begin(), q0.end(), query_rows.data() + static_cast<std::size_t>(b) * QH);
      }
    }
    std::vector<float> self_v, self_dense, h1, cross_q, cross_k, cross_v, cross_ctx, cross_out,
        h2, ff1, ff2, h_next;
    cross_ctx.resize(static_cast<std::size_t>(B) * QH);
    for (int li = 0; li < g.qformer_layers; ++li) {
      const Impl::QFormerLayer &lw = s.q_layers[static_cast<std::size_t>(li)];
      linear_forward(query_rows.data(), lw.self_v_w.data(), lw.self_v_b.data(), B, QH, QH, self_v);
      linear_forward(self_v.data(), lw.self_out_w.data(), lw.self_out_b.data(), B, QH, QH, self_dense);
      for (std::size_t i = 0; i < self_dense.size(); ++i) self_dense[i] += query_rows[i];
      h1 = layer_norm_rows(self_dense.data(), B, QH, lw.self_ln_w.data(), lw.self_ln_b.data(), q_ln_eps);

      linear_forward(h1.data(), lw.cross_q_w.data(), lw.cross_q_b.data(), B, QH, QH, cross_q);
      linear_forward(encoder_windows, lw.cross_k_w.data(), lw.cross_k_b.data(), B * W, EW, QH, cross_k);
      linear_forward(encoder_windows, lw.cross_v_w.data(), lw.cross_v_b.data(), B * W, EW, QH, cross_v);
      const float qscale = 1.0f / std::sqrt(static_cast<float>(QD));
      for (int b = 0; b < B; ++b) {
        const float *qrow = cross_q.data() + static_cast<std::size_t>(b) * QH;
        for (int h = 0; h < QHeads; ++h) {
          const float *qv = qrow + h * QD;
          float max_value = -1e30f;
          for (int j = 0; j < W; ++j) {
            const float *kv = cross_k.data() + (static_cast<std::size_t>(b) * W + j) * QH + h * QD;
            float dot = 0.0f;
            for (int d = 0; d < QD; ++d) dot += qv[d] * kv[d];
            logits[static_cast<std::size_t>(j)] = dot * qscale;
            max_value = std::max(max_value, logits[static_cast<std::size_t>(j)]);
          }
          double sum = 0.0;
          for (int j = 0; j < W; ++j) {
            probs[static_cast<std::size_t>(j)] = std::exp(logits[static_cast<std::size_t>(j)] - max_value);
            sum += probs[static_cast<std::size_t>(j)];
          }
          const float inv = static_cast<float>(1.0 / sum);
          std::fill(accum.begin(), accum.end(), 0.0f);
          for (int j = 0; j < W; ++j) {
            const float prob = probs[static_cast<std::size_t>(j)] * inv;
            const float *vv = cross_v.data() + (static_cast<std::size_t>(b) * W + j) * QH + h * QD;
            for (int d = 0; d < QD; ++d) accum[static_cast<std::size_t>(d)] += prob * vv[d];
          }
          float *dst = cross_ctx.data() + static_cast<std::size_t>(b) * QH + h * QD;
          std::copy(accum.begin(), accum.end(), dst);
        }
      }
      linear_forward(cross_ctx.data(), lw.cross_out_w.data(), lw.cross_out_b.data(), B, QH, QH, cross_out);
      for (std::size_t i = 0; i < cross_out.size(); ++i) cross_out[i] += h1[i];
      h2 = layer_norm_rows(cross_out.data(), B, QH, lw.cross_ln_w.data(), lw.cross_ln_b.data(), q_ln_eps);
      linear_forward(h2.data(), lw.int_w.data(), lw.int_b.data(), B, QH, QFfn, ff1);
      for (float &value : ff1) value = gelu_erf(value);
      linear_forward(ff1.data(), lw.out_w.data(), lw.out_b.data(), B, QFfn, QH, ff2);
      for (std::size_t i = 0; i < ff2.size(); ++i) ff2[i] += h2[i];
      h_next = layer_norm_rows(ff2.data(), B, QH, lw.out_ln_w.data(), lw.out_ln_b.data(), q_ln_eps);
      query_rows.swap(h_next);
    }
    out_stats.qformer_ms += now_ms() - t0;

    t0 = now_ms();
    std::vector<float> projected;
    linear_forward(query_rows.data(), s.audio_proj_w.data(), s.audio_proj_b.data(), B, QH, OH, projected);
    if (!all_finite(projected)) return fail("audio tower produced non-finite projected embeddings");
    std::copy(projected.begin(), projected.end(),
              projected_all.data() + static_cast<std::size_t>(c) * B * OH);
    out_stats.project_ms += now_ms() - t0;
  }
  out_stats.forward_ms = now_ms() - total_start;
  out_stats.total_ms = out_stats.forward_ms;
  *audio_embeds = std::move(projected_all);
  if (stats) *stats = out_stats;
  return true;
}

}  // namespace ghostane
