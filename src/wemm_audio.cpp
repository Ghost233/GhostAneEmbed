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
#include <stdexcept>
#include <string>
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
// num_mel_filters=80, min_frequency=0, max_frequency=8000,
// sampling_rate=16000, norm="slaney", mel_scale="slaney").
const std::vector<double> &whisper_mel_filters() {
  static const std::vector<double> filters = [] {
    const int bins = kWemmAudioFftBins;
    const int mels = kWemmAudioMelBins;
    const double sampling_rate = kWemmAudioSampleRate;
    const double mel_min = slaney_hz_to_mel(0.0);
    const double mel_max = slaney_hz_to_mel(8000.0);
    std::vector<double> filter_freqs(mels + 2);
    for (int i = 0; i < mels + 2; ++i) {
      const double mel = mel_min + (mel_max - mel_min) * static_cast<double>(i) / (mels + 1);
      filter_freqs[static_cast<std::size_t>(i)] = slaney_mel_to_hz(mel);
    }
    std::vector<double> fft_freqs(bins);
    for (int b = 0; b < bins; ++b) {
      fft_freqs[static_cast<std::size_t>(b)] =
          static_cast<double>(b) * (sampling_rate / 2.0) / static_cast<double>(bins - 1);
    }
    std::vector<double> filter_diff(mels + 1);
    for (int i = 0; i <= mels; ++i) {
      filter_diff[static_cast<std::size_t>(i)] =
          filter_freqs[static_cast<std::size_t>(i + 1)] - filter_freqs[static_cast<std::size_t>(i)];
    }
    std::vector<double> out(static_cast<std::size_t>(bins) * mels, 0.0);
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
        out[static_cast<std::size_t>(b) * mels + m] = tri * enorm;
      }
    }
    return out;
  }();
  return filters;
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

bool wemm_build_audio_groups(int sample_count, int chunks, WemmAudioGroups *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("null audio grouping output");
  *out = WemmAudioGroups{};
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
  const int audio_length = chunks * kWemmAudioTokensPerChunk;
  const double duration = static_cast<double>(sample_count) / static_cast<double>(kWemmAudioSampleRate);
  const double padded_duration = static_cast<double>(audio_length) * kWemmAudioSecondsPerToken;
  double duration_seconds = padded_duration;
  double requested = duration;
  if (requested < 0.0) requested = 0.0;
  duration_seconds = std::min(padded_duration, requested);
  int effective = static_cast<int>(std::ceil(duration / kWemmAudioSecondsPerToken - 1e-9));
  effective = std::max(1, std::min(audio_length, effective));
  if (duration_seconds <= 0.0) {
    duration_seconds = std::min(padded_duration, static_cast<double>(effective) * kWemmAudioSecondsPerToken);
  }
  const double sample_fps = 0.2;
  const int group_count = std::max(1, static_cast<int>(std::ceil(duration_seconds * sample_fps - 1e-9)));
  const double tokens_per_group = 1.0 / (sample_fps * kWemmAudioSecondsPerToken);  // 25
  int token_offset = 0;
  for (int g = 0; g < group_count; ++g) {
    const int end = std::min(effective, static_cast<int>(std::ceil((g + 1) * tokens_per_group - 1e-9)));
    if (end > token_offset) {
      out->timestamps.push_back(static_cast<double>(token_offset) / 5.0);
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

bool prepare_wemm_audio_features(const DecodedAudio &audio, WemmAudioFeatures *out, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (out == nullptr) return fail("null audio feature output");
  *out = WemmAudioFeatures{};
  if (audio.samples.empty()) return fail("audio decode produced no samples");
  if (static_cast<long long>(audio.samples.size()) >
      static_cast<long long>(kWemmAudioMaxSeconds) * kWemmAudioSampleRate) {
    return fail("audio duration exceeds the official 360-second max_audio_seconds limit");
  }
  for (const float sample : audio.samples) {
    if (!std::isfinite(sample)) return fail("decoded audio samples contain non-finite (NaN or infinity) values");
  }
  // Official WhisperFeatureExtract pads audio shorter than one second to
  // 16000 samples before splitting into 30-second (480000-sample) chunks.
  const std::size_t padded_samples = std::max<std::size_t>(audio.samples.size(), kWemmAudioSampleRate);
  const int chunks = static_cast<int>((padded_samples + kWemmAudioChunkSamples - 1) / kWemmAudioChunkSamples);
  const int total_frames = chunks * kWemmAudioMelFrames;
  out->chunks = chunks;
  out->audio_tokens = chunks * kWemmAudioTokensPerChunk;
  out->sample_count = static_cast<int>(audio.samples.size());
  out->duration_seconds = static_cast<double>(audio.samples.size()) / static_cast<double>(kWemmAudioSampleRate);
  out->input_features.assign(static_cast<std::size_t>(total_frames) * kWemmAudioMelBins, 0.0f);

  std::array<double, kWemmAudioFftLength> window{};
  for (int n = 0; n < kWemmAudioFftLength; ++n) {
    // torch.hann_window(400) periodic Hann window.
    window[static_cast<std::size_t>(n)] =
        0.5 - 0.5 * std::cos(2.0 * 3.141592653589793238462643383279502884 * n /
                            static_cast<double>(kWemmAudioFftLength));
  }
  const std::vector<double> &filters = whisper_mel_filters();
  Dft400 dft;
  std::array<double, kWemmAudioFftLength> in_re{}, in_im{}, out_re{}, out_im{};
  const int n_fft = kWemmAudioFftLength;
  const int hop = kWemmAudioHopLength;
  const int pad = n_fft / 2;  // torch.stft center=True reflect padding
  std::vector<double> magnitudes(static_cast<std::size_t>(kWemmAudioMelFrames) * kWemmAudioFftBins);
  std::vector<double> mel(static_cast<std::size_t>(kWemmAudioMelFrames) * kWemmAudioMelBins);
  std::vector<double> log_values(static_cast<std::size_t>(kWemmAudioMelFrames) * kWemmAudioMelBins);
  const std::size_t sample_count = audio.samples.size();
  const std::size_t waveform_length = static_cast<std::size_t>(kWemmAudioChunkSamples);
  for (int c = 0; c < chunks; ++c) {
    const std::size_t chunk_start = static_cast<std::size_t>(c) * waveform_length;
    auto chunk_sample = [&](std::int64_t relative_index) -> float {
      if (relative_index < 0) {
        const std::int64_t mirrored = -relative_index;  // torch reflect excludes edge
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
    // 1. STFT frames: 3000 frames of 400 samples, reflect center pad 200,
    // periodic Hann window, unnormalized RFFT magnitudes squared.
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
    // 2. Slaney mel projection: mel_spec[time, mel] = magnitudes @ filters.
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, kWemmAudioMelFrames, kWemmAudioMelBins,
                kWemmAudioFftBins, 1.0, magnitudes.data(), kWemmAudioFftBins, filters.data(),
                kWemmAudioMelBins, 0.0, mel.data(), kWemmAudioMelBins);
    double max_log = -1e300;
    for (std::size_t i = 0; i < mel.size(); ++i) {
      const double clamped = std::max(mel[i], 1e-10);
      const double value = std::log10(clamped);
      log_values[i] = value;
      max_log = std::max(max_log, value);
    }
    const double floor = max_log - 8.0;
    // Write official [mel_bins=80, time=3000] row-major layout per chunk.
    const std::size_t chunk_base = static_cast<std::size_t>(c) * kWemmAudioMelBins * kWemmAudioMelFrames;
    for (int t = 0; t < kWemmAudioMelFrames; ++t) {
      for (int m = 0; m < kWemmAudioMelBins; ++m) {
        const double value = std::max(log_values[static_cast<std::size_t>(t) * kWemmAudioMelBins + m], floor);
        out->input_features[chunk_base + static_cast<std::size_t>(m) * kWemmAudioMelFrames + t] =
            static_cast<float>((value + 4.0) / 4.0);
      }
    }
  }
  return true;
}

bool wemm_audio_weights_present(const std::string &model_dir, std::string *detail) {
  auto fail = [&](const std::string &message) {
    if (detail) *detail = message;
    return false;
  };
  try {
    const SafetensorsFile weights = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    const char *required[] = {
        "model.audio.conv1.weight",
        "model.audio.conv2.weight",
        "model.audio.embed_positions.weight",
        "model.audio.layers.0.self_attn.q_proj.weight",
        "model.audio.layers.11.fc2.weight",
        "model.audio.layer_norm.weight",
        "model.audio.q_tokens",
        "model.audio.qformer.bert.embeddings.LayerNorm.weight",
        "model.audio.qformer.bert.encoder.layer.0.crossattention.self.query.weight",
        "model.audio.qformer.bert.encoder.layer.1.output_query.dense.weight",
        "model.audio.audio_proj.weight",
    };
    for (const char *name : required) {
      if (!weights.contains(name)) return fail(std::string("missing audio tensor '") + name + "'");
    }
    if (detail) *detail = "audio weights present in read-only safetensors";
    return true;
  } catch (const std::exception &e) {
    return fail(e.what());
  }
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

std::shared_ptr<WemmAudioTower> WemmAudioTower::build_from_reader(const AudioWeightReader &reader,
                                                                  std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<WemmAudioTower> {
    if (error) *error = message;
    return nullptr;
  };
  try {
    std::shared_ptr<WemmAudioTower> tower(new WemmAudioTower());
    Impl &s = *tower->impl_;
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
    s.conv1_w = read(p + "conv1.weight", {kWemmAudioWhisperHidden, kWemmAudioMelBins, 3});
    s.conv1_b = read(p + "conv1.bias", {kWemmAudioWhisperHidden});
    s.conv2_w = read(p + "conv2.weight", {kWemmAudioWhisperHidden, kWemmAudioWhisperHidden, 3});
    s.conv2_b = read(p + "conv2.bias", {kWemmAudioWhisperHidden});
    s.pos_embed = read(p + "embed_positions.weight", {kWemmAudioMaxSourcePositions, kWemmAudioWhisperHidden});
    s.layers.resize(kWemmAudioWhisperLayers);
    for (int li = 0; li < kWemmAudioWhisperLayers; ++li) {
      const std::string b = p + "layers." + std::to_string(li) + ".";
      Impl::WhisperLayer &layer = s.layers[static_cast<std::size_t>(li)];
      layer.q_w = read(b + "self_attn.q_proj.weight", {kWemmAudioWhisperHidden, kWemmAudioWhisperHidden});
      layer.q_b = read(b + "self_attn.q_proj.bias", {kWemmAudioWhisperHidden});
      layer.k_w = read(b + "self_attn.k_proj.weight", {kWemmAudioWhisperHidden, kWemmAudioWhisperHidden});
      layer.v_w = read(b + "self_attn.v_proj.weight", {kWemmAudioWhisperHidden, kWemmAudioWhisperHidden});
      layer.v_b = read(b + "self_attn.v_proj.bias", {kWemmAudioWhisperHidden});
      layer.out_w = read(b + "self_attn.out_proj.weight", {kWemmAudioWhisperHidden, kWemmAudioWhisperHidden});
      layer.out_b = read(b + "self_attn.out_proj.bias", {kWemmAudioWhisperHidden});
      layer.self_ln_w = read(b + "self_attn_layer_norm.weight", {kWemmAudioWhisperHidden});
      layer.self_ln_b = read(b + "self_attn_layer_norm.bias", {kWemmAudioWhisperHidden});
      layer.fc1_w = read(b + "fc1.weight", {kWemmAudioWhisperIntermediate, kWemmAudioWhisperHidden});
      layer.fc1_b = read(b + "fc1.bias", {kWemmAudioWhisperIntermediate});
      layer.fc2_w = read(b + "fc2.weight", {kWemmAudioWhisperHidden, kWemmAudioWhisperIntermediate});
      layer.fc2_b = read(b + "fc2.bias", {kWemmAudioWhisperHidden});
      layer.final_ln_w = read(b + "final_layer_norm.weight", {kWemmAudioWhisperHidden});
      layer.final_ln_b = read(b + "final_layer_norm.bias", {kWemmAudioWhisperHidden});
    }
    s.final_ln_w = read(p + "layer_norm.weight", {kWemmAudioWhisperHidden});
    s.final_ln_b = read(p + "layer_norm.bias", {kWemmAudioWhisperHidden});
    s.q_tokens = read(p + "q_tokens", {1, 1, kWemmAudioQFormerHidden});
    const std::string qb = p + "qformer.bert.";
    s.q_embed_ln_w = read(qb + "embeddings.LayerNorm.weight", {kWemmAudioQFormerHidden});
    s.q_embed_ln_b = read(qb + "embeddings.LayerNorm.bias", {kWemmAudioQFormerHidden});
    s.q_layers.resize(kWemmAudioQFormerLayers);
    for (int li = 0; li < kWemmAudioQFormerLayers; ++li) {
      const std::string b = qb + "encoder.layer." + std::to_string(li) + ".";
      Impl::QFormerLayer &layer = s.q_layers[static_cast<std::size_t>(li)];
      layer.self_q_w = read(b + "attention.self.query.weight", {768, 768});
      layer.self_q_b = read(b + "attention.self.query.bias", {768});
      layer.self_k_w = read(b + "attention.self.key.weight", {768, 768});
      layer.self_k_b = read(b + "attention.self.key.bias", {768});
      layer.self_v_w = read(b + "attention.self.value.weight", {768, 768});
      layer.self_v_b = read(b + "attention.self.value.bias", {768});
      layer.self_out_w = read(b + "attention.output.dense.weight", {768, 768});
      layer.self_out_b = read(b + "attention.output.dense.bias", {768});
      layer.self_ln_w = read(b + "attention.output.LayerNorm.weight", {768});
      layer.self_ln_b = read(b + "attention.output.LayerNorm.bias", {768});
      layer.cross_q_w = read(b + "crossattention.self.query.weight", {768, 768});
      layer.cross_q_b = read(b + "crossattention.self.query.bias", {768});
      layer.cross_k_w = read(b + "crossattention.self.key.weight", {768, 768});
      layer.cross_k_b = read(b + "crossattention.self.key.bias", {768});
      layer.cross_v_w = read(b + "crossattention.self.value.weight", {768, 768});
      layer.cross_v_b = read(b + "crossattention.self.value.bias", {768});
      layer.cross_out_w = read(b + "crossattention.output.dense.weight", {768, 768});
      layer.cross_out_b = read(b + "crossattention.output.dense.bias", {768});
      layer.cross_ln_w = read(b + "crossattention.output.LayerNorm.weight", {768});
      layer.cross_ln_b = read(b + "crossattention.output.LayerNorm.bias", {768});
      layer.int_w = read(b + "intermediate_query.dense.weight", {3072, 768});
      layer.int_b = read(b + "intermediate_query.dense.bias", {3072});
      layer.out_w = read(b + "output_query.dense.weight", {768, 3072});
      layer.out_b = read(b + "output_query.dense.bias", {768});
      layer.out_ln_w = read(b + "output_query.LayerNorm.weight", {768});
      layer.out_ln_b = read(b + "output_query.LayerNorm.bias", {768});
    }
    s.audio_proj_w = read(p + "audio_proj.weight", {kWemmAudioOutputHidden, kWemmAudioQFormerHidden});
    s.audio_proj_b = read(p + "audio_proj.bias", {kWemmAudioOutputHidden});
    s.info.available = true;
    s.info.state = "loaded";
    s.info.whisper_layers = kWemmAudioWhisperLayers;
    s.info.qformer_layers = kWemmAudioQFormerLayers;
    s.info.hidden = kWemmAudioWhisperHidden;
    s.info.out_hidden = kWemmAudioOutputHidden;
    s.info.weight_tensors = count;
    s.info.weight_bytes_fp32 = bytes;
    return tower;
  } catch (const std::exception &e) {
    return fail(std::string("cannot load WeMM audio weights: ") + e.what());
  }
}

namespace {
// Shared config validation for eager load and the T54d header-only probe.
bool validate_wemm_audio_model_config(const std::string &model_dir, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  const Json root = Json::parse(read_text_file(model_dir + "/config.json"));
  if (!root.contains("audio_config")) return fail("model config.json has no audio_config");
  const Json &a = root.at("audio_config");
  std::string config_error;
  if (!validate_wemm_audio_config_json(a, &config_error)) return fail(config_error);
  auto root_int = [&](const char *key, int expected) {
    return root.contains(key) && root.at(key).is_number() && root.at(key).as_int() == expected;
  };
  if (!root_int("audio_token_id", kWemmAudioTokenId) ||
      !root_int("embedding_dimension", kWemmAudioOutputHidden)) {
    return fail("WeMM audio special token id or output dimension differs from the supported native audio template");
  }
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
    std::string config_error;
    if (!validate_wemm_audio_model_config(model_dir, &config_error)) {
      if (error) *error = config_error;
      return false;
    }
    std::string detail;
    if (!wemm_audio_weights_present(model_dir, &detail)) {
      if (error) *error = detail;
      return false;
    }
    WemmAudioLoadInfo info;
    info.available = true;
    info.state = "unloaded";
    info.format = "safetensors";
    info.source_dtype = "bf16-safetensors";
    info.resource_path = model_dir + "/model.safetensors";
    info.architecture = "WeMMEmbeddingOmniAudio";
    info.protocol = "safetensors-config";
    info.weight_source = "read-only-bf16-safetensors-widened-to-cpu-fp32";
    info.profile = "cpu-fp32";
    info.compute_units = "cpu";
    info.whisper_layers = kWemmAudioWhisperLayers;
    info.qformer_layers = kWemmAudioQFormerLayers;
    info.hidden = kWemmAudioWhisperHidden;
    info.out_hidden = kWemmAudioOutputHidden;
    info.weight_tensors = 244;
    info.weight_bytes_fp32 = 431389696;
    info.detail = "Whisper encoder (12 blocks) + 2-layer Q-Former (1 query / 10-frame window) + audio_proj 768->1024 present in read-only BF16 safetensors; CPU FP32 weights load lazily";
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
    std::string config_error;
    if (!validate_wemm_audio_model_config(model_dir, &config_error)) return fail(config_error);
    SafetensorsFile weights = SafetensorsFile::open_readonly(model_dir + "/model.safetensors");
    AudioWeightReader reader = [&weights](const std::string &name, const std::vector<long long> &expected) {
      return read_tensor(&weights, name, expected);
    };
    std::shared_ptr<WemmAudioTower> tower = build_from_reader(reader, error);
    if (!tower) return nullptr;
    WemmAudioLoadInfo &info = tower->impl_->info;
    info.format = "safetensors";
    info.source_dtype = "bf16-safetensors";
    info.resource_path = model_dir + "/model.safetensors";
    info.architecture = "WeMMEmbeddingOmniAudio";
    info.protocol = "safetensors-config";
    info.load_ms = now_ms() - start;
    info.peak_rss_bytes = process_rss_bytes();
    info.detail = "Whisper encoder (12 blocks) + 2-layer Q-Former (1 query / 10-frame window) + audio_proj 768->1024 loaded from read-only BF16 safetensors as CPU FP32";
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
    std::shared_ptr<WemmAudioTower> tower = build_from_reader(reader, error);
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
  if (features.chunks <= 0 || features.input_features.size() !=
                                  static_cast<std::size_t>(features.chunks) * kWemmAudioMelBins * kWemmAudioMelFrames) {
    return fail("audio features have wrong shape for chunks");
  }
  if (!all_finite(features.input_features)) return fail("audio features contain non-finite values");
  const Impl &s = *impl_;
  const double total_start = now_ms();
  WemmAudioStats out_stats;
  out_stats.chunks = features.chunks;
  out_stats.whisper_layers = kWemmAudioWhisperLayers;
  out_stats.qformer_layers = kWemmAudioQFormerLayers;
  out_stats.mel_frames = kWemmAudioMelFrames;
  out_stats.windows = kWemmAudioTokensPerChunk;
  out_stats.tokens = features.chunks * kWemmAudioTokensPerChunk;
  std::vector<float> projected_all(static_cast<std::size_t>(features.chunks) * kWemmAudioTokensPerChunk *
                                   kWemmAudioOutputHidden, 0.0f);

  constexpr int T = kWemmAudioMaxSourcePositions;   // 1500
  constexpr int H = kWemmAudioWhisperHidden;        // 768
  constexpr int Heads = kWemmAudioWhisperHeads;     // 12
  constexpr int D = kWemmAudioWhisperHeadDim;       // 64
  constexpr int Ffn = kWemmAudioWhisperIntermediate; // 3072
  constexpr int B = kWemmAudioTokensPerChunk;       // 150 windows per chunk
  constexpr int W = kWemmAudioWindowFrames;         // 10 encoder frames per window
  constexpr int QH = kWemmAudioQFormerHidden;       // 768
  constexpr int QHeads = kWemmAudioQFormerHeads;    // 12
  constexpr int QD = kWemmAudioQFormerHeadDim;      // 64
  constexpr int QFfn = kWemmAudioQFormerIntermediate; // 3072
  constexpr int OH = kWemmAudioOutputHidden;        // 1024
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

  for (int c = 0; c < features.chunks; ++c) {
    const float *mel = features.input_features.data() +
                       static_cast<std::size_t>(c) * kWemmAudioMelBins * kWemmAudioMelFrames;
    // 1. Whisper conv stem: conv1 (80->768, k3, pad1, stride1), GELU,
    // conv2 (768->768, k3, pad1, stride2), GELU, then learned positions.
    double t0 = now_ms();
    std::vector<float> im2col(static_cast<std::size_t>(kWemmAudioMelFrames) * kWemmAudioMelBins * 3, 0.0f);
    for (int t = 0; t < kWemmAudioMelFrames; ++t) {
      for (int i = 0; i < kWemmAudioMelBins; ++i) {
        for (int k = 0; k < 3; ++k) {
          const int src_t = t + k - 1;
          float value = 0.0f;
          if (src_t >= 0 && src_t < kWemmAudioMelFrames) {
            value = mel[static_cast<std::size_t>(i) * kWemmAudioMelFrames + static_cast<std::size_t>(src_t)];
          }
          im2col[(static_cast<std::size_t>(t) * kWemmAudioMelBins + i) * 3 + k] = value;
        }
      }
    }
    std::vector<float> conv1_out;
    linear_forward(im2col.data(), s.conv1_w.data(), s.conv1_b.data(), kWemmAudioMelFrames,
                   kWemmAudioMelBins * 3, H, conv1_out);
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
            if (src_t >= 0 && src_t < kWemmAudioMelFrames) {
              // conv1_out is row-major [time=3000, channel=768].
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

    // 2. Twelve bidirectional Whisper encoder layers.
    t0 = now_ms();
    std::vector<float> normed, qraw, kraw, vraw, q_head, k_head, v_head, scores, attn_concat,
        attn_out, tmp, ff_out;
    q_head.resize(static_cast<std::size_t>(Heads) * T * D);
    k_head.resize(q_head.size());
    v_head.resize(q_head.size());
    attn_concat.resize(static_cast<std::size_t>(T) * H);
    scores.resize(static_cast<std::size_t>(T) * T);
    for (int li = 0; li < kWemmAudioWhisperLayers; ++li) {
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
                    0.0f,
                    attn_concat.data() + static_cast<std::size_t>(h) * D, H);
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

    // 3. Q-Former over 150 non-overlapping 10-frame windows. Because kernel
    // == stride == 10, speech [1500,768] is already [150 windows,10 frames,768].
    t0 = now_ms();
    const float *encoder_windows = speech.data();
    std::vector<float> query_rows(static_cast<std::size_t>(B) * QH);
    {
      const std::vector<float> q0 = layer_norm_rows(s.q_tokens.data(), 1, QH, s.q_embed_ln_w.data(),
                                                    s.q_embed_ln_b.data(), 1e-12f);
      for (int b = 0; b < B; ++b) {
        std::copy(q0.begin(), q0.end(), query_rows.data() + static_cast<std::size_t>(b) * QH);
      }
    }
    std::vector<float> self_v, self_dense, h1, cross_q, cross_k, cross_v, cross_ctx, cross_out,
        h2, ff1, ff2, h_next;
    cross_ctx.resize(static_cast<std::size_t>(B) * QH);
    for (int li = 0; li < kWemmAudioQFormerLayers; ++li) {
      const Impl::QFormerLayer &lw = s.q_layers[static_cast<std::size_t>(li)];
      // Self-attention over a single query token: softmax([score]) = 1, so the
      // context is exactly value(hidden); the dense projection and residual
      // LayerNorm match BertSelfOutput.
      linear_forward(query_rows.data(), lw.self_v_w.data(), lw.self_v_b.data(), B, QH, QH, self_v);
      linear_forward(self_v.data(), lw.self_out_w.data(), lw.self_out_b.data(), B, QH, QH, self_dense);
      for (std::size_t i = 0; i < self_dense.size(); ++i) self_dense[i] += query_rows[i];
      h1 = layer_norm_rows(self_dense.data(), B, QH, lw.self_ln_w.data(), lw.self_ln_b.data(), 1e-12f);

      linear_forward(h1.data(), lw.cross_q_w.data(), lw.cross_q_b.data(), B, QH, QH, cross_q);
      linear_forward(encoder_windows, lw.cross_k_w.data(), lw.cross_k_b.data(), B * W, QH, QH, cross_k);
      linear_forward(encoder_windows, lw.cross_v_w.data(), lw.cross_v_b.data(), B * W, QH, QH, cross_v);
      const float qscale = 1.0f / std::sqrt(static_cast<float>(QD));
      for (int b = 0; b < B; ++b) {
        const float *qrow = cross_q.data() + static_cast<std::size_t>(b) * QH;
        for (int h = 0; h < QHeads; ++h) {
          const float *qv = qrow + h * QD;
          float logits[W];
          float max_value = -1e30f;
          for (int j = 0; j < W; ++j) {
            const float *kv = cross_k.data() +
                              (static_cast<std::size_t>(b) * W + j) * QH + h * QD;
            float dot = 0.0f;
            for (int d = 0; d < QD; ++d) dot += qv[d] * kv[d];
            logits[j] = dot * qscale;
            max_value = std::max(max_value, logits[j]);
          }
          double sum = 0.0;
          float probs[W];
          for (int j = 0; j < W; ++j) {
            probs[j] = std::exp(logits[j] - max_value);
            sum += probs[j];
          }
          const float inv = static_cast<float>(1.0 / sum);
          float accum[QD] = {0.0f};
          for (int j = 0; j < W; ++j) {
            const float prob = probs[j] * inv;
            const float *vv = cross_v.data() +
                              (static_cast<std::size_t>(b) * W + j) * QH + h * QD;
            for (int d = 0; d < QD; ++d) accum[d] += prob * vv[d];
          }
          float *dst = cross_ctx.data() + static_cast<std::size_t>(b) * QH + h * QD;
          std::copy(accum, accum + QD, dst);
        }
      }
      linear_forward(cross_ctx.data(), lw.cross_out_w.data(), lw.cross_out_b.data(), B, QH, QH, cross_out);
      for (std::size_t i = 0; i < cross_out.size(); ++i) cross_out[i] += h1[i];
      h2 = layer_norm_rows(cross_out.data(), B, QH, lw.cross_ln_w.data(), lw.cross_ln_b.data(), 1e-12f);
      linear_forward(h2.data(), lw.int_w.data(), lw.int_b.data(), B, QH, QFfn, ff1);
      for (float &value : ff1) value = gelu_erf(value);
      linear_forward(ff1.data(), lw.out_w.data(), lw.out_b.data(), B, QFfn, QH, ff2);
      for (std::size_t i = 0; i < ff2.size(); ++i) ff2[i] += h2[i];
      h_next = layer_norm_rows(ff2.data(), B, QH, lw.out_ln_w.data(), lw.out_ln_b.data(), 1e-12f);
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
