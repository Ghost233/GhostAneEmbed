#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "audio_decode.h"

namespace ghostane {

class Json;

// Config-driven Whisper encoder + Q-Former + audio_proj geometry (defaults
// match Omni-0.9B). Parsed from config.json audio_config so 0.9B, 3B, 5B, and
// 9B checkpoints share one audio tower implementation.
struct WemmAudioGeometry {
  int encoder_layers = 12;
  int d_model = 768;
  int encoder_attention_heads = 12;
  int encoder_ffn_dim = 3072;
  int num_mel_bins = 80;
  int max_source_positions = 1500;
  double second_per_window = 0.2;
  double second_stride = 0.2;
  int qformer_layers = 2;
  int qformer_hidden_size = 768;
  int qformer_attention_heads = 12;
  int qformer_intermediate_size = 3072;
  int qformer_encoder_width = 768;
  int qformer_query_length = 1;
  int qformer_cross_attention_freq = 1;
  int out_hidden_size = 1024;
  double qformer_layer_norm_eps = 1e-12;

  int whisper_head_dim() const { return encoder_attention_heads > 0 ? d_model / encoder_attention_heads : 0; }
  int qformer_head_dim() const {
    return qformer_attention_heads > 0 ? qformer_hidden_size / qformer_attention_heads : 0;
  }
  int mel_frames() const { return max_source_positions * 2; }
  int window_frames() const;
  int window_stride() const;
  int tokens_per_chunk() const;
  std::size_t weight_tensor_count() const {
    return static_cast<std::size_t>(5 + encoder_layers * 15 + 2 + 1 + 2 + qformer_layers * 26 + 2);
  }
  std::size_t weight_bytes_fp32() const;
};

// Parses and validates arbitrary supported WeMM audio_config JSON (0.9B/3B/5B/9B).
bool parse_wemm_audio_config_json(const Json &audio_config, WemmAudioGeometry *out, std::string *error);

// Strict 0.9B validator used by the T44b WeMM audio GGUF resource contract
// (wemm.audio.config JSON). Pure metadata check; no tensor payload is read.
bool validate_wemm_audio_config_json(const Json &audio_config, std::string *error);

// WeMM-Embedding-Omni-0.9B audio front end constants (Qwen3.5 mixer config:
// Whisper encoder 12 layers + 2-layer Q-Former with 1 query token + audio_proj).
// Values are validated against the read-only checkpoint config.json by
// WemmAudioTower::load; nothing here is tuned to a local path.
inline constexpr int kWemmAudioTokenId = 248076;
inline constexpr int kWemmAudioStartTokenId = 248070;
inline constexpr int kWemmAudioEndTokenId = 248071;
inline constexpr int kWemmAudioSampleRate = 16000;
inline constexpr int kWemmAudioChunkSeconds = 30;
inline constexpr int kWemmAudioChunkSamples = kWemmAudioSampleRate * kWemmAudioChunkSeconds;  // 480000
inline constexpr int kWemmAudioMelBins = 80;
inline constexpr int kWemmAudioMelFrames = 3000;
inline constexpr int kWemmAudioFftLength = 400;
inline constexpr int kWemmAudioFftBins = kWemmAudioFftLength / 2 + 1;  // 201
inline constexpr int kWemmAudioHopLength = 160;
inline constexpr int kWemmAudioWhisperHidden = 768;
inline constexpr int kWemmAudioWhisperLayers = 12;
inline constexpr int kWemmAudioWhisperHeads = 12;
inline constexpr int kWemmAudioWhisperHeadDim = 64;
inline constexpr int kWemmAudioWhisperIntermediate = 3072;
inline constexpr int kWemmAudioMaxSourcePositions = 1500;
inline constexpr int kWemmAudioQFormerLayers = 2;
inline constexpr int kWemmAudioQFormerHidden = 768;
inline constexpr int kWemmAudioQFormerHeads = 12;
inline constexpr int kWemmAudioQFormerHeadDim = 64;
inline constexpr int kWemmAudioQFormerIntermediate = 3072;
inline constexpr int kWemmAudioOutputHidden = 1024;
// audio_config.second_per_window = second_stride = 0.2: every 30 s chunk
// (1500 encoder frames) unfolds into 150 overlapping windows of 10 frames.
inline constexpr int kWemmAudioWindowFrames = 10;
inline constexpr int kWemmAudioTokensPerChunk = 150;
inline constexpr double kWemmAudioSecondsPerToken = 0.2;
// Standalone audio grouping (official audio processor): 0.2 s/token * 0.2 fps
// -> 25 audio tokens per 5-second group; boundaries insert timestamp tokens.
inline constexpr int kWemmAudioTokensPerGroup = 25;
inline constexpr int kWemmAudioDefaultSampleFpsDenominator = 5;  // sample_fps = 1/5 = 0.2
inline constexpr int kWemmAudioMaxSeconds = 360;

struct WemmAudioGroups {
  int chunks = 0;
  int audio_tokens = 0;
  int sample_count = 0;
  // Standalone audio prompt groups: token counts per <timestamp> run (sum is
  // audio_tokens, padding included in the last group) and their timestamps.
  std::vector<int> group_tokens;
  std::vector<double> timestamps;
};

// Official standalone audio grouping for one 16 kHz mono source. Mirrors
// Qwen3VLOmniProcessor._build_audio_segment_groups with configured
// second_per_window/tokens_per_chunk, sample_fps=0.2 and actual duration.
bool wemm_build_audio_groups(int sample_count, int chunks, double second_per_window,
                             int tokens_per_chunk, WemmAudioGroups *out, std::string *error);
bool wemm_build_audio_groups(int sample_count, int chunks, WemmAudioGroups *out, std::string *error);

struct WemmAudioFeatures {
  int chunks = 0;
  int audio_tokens = 0;
  int sample_count = 0;
  int mel_bins = kWemmAudioMelBins;
  double second_per_window = kWemmAudioSecondsPerToken;
  double duration_seconds = 0.0;
  // Official WhisperFeatureExtractor input_features: [chunks, mel_bins, 3000]
  // row-major FP32, each 30 s chunk zero-padded to 480000 samples.
  std::vector<float> input_features;
};

// Native Whisper log-mel feature extraction (16 kHz mono, n_fft=400, hop=160,
// periodic Hann, reflect center padding, num_mel_bins Slaney mel filters, log10
// with max-8 floor and (x+4)/4 scaling) matching the official Torch feature path.
bool prepare_wemm_audio_features(const DecodedAudio &audio, int num_mel_bins,
                                 double second_per_window, WemmAudioFeatures *out,
                                 std::string *error);
bool prepare_wemm_audio_features(const DecodedAudio &audio, WemmAudioFeatures *out, std::string *error);

// Reads only the safetensors header and reports whether all required audio
// tower/Q-Former/projector tensors are present.
bool wemm_audio_weights_present(const std::string &model_dir, std::string *detail = nullptr);

// Native audio prompt template. The unified HTTP layer canonicalizes a flat
// sample into a prompt containing one <|audio|> placeholder. WeMM maps it to
// <|audio_start|> + timestamp/group audio_pad runs + <|audio_end|>, with text
// around it stripped like the official conversation content builder.
bool wemm_split_canonical_audio_prompt(const std::string &canonical_text, std::string *before,
                                       std::string *after, std::string *error);
std::string wemm_audio_prompt_block(const WemmAudioGroups &groups);
std::string wemm_render_audio_prompt(const std::string &before, const std::string &after,
                                     const WemmAudioGroups &groups);

// Official get_rope_index_qwen3_5 for an audio-only template: audio markers do
// not trigger spatial MRoPE, so positions are sequential 0..L-1 on all axes.
// Validates the exact audio block structure and expected audio_pad count.
bool wemm_build_audio_position_ids(const std::vector<int> &input_ids, int expected_audio_tokens,
                                   std::vector<int> *pos_t, std::vector<int> *pos_h,
                                   std::vector<int> *pos_w, std::string *error);

struct WemmAudioStats {
  int chunks = 0;
  int whisper_layers = 0;
  int qformer_layers = 0;
  int mel_frames = 0;
  int windows = 0;
  int tokens = 0;
  double preprocess_ms = 0.0;
  double conv_ms = 0.0;
  double whisper_ms = 0.0;
  double qformer_ms = 0.0;
  double project_ms = 0.0;
  double forward_ms = 0.0;
  double total_ms = 0.0;
};

struct WemmAudioLoadInfo {
  bool available = false;
  std::string state = "unavailable";
  std::string detail;
  std::string profile = "cpu-fp32";
  std::string compute_units = "cpu";
  std::string weight_source = "read-only-bf16-safetensors-widened-to-cpu-fp32";
  // T44b: actual read-only media resource identity. Safetensors keeps the
  // legacy values; a WeMM audio GGUF reports format="gguf", architecture
  // "wemm_audio", its protocol and actual source dtype (e.g. f16-gguf).
  std::string format = "safetensors";
  std::string source_dtype = "bf16-safetensors";
  std::string resource_path;
  std::string architecture;
  std::string protocol;
  std::string config_sha256;
  std::string source_config_sha256;
  std::size_t resource_bytes = 0;
  int whisper_layers = kWemmAudioWhisperLayers;
  int qformer_layers = kWemmAudioQFormerLayers;
  int hidden = kWemmAudioWhisperHidden;
  int encoder_width = kWemmAudioWhisperHidden;
  int qformer_hidden = kWemmAudioQFormerHidden;
  int out_hidden = kWemmAudioOutputHidden;
  int mel_bins = kWemmAudioMelBins;
  double second_per_window = kWemmAudioSecondsPerToken;
  int tokens_per_chunk = kWemmAudioTokensPerChunk;
  std::size_t weight_tensors = 0;
  std::size_t weight_bytes_fp32 = 0;
  std::size_t peak_rss_bytes = 0;
  double load_ms = 0.0;
};

// Honest CPU FP32 audio tower: Whisper conv stem + 12 encoder layers,
// 2-layer BERT Q-Former (1 query per 10-frame window, cross-attention to the
// window) and audio_proj 768 -> 1024 execute on CPU in FP32 with Accelerate
// cblas_sgemm plus scalar FP32 math. No private ANE or GPU execution is
// claimed for this tower; the 24-layer text trunk remains on private ANE.
class WemmAudioTower {
 public:
  static std::shared_ptr<const WemmAudioTower> load(const std::string &model_dir,
                                                   std::string *error);
  // T44b: loads the same 244-tensor Whisper + Q-Former + audio_proj CPU FP32
  // tower from a read-only WeMM audio GGUF resource (general.architecture=
  // "wemm_audio", official audio.gguf layout). Missing/extra tensors, shape or
  // dtype mismatches, non-finite values, unsupported architecture/protocol and
  // corrupt metadata/truncation are rejected with diagnostics; no vision pack
  // is read or implied.
  static std::shared_ptr<const WemmAudioTower> load_gguf(const std::string &audio_gguf_path,
                                                         std::string *error);
  // T54d: validate config/resource identity without decoding any weights.
  // The returned metadata has available=true, state="unloaded" and the known
  // CPU FP32 inventory so lazy/idle tower states can be reported before load.
  static bool probe(const std::string &model_dir, WemmAudioLoadInfo *info, std::string *error);
  static bool probe_gguf(const std::string &audio_gguf_path, WemmAudioLoadInfo *info, std::string *error);
  ~WemmAudioTower();

  const WemmAudioLoadInfo &load_info() const;
  const WemmAudioGeometry &geometry() const;

  // Input features [chunks,mel_bins,3000] -> projected audio embeddings
  // [chunks*tokens_per_chunk,out_hidden] in official chunk/window order (ready
  // for masked scatter over <|audio_pad|> tokens).
  bool project(const WemmAudioFeatures &features, std::vector<float> *audio_embeds,
               WemmAudioStats *stats, std::string *error) const;

 private:
  WemmAudioTower();
  using AudioWeightReader = std::function<std::vector<float>(const std::string &, const std::vector<long long> &)>;
  static std::shared_ptr<WemmAudioTower> build_from_reader(const WemmAudioGeometry &geom,
                                                           const AudioWeightReader &reader,
                                                           std::string *error);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
