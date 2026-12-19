#pragma once

// Offline audio source decoding (local file or data:audio/...;base64 URI) and
// native EmbeddingGemma 2 log-mel preprocessing (16 kHz mono, 128 mel bins,
// 320-sample periodic Hann, 160 hop, 512-point RFFT, HTK mel, log floor 1e-3).
// No network access and no Python runtime dependency.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ghostane {

struct DecodedAudio {
  std::vector<float> samples;  // mono, 16 kHz, interleaved-free float32
  std::string source_kind;     // "path" or "data-uri"
};

struct GemmaAudioFeatures {
  int bucket_tokens = 0;
  int bucket_frames = 0;
  int real_frames = 0;
  int valid_tokens = 0;
  std::vector<float> input_features;   // [1,1,bucket_frames,128] (padded)
  std::vector<float> conv_mask0;       // [1,bucket_frames/2,1,1]
  std::vector<float> attention_bias;   // [1,1,blocks,12,24]
};

// Validates a local path or data:audio/...;base64 URI before decoding.
bool validate_audio_source_reference(const std::string &source, std::string *error);

// Decodes a local audio file (via AudioToolbox/ExtAudioFile) or a base64
// data:audio URI to mono 16 kHz float32. Remote URLs are rejected.
bool decode_audio_source(const std::string &source, DecodedAudio *out, std::string *error);

// T38 use_audio_in_video: decodes the audio track of a validated local video
// file or data:video/...;base64 URI to mono 16 kHz float32 using AudioToolbox.
// Validated stereo tracks (T54e) use explicit equal-power stereo->mono downmix
// followed by mono AudioToolbox resampling; mono and >2-channel tracks keep the
// direct ExtAudioFile converter path. A video without audio or an unsupported
// container fails with an explicit diagnostic; never performs network I/O.
bool decode_video_audio_source(const std::string &video_source, DecodedAudio *out, std::string *error);

// Computes official Gemma4AudioFeatureExtractor log-mel features and pads them
// to the requested static Core ML audio bucket.
bool compute_gemma_audio_features(const DecodedAudio &audio, int bucket_tokens, GemmaAudioFeatures *out,
                                  std::string *error);

// Exposed for unit tests: raw log-mel spectrogram [frames,128] (unpadded).
bool compute_gemma_mel_spectrogram(const std::vector<float> &samples, std::vector<float> *out, int *frames,
                                   std::string *error);

}  // namespace ghostane

