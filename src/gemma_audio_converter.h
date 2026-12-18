#pragma once

// Native EmbeddingGemma 2 audio tower safetensors -> Core ML ML Program
// converter (T36). Reads the official read-only checkpoint and emits
// EmbeddingGemma2Audio.mlpackage without Python, coremltools or subprocesses.

#include <cstdint>
#include <string>
#include <vector>

#include "gemma_safetensors_converter.h"

namespace ghostane {

inline constexpr int kGemmaAudioBucketTokens = 512;  // 20.48 s at 25 soft tokens/s
inline constexpr int kGemmaAudioBucketFrames = kGemmaAudioBucketTokens * 4;
inline constexpr const char *kGemmaAudioFunctionName = "audio_512";
inline constexpr const char *kGemmaAudioPackageName = "EmbeddingGemma2Audio.mlpackage";

struct GemmaAudioConversionReport {
  int bucket_tokens = kGemmaAudioBucketTokens;
  int bucket_frames = kGemmaAudioBucketFrames;
  int layers = 12;
  GemmaWeightStats weights;
  std::size_t operation_count = 0;
  std::size_t weight_blob_count = 0;
  std::uint64_t model_bytes = 0;
  std::uint64_t weight_bytes = 0;
  std::string model_sha256;
  std::string weight_sha256;
  std::string source_safetensors_sha256;
  std::string source_config_sha256;
  std::string report_path;
};

// True only when config.json describes EmbeddingGemma 2 with an audio tower
// and model.safetensors contains the official 300M-parameter audio tensors.
bool looks_like_gemma_audio_safetensors_directory(const std::string &model_dir);

// Builds one fixed-bucket audio tower ML Program package. output_dir is the
// parent directory to create/replace; the package is written below it.
bool generate_gemma_audio_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                         int bucket_tokens, GemmaAudioConversionReport *report,
                                         std::string *error);

}  // namespace ghostane
