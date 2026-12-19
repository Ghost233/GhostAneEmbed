#pragma once

// Native EmbeddingGemma 2 audio tower safetensors -> Core ML ML Program
// converter (T36). Reads the official read-only checkpoint and emits
// EmbeddingGemma2Audio.mlpackage without Python, coremltools or subprocesses.

#include <cstdint>
#include <string>
#include <vector>

#include "gemma_safetensors_converter.h"

namespace ghostane {

struct GemmaMlxQuantizationPlan;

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
  std::string source_mode = "safetensors-directory";
  std::string source_dtype;
  std::size_t quantized_modules = 0;
  std::size_t high_precision_modules = 0;
  std::string report_path;
};

// Canonical tensor inventory (name + exact shape) used by the native audio
// graph: 752 tensors = 248 weights, 480 clipped-linear scalars, 12 layer
// per_dim_scale vectors and 12 relative_k_proj matrices. Shared by conversion
// validation and unit tests so a pure-text checkpoint can never claim audio.
struct GemmaAudioTensorSpec {
  std::string name;
  std::vector<std::int64_t> shape;
};
std::vector<GemmaAudioTensorSpec> gemma_audio_required_tensor_specs();

enum class GemmaAudioWeightInspection {
  kPresent,     // config audio_config + complete canonical audio inventory
  kAbsent,      // config declares no audio tower or model has zero audio tensors
  kIncomplete,  // audio tower declared/partially present but missing/malformed tensor
};

struct GemmaAudioWeightReport {
  std::size_t required_tensors = 0;
  std::size_t observed_audio_tensors = 0;
  std::vector<std::string> problems;  // bounded sample of missing/malformed tensors
  std::string first_problem;
};

// Read-only header/config inspection. Never reads tensor payloads and never
// writes to model_dir. error is set for unreadable/corrupt inputs; a pure
// text directory without audio weights is a clean kAbsent (not an error).
GemmaAudioWeightInspection inspect_gemma_audio_safetensors_weights(const std::string &model_dir,
                                                                   GemmaAudioWeightReport *report,
                                                                   std::string *error);

// True only when config.json describes EmbeddingGemma 2 with an audio tower
// and model.safetensors contains the complete official audio tensor inventory.
bool looks_like_gemma_audio_safetensors_directory(const std::string &model_dir);

// T54c2: read-only validation of audio tower tensors stored in an MLX
// multi-tower model.safetensors. Accepts planned quantized linear weights
// and high-precision BF16/F32/F16 tensors; rejects missing/mismatched or
// malformed audio weights.
bool validate_gemma_audio_mlx_source(const std::string &model_dir, const GemmaMlxQuantizationPlan &plan,
                                     std::string *error);

// T54c2: natively converts audio tower weights stored in an MLX multi-tower
// model.safetensors (planned quantized linear weights or high-precision
// tensors) into the same FP16 audio_512 ML Program package and report.
bool generate_gemma_audio_mlx_coreml_package(const std::string &model_dir, const GemmaMlxQuantizationPlan &plan,
                                             const std::string &output_dir, int bucket_tokens,
                                             GemmaAudioConversionReport *report, std::string *error);

// T45b MIL graph construction seam: conversion is independent from the raw
// tensor decoder. The real converter uses the SafetensorsFile weight source;
// unit tests inject a synthetic provider to verify graph structure/operation
// count without materializing 293M weights.
struct GemmaAudioWeightTensor {
  std::vector<std::uint16_t> bits;  // little-endian FP16 payload when !placeholder
  bool placeholder = false;         // synthetic graph tests: emit a shape-only op
};

class GemmaAudioWeightProvider {
 public:
  virtual ~GemmaAudioWeightProvider() = default;
  virtual bool tensor(const std::string &name, const std::vector<std::int64_t> &shape,
                      GemmaAudioWeightTensor *out, GemmaWeightStats *stats, std::string *error) const = 0;
  virtual bool scalar(const std::string &name, float *out, std::string *error) const = 0;
  virtual bool floats(const std::string &name, std::vector<float> *out, std::string *error) const = 0;
};

struct GemmaAudioProgramBuild {
  int bucket_tokens = 0;
  int bucket_frames = 0;
  std::size_t operation_count = 0;
  std::size_t weight_blob_count = 0;
  std::string model_bytes;
  std::string weight_bytes;
  GemmaWeightStats weights;
};

// Builds the complete audio_512 ML Program in memory for the given recorded
// weight provider. No files are written and no source payload is modified.
bool build_gemma_audio_mlprogram(const GemmaAudioWeightProvider &weights, int bucket_tokens,
                                 GemmaAudioProgramBuild *out, std::string *error);

// Builds one fixed-bucket audio tower ML Program package. output_dir is the
// parent directory to create/replace; the package is written below it.
bool generate_gemma_audio_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                         int bucket_tokens, GemmaAudioConversionReport *report,
                                         std::string *error);

}  // namespace ghostane
