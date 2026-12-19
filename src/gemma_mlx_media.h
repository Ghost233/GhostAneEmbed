#pragma once

// T54c2: MLX multi-tower media import for EmbeddingGemma 2. Pure C++ glue
// (no Core ML / Objective-C) that inspects read-only MLX directories for
// vision/audio tower weights and their config.quantization group rules,
// validates them through the shared MLX weight decoder, and later drives the
// native vision/audio Core ML package generators.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "coreml_cache.h"
#include "gemma_audio.h"
#include "gemma_audio_converter.h"
#include "gemma_vision.h"
#include "gemma_vision_converter.h"

namespace ghostane {

struct GemmaMlxMediaTowerStatus {
  bool present = false;  // any canonical namespace tensor exists in model.safetensors
  bool valid = false;    // complete canonical inventory and consistent layout
  std::size_t observed_tensors = 0;
  std::string source_dtype;  // resolved tower dtype, empty when absent
  std::size_t quantized_modules = 0;
  std::size_t high_precision_modules = 0;
  std::string detail;         // human-readable availability summary
  std::string first_problem;  // first missing/mismatched tensor diagnostic when invalid
};

struct GemmaMlxMediaInspection {
  GemmaMlxMediaTowerStatus vision;
  GemmaMlxMediaTowerStatus audio;
};

// Read-only config + safetensors header inspection of an MLX quantized
// EmbeddingGemma 2 directory. Returns false when the config/model cannot be
// read or config.quantization explicitly names a media module for a tower
// whose tensors are entirely absent. A tower with some namespace tensors but
// an incomplete/mismatched inventory is reported present && !valid with
// first_problem naming the tensor; callers must reject it rather than claim
// the modality. Both towers absent is a clean text-only result (returns true).
bool inspect_gemma_mlx_media(const std::string &model_dir, GemmaMlxMediaInspection *out, std::string *error);

// T54c2: native conversion entry points called by the lazy vision/audio tower
// caches when resources.source == "mlx-native". Both re-read the read-only MLX
// directory, resolve tower rules from actual stored tensors, convert through
// the shared MLX decoders into a staging directory owned by the caller, and
// never modify the source.
bool generate_gemma_mlx_vision_package(const std::string &model_dir, const std::string &output_dir,
                                       const std::string &raw_source_fingerprint,
                                       GemmaVisionConversionReport *report, std::string *error);
bool generate_gemma_mlx_audio_package(const std::string &model_dir, const std::string &output_dir,
                                      int bucket_tokens, GemmaAudioConversionReport *report, std::string *error);

// T54c2: appends canonical (label, SHA-256) weight-source components for every
// available MLX media tower. Native MLX towers bind the read-only source
// config/model digests; companion packages bind every package file and the
// vision position table. Changing either tower alone changes the aggregate
// IndexSignature weight_source_sha256; labels never contain absolute paths.
bool gemma_mlx_media_weight_sources(const GemmaVisionResources &vision, const GemmaAudioResources &audio,
                                    const CoreMlSourceFingerprint &mlx_source,
                                    std::vector<std::pair<std::string, std::string>> *components,
                                    std::string *error);

}  // namespace ghostane
