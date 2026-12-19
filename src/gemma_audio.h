#pragma once

// Lazy Core ML audio tower runtime for EmbeddingGemma 2 (T36). The audio
// package is auto-discovered in the model directory, explicitly supplied via
// --mmproj, or natively converted from raw official safetensors on first use.
// Compilation is cached; prediction runs via Core ML CPUAndNeuralEngine.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "audio_decode.h"

namespace ghostane {

class MetricsRegistry;

struct GemmaAudioOptions {
  std::string model_dir;
  std::string cache_dir;
  std::string mmproj;      // explicit audio-capable -mm/--mmproj path (optional)
  bool raw_safetensors = false;
  // T54c2: model_dir is a read-only MLX quantized multi-tower directory with
  // audio weights in model.safetensors; fingerprint covers the whole source.
  bool mlx_source = false;
  std::string mlx_source_fingerprint;
  // T39a lifecycle metrics observer (nullptr in standalone unit use).
  MetricsRegistry *metrics = nullptr;
};

struct GemmaAudioResources {
  bool available = false;
  bool needs_conversion = false;
  std::string package_path;
  std::string source;   // explicit | auto | raw-safetensors | mlx-native | unavailable
  std::string detail;
  // T54c2 resolved per-tower quantization provenance (mlx-native only).
  std::string source_dtype;
  std::size_t quantized_modules = 0;
  std::size_t high_precision_modules = 0;
};

struct GemmaAudioInfo {
  bool loaded = false;
  std::string package_path;
  std::string cache_key;
  std::string cache_artifact_path;
  std::string cache_decision;     // hit | miss
  std::string cache_action;       // load | compile
  std::string cache_reason;
  std::string cache_manifest_path;
  double cache_validate_ms = 0.0;
  std::string conversion_report_path;
  std::string conversion_decision;  // generated | cache-hit | not-applicable
  std::string conversion_key;       // content-addressed generated-package key
  double conversion_validate_ms = 0.0;
  double conversion_ms = 0.0;
  double cache_load_ms = 0.0;
  double cache_compile_ms = 0.0;
  double cache_total_ms = 0.0;
  int cache_compile_calls = 0;
  std::string compute_plan_summary;
  std::size_t compute_plan_ops = 0;
  std::size_t compute_plan_neural_engine_ops = 0;
  double compute_plan_neural_engine_weight = 0.0;
  std::size_t compute_plan_unassigned_ops = 0;
  double compute_plan_unassigned_weight = 0.0;
  int bucket_tokens = 512;
  int last_valid_tokens = 0;
  double last_encode_ms = 0.0;
};

bool resolve_gemma_audio_resources(const GemmaAudioOptions &options, GemmaAudioResources *out, std::string *error);

class GemmaAudioTower final {
 public:
  static std::unique_ptr<GemmaAudioTower> create(const GemmaAudioOptions &options,
                                                const GemmaAudioResources &resources, std::string *error);
  ~GemmaAudioTower();

  bool loaded() const;
  const GemmaAudioInfo &info() const;

  // T39a: prepare/load the audio tower now (before readiness when
  // --preload-all is explicit). Idempotent once loaded.
  bool preload(std::string *error);
  // T39b: release the audio Core ML handle while idle. Safe when already
  // unloaded; the next encode reloads from the validated compiled cache
  // without recompiling.
  bool unload(std::string *error);
  bool encode_audio(const GemmaAudioFeatures &features, std::vector<float> *out_tokens, int *out_soft_tokens,
                    std::string *error);

 private:
  GemmaAudioTower();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
