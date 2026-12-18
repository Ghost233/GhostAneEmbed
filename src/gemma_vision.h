#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "image_decode.h"

namespace ghostane {

class MetricsRegistry;

// EmbeddingGemma 2 vision front end constants (official Gemma4ImageProcessor,
// default max_soft_tokens=280).
inline constexpr int kGemmaVisionPatchSize = 16;
inline constexpr int kGemmaVisionPoolingKernelSize = 3;
inline constexpr int kGemmaVisionMaxSoftTokens = 280;
inline constexpr int kGemmaVisionMaxPatches = 2520;
inline constexpr int kGemmaVisionSideMultiple = 48;
inline constexpr int kGemmaVisionPositionRows = 1024;
inline constexpr int kGemmaVisionPositionHidden = 768;
inline constexpr std::uint64_t kGemmaVisionPositionTableBytes =
    2ull * kGemmaVisionPositionRows * kGemmaVisionPositionHidden * 2ull;
inline constexpr const char *kGemmaVisionFunctionName = "vision_280";

struct GemmaVisionOptions {
  std::string model_dir;
  std::string mmproj;      // explicit -mm/--mmproj package or containing directory
  std::string cache_dir;
  std::string requested_quant = "original";
  // T39a lifecycle metrics observer (nullptr in standalone unit use).
  MetricsRegistry *metrics = nullptr;
};

struct GemmaVisionResources {
  bool available = false;
  std::string package_path;          // .../EmbeddingGemma2Vision.mlpackage
  std::string position_embeddings_path;  // .../position_embeddings.f16
  std::string source;                // "explicit" | "auto" | "unavailable"
  std::string detail;
};

// Resolves vision resources. Explicit --mmproj must name a valid package (and
// the position table must be available) or an error is returned. Auto
// discovery simply reports available=false when resources are absent or
// incomplete, allowing text-only startup.
bool resolve_gemma_vision_resources(const GemmaVisionOptions &options,
                                    GemmaVisionResources *out, std::string *error);

// HF get_aspect_ratio_preserving_size with patch=16, pooling=3, max soft
// tokens=280 (max_patches=2520): target dimensions are multiples of 48 px
// and the largest whose patch count fits 9*280 patches.
bool gemma_vision_target_size(int width, int height, int *target_width, int *target_height,
                              std::string *error);

struct GemmaVisionPreparedInputs {
  int resized_width = 0;
  int resized_height = 0;
  int patch_cols = 0;
  int patch_rows = 0;
  int valid_patches = 0;
  int soft_tokens = 0;
  // Layouts match the vision_280 Core ML inputs.
  std::vector<float> patches;              // max_patches * 768 (row-major [py][px][16 rows][16 cols][RGB])
  std::vector<float> positions;            // max_patches * 2 (x=patch column, y=patch row, -1 padding)
  std::vector<float> position_embeddings;  // max_patches * 768 (0 when position table absent or padding)
  std::vector<float> valid;                // max_patches (1 valid / 0 padding)
  std::vector<float> pool;                 // 280 * max_patches (1/9 at token_row, patch)
};

// Pure preprocessing: aspect-preserving bicubic resize (Pillow-style a=-0.5
// antialias, uint8 intermediate), /255, 16x16 patchify, positions, validity and
// pooled token matrix. When position_table_f16 is non-null it must contain
// 2*1024*768 IEEE fp16 values; position_embeddings = table[0][x] + table[1][y].
bool prepare_gemma_vision_inputs(const DecodedImage &image,
                                 const std::vector<std::uint16_t> *position_table_f16,
                                 GemmaVisionPreparedInputs *out, std::string *error);

struct GemmaVisionInfo {
  bool loaded = false;
  std::string package_path;
  std::string position_embeddings_path;
  std::string function_name = kGemmaVisionFunctionName;
  std::string profile = "fp16";
  std::string compute_units = "cpuAndNeuralEngine";
  std::string cache_key;
  std::string cache_manifest_path;
  std::string cache_source_fingerprint;
  std::string cache_decision;
  std::string cache_action;
  std::string cache_reason;
  double cache_validate_ms = 0.0;
  double cache_compile_ms = 0.0;
  double cache_load_ms = 0.0;
  double cache_total_ms = 0.0;
  int cache_compile_calls = 0;
  std::string compute_plan_summary;
  std::size_t compute_plan_ops = 0;
  std::size_t compute_plan_neural_engine_ops = 0;
  std::size_t compute_plan_unassigned_ops = 0;
  int loaded_images = 0;
  double last_preprocess_ms = 0.0;
  double last_vision_ms = 0.0;
};

// Lazy EmbeddingGemma 2 vision tower. Construction and startup only resolve
// paths and validate file presence; the package is compiled (via the shared
// content-addressed Core ML cache), loaded and inspected on the first
// encode_image call. Thread-safe for the single HTTP server thread.
class GemmaVisionTower {
 public:
  static std::unique_ptr<GemmaVisionTower> create(const GemmaVisionOptions &options,
                                                  const GemmaVisionResources &resources,
                                                  std::string *error);
  ~GemmaVisionTower();

  bool loaded() const;
  const GemmaVisionInfo &info() const;

  // T39a: compile/load/inspect the vision tower now (before readiness when
  // --preload-all is explicit). Idempotent once loaded; failures leave the
  // tower unloaded and report the ready-state error without inventing state.
  bool preload(std::string *error);

  // Encodes one decoded image into soft tokens: out_tokens has soft_tokens*512
  // float values, out_soft_tokens is the number of real image tokens. The
  // failure modes are explicit diagnostics; no fabricated vectors are returned.
  bool encode_image(const DecodedImage &image, std::vector<float> *out_tokens,
                    int *out_soft_tokens, std::string *error);

 private:
  GemmaVisionTower();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
