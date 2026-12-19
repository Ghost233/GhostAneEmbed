#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "image_decode.h"
#include "video_decode.h"

namespace ghostane {

class MetricsRegistry;

// EmbeddingGemma 2 vision front end constants (official Gemma4ImageProcessor,
// default max_soft_tokens=280 for images; EmbeddingGemma2VideoProcessor uses
// max_soft_tokens=140 per video frame).
inline constexpr int kGemmaVisionPatchSize = 16;
inline constexpr int kGemmaVisionPoolingKernelSize = 3;
inline constexpr int kGemmaVisionMaxSoftTokens = 280;
inline constexpr int kGemmaVisionMaxPatches = 2520;
inline constexpr int kGemmaVisionVideoMaxSoftTokens = kGemmaVideoMaxSoftTokens;
inline constexpr int kGemmaVisionVideoMaxPatches = kGemmaVideoMaxSoftTokens * 9;
inline constexpr int kGemmaVisionSideMultiple = 48;
inline constexpr int kGemmaVisionPositionRows = 1024;
inline constexpr int kGemmaVisionPositionHidden = 768;
inline constexpr std::uint64_t kGemmaVisionPositionTableBytes =
    2ull * kGemmaVisionPositionRows * kGemmaVisionPositionHidden * 2ull;
inline constexpr const char *kGemmaVisionFunctionName = "vision_280";
inline constexpr const char *kGemmaVisionVideoFunctionName = kGemmaVideoVisionFunctionName;

struct GemmaVisionOptions {
  std::string model_dir;
  std::string mmproj;      // explicit -mm/--mmproj package or containing directory
  std::string cache_dir;
  std::string requested_quant = "original";
  // T45a: the model directory itself is an official read-only safetensors
  // source with convertible vision weights. raw_source_fingerprint is the
  // current content fingerprint (computed by the engine over the source dir);
  // when empty the tower computes compute_gemma_raw_source_fingerprint.
  bool raw_safetensors = false;
  std::string raw_source_fingerprint;
  // T54c2: model_dir is a read-only MLX quantized multi-tower directory with
  // vision/audio weights in model.safetensors. mlx_source_fingerprint is the
  // primary MLX directory fingerprint (also covers config/quantization).
  bool mlx_source = false;
  std::string mlx_source_fingerprint;
  // T39a lifecycle metrics observer (nullptr in standalone unit use).
  MetricsRegistry *metrics = nullptr;
};

struct GemmaVisionResources {
  bool available = false;
  bool needs_conversion = false;
  std::string package_path;          // .../EmbeddingGemma2Vision.mlpackage
  std::string position_embeddings_path;  // .../position_embeddings.f16
  std::string source;                // "explicit" | "auto" | "raw-safetensors" | "mlx-native" | "unavailable"
  std::string detail;
  // T54c2 resolved per-tower quantization provenance (mlx-native only).
  std::string source_dtype;
  std::size_t quantized_modules = 0;
  std::size_t high_precision_modules = 0;
};

// Resolves vision resources. Explicit --mmproj must name a valid package (and
// the position table must be available) or an error is returned. Auto
// discovery simply reports available=false when resources are absent or
// incomplete, allowing text-only startup.
bool resolve_gemma_vision_resources(const GemmaVisionOptions &options,
                                    GemmaVisionResources *out, std::string *error);

// HF get_aspect_ratio_preserving_size with patch=16, pooling=3 and the given
// soft-token budget (max_patches = budget * 9): target dimensions are
// multiples of 48 px and the largest whose patch count fits the budget.
// Supported budgets are 280 (images) and 140 (video frames).
bool gemma_vision_target_size_for_budget(int width, int height, int max_soft_tokens,
                                         int *target_width, int *target_height, std::string *error);
// Compatibility wrapper for the default image budget 280.
bool gemma_vision_target_size(int width, int height, int *target_width, int *target_height,
                              std::string *error);

struct GemmaVisionPreparedInputs {
  int resized_width = 0;
  int resized_height = 0;
  int patch_cols = 0;
  int patch_rows = 0;
  int valid_patches = 0;
  int soft_tokens = 0;
  // Layouts match the vision_280 (image) or vision_140 (video frame) Core ML inputs.
  std::vector<float> patches;              // max_patches * 768 (row-major [py][px][16 rows][16 cols][RGB])
  std::vector<float> positions;            // max_patches * 2 (x=patch column, y=patch row, -1 padding)
  std::vector<float> position_embeddings;  // max_patches * 768 (0 when position table absent or padding)
  std::vector<float> valid;                // max_patches (1 valid / 0 padding)
  std::vector<float> pool;                 // budget * max_patches (1/9 at token_row, patch)
};

// Pure preprocessing for the given soft-token budget: aspect-preserving
// bicubic resize (Pillow-style a=-0.5 antialias, uint8 intermediate), /255,
// 16x16 patchify, positions, validity and pooled token matrix. When
// position_table_f16 is non-null it must contain 2*1024*768 IEEE fp16 values;
// position_embeddings = table[0][x] + table[1][y].
bool prepare_gemma_vision_inputs_for_budget(const DecodedImage &image,
                                            const std::vector<std::uint16_t> *position_table_f16,
                                            int max_soft_tokens, GemmaVisionPreparedInputs *out,
                                            std::string *error);
// Compatibility wrapper for the default image budget 280.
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
  // T45a raw safetensors auto-conversion diagnostics (not-applicable for
  // prebuilt/explicit packages). conversion_calls counts package generation
  // in this process (0 on cache hit); each budget's compile calls stay in
  // cache_compile_calls.
  std::string conversion_decision = "not-applicable";  // generated | cache-hit | not-applicable
  int conversion_calls = 0;
  double conversion_ms = 0.0;
  std::string conversion_report_path;
  std::string raw_source_fingerprint;
  std::string compute_plan_summary;
  std::size_t compute_plan_ops = 0;
  std::size_t compute_plan_neural_engine_ops = 0;
  std::size_t compute_plan_unassigned_ops = 0;
  int loaded_images = 0;
  double last_preprocess_ms = 0.0;
  double last_vision_ms = 0.0;
};

// Lazy EmbeddingGemma 2 vision tower. Construction and startup only resolve
// paths and validate file presence; each budget's function (vision_280 for
// images, vision_140 for video frames) is compiled (via the shared
// content-addressed Core ML cache), loaded and inspected on first use.
// Thread-safe for the single HTTP server thread.
class GemmaVisionTower {
 public:
  static std::unique_ptr<GemmaVisionTower> create(const GemmaVisionOptions &options,
                                                  const GemmaVisionResources &resources,
                                                  std::string *error);
  ~GemmaVisionTower();

  bool loaded() const;
  bool video_loaded() const;
  const GemmaVisionInfo &info() const;
  const GemmaVisionInfo &video_info() const;

  // T39a: compile/load/inspect the vision tower now (before readiness when
  // --preload-all is explicit). Idempotent once loaded; failures leave the
  // tower unloaded and report the ready-state error without inventing state.
  bool preload(std::string *error);
  // T39b: release both loaded vision Core ML handles (vision_280 images and
  // vision_140 video frames) and the cached position table while idle. Safe
  // when already unloaded; the next encode reloads from the validated compiled
  // cache without recompiling.
  bool unload(std::string *error);

  // Encodes one decoded image into soft tokens: out_tokens has soft_tokens*512
  // float values, out_soft_tokens is the number of real image tokens. The
  // failure modes are explicit diagnostics; no fabricated vectors are returned.
  bool encode_image(const DecodedImage &image, std::vector<float> *out_tokens,
                    int *out_soft_tokens, std::string *error);
  // Encodes one sampled video frame with the official 140 soft-token budget
  // via the vision_140 function. Same output layout as encode_image.
  bool encode_video_frame(const DecodedImage &image, std::vector<float> *out_tokens,
                          int *out_soft_tokens, std::string *error);

 private:
  GemmaVisionTower();
  bool encode_with_budget(const DecodedImage &image, int max_soft_tokens, std::vector<float> *out_tokens,
                          int *out_soft_tokens, std::string *error);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ghostane
