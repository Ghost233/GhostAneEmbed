#pragma once

// Native EmbeddingGemma 2 vision tower safetensors -> Core ML ML Program
// converter (T45a). Reads the official read-only checkpoint and emits one
// multi-function FP16 ML Program package (vision_140 for video frames and
// vision_280 for images), the first-1024-row position table as FP16 and a
// conversion report. No Python, coremltools or subprocess is used.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gemma_safetensors_converter.h"

namespace ghostane {

struct GemmaMlxQuantizationPlan;

inline constexpr int kGemmaVisionConvHidden = 768;
inline constexpr int kGemmaVisionConvLayers = 16;
inline constexpr int kGemmaVisionConvHeads = 12;
inline constexpr int kGemmaVisionConvHeadDim = 64;
inline constexpr int kGemmaVisionConvIntermediate = 3072;
inline constexpr int kGemmaVisionConvTextHidden = 512;
inline constexpr int kGemmaVisionConvPatchSize = 16;
inline constexpr int kGemmaVisionConvPooling = 3;
inline constexpr int kGemmaVisionConvPosRows = 10240;
inline constexpr int kGemmaVisionConvTableRows = 1024;
inline constexpr int kGemmaVisionConvBudgetVideo = 140;
inline constexpr int kGemmaVisionConvBudgetImage = 280;
inline constexpr const char *kGemmaVisionConvPackageName = "EmbeddingGemma2Vision.mlpackage";
inline constexpr const char *kGemmaVisionConvPositionName = "position_embeddings.f16";
inline constexpr const char *kGemmaVisionConvReportFormat = "ghostane-embed-gemma-vision-conversion-report/1";
inline constexpr std::uint64_t kGemmaVisionConvPositionBytes =
    2ull * kGemmaVisionConvTableRows * kGemmaVisionConvHidden * 2ull;

// Tensor seam used by the graph builder. The real adapter wraps the read-only
// SafetensorsFile; unit tests supply deterministic synthetic values without
// needing the multi-hundred-megabyte official checkpoint.
class GemmaVisionTensorSource {
 public:
  virtual ~GemmaVisionTensorSource() = default;
  // Reads one required BF16/F32 tensor, validates dtype/shape/finiteness and
  // returns little-endian FP16 bits plus accumulated weight statistics.
  virtual bool read_fp16(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                         std::vector<std::uint16_t> *bits, GemmaWeightStats *stats,
                         std::string *error) const = 0;
  // Reads the first 1024 rows of each axis of the [2,10240,768] position table
  // as concatenated FP16 bits (axis 0 first, then axis 1).
  virtual bool read_position_table_fp16(const std::vector<std::int64_t> &expected_shape,
                                        std::vector<std::uint16_t> *bits, std::string *error) const = 0;
};

struct GemmaVisionConversionReport {
  std::vector<int> budgets;
  std::vector<std::string> function_names;
  std::vector<std::size_t> function_operations;
  int layers = kGemmaVisionConvLayers;
  int hidden_size = kGemmaVisionConvHidden;
  int heads = kGemmaVisionConvHeads;
  int head_dim = kGemmaVisionConvHeadDim;
  int intermediate_size = kGemmaVisionConvIntermediate;
  int text_hidden_size = kGemmaVisionConvTextHidden;
  GemmaWeightStats weights;
  std::uint64_t position_table_bytes = 0;
  std::string position_table_sha256;
  std::size_t operation_count = 0;
  std::size_t weight_blob_count = 0;
  std::uint64_t model_bytes = 0;
  std::uint64_t weight_bytes = 0;
  std::string model_sha256;
  std::string weight_sha256;
  std::string source_safetensors_sha256;
  std::string source_config_sha256;
  std::string raw_source_fingerprint;
  std::string source_mode = "safetensors-directory";
  std::string source_dtype;
  std::size_t quantized_modules = 0;
  std::size_t high_precision_modules = 0;
  std::string report_path;
};

// T54c2: canonical vision tensor inventory (name + exact shape) shared by raw
// validation/conversion and MLX multi-tower validation/conversion. Excludes
// the position embedding table (see kPositionTensor in the converter).
struct GemmaVisionTensorSpec {
  std::string name;
  std::vector<std::int64_t> shape;
};
std::vector<GemmaVisionTensorSpec> gemma_vision_required_tensor_specs();

// T54c2: read-only validation of vision tower tensors stored in an MLX
// multi-tower model.safetensors. Accepts planned quantized linear weights
// (U32 weight + scales/biases or MXFP/NVFP4 layouts) and high-precision
// BF16/F32/F16 tensors; rejects missing/mismatched tensors or layouts.
bool validate_gemma_vision_mlx_source(const std::string &model_dir, const GemmaMlxQuantizationPlan &plan,
                                      std::string *error);

// T54c2: natively converts vision tower weights stored in an MLX multi-tower
// model.safetensors (planned quantized linear weights or high-precision
// tensors) into the same FP16 multi-function vision package, position table
// and conversion report. The source directory is read-only.
bool generate_gemma_vision_mlx_coreml_package(const std::string &model_dir, const GemmaMlxQuantizationPlan &plan,
                                              const std::string &output_dir,
                                              const std::string &raw_source_fingerprint,
                                              GemmaVisionConversionReport *report_out, std::string *error);

// True only when config.json describes official EmbeddingGemma 2 vision
// (hidden 768, 16 layers, 12 heads, head_dim 64, axial rope theta 100,
// standardize=false) and model.safetensors contains the complete official
// vision_tower/patch_embedder/embed_vision tensor inventory.
bool looks_like_gemma_vision_safetensors_directory(const std::string &model_dir);

// Full read-only validation of the source config and all expected vision
// tensors (names, shapes, BF16/F32 dtype); never writes to model_dir.
bool validate_gemma_vision_safetensors_source(const std::string &model_dir, std::string *error);

// Builds the multi-function FP16 MIL model bytes, weight blob bytes and the
// FP16 position table from an abstract tensor source. Deterministic for the
// same source values. No files are written.
bool build_gemma_vision_model_from_source(const GemmaVisionTensorSource &source, std::string *model_bytes,
                                          std::string *weight_bytes,
                                          std::vector<std::uint8_t> *position_table_bytes,
                                          GemmaVisionConversionReport *report_out, std::string *error);

// Generates the complete package and generated assets below output_dir:
//   EmbeddingGemma2Vision.mlpackage/{Manifest.json,Data/com.apple.CoreML/{model.mlmodel,weights/weight.bin}}
//   position_embeddings.f16, conversion_report.json
// The official source directory is opened read-only and never modified.
// raw_source_fingerprint identifies the content-addressed cache entry that
// owns output_dir; when empty it is computed over all regular source files.
bool generate_gemma_vision_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                          const std::string &raw_source_fingerprint,
                                          GemmaVisionConversionReport *report_out, std::string *error);

}  // namespace ghostane
