#pragma once

// Native EmbeddingGemma 2 safetensors -> Core ML ML Program converter (T14).
// Reads the official read-only safetensors checkpoint and emits an embed_64
// ML Program package plus external embeddings.bf16, tokenizer.json and a
// conversion report without invoking Python, coremltools or any subprocess.

#include <cstdint>
#include <string>
#include <vector>

#include "coreml_cache.h"
#include "wemm_weights.h"

namespace ghostane {

struct GemmaWeightStats {
  std::uint64_t weight_tensors = 0;
  std::uint64_t weight_elements = 0;
  std::uint64_t bf16_tensors = 0;
  std::uint64_t f16_tensors = 0;
  std::uint64_t f32_tensors = 0;
  std::uint64_t q8_0_tensors = 0;
  std::uint64_t q2_k_tensors = 0;
  std::uint64_t q3_k_tensors = 0;
  std::uint64_t q4_k_tensors = 0;
  std::uint64_t q5_k_tensors = 0;
  std::uint64_t q6_k_tensors = 0;
  std::uint64_t overflow_count = 0;   // finite source values rounded to +/-inf in FP16
  std::uint64_t nonfinite_count = 0;  // NaN or infinity in the source tensor
  double max_abs = 0.0;               // maximum finite magnitude before FP16 conversion
  std::string first_problem_tensor;
};

struct GemmaPackageReport {
  GemmaWeightStats weights;
  std::uint64_t embedding_table_elements = 0;
  std::uint64_t embedding_table_bytes = 0;
  std::uint64_t embedding_table_nonfinite = 0;
  std::uint64_t embedding_table_overflow = 0;
  double embedding_table_max_abs = 0.0;
  std::string embedding_table_source_dtype;
  std::string embedding_table_sha256;
  std::size_t operation_count = 0;
  std::size_t weight_blob_count = 0;
  std::uint64_t model_bytes = 0;
  std::uint64_t weight_bytes = 0;
  std::string model_sha256;
  std::string weight_sha256;
  std::string report_path;
};

// Read-only tensor view shared by the safetensors (T14), GGUF (T15/T16a/T16b)
// and MLX affine (T17) converters. Names and shapes use the canonical Hugging
// Face EmbeddingGemma 2 layout; each source adapter performs its own
// mapping/validation/dequantization and returns raw little-endian tensor bytes
// in canonical row-major order. dtype "Q8_0" carries packed GGUF Q8_0 blocks
// (34 bytes per 32 elements); dtype "Q2_K", "Q3_K", "Q4_K", "Q5_K" or "Q6_K"
// carries packed GGML K-quant super-blocks (256 elements per block,
// 84/110/144/176/210 bytes). The shared conversion path dequantizes them
// natively to FP32 before FP16/BF16 encoding.
struct GemmaTensorDescriptor {
  std::string dtype;  // "F32", "F16", "BF16", "Q8_0" or "Q2_K".."Q6_K"
  std::vector<std::int64_t> shape;
};

class GemmaWeightSource {
 public:
  virtual ~GemmaWeightSource() = default;
  virtual bool describe(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                        GemmaTensorDescriptor *out, std::string *error) const = 0;
  virtual bool read_raw(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                        std::vector<std::uint8_t> *bytes, GemmaTensorDescriptor *out,
                        std::string *error) const = 0;
};

struct GemmaPackageOptions {
  std::string source_kind = "safetensors-directory";
  std::string source_dtype = "bf16-safetensors";
  std::string tokenizer_source_path;  // empty: do not generate tokenizer.json
  Json source_details = Json::object();  // optional report.source_details object
  int bucket_tokens = 64;
  int slots = 8;
  std::string function_name = "embed_64";
  std::string package_dir_name = "EmbeddingGemma2Text.mlpackage";
};

// Shared graph builder/writer used by both T14 and T15: validates the full
// canonical tensor inventory against `source`, emits the EmbeddingGemma 2
// embed_64 ML Program package, embeddings.bf16 and conversion_report.json into
// output_dir. Does not write to any source path.
bool validate_gemma_weight_source(const Json &config, const GemmaWeightSource &source, std::string *error);
bool generate_gemma_package_from_source(const Json &config, const GemmaWeightSource &source,
                                        const GemmaPackageOptions &options, const std::string &output_dir,
                                        const CoreMlSourceFingerprint *source_fingerprint,
                                        GemmaPackageReport *report, std::string *error);

// True when model_dir is an official EmbeddingGemma 2 safetensors checkpoint
// directory (config.json with embeddinggemma2 model_type/architecture), as
// opposed to a compatible compiled-package layout or a WeMM checkpoint.
bool looks_like_gemma_safetensors_directory(const std::string &model_dir);

// Fast read-only validation before serving: config.json, model.safetensors,
// tokenizer.json, architecture limits, tensor inventory/dtypes/shapes.
bool validate_gemma_safetensors_directory(const std::string &model_dir, std::string *error);

// IEEE 754 round-to-nearest-even conversions (used by unit tests and the
// converter). Overflowing finite float32 values become +/-inf in FP16.
std::uint16_t float32_to_float16_bits(float value);
std::uint16_t float32_to_bfloat16_bits(float value);

// Converts one BF16 or F32 tensor from a read-only safetensors file to
// little-endian FP16 bits. Rejects missing/wrong-dtype/wrong-shape tensors
// and non-finite or FP16-overflowing values with a diagnostic that names the
// tensor; stats always accumulate what was observed.
bool convert_safetensors_tensor_to_fp16(const SafetensorsFile &file, const std::string &name,
                                        const std::vector<std::int64_t> &expected_shape,
                                        std::vector<std::uint16_t> *bits,
                                        GemmaWeightStats *stats, std::string *error);

// Generates the complete embed_64 package/asset directory into output_dir
// (which is created; normally a private cache staging directory):
//   EmbeddingGemma2Text.mlpackage/{Manifest.json,Data/com.apple.CoreML/...}
//   embeddings.bf16, tokenizer.json, conversion_report.json
// The source directory is opened read-only and never modified. When
// source_fingerprint is non-null its inventory is recorded in the report.
bool generate_gemma_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                   const CoreMlSourceFingerprint *source_fingerprint,
                                   GemmaPackageReport *report, std::string *error);

// T36 raw-mode multimodal helper: generates a separate text package for an
// arbitrary static bucket (for example 512 tokens / 16 slots for audio+text).
// The official safetensors source stays read-only and conversion remains native.
bool generate_gemma_text_bucket_package(const std::string &model_dir, const std::string &output_dir,
                                        int bucket_tokens, int slots, const std::string &function_name,
                                        const std::string &package_dir_name,
                                        const CoreMlSourceFingerprint *source_fingerprint,
                                        GemmaPackageReport *report, std::string *error);

}  // namespace ghostane
