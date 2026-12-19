#pragma once

// Native EmbeddingGemma 2 safetensors -> Core ML ML Program converter (T14).
// Reads the official read-only safetensors checkpoint and emits an embed_64
// ML Program package plus external embeddings.bf16, tokenizer.json and a
// conversion report without invoking Python, coremltools or any subprocess.

#include <cmath>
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
  std::uint64_t iq4_nl_tensors = 0;
  std::uint64_t iq4_xs_tensors = 0;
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

// T29a native W8A16 linear-weight quantization. Each row of a 2-D linear
// weight (output channels x input features, axis 0) gets one symmetric fp16
// scale = max_abs / 127; int8 quantized values are round-to-nearest-even and
// clamped to [-127, 127]. zero_point is always int8 zero. The result matches
// Core ML constexpr_affine_dequantize: dequant = scale * (q - 0).
struct GemmaW8A16QuantStats {
  std::uint64_t source_tensors = 0;
  std::uint64_t source_elements = 0;
  std::uint64_t int8_bytes = 0;
  std::uint64_t scale_bytes = 0;
  std::uint64_t zero_point_bytes = 0;  // logical int8 zeros, one per output channel
  std::uint64_t zero_rows = 0;
  std::uint64_t clipped_values = 0;
  double max_abs_error = 0.0;
  double sum_squared_error = 0.0;
  double rms_error() const {
    return source_elements == 0 ? 0.0 : std::sqrt(sum_squared_error / static_cast<double>(source_elements));
  }
};

bool quantize_gemma_linear_weight_w8a16(const std::vector<float> &values,
                                        const std::vector<std::int64_t> &shape,
                                        std::vector<std::uint8_t> *quantized_int8,
                                        std::vector<std::uint16_t> *scales_fp16,
                                        GemmaW8A16QuantStats *stats, std::string *error);

// T30a explicit quantization profile for the native Gemma Core ML converter.
// kFp16 is the original fp16 graph; kW8A16 compresses the 218 linear source
// weights to per-output-channel int8 with fp16 activations; kW8A8 additionally
// quantizes/dequantizes all weight-int8 linear inputs with calibrated
// per-input-channel int8 activation scales.
enum class GemmaQuantProfile { kFp16, kW8A16, kW8A8, kW4A16 };

struct GemmaW8A8ActivationStats {
  std::uint64_t quantize_ops = 0;
  std::uint64_t dequantize_ops = 0;
  std::uint64_t quantized_linear_ops = 0;
  std::uint64_t scale_channels = 0;
  std::uint64_t scale_bytes = 0;
  std::uint64_t logical_zero_point_bytes = 0;
};


// T31a native W4A16 linear-weight quantization. Production uses one block per
// output channel (block_size = all input features, scale shape [out, 1]); the
// optional block_size argument also supports grouped blocks for tuning tests
// (block_size=32 is the grouped layout rejected by ANE scheduling).
// Every block gets one symmetric fp16 scale = max_abs / 7 (rounded to fp16);
// signed int4 quantized values use round-to-nearest-even and are clamped to
// [-7, 7]. Two two's-complement nibbles are packed per byte, low nibble first.
// The result matches Core ML constexpr_blockwise_shift_scale with no offset:
// dequant = scale * q.
inline constexpr int kGemmaW4A16BlockSize = 32;

struct GemmaW4A16QuantStats {
  std::uint64_t source_tensors = 0;
  std::uint64_t source_elements = 0;
  std::uint64_t packed_int4_bytes = 0;  // logical nibble payload (ceil(elements/2))
  std::uint64_t scale_bytes = 0;        // fp16 scales, 2 bytes per block
  std::uint64_t blocks = 0;             // one scale per block/output channel
  std::uint64_t zero_blocks = 0;
  std::uint64_t clipped_values = 0;
  double max_abs_error = 0.0;
  double sum_squared_error = 0.0;
  double rms_error() const {
    return source_elements == 0 ? 0.0 : std::sqrt(sum_squared_error / static_cast<double>(source_elements));
  }
};

bool quantize_gemma_linear_weight_w4a16(const std::vector<float> &values,
                                        const std::vector<std::int64_t> &shape,
                                        std::vector<std::uint8_t> *packed_int4,
                                        std::vector<std::uint16_t> *scales_fp16,
                                        GemmaW4A16QuantStats *stats, std::string *error,
                                        int block_size = kGemmaW4A16BlockSize);

struct GemmaPackageReport {
  GemmaWeightStats weights;
  // T29a W8A16/T30a W8A8 linear-weight compression diagnostics (zero for fp16 output).
  GemmaW8A16QuantStats quantization;
  // T30a W8A8 activation quantize/dequantize diagnostics (zero for fp16/W8A16).
  GemmaW8A8ActivationStats activation;
  // T31a W4A16 linear-weight compression diagnostics (zero for fp16/W8A16 output).
  GemmaW4A16QuantStats quantization_w4;
  std::uint64_t affine_dequantize_ops = 0;
  std::uint64_t blockwise_shift_scale_ops = 0;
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

// Read-only tensor view shared by the safetensors (T14), GGUF (T15/T16a/T16b),
// MLX affine (T17), MLX MXFP4/MXFP8 (T18a) and MLX NVFP4 (T18b) converters. Names and shapes use
// the canonical Hugging Face EmbeddingGemma 2 layout; each source adapter performs its own
// mapping/validation/dequantization and returns raw little-endian tensor bytes
// in canonical row-major order. dtype "Q8_0" carries packed GGUF Q8_0 blocks
// (34 bytes per 32 elements); dtype "Q2_K", "Q3_K", "Q4_K", "Q5_K" or "Q6_K"
// carries packed GGML K-quant super-blocks (256 elements per block,
// 84/110/144/176/210 bytes). dtype "IQ4_NL" carries 18-byte/32-element blocks
// and "IQ4_XS" carries 136-byte/256-element blocks (T16c). The shared
// conversion path dequantizes them natively to FP32 before FP16/BF16 encoding.
struct GemmaTensorDescriptor {
  std::string dtype;  // "F32", "F16", "BF16", "Q8_0", "Q2_K".."Q6_K" (or an internal dequantized FP32 stream)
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
  // Explicit conversion profile: fp16, W8A16 or W8A8 (T29a/T30a).
  GemmaQuantProfile quant_profile = GemmaQuantProfile::kFp16;
  // T29a: compress every linear/matmul weight with per-output-channel int8
  // constexpr_affine_dequantize while keeping fp16 activations.
  bool quantize_linear_weights_w8a16 = false;
  // T31a: compress every linear/matmul weight with per-output-channel symmetric int4
  // constexpr_blockwise_shift_scale while keeping fp16 activations.
  bool quantize_linear_weights_w4a16 = false;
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
bool encode_gemma_fp16_tensor(const std::string &name, const std::string &source_dtype,
                              const std::vector<float> &values, std::vector<std::uint16_t> *bits,
                              GemmaWeightStats *stats, std::string *error);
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
                                   GemmaPackageReport *report, std::string *error,
                                   GemmaQuantProfile profile = GemmaQuantProfile::kFp16);
bool generate_gemma_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                   CoreMlSourceFingerprint *source_fingerprint,
                                   GemmaPackageReport *report, std::string *error,
                                   bool quantize_linear_weights_w8a16,
                                   bool quantize_linear_weights_w4a16 = false);

// T36 raw-mode multimodal helper: generates a separate text package for an
// arbitrary static bucket (for example 512 tokens / 16 slots for audio+text).
// The official safetensors source stays read-only and conversion remains native.
bool generate_gemma_text_bucket_package(const std::string &model_dir, const std::string &output_dir,
                                        int bucket_tokens, int slots, const std::string &function_name,
                                        const std::string &package_dir_name,
                                        const CoreMlSourceFingerprint *source_fingerprint,
                                        GemmaPackageReport *report, std::string *error);

}  // namespace ghostane
