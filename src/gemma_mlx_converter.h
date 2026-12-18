#pragma once

// Native EmbeddingGemma 2 MLX affine quantized safetensors directory -> Core ML
// ML Program converter (T17). Reads a read-only MLX directory (config.json with
// a quantization object, model.safetensors with U32 packed weight plus
// scales/biases tensors, tokenizer.json), dequantizes affine weights on the CPU
// into the canonical GemmaWeightSource layout and reuses the shared T14/T15
// embed_64 graph writer and content-addressed Core ML cache. No Python or
// external MLX runtime is used by the engine.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "coreml_cache.h"
#include "gemma_safetensors_converter.h"
#include "json_dom.h"

namespace ghostane {

// Effective quantization of one quantizable text-trunk module. "module" is the
// canonical tensor name without the trailing ".weight" (the MLX module path).
struct GemmaMlxModuleQuantization {
  std::string module;
  bool listed = false;   // explicitly named in config.quantization
  bool quantized = false;
  int bits = 0;
  int group_size = 0;
};

struct GemmaMlxQuantizationPlan {
  int default_bits = 0;
  int default_group_size = 0;
  std::string mode = "affine";
  // "mlx-affine-<bits>bit-g<group_size>" when every quantized module uses the
  // same scheme, otherwise "mlx-affine-mixed".
  std::string source_dtype;
  // Every quantizable EmbeddingGemma 2 text-trunk module in canonical order.
  std::vector<GemmaMlxModuleQuantization> modules;

  std::size_t quantized_modules() const;
};

// Validates config.quantization (or config.quantization_config when the alias
// is used, equal when both exist): mode must be "affine", bits one of
// 2/3/4/5/6/8 and group_size one of 32/64/128. Per-module values may be false
// (keep high-precision weight), true (use defaults) or an object with
// group_size/bits/mode. Unknown text-trunk module keys and unsupported modes,
// bit widths or group sizes are rejected with a diagnostic naming the field.
bool gemma_mlx_parse_quantization(const Json &config, GemmaMlxQuantizationPlan *out, std::string *error);

enum class GemmaMlxFloatEncoding { kF32, kF16, kBF16 };

// Decodes one MLX affine quantized 2-D tensor from raw on-disk bytes:
//   weight: rows x (cols*bits/32) little-endian U32 words; each row is a
//           contiguous little-endian bitstream, element i at bit offset i*bits
//           (LSB first, matching MLX's affine packing including 3/5/6-bit).
//   scales/biases: rows x (cols/group_size) F32/F16/BF16 values; element
//           (row, col) = q(row, col) * scale(row, col/group_size)
//                        + bias(row, col/group_size) in FP32.
// Non-finite scales/biases, wrong byte sizes or malformed shapes are rejected
// with a diagnostic naming the offending tensor.
bool gemma_mlx_decode_affine(const std::string &module, int bits, int group_size, std::int64_t rows,
                             std::int64_t cols, const std::uint8_t *packed_weight,
                             std::size_t packed_weight_bytes, const std::uint8_t *scales,
                             std::size_t scales_bytes, const std::uint8_t *biases,
                             std::size_t biases_bytes, GemmaMlxFloatEncoding float_encoding,
                             std::vector<float> *out, std::string *error);

// True when model_dir is an EmbeddingGemma 2 text checkpoint directory whose
// config.json carries a "quantization" (or "quantization_config") object.
bool looks_like_gemma_mlx_directory(const std::string &model_dir);

// Fast read-only validation before serving: required files, architecture,
// quantization config, canonical text-trunk inventory, and for every quantized
// module the presence and shape/dtype of weight (U32 packed), scales and
// biases. Leaves the source directory untouched.
bool validate_gemma_mlx_directory(const std::string &model_dir, std::string *error);

// Reports the actual MLX affine source dtype derived from config.json:
// "mlx-affine-<bits>bit-g<group_size>" or "mlx-affine-mixed".
bool gemma_mlx_source_dtype(const std::string &model_dir, std::string *source_dtype, std::string *error);

// Generates EmbeddingGemma2Text.mlpackage/, embeddings.bf16, tokenizer.json and
// conversion_report.json into output_dir from a read-only MLX directory.
bool generate_gemma_mlx_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                      const CoreMlSourceFingerprint *source_fingerprint,
                                      GemmaPackageReport *report, std::string *error);

}  // namespace ghostane
