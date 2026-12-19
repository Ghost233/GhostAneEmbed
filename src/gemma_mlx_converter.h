#pragma once

// Native EmbeddingGemma 2 MLX affine / MXFP quantized safetensors directory ->
// Core ML ML Program converter (T17 affine, T18a MXFP4/MXFP8). Reads a
// read-only MLX directory (config.json with a quantization object,
// model.safetensors with U32 packed weight plus scales or scales/biases tensors,
// tokenizer.json), dequantizes weights on the CPU into the canonical
// GemmaWeightSource layout and reuses the shared T14/T15 embed_64 graph writer
// and content-addressed Core ML cache. No Python or external MLX runtime is
// used by the engine.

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
  // Effective per-module mode: "affine", "mxfp4" or "mxfp8" (empty when not
  // quantized only if the module was never armed; disabled modules keep their
  // default mode for diagnostics).
  std::string mode;
};

struct GemmaMlxQuantizationPlan {
  int default_bits = 0;
  int default_group_size = 0;
  std::string mode = "affine";
  // Actual source dtype derived from the effective per-module schemes:
  //   uniform affine: "mlx-affine-<bits>bit-g<group_size>"
  //   uniform MXFP:   "mlx-mxfp4-g32" or "mlx-mxfp8-g32"
  //   mixed affine-only schemes: "mlx-affine-mixed"
  //   any mixed schemes involving an MXFP mode (including mixed affine+MXFP):
  //                               "mlx-mxfp-mixed"
  // Disabling a module with false never changes the scheme classification.
  std::string source_dtype;
  // Every quantizable EmbeddingGemma 2 text-trunk module in canonical order.
  std::vector<GemmaMlxModuleQuantization> modules;

  std::size_t quantized_modules() const;
};

// Validates config.quantization (or config.quantization_config when the alias
// is used, equal when both exist). Supported modes:
//   affine: bits 2/3/4/5/6/8 and group_size 32/64/128, F32/F16/BF16 scales and
//           biases, w = q * scale + bias;
//   mxfp4:  bits=4 and group_size=32, OCP E2M1 values, U8 UE8M0 shared scales,
//           no biases;
//   mxfp8:  bits=8 and group_size=32, OCP E4M3 values, U8 UE8M0 shared scales,
//           no biases.
// nvfp4 is explicitly rejected (reserved for T18b). Per-module values may be
// false (keep high-precision weight), true (use defaults) or an object with
// group_size/bits/mode, allowing mixed modes such as mxfp4 default with
// mxfp8/affine/false overrides. Unknown text-trunk module keys and unsupported
// modes, bit widths or group sizes are rejected naming the offending field or
// module.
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

// Decodes one MLX MXFP quantized 2-D tensor from raw on-disk bytes (T18a):
//   mode "mxfp4" requires bits=4; mode "mxfp8" requires bits=8; group_size=32.
//   weight: rows x (cols*bits/32) little-endian U32 words holding a contiguous
//           little-endian element stream: eight 4-bit OCP E2M1 codes pack into
//           each word for mxfp4, four 8-bit OCP E4M3 codes pack into each word
//           for mxfp8 (first element in the least-significant bits).
//   scales: rows x (cols/32) U8 UE8M0 biased exponents, one shared scale per 32
//           consecutive input columns. Byte s in [0,254] means 2^(s-127) (s=0
//           is 2^-127, matching OCP and MLX's CPU dequantization); 0xFF is NaN
//           and rejected. There is no biases tensor in MXFP modes.
//   value(row, col) = element_value * shared_scale(row, col/32) in FP32.
// Rejects unsupported modes, wrong bits or group_size, malformed shapes or
// byte sizes, E8M0 0xFF scales, E4M3 NaN codes 0x7F/0xFF, and any decoded
// value that is non-finite (overflow), naming the module, tensor and the
// offending row/group or row/column.
bool gemma_mlx_decode_mxfp(const std::string &module, const std::string &mode, int bits, int group_size,
                           std::int64_t rows, std::int64_t cols, const std::uint8_t *packed_weight,
                           std::size_t packed_weight_bytes, const std::uint8_t *scales,
                           std::size_t scales_bytes, std::vector<float> *out, std::string *error);

// True when model_dir is an EmbeddingGemma 2 text checkpoint directory whose
// config.json carries a "quantization" (or "quantization_config") object.
bool looks_like_gemma_mlx_directory(const std::string &model_dir);

// Fast read-only validation before serving: required files, architecture,
// quantization config, canonical text-trunk inventory, and for every quantized
// module the presence and shape/dtype of weight (U32 packed), scales and
// biases. Leaves the source directory untouched.
bool validate_gemma_mlx_directory(const std::string &model_dir, std::string *error);

// Reports the actual MLX source dtype derived from config.json (affine MXFP
// scheme strings as listed on GemmaMlxQuantizationPlan::source_dtype).
bool gemma_mlx_source_dtype(const std::string &model_dir, std::string *source_dtype, std::string *error);

// Generates EmbeddingGemma2Text.mlpackage/, embeddings.bf16, tokenizer.json and
// conversion_report.json into output_dir from a read-only MLX directory.
bool generate_gemma_mlx_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                      const CoreMlSourceFingerprint *source_fingerprint,
                                      GemmaPackageReport *report, std::string *error);

}  // namespace ghostane
