#pragma once

// Native EmbeddingGemma 2 MLX affine / MXFP / NVFP4 quantized safetensors
// directory -> Core ML ML Program converter (T17 affine, T18a MXFP4/MXFP8,
// T18b NVFP4). Reads a read-only MLX directory (config.json with a
// quantization object, model.safetensors with U32 packed weight plus scales,
// scales/biases or an optional F32 global_scale tensor, tokenizer.json),
// dequantizes weights on the CPU into the canonical GemmaWeightSource layout
// and reuses the shared T14/T15 embed_64 graph writer and content-addressed
// Core ML cache. No Python or external MLX runtime is used by the engine.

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
  // Effective per-module mode: "affine", "mxfp4", "mxfp8" or "nvfp4" (empty
  // when not quantized only if the module was never armed; disabled modules
  // keep their default mode for diagnostics).
  std::string mode;
  // NVFP4 only: config.quantization enables an optional per-module F32 scalar
  // global_scale tensor (model.safetensors tensor "<module>.global_scale").
  bool global_scale = false;
};

// T54c2: effective quantization plan for one media tower (vision or audio).
// Canonical quantizable modules are the 2-D linear/embedding weights of the
// official EmbeddingGemma 2 tower inventory (114 vision, 135 audio). The
// parser fills every module with the global default rule and applies explicit
// config.quantization overrides (true/false/object) for that tower. Because
// real MLX repositories may keep media weights in BF16/F16/F32 even when the
// global default quantizes the text trunk, gemma_mlx_resolve_media_plan()
// later resolves unlisted modules from their actual stored tensor dtype.
struct GemmaMlxTowerQuantization {
  std::string tower;       // "vision" or "audio"
  bool present = false;    // any canonical namespace tensor exists in model.safetensors
  std::string source_dtype;  // resolved tower source dtype (empty until resolved)
  std::vector<GemmaMlxModuleQuantization> modules;
  std::size_t high_precision_observed = 0;  // resolved modules stored high precision
  std::size_t quantized_modules() const;
  std::size_t high_precision_modules() const { return high_precision_observed; }
};

struct GemmaMlxQuantizationPlan {
  int default_bits = 0;
  int default_group_size = 0;
  std::string mode = "affine";
  // NVFP4 default rule flag: config.quantization.global_scale (default false).
  bool default_global_scale = false;
  // Actual source dtype derived from the effective per-module schemes:
  //   uniform affine: "mlx-affine-<bits>bit-g<group_size>"
  //   uniform MXFP:   "mlx-mxfp4-g32" or "mlx-mxfp8-g32"
  //   uniform NVFP4:  "mlx-nvfp4-g16"
  //   mixed affine-only schemes: "mlx-affine-mixed"
  //   mixed schemes involving NVFP4 (including with affine/MXFP):
  //                               "mlx-nvfp4-mixed"
  //   other mixed schemes involving MXFP4/MXFP8: "mlx-mxfp-mixed"
  // Disabling a module with false never changes the scheme classification.
  std::string source_dtype;
  // Every quantizable EmbeddingGemma 2 text-trunk module in canonical order.
  std::vector<GemmaMlxModuleQuantization> modules;
  // T54c2: vision/audio tower group configuration parsed from the same
  // config.quantization object (text modules above stay unchanged).
  GemmaMlxTowerQuantization vision_tower;
  GemmaMlxTowerQuantization audio_tower;

  std::size_t quantized_modules() const;
};

// Validates config.quantization (or config.quantization_config when the alias
// is used, equal when both exist). Supported modes:
//   affine: bits 2/3/4/5/6/8 and group_size 32/64/128, F32/F16/BF16 scales and
//           biases, w = q * scale + bias;
//   mxfp4:  bits=4 and group_size=32, OCP E2M1 values, U8 UE8M0 shared scales,
//           no biases;
//   mxfp8:  bits=8 and group_size=32, OCP E4M3 values, U8 UE8M0 shared scales,
//           no biases;
//   nvfp4:  bits=4 and group_size=16, OCP E2M1 values, U8 FP8 E4M3FN shared
//           group scales, no biases, and an optional F32 scalar per-module
//           "<module>.global_scale" tensor enabled by rule field
//           global_scale=true (valid only in nvfp4 mode).
// Per-module values may be false (keep high-precision weight), true (use
// defaults) or an object with group_size/bits/mode[/global_scale], allowing
// mixed modes such as nvfp4 default with affine/mxfp4/mxfp8/false overrides.
// Unknown text-trunk module keys and unsupported modes, bit widths, group
// sizes or misplaced global_scale flags are rejected naming the offending
// field or module.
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

// Decodes one MLX NVFP4 quantized 2-D tensor from raw on-disk bytes (T18b):
//   mode "nvfp4" requires bits=4 and group_size=16.
//   weight: rows x (cols/8) little-endian U32 words holding eight 4-bit OCP
//           E2M1 codes per word (first element in the least-significant bits),
//           i.e. the same packing as mxfp4.
//   scales: rows x (cols/16) U8 values encoding FP8 E4M3FN group scales, one
//           shared scale per 16 consecutive input columns. Codes 0x7F and 0xFF
//           are NaN and rejected; finite codes (including subnormals, zero and
//           negative signs) follow OCP/MLX E4M3FN semantics.
//   global_scale: optional F32 scalar pointer (nullptr when the source has no
//           global_scale tensor). When present it must be finite and > 0.
//   value(row, col) = element * e4m3(scale(row, col/16)) in FP32; when a global
//           scale is present the product is scaled by global_scale/(448*6),
//           matching MLX's NVFP4 global_scale convention (mlx-lm stores the
//           per-tensor amax as "<module>.global_scale").
// Rejects unsupported bits or group_size, malformed shapes or byte sizes,
// E4M3FN NaN scale codes, non-finite or non-positive global_scale and any
// decoded value that is non-finite (overflow), naming the module, tensor and
// the offending row/group or row/column.
bool gemma_mlx_decode_nvfp4(const std::string &module, int bits, int group_size, std::int64_t rows,
                            std::int64_t cols, const std::uint8_t *packed_weight,
                            std::size_t packed_weight_bytes, const std::uint8_t *scales,
                            std::size_t scales_bytes, const float *global_scale,
                            std::vector<float> *out, std::string *error);

// T54c2: resolves effective vision/audio tower rules against the actual
// model.safetensors layout. Explicit per-module overrides stay authoritative;
// unlisted media modules are quantized with the global default rule only when
// their stored weight is packed U32, otherwise they stay high precision.
// Explicit media overrides whose namespace is entirely absent from the file
// are rejected as config/weight mismatches. Text modules are never changed.
bool gemma_mlx_resolve_media_plan(const SafetensorsFile &file, GemmaMlxQuantizationPlan *plan,
                                  std::string *error);

// T54c2: reads config.json, parses the quantization plan, opens
// model.safetensors read-only and resolves the media plan.
bool gemma_mlx_load_media_plan(const std::string &model_dir, Json *config_out,
                               GemmaMlxQuantizationPlan *plan_out, std::string *error);

// T54c2: header-only description of one canonical tensor using the shared
// MLX weight rules (shape, dtype, packed byte sizes, scales/biases/global
// scale presence). Quantized media modules describe their decoded F32 stream.
bool gemma_mlx_describe_tensor(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan,
                               const std::string &name, const std::vector<std::int64_t> &expected_shape,
                               std::string *effective_dtype, std::string *error);

// T54c2: reads any canonical MLX tensor as FP32 values (dequantizing planned
// 2-D weight modules with the shared affine/MXFP/NVFP4 decoders, reading
// remaining high-precision BF16/F32/F16 tensors directly) or as FP16 bits
// with accumulated statistics and FP16 overflow/non-finite rejection.
bool gemma_mlx_read_tensor_fp32(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan,
                                const std::string &name, const std::vector<std::int64_t> &expected_shape,
                                std::vector<float> *values, std::string *error);
bool gemma_mlx_read_tensor_fp16(const SafetensorsFile &file, const GemmaMlxQuantizationPlan &plan,
                                const std::string &name, const std::vector<std::int64_t> &expected_shape,
                                std::vector<std::uint16_t> *bits, GemmaWeightStats *stats, std::string *error);

// T54c2: validates the small quantization metadata payloads (affine F32/F16/
// BF16 scales and biases, MXFP UE8M0 scales, NVFP4 E4M3FN scales/global_scale)
// of one media tower for non-finite/NaN/Inf values so corrupt weights are
// rejected before a modality is advertised as available.
bool gemma_mlx_validate_media_quantization_values(const SafetensorsFile &file,
                                                  const GemmaMlxQuantizationPlan &plan, bool vision,
                                                  std::string *error);

// True when model_dir is an EmbeddingGemma 2 text checkpoint directory whose
// config.json carries a "quantization" (or "quantization_config") object.
bool looks_like_gemma_mlx_directory(const std::string &model_dir);

// Fast read-only validation before serving: required files, architecture,
// quantization config, canonical text-trunk inventory, and for every quantized
// module the presence and shape/dtype of weight (U32 packed), scales and
// biases (plus the optional NVFP4 scalar F32 <module>.global_scale when the
// rule enables global_scale=true). Leaves the source directory untouched.
bool validate_gemma_mlx_directory(const std::string &model_dir, std::string *error);

// Reports the actual MLX source dtype derived from config.json (affine, MXFP
// and NVFP4 scheme strings as listed on GemmaMlxQuantizationPlan::source_dtype).
bool gemma_mlx_source_dtype(const std::string &model_dir, std::string *source_dtype, std::string *error);

// Generates EmbeddingGemma2Text.mlpackage/, embeddings.bf16, tokenizer.json and
// conversion_report.json into output_dir from a read-only MLX directory.
bool generate_gemma_mlx_coreml_package(const std::string &model_dir, const std::string &output_dir,
                                      const CoreMlSourceFingerprint *source_fingerprint,
                                      GemmaPackageReport *report, std::string *error);

// T54c2: generates an additional fixed-bucket text package (for example
// embed_512, 16 slots) from the same read-only MLX quantized directory using
// the shared graph writer and MLX text-trunk weight decoder. Used lazily for
// multi-tower image/audio rows that require the shared multimodal context.
bool generate_gemma_mlx_text_bucket_package(const std::string &model_dir, const std::string &output_dir,
                                            int bucket_tokens, int slots, const std::string &function_name,
                                            const std::string &package_dir_name,
                                            const CoreMlSourceFingerprint *source_fingerprint,
                                            GemmaPackageReport *report, std::string *error);

}  // namespace ghostane
