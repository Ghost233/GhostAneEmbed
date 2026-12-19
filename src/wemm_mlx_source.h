#pragma once

// T27: native read-only WeMM MLX affine text-pack importer. Parses MLX
// quantization settings from config.json (default rule plus per-module
// overrides), exposes the effective per-layer plan, and wraps the shared
// T17 MLX affine LSB-first dequantization kernel as a logical FP32 weight
// reader used by both WeMM static backends (private ANE FP16 preparation and
// CPU FP32 self-check). No Python or MLX runtime is linked or invoked.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "json_dom.h"
#include "gguf.h"
#include "wemm_weights.h"

namespace ghostane {

struct WemmConfig;

// Effective quantization of one quantizable WeMM text-trunk module.
// "module" is the canonical tensor name without the trailing ".weight".
struct WemmMlxModuleQuantization {
  std::string module;
  bool listed = false;   // explicitly named in config.quantization
  bool quantized = false;
  int bits = 0;
  int group_size = 0;
};

struct WemmMlxQuantizationPlan {
  int default_bits = 0;
  int default_group_size = 0;
  std::string mode = "affine";
  // "mlx-affine-<bits>bit-g<group_size>" when every quantized module uses the
  // same scheme, otherwise "mlx-affine-mixed".
  std::string source_dtype;
  // Every quantizable WeMM text-trunk module in canonical layer order.
  std::vector<WemmMlxModuleQuantization> modules;
  std::size_t quantized_modules() const;
};

// Validates config.quantization (or its quantization_config alias, equal when
// both exist) for the supported WeMM-Embedding-Omni-0.9B text trunk. Only
// affine mode, bits 2/3/4/5/6/8 and group_size 32/64/128 are accepted.
// Per-module values may be false (keep high-precision weight), true (use
// defaults) or an object with group_size/bits/mode. Unknown module keys,
// non-affine modes and unsupported bit widths or group sizes are rejected with
// a diagnostic naming the field.
bool wemm_mlx_parse_quantization(const Json &config, WemmMlxQuantizationPlan *out, std::string *error);

// True when model_dir/config.json carries a quantization or quantization_config
// key (even when its value is invalid and will be rejected by load_plan).
bool wemm_mlx_config_present(const std::string &model_dir);

// Reads config.json and parses its MLX quantization settings into out.
bool wemm_mlx_load_plan(const std::string &model_dir, WemmMlxQuantizationPlan *out, std::string *error);

// Logical, read-only view over a WeMM safetensors source. For a dense source
// (no MLX quantization config) it exposes raw BF16/F32/F16 tensors. For an MLX
// affine source, quantized modules read as canonical FP32 2-D matrices decoded
// by the T17 kernel, while non-quantized tensors remain high precision.
class WemmWeightSource {
 public:
  explicit WemmWeightSource(const SafetensorsFile &file);
  WemmWeightSource(const SafetensorsFile &file, const WemmMlxQuantizationPlan &plan);

  // Reads config.json and returns a dense reader when no quantization keys are
  // present, or an MLX affine reader. Returns nullptr with a diagnostic on an
  // invalid MLX quantization configuration.
  static std::unique_ptr<WemmWeightSource> open(const std::string &model_dir, const SafetensorsFile &file,
                                                std::string *error);

  // T26: wraps a read-only gguf::MappedModel WeMM qwen35 language pack as the
  // same logical canonical-name view used by the private-ANE trunk and its
  // FP16 cache preparation. `model` must outlive this source.
  static std::unique_ptr<WemmWeightSource> open_gguf(const gguf::MappedModel &model, std::string *error);

  bool is_mlx_affine() const { return mlx_; }
  bool is_gguf() const { return gguf_ != nullptr; }
  const std::string &source_dtype() const { return source_dtype_; }
  const WemmMlxQuantizationPlan *plan() const { return mlx_ ? &plan_ : nullptr; }

  bool contains(const std::string &name) const;
  // Logical tensor view: quantized .weight reports canonical [rows, cols] and
  // "F32"; high-precision tensors report their on-disk dtype and shape.
  bool describe(const std::string &name, std::string *dtype, std::vector<std::int64_t> *shape,
                std::string *error) const;
  // Decodes one logical tensor into row-major FP32. Quantized modules use
  // gemma_mlx_decode_affine (T17) with the configured bits/group_size.
  bool to_float32(const std::string &name, std::vector<float> *out, std::string *error) const;
  // Decodes one logical row without materializing a quantized embed table.
  bool row_to_float32(const std::string &name, std::int64_t row, std::vector<float> *out,
                      std::string *error) const;

  // Validates one logical tensor against the canonical expected shape,
  // including MLX affine weight/scales/biases dtypes, shapes, byte sizes,
  // grouping compatibility and finite scales/biases.
  bool validate_tensor(const std::string &name, const std::vector<std::int64_t> &expected_shape,
                       std::string *error) const;
  // Validates the complete canonical WeMM text-trunk inventory for this source.
  // For MLX packages it also rejects stray stats/U32 tensors and non-text
  // (vision/audio) tensors outside the T27 text-pack scope.
  bool validate_mlx_inventory(const WemmConfig &config, std::string *error) const;
  // Validates the complete canonical WeMM text-trunk inventory for a dense
  // source without rejecting media tower tensors (kept for official BF16).
  bool validate_dense_inventory(const WemmConfig &config, std::string *error) const;
  // T26: validates the exact 320-tensor GGUF text-trunk inventory, rejecting
  // extra/non-text tensors, missing tensors, wrong shapes or unsupported types.
  bool validate_gguf_inventory(const WemmConfig &config, std::string *error) const;

 private:
  explicit WemmWeightSource(const gguf::MappedModel &model);
  const WemmMlxModuleQuantization *find_rule(const std::string &module) const;
  bool decode_quantized(const std::string &module, const WemmMlxModuleQuantization &rule,
                        std::vector<float> *out, std::string *error) const;
  bool decode_quantized_row(const std::string &module, const WemmMlxModuleQuantization &rule,
                            std::int64_t row, std::vector<float> *out, std::string *error) const;
  bool validate_quantized_tensor(const std::string &module, const WemmMlxModuleQuantization &rule,
                                 const std::vector<std::int64_t> &expected_shape, std::string *error) const;
  bool validate_inventory(const WemmConfig &config, bool reject_non_text, std::string *error) const;

  const SafetensorsFile *file_ = nullptr;
  const gguf::MappedModel *gguf_ = nullptr;
  bool mlx_ = false;
  WemmMlxQuantizationPlan plan_;
  std::string source_dtype_;
};

}  // namespace ghostane
